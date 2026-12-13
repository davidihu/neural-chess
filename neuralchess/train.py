"""The training loop. One command, stop with Ctrl+C, resume any time.

    python -m neuralchess.train                 # run until you press Ctrl+C
    python -m neuralchess.train --loops 5       # run 5 loops, then stop
    python -m neuralchess.train --hours 8       # stop starting new loops after 8 hours

Each LOOP does four things:
  1. SELF-PLAY  The best network plays `games_per_loop` games against itself.
  2. BUFFER     The newest `replay_window` positions are loaded from data/.
  3. TRAIN      The training network takes `steps_per_loop` learning steps on
                random batches from the buffer.
  4. EVALUATE   That network (the "candidate") plays the best network. If it
                scores at least `promote_threshold`, it becomes the new best,
                and also plays the random and material yardsticks.

WHAT "LEARNING" MEANS HERE
  For each position in a batch the network makes two predictions and is
  nudged toward the right answers:
    policy loss: how far its move scores are from the search's visit shares
    value loss:  how far its win/draw/loss guess is from the actual result
  Both are "cross-entropy": lower is better. They fall quickly at first and
  then slowly; the policy loss never reaches zero because the targets change
  as the search gets better.

FILES
  models/best.pt          the network self-play and the game use
  models/gen_NNNN.pt      every network that was ever promoted
  models/latest.pt        the training network + optimizer (for resuming)
  models/state.json       loop counter, best generation, rating
  logs/training_log.csv   one row per loop (plot it with neuralchess.plot_log)
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import DATA_DIR, LOGS_DIR, MODELS_DIR, load_config, pick_device
from .evaluate import SIMPLE_PLAYERS, match_mcts_cfg, play_match
from .network import ChessNet, Evaluator, load_checkpoint, save_checkpoint
from .replay import ReplayBuffer
from .selfplay import run_selfplay

LOG_COLUMNS = [
    "loop", "finished_at", "best_generation", "rating", "selfplay_games", "selfplay_positions",
    "avg_game_plies", "white_wins", "draws", "black_wins", "resigned", "false_resign_rate",
    "buffer_positions", "policy_loss", "value_loss", "candidate_score", "promoted",
    "vs_random", "vs_material", "minutes",
]


class Trainer:
    def __init__(self, cfg: dict, models_dir: Path = MODELS_DIR, data_dir: Path = DATA_DIR,
                 logs_dir: Path = LOGS_DIR, log=print):
        self.cfg = cfg
        self.models_dir, self.data_dir, self.logs_dir = Path(models_dir), Path(data_dir), Path(logs_dir)
        for d in (self.models_dir, self.data_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.device = pick_device(cfg.get("device", "auto"))
        self.best_path = self.models_dir / "best.pt"
        self.latest_path = self.models_dir / "latest.pt"
        self.state_path = self.models_dir / "state.json"
        self.state = self._load_state()
        self._ensure_best()
        self.net, self.optimizer = self._load_training_net()
        self.rng = np.random.default_rng()

    # -- state & files ---------------------------------------------------------

    def _load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {"loop": 0, "best_generation": 0, "rating": 0.0, "total_games": 0}

    def _save_state(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.state_path)

    def _ensure_best(self) -> None:
        """First run: a fresh, untrained network becomes generation 0."""
        if self.best_path.exists():
            return
        n = self.cfg["network"]
        net = ChessNet(n["blocks"], n["channels"])
        save_checkpoint(net, self.models_dir / "gen_0000.pt", generation=0)
        shutil.copyfile(self.models_dir / "gen_0000.pt", self.best_path)
        self.log("Created a new, untrained network as generation 0.")

    def _make_optimizer(self, net: ChessNet) -> torch.optim.Optimizer:
        t = self.cfg["training"]
        return torch.optim.AdamW(net.parameters(), lr=t["learning_rate"],
                                 weight_decay=t["weight_decay"])

    def _load_training_net(self) -> tuple[ChessNet, torch.optim.Optimizer]:
        if self.latest_path.exists():
            data = torch.load(self.latest_path, map_location=self.device, weights_only=True)
            net = ChessNet(data["blocks"], data["channels"])
            net.load_state_dict(data["state_dict"])
            net.to(self.device)
            opt = self._make_optimizer(net)
            opt.load_state_dict(data["optimizer"])
            for group in opt.param_groups:          # pick up a changed learning rate in config
                group["lr"] = self.cfg["training"]["learning_rate"]
            return net, opt
        net, _ = load_checkpoint(self.best_path, self.device)
        return net, self._make_optimizer(net)

    def _save_latest(self) -> None:
        tmp = self.latest_path.with_suffix(".tmp")
        torch.save({"blocks": self.net.blocks_count, "channels": self.net.channels,
                    "state_dict": self.net.state_dict(),
                    "optimizer": self.optimizer.state_dict()}, tmp)
        tmp.replace(self.latest_path)

    def _append_log(self, row: dict) -> None:
        path = self.logs_dir / "training_log.csv"
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if new:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in LOG_COLUMNS})

    # -- the four phases -------------------------------------------------------

    def self_play(self) -> list[dict]:
        sp = self.cfg["selfplay"]
        n = sp["games_per_loop"]
        self.log(f"  Self-play: {n} games with generation {self.state['best_generation']} "
                 f"({sp['simulations']} simulations per move)...")
        done = [0]

        def on_game(_stats: dict) -> None:
            done[0] += 1
            if done[0] % max(1, n // 10) == 0 or done[0] == n:
                self.log(f"    {done[0]}/{n} games")

        return run_selfplay(self.cfg, self.best_path, self.data_dir, n, self.device,
                            tag=f"gen{self.state['best_generation']:04d}", on_game=on_game)

    def train_steps(self, buffer: ReplayBuffer) -> tuple[float, float]:
        t = self.cfg["training"]
        steps, batch = t["steps_per_loop"], t["batch_size"]
        self.log(f"  Training: {steps} steps of {batch} positions "
                 f"(buffer holds {buffer.size:,} positions)...")
        self.net.train()
        p_total = v_total = 0.0
        for step in range(1, steps + 1):
            x, pol, wdl = buffer.sample(batch, self.rng)
            x = torch.from_numpy(x).to(self.device)
            pol = torch.from_numpy(pol).to(self.device)
            wdl = torch.from_numpy(wdl).to(self.device)

            policy_logits, value_logits = self.net(x)
            policy_loss = -(pol * F.log_softmax(policy_logits, dim=1)).sum(dim=1).mean()
            value_loss = F.cross_entropy(value_logits, wdl)
            loss = policy_loss + t["value_loss_weight"] * value_loss

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
            self.optimizer.step()

            p_total += policy_loss.item()
            v_total += value_loss.item()
            if step % max(1, steps // 5) == 0:
                self.log(f"    step {step}/{steps}: policy loss {p_total / step:.3f}, "
                         f"value loss {v_total / step:.3f}")
        self.net.eval()
        return p_total / steps, v_total / steps

    def evaluate_candidate(self) -> tuple[dict, bool]:
        e = self.cfg["evaluation"]
        self.log(f"  Evaluation: candidate vs generation {self.state['best_generation']}, "
                 f"{e['games']} games...")
        with torch.no_grad():
            best_net, _ = load_checkpoint(self.best_path, self.device)
            result = play_match(Evaluator(self.net, self.device), Evaluator(best_net, self.device),
                                e["games"], e["simulations"], match_mcts_cfg(self.cfg),
                                e["opening_random_plies"], self.cfg["selfplay"]["max_plies"])
        self.net.eval()
        promoted = result["score"] >= e["promote_threshold"]
        self.log(f"    +{result['wins']} ={result['draws']} -{result['losses']}: "
                 f"score {result['score']:.0%} -> {'PROMOTED' if promoted else 'not promoted'}")
        return result, promoted

    def yardsticks(self) -> dict:
        e = self.cfg["evaluation"]
        if e["yardstick_games"] <= 0:
            return {}
        out = {}
        with torch.no_grad():
            me = Evaluator(self.net, self.device)
            for name, player in SIMPLE_PLAYERS.items():
                r = play_match(me, player, e["yardstick_games"], e["yardstick_simulations"],
                               match_mcts_cfg(self.cfg), e["opening_random_plies"],
                               self.cfg["selfplay"]["max_plies"])
                out[f"vs_{name}"] = round(r["score"], 3)
                self.log(f"    vs {name}: +{r['wins']} ={r['draws']} -{r['losses']} "
                         f"({r['score']:.0%})")
        self.net.eval()
        return out

    # -- one loop --------------------------------------------------------------

    def run_loop(self) -> None:
        start = time.time()
        loop_no = self.state["loop"] + 1
        self.log(f"\n=== Loop {loop_no} ===")
        row = {"loop": loop_no}

        games = self.self_play()
        self.state["total_games"] += len(games)
        if games:
            results = [g["result"] for g in games]
            checks = [g["false_resign"] for g in games if g["false_resign"] is not None]
            row.update({
                "selfplay_games": len(games),
                "selfplay_positions": sum(g["positions"] for g in games),
                "avg_game_plies": round(float(np.mean([g["plies"] for g in games])), 1),
                "white_wins": results.count(1), "draws": results.count(0),
                "black_wins": results.count(-1),
                "resigned": sum(g["termination"] == "resign" for g in games),
                "false_resign_rate": round(sum(checks) / len(checks), 3) if checks else "",
            })
            self.log(f"    white {results.count(1)} / draw {results.count(0)} / black "
                     f"{results.count(-1)}, average {row['avg_game_plies']} half-moves")

        t = self.cfg["training"]
        buffer = ReplayBuffer(self.data_dir, t["replay_window"], t["delete_old_data"])
        row["buffer_positions"] = buffer.size
        if buffer.size < t["min_positions"]:
            self.log(f"  Buffer has {buffer.size:,} of the {t['min_positions']:,} positions "
                     f"needed before training starts. More self-play next loop.")
        else:
            row["policy_loss"], row["value_loss"] = (round(v, 4) for v in self.train_steps(buffer))
            del buffer
            self._save_latest()

            result, promoted = self.evaluate_candidate()
            row["candidate_score"] = round(result["score"], 3)
            row["promoted"] = int(promoted)
            if promoted:
                self.state["best_generation"] = loop_no
                # Gating scores near 100% say little about the size of the gap; cap the step.
                self.state["rating"] = round(self.state["rating"] + min(result["elo"], 400.0), 1)
                gen_path = self.models_dir / f"gen_{loop_no:04d}.pt"
                save_checkpoint(self.net, gen_path, generation=loop_no, rating=self.state["rating"])
                shutil.copyfile(gen_path, self.best_path)
                row.update(self.yardsticks())

        self.state["loop"] = loop_no
        row.update({"best_generation": self.state["best_generation"],
                    "rating": self.state["rating"],
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "minutes": round((time.time() - start) / 60, 1)})
        self._append_log(row)
        self._save_state()
        self.log(f"  Loop {loop_no} done in {row['minutes']} min. Best is generation "
                 f"{self.state['best_generation']} (rating {self.state['rating']:+.0f}).")

    def run(self, loops: int | None = None, hours: float | None = None) -> None:
        deadline = time.time() + hours * 3600 if hours else None
        done = 0
        try:
            while (loops is None or done < loops) and (deadline is None or time.time() < deadline):
                self.run_loop()
                done += 1
        except KeyboardInterrupt:
            self._save_latest()
            self._save_state()
            self.log("\nStopped. Finished games and training progress are saved; "
                     "run the same command to continue.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the network by self-play.")
    parser.add_argument("--loops", type=int, help="stop after this many loops")
    parser.add_argument("--hours", type=float, help="don't start a new loop after this many hours")
    parser.add_argument("--config", help="use a different config file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    trainer = Trainer(cfg)
    print(f"Training on {trainer.device}. Loop {trainer.state['loop'] + 1} is next; "
          f"best is generation {trainer.state['best_generation']}. Press Ctrl+C to stop safely.")
    trainer.run(args.loops, args.hours)


if __name__ == "__main__":
    main()
