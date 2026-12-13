"""Self-play: the current best network plays games against itself.

Every position of every game becomes a training example:
  * the position (encoded as planes)
  * the SEARCH's move preferences there (visit shares) -> what the policy should learn
  * the final result of the game, from that position's side to move -> what the value should learn

The search is a bit smarter than the raw network, so training the network to
predict the search's choices makes it stronger; the stronger network then
makes the search stronger, and so on. That loop is the whole idea of AlphaZero.

To see varied positions, self-play:
  * adds Dirichlet noise to the root move priors (tries unexpected moves),
  * picks moves in proportion to visits for the first ~30 half-moves
    (temperature 1), then plays (almost) the best move.

Hopeless games are resigned to save time, but a share of games always play to
the end, to check that resigning was the right call ("false resign" rate).

Many games are played at the same time so the network sees big batches.
On a multi-core machine, several worker processes each run their own set.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import time
from pathlib import Path

import chess
import numpy as np
import torch

from .encoding import PLANE_FIFTY_MOVE, board_to_planes, move_to_index
from .mcts import MCTS, run_searches
from .network import Evaluator, load_checkpoint

WIN, DRAW, LOSS = 0, 1, 2   # value-target classes, from the side to move's view


class SelfPlayGame:
    """One game in progress, plus the training records it produces."""

    def __init__(self, evaluator: Evaluator, mcts_cfg: dict, sp_cfg: dict,
                 rng: np.random.Generator, allow_resign: bool):
        self.mcts = MCTS(evaluator, chess.Board(), mcts_cfg)
        self.cfg = sp_cfg
        self.rng = rng
        self.allow_resign = allow_resign
        self.records = []                     # (planes uint8, halfmove, policy idx, policy probs, turn)
        self.low_value_streak = {chess.WHITE: 0, chess.BLACK: 0}
        self.would_have_resigned = {chess.WHITE: False, chess.BLACK: False}
        self.result: int | None = None        # +1 white won, 0 draw, -1 black won
        self.termination = ""

    @property
    def done(self) -> bool:
        return self.result is not None

    def play_searched_move(self) -> None:
        """Record the position, maybe resign, then play a move. Call after the search."""
        board = self.mcts.board
        turn = board.turn
        moves, probs = self.mcts.policy()

        planes = board_to_planes(board)
        planes[PLANE_FIFTY_MOVE] = 0           # stored separately as a small integer
        idx = np.array([move_to_index(m, turn) for m in moves], dtype=np.int16)
        self.records.append((planes.astype(np.uint8), min(board.halfmove_clock, 255),
                             idx, probs.astype(np.float16), turn))

        # Resignation: the side to move resigns after several clearly lost positions in a row.
        if self.mcts.root_value() < self.cfg["resign_threshold"]:
            self.low_value_streak[turn] += 1
        else:
            self.low_value_streak[turn] = 0
        if self.low_value_streak[turn] >= self.cfg["resign_consecutive"]:
            if self.allow_resign:
                self.result = -1 if turn == chess.WHITE else 1
                self.termination = "resign"
                return
            self.would_have_resigned[turn] = True

        ply = len(board.move_stack)
        temperature = (self.cfg["temperature"] if ply < self.cfg["temperature_plies"]
                       else self.cfg["final_temperature"])
        self.mcts.advance(self.mcts.choose_move(temperature, self.rng))

        outcome = self.mcts.board.outcome(claim_draw=True)
        if outcome is not None:
            self.result = 0 if outcome.winner is None else (1 if outcome.winner else -1)
            self.termination = outcome.termination.name.lower()
        elif len(self.mcts.board.move_stack) >= self.cfg["max_plies"]:
            self.result = 0
            self.termination = "move_cap"

    def false_resign(self) -> bool | None:
        """For a no-resign game: did someone 'want' to resign and then NOT lose?"""
        if self.allow_resign:
            return None
        for color in (chess.WHITE, chess.BLACK):
            if self.would_have_resigned[color]:
                lost = self.result == (-1 if color == chess.WHITE else 1)
                if not lost:
                    return True
        return False if any(self.would_have_resigned.values()) else None

    def stats(self) -> dict:
        return {"plies": len(self.mcts.board.move_stack), "result": self.result,
                "termination": self.termination, "false_resign": self.false_resign(),
                "positions": len(self.records)}


def play_games(evaluator: Evaluator, mcts_cfg: dict, sp_cfg: dict, n_games: int,
               concurrency: int, rng: np.random.Generator, on_finished) -> None:
    """Play n_games, keeping up to `concurrency` in progress at once."""
    started = 0
    active: list[SelfPlayGame] = []
    sims = sp_cfg["simulations"]
    while started < n_games or active:
        while started < n_games and len(active) < concurrency:
            allow_resign = rng.random() >= sp_cfg["no_resign_fraction"]
            active.append(SelfPlayGame(evaluator, mcts_cfg, sp_cfg, rng, allow_resign))
            started += 1
        run_searches([(g.mcts, sims, True) for g in active])
        for g in active:
            g.play_searched_move()
        for g in [g for g in active if g.done]:
            on_finished(g)
        active = [g for g in active if not g.done]


# ----------------------------------------------------------------------------
# Writing games to disk
# ----------------------------------------------------------------------------

def games_to_arrays(games: list[SelfPlayGame]) -> dict[str, np.ndarray]:
    """Pack finished games into flat arrays (one row per position) for np.savez."""
    planes, halfmove, wdl, pol_idx, pol_prob, offsets = [], [], [], [], [], [0]
    for g in games:
        for p, hm, idx, probs, turn in g.records:
            planes.append(p)
            halfmove.append(hm)
            if g.result == 0:
                wdl.append(DRAW)
            else:
                white_won = g.result == 1
                wdl.append(WIN if white_won == (turn == chess.WHITE) else LOSS)
            pol_idx.append(idx)
            pol_prob.append(probs)
            offsets.append(offsets[-1] + len(idx))
    return {
        "planes": np.stack(planes),
        "halfmove": np.array(halfmove, dtype=np.uint8),
        "wdl": np.array(wdl, dtype=np.int8),
        "policy_offsets": np.array(offsets, dtype=np.int64),
        "policy_idx": np.concatenate(pol_idx).astype(np.int16),
        "policy_prob": np.concatenate(pol_prob).astype(np.float16),
    }


def save_chunk(games: list[SelfPlayGame], data_dir: Path, tag: str) -> Path | None:
    if not games or not any(g.records for g in games):
        return None
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{time.time_ns()}_{tag}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **games_to_arrays(games))
    os.replace(tmp, path)       # appears all at once, so a crash never leaves half a file
    return path


# ----------------------------------------------------------------------------
# Running self-play (in this process, or in several worker processes)
# ----------------------------------------------------------------------------

def _selfplay_job(cfg: dict, model_path: str, data_dir: str, n_games: int, device: str,
                  seed: int, tag: str, threads: int, report) -> None:
    """Play n_games and save them in chunks. Used directly or as a worker process."""
    torch.set_num_threads(threads)
    net, _ = load_checkpoint(model_path, device)
    evaluator = Evaluator(net, device)
    sp = cfg["selfplay"]
    mcts_cfg = dict(cfg["mcts"])
    if "fpu_reduction" in sp:
        mcts_cfg["fpu_reduction"] = sp["fpu_reduction"]
    rng = np.random.default_rng(seed)
    unsaved: list[SelfPlayGame] = []

    def on_finished(game: SelfPlayGame) -> None:
        unsaved.append(game)
        report(game.stats())
        if len(unsaved) >= sp["flush_every"]:
            save_chunk(unsaved, Path(data_dir), tag)
            unsaved.clear()

    try:
        play_games(evaluator, mcts_cfg, sp, n_games, sp["concurrent_games"], rng, on_finished)
    except KeyboardInterrupt:
        pass                            # Ctrl+C: keep every finished game (saved just below)
    finally:
        save_chunk(unsaved, Path(data_dir), tag)


def _worker_entry(cfg, model_path, data_dir, n_games, device, seed, tag, threads, q) -> None:
    _selfplay_job(cfg, model_path, data_dir, n_games, device, seed, tag, threads, q.put)
    q.put(None)                          # "this worker is finished"


def run_selfplay(cfg: dict, model_path: Path, data_dir: Path, n_games: int, device: str,
                 tag: str, on_game=None) -> list[dict]:
    """Play n_games of self-play with the network in model_path. Returns per-game stats.

    Ctrl+C stops it cleanly: every finished game is saved.
    """
    workers = max(1, int(cfg["selfplay"]["workers"]))
    stats: list[dict] = []

    def report(s: dict) -> None:
        stats.append(s)
        if on_game:
            on_game(s)

    seed = int(time.time_ns() % 2**31)
    if workers == 1:
        threads = torch.get_num_threads()
        _selfplay_job(cfg, str(model_path), str(data_dir), n_games, device, seed, tag, threads, report)
        return stats

    ctx = mp.get_context("spawn")        # "spawn" works the same on Windows and Linux
    q = ctx.Queue()
    threads = max(1, (os.cpu_count() or 2) // workers)
    shares = [n_games // workers + (1 if i < n_games % workers else 0) for i in range(workers)]
    procs = [ctx.Process(target=_worker_entry,
                         args=(cfg, str(model_path), str(data_dir), shares[i], device,
                               seed + i, f"{tag}_w{i}", threads, q))
             for i in range(workers) if shares[i] > 0]
    for p in procs:
        p.start()
    finished = 0
    try:
        while finished < len(procs):
            try:
                item = q.get(timeout=0.5)
            except queue.Empty:
                if not any(p.is_alive() for p in procs):
                    break
                continue
            if item is None:
                finished += 1
            else:
                report(item)
    except KeyboardInterrupt:
        # Workers got Ctrl+C too; they save their finished games and exit.
        for p in procs:
            p.join(timeout=60)
        raise
    for p in procs:
        p.join()
    failed = [p.exitcode for p in procs if p.exitcode != 0]
    if failed:
        raise RuntimeError(f"{len(failed)} self-play worker(s) crashed (exit codes {failed}); "
                           "see the error printed above.")
    return stats
