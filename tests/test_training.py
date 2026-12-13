import csv
import json

import chess
import numpy as np
import torch

from neuralchess.encoding import POLICY_SIZE
from neuralchess.evaluate import material_player, play_match, random_player
from neuralchess.network import ChessNet, Evaluator, save_checkpoint
from neuralchess.replay import ReplayBuffer, chunk_files
from neuralchess.selfplay import DRAW, LOSS, WIN, run_selfplay
from neuralchess.train import Trainer


def _tiny_checkpoint(path):
    torch.manual_seed(0)
    save_checkpoint(ChessNet(1, 8), path, generation=0)


def test_selfplay_writes_games_the_buffer_can_read(tmp_path, tiny_cfg):
    model = tmp_path / "net.pt"
    _tiny_checkpoint(model)
    stats = run_selfplay(tiny_cfg, model, tmp_path / "data", 5, "cpu", tag="t")
    assert len(stats) == 5
    assert len(chunk_files(tmp_path / "data")) == 3            # flush_every=2 -> 2 + 2 + 1

    buf = ReplayBuffer(tmp_path / "data", window=10_000)
    assert buf.size == sum(s["positions"] for s in stats)
    x, pol, wdl = buf.sample(32, np.random.default_rng(0))
    assert x.shape == (32, 20, 8, 8)
    assert pol.shape == (32, POLICY_SIZE) and np.allclose(pol.sum(axis=1), 1, atol=1e-4)
    assert set(np.unique(wdl)) <= {WIN, DRAW, LOSS}


def test_value_targets_follow_the_result():
    """In a decisive game, the winner's positions are WIN and the loser's LOSS."""
    from neuralchess.selfplay import SelfPlayGame, games_to_arrays

    class FakeGame:
        result = 1   # white won
        records = [(np.zeros((20, 8, 8), np.uint8), 0, np.array([0], np.int16),
                    np.array([1.0], np.float16), turn) for turn in (chess.WHITE, chess.BLACK)]

    arrays = games_to_arrays([FakeGame()])
    assert arrays["wdl"].tolist() == [WIN, LOSS]


def test_buffer_window_keeps_only_newest(tmp_path, tiny_cfg):
    model = tmp_path / "net.pt"
    _tiny_checkpoint(model)
    run_selfplay(tiny_cfg, model, tmp_path / "data", 4, "cpu", tag="t")
    files_before = len(chunk_files(tmp_path / "data"))
    buf = ReplayBuffer(tmp_path / "data", window=1, delete_old=True)
    assert buf.size >= 1
    assert len(chunk_files(tmp_path / "data")) == 1 < files_before


def test_yardstick_players_and_match():
    rng = np.random.default_rng(0)
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    assert material_player(board, rng) == chess.Move.from_uci("a1a8")   # takes mate in one
    board = chess.Board("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")
    assert material_player(board, rng) == chess.Move.from_uci("d1d5")   # grabs the queen
    r = play_match(material_player, random_player, games=4, simulations=1, mcts_cfg={},
                   max_plies=100)
    assert r["games"] == 4 and r["wins"] + r["draws"] + r["losses"] == 4


def test_full_training_loop_and_resume(tmp_path, tiny_cfg):
    dirs = dict(models_dir=tmp_path / "models", data_dir=tmp_path / "data",
                logs_dir=tmp_path / "logs", log=lambda *_: None)
    trainer = Trainer(tiny_cfg, **dirs)
    trainer.run(loops=2)

    state = json.loads((tmp_path / "models" / "state.json").read_text())
    assert state["loop"] == 2
    assert (tmp_path / "models" / "latest.pt").exists()
    rows = list(csv.DictReader(open(tmp_path / "logs" / "training_log.csv")))
    assert [r["loop"] for r in rows] == ["1", "2"]
    trained = [r for r in rows if r["policy_loss"]]
    assert trained and all(r["promoted"] == "1" for r in trained)   # threshold 0 in tiny_cfg
    assert (tmp_path / "models" / f"gen_{int(trained[-1]['loop']):04d}.pt").exists()

    # A new Trainer picks up where the last one stopped.
    again = Trainer(tiny_cfg, **dirs)
    assert again.state["loop"] == 2
    again.run(loops=1)
    assert json.loads((tmp_path / "models" / "state.json").read_text())["loop"] == 3


def test_selfplay_with_two_worker_processes(tmp_path, tiny_cfg):
    tiny_cfg["selfplay"]["workers"] = 2
    model = tmp_path / "net.pt"
    _tiny_checkpoint(model)
    stats = run_selfplay(tiny_cfg, model, tmp_path / "data", 4, "cpu", tag="t")
    assert len(stats) == 4
    assert ReplayBuffer(tmp_path / "data", 10_000).size == sum(s["positions"] for s in stats)
