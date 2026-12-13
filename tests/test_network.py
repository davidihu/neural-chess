import chess
import numpy as np
import torch

from neuralchess.encoding import POLICY_SIZE, board_to_planes, legal_moves_with_indices
from neuralchess.network import ChessNet, Evaluator, load_checkpoint, save_checkpoint


def test_output_shapes():
    net = ChessNet(blocks=2, channels=16).eval()
    x = torch.randn(5, 20, 8, 8)
    policy, value = net(x)
    assert policy.shape == (5, POLICY_SIZE)
    assert value.shape == (5, 3)


def test_save_and_load_give_identical_outputs(tmp_path):
    net = ChessNet(blocks=2, channels=16).eval()
    path = tmp_path / "net.pt"
    save_checkpoint(net, path, generation=7)
    loaded, meta = load_checkpoint(path)
    loaded.eval()
    x = torch.randn(3, 20, 8, 8)
    with torch.no_grad():
        for a, b in zip(net(x), loaded(x)):
            assert torch.allclose(a, b)
    assert meta["generation"] == 7


def test_evaluator_priors_cover_only_legal_moves():
    ev = Evaluator(ChessNet(blocks=1, channels=8))
    boards = [chess.Board(), chess.Board("8/P6k/8/8/8/8/8/K7 w - - 0 1")]
    planes = [board_to_planes(b) for b in boards]
    indices = [legal_moves_with_indices(b)[1] for b in boards]
    priors, wdl = ev.evaluate(planes, indices)
    for p, idx in zip(priors, indices):
        assert len(p) == len(idx)
        assert np.isclose(p.sum(), 1.0, atol=1e-5)
    assert np.allclose(wdl.sum(axis=1), 1.0, atol=1e-5)
