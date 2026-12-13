import chess
import numpy as np
import torch

from neuralchess.config import load_config
from neuralchess.mcts import MCTS, terminal_value
from neuralchess.network import ChessNet, Evaluator
from neuralchess.play_demo import play_self_game

CFG = load_config()["mcts"]


def tiny_evaluator(seed=0):
    torch.manual_seed(seed)
    return Evaluator(ChessNet(blocks=1, channels=8))


def test_visit_count_matches_simulations():
    mcts = MCTS(tiny_evaluator(), chess.Board(), CFG)
    mcts.search(64)
    assert mcts.root.visits.sum() == 64
    moves, probs = mcts.policy()
    assert len(moves) == 20 and np.isclose(probs.sum(), 1.0)


def test_finds_mate_in_one_even_with_untrained_network():
    """The search alone must spot a mate in one: the network knows nothing yet."""
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")   # Ra8#
    mcts = MCTS(tiny_evaluator(), board, CFG)
    mcts.search(300)
    assert mcts.choose_move(0.0) == chess.Move.from_uci("a1a8")
    assert mcts.root_value() > 0.5


def test_terminal_values():
    mate = chess.Board("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1")    # black is mated
    assert terminal_value(mate, list(mate.legal_moves)) == -1.0
    stalemate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert terminal_value(stalemate, list(stalemate.legal_moves)) == 0.0
    assert terminal_value(chess.Board(), list(chess.Board().legal_moves)) is None


def test_advance_reuses_the_subtree():
    mcts = MCTS(tiny_evaluator(), chess.Board(), CFG)
    mcts.search(100)
    move = mcts.choose_move(0.0)
    i = mcts.root.moves.index(move)
    visits_before = mcts.root.visits[i]
    mcts.advance(move)
    assert mcts.root.visits.sum() == visits_before - 1   # the visit that created the node isn't on any edge
    assert mcts.board.move_stack == [move]


def test_virtual_loss_is_fully_removed():
    """After a search, every edge's sum must be a real value in [-N, N]."""
    mcts = MCTS(tiny_evaluator(), chess.Board(), CFG)
    mcts.search(200)
    stack = [mcts.root]
    while stack:
        node = stack.pop()
        if node.expanded and node.moves:
            assert np.all(np.abs(node.value_sum) <= node.visits + 1e-9)
            stack.extend(c for c in node.children if c is not None)


def test_full_self_play_game_is_legal():
    board = play_self_game(tiny_evaluator(), CFG, simulations=16, max_plies=60, temperature=1.0)
    replay = chess.Board()
    for move in board.move_stack:
        assert move in replay.legal_moves
        replay.push(move)
