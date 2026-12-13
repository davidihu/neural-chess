import random

import chess
import numpy as np

from neuralchess.encoding import (
    NUM_PLANES, PLANE_EN_PASSANT, PLANE_MY_CASTLE_K, PLANE_MY_PIECES, PLANE_REPETITION,
    PLANE_THEIR_PIECES, PLANE_WHITE_TO_MOVE, POLICY_SIZE, board_to_planes,
    legal_moves_with_indices, move_to_index,
)


def random_positions(n_games=30, max_plies=120, seed=1):
    """Positions from random games, covering castling, promotions, en passant, etc."""
    rng = random.Random(seed)
    for _ in range(n_games):
        board = chess.Board()
        for _ in range(max_plies):
            if board.is_game_over():
                break
            yield board.copy(stack=True)
            board.push(rng.choice(list(board.legal_moves)))


def test_start_position_planes():
    p = board_to_planes(chess.Board())
    assert p.shape == (NUM_PLANES, 8, 8)
    assert p[PLANE_MY_PIECES + 0, 1].sum() == 8           # my pawns on rank 2
    assert p[PLANE_THEIR_PIECES + 0, 6].sum() == 8        # their pawns on rank 7
    assert p[PLANE_MY_PIECES + 5, 0, 4] == 1               # my king on e1
    assert p[PLANE_MY_CASTLE_K].all()
    assert p[PLANE_WHITE_TO_MOVE].all()


def test_black_to_move_is_flipped():
    board = chess.Board()
    board.push_san("e4")
    p = board_to_planes(board)
    assert p[PLANE_MY_PIECES + 0, 1].sum() == 8           # black's pawns now look like "my rank 2"
    assert p[PLANE_THEIR_PIECES + 0, 4, 4] == 1            # white's e4 pawn appears on e5
    assert p[PLANE_MY_PIECES + 5, 0, 4] == 1               # black king appears on e1
    assert not p[PLANE_WHITE_TO_MOVE].any()


def test_en_passant_plane():
    board = chess.Board()
    for san in ["e4", "a6", "e5", "d5"]:
        board.push_san(san)
    p = board_to_planes(board)
    assert p[PLANE_EN_PASSANT].sum() == 1
    assert p[PLANE_EN_PASSANT, 5, 3] == 1                  # d6


def test_repetition_plane():
    board = chess.Board()
    assert not board_to_planes(board)[PLANE_REPETITION].any()
    for san in ["Nf3", "Nf6", "Ng1", "Ng8"]:
        board.push_san(san)
    assert board_to_planes(board)[PLANE_REPETITION].all()


def test_legal_move_indices_unique_and_in_range():
    for board in random_positions():
        moves, idx = legal_moves_with_indices(board)
        assert len(set(idx.tolist())) == len(moves)
        assert idx.min() >= 0 and idx.max() < POLICY_SIZE


def test_mirror_symmetry():
    """A move and its mirror image (with colors swapped) must get the same slot."""
    for board in random_positions(n_games=10):
        mirrored = board.mirror()
        for move in board.legal_moves:
            m2 = chess.Move(chess.square_mirror(move.from_square),
                            chess.square_mirror(move.to_square), move.promotion)
            assert move_to_index(move, board.turn) == move_to_index(m2, mirrored.turn)


def test_promotions_get_distinct_slots():
    board = chess.Board("8/P6k/8/8/8/8/8/K7 w - - 0 1")
    moves, idx = legal_moves_with_indices(board)
    promos = [i for m, i in zip(moves, idx) if m.promotion]
    assert len(promos) == 4 and len(set(promos)) == 4


def test_planes_are_finite_floats():
    for board in random_positions(n_games=5):
        p = board_to_planes(board)
        assert p.dtype == np.float32 and np.isfinite(p).all()
