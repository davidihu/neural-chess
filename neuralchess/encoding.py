"""Translates between chess (python-chess objects) and numbers (for the network).

Two translations live here:

1. BOARD -> PLANES.  The network sees a position as a stack of 8x8 grids
   ("planes"), like 20 transparent overlays on a chessboard. Each plane answers
   one yes/no question per square, e.g. "is there one of MY knights here?".

2. MOVE <-> INDEX.  The network's move output is a list of 4,672 numbers, one
   per possible move. This module decides which number means which move.

THE "ALWAYS WHITE" TRICK
------------------------
The network always looks at the board from the side to move. When it is
black's turn, the board is flipped top-to-bottom and the colors are swapped,
so black's pieces appear as "my" pieces moving up the board. The network
then only has to learn chess from one point of view, which halves what it
must learn. Moves are flipped the same way on the way in and back out.

THE MOVE LAYOUT (AlphaZero's 8x8x73)
------------------------------------
Every move is described as (from-square, kind of move). There are 73 kinds:
  * 56 "queen-like" moves: 8 directions x 1..7 squares. These cover all rook,
    bishop, queen, king and pawn moves, castling (king moves 2 squares) and
    promotion to a queen.
  * 8 knight jumps.
  * 9 under-promotions: pawn moves left-capture / straight / right-capture,
    promoting to a knight, bishop or rook.
index = kind * 64 + from_square, giving 73 * 64 = 4,672 slots. Most slots are
impossible in any position (e.g. a 7-square move off the board); that's fine,
the network just learns to ignore them, and we mask them out anyway.
"""

from __future__ import annotations

import chess
import numpy as np

# ----------------------------------------------------------------------------
# Board -> planes
# ----------------------------------------------------------------------------

NUM_PLANES = 20
PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

# Plane numbers, named so the code below reads clearly.
PLANE_MY_PIECES = 0        # 0..5   my pawn, knight, bishop, rook, queen, king
PLANE_THEIR_PIECES = 6     # 6..11  their pieces, same order
PLANE_REPETITION = 12      # all 1s if this position has occurred before
PLANE_MY_CASTLE_K = 13     # all 1s if I may still castle kingside
PLANE_MY_CASTLE_Q = 14
PLANE_THEIR_CASTLE_K = 15
PLANE_THEIR_CASTLE_Q = 16
PLANE_EN_PASSANT = 17      # a single 1 on the en passant target square
PLANE_FIFTY_MOVE = 18      # every square = halfmove clock / 100
PLANE_WHITE_TO_MOVE = 19   # all 1s if the real side to move is white


def _bitboard_to_grid(mask: int) -> np.ndarray:
    """Turn a python-chess 64-bit square mask into an 8x8 array of 0/1.

    Bit 0 is a1, bit 63 is h8, so row 0 of the result is rank 1.
    """
    as_bytes = np.array([mask], dtype="<u8").view(np.uint8)   # little-endian: byte 0 = a1..h1
    bits = np.unpackbits(as_bytes, bitorder="little")           # bit 0 first
    return bits.reshape(8, 8).astype(np.float32)


def board_to_planes(board: chess.Board) -> np.ndarray:
    """Encode a position as a (20, 8, 8) float32 array, seen from the side to move."""
    white_to_move = board.turn == chess.WHITE
    # Flip so the side to move is always "white" in the encoding (see module docstring).
    b = board if white_to_move else board.mirror()

    planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
    for i, piece_type in enumerate(PIECE_TYPES):
        planes[PLANE_MY_PIECES + i] = _bitboard_to_grid(b.pieces_mask(piece_type, chess.WHITE))
        planes[PLANE_THEIR_PIECES + i] = _bitboard_to_grid(b.pieces_mask(piece_type, chess.BLACK))

    # Repetition must be read from the ORIGINAL board: mirror() drops the move history.
    if board.is_repetition(2):
        planes[PLANE_REPETITION] = 1.0

    if b.has_kingside_castling_rights(chess.WHITE):
        planes[PLANE_MY_CASTLE_K] = 1.0
    if b.has_queenside_castling_rights(chess.WHITE):
        planes[PLANE_MY_CASTLE_Q] = 1.0
    if b.has_kingside_castling_rights(chess.BLACK):
        planes[PLANE_THEIR_CASTLE_K] = 1.0
    if b.has_queenside_castling_rights(chess.BLACK):
        planes[PLANE_THEIR_CASTLE_Q] = 1.0

    if b.ep_square is not None and b.has_legal_en_passant():
        planes[PLANE_EN_PASSANT, chess.square_rank(b.ep_square), chess.square_file(b.ep_square)] = 1.0

    planes[PLANE_FIFTY_MOVE] = min(board.halfmove_clock, 100) / 100.0
    if white_to_move:
        planes[PLANE_WHITE_TO_MOVE] = 1.0
    return planes


# ----------------------------------------------------------------------------
# Move <-> index
# ----------------------------------------------------------------------------

POLICY_SIZE = 73 * 64  # 4,672

# The 8 queen directions as (rank step, file step): N, NE, E, SE, S, SW, W, NW.
QUEEN_DIRECTIONS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
KNIGHT_JUMPS = [(2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)]
UNDERPROMOTION_PIECES = [chess.KNIGHT, chess.BISHOP, chess.ROOK]
UNDERPROMOTION_FILE_STEPS = [-1, 0, 1]   # capture left, straight ahead, capture right

# Kinds 0..55 are queen-like, 56..63 knight, 64..72 under-promotion.
KNIGHT_BASE = 56
UNDERPROMOTION_BASE = 64


def _kind_of(from_sq: int, to_sq: int, promotion: int | None) -> int:
    """Which of the 73 move kinds a move is, in the 'always white' frame."""
    dr = chess.square_rank(to_sq) - chess.square_rank(from_sq)
    df = chess.square_file(to_sq) - chess.square_file(from_sq)

    if promotion in UNDERPROMOTION_PIECES:
        piece_i = UNDERPROMOTION_PIECES.index(promotion)
        step_i = UNDERPROMOTION_FILE_STEPS.index(df)
        return UNDERPROMOTION_BASE + piece_i * 3 + step_i

    if (dr, df) in KNIGHT_JUMPS:
        return KNIGHT_BASE + KNIGHT_JUMPS.index((dr, df))

    # Queen-like: one direction, some distance. (Queen promotions land here too.)
    distance = max(abs(dr), abs(df))
    direction = (dr // distance, df // distance)
    return QUEEN_DIRECTIONS.index(direction) * 7 + (distance - 1)


def move_to_index(move: chess.Move, white_to_move: bool) -> int:
    """The policy slot (0..4671) for a move made by the side to move."""
    from_sq, to_sq = move.from_square, move.to_square
    if not white_to_move:
        # Flip into the "always white" frame, matching board_to_planes.
        from_sq, to_sq = chess.square_mirror(from_sq), chess.square_mirror(to_sq)
    return _kind_of(from_sq, to_sq, move.promotion) * 64 + from_sq


def legal_moves_with_indices(board: chess.Board) -> tuple[list[chess.Move], np.ndarray]:
    """All legal moves in this position, plus each one's policy slot.

    This is how the network's 4,672 outputs get turned back into moves:
    we only ever read the slots that belong to legal moves.
    """
    white_to_move = board.turn == chess.WHITE
    moves = list(board.legal_moves)
    indices = np.fromiter((move_to_index(m, white_to_move) for m in moves),
                          dtype=np.int64, count=len(moves))
    return moves, indices
