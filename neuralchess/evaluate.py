"""Matches: is the new network better than the old one? Better than a baseline?

GATING MATCH
  After training, the candidate network plays the current best. It must score
  at least `promote_threshold` (e.g. 55%) to become the new best. Score =
  wins + half the draws, divided by games. Colors alternate every game.

YARDSTICKS
  "I beat the previous version" can go in circles (A beats B, B beats C,
  C beats A). So each new best also plays two fixed opponents that never change:
    * random:   picks any legal move
    * material: grabs material greedily (one move deep), takes mate in one
  Rising scores against these show real, absolute progress.

ELO
  A score is turned into a rating difference with the standard Elo formula:
  score 0.5 -> 0, 0.64 -> +100, 0.76 -> +200, 0.91 -> +400.

To vary the games, both sides pick moves somewhat randomly for the first few
half-moves; after that they always play their best move.

Run by hand, e.g.:
    python -m neuralchess.evaluate --opponent random --games 20
    python -m neuralchess.evaluate --model models/gen_0005.pt --opponent models/best.pt
"""

from __future__ import annotations

import argparse
import math

import chess
import numpy as np
import torch

from .config import MODELS_DIR, load_config, pick_device
from .mcts import MCTS, run_searches
from .network import Evaluator, load_checkpoint

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5,
                chess.QUEEN: 9, chess.KING: 0}


# ----------------------------------------------------------------------------
# The two fixed yardstick players
# ----------------------------------------------------------------------------

def random_player(board: chess.Board, rng: np.random.Generator) -> chess.Move:
    moves = list(board.legal_moves)
    return moves[int(rng.integers(len(moves)))]


def material_balance(board: chess.Board, color: chess.Color) -> int:
    total = 0
    for piece_type, value in PIECE_VALUES.items():
        total += value * (len(board.pieces(piece_type, color))
                          - len(board.pieces(piece_type, not color)))
    return total


def material_player(board: chess.Board, rng: np.random.Generator) -> chess.Move:
    """Mate in one if possible; otherwise the move that leaves the most material (random tie-break)."""
    me = board.turn
    best_score, best_moves = None, []
    for move in board.legal_moves:
        board.push(move)
        if board.is_checkmate():
            board.pop()
            return move
        score = material_balance(board, me)
        board.pop()
        if best_score is None or score > best_score:
            best_score, best_moves = score, [move]
        elif score == best_score:
            best_moves.append(move)
    return best_moves[int(rng.integers(len(best_moves)))]


SIMPLE_PLAYERS = {"random": random_player, "material": material_player}


# ----------------------------------------------------------------------------
# Matches
# ----------------------------------------------------------------------------

class _MatchGame:
    def __init__(self, a, b, a_is_white: bool, mcts_cfg: dict):
        """a / b: an Evaluator (network player) or a simple player function."""
        self.board = chess.Board()
        self.players = {chess.WHITE: a if a_is_white else b,
                        chess.BLACK: b if a_is_white else a}
        self.a_is_white = a_is_white
        self.trees = {c: MCTS(p, self.board, mcts_cfg)
                      for c, p in self.players.items() if isinstance(p, Evaluator)}
        self.outcome = None

    def a_score(self) -> float:
        """1 if player A won, 0.5 draw, 0 loss."""
        winner = self.outcome.winner if self.outcome else None
        if winner is None:
            return 0.5
        return 1.0 if winner == (chess.WHITE if self.a_is_white else chess.BLACK) else 0.0


def play_match(a, b, games: int, simulations: int, mcts_cfg: dict,
               opening_random_plies: int = 6, max_plies: int = 400,
               concurrency: int = 32, seed: int | None = None) -> dict:
    """Play `games` games between A and B, alternating colors. Returns A's results."""
    rng = np.random.default_rng(seed)
    pending = [_MatchGame(a, b, i % 2 == 0, mcts_cfg) for i in range(games)]
    active: list[_MatchGame] = []
    finished: list[_MatchGame] = []

    while pending or active:
        while pending and len(active) < concurrency:
            active.append(pending.pop())
        # Search for every game whose side to move is a network.
        run_searches([(g.trees[g.board.turn], simulations, False)
                      for g in active if g.board.turn in g.trees])
        for g in active:
            player = g.players[g.board.turn]
            ply = len(g.board.move_stack)
            if g.board.turn in g.trees:
                temperature = 1.0 if ply < opening_random_plies else 0.0
                move = g.trees[g.board.turn].choose_move(temperature, rng)
            else:
                move = player(g.board, rng)
            g.board.push(move)
            for tree in g.trees.values():
                tree.advance(move)
            g.outcome = g.board.outcome(claim_draw=True)
            if g.outcome is not None or len(g.board.move_stack) >= max_plies:
                finished.append(g)
        active = [g for g in active if g not in finished]

    scores = [g.a_score() for g in finished]
    wins, draws = scores.count(1.0), scores.count(0.5)
    score = sum(scores) / len(scores)
    return {"games": len(scores), "wins": wins, "draws": draws,
            "losses": len(scores) - wins - draws, "score": score, "elo": elo_from_score(score)}


def match_mcts_cfg(cfg: dict) -> dict:
    """Search settings for matches: the normal ones, with evaluation's own first-play urgency.

    Matches default to 0 (like self-play). With the play setting (0.25), two
    similar networks that always play their top move tend to steer into the
    same lines and draw by repetition, which hides real differences.
    """
    out = dict(cfg["mcts"])
    out["fpu_reduction"] = cfg.get("evaluation", {}).get("fpu_reduction", 0.0)
    return out


def elo_from_score(score: float) -> float:
    """Elo difference implied by a match score (clamped so 0% / 100% stay finite)."""
    s = min(max(score, 0.01), 0.99)
    return -400.0 * math.log10(1.0 / s - 1.0)


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------

def _load_player(spec: str, device: str):
    if spec in SIMPLE_PLAYERS:
        return SIMPLE_PLAYERS[spec]
    net, _ = load_checkpoint(spec, device)
    return Evaluator(net, device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Play a match and report the score.")
    parser.add_argument("--model", default=str(MODELS_DIR / "best.pt"))
    parser.add_argument("--opponent", default="random",
                        help="'random', 'material', or a path to another checkpoint")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--sims", type=int, default=100)
    args = parser.parse_args()

    cfg = load_config()
    device = pick_device(cfg.get("device", "auto"))
    torch.set_grad_enabled(False)
    a = _load_player(args.model, device)
    b = _load_player(args.opponent, device)
    r = play_match(a, b, args.games, args.sims, match_mcts_cfg(cfg),
                   cfg["evaluation"]["opening_random_plies"], cfg["selfplay"]["max_plies"])
    print(f"{args.model} vs {args.opponent}: +{r['wins']} ={r['draws']} -{r['losses']}  "
          f"score {r['score']:.0%}  (Elo {r['elo']:+.0f})")


if __name__ == "__main__":
    main()
