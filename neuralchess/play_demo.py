"""Milestone 1 demo: the AI plays one game against itself in the terminal.

    python -m neuralchess.play_demo                  # 50 simulations per move
    python -m neuralchess.play_demo --sims 200 --show-board

Uses models/best.pt if it exists; otherwise a brand-new untrained network,
which plays legal but essentially random chess. That's expected: it hasn't
learned anything yet. Milestone 2 adds the training that changes that.
"""

from __future__ import annotations

import argparse
import time

import chess
import chess.pgn
import torch

from .config import MODELS_DIR, load_config, pick_device
from .mcts import MCTS
from .network import ChessNet, Evaluator, load_checkpoint


def play_self_game(evaluator: Evaluator, mcts_cfg: dict, simulations: int,
                   max_plies: int = 400, temperature: float = 0.0,
                   on_move=None) -> chess.Board:
    """Play one game, both sides using the same search. Returns the final board."""
    mcts = MCTS(evaluator, chess.Board(), mcts_cfg)
    while not mcts.board.is_game_over(claim_draw=True) and len(mcts.board.move_stack) < max_plies:
        mcts.search(simulations)
        move = mcts.choose_move(temperature)
        if on_move:
            on_move(mcts, move)
        mcts.advance(move)
    return mcts.board


def build_evaluator(cfg: dict) -> tuple[Evaluator, str]:
    device = pick_device(cfg.get("device", "auto"))
    best = MODELS_DIR / "best.pt"
    if best.exists():
        net, meta = load_checkpoint(best, device)
        label = f"models/best.pt (generation {meta.get('generation', '?')})"
    else:
        net = ChessNet(cfg["network"]["blocks"], cfg["network"]["channels"])
        label = "a new, untrained network"
    return Evaluator(net, device), f"{label} on {device}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch the AI play itself once.")
    parser.add_argument("--sims", type=int, default=50, help="simulations per move")
    parser.add_argument("--max-plies", type=int, default=400, help="stop after this many half-moves")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--show-board", action="store_true", help="print the board after each move")
    args = parser.parse_args()

    cfg = load_config()
    torch.set_grad_enabled(False)
    evaluator, label = build_evaluator(cfg)
    print(f"Playing with {label}, {args.sims} simulations per move.\n")

    def on_move(mcts: MCTS, move: chess.Move) -> None:
        ply = len(mcts.board.move_stack)
        san = mcts.board.san(move)
        prefix = f"{ply // 2 + 1}." if ply % 2 == 0 else f"{ply // 2 + 1}..."
        print(f"{prefix:<6}{san:<8} eval {mcts.root_value():+.2f}")
        if args.show_board:
            b = mcts.board.copy()
            b.push(move)
            print(b, "\n")

    start = time.time()
    board = play_self_game(evaluator, cfg["mcts"], args.sims, args.max_plies,
                           args.temperature, on_move)
    elapsed = time.time() - start

    outcome = board.outcome(claim_draw=True)
    result = outcome.result() if outcome else "*"
    reason = outcome.termination.name.replace("_", " ").lower() if outcome else "move limit"
    print(f"\nResult: {result} ({reason}) after {len(board.move_stack)} half-moves, "
          f"{elapsed:.1f}s ({len(board.move_stack) / elapsed:.1f} moves/s)\n")
    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = "Neural Chess self-play demo"
    game.headers["Result"] = result   # from_board() ignores draws that must be claimed
    print(game)


if __name__ == "__main__":
    main()
