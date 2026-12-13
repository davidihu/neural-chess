"""Plot training progress from logs/training_log.csv.

    python -m neuralchess.plot_log          # writes logs/training_progress.png

Four panels: losses, rating, yardstick scores, and how self-play games end.
"""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")    # draw to a file; no window needed
import matplotlib.pyplot as plt

from .config import LOGS_DIR


def _col(rows: list[dict], name: str) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    for r in rows:
        if r.get(name) not in ("", None):
            xs.append(int(r["loop"]))
            ys.append(float(r[name]))
    return xs, ys


def main() -> None:
    path = LOGS_DIR / "training_log.csv"
    if not path.exists():
        print(f"No log yet at {path}. Run some training first.")
        return
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0][0]
    ax.plot(*_col(rows, "policy_loss"), "o-", label="policy loss")
    ax.plot(*_col(rows, "value_loss"), "o-", label="value loss")
    ax.set_title("Training loss (lower is better)")
    ax.legend()

    ax = axes[0][1]
    ax.plot(*_col(rows, "rating"), "o-", color="tab:green")
    ax.set_title("Rating vs generation 0 (Elo, from gating matches)")

    ax = axes[1][0]
    ax.plot(*_col(rows, "vs_random"), "o-", label="vs random")
    ax.plot(*_col(rows, "vs_material"), "o-", label="vs material")
    ax.set_ylim(0, 1)
    ax.set_title("Yardstick scores (1.0 = wins every game)")
    ax.legend()

    ax = axes[1][1]
    for name in ("white_wins", "draws", "black_wins"):
        ax.plot(*_col(rows, name), "o-", label=name.replace("_", " "))
    ax.set_title("How self-play games end")
    ax.legend()

    for a in axes.flat:
        a.set_xlabel("loop")
    fig.tight_layout()
    out = LOGS_DIR / "training_progress.png"
    fig.savefig(out, dpi=100)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
