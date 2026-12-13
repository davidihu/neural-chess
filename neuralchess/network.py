"""The neural network: looks at a position and gives two answers.

1. POLICY: a score for each of the 4,672 move slots ("which moves look good?").
2. VALUE:  three probabilities -- win, draw, loss -- for the side to move
           ("who is winning?").

SHAPE OF THE NETWORK
--------------------
    planes (20 x 8 x 8)
      -> stem: one 3x3 convolution
      -> N residual blocks (two 3x3 convolutions each, plus a shortcut)
      -> policy head: 73 planes of 8x8 = 4,672 move scores
      -> value head:  3 numbers -> win / draw / loss

A convolution slides a small 3x3 window over the board, so it naturally
learns local patterns (a pawn chain, a pinned piece). Stacking many of them
lets information travel across the whole board. The "residual" shortcut
(adding a block's input to its output) makes deep stacks easy to train.

The policy head ends with 73 planes because that matches the move layout in
encoding.py exactly: plane k, square s  <->  move slot k * 64 + s.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import NUM_PLANES, POLICY_SIZE


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with a shortcut: output = relu(input + f(input))."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class ChessNet(nn.Module):
    def __init__(self, blocks: int = 6, channels: int = 64):
        super().__init__()
        self.blocks_count = blocks
        self.channels = channels

        self.stem = nn.Sequential(
            nn.Conv2d(NUM_PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.tower = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])

        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, 73, 1),   # 73 move kinds per from-square
        )

        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(8 * 64, 128),
            nn.ReLU(),
            nn.Linear(128, 3),            # win, draw, loss (as raw scores)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (batch, 20, 8, 8). Returns (policy logits (batch, 4672), wdl logits (batch, 3))."""
        h = self.tower(self.stem(x))
        policy = self.policy_head(h).flatten(1)         # (batch, 73*64), slot = kind*64 + square
        value = self.value_fc(self.value_conv(h).flatten(1))
        return policy, value


# ----------------------------------------------------------------------------
# Saving and loading
# ----------------------------------------------------------------------------

def save_checkpoint(net: ChessNet, path: Path | str, **metadata) -> None:
    """Save the network's weights, its shape, and any notes (generation, etc.)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "blocks": net.blocks_count,
            "channels": net.channels,
            "state_dict": net.state_dict(),
            "metadata": {"saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), **metadata},
        },
        path,
    )


def load_checkpoint(path: Path | str, device: str = "cpu") -> tuple[ChessNet, dict]:
    """Load a network saved by save_checkpoint. Returns (net, metadata)."""
    data = torch.load(path, map_location=device, weights_only=True)
    net = ChessNet(data["blocks"], data["channels"])
    net.load_state_dict(data["state_dict"])
    net.to(device)
    return net, data.get("metadata", {})


# ----------------------------------------------------------------------------
# Evaluator: the bridge between the search and the network
# ----------------------------------------------------------------------------

class Evaluator:
    """Runs the network on batches of positions, for the search to use.

    The search hands over positions already encoded as planes, plus the policy
    slots of each position's legal moves. The evaluator returns, per position:
      * priors: one probability per legal move (adds up to 1)
      * wdl:    [win, draw, loss] probabilities for the side to move
    Illegal moves never get any probability: we take a softmax over only the
    legal moves' scores.
    """

    def __init__(self, net: ChessNet, device: str = "cpu"):
        self.net = net.to(device)
        self.net.eval()
        self.device = device

    @torch.inference_mode()
    def evaluate(self, planes: list[np.ndarray], legal_indices: list[np.ndarray]
                 ) -> tuple[list[np.ndarray], np.ndarray]:
        x = torch.from_numpy(np.stack(planes)).to(self.device)
        policy_logits, wdl_logits = self.net(x)
        policy_logits = policy_logits.float().cpu().numpy()
        wdl = torch.softmax(wdl_logits.float(), dim=1).cpu().numpy()

        priors = []
        for row, idx in zip(policy_logits, legal_indices):
            if len(idx) == 0:
                priors.append(np.zeros(0, dtype=np.float32))
                continue
            logits = row[idx]
            logits = logits - logits.max()        # for numerical safety before exp
            p = np.exp(logits)
            priors.append((p / p.sum()).astype(np.float32))
        return priors, wdl
