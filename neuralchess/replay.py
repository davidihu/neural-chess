"""The replay buffer: the recent self-play positions the network learns from.

Self-play writes games to data/ as compressed .npz "chunks". The buffer loads
the NEWEST chunks until it holds `window` positions. Older positions were
played by weaker networks, so they are left out (and can be deleted).

Training draws random batches from the buffer. Random order matters: positions
from one game are very similar, and learning from them in sequence would make
the network over-fit to that one game.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .encoding import PLANE_FIFTY_MOVE, POLICY_SIZE


def chunk_files(data_dir: Path) -> list[Path]:
    """All finished chunk files, newest first (file names start with a timestamp)."""
    files = [p for p in Path(data_dir).glob("*.npz") if not p.name.endswith(".tmp.npz")]
    return sorted(files, key=lambda p: p.name, reverse=True)


class ReplayBuffer:
    def __init__(self, data_dir: Path, window: int, delete_old: bool = False):
        self.planes_list, self.halfmove_list, self.wdl_list = [], [], []
        self.pol_idx_list, self.pol_prob_list, self.offsets_list = [], [], []
        count = 0
        for i, path in enumerate(chunk_files(data_dir)):
            if count >= window:
                if delete_old:
                    path.unlink(missing_ok=True)
                continue
            with np.load(path) as d:
                self.planes_list.append(d["planes"])
                self.halfmove_list.append(d["halfmove"])
                self.wdl_list.append(d["wdl"])
                self.pol_idx_list.append(d["policy_idx"])
                self.pol_prob_list.append(d["policy_prob"])
                self.offsets_list.append(d["policy_offsets"])
            count += len(self.wdl_list[-1])
        self._merge()

    def _merge(self) -> None:
        if not self.wdl_list:
            self.size = 0
            return
        self.planes = np.concatenate(self.planes_list)
        self.halfmove = np.concatenate(self.halfmove_list)
        self.wdl = np.concatenate(self.wdl_list).astype(np.int64)
        self.pol_idx = np.concatenate(self.pol_idx_list).astype(np.int64)
        self.pol_prob = np.concatenate(self.pol_prob_list).astype(np.float32)
        # Rebase each chunk's offsets so they index into the merged policy arrays.
        offsets, base = [np.zeros(1, dtype=np.int64)], 0
        for off in self.offsets_list:
            offsets.append(off[1:] + base)
            base += off[-1]
        self.offsets = np.concatenate(offsets)
        self.size = len(self.wdl)
        del self.planes_list, self.halfmove_list, self.wdl_list
        del self.pol_idx_list, self.pol_prob_list, self.offsets_list

    def sample(self, batch_size: int, rng: np.random.Generator
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """A random batch: (planes float32 (B,20,8,8), policy targets (B,4672), wdl class (B,))."""
        rows = rng.integers(0, self.size, size=batch_size)
        x = self.planes[rows].astype(np.float32)
        x[:, PLANE_FIFTY_MOVE] = (np.minimum(self.halfmove[rows], 100) / 100.0)[:, None, None]

        policy = np.zeros((batch_size, POLICY_SIZE), dtype=np.float32)
        starts, ends = self.offsets[rows], self.offsets[rows + 1]
        lengths = ends - starts
        batch_pos = np.repeat(np.arange(batch_size), lengths)
        flat = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends)])
        policy[batch_pos, self.pol_idx[flat]] = self.pol_prob[flat]
        policy /= policy.sum(axis=1, keepdims=True)   # float16 storage can drift a little from 1
        return x, policy, self.wdl[rows]
