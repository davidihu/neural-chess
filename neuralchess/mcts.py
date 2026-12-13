"""Monte Carlo Tree Search (MCTS): how the AI thinks ahead.

The network alone gives a quick "gut feeling" about a position. The search
checks that feeling by building a tree of possible continuations:

  1. SELECT   Start at the current position. At each step pick the move with
              the best PUCT score (below), walking down the tree until reaching
              a position nobody has looked at yet.
  2. EVALUATE Ask the network about that new position: move priors + win/draw/loss.
  3. BACKUP   Walk back up the path, adding the position's value to every move
              on the way (flipping sign each step, since a good position for
              me is a bad one for you).

Repeat a few hundred times. The move that got VISITED most is the choice:
visits pile up on moves that keep looking good after a closer look.

PUCT SCORE (how a move is picked at each step)
----------------------------------------------
    score = Q + c_puct * P * sqrt(N_parent) / (1 + N)

  Q  average result of this move so far (exploitation: "it's been good")
  P  the network's prior for this move    (the gut feeling)
  N  how often this move was visited      (rarely-tried moves get a bonus)

Early on, P drives the choice; as visits pile up, Q takes over.

VALUES are always in [-1, 1]: win probability minus loss probability.
Every number stored on a move is from the point of view of the player who
makes that move.

BATCHING
--------
Asking the network one position at a time wastes the GPU. Instead we select
several leaves, then evaluate them together. "Virtual loss" makes this work:
while a leaf is waiting for its evaluation, its path is temporarily counted as
a loss, so the next selection in the batch tends to explore somewhere else.
"""

from __future__ import annotations

import math

import chess
import numpy as np

from .encoding import board_to_planes, legal_moves_with_indices
from .network import Evaluator

VIRTUAL_LOSS = 1.0


class Node:
    """One position in the search tree.

    Statistics are kept per MOVE (edge) in numpy arrays, so picking the best
    move is one vectorised calculation instead of a Python loop.
    """

    __slots__ = ("moves", "priors", "visits", "value_sum", "children",
                 "terminal_value", "pending")

    def __init__(self):
        self.moves: list[chess.Move] | None = None   # None until expanded
        self.priors: np.ndarray | None = None        # P per move
        self.visits: np.ndarray | None = None        # N per move
        self.value_sum: np.ndarray | None = None     # W per move (Q = W / N)
        self.children: list[Node | None] | None = None
        # If the game is over at this position: the result for the side to move.
        self.terminal_value: float | None = None
        self.pending = False                          # waiting for the network

    @property
    def expanded(self) -> bool:
        return self.moves is not None

    def expand(self, moves: list[chess.Move], priors: np.ndarray) -> None:
        n = len(moves)
        self.moves = moves
        self.priors = priors.astype(np.float64)
        self.visits = np.zeros(n, dtype=np.float64)
        self.value_sum = np.zeros(n, dtype=np.float64)
        self.children = [None] * n
        self.pending = False


def terminal_value(board: chess.Board, moves: list[chess.Move]) -> float | None:
    """If the game is over, the result for the side to move (-1 loss, 0 draw); else None.

    Inside the search a third repetition counts as a draw, as does the
    50-move rule, even though in a real game a player must claim these.
    """
    if not moves:
        return -1.0 if board.is_check() else 0.0          # checkmate / stalemate
    if board.is_insufficient_material() or board.halfmove_clock >= 100:
        return 0.0
    if board.is_repetition(3):
        return 0.0
    return None


class MCTS:
    """A search tree rooted at the current game position.

    Typical use, once per move:
        mcts.search(simulations)
        move = mcts.choose_move(temperature)
        mcts.advance(move)        # keeps the relevant part of the tree
    """

    def __init__(self, evaluator: Evaluator, board: chess.Board, cfg: dict):
        self.evaluator = evaluator
        self.board = board.copy(stack=True)   # our own copy; we push/pop on it
        self.c_puct = cfg["c_puct"]
        self.fpu_reduction = cfg["fpu_reduction"]
        self.batch_size = cfg["batch_size"]
        self.dirichlet_alpha = cfg["dirichlet_alpha"]
        self.dirichlet_epsilon = cfg["dirichlet_epsilon"]
        self.root = Node()
        self.root_wdl: np.ndarray | None = None   # the network's raw win/draw/loss at the root
        self._root_noised = False

    # -- public API ----------------------------------------------------------

    def search(self, simulations: int, add_noise: bool = False) -> None:
        """Grow the tree until the root has `simulations` visits in total."""
        run_searches([(self, simulations, add_noise)])

    def needs_more(self, simulations: int) -> bool:
        """True until the root is expanded and has `simulations` visits."""
        return not self.root.expanded or self.root.visits.sum() < simulations

    def collect_leaves(self, simulations: int, add_noise: bool = False) -> list[tuple]:
        """Select up to batch_size new positions that need the network.

        Returns a list of pending items; hand their planes to the network, then
        give the results back with apply_evaluations(). Leaves where the game is
        over are backed up immediately and never returned.
        """
        if not self.root.expanded:
            return self._root_leaf()
        if add_noise and not self._root_noised:
            self._add_dirichlet_noise()
        wanted = min(self.batch_size, int(simulations - self.root.visits.sum()))
        return self._select_leaves(max(wanted, 1))

    def apply_evaluations(self, pending: list[tuple], priors: list[np.ndarray],
                          wdl: np.ndarray) -> None:
        """Expand each pending leaf with the network's answer and back its value up."""
        for (path, leaf, _, moves, _), pr, w in zip(pending, priors, wdl):
            leaf.expand(moves, pr)
            if leaf is self.root:
                self.root_wdl = w
            self._backup(path, float(w[0] - w[2]))   # value = P(win) - P(loss)

    def policy(self) -> tuple[list[chess.Move], np.ndarray]:
        """Moves at the root and the share of visits each got (the training target)."""
        visits = self.root.visits
        return self.root.moves, visits / visits.sum()

    def choose_move(self, temperature: float = 0.0, rng: np.random.Generator | None = None
                    ) -> chess.Move:
        """Pick a move from the root visit counts.

        temperature 0  -> the most-visited move (ties broken at random)
        temperature 1  -> random, in proportion to visits (more variety)
        """
        rng = rng or np.random.default_rng()
        visits = self.root.visits
        if temperature <= 1e-6:
            best = np.flatnonzero(visits == visits.max())
            return self.root.moves[int(rng.choice(best))]
        weights = visits ** (1.0 / temperature)
        return self.root.moves[int(rng.choice(len(visits), p=weights / weights.sum()))]

    def root_value(self) -> float:
        """Search's estimate for the side to move, in [-1, 1] (win minus loss)."""
        n = self.root.visits.sum()
        return float(self.root.value_sum.sum() / n) if n else 0.0

    def advance(self, move: chess.Move) -> None:
        """Play a move: the matching subtree becomes the new root (work is reused)."""
        child = None
        if self.root.expanded:
            i = self.root.moves.index(move)
            child = self.root.children[i]
        self.board.push(move)
        self.root = child if (child is not None and not child.pending) else Node()
        self.root_wdl = None
        self._root_noised = False

    # -- internals -------------------------------------------------------------

    def _root_leaf(self) -> list[tuple]:
        """The root itself is the first position the network must see."""
        if self.root.pending:
            return []
        moves, indices = legal_moves_with_indices(self.board)
        if terminal_value(self.board, moves) is not None:
            raise ValueError("search called on a finished game")
        self.root.pending = True
        return [([], self.root, board_to_planes(self.board), moves, indices)]

    def _add_dirichlet_noise(self) -> None:
        noise = np.random.default_rng().dirichlet([self.dirichlet_alpha] * len(self.root.moves))
        eps = self.dirichlet_epsilon
        self.root.priors = (1 - eps) * self.root.priors + eps * noise
        self._root_noised = True

    def _select_index(self, node: Node) -> int:
        """The move with the highest PUCT score at this node."""
        n_parent = node.visits.sum()
        visited = node.visits > 0
        q = np.empty_like(node.value_sum)
        q[visited] = node.value_sum[visited] / node.visits[visited]
        # First play urgency: an unvisited move is assumed a bit worse than the
        # average of what has been tried here so far.
        parent_q = node.value_sum.sum() / n_parent if n_parent else 0.0
        q[~visited] = parent_q - self.fpu_reduction
        u = self.c_puct * node.priors * math.sqrt(n_parent + 1) / (1 + node.visits)
        return int(np.argmax(q + u))

    def _select_leaves(self, size: int) -> list[tuple]:
        pending = []   # (path, leaf node, planes, moves, indices)

        for _ in range(size):
            path: list[tuple[Node, int]] = []
            node = self.root
            pushed = 0
            collided = False
            leaf_result = None   # ("terminal", value) or ("eval", leaf, planes, moves, indices)

            while True:
                i = self._select_index(node)
                path.append((node, i))
                node.visits[i] += 1                  # virtual loss: count the visit now ...
                node.value_sum[i] -= VIRTUAL_LOSS    # ... and pretend it lost, for now
                self.board.push(node.moves[i])
                pushed += 1

                child = node.children[i]
                if child is None:
                    child = Node()
                    node.children[i] = child
                    moves, indices = legal_moves_with_indices(self.board)
                    tv = terminal_value(self.board, moves)
                    if tv is not None:
                        child.terminal_value = tv
                        leaf_result = ("terminal", tv)
                    else:
                        child.pending = True
                        leaf_result = ("eval", child, board_to_planes(self.board), moves, indices)
                    break
                if child.terminal_value is not None:
                    leaf_result = ("terminal", child.terminal_value)
                    break
                if child.pending:
                    collided = True                  # another path in this batch already waits here
                    break
                node = child

            for _ in range(pushed):
                self.board.pop()

            if collided:
                self._undo_virtual_loss(path)
                break
            if leaf_result[0] == "terminal":
                self._backup(path, leaf_result[1])
            else:
                _, leaf, planes, moves, indices = leaf_result
                pending.append((path, leaf, planes, moves, indices))
        return pending

    @staticmethod
    def _backup(path: list[tuple[Node, int]], leaf_value: float) -> None:
        """Add a leaf's value to every move on the path, flipping sign each step.

        leaf_value is for the side to move AT the leaf; the move that led there
        was made by the other side, so it receives -leaf_value.
        """
        value = -leaf_value
        for node, i in reversed(path):
            node.value_sum[i] += value + VIRTUAL_LOSS   # remove the virtual loss, add the real result
            value = -value

    @staticmethod
    def _undo_virtual_loss(path: list[tuple[Node, int]]) -> None:
        for node, i in path:
            node.visits[i] -= 1
            node.value_sum[i] += VIRTUAL_LOSS


def run_searches(jobs: list[tuple[MCTS, int, bool]]) -> None:
    """Search many trees at once, sharing network calls between them.

    jobs: (tree, simulations, add_noise) per tree. Each round, every unfinished
    tree contributes a few leaves; all leaves that use the same network are
    evaluated in ONE call. With 32 games x 8 leaves, that's batches of 256
    positions -- enough to keep a GPU busy.
    """
    active = [job for job in jobs if job[0].needs_more(job[1])]
    while active:
        by_evaluator: dict[int, list] = {}
        for tree, sims, noise in active:
            pending = tree.collect_leaves(sims, noise)
            if pending:
                by_evaluator.setdefault(id(tree.evaluator), []).append((tree, pending))

        for groups in by_evaluator.values():
            evaluator = groups[0][0].evaluator
            planes = [p[2] for _, pend in groups for p in pend]
            indices = [p[4] for _, pend in groups for p in pend]
            priors, wdl = evaluator.evaluate(planes, indices)
            start = 0
            for tree, pend in groups:
                end = start + len(pend)
                tree.apply_evaluations(pend, priors[start:end], wdl[start:end])
                start = end

        active = [job for job in active if job[0].needs_more(job[1])]
