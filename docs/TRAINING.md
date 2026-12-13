# Training Neural Chess

How the training loop works, how to read its output, and the tuning lessons
from the run that produced generation 161.

## One loop

```bat
python -m neuralchess.train              :: until Ctrl+C
python -m neuralchess.train --loops 10   :: a fixed number of loops
python -m neuralchess.train --hours 8    :: no new loop after 8 hours
```

Each loop does four things:

1. **Self-play.** The best network (`models/best.pt`) plays
   `selfplay.games_per_loop` games against itself. Every position is stored
   with the search's visit shares (the policy target) and, once the game ends,
   its result (the value target).
2. **Replay buffer.** The newest `training.replay_window` positions are loaded
   from `data/`; older files are deleted.
3. **Training.** The training network (`models/latest.pt`) takes
   `training.steps_per_loop` steps on random batches. Policy loss is
   cross-entropy against the visit shares; value loss is cross-entropy against
   win/draw/loss.
4. **Gating.** The trained candidate plays the best network
   (`evaluation.games` games). If it scores at least
   `evaluation.promote_threshold`, it is saved as `models/gen_NNNN.pt`, copied
   to `best.pt`, and plays the two yardstick opponents.

A candidate that isn't promoted isn't thrown away: the training network keeps
its learning and tries again next loop.

**Ctrl+C is always safe.** Finished games, the training network and the loop
counter are saved, and the same command continues. Files are written to a
temporary name and then swapped in, so even a sudden reboot doesn't corrupt
them; only the loop in progress is lost.

## Reading `logs/training_log.csv`

| Column | Meaning |
| --- | --- |
| `best_generation`, `rating` | Current best network, and the sum of the Elo gaps from each gating match. The rating overstates real progress; compare generations directly with `neuralchess.evaluate` instead |
| `white_wins`, `draws`, `black_wins`, `avg_game_plies` | How self-play games ended |
| `resigned`, `false_resign_rate` | Resigned games, and how often a side that "wanted" to resign then didn't lose, measured on games played to the end |
| `policy_loss`, `value_loss` | Average training losses for the loop |
| `candidate_score`, `promoted` | Gating match result |
| `vs_random`, `vs_material` | Yardstick scores after a promotion |
| `minutes` | Loop duration |

`python -m neuralchess.plot_log` draws these as `logs/training_progress.png`.

## Lessons from the run

These are the problems that came up while training generation 1 to 161, in
the order they appeared. The settings in `config.yaml` include all the fixes.

**1. An untrained network shuffles pieces forever.** In the first test runs
every self-play game ended in threefold repetition: with no real preferences,
the network played its top move, which kept moving the same pieces back and
forth. The search's first-play-urgency penalty made it worse by concentrating
visits on a few moves. Fixes: keep choosing moves in proportion to visits for
the whole game (`selfplay.final_temperature: 1.0` at first), and set
`selfplay.fpu_reduction: 0`. About 40% of early games then ended in
checkmate, which gave the value head something to learn from.

**2. Lower the randomness once it's competent.** Once the network was beating
the material yardstick most of the time (around generation 34),
`final_temperature` came down to 0.5, so late-game moves in self-play were
more purposeful.

**3. Plateau, cause one: wrong resignations.** Around loop 85, losses went
flat and promotions nearly stopped. The log showed a `false_resign_rate` of
about 40%: nearly half the games a side resigned would not have been lost.
Those positions were being labelled as losses, teaching the value head wrong
answers. Fix: `no_resign_fraction: 1.0` (no resigning). Games are short enough
that this costs little time.

**4. Plateau, cause two: a learning rate that never came down.** It had been
0.001 since loop 1. Lowering it to 0.0003 let the policy loss drop again.

**5. Plateau, cause three: a gating match too blunt to see small gains.**
With greedy play after a few opening moves, matches between similar networks
were about 85% draws, so a 40-game match at a 55% threshold rarely promoted
anyone, and self-play stayed stuck on an old network. Fixes: 80 games, a 52%
threshold, 12 random opening moves, and the self-play search setting for
matches (`evaluation.fpu_reduction: 0`). Self-play simulations also went from
100 to 200, for better training targets.

After the fixes, promotions resumed and generation 161 scored +117 Elo against
generation 64, compared with +53 for generation 101 before them.

## Speed

On a 6-core CPU with a GTX 1080 Ti, a loop took 11–25 minutes depending on
settings. The GPU sat at about 13% during self-play: the bottleneck is Python
walking the search tree and generating moves on the CPU, not the network.
So:

- `selfplay.workers` matters most. About two-thirds of your cores is a good
  start; check Task Manager and go up if the CPU isn't near 100%.
- A bigger network (`network.blocks`, `network.channels`) would cost little
  extra time on the GPU, but needs a fresh start from generation 0.
- The big speed-up would be moving the search to C++ (e.g. via pybind11).

## GPU notes

The GTX 1080 Ti is a Pascal card (compute capability 6.1). PyTorch's CUDA 12.8
and newer builds no longer support it, so install the CUDA 12.6 build:
`pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126`.
PyTorch 2.14 is the last version published for CUDA 12.6.
