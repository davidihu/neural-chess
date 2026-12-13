# Neural Chess

A chess AI that taught itself to play, AlphaZero-style, plus a browser game
for playing against it. It started knowing only the rules and learned
everything else from about 64,000 games against itself, trained on a single
GTX 1080 Ti.

![Playing Neural Chess in the browser](docs/screenshot.png)

- **Self-taught:** no human games, no opening book, no hand-written chess
  knowledge. A neural network and a tree search improve each other through
  self-play reinforcement learning.
- **Play it in your browser** on Windows or Linux. No GPU or Python experience
  needed: the launcher sets everything up.
- **Train it further** with one command. Stop with Ctrl+C and resume any time.

## Results

Every promoted network plays two fixed opponents that never change: one that
picks random moves, and one that greedily grabs material (and takes mate in
one). Scores are out of 20 games; a draw counts as half.

| Generation | vs random | vs material |
| --- | --- | --- |
| 1 | 78% | 15% |
| 11 | 92% | 42% |
| 34 | 98% | 65% |
| 116 | 95% | 72% |
| **161 (best)** | **98%** | **85%** (14 wins, 6 draws, 0 losses) |

Head to head against generation 64 (40 games each): generation 101 scored
+53 Elo, generation 116 +70 Elo, generation 161 **+117 Elo**.

In human terms it's a beginner-to-casual player: it keeps its material,
punishes blunders and finds short tactics, but has little long-term plan.
That's expected for a small network (about 560,000 parameters) and a few
days of training on one GPU. The full training record is in
[`logs/training_log.csv`](logs/training_log.csv).

## Play it

You need a Windows 10/11 or Linux (Mint, Ubuntu) computer, about 1.5 GB of
disk space, and an internet connection for the first start. No GPU needed.

**Get the code:** click the green **Code** button above, then **Download ZIP**,
and unzip it somewhere easy to find. (Or `git clone` it.)

### Windows

1. **Install Python 3.13** (once): open the
   [Python 3.13.17 page](https://www.python.org/downloads/release/python-31317/),
   download **Windows installer (64-bit)** from the Files table, run it and
   click **Install Now**.
2. **Double-click `play.bat`** in the project folder. If Windows says
   "Windows protected your PC", click **More info**, then **Run anyway**.
3. The first start downloads what the game needs (about 300 MB, a few
   minutes). Then your browser opens the game at http://localhost:8000.

Keep the black window open while you play; closing it stops the game.

### Linux (Mint, Ubuntu)

```bash
sudo apt install python3-venv python3-pip   # once
cd path/to/neural-chess
bash play.sh
```

The first start downloads what the game needs, then your browser opens the
game at http://localhost:8000. Press Ctrl+C in the terminal to stop it.

### Playing

- **New game:** choose your color, **Casual** (instant, a little random) or
  **Full** (about a second per move, its best play), and which network
  generation to play.
- **Move** by clicking a piece and then its target square, or by dragging.
- **The Position panel** and the bar beside the board show the AI's own
  estimate of each side's winning chances, plus the material count.
- **Undo** takes back one turn; **Save** / **Load** keep named games as
  standard PGN files in `saves/`. The current game also saves itself after
  every move and resumes when you restart.

**Troubleshooting:** if the browser doesn't open, go to
http://localhost:8000 yourself. If setup stops partway, delete the hidden
`.venv` folder and run the launcher again. If port 8000 is busy, run
`play.bat --port 8001` (or `bash play.sh --port 8001`).

## How it works

```
position ──► neural network ──► move priors + win/draw/loss
                 ▲                        │
                 │                        ▼
           training ◄── self-play ◄── tree search (MCTS) picks moves
```

1. **Encoding:** a position becomes 20 planes of 8×8 (pieces, castling,
   en passant, repetition), always seen from the side to move. Each move maps
   to one of 4,672 slots (AlphaZero's 8×8×73 layout).
2. **Network:** a residual CNN (6 blocks × 64 channels) with two heads: a
   policy head scoring every move, and a value head giving win / draw / loss.
3. **Search:** Monte Carlo Tree Search with the PUCT rule looks ahead, guided
   by the network. Positions are evaluated in batches across many games at
   once to keep the GPU busy.
4. **Self-play loop:** the best network plays itself; a training network
   learns to predict the search's move choices and the games' results; the
   candidate replaces the best network only if it wins a match against it.

[`docs/TRAINING.md`](docs/TRAINING.md) covers training in detail, including
what went wrong along the way and how it was fixed.

## Train it yourself

With an NVIDIA GPU (CPU works too, just slower):

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m pytest -q
python -m neuralchess.train --hours 8
```

The `cu126` build supports older cards such as the GTX 1080 Ti; for RTX
20-series or newer, plain `pip install torch==2.14.1` works. Training
continues from `models/best.pt` if it's there, or starts from scratch if you
delete the `models` folder.

Other commands:

| Command | What it does |
| --- | --- |
| `python -m neuralchess.server` | Play in the browser |
| `python -m neuralchess.train --loops 5` | Train for a fixed number of loops |
| `python -m neuralchess.plot_log` | Chart progress from the training log |
| `python -m neuralchess.evaluate --model models/gen_0161.pt --opponent material` | Play a match and report the score |
| `python -m neuralchess.play_demo --show-board` | Watch the AI play itself in the terminal |
| `python -m neuralchess.make_package best.pt` | Build a small play-only zip to share |

All settings live in [`config.yaml`](config.yaml), with comments.

## Project layout

| Path | What it is |
| --- | --- |
| `neuralchess/encoding.py` | Board → network input planes; move ↔ policy slot |
| `neuralchess/network.py` | The residual network, checkpoints, batched evaluation |
| `neuralchess/mcts.py` | Monte Carlo Tree Search (PUCT, virtual loss, tree reuse) |
| `neuralchess/selfplay.py` | Self-play games in parallel worker processes |
| `neuralchess/replay.py` | Replay buffer of recent positions |
| `neuralchess/train.py` | The training loop |
| `neuralchess/evaluate.py` | Matches, yardstick players, Elo |
| `neuralchess/server.py` | Game server (FastAPI) |
| `web/` | The browser page (plain HTML, CSS and JavaScript) |
| `models/best.pt` | The strongest network (generation 161) |
| `logs/training_log.csv` | One row per training loop |
| `tests/` | Automated tests (`pytest`) |

## About this project

Built over a few days as a learning exercise in deep reinforcement learning,
and as a test of AI-assisted development: the design, code and tests were
written together with Claude (Anthropic's Claude Opus 5.5).

Piece images come from the python-chess library (original design by Colin
M.L. Burnett). Chess rules by [python-chess](https://github.com/niklasf/python-chess).
