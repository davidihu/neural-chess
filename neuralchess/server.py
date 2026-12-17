"""The game server: lets you play the network in your browser.

    python -m neuralchess.server            # then open http://localhost:8000
    python -m neuralchess.server --no-browser --port 8001

It serves the web page (web/) and a small JSON API the page calls:

    GET  /api/state      the whole game, as the page needs to draw it
    GET  /api/models     networks you can play (best + every saved generation)
    POST /api/new        {color, difficulty, model}  start a game
    POST /api/move       {uci}                       your move
    POST /api/ai-move                                the AI thinks and moves
    POST /api/undo                                   take back your last move + the reply
    POST /api/resign
    GET  /api/saves      saved games
    POST /api/save       {name}
    POST /api/load       {name}

Every answer is the full game state, so the page never has to keep track of
the rules itself: the server (python-chess) is the only judge of what's legal.
The server listens only on this computer (127.0.0.1).
"""

from __future__ import annotations

import argparse
import re
import threading
import time
import webbrowser
from pathlib import Path

import chess
import chess.pgn
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import MODELS_DIR, ROOT, SAVES_DIR, load_config, pick_device
from .encoding import board_to_planes, legal_moves_with_indices
from .evaluate import material_balance
from .mcts import MCTS
from .network import Evaluator, load_checkpoint

WEB_DIR = ROOT / "web"
AUTOSAVE = "autosave"
DIFFICULTIES = ("casual", "full")


class NewGame(BaseModel):
    color: str = "white"          # "white", "black" or "random"
    difficulty: str = "full"
    model: str = ""               # empty = the default network


class MoveIn(BaseModel):
    uci: str


class SaveIn(BaseModel):
    name: str


def default_model(models_dir: Path) -> str | None:
    """best.pt if there is one, else the newest gen_NNNN.pt (a shared copy may have no best.pt)."""
    models_dir = Path(models_dir)
    if (models_dir / "best.pt").exists():
        return "best.pt"
    gens = sorted(models_dir.glob("gen_*.pt"))
    return gens[-1].name if gens else None


class GameSession:
    """One game against the AI, plus everything needed to save, load and undo it."""

    def __init__(self, cfg: dict, models_dir: Path, saves_dir: Path):
        self.cfg = cfg
        self.models_dir = Path(models_dir)
        self.saves_dir = Path(saves_dir)
        self.saves_dir.mkdir(parents=True, exist_ok=True)
        self.device = pick_device(cfg.get("device", "auto"))
        self.lock = threading.Lock()
        self._evaluators: dict[str, tuple[float, Evaluator, dict]] = {}
        self.board = chess.Board()
        self.human_color = chess.WHITE
        self.difficulty = "full"
        self.model = default_model(self.models_dir) or "best.pt"
        self.resigned = False
        self.undo_to: int | None = None     # move-stack length to go back to, if undo is allowed
        self.last_ai_search: dict | None = None

    # -- networks --------------------------------------------------------------

    def list_models(self) -> list[dict]:
        out = []
        best = self.models_dir / "best.pt"
        if best.exists():
            meta = self._evaluator("best.pt")[1]
            out.append({"file": "best.pt",
                        "label": f"Best (generation {meta.get('generation', '?')})"})
        for p in sorted(self.models_dir.glob("gen_*.pt"), reverse=True):
            out.append({"file": p.name, "label": f"Generation {int(p.stem[4:])}"})
        return out

    def _evaluator(self, name: str) -> tuple[Evaluator, dict]:
        """Load a network once; reload it if the file changed (e.g. training promoted a new best)."""
        path = self.models_dir / Path(name).name      # never outside the models folder
        if not path.exists():
            raise HTTPException(404, f"No network file {path.name}. Run training first.")
        mtime = path.stat().st_mtime
        cached = self._evaluators.get(path.name)
        if cached is None or cached[0] != mtime:
            net, meta = load_checkpoint(path, self.device)
            cached = (mtime, Evaluator(net, self.device), meta)
            self._evaluators[path.name] = cached
        return cached[1], cached[2]

    # -- state for the page ----------------------------------------------------

    def game_over(self) -> tuple[bool, str, str]:
        """(over?, result like '1-0', reason in plain words)."""
        if self.resigned:
            winner = "0-1" if self.human_color == chess.WHITE else "1-0"
            return True, winner, "You resigned"
        outcome = self.board.outcome(claim_draw=True)
        if outcome is None:
            return False, "*", ""
        reasons = {
            chess.Termination.CHECKMATE: "Checkmate",
            chess.Termination.STALEMATE: "Stalemate",
            chess.Termination.INSUFFICIENT_MATERIAL: "Draw: insufficient material",
            chess.Termination.THREEFOLD_REPETITION: "Draw: threefold repetition",
            chess.Termination.FIVEFOLD_REPETITION: "Draw: fivefold repetition",
            chess.Termination.FIFTY_MOVES: "Draw: 50-move rule",
            chess.Termination.SEVENTYFIVE_MOVES: "Draw: 75-move rule",
        }
        return True, outcome.result(), reasons.get(outcome.termination, "Game over")

    def strength(self) -> dict:
        """How the AI judges the current position, as win/draw/loss % for WHITE."""
        over, result, _ = self.game_over()
        if over:
            w = {"1-0": (1.0, 0.0, 0.0), "0-1": (0.0, 0.0, 1.0)}.get(result, (0.0, 1.0, 0.0))
        else:
            evaluator, _ = self._evaluator(self.model)
            _, indices = legal_moves_with_indices(self.board)
            _, wdl = evaluator.evaluate([board_to_planes(self.board)], [indices])
            win, draw, loss = (float(v) for v in wdl[0])        # for the side to move
            w = (win, draw, loss) if self.board.turn == chess.WHITE else (loss, draw, win)
        return {"white": round(w[0] * 100, 1), "draw": round(w[1] * 100, 1),
                "black": round(w[2] * 100, 1),
                "material": material_balance(self.board, chess.WHITE)}

    def state(self) -> dict:
        over, result, reason = self.game_over()
        replay = self.board.root()      # the game's starting position (not always the usual one)
        san = []
        # Captured pieces, by the side that captured them: "white" holds the
        # black pieces white has taken (as symbols like "p", "n"), and vice versa.
        # Replaying the moves gets en passant and promotions right.
        captured = {"white": [], "black": []}
        for move in self.board.move_stack:
            if replay.is_capture(move):
                taken = (chess.Piece(chess.PAWN, not replay.turn) if replay.is_en_passant(move)
                         else replay.piece_at(move.to_square))
                captured["white" if replay.turn == chess.WHITE else "black"].append(taken.symbol())
            san.append(replay.san(move))
            replay.push(move)
        last = self.board.move_stack[-1].uci() if self.board.move_stack else None
        check = None
        if self.board.is_check():
            check = chess.square_name(self.board.king(self.board.turn))
        human_turn = self.board.turn == self.human_color and not over
        return {
            "fen": self.board.fen(),
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "human_color": "white" if self.human_color == chess.WHITE else "black",
            "difficulty": self.difficulty,
            "model": self.model,
            "model_label": self._model_label(),
            "moves_san": san,
            "captured": captured,
            "last_move": last,
            "check_square": check,
            "legal_moves": [m.uci() for m in self.board.legal_moves] if human_turn else [],
            "ai_to_move": not over and self.board.turn != self.human_color,
            "game_over": over, "result": result, "reason": reason,
            "can_undo": self.undo_to is not None and human_turn or (
                self.undo_to is not None and over and not self.resigned),
            "strength": self.strength(),
            "ai_search": self.last_ai_search,
        }

    def _model_label(self) -> str:
        if self.model == "best.pt":
            meta = self._evaluator("best.pt")[1]
            return f"best (generation {meta.get('generation', '?')})"
        stem = Path(self.model).stem
        if stem.startswith("gen_") and stem[4:].isdigit():
            return f"generation {int(stem[4:])}"
        return stem

    # -- actions ---------------------------------------------------------------

    def new_game(self, req: NewGame) -> None:
        if req.difficulty not in DIFFICULTIES:
            raise HTTPException(400, "difficulty must be 'casual' or 'full'")
        model = Path(req.model).name if req.model else (default_model(self.models_dir) or "best.pt")
        self._evaluator(model)                      # fail early if the network is missing
        color = req.color
        if color == "random":
            color = "white" if time.time_ns() % 2 else "black"
        self.board = chess.Board()
        self.human_color = chess.WHITE if color == "white" else chess.BLACK
        self.difficulty = req.difficulty
        self.model = model
        self.resigned = False
        self.undo_to = None
        self.last_ai_search = None
        self.autosave()

    def human_move(self, uci: str) -> None:
        if self.game_over()[0] or self.board.turn != self.human_color:
            raise HTTPException(409, "It isn't your turn.")
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            raise HTTPException(400, f"Not a move: {uci}")
        if move not in self.board.legal_moves:
            raise HTTPException(400, f"Illegal move: {uci}")
        self.undo_to = len(self.board.move_stack)   # undo returns to just before this move
        self.board.push(move)
        self.autosave()

    def ai_move(self) -> None:
        if self.game_over()[0] or self.board.turn == self.human_color:
            raise HTTPException(409, "It isn't the AI's turn.")
        evaluator, _ = self._evaluator(self.model)
        level = self.cfg["play"][self.difficulty]
        start = time.time()
        with torch.no_grad():
            mcts = MCTS(evaluator, self.board, self.cfg["mcts"])
            mcts.search(level["simulations"])
            move = mcts.choose_move(level["temperature"])
        self.last_ai_search = {"simulations": level["simulations"],
                               "seconds": round(time.time() - start, 2),
                               "value": round(mcts.root_value(), 3)}
        self.board.push(move)
        self.autosave()

    def undo(self) -> None:
        if self.undo_to is None:
            raise HTTPException(409, "Nothing to undo.")
        if self.board.turn != self.human_color and not self.game_over()[0]:
            raise HTTPException(409, "Wait for the AI's reply first.")
        while len(self.board.move_stack) > self.undo_to:
            self.board.pop()
        self.undo_to = None                          # one level only
        self.resigned = False
        self.last_ai_search = None
        self.autosave()

    def resign(self) -> None:
        if self.game_over()[0]:
            raise HTTPException(409, "The game is already over.")
        self.resigned = True
        self.undo_to = None
        self.autosave()

    # -- saving and loading ----------------------------------------------------

    def _save_path(self, name: str) -> Path:
        clean = re.sub(r"[^A-Za-z0-9 _-]", "", name).strip()[:60]
        if not clean:
            raise HTTPException(400, "Please use letters, digits, spaces, - or _ in the name.")
        return self.saves_dir / f"{clean}.pgn"

    def to_pgn(self) -> str:
        game = chess.pgn.Game.from_board(self.board)
        me, ai = "You", f"Neural Chess ({self._model_label()}, {self.difficulty})"
        game.headers["Event"] = "Neural Chess"
        game.headers["Date"] = time.strftime("%Y.%m.%d")
        game.headers["White"] = me if self.human_color == chess.WHITE else ai
        game.headers["Black"] = ai if self.human_color == chess.WHITE else me
        game.headers["Result"] = self.game_over()[1]
        game.headers["HumanColor"] = "white" if self.human_color == chess.WHITE else "black"
        game.headers["Difficulty"] = self.difficulty
        game.headers["Model"] = self.model
        if self.resigned:
            game.headers["Termination"] = "resignation"
        return str(game) + "\n"

    def save(self, name: str) -> str:
        path = self._save_path(name)
        path.write_text(self.to_pgn(), encoding="utf-8")
        return path.stem

    def autosave(self) -> None:
        (self.saves_dir / f"{AUTOSAVE}.pgn").write_text(self.to_pgn(), encoding="utf-8")

    def list_saves(self) -> list[dict]:
        saves = sorted(self.saves_dir.glob("*.pgn"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [{"name": p.stem, "saved_at": time.strftime("%Y-%m-%d %H:%M",
                                                           time.localtime(p.stat().st_mtime))}
                for p in saves]

    def load(self, name: str) -> None:
        path = self._save_path(name)
        if not path.exists():
            raise HTTPException(404, f"No saved game called {name}.")
        game = chess.pgn.read_game(open(path, encoding="utf-8"))
        if game is None:
            raise HTTPException(400, "That file isn't a readable PGN game.")
        board = game.board()
        for move in game.mainline_moves():
            board.push(move)
        h = game.headers
        model = h.get("Model", "best.pt")
        if not (self.models_dir / Path(model).name).exists():
            model = default_model(self.models_dir) or "best.pt"
        self.board = board
        self.human_color = chess.BLACK if h.get("HumanColor") == "black" else chess.WHITE
        self.difficulty = h.get("Difficulty", "full") if h.get("Difficulty") in DIFFICULTIES else "full"
        self.model = Path(model).name
        self.resigned = h.get("Termination") == "resignation"
        self.undo_to = None
        self.last_ai_search = None
        if path.stem != AUTOSAVE:
            self.autosave()


def create_app(cfg: dict | None = None, models_dir: Path = MODELS_DIR,
               saves_dir: Path = SAVES_DIR) -> FastAPI:
    cfg = cfg or load_config()
    session = GameSession(cfg, models_dir, saves_dir)
    app = FastAPI(title="Neural Chess")
    app.state.session = session

    # Resume the autosaved game, if there is one (UI-14: continue where you stopped).
    if (session.saves_dir / f"{AUTOSAVE}.pgn").exists():
        try:
            session.load(AUTOSAVE)
        except Exception:
            pass

    def run(action=None):
        with session.lock:                 # one request at a time changes the game
            if action:
                action()
            return session.state()

    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/state")
    def get_state():
        return run()

    @app.get("/api/models")
    def get_models():
        with session.lock:
            return session.list_models()

    @app.post("/api/new")
    def new(req: NewGame):
        return run(lambda: session.new_game(req))

    @app.post("/api/move")
    def move(req: MoveIn):
        return run(lambda: session.human_move(req.uci))

    @app.post("/api/ai-move")
    def ai_move():
        return run(session.ai_move)

    @app.post("/api/undo")
    def undo():
        return run(session.undo)

    @app.post("/api/resign")
    def resign():
        return run(session.resign)

    @app.get("/api/saves")
    def saves():
        return session.list_saves()

    @app.post("/api/save")
    def save(req: SaveIn):
        with session.lock:
            return {"saved": session.save(req.name)}

    @app.post("/api/load")
    def load(req: SaveIn):
        return run(lambda: session.load(req.name))

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Neural Chess in your browser.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = parser.parse_args()

    import uvicorn

    cfg = load_config()
    if default_model(MODELS_DIR) is None:
        print("No network found in the models folder. Run: python -m neuralchess.train --loops 1")
        return
    url = f"http://localhost:{args.port}"
    print(f"Neural Chess is running at {url}  (press Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(cfg), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
