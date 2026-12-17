import chess
import pytest
import torch
from fastapi.testclient import TestClient

from neuralchess.network import ChessNet, save_checkpoint
from neuralchess.server import create_app


@pytest.fixture
def client(tmp_path, tiny_cfg):
    torch.manual_seed(0)
    models = tmp_path / "models"
    save_checkpoint(ChessNet(1, 8), models / "best.pt", generation=3)
    save_checkpoint(ChessNet(1, 8), models / "gen_0001.pt", generation=1)
    tiny_cfg["play"] = {"casual": {"simulations": 8, "temperature": 0.6},
                        "full": {"simulations": 16, "temperature": 0.0}}
    app = create_app(tiny_cfg, models, tmp_path / "saves")
    return TestClient(app)


def test_new_game_and_moves(client):
    s = client.post("/api/new", json={"color": "white", "difficulty": "full"}).json()
    assert s["human_color"] == "white" and not s["ai_to_move"]
    assert len(s["legal_moves"]) == 20 and s["model_label"] == "best (generation 3)"

    s = client.post("/api/move", json={"uci": "e2e4"}).json()
    assert s["moves_san"] == ["e4"] and s["ai_to_move"] and s["legal_moves"] == []

    s = client.post("/api/ai-move").json()
    assert len(s["moves_san"]) == 2 and not s["ai_to_move"]
    assert s["ai_search"]["simulations"] == 16
    st = s["strength"]
    assert abs(st["white"] + st["draw"] + st["black"] - 100) < 0.5


def test_illegal_and_out_of_turn_moves_are_rejected(client):
    client.post("/api/new", json={"color": "white"})
    assert client.post("/api/move", json={"uci": "e2e5"}).status_code == 400
    assert client.post("/api/move", json={"uci": "zz"}).status_code == 400
    assert client.post("/api/ai-move").status_code == 409            # it's the human's turn
    client.post("/api/move", json={"uci": "e2e4"})
    assert client.post("/api/move", json={"uci": "d2d4"}).status_code == 409


def test_playing_black_means_ai_moves_first(client):
    s = client.post("/api/new", json={"color": "black"}).json()
    assert s["ai_to_move"] and s["turn"] == "white"
    s = client.post("/api/ai-move").json()
    assert len(s["moves_san"]) == 1 and s["legal_moves"]


def test_undo_one_turn_only(client):
    client.post("/api/new", json={"color": "white"})
    assert not client.get("/api/state").json()["can_undo"]
    client.post("/api/move", json={"uci": "e2e4"})
    s = client.post("/api/ai-move").json()
    assert s["can_undo"]
    s = client.post("/api/undo").json()
    assert s["moves_san"] == [] and not s["can_undo"]
    assert client.post("/api/undo").status_code == 409


def test_resign(client):
    client.post("/api/new", json={"color": "white"})
    s = client.post("/api/resign").json()
    assert s["game_over"] and s["result"] == "0-1" and s["reason"] == "You resigned"


def test_save_load_and_autosave(client, tmp_path):
    client.post("/api/new", json={"color": "black", "difficulty": "casual", "model": "gen_0001.pt"})
    client.post("/api/ai-move")
    first = client.get("/api/state").json()
    assert client.post("/api/save", json={"name": "my game"}).json() == {"saved": "my game"}
    names = [s["name"] for s in client.get("/api/saves").json()]
    assert "my game" in names and "autosave" in names

    client.post("/api/new", json={"color": "white"})
    s = client.post("/api/load", json={"name": "my game"}).json()
    assert s["moves_san"] == first["moves_san"]
    assert s["human_color"] == "black" and s["difficulty"] == "casual" and s["model"] == "gen_0001.pt"
    assert client.post("/api/save", json={"name": "../evil"}).json() == {"saved": "evil"}


def test_promotion_and_game_over(client):
    session = client.app.state.session
    client.post("/api/new", json={"color": "white"})
    session.board = chess.Board("7k/P7/8/8/8/8/8/K7 w - - 0 1")
    s = client.get("/api/state").json()
    assert {"a7a8q", "a7a8n"} <= set(s["legal_moves"])
    s = client.post("/api/move", json={"uci": "a7a8q"}).json()
    assert s["moves_san"][-1].startswith("a8=Q")

    session.board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    s = client.post("/api/move", json={"uci": "a1a8"}).json()
    assert s["game_over"] and s["result"] == "1-0" and s["reason"] == "Checkmate"
    assert s["strength"]["white"] == 100


def test_models_list_and_page(client):
    models = client.get("/api/models").json()
    assert [m["file"] for m in models] == ["best.pt", "gen_0001.pt"]
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/pieces/wN.svg").status_code == 200


def test_captured_pieces(client):
    session = client.app.state.session
    client.post("/api/new", json={"color": "white"})
    for san in ["e4", "d5", "exd5", "Qxd5", "Nc3"]:
        session.board.push_san(san)
    cap = client.get("/api/state").json()["captured"]
    assert cap == {"white": ["p"], "black": ["P"]}

    session.board = chess.Board()                      # en passant
    for san in ["e4", "a6", "e5", "d5", "exd6"]:
        session.board.push_san(san)
    assert client.get("/api/state").json()["captured"]["white"] == ["p"]

    session.board = chess.Board("1n5k/P7/8/8/8/8/8/K7 w - - 0 1")   # capture while promoting
    session.board.push_san("axb8=Q")
    assert client.get("/api/state").json()["captured"] == {"white": ["n"], "black": []}

