"""Build a play-only zip to share the game with someone.

    python -m neuralchess.make_package gen_0011.pt gen_0034.pt
    python -m neuralchess.make_package best.pt --out my_chess.zip

The zip holds only what playing needs: the game server, the search, the
network code, the web page, your chosen networks, and the launchers
(play.bat for Windows, play.sh for Linux). No training code, no training
data. The recipient needs Python, then runs the launcher; the user's guide
explains the rest.

"best.pt" is stored under its generation number (e.g. gen_0034.pt), so the
recipient's menu shows real generation numbers. The game opens with the
highest generation in the zip.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from .config import MODELS_DIR, ROOT
from .network import load_checkpoint

GAME_MODULES = ["__init__.py", "config.py", "encoding.py", "network.py", "mcts.py",
                "evaluate.py", "server.py"]
PACKAGE_DIR = ROOT / "package"
TOP = "neural-chess"          # folder name inside the zip


def _add(z: zipfile.ZipFile, src: Path, arcname: str, executable: bool = False) -> None:
    info = zipfile.ZipInfo.from_file(src, f"{TOP}/{arcname}")
    info.compress_type = zipfile.ZIP_DEFLATED
    mode = 0o755 if executable else 0o644
    info.external_attr = (0o100000 | mode) << 16      # keeps play.sh runnable on Linux
    z.writestr(info, src.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="Make a play-only zip to share.")
    parser.add_argument("models", nargs="+", help="network files from models/, e.g. gen_0034.pt")
    parser.add_argument("--out", default=str(ROOT / "dist" / "neural-chess-play.zip"))
    args = parser.parse_args()

    networks: list[tuple[Path, str]] = []
    for name in args.models:
        path = MODELS_DIR / Path(name).name
        if not path.exists():
            parser.error(f"{path} not found")
        if path.name == "best.pt":
            gen = load_checkpoint(path)[1].get("generation", 0)
            networks.append((path, f"gen_{int(gen):04d}.pt"))
        else:
            networks.append((path, path.name))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w") as z:
        for mod in GAME_MODULES:
            _add(z, ROOT / "neuralchess" / mod, f"neuralchess/{mod}")
        for f in sorted((ROOT / "web").rglob("*")):
            if f.is_file():
                _add(z, f, f.relative_to(ROOT).as_posix())
        _add(z, ROOT / "config.yaml", "config.yaml")
        _add(z, PACKAGE_DIR / "README.txt", "README.txt")
        for f in ("play.bat", "requirements-play.txt"):
            _add(z, ROOT / f, f)
        _add(z, ROOT / "play.sh", "play.sh", executable=True)
        for src, arc in networks:
            _add(z, src, f"models/{arc}")

    size = out.stat().st_size / 1e6
    print(f"Wrote {out} ({size:.1f} MB) with networks: {', '.join(a for _, a in networks)}")


if __name__ == "__main__":
    main()
