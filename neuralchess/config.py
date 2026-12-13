"""Loads config.yaml and knows where the project's folders are.

Every other module asks this one for settings, so there is exactly one place
(config.yaml) where numbers are changed.
"""

from __future__ import annotations

from pathlib import Path

import yaml

# The project root is the folder that holds config.yaml (one level above this package).
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
SAVES_DIR = ROOT / "saves"
LOGS_DIR = ROOT / "logs"


def load_config(path: Path | str | None = None) -> dict:
    """Read the YAML config file and return it as a nested dict."""
    path = Path(path) if path else CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def pick_device(setting: str = "auto") -> str:
    """Turn the config's device setting into a PyTorch device name."""
    import torch

    if setting == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return setting
