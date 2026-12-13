import copy

import pytest

from neuralchess.config import load_config


@pytest.fixture
def tiny_cfg():
    """The real config, shrunk so a whole training loop runs in seconds."""
    cfg = copy.deepcopy(load_config())
    cfg["device"] = "cpu"
    cfg["network"] = {"blocks": 1, "channels": 8}
    cfg["selfplay"].update(games_per_loop=6, simulations=8, workers=1, concurrent_games=4,
                           max_plies=40, flush_every=2, temperature_plies=10)
    cfg["training"].update(steps_per_loop=5, batch_size=16, min_positions=50,
                           replay_window=10_000)
    cfg["evaluation"].update(games=4, simulations=8, yardstick_games=2, yardstick_simulations=8,
                             promote_threshold=0.0)   # always promote, so that path is tested
    return cfg
