"""Complete episodes: perception, planning, control and recovery together."""
from pathlib import Path

import numpy as np
import pytest

from pickplace.agent.agent import PickPlaceAgent
from pickplace.simulation.config import load_config, random_scene
from pickplace.simulation.evaluator import run_episode

SCENES = Path(__file__).resolve().parents[1] / "scenes"


def test_large_arrays_are_not_overwritten():
    """Old NumPy builds on Python 3.14 corrupt `a` in `a - b`, which silently breaks the colour detection."""
    a, b = np.full((240, 320), 5, np.float32), np.full((240, 320), 2, np.float32)
    c = a - b
    assert a[0, 0] == 5 and c[0, 0] == 3


@pytest.mark.parametrize("scene", sorted(p.stem for p in SCENES.glob("*.yaml")))
def test_every_cube_is_placed(scene):
    result, _ = run_episode(load_config(SCENES / f"{scene}.yaml"), PickPlaceAgent)
    assert result.error is None
    assert result.n_placed == result.n_targets
    assert result.collision_steps == 0
    assert result.distractors_disturbed == 0


def test_hidden_bin_is_found_next_to_a_tall_obstacle():
    """The obstacle's sides cross the height of the bin walls and must not distort the fitted rectangle."""
    cfg = random_scene(1052, 3, n_obstacles=1052 % 3, randomize_bin_pose=True, bin_known=False)
    result, _ = run_episode(cfg, PickPlaceAgent)
    assert result.n_placed == result.n_targets and result.collision_steps == 0
