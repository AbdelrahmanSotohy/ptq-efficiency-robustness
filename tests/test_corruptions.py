import numpy as np
import pytest

from src.config import ROOT, load_config
from src.data import corruptions

IMAGES = np.random.default_rng(0).integers(0, 256, size=(3, 32, 32, 3), dtype=np.uint8)
LEVELS = load_config(ROOT / "configs" / "default.yaml")["corruptions"]


@pytest.mark.parametrize("name", sorted(LEVELS))
def test_every_configured_level_keeps_shape_and_dtype(name):
    for level in LEVELS[name]:
        out = corruptions.apply(IMAGES, name, level, seed=0)
        assert out.shape == IMAGES.shape and out.dtype == np.uint8


def test_noise_is_seeded():
    a = corruptions.apply(IMAGES, "gaussian_noise", 0.1, seed=3)
    b = corruptions.apply(IMAGES, "gaussian_noise", 0.1, seed=3)
    c = corruptions.apply(IMAGES, "gaussian_noise", 0.1, seed=4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_neutral_settings_change_nothing():
    assert np.array_equal(corruptions.apply(IMAGES, "brightness", 1.0, seed=0), IMAGES)
    same_contrast = corruptions.apply(IMAGES, "contrast", 1.0, seed=0)
    assert np.abs(same_contrast.astype(int) - IMAGES).max() <= 1


def test_severity_increases_damage():
    blurred = [corruptions.apply(IMAGES, "gaussian_blur", sigma, seed=0)
               for sigma in LEVELS["gaussian_blur"]]
    errors = [np.abs(b.astype(int) - IMAGES).mean() for b in blurred]
    assert errors == sorted(errors)
