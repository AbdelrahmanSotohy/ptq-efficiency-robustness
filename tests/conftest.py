import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.imagenette import CLASSES  # noqa: E402


@pytest.fixture
def fake_imagenette(tmp_path):
    """A tiny Imagenette-shaped folder: 6 random JPEGs per class in train/ and val/."""
    rng = np.random.default_rng(0)
    root = tmp_path / "imagenette2-320"
    for split in ("train", "val"):
        for wnid, _, _ in CLASSES:
            folder = root / split / wnid
            folder.mkdir(parents=True)
            for i in range(6):
                h, w = rng.integers(240, 320, size=2)
                pixels = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(folder / f"{wnid}_{i}.JPEG")
    return root
