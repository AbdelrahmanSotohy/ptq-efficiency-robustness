"""Common image corruptions, applied to the preprocessed 224x224 uint8 images.

Each function takes and returns uint8 [N,H,W,3], so a corrupted image is still
a valid 8-bit picture (what a real camera / file pipeline would deliver).
The corruption types follow the spirit of ImageNet-C (Hendrycks & Dietterich,
2019) but use our own, simpler parameterisation with three severity levels.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter


def _to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def gaussian_noise(images, sigma, rng):
    """Add i.i.d. Gaussian noise with standard deviation `sigma` (pixel range [0,1])."""
    out = np.empty_like(images)
    for i in range(0, len(images), 100):  # chunks keep float memory small
        x = images[i:i + 100].astype(np.float32) / 255.0
        out[i:i + 100] = _to_uint8(x + rng.normal(0.0, sigma, x.shape).astype(np.float32))
    return out


def gaussian_blur(images, sigma, rng=None):
    """Gaussian blur with standard deviation `sigma` pixels."""
    f = ImageFilter.GaussianBlur(radius=sigma)
    return np.stack([np.asarray(Image.fromarray(im).filter(f)) for im in images])


def brightness(images, factor, rng=None):
    """Multiply all pixel values by `factor` (>1 = brighter), then clip."""
    return _to_uint8(images.astype(np.float32) / 255.0 * factor)


def contrast(images, factor, rng=None):
    """Shrink each image towards its own mean intensity (factor<1 = lower contrast)."""
    x = images.astype(np.float32) / 255.0
    mean = x.mean(axis=(1, 2, 3), keepdims=True)
    return _to_uint8((x - mean) * factor + mean)


def jpeg(images, quality, rng=None):
    """Encode and decode each image as JPEG at the given quality."""
    out = []
    for im in images:
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="JPEG", quality=int(quality))
        out.append(np.asarray(Image.open(buf).convert("RGB")))
    return np.stack(out)


CORRUPTIONS = {
    "gaussian_noise": gaussian_noise,
    "gaussian_blur": gaussian_blur,
    "brightness": brightness,
    "contrast": contrast,
    "jpeg": jpeg,
}


def apply(images: np.ndarray, name: str, level, seed: int) -> np.ndarray:
    """Apply corruption `name` with parameter `level`; deterministic given `seed`."""
    return CORRUPTIONS[name](images, level, np.random.default_rng(seed))
