"""Imagenette loading: class mapping, fixed random subsets, preprocessing.

Imagenette is a 10-class subset of ImageNet. The pretrained models output 1000
ImageNet logits, so each Imagenette folder (a WordNet ID) is mapped to its
ImageNet class index and the models are evaluated as ordinary 1000-way
classifiers: a prediction is correct only if the argmax over all 1000 classes
is the right one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

# (WordNet ID / folder name, ImageNet-1k class index, readable name)
CLASSES = [
    ("n01440764", 0, "tench"),
    ("n02102040", 217, "English springer"),
    ("n02979186", 482, "cassette player"),
    ("n03000684", 491, "chain saw"),
    ("n03028079", 497, "church"),
    ("n03394916", 566, "French horn"),
    ("n03417042", 569, "garbage truck"),
    ("n03425413", 571, "gas pump"),
    ("n03445777", 574, "golf ball"),
    ("n03888257", 701, "parachute"),
]

_EXTS = {".jpeg", ".jpg", ".png"}


def select_subset(data_root: Path, split: str, per_class: int, seed: int):
    """Pick `per_class` images per class with a fixed seed.

    Returns a list of (relative_path, imagenet_label). Files are sorted before
    sampling so the choice does not depend on the file system's ordering.
    """
    rng = np.random.default_rng(seed)
    items = []
    for wnid, label, _ in CLASSES:
        files = sorted(p.name for p in (data_root / split / wnid).iterdir()
                       if p.suffix.lower() in _EXTS)
        chosen = sorted(rng.choice(len(files), size=per_class, replace=False))
        items += [(f"{split}/{wnid}/{files[i]}", label) for i in chosen]
    return items


def preprocess(path: Path, resize: int, crop: int) -> np.ndarray:
    """Standard ImageNet evaluation preprocessing, returned as uint8 HWC.

    Resize the shorter side to `resize` (bilinear), then center-crop `crop`.
    Scaling to [0, 1] and mean/std normalisation happen later (normalisation is
    built into the exported models), so images stay ordinary 8-bit pictures
    that corruptions and attacks can operate on directly.
    """
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if w <= h:
        nw, nh = resize, int(resize * h / w)
    else:
        nw, nh = int(resize * w / h), resize
    img = img.resize((nw, nh), Image.BILINEAR)
    left, top = int(round((nw - crop) / 2.0)), int(round((nh - crop) / 2.0))
    return np.asarray(img.crop((left, top, left + crop, top + crop)), dtype=np.uint8)


def load_split(ctx, kind: str):
    """Return (images uint8 [N,H,W,3], labels int64 [N], relative paths).

    kind = "eval"  -> validation split, used for every reported number
    kind = "calib" -> training split, used only to calibrate static quantization
    The arrays are cached on disk after the first call.
    """
    ds, seed = ctx.cfg["dataset"], ctx.cfg["seed"]
    img_file = ctx.cache_dir / f"{kind}_images.npy"
    lbl_file = ctx.cache_dir / f"{kind}_labels.npy"
    lst_file = ctx.cache_dir / f"{kind}_files.txt"
    if img_file.exists() and lbl_file.exists() and lst_file.exists():
        return (np.load(img_file), np.load(lbl_file),
                lst_file.read_text(encoding="utf-8").split("\n"))

    if kind == "eval":
        items = select_subset(ctx.data_root, "val", ds["eval_per_class"], seed)
    else:  # different split AND different seed stream -> no overlap with eval
        items = select_subset(ctx.data_root, "train", ds["calib_per_class"], seed + 1)
    images = np.stack([preprocess(ctx.data_root / rel, ds["resize"], ds["crop"])
                       for rel, _ in items])
    labels = np.array([lab for _, lab in items], dtype=np.int64)
    files = [rel for rel, _ in items]
    np.save(img_file, images)
    np.save(lbl_file, labels)
    lst_file.write_text("\n".join(files), encoding="utf-8")
    return images, labels, files


def first_k_per_class(n_images: int, per_class: int, k: int) -> np.ndarray:
    """Indices of the first k images of every class block.

    Evaluation arrays are stored class by class, `per_class` randomly chosen images
    each, so this is a class-balanced random subset.
    """
    k = min(k, per_class)
    return np.concatenate([np.arange(start, start + k) for start in range(0, n_images, per_class)])


def to_model_input(images_uint8: np.ndarray) -> np.ndarray:
    """uint8 [N,H,W,3] -> float32 [N,3,H,W] in [0, 1]: the input of every model."""
    x = images_uint8.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    return np.ascontiguousarray(x)
