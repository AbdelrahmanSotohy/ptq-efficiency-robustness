import numpy as np
import pytest

from src.data.imagenette import (
    CLASSES,
    first_k_per_class,
    preprocess,
    select_subset,
    to_model_input,
)


def test_class_mapping_matches_imagenet_names():
    from src.models.zoo import class_names

    names = class_names("resnet18")
    assert len(names) == 1000
    for _, index, name in CLASSES:
        assert names[index] == name
    assert len({index for _, index, _ in CLASSES}) == 10


def test_subset_is_balanced_and_deterministic(fake_imagenette):
    a = select_subset(fake_imagenette, "val", per_class=4, seed=0)
    b = select_subset(fake_imagenette, "val", per_class=4, seed=0)
    c = select_subset(fake_imagenette, "val", per_class=4, seed=1)
    assert a == b
    assert a != c
    labels = [label for _, label in a]
    assert all(labels.count(index) == 4 for _, index, _ in CLASSES)
    # labels follow the folder (WordNet ID) of each file
    wnid_to_index = {wnid: index for wnid, index, _ in CLASSES}
    assert all(wnid_to_index[path.split("/")[1]] == label for path, label in a)


def test_preprocess_resizes_and_crops(fake_imagenette):
    path = next((fake_imagenette / "val").rglob("*.JPEG"))
    img = preprocess(path, resize=256, crop=224)
    assert img.shape == (224, 224, 3)
    assert img.dtype == np.uint8


def test_model_input_layout_and_range():
    images = np.full((2, 4, 4, 3), 255, dtype=np.uint8)
    images[1] = 0
    x = to_model_input(images)
    assert x.shape == (2, 3, 4, 4) and x.dtype == np.float32
    assert x[0].min() == 1.0 and x[1].max() == 0.0


@pytest.mark.parametrize("k", [1, 3, 5])
def test_first_k_per_class(k):
    idx = first_k_per_class(n_images=20, per_class=5, k=k)
    labels = np.repeat(np.arange(4), 5)[idx]
    assert len(idx) == 4 * k
    assert all((labels == c).sum() == k for c in range(4))
