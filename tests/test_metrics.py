import numpy as np

from src.config import ROOT, load_config
from src.pipeline import accuracy_metrics, attack_indices


def test_accuracy_metrics():
    labels = np.array([0, 1, 2, 3])
    preds = np.array([[0, 9, 9, 9, 9],     # top-1 correct
                      [9, 1, 9, 9, 9],     # top-5 correct only
                      [9, 9, 9, 9, 9],     # wrong
                      [3, 9, 9, 9, 9]])    # top-1 correct
    ref = np.array([[0] * 5, [1] * 5, [9] * 5, [9] * 5])
    m = accuracy_metrics(preds, labels, ref)
    assert m["n"] == 4
    assert m["top1"] == 50.0
    assert m["top5"] == 75.0
    assert m["agreement_fp32"] == 50.0      # rows 0 and 2 match the reference
    assert m["top1_ci95"] == round(100 * 1.96 * (0.25 / 4) ** 0.5, 2)


def test_attack_subset_is_class_balanced():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    per_class = cfg["dataset"]["eval_per_class"]
    n = 10 * per_class
    assert len(attack_indices(cfg, "pgd", n)) == n   # default: every image

    cfg["attacks"]["pgd"]["per_class"] = 3
    idx = attack_indices(cfg, "pgd", n)
    assert len(idx) == 30
    assert np.array_equal(np.bincount(idx // per_class), np.full(10, 3))
