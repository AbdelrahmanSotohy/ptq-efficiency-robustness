"""Export -> every compressed variant -> ONNX Runtime inference on a tiny CNN (no downloads)."""
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.config import ROOT, load_config
from src.eval.ort_runner import make_session, predict_top5
from src.models.zoo import NormalizedModel, export_onnx
from src.quantization import analysis
from src.quantization.variants import build_variant, preprocessed_path

CFG = load_config(ROOT / "configs" / "default.yaml")


def tiny_net() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1, groups=8), nn.ReLU(),        # depthwise
        nn.Conv2d(8, 16, 1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 10))


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    model = NormalizedModel(tiny_net()).eval()
    fp32 = folder / "tiny_fp32.onnx"
    diff = export_onnx(model, fp32, CFG["export"]["opset"], image_size=32)
    images = np.random.default_rng(0).integers(0, 256, size=(40, 32, 32, 3), dtype=np.uint8)
    return model, fp32, diff, images


def test_export_matches_pytorch(exported):
    _, _, diff, _ = exported
    assert diff < 1e-4


@pytest.mark.parametrize("variant", CFG["variants"])
def test_every_variant_builds_and_runs(exported, variant):
    model, fp32, _, images = exported
    path = fp32 if variant == "fp32" else fp32.with_name(f"tiny_{variant}.onnx")
    if variant != "fp32":
        build_variant(variant, fp32, path, images[:20], CFG["quantization"])
    preds = predict_top5(make_session(path, threads=1), images, batch_size=16)
    assert preds.shape == (len(images), 5)
    assert ((preds >= 0) & (preds < 10)).all()
    if variant == "fp32":
        x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
        with torch.no_grad():
            torch_top1 = model(x).argmax(1).numpy()
        assert (preds[:, 0] == torch_top1).mean() >= 0.95


def test_layers_and_mixed_precision_unit(exported, tmp_path):
    _, fp32, _, images = exported
    prep = preprocessed_path(fp32)
    layers = analysis.list_layers(prep)
    assert [layer["kind"] for layer in layers] == ["first conv", "depthwise", "pointwise",
                                                   "classifier"]
    cache = tmp_path / "minmax.json"
    build_variant("int8_static_pc", fp32, tmp_path / "full.onnx", images[:20],
                  CFG["quantization"], calibration_cache=cache)
    target = layers[1]["layer"]
    out = tmp_path / "mixed.onnx"
    analysis.quantize_from_cache(prep, out, cache, "minmax",
                                 nodes_to_exclude=analysis.float_unit(prep, target))
    assert analysis.runs_in_float(out, target)
    assert not analysis.runs_in_float(tmp_path / "full.onnx", target)


def test_weight_fake_quantization():
    w = np.random.default_rng(0).normal(size=(4, 3, 3, 3)).astype(np.float32)
    w[0] *= 100   # one channel with a much larger range
    for per_channel in (True, False):
        q = analysis.fake_quantize(w, per_channel)
        assert q.dtype == w.dtype
        axes = (1, 2, 3) if per_channel else None
        step = np.abs(w).max(axis=axes, keepdims=per_channel) / 127
        assert (np.abs(q - w) <= step / 2 + 1e-6).all()
        # at most 255 distinct values per channel
        assert all(len(np.unique(q[c])) <= 255 for c in range(4))
    # per-tensor scales destroy the small channels; per-channel scales do not
    err_pt = np.abs(analysis.fake_quantize(w, False)[1:] - w[1:]).mean()
    err_pc = np.abs(analysis.fake_quantize(w, True)[1:] - w[1:]).mean()
    assert err_pt > 10 * err_pc
