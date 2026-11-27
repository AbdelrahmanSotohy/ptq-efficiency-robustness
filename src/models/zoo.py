"""Pretrained torchvision classifiers and their export to ONNX."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm

# The original (V1) ImageNet weights are used for every model, so all four
# share the same evaluation preprocessing (resize 256, center-crop 224).
MODEL_SPECS = {
    "mobilenet_v3_small": (tvm.mobilenet_v3_small, tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "mobilenet_v3_large": (tvm.mobilenet_v3_large, tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V1),
    "resnet18": (tvm.resnet18, tvm.ResNet18_Weights.IMAGENET1K_V1),
    "efficientnet_b0": (tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights.IMAGENET1K_V1),
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class NormalizedModel(nn.Module):
    """Wraps a classifier so that it takes raw pixels in [0, 1].

    Putting mean/std normalisation *inside* the model has two benefits:
      * every ONNX variant takes exactly the same input tensor;
      * adversarial budgets are expressed directly in pixel units (eps = k/255).
    """

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def load_torch_model(name: str, weights_dir: Path) -> NormalizedModel:
    """Load a pretrained model in eval mode (weights are downloaded once into weights_dir)."""
    torch.hub.set_dir(str(weights_dir))
    builder, weights = MODEL_SPECS[name]
    model = NormalizedModel(builder(weights=weights)).eval()
    for p in model.parameters():       # we never train; gradients are only
        p.requires_grad_(False)        # needed w.r.t. the input (attacks)
    return model


def class_names(name: str) -> list[str]:
    """The 1000 ImageNet class names as stored with the torchvision weights."""
    return MODEL_SPECS[name][1].meta["categories"]


def export_onnx(model: nn.Module, out_path: Path, opset: int, image_size: int = 224) -> float:
    """Export a classifier that takes [0, 1] pixels to ONNX and check it against PyTorch.

    Returns the largest absolute logit difference between PyTorch and ONNX
    Runtime on a random batch (around 1e-5: same maths, different engine).
    """
    import onnx
    import onnxruntime as ort

    model = model.eval()
    dummy = torch.rand(2, 3, image_size, image_size, generator=torch.Generator().manual_seed(0))
    tmp = out_path.with_suffix(".tmp")
    torch.onnx.export(
        model, (dummy,), str(tmp),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
        dynamo=False,  # the TorchScript exporter folds BatchNorm into Conv, which quantizes cleanly
    )
    onnx.checker.check_model(str(tmp))
    sess = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": dummy.numpy()})[0]
    with torch.no_grad():
        torch_out = model(dummy).numpy()
    del sess  # release the file before renaming it (Windows)
    tmp.replace(out_path)
    return float(np.abs(ort_out - torch_out).max())


def export_fp32(name: str, out_path: Path, opset: int, weights_dir: Path) -> float:
    """Export a pretrained torchvision model; see export_onnx."""
    return export_onnx(load_torch_model(name, weights_dir), out_path, opset)
