"""Gradient-based L-infinity attacks on the FP32 PyTorch model.

ONNX Runtime cannot compute gradients, and rounding inside INT8 models makes
their gradients zero almost everywhere anyway. So adversarial images are
crafted on the differentiable FP32 PyTorch model and then *transferred*:
the same images are fed to every ONNX variant.

All tensors are float32 [N,3,H,W] with pixels in [0, 1]; eps is in the same units.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _input_grad(model, x, y):
    """Gradient of the classification loss with respect to the input pixels."""
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    return torch.autograd.grad(loss, x)[0]


def fgsm(model, x, y, eps):
    """Fast Gradient Sign Method (Goodfellow et al., 2015): one step of size eps
    in the direction that increases the loss the most."""
    return (x + eps * _input_grad(model, x, y).sign()).clamp(0.0, 1.0)


def pgd(model, x, y, eps, steps, step_size, generator):
    """Projected Gradient Descent (Madry et al., 2018): several small FGSM-like
    steps from a random start, projecting back into the eps-ball after each."""
    x_adv = x + (torch.rand(x.shape, generator=generator) * 2 - 1) * eps
    x_adv = x_adv.clamp(0.0, 1.0)
    for _ in range(steps):
        x_adv = x_adv + step_size * _input_grad(model, x_adv, y).sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0.0, 1.0)
    return x_adv


def to_uint8_images(x: torch.Tensor) -> np.ndarray:
    """float [N,3,H,W] in [0,1] -> uint8 [N,H,W,3].

    The clean images are 8-bit and eps is a multiple of 1/255, so rounding to
    8 bits keeps every pixel inside the eps-ball. The adversarial examples are
    therefore valid image files, exactly as an attacker would have to deliver.
    """
    return (x * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
