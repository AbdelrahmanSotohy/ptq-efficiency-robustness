import numpy as np
import pytest
import torch
import torch.nn as nn

from src.attacks.gradient import fgsm, pgd, to_uint8_images


@pytest.fixture
def setup():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                        nn.Flatten(), nn.Linear(8, 5)).eval()
    images = np.random.default_rng(0).integers(0, 256, size=(6, 16, 16, 3), dtype=np.uint8)
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
    y = torch.arange(6) % 5
    return net, images, x, y


@pytest.mark.parametrize("eps_int", [1, 2, 4])
def test_attacks_stay_within_budget_after_rounding(setup, eps_int):
    net, images, x, y = setup
    eps = eps_int / 255
    for x_adv in (fgsm(net, x, y, eps),
                  pgd(net, x, y, eps, steps=5, step_size=eps / 4,
                      generator=torch.Generator().manual_seed(0))):
        assert x_adv.min() >= 0 and x_adv.max() <= 1
        adv = to_uint8_images(x_adv)
        assert adv.dtype == np.uint8 and adv.shape == images.shape
        assert np.abs(adv.astype(int) - images.astype(int)).max() <= eps_int


def test_fgsm_increases_loss(setup):
    net, _, x, y = setup
    loss = nn.functional.cross_entropy
    x_adv = fgsm(net, x, y, 8 / 255)
    with torch.no_grad():
        assert loss(net(x_adv), y) > loss(net(x), y)
