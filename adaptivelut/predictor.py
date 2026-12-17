"""The predictor: a small network that looks at a 256 x 256 copy of the photo and returns one weight per
basis table. The table for the photo is the weighted sum of the basis tables."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .luts import GRID, basis_set
from .trilinear import apply_lut_torch

THUMB = 256


def thumbnail(img: np.ndarray) -> np.ndarray:
    """8-bit (H, W, 3) to the 256 x 256 float array (3, 256, 256) the predictor reads. The picture is
    squashed to a square, as the aspect does not matter to a colour table."""
    from PIL import Image

    small = Image.fromarray(img).resize((THUMB, THUMB), Image.BILINEAR)
    return (np.asarray(small, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy()


class Predictor(nn.Module):
    def __init__(self, count: int, width: int = 16):
        super().__init__()
        chans = [3, width, width * 2, width * 4, width * 8, width * 8]
        layers = []
        for i in range(5):
            layers += [nn.Conv2d(chans[i], chans[i + 1], 3, stride=2, padding=1), nn.LeakyReLU(0.2)]
            if 0 < i < 4:
                layers.append(nn.InstanceNorm2d(chans[i + 1], affine=True))
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.head = nn.Linear(chans[-1] * 4, count)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, 1.0 / count)

    def forward(self, x):
        return self.head(self.pool(self.features(x)).flatten(1))


class AdaptiveLut(nn.Module):
    """Predictor plus learnable basis tables. With count == 1 there is no predictor in use: the one
    table is learned and is the same for every photo."""

    def __init__(self, count: int = 3, n: int = GRID, seed: int = 0):
        super().__init__()
        self.count, self.n = count, n
        self.basis = nn.Parameter(torch.from_numpy(basis_set(count, n, seed)))
        self.predictor = Predictor(count) if count > 1 else None

    def weights(self, thumb):
        if self.predictor is None:
            return torch.ones(thumb.shape[0], 1, device=thumb.device)
        return self.predictor(thumb)

    def luts(self, thumb):
        w = self.weights(thumb)
        return torch.einsum("bk,kxyzc->bxyzc", w, self.basis), w

    def forward(self, thumb, full=None):
        lut, w = self.luts(thumb)
        return apply_lut_torch(thumb if full is None else full, lut), lut, w


class LutOnly(nn.Module):
    """What is exported: thumbnail in, table out (and the weights)."""

    def __init__(self, model: AdaptiveLut):
        super().__init__()
        self.model = model

    def forward(self, thumb):
        lut, w = self.model.luts(thumb)
        return lut, w
