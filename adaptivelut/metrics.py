"""PSNR, SSIM and CIEDE2000 between two 8-bit pictures."""
from __future__ import annotations

import numpy as np


def _check(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("two 8-bit pictures of the same shape (H, W, 3) are needed")


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    _check(a, b)
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0.0 else float(10.0 * np.log10(255.0 ** 2 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    _check(a, b)
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def ciede2000(a: np.ndarray, b: np.ndarray) -> float:
    """Mean CIEDE2000 colour difference (sRGB, D65)."""
    from skimage.color import deltaE_ciede2000, rgb2lab

    _check(a, b)
    return float(np.mean(deltaE_ciede2000(rgb2lab(a), rgb2lab(b))))


def all_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    return {"psnr": psnr(a, b), "ssim": ssim(a, b), "de2000": ciede2000(a, b)}
