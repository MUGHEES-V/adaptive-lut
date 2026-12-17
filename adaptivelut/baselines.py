"""The classical baseline: grey-world white balance, then auto-levels."""
from __future__ import annotations

import numpy as np


def grey_world(img: np.ndarray) -> np.ndarray:
    """Scale each channel so that the three channel means are equal. The gain is kept between 0.5 and 2."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    if not np.all(means > 1.0):
        return img.copy()
    gain = np.clip(means.mean() / means, 0.5, 2.0)
    return np.clip(np.rint(f * gain), 0, 255).astype(np.uint8)


def auto_levels(img: np.ndarray, low: float = 0.5, high: float = 99.5) -> np.ndarray:
    """Stretch each channel so that its `low` and `high` percentiles land on 0 and 255. A channel that is
    nearly flat (a spread below 8 codes) is left alone."""
    f = img.astype(np.float32)
    out = f.copy()
    for c in range(3):
        lo, hi = np.percentile(f[..., c], [low, high])
        if hi - lo >= 8.0:
            out[..., c] = (f[..., c] - lo) * (255.0 / (hi - lo))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def grey_world_auto_levels(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("an 8-bit picture of shape (H, W, 3) is needed")
    return auto_levels(grey_world(img))
