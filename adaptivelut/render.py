"""From a predicted table to an 8-bit picture of the same size as the input."""
from __future__ import annotations

import numpy as np

from .controls import apply_controls, blend_with_identity, limit_shadow_gain
from .trilinear import apply_lut_np


def finalise_lut(lut: np.ndarray, strength: float = 1.0, exposure: float = 0.0, contrast: float = 0.0,
                 saturation: float = 0.0, shadow_limit: float | None = None) -> np.ndarray:
    """Strength first (0 is the identity, 1 the predicted table), then the signed controls, then the cap
    on the slope near black, so that the cap holds whatever the controls did."""
    lut = np.clip(np.nan_to_num(lut.astype(np.float32), nan=0.0), 0.0, 1.0)
    if strength != 1.0:
        lut = blend_with_identity(lut, strength)
    lut = apply_controls(lut, exposure, contrast, saturation)
    if shadow_limit is not None:
        lut = limit_shadow_gain(lut, shadow_limit)
    return lut


def correct(img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """img uint8 (H, W, 3). The output has the same size, uint8, rounded to nearest."""
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("an 8-bit picture of shape (H, W, 3) is needed")
    out = apply_lut_np(img.astype(np.float32) / 255.0, lut)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
