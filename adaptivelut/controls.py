"""Strength controls applied by editing the table, and the limit on slope near black.

Controls are signed numbers from -100 to 100. Zero means no change, and the table is then returned
untouched (a copy with the same values). Each control is applied to the table's output colours, so
the picture is only interpolated once, whatever the controls are.

    exposure   -100 is one stop darker, +100 is one stop brighter (in linear light)
    contrast   scales distance from mid grey, from x0.5 at -100 to x2 at +100 (in encoded values)
    saturation scales distance from the entry's own luma, from grey at -100 to x2 at +100

The earlier tool used a scale of 0 to 200 with 100 meaning no change. legacy_to_signed() turns an
old value into the new one by subtracting 100. Anything outside the range is clamped.
"""
from __future__ import annotations

import numpy as np

from .luts import identity_lut

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
RANGE = 100.0


def _clean(value: float, name: str) -> float:
    v = float(value)
    if v != v:
        raise ValueError(f"{name} is not a number")
    return max(-RANGE, min(RANGE, v))


def legacy_to_signed(value: float) -> float:
    """Old 0..200 scale (100 = no change) to the signed -100..100 scale."""
    return _clean(float(value) - 100.0, "legacy value")


def _srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 0.0) ** (1 / 2.4) - 0.055)


def apply_controls(lut: np.ndarray, exposure: float = 0.0, contrast: float = 0.0, saturation: float = 0.0) -> np.ndarray:
    """Return a new table with the three controls applied to its output. All zero returns a copy."""
    e, c, s = _clean(exposure, "exposure"), _clean(contrast, "contrast"), _clean(saturation, "saturation")
    out = np.clip(np.nan_to_num(lut.astype(np.float32), nan=0.0), 0.0, 1.0)
    if e == 0.0 and c == 0.0 and s == 0.0:
        return lut.astype(np.float32, copy=True)
    if e != 0.0:
        lin = _srgb_to_linear(out) * np.float32(2.0 ** (e / RANGE))
        out = _linear_to_srgb(np.clip(lin, 0.0, 1.0))
    if c != 0.0:
        out = 0.5 + (out - 0.5) * np.float32(2.0 ** (c / RANGE))
    if s != 0.0:
        y = (out * LUMA).sum(axis=-1, keepdims=True)
        out = y + (out - y) * np.float32(1.0 + s / RANGE)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_controls_legacy(lut, exposure: float = 100.0, contrast: float = 100.0, saturation: float = 100.0):
    """The same, on the old 0..200 scale."""
    return apply_controls(lut, legacy_to_signed(exposure), legacy_to_signed(contrast), legacy_to_signed(saturation))


def blend_with_identity(lut: np.ndarray, strength: float) -> np.ndarray:
    """strength 0 gives the identity, 1 gives the table, and a value above 1 pushes past it (clamped)."""
    if strength != strength:
        raise ValueError("strength is not a number")
    base = identity_lut(lut.shape[0])
    return np.clip(base + (lut - base) * np.float32(strength), 0.0, 1.0).astype(np.float32)


# ---- slope near black ---------------------------------------------------------------------------

DARK_STEPS = 4  # table intervals counted as "near black": inputs up to 4/32 = 0.125 on a 33-point grid


def _corner_gain(corner: np.ndarray, n: int) -> float:
    """Largest rise of any output channel between neighbours inside the corner, per unit of input."""
    return max(float(np.max(np.diff(corner, axis=a))) for a in range(3)) * (n - 1)


def shadow_gain(lut: np.ndarray, steps: int = DARK_STEPS) -> float:
    """The largest slope of the table near black.

    Inside the dark corner (the first steps + 1 entries on each axis), the largest rise of any output
    channel between neighbouring entries, divided by the input step 1 / (N - 1). The identity gives 1.
    A table that lifts shadows by x4 gives about 4. A rise in one channel counts, so a colour cast
    near black is seen.
    """
    k = steps + 1
    return _corner_gain(lut[:k, :k, :k], lut.shape[0])


def limit_shadow_gain(lut: np.ndarray, limit: float, steps: int = DARK_STEPS) -> np.ndarray:
    """Cap the slope of the table near black at `limit`.

    Inside the dark corner (the first steps + 1 entries on each axis), each entry is rebuilt from the
    black entry outward, along each axis in turn, with every step up held to
    limit / (N - 1). Steps that go down are left as they are. The sweep is repeated until the cap holds. Entries outside the corner are not
    moved, so the slope just past the corner can be larger than before. A limit below 0 is refused.
    """
    if not limit > 0.0:
        raise ValueError("the limit must be positive")
    out = lut.astype(np.float32, copy=True)
    n = out.shape[0]
    cap = np.float32(limit / (n - 1))
    k = steps + 1
    corner = out[:k, :k, :k].copy()
    for _ in range(8):
        for axis in range(3):
            corner = np.moveaxis(corner, axis, 0)
            rebuilt = corner.copy()
            for i in range(1, k):
                rebuilt[i] = rebuilt[i - 1] + np.minimum(corner[i] - corner[i - 1], cap)
            corner = np.moveaxis(rebuilt, 0, axis)
        if _corner_gain(corner, n) <= limit * (1 + 1e-6):
            break
    out[:k, :k, :k] = np.clip(corner, 0.0, 1.0)
    return out
