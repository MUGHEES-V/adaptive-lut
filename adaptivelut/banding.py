"""A measurable banding score for a table, and a table with a chosen gain in the shadows.

Banding appears when a table pulls neighbouring dark codes apart. Two input codes that were one level
apart in an 8-bit picture come out several levels apart, so a smooth dark gradient turns into steps.
The score feeds every grey code 0..255 through the table, rounds to 8 bits, and measures the output
steps over the darkest codes.
"""
from __future__ import annotations

import numpy as np

from .trilinear import apply_lut_np

DARK_CODES = 32  # codes 0..32 of 255, the darkest eighth (inputs up to 0.125, the same corner the shadow limit works on)


def grey_response(lut: np.ndarray) -> np.ndarray:
    """Output codes (256, 3), uint8, for the grey inputs 0..255 (all three channels equal)."""
    ramp = (np.arange(256, dtype=np.float32) / 255.0)[None, :, None].repeat(3, axis=2)
    return np.clip(np.rint(apply_lut_np(ramp, lut)[0] * 255.0), 0, 255).astype(np.uint8)


def banding_score(lut: np.ndarray, codes: int = DARK_CODES, first: int = 0) -> float:
    """Mean number of output levels skipped per input step, over `codes` input steps from code `first`
    (the default is the darkest 32 steps).

    For each of the three channels, step = out[c + 1] - out[c]. A skipped level is a step above 1, so the
    score is the mean of max(step - 1, 0). Output going down counts as 0 here (a different fault, not
    banding). The identity scores 0. A table with a slope of 4 in the shadows scores about 3.
    """
    out = grey_response(lut)[first: first + codes + 1].astype(np.int32)
    step = np.diff(out, axis=0)
    return float(np.maximum(step - 1, 0).mean())


def gain_lut(gain: float, knee: float = 0.125, n: int = 33) -> np.ndarray:
    """A table that multiplies dark values by `gain` up to `knee` (0.125 covers the darkest 32 codes), then runs straight to white.
    Each output channel depends on its own input channel only. gain 1 is the identity."""
    if not gain > 0:
        raise ValueError("gain must be positive")
    x = np.linspace(0.0, 1.0, n, dtype=np.float32)
    top = min(gain * knee, 1.0)
    f = np.where(x <= knee, np.minimum(gain * x, 1.0), top + (1.0 - top) * (x - knee) / (1.0 - knee))
    lut = np.empty((n, n, n, 3), dtype=np.float32)
    lut[..., 0] = f[:, None, None]
    lut[..., 1] = f[None, :, None]
    lut[..., 2] = f[None, None, :]
    return lut
