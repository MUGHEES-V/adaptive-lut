"""Trilinear interpolation of a 3D lookup table, in NumPy and in PyTorch.

A table has shape (N, N, N, 3). Entry [r, g, b] is the output colour for the input colour
(r, g, b) / (N - 1). Pictures are floats in [0, 1]. Values outside that range are clamped first,
and a NaN is treated as 0.

The NumPy version is the reference. The PyTorch version is written separately with a gather, so
that the two can be tested against each other. Both are written here and call no library
interpolation.
"""
from __future__ import annotations

import numpy as np


def _split(coord, n):
    """Lower grid index and fraction along one axis. The upper index is kept inside the table, so an
    input of exactly 1.0 lands on the last entry instead of past it."""
    pos = coord * (n - 1)
    lo = np.minimum(np.floor(pos).astype(np.int64), n - 2)
    return lo, (pos - lo).astype(np.float32)


def apply_lut_np(img: np.ndarray, lut: np.ndarray, rows: int = 256) -> np.ndarray:
    """img (H, W, 3) float in [0, 1], lut (N, N, N, 3). Returns (H, W, 3) float32."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("the picture must have shape (H, W, 3)")
    if lut.ndim != 4 or lut.shape[3] != 3 or lut.shape[0] != lut.shape[1] or lut.shape[0] != lut.shape[2] or lut.shape[0] < 2:
        raise ValueError("the table must have shape (N, N, N, 3) with N of at least 2")
    n = lut.shape[0]
    lut = lut.astype(np.float32, copy=False)
    out = np.empty(img.shape, dtype=np.float32)
    for y0 in range(0, img.shape[0], rows):
        x = np.clip(np.nan_to_num(img[y0:y0 + rows].astype(np.float32), nan=0.0), 0.0, 1.0)
        ri, rf = _split(x[..., 0], n)
        gi, gf = _split(x[..., 1], n)
        bi, bf = _split(x[..., 2], n)
        acc = 0.0
        for dr in (0, 1):
            wr = rf if dr else 1.0 - rf
            for dg in (0, 1):
                wg = gf if dg else 1.0 - gf
                for db in (0, 1):
                    wb = bf if db else 1.0 - bf
                    acc = acc + (wr * wg * wb)[..., None] * lut[ri + dr, gi + dg, bi + db]
        out[y0:y0 + rows] = acc
    return out


def apply_lut_torch(img, lut):
    """img (B, 3, H, W) float in [0, 1], lut (B, N, N, N, 3) or (N, N, N, 3). Differentiable in both."""
    import torch

    if lut.dim() == 4:
        lut = lut[None].expand(img.shape[0], -1, -1, -1, -1)
    b, _, h, w = img.shape
    n = lut.shape[1]
    x = torch.nan_to_num(img, nan=0.0).clamp(0.0, 1.0)
    pos = x * (n - 1)
    lo = pos.floor().clamp(max=n - 2)
    frac = pos - lo
    lo = lo.long()
    flat = lut.reshape(b, n * n * n, 3)
    out = 0.0
    for dr in (0, 1):
        wr = frac[:, 0] if dr else 1 - frac[:, 0]
        for dg in (0, 1):
            wg = frac[:, 1] if dg else 1 - frac[:, 1]
            for db in (0, 1):
                wb = frac[:, 2] if db else 1 - frac[:, 2]
                idx = ((lo[:, 0] + dr) * n + (lo[:, 1] + dg)) * n + (lo[:, 2] + db)
                got = torch.gather(flat, 1, idx.reshape(b, -1, 1).expand(-1, -1, 3))
                out = out + (wr * wg * wb).reshape(b, -1, 1) * got
    return out.reshape(b, h, w, 3).permute(0, 3, 1, 2)
