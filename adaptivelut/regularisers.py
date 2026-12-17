"""Penalties on a table, as in the paper: one for smoothness and one against reversals.

Both take a torch tensor of shape (B, N, N, N, 3) and return a scalar.
"""
from __future__ import annotations


def smoothness(lut):
    """Mean squared difference between neighbouring entries along each of the three axes."""
    dr = lut[:, 1:] - lut[:, :-1]
    dg = lut[:, :, 1:] - lut[:, :, :-1]
    db = lut[:, :, :, 1:] - lut[:, :, :, :-1]
    return (dr ** 2).mean() + (dg ** 2).mean() + (db ** 2).mean()


def monotonicity(lut):
    """Penalty on neighbouring entries where the output goes down as the input goes up (a reversal).
    Each output channel is compared with the same input axis, as in the paper."""
    import torch

    dr = lut[:, 1:, :, :, 0] - lut[:, :-1, :, :, 0]
    dg = lut[:, :, 1:, :, 1] - lut[:, :, :-1, :, 1]
    db = lut[:, :, :, 1:, 2] - lut[:, :, :, :-1, 2]
    return sum(torch.relu(-d).mean() for d in (dr, dg, db))
