"""Building tables: the identity, the basis set, and the weighted mix."""
from __future__ import annotations

import numpy as np

GRID = 33


def identity_lut(n: int = GRID) -> np.ndarray:
    """The table that returns its input. Entry [r, g, b] is (r, g, b) / (n - 1)."""
    g = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1)


def basis_set(count: int, n: int = GRID, seed: int = 0, size: float = 0.06) -> np.ndarray:
    """count tables. The first is the identity. The others are the identity plus a small smooth random
    change, so that they start close to it and can move apart in training. Shape (count, n, n, n, 3)."""
    if count < 1:
        raise ValueError("count must be at least 1")
    base = identity_lut(n)
    rng = np.random.default_rng(seed)
    out = [base]
    g = np.linspace(0.0, 1.0, n, dtype=np.float32)
    for _ in range(count - 1):
        # a smooth change: a few low-frequency cosines of the input colour, different for each channel
        delta = np.zeros_like(base)
        for c in range(3):
            for _k in range(3):
                f = rng.uniform(0.5, 1.5, 3) * np.pi
                ph = rng.uniform(0, 2 * np.pi, 3)
                a = rng.normal(0, size / 3)
                wave = (np.cos(f[0] * g[:, None, None] + ph[0]) * np.cos(f[1] * g[None, :, None] + ph[1])
                        * np.cos(f[2] * g[None, None, :] + ph[2]))
                delta[..., c] += a * wave
        out.append(np.clip(base + delta, 0.0, 1.0))
    return np.stack(out).astype(np.float32)


def mix(weights: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Weighted sum of the basis tables. weights (count,), basis (count, n, n, n, 3)."""
    if weights.shape != (basis.shape[0],):
        raise ValueError("one weight per basis table")
    return np.tensordot(weights.astype(np.float32), basis, axes=1).astype(np.float32)
