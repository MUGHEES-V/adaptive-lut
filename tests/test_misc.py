import subprocess
import sys

import numpy as np
import pytest
import torch

from adaptivelut.baselines import auto_levels, grey_world, grey_world_auto_levels
from adaptivelut.luts import basis_set, identity_lut, mix
from adaptivelut.metrics import ciede2000, psnr, ssim
from adaptivelut.regularisers import monotonicity, smoothness


def test_identity_lut_entries():
    lut = identity_lut(5)
    assert lut.shape == (5, 5, 5, 3)
    np.testing.assert_allclose(lut[1, 2, 4], [0.25, 0.5, 1.0])


def test_basis_set_starts_with_the_identity_and_stays_near_it():
    b = basis_set(4, 9, seed=3)
    assert b.shape == (4, 9, 9, 9, 3)
    np.testing.assert_array_equal(b[0], identity_lut(9))
    for t in b[1:]:
        assert 0 < np.abs(t - b[0]).max() < 0.3 and t.min() >= 0 and t.max() <= 1
    np.testing.assert_array_equal(basis_set(4, 9, seed=3), b)
    assert not np.array_equal(basis_set(4, 9, seed=4)[1], b[1])
    with pytest.raises(ValueError):
        basis_set(0)


def test_mix_is_a_weighted_sum():
    b = basis_set(3, 5)
    np.testing.assert_allclose(mix(np.array([1.0, 0, 0]), b), b[0], atol=1e-7)
    np.testing.assert_allclose(mix(np.array([0.5, 0.5, 0]), b), (b[0] + b[1]) / 2, atol=1e-6)
    with pytest.raises(ValueError):
        mix(np.ones(2), b)


def test_regularisers():
    ident = torch.from_numpy(identity_lut(5))[None]
    assert float(monotonicity(ident)) == 0.0
    assert float(smoothness(ident)) > 0.0
    flat = torch.full((1, 5, 5, 5, 3), 0.3)
    assert float(smoothness(flat)) == 0.0 and float(monotonicity(flat)) == 0.0
    rev = torch.from_numpy(identity_lut(5))[None].clone()
    rev[..., 0] = 1.0 - rev[..., 0]  # red output falls as red input rises
    assert float(monotonicity(rev)) == pytest.approx(0.25, rel=1e-5)
    wrong_axis = ident.clone()
    wrong_axis[..., 0] = 1.0 - wrong_axis[..., 1]  # falls along green, not along red: the red check ignores it
    assert float(monotonicity(wrong_axis)) == 0.0
    noisy = ident + torch.randn_like(ident) * 0.1
    assert float(smoothness(noisy)) > float(smoothness(ident))
    x = ident.clone().requires_grad_(True)
    (smoothness(x) + monotonicity(rev.clone().requires_grad_(True))).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_psnr_ssim_ciede():
    a = (np.random.default_rng(0).random((32, 32, 3)) * 255).astype(np.uint8)
    assert psnr(a, a) == 99.0 and ssim(a, a) == pytest.approx(1.0) and ciede2000(a, a) == 0.0
    b = np.clip(a.astype(int) + 10, 0, 255).astype(np.uint8)
    b[a > 245] = 255
    expect = 10 * np.log10(255 ** 2 / np.mean((a.astype(float) - b.astype(float)) ** 2))
    assert psnr(a, b) == pytest.approx(expect)
    assert ssim(a, b) < 1.0 and ciede2000(a, b) > 0.0
    black, white = np.zeros((8, 8, 3), np.uint8), np.full((8, 8, 3), 255, np.uint8)
    assert ciede2000(black, white) == pytest.approx(100.0, abs=0.1)  # L 0 against L 100
    assert psnr(black, white) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        psnr(a, a[:16])
    with pytest.raises(ValueError):
        psnr(a.astype(np.float32), a.astype(np.float32))


def test_grey_world_removes_a_cast_and_survives_flat_frames():
    base = (np.random.default_rng(1).random((40, 40, 3)) * 200 + 20).astype(np.float32)
    cast = np.clip(base * np.array([1.3, 1.0, 0.8]), 0, 255).astype(np.uint8)
    means = grey_world(cast).reshape(-1, 3).mean(axis=0)
    assert means.max() - means.min() < 3.0
    for v in (0, 128, 255):
        flat = np.full((6, 6, 3), v, np.uint8)
        np.testing.assert_array_equal(grey_world_auto_levels(flat), flat)
    with pytest.raises(ValueError):
        grey_world_auto_levels(np.zeros((4, 4), np.uint8))


def test_auto_levels_stretches():
    dull = (np.random.default_rng(2).random((50, 50, 3)) * 100 + 80).astype(np.uint8)
    out = auto_levels(dull)
    assert out.min() <= 3 and out.max() >= 252
    assert auto_levels(dull).dtype == np.uint8


def test_smoothness_sees_every_axis():
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[axis + 1] = 5
        lut = np.zeros((1, 5, 5, 5, 3), np.float32) + np.arange(5, dtype=np.float32).reshape(shape)
        assert float(smoothness(torch.from_numpy(lut))) == pytest.approx(1.0)  # a step of 1 along one axis only


def test_grey_world_limits_its_gain_and_makes_no_nans_on_black():
    tint = np.zeros((10, 10, 3), np.uint8)
    tint[..., 0] = 10
    tint[..., 1:] = 100
    assert grey_world(tint)[..., 0].max() <= 20  # a gain of 7 would be needed; it is held to 2
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(grey_world(np.zeros((5, 5, 3), np.uint8)), 0)
        np.testing.assert_array_equal(grey_world_auto_levels(np.zeros((5, 5, 3), np.uint8)), 0)


def test_metrics_refuse_pictures_of_different_shape_even_when_they_could_broadcast():
    a = np.zeros((4, 4, 3), np.uint8)
    with pytest.raises(ValueError):
        psnr(a, np.zeros((4, 1, 3), np.uint8))


def test_gain_table_is_per_channel():
    from adaptivelut.banding import gain_lut
    lut = gain_lut(3.0, n=9)
    f = lut[:, 0, 0, 0]
    np.testing.assert_allclose(lut[2, 5, 7], [f[2], f[5], f[7]])


def test_zero_controls_leave_even_a_bad_table_alone():
    from adaptivelut.controls import apply_controls
    lut = np.random.default_rng(0).random((5, 5, 5, 3)).astype(np.float32) * 3 - 1
    np.testing.assert_array_equal(apply_controls(lut), lut)


def test_command_line_path_needs_no_torch():
    """The command line must run with the base install (NumPy, Pillow, ONNX Runtime), which has no PyTorch."""
    code = ("import sys, adaptivelut.cli, adaptivelut.infer, adaptivelut.render, adaptivelut.thumb; "
            "sys.exit(1 if 'torch' in sys.modules else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
