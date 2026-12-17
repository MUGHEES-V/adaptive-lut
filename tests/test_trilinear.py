import numpy as np
import pytest
import torch
import torch.nn.functional as F

from adaptivelut.luts import identity_lut
from adaptivelut.trilinear import apply_lut_np, apply_lut_torch


def random_lut(n=5, seed=0):
    return np.random.default_rng(seed).random((n, n, n, 3)).astype(np.float32)


def random_img(h=7, w=9, seed=1):
    return np.random.default_rng(seed).random((h, w, 3)).astype(np.float32)


def test_identity_returns_input():
    img = random_img()
    img[0, 0] = 0.0
    img[0, 1] = 1.0
    img[0, 2] = [1.0, 0.0, 0.5]
    for n in (2, 5, 33):
        np.testing.assert_allclose(apply_lut_np(img, identity_lut(n)), img, atol=2e-6)


def test_grid_points_return_the_entry():
    n = 5
    lut = random_lut(n)
    idx = np.array([[r, g, b] for r in range(n) for g in range(n) for b in range(n)])
    img = (idx / (n - 1)).astype(np.float32).reshape(1, -1, 3)
    out = apply_lut_np(img, lut)[0]
    np.testing.assert_allclose(out, lut[idx[:, 0], idx[:, 1], idx[:, 2]], atol=2e-6)


def test_cell_centre_is_the_mean_of_eight_corners():
    lut = random_lut(4)
    c = 1.5 / 3.0
    out = apply_lut_np(np.full((1, 1, 3), c, dtype=np.float32), lut)[0, 0]
    expect = lut[1:3, 1:3, 1:3].reshape(-1, 3).mean(axis=0)
    np.testing.assert_allclose(out, expect, atol=2e-6)


def test_an_affine_table_is_reproduced_exactly_between_grid_points():
    n = 6
    g = identity_lut(n)
    a = np.array([[0.5, 0.1, 0.0], [0.0, 0.7, 0.2], [0.1, 0.0, 0.3]], dtype=np.float32)
    lut = g @ a.T + np.float32(0.05)
    img = random_img(11, 13, 3)
    np.testing.assert_allclose(apply_lut_np(img, lut), img @ a.T + np.float32(0.05), atol=3e-6)


def test_out_of_range_is_clamped_and_nan_is_zero():
    lut = random_lut(5)
    img = np.array([[[-3.0, 0.5, 9.0], [np.nan, 0.5, 0.5]]], dtype=np.float32)
    clamped = np.array([[[0.0, 0.5, 1.0], [0.0, 0.5, 0.5]]], dtype=np.float32)
    out = apply_lut_np(img, lut)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, apply_lut_np(clamped, lut), atol=1e-7)


def test_row_chunks_give_the_same_answer():
    lut, img = random_lut(9), random_img(23, 5)
    np.testing.assert_array_equal(apply_lut_np(img, lut, rows=4), apply_lut_np(img, lut, rows=256))


def test_bad_shapes_are_refused():
    with pytest.raises(ValueError):
        apply_lut_np(np.zeros((4, 4), dtype=np.float32), identity_lut(3))
    with pytest.raises(ValueError):
        apply_lut_np(np.zeros((4, 4, 1), dtype=np.float32), identity_lut(3))
    with pytest.raises(ValueError):
        apply_lut_np(np.zeros((4, 4, 3), dtype=np.float32), np.zeros((3, 3, 4, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        apply_lut_np(np.zeros((4, 4, 3), dtype=np.float32), np.zeros((1, 1, 1, 3), dtype=np.float32))


def test_torch_matches_numpy():
    lut, img = random_lut(7, 4), random_img(10, 12, 5)
    t = apply_lut_torch(torch.from_numpy(img).permute(2, 0, 1)[None], torch.from_numpy(lut))[0].permute(1, 2, 0).numpy()
    np.testing.assert_allclose(t, apply_lut_np(img, lut), atol=2e-6)


def test_torch_matches_grid_sample():
    n = 6
    lut, img = random_lut(n, 8), random_img(8, 9, 9)
    x = torch.from_numpy(img).permute(2, 0, 1)[None]
    ours = apply_lut_torch(x, torch.from_numpy(lut)[None])
    vol = torch.from_numpy(lut).permute(3, 0, 1, 2)[None]  # (1, 3, r, g, b) = (N, D, H, W)
    grid = torch.stack([x[:, 2], x[:, 1], x[:, 0]], dim=-1) * 2 - 1  # (x=b, y=g, z=r)
    ref = F.grid_sample(vol, grid[:, None], mode="bilinear", padding_mode="border", align_corners=True)[:, :, 0]
    np.testing.assert_allclose(ours.numpy(), ref.numpy(), atol=2e-6)


def test_torch_batch_uses_each_tables():
    n = 4
    luts = torch.from_numpy(np.stack([random_lut(n, 1), random_lut(n, 2)]))
    x = torch.from_numpy(random_img(5, 5, 6)).permute(2, 0, 1)[None].repeat(2, 1, 1, 1)
    out = apply_lut_torch(x, luts)
    for i in range(2):
        np.testing.assert_allclose(out[i].permute(1, 2, 0).numpy(), apply_lut_np(x[i].permute(1, 2, 0).numpy(), luts[i].numpy()), atol=2e-6)


def test_torch_gradient_reaches_the_table():
    lut = torch.from_numpy(random_lut(4)).double().requires_grad_(True)
    x = torch.from_numpy(random_img(3, 3)).double().permute(2, 0, 1)[None]
    assert torch.autograd.gradcheck(lambda t: apply_lut_torch(x, t), (lut,))


def test_torch_handles_inputs_of_exactly_one_and_zero():
    lut = random_lut(5, 11)
    img = np.array([[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 1.0]]], dtype=np.float32)
    t = apply_lut_torch(torch.from_numpy(img).permute(2, 0, 1)[None], torch.from_numpy(lut))[0].permute(1, 2, 0).numpy()
    np.testing.assert_allclose(t, apply_lut_np(img, lut), atol=1e-6)
    np.testing.assert_allclose(t[0, 0], lut[4, 4, 4], atol=1e-6)
