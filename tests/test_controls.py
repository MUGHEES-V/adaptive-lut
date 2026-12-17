import numpy as np
import pytest

from adaptivelut.banding import gain_lut
from adaptivelut.controls import (DARK_STEPS, apply_controls, apply_controls_legacy, blend_with_identity,
                                  legacy_to_signed, limit_shadow_gain, shadow_gain)
from adaptivelut.luts import identity_lut
from adaptivelut.render import correct, finalise_lut


def table(seed=0, n=9):
    return np.random.default_rng(seed).random((n, n, n, 3)).astype(np.float32)


def photo(seed=1):
    return (np.random.default_rng(seed).random((16, 20, 3)) * 255).astype(np.uint8)


def test_zero_is_no_change_and_a_copy():
    lut = table()
    out = apply_controls(lut, 0, 0, 0)
    np.testing.assert_array_equal(out, lut)
    assert out is not lut and not np.shares_memory(out, lut)
    img = photo()
    np.testing.assert_array_equal(correct(img, finalise_lut(lut)), correct(img, lut))


def test_each_control_moves_the_right_way():
    ident = identity_lut(9)
    grey = lambda lut: lut[4, 4, 4]
    assert grey(apply_controls(ident, exposure=100))[0] > grey(ident)[0]
    assert grey(apply_controls(ident, exposure=-100))[0] < grey(ident)[0]
    assert apply_controls(ident, contrast=100)[6, 6, 6, 0] > ident[6, 6, 6, 0]
    assert apply_controls(ident, contrast=-100)[6, 6, 6, 0] < ident[6, 6, 6, 0]
    np.testing.assert_allclose(apply_controls(ident, contrast=100)[4, 4, 4], ident[4, 4, 4], atol=1e-6)  # mid grey is the pivot
    flat = apply_controls(table(2), saturation=-100)
    np.testing.assert_allclose(flat[..., 0], flat[..., 1], atol=1e-6)
    np.testing.assert_allclose(flat[..., 1], flat[..., 2], atol=1e-6)
    np.testing.assert_allclose(apply_controls(ident, saturation=100)[3, 3, 3], ident[3, 3, 3], atol=1e-6)  # greys stay grey
    assert apply_controls(table(3), saturation=100).std(axis=-1).mean() > table(3).std(axis=-1).mean()


def test_exposure_is_one_stop_in_linear_light():
    ident = identity_lut(33)
    from adaptivelut.controls import _srgb_to_linear
    x = ident[8, 8, 8, 0]
    y = apply_controls(ident, exposure=100)[8, 8, 8, 0]
    assert _srgb_to_linear(y) == pytest.approx(2 * _srgb_to_linear(x), rel=1e-4)


def test_legacy_scale_is_a_remap_and_gives_identical_bytes():
    assert legacy_to_signed(100) == 0 and legacy_to_signed(0) == -100 and legacy_to_signed(200) == 100
    assert legacy_to_signed(-50) == -100 and legacy_to_signed(900) == 100
    lut, img = table(4), photo(5)
    for old in [(100, 100, 100), (0, 200, 100), (150, 50, 120), (200, 200, 0), (100, 130, 100)]:
        new = tuple(v - 100 for v in old)
        a = correct(img, apply_controls_legacy(lut, *old))
        b = correct(img, apply_controls(lut, *new))
        assert a.tobytes() == b.tobytes()
    np.testing.assert_array_equal(correct(img, apply_controls_legacy(lut)), correct(img, lut))


def test_signed_values_beyond_the_range_are_clamped_and_nan_is_refused():
    lut = table(6)
    np.testing.assert_array_equal(apply_controls(lut, 1e9, -1e9, np.inf), apply_controls(lut, 100, -100, 100))
    with pytest.raises(ValueError):
        apply_controls(lut, float("nan"))


@pytest.mark.parametrize("frame", [0, 128, 255])
@pytest.mark.parametrize("controls", [(0, 0, 0), (100, 100, 100), (-100, -100, -100), (100, -100, 100), (-100, 100, -100), (1e12, 1e12, 1e12)])
def test_extremes_and_flat_frames_stay_finite_and_in_range(frame, controls):
    img = np.full((9, 11, 3), frame, dtype=np.uint8)
    for lut in (identity_lut(9), table(7), np.zeros((5, 5, 5, 3), np.float32), np.ones((5, 5, 5, 3), np.float32) * 5, np.full((5, 5, 5, 3), np.nan, np.float32)):
        for limit in (None, 1.5):
            out = correct(img, finalise_lut(lut, 1.0, *controls, shadow_limit=limit))
            assert out.dtype == np.uint8 and out.shape == img.shape


def test_finalised_table_is_always_between_0_and_1():
    for s in (0.0, 1.0, 3.0, -2.0):
        for c in ((100, 100, 100), (-100, -100, -100)):
            lut = finalise_lut(table(8) * 3 - 1, s, *c, shadow_limit=2.0)
            assert np.isfinite(lut).all() and lut.min() >= 0.0 and lut.max() <= 1.0


def test_strength_zero_is_the_identity_and_one_is_the_table():
    lut = table(9)
    np.testing.assert_allclose(blend_with_identity(lut, 0.0), identity_lut(9), atol=1e-7)
    np.testing.assert_allclose(blend_with_identity(lut, 1.0), lut, atol=1e-6)
    half = blend_with_identity(lut, 0.5)
    np.testing.assert_allclose(half, (lut + identity_lut(9)) / 2, atol=1e-6)


def test_shadow_gain_of_known_tables():
    assert shadow_gain(identity_lut(33)) == pytest.approx(1.0, abs=1e-5)
    assert shadow_gain(gain_lut(4.0)) == pytest.approx(4.0, abs=1e-4)
    assert shadow_gain(gain_lut(0.5)) == pytest.approx(0.5, abs=1e-4)
    assert shadow_gain(np.zeros((33, 33, 33, 3), np.float32)) == 0.0


def test_the_limit_caps_the_slope_and_leaves_gentle_tables_alone():
    for g in (2.0, 4.0, 8.0):
        out = limit_shadow_gain(gain_lut(g), 1.5)
        assert shadow_gain(out) <= 1.5 + 1e-5
        assert out.min() >= 0 and out.max() <= 1
    ident = identity_lut(33)
    np.testing.assert_allclose(limit_shadow_gain(ident, 1.0), ident, atol=1e-6)
    np.testing.assert_allclose(limit_shadow_gain(ident, 3.0), ident, atol=1e-6)
    gentle = gain_lut(1.5)
    np.testing.assert_allclose(limit_shadow_gain(gentle, 2.0), gentle, atol=1e-6)


def test_the_limit_moves_only_the_dark_corner():
    lut = gain_lut(6.0)
    out = limit_shadow_gain(lut, 2.0)
    k = DARK_STEPS + 1
    mask = np.ones(lut.shape[:3], bool)
    mask[:k, :k, :k] = False
    np.testing.assert_array_equal(out[mask], lut[mask])
    assert not np.array_equal(out[:k, :k, :k], lut[:k, :k, :k])


def test_the_limit_works_on_a_random_table_and_refuses_bad_limits():
    lut = table(10, 33)
    out = limit_shadow_gain(lut, 2.0)
    assert shadow_gain(out) <= 2.0 + 1e-5
    for bad in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            limit_shadow_gain(lut, bad)


def test_the_limit_holds_on_many_random_tables_and_keeps_falling_steps():
    for seed in range(30):
        lut = table(100 + seed, 33) * np.float32(0.7) + np.float32(0.05)
        for g in (1.0, 2.0, 5.0):
            out = limit_shadow_gain(lut, g)
            assert shadow_gain(out) <= g + 1e-5, (seed, g)
            assert out.min() >= 0 and out.max() <= 1
    down = identity_lut(33).copy()
    down[:5, :5, :5, 0] = down[:5, :5, :5, 0][::-1]  # red falls along the red axis near black
    assert shadow_gain(limit_shadow_gain(down, 3.0)) <= 3.0 + 1e-5
    assert (np.diff(limit_shadow_gain(down, 3.0)[:5, 0, 0, 0]) < 0).all()
