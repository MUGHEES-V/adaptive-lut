import numpy as np
import pytest
import torch
from PIL import Image

from adaptivelut import cli
from adaptivelut.banding import gain_lut
from adaptivelut.controls import shadow_gain
from adaptivelut.export import export_onnx, load_model
from adaptivelut.infer import OnnxPredictor
from adaptivelut.luts import identity_lut
from adaptivelut.predictor import THUMB, AdaptiveLut, thumbnail
from adaptivelut.render import correct, finalise_lut


def photo(h=40, w=30, seed=0):
    return (np.random.default_rng(seed).random((h, w, 3)) * 255).astype(np.uint8)


@pytest.fixture(scope="module")
def model_file(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    torch.manual_seed(0)
    m = AdaptiveLut(3, 33).eval()
    m.basis.data[:] = torch.from_numpy(gain_lut(6.0))[None]  # every basis table is the same steep table
    path = d / "m.onnx"
    export_onnx(m, str(path))
    torch.save({"model": m.state_dict(), "count": 3, "n": 33}, d / "model.pt")
    return str(path), str(d / "model.pt")


def test_thumbnail_shape_orientation_and_colour_order():
    red = np.zeros((20, 50, 3), np.uint8)
    red[..., 0] = 255
    t = thumbnail(red)
    assert t.shape == (3, THUMB, THUMB) and t.dtype == np.float32
    assert t[0].min() > 0.99 and t[1].max() < 0.01 and t[2].max() < 0.01
    left = np.zeros((20, 50, 3), np.uint8)
    left[:, :25] = 255
    t = thumbnail(left)
    assert t[0, 128, 10] > 0.99 and t[0, 128, 245] < 0.01 and t[0, 10, 128] < 0.6 and t[0, 245, 128] < 0.6 and abs(t[0, 10, 128] - t[0, 245, 128]) < 0.05


def test_the_untrained_model_gives_weights_that_sum_to_about_one():
    m = AdaptiveLut(3).eval()
    with torch.no_grad():
        w = m.weights(torch.rand(2, 3, THUMB, THUMB))
    assert w.shape == (2, 3)
    np.testing.assert_allclose(w.sum(dim=1).numpy(), 1.0, atol=0.1)


def test_a_one_table_model_is_the_same_table_for_every_picture():
    m = AdaptiveLut(1).eval()
    assert m.predictor is None
    with torch.no_grad():
        lut, w = m.luts(torch.rand(2, 3, THUMB, THUMB))
    np.testing.assert_array_equal(w.numpy(), 1.0)
    np.testing.assert_allclose(lut[0].numpy(), identity_lut(33), atol=1e-7)
    np.testing.assert_array_equal(lut[0].numpy(), lut[1].numpy())
    x = torch.rand(1, 3, 16, 16)
    out, _, _ = m(torch.rand(1, 3, THUMB, THUMB), x)
    np.testing.assert_allclose(out.detach().numpy(), x.numpy(), atol=2e-6)


def test_forward_applies_the_predicted_table():
    m = AdaptiveLut(3).eval()
    m.basis.data[:] = torch.from_numpy(gain_lut(2.0))[None]
    thumb = torch.rand(1, 3, THUMB, THUMB)
    x = torch.full((1, 3, 4, 4), 0.05)
    out, lut, w = m(thumb, x)
    assert out.shape == x.shape
    from adaptivelut.trilinear import apply_lut_np
    ref = apply_lut_np(x[0].permute(1, 2, 0).numpy(), lut[0].detach().numpy())
    np.testing.assert_allclose(out[0].permute(1, 2, 0).detach().numpy(), ref, atol=2e-6)
    assert float(out.mean()) > 0.05


def test_export_matches_torch_and_takes_a_batch(model_file):
    onnx_path, pt = model_file
    m = load_model(pt)
    img = photo(33, 47, 3)
    lut, w = OnnxPredictor(onnx_path).predict(img)
    with torch.no_grad():
        t_lut, t_w = m.luts(torch.from_numpy(thumbnail(img))[None])
    np.testing.assert_allclose(lut, t_lut[0].numpy(), atol=1e-5)
    np.testing.assert_allclose(w, t_w[0].numpy(), atol=1e-5)
    assert abs(float(w.sum()) - 1.0) < 0.2 and float(np.abs(w).max()) > 0.0
    import onnxruntime as ort
    s = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    out = s.run(None, {"thumb": np.stack([thumbnail(photo(20, 20, 1)), thumbnail(photo(20, 20, 2))])})
    assert out[0].shape == (2, 33, 33, 33, 3) and out[1].shape == (2, 3)


def test_render_rounds_to_nearest_and_keeps_size():
    half = (identity_lut(33) * np.float32(0.5)).astype(np.float32)
    img = np.array([[[255, 255, 255], [3, 3, 3], [0, 0, 0]]], np.uint8)
    out = correct(img, half)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert out[0, 0, 0] == 128 and out[0, 1, 0] == 2  # 127.5 and 1.5 round up to even-or-nearest, not down
    with pytest.raises(ValueError):
        correct(img.astype(np.float32), half)


def test_finalise_cleans_bad_tables_even_with_zero_controls():
    lut = np.random.default_rng(0).random((9, 9, 9, 3)).astype(np.float32) * 4 - 1
    lut[0, 0, 0] = np.nan
    out = finalise_lut(lut)
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1


def test_the_cap_holds_whatever_the_controls_did():
    lut = identity_lut(33)
    for c in ((0, 0, 0), (100, 0, 0), (0, 0, 100), (100, 100, 100), (-100, 0, 0)):
        out = finalise_lut(lut, 1.0, *c, shadow_limit=1.5)
        assert shadow_gain(out) <= 1.5 + 1e-5, c
    assert shadow_gain(finalise_lut(lut, 1.0, exposure=100)) > 1.5


# ---- command line --------------------------------------------------------------------------------

def run(args):
    return cli.main([str(a) for a in args])


def test_cli_end_to_end_keeps_size_and_profile(tmp_path, model_file):
    src = tmp_path / "in.png"
    Image.fromarray(photo(40, 30)).save(src, icc_profile=b"profile-bytes")
    out = tmp_path / "out.png"
    assert run([src, "--model", model_file[0], "--out", out]) == 0
    with Image.open(out) as o:
        assert o.size == (30, 40) and o.mode == "RGB"
        assert o.info.get("icc_profile") == b"profile-bytes"


def test_cli_strength_zero_leaves_the_photo_alone_and_cap_changes_it(tmp_path, model_file):
    img = photo(24, 24, 5) // 8  # dark picture, where the steep table acts
    src = tmp_path / "dark.png"
    Image.fromarray(img).save(src)
    outs = {}
    for tag, extra in (("plain", []), ("zero", ["--strength", "0"]), ("cap", ["--shadow-limit", "1"])):
        p = tmp_path / f"{tag}.png"
        assert run([src, "--model", model_file[0], "--out", p, *extra]) == 0
        outs[tag] = np.asarray(Image.open(p))
    np.testing.assert_array_equal(outs["zero"], img)
    assert not np.array_equal(outs["plain"], img)
    assert outs["cap"].astype(int).mean() < outs["plain"].astype(int).mean()
    np.testing.assert_allclose(outs["cap"].astype(int).mean(), img.astype(int).mean(), atol=3.0)


def test_cli_controls_move_the_picture(tmp_path, model_file):
    src = tmp_path / "p.png"
    Image.fromarray(photo(24, 24, 6)).save(src)
    means = []
    for e in ("-100", "0", "100"):
        p = tmp_path / f"e{e}.png"
        assert run([src, "--model", model_file[0], "--out", p, "--strength", "0", "--exposure", e]) == 0
        means.append(np.asarray(Image.open(p)).mean())
    assert means[0] < means[1] < means[2]


def test_cli_keeps_the_profile_of_a_jpeg(tmp_path, model_file):
    src = tmp_path / "p.jpg"
    Image.fromarray(photo(24, 24, 8)).save(src, icc_profile=b"profile-bytes")
    out = tmp_path / "p_out.jpg"
    assert run([src, "--model", model_file[0], "--out", out]) == 0
    assert Image.open(out).info.get("icc_profile") == b"profile-bytes"


def test_cli_turns_a_sideways_photo_upright(tmp_path, model_file):
    im = Image.fromarray(photo(20, 40, 7))
    exif = Image.Exif()
    exif[274] = 6  # rotate 90 degrees to display
    src = tmp_path / "side.jpg"
    im.save(src, exif=exif)
    out = tmp_path / "up.png"
    assert run([src, "--model", model_file[0], "--out", out]) == 0
    assert Image.open(out).size == (20, 40)


def test_cli_errors_exit_with_2(tmp_path, model_file, capsys):
    good = tmp_path / "g.png"
    Image.fromarray(photo()).save(good)
    junk = tmp_path / "junk.png"
    junk.write_text("not a picture")
    out = tmp_path / "o.png"
    assert run([tmp_path / "missing.png", "--model", model_file[0], "--out", out]) == 2
    assert run([good, "--model", tmp_path / "missing.onnx", "--out", out]) == 2
    assert run([junk, "--model", model_file[0], "--out", out]) == 2
    assert run([good, "--out", out]) == 2
    assert run([good, "--model", model_file[0], "--out", out, "--exposure", "nan"]) == 2
    assert run([good, "--model", model_file[0], "--out", out, "--strength", "inf"]) == 2
    assert not out.exists()
    capsys.readouterr()
