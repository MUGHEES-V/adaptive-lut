"""Break the code on purpose, one line at a time, and check that the tests notice.

Each mutant is a small wrong edit to a copy of the package. The test suite is run against that copy. A mutant
is caught when at least one test fails. A mutant that survives is a hole in the tests.

    python tools/mutants.py            # exit code 0 when every mutant is caught
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (file, text to find, text to put in its place, what the mistake is)
MUTANTS = [
    ('trilinear.py', 'lo = np.minimum(np.floor(pos).astype(np.int64), n - 2)', 'lo = np.floor(pos).astype(np.int64)', 'an input of exactly 1.0 reads past the table'),
    ('trilinear.py', 'wr = rf if dr else 1.0 - rf', 'wr = 1.0 - rf if dr else rf', 'the red weights are swapped'),
    ('trilinear.py', 'wg = gf if dg else 1.0 - gf', 'wg = rf if dg else 1.0 - rf', 'green uses the red fraction'),
    ('trilinear.py', 'wb = bf if db else 1.0 - bf', 'wb = 1.0 - bf', 'blue only looks at the lower entry'),
    ('trilinear.py', 'ri, rf = _split(x[..., 0], n)', 'ri, rf = _split(x[..., 2], n)', 'red and blue are swapped'),
    ('trilinear.py', 'lut[ri + dr, gi + dg, bi + db]', 'lut[bi + db, gi + dg, ri + dr]', 'the table axes are in the wrong order'),
    ('trilinear.py', 'x = np.clip(np.nan_to_num(img[y0:y0 + rows].astype(np.float32), nan=0.0), 0.0, 1.0)', 'x = np.nan_to_num(img[y0:y0 + rows].astype(np.float32), nan=0.0)', 'out-of-range input is not clamped'),
    ('trilinear.py', 'np.nan_to_num(img[y0:y0 + rows].astype(np.float32), nan=0.0)', 'img[y0:y0 + rows].astype(np.float32)', 'not-a-number input is not handled'),
    ('trilinear.py', 'out[y0:y0 + rows] = acc', 'out[:rows] = acc', 'later row chunks overwrite the first'),
    ('trilinear.py', 'lut.shape[0] < 2', 'lut.shape[0] < 1', 'a one-entry table is let through'),
    ('trilinear.py', 'lo = pos.floor().clamp(max=n - 2)', 'lo = pos.floor()', 'the torch version reads past the table at 1.0'),
    ('trilinear.py', 'idx = ((lo[:, 0] + dr) * n + (lo[:, 1] + dg)) * n + (lo[:, 2] + db)', 'idx = ((lo[:, 2] + db) * n + (lo[:, 1] + dg)) * n + (lo[:, 0] + dr)', 'the torch version flattens the axes the wrong way'),
    ('luts.py', 'g = np.linspace(0.0, 1.0, n, dtype=np.float32)\n    return np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1)', 'g = np.linspace(0.0, 1.0, n, dtype=np.float32)\n    return np.stack(np.meshgrid(g, g, g, indexing="xy"), axis=-1)', 'the identity table has two axes swapped'),
    ('luts.py', 'out = [base]', 'out = [np.clip(base + 0.01, 0, 1)]', 'the first basis table is not the identity'),
    ('regularisers.py', 'torch.relu(-d).mean()', 'torch.relu(d).mean()', 'the monotonicity penalty punishes rises'),
    ('regularisers.py', 'dg = lut[:, :, 1:, :, 1] - lut[:, :, :-1, :, 1]', 'dg = lut[:, :, 1:, :, 0] - lut[:, :, :-1, :, 0]', 'green is checked on the red channel'),
    ('regularisers.py', 'return (dr ** 2).mean() + (dg ** 2).mean() + (db ** 2).mean()', 'return (dr ** 2).mean() + (dg ** 2).mean()', 'smoothness ignores the blue axis'),
    ('controls.py', 'return max(-RANGE, min(RANGE, v))', 'return v', 'control values are not clamped'),
    ('controls.py', 'return _clean(float(value) - 100.0, "legacy value")', 'return _clean(float(value) - 99.0, "legacy value")', 'the old scale is off by one'),
    ('controls.py', 'if e == 0.0 and c == 0.0 and s == 0.0:', 'if False:', 'zero controls still go through the arithmetic'),
    ('controls.py', 'lin = _srgb_to_linear(out) * np.float32(2.0 ** (e / RANGE))', 'lin = _srgb_to_linear(out) * np.float32(2.0 ** (e / RANGE / 2))', 'exposure is half a stop at the limit'),
    ('controls.py', 'out = 0.5 + (out - 0.5) * np.float32(2.0 ** (c / RANGE))', 'out = 0.4 + (out - 0.4) * np.float32(2.0 ** (c / RANGE))', 'contrast pivots about the wrong grey'),
    ('controls.py', 'out = y + (out - y) * np.float32(1.0 + s / RANGE)', 'out = (out - y) * np.float32(1.0 + s / RANGE)', 'saturation drops the luma'),
    ('controls.py', 'return np.clip(out, 0.0, 1.0).astype(np.float32)\n\n\ndef apply_controls_legacy', 'return out.astype(np.float32)\n\n\ndef apply_controls_legacy', 'the controls can leave the table outside 0 to 1'),
    ('controls.py', 'return np.clip(base + (lut - base) * np.float32(strength), 0.0, 1.0).astype(np.float32)', 'return np.clip(lut * np.float32(strength), 0.0, 1.0).astype(np.float32)', 'strength scales the table instead of blending with the identity'),
    ('controls.py', 'rebuilt[i] = rebuilt[i - 1] + np.minimum(corner[i] - corner[i - 1], cap)', 'rebuilt[i] = rebuilt[i - 1] + corner[i] - corner[i - 1]', 'the cap does nothing'),
    ('controls.py', 'cap = np.float32(limit / (n - 1))', 'cap = np.float32(limit)', 'the cap is not divided by the grid step'),
    ('controls.py', 'if not limit > 0.0:', 'if False:', 'a zero or not-a-number cap is let through'),
    ('controls.py', 'out[:k, :k, :k] = np.clip(corner, 0.0, 1.0)', 'out[:k + 1, :k + 1, :k + 1] = np.clip(np.pad(corner, ((0, 1), (0, 1), (0, 1), (0, 0)), mode="edge"), 0.0, 1.0)', 'the cap changes entries outside the dark corner'),
    ('controls.py', 'for _ in range(8):', 'for _ in range(1):', 'the cap sweeps only once'),
    ('controls.py', 'return _corner_gain(lut[:k, :k, :k], lut.shape[0])', 'return _corner_gain(lut[:k, :k, :k], lut.shape[0] + 1)', 'the slope is measured against the wrong step'),
    ('banding.py', 'return float(np.maximum(step - 1, 0).mean())', 'return float(np.abs(step - 1).mean())', 'a darkening table is scored as banding'),
    ('banding.py', 'out = grey_response(lut)[first: first + codes + 1].astype(np.int32)', 'out = grey_response(lut)[: codes + 1].astype(np.int32)', 'the window start is ignored'),
    ('banding.py', 'return np.clip(np.rint(apply_lut_np(ramp, lut)[0] * 255.0), 0, 255).astype(np.uint8)', 'return np.clip(np.floor(apply_lut_np(ramp, lut)[0] * 255.0), 0, 255).astype(np.uint8)', 'rounding down instead of to nearest'),
    ('banding.py', 'lut[..., 2] = f[None, None, :]', 'lut[..., 2] = f[:, None, None]', 'blue follows red in the gain table'),
    ('metrics.py', 'return 99.0 if mse == 0.0 else float(10.0 * np.log10(255.0 ** 2 / mse))', 'return 99.0 if mse == 0.0 else float(10.0 * np.log10(255.0 / mse))', 'PSNR uses the wrong peak'),
    ('metrics.py', 'if a.shape != b.shape or a.dtype != np.uint8', 'if a.dtype != np.uint8', 'pictures of different sizes are compared'),
    ('baselines.py', 'gain = np.clip(means.mean() / means, 0.5, 2.0)', 'gain = means.mean() / means', 'the grey-world gain is not limited'),
    ('baselines.py', 'if not np.all(means > 1.0):', 'if False:', 'a black frame is divided by zero'),
    ('baselines.py', 'if hi - lo >= 8.0:', 'if hi - lo >= 0.0:', 'a flat channel is stretched'),
    ('render.py', 'lut = np.clip(np.nan_to_num(lut.astype(np.float32), nan=0.0), 0.0, 1.0)', 'lut = lut.astype(np.float32)', 'a table with bad entries is used as it is'),
    ('render.py', 'lut = apply_controls(lut, exposure, contrast, saturation)\n    if shadow_limit is not None:', 'if shadow_limit is not None:\n        lut = limit_shadow_gain(lut, shadow_limit)\n    lut = apply_controls(lut, exposure, contrast, saturation)\n    if False:', 'the cap is applied before the controls, so they can undo it'),
    ('render.py', 'return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)', 'return np.clip(np.floor(out * 255.0), 0, 255).astype(np.uint8)', 'the output is rounded down'),
    ('cli.py', 'return 2 if e.code not in (0, None) else 0', 'return 0', 'a bad command line looks like success'),
    ('cli.py', 'ImageOps.exif_transpose(im)', 'im', 'a photo stored on its side stays there'),
    ('cli.py', 'Image.fromarray(out).save(args.out, quality=95, icc_profile=icc) if', 'Image.fromarray(out).save(args.out, quality=95) if', 'the colour profile is dropped from a JPEG'),
    ('cli.py', 'else Image.fromarray(out).save(args.out, icc_profile=icc)', 'else Image.fromarray(out).save(args.out)', 'the colour profile is dropped from a PNG'),
    ('cli.py', 'lut = finalise_lut(lut, args.strength, args.exposure, args.contrast, args.saturation, args.shadow_limit)', 'lut = finalise_lut(lut, args.strength, args.exposure, args.contrast, args.saturation)', 'the shadow cap option is ignored'),
    ('cli.py', 'except (ValueError, OSError) as e:', 'except ValueError as e:', 'a file that is not a picture crashes'),
    ('predictor.py', 'nn.init.constant_(self.head.bias, 1.0 / count)', 'nn.init.constant_(self.head.bias, 1.0)', 'the weights start too large'),
    ('predictor.py', 'return torch.ones(thumb.shape[0], 1, device=thumb.device)', 'return torch.zeros(thumb.shape[0], 1, device=thumb.device)', 'the one-table model returns a black table'),
    ('predictor.py', '(np.asarray(small, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy()', '(np.asarray(small, dtype=np.float32) / 255.0).transpose(2, 1, 0).copy()', 'the thumbnail is turned on its side'),
    ('export.py', 'dynamic_axes={"thumb": {0: "batch"}, "lut": {0: "batch"}, "weights": {0: "batch"}}', 'dynamic_axes=None', 'the exported model takes one picture only'),
    ('infer.py', 'return lut[0], w[0]', 'return lut[0], w[0] * 0', 'the weights are lost'),
]


def run_tests(package_parent: Path) -> bool:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(package_parent), str(ROOT / "tests"), str(ROOT / "tools")])
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", str(ROOT / "tests"),
                           "--rootdir", str(package_parent), "-c", os.devnull],
                          cwd=package_parent, env=env, capture_output=True, text=True)
    return done.returncode == 0


def main() -> int:
    survivors = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clean = tmp / "clean"
        shutil.copytree(ROOT / "adaptivelut", clean / "adaptivelut", ignore=shutil.ignore_patterns("__pycache__"))
        if not run_tests(clean):
            print("the tests fail on the unbroken copy; nothing can be concluded")
            return 2
        for n, (name, find, put, what) in enumerate(MUTANTS, start=1):
            work = tmp / f"m{n}"
            shutil.copytree(clean / "adaptivelut", work / "adaptivelut", ignore=shutil.ignore_patterns("__pycache__"))
            path = work / "adaptivelut" / name
            text = path.read_text(encoding="utf-8")
            if text.count(find) != 1:
                print(f"{n:2d}. NOT APPLIED ({name}): the text to change was found {text.count(find)} times: {what}")
                survivors.append(what)
                continue
            path.write_text(text.replace(find, put), encoding="utf-8")
            caught = not run_tests(work)
            print(f"{n:2d}. {'caught  ' if caught else 'SURVIVED'} {name}: {what}", flush=True)
            if not caught:
                survivors.append(what)
    print(f"{len(MUTANTS) - len(survivors)} of {len(MUTANTS)} caught")
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
