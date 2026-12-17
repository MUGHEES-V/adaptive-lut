"""The held-out run: the 498 test pictures, every method, the banding and control checks, the exported-model check.

    python tools/evaluate.py --data data --n3 runs/n3 --n1 runs/n1

`--n3` and `--n1` are run folders holding model.pt and predictor.onnx. Run once, after tools/tune.py wrote
results/tuning.json and tools/frozen.json was committed. Writes results/heldout.json and refuses to run if it exists.
`--rehearsal` runs the same code on the 250 tuning pictures and writes results/rehearsal.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime
import torch

import _data
import _run
from adaptivelut.banding import DARK_CODES, banding_score, gain_lut
from adaptivelut.controls import apply_controls, apply_controls_legacy, limit_shadow_gain, shadow_gain
from adaptivelut.export import load_model
from adaptivelut.infer import OnnxPredictor
from adaptivelut.predictor import thumbnail
from adaptivelut.render import correct, finalise_lut

ROOT = Path(__file__).resolve().parent.parent
EXTREMES = [(-100, -100, -100), (100, 100, 100), (100, -100, 100), (-100, 100, -100), (100, 0, -100), (1e9, -1e9, 1e9)]
LEGACY, SIGNED = (150, 50, 120), (50, -50, 20)


def stats(a, b):
    d = np.asarray(a) - np.asarray(b)
    return {"mean_diff": float(d.mean()), "stderr": float(d.std(ddof=1) / np.sqrt(len(d))), "ahead": int((d > 0).sum()), "of": int(len(d))}


def checks(img, onnx: OnnxPredictor, cap) -> dict:
    """The control checks on one picture, using its own predicted table."""
    raw, _ = onnx.predict(img)
    base = correct(img, np.clip(raw, 0.0, 1.0))  # the pipeline clamps the table's entries first
    zero = correct(img, finalise_lut(raw, 1.0, 0, 0, 0)).tobytes() == base.tobytes()
    clean = finalise_lut(raw)
    legacy = correct(img, apply_controls_legacy(clean, *LEGACY)).tobytes() == correct(img, apply_controls(clean, *SIGNED)).tobytes()
    safe = True
    for c in EXTREMES:
        lut = finalise_lut(raw, 1.0, *c, shadow_limit=cap)
        out = correct(img, lut)
        safe &= bool(np.isfinite(lut).all() and lut.min() >= 0 and lut.max() <= 1 and out.shape == img.shape and out.dtype == np.uint8)
    for v in (0, 128, 255):
        flat = np.full((17, 23, 3), v, np.uint8)
        for c in EXTREMES:
            out = correct(flat, finalise_lut(raw, 1.0, *c, shadow_limit=cap))
            safe &= out.shape == flat.shape and out.dtype == np.uint8
    return {"zero_identical": zero, "legacy_identical": legacy, "extremes_safe": safe}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--n3", required=True)
    ap.add_argument("--n1", required=True)
    ap.add_argument("--rehearsal", action="store_true")
    args = ap.parse_args()
    out_path = ROOT / "results" / ("rehearsal.json" if args.rehearsal else "heldout.json")
    if out_path.exists():
        print(f"{out_path} exists; the held-out run is made once. Nothing was run.")
        return 1
    cap = json.loads((ROOT / "tools" / "frozen.json").read_text())["shadow_limit"]
    data = Path(args.data)
    train, tune, test = _data.split(data)
    names = tune if args.rehearsal else test
    pairs = _data.Pairs(data)
    n3 = OnnxPredictor(str(Path(args.n3) / "predictor.onnx"))
    n1 = OnnxPredictor(str(Path(args.n1) / "predictor.onnx"))
    torch_model = load_model(str(Path(args.n3) / "model.pt"))
    limits = [cap] if cap is not None else []
    rows, chk, onnx_gap = [], [], []
    for i, n in enumerate(names):
        img, tgt = pairs.read(n)
        row = _run.score_pair(img, tgt, n3, n1, limits)
        row["name"] = n
        row["checks"] = checks(img, n3, cap)
        if i < 50:
            with torch.no_grad():
                t_lut, _ = torch_model.luts(torch.from_numpy(thumbnail(img))[None])
            onnx_gap.append(float(np.abs(t_lut[0].numpy() - n3.predict(img)[0]).max()))
        rows.append(row)
    methods = ["input", "greyworld", "n1", "n3"] + ([f"n3_cap_{cap}"] if cap is not None else [])
    summary = {m: {k: _run.mean_of(rows, m, k) for k in ("psnr", "ssim", "de2000")} for m in methods}
    for m in methods[2:]:
        for k in ("band", "band_mid", "gain"):
            summary[m][k] = _run.mean_of(rows, m, k)
    col = lambda m, k: [r[m][k] for r in rows]
    compare = {f"n3_vs_{o}": {k: stats(col("n3", k), col(o, k)) for k in ("psnr",)} for o in ("input", "greyworld", "n1")}
    compare["n3_de2000_lower_than_input"] = int(sum(a < b for a, b in zip(col("n3", "de2000"), col("input", "de2000"))))
    compare["n3_de2000_lower_than_greyworld"] = int(sum(a < b for a, b in zip(col("n3", "de2000"), col("greyworld", "de2000"))))
    result = {"n": len(rows), "rehearsal": args.rehearsal, "cap": cap, "summary": summary, "compare": compare}
    if cap is not None:
        c = f"n3_cap_{cap}"
        result["cap_effect"] = {"changed": int(sum(r[c]["changed"] for r in rows)),
                                "band_before": summary["n3"]["band"], "band_after": summary[c]["band"],
                                "band_mid_before": summary["n3"]["band_mid"], "band_mid_after": summary[c]["band_mid"],
                                "psnr_change": stats(col(c, "psnr"), col("n3", "psnr")), "de2000_change": stats(col(c, "de2000"), col("n3", "de2000"))}
    g = np.array(col("n3", "gain"))
    result["gain_percentiles"] = {str(p): float(np.percentile(g, p)) for p in (5, 50, 95, 100)}
    sweep = (1, 2, 4, 8)
    result["synthetic"] = {"scores": {str(x): banding_score(gain_lut(x)) for x in sweep},
                           "gain8_capped_at_2": banding_score(limit_shadow_gain(gain_lut(8), 2.0)), "dark_codes": DARK_CODES}
    result["controls"] = {k: int(sum(r["checks"][k] for r in rows)) for k in ("zero_identical", "legacy_identical", "extremes_safe")}
    result["onnx_vs_torch"] = {"max_abs_difference": float(max(onnx_gap)), "pictures": len(onnx_gap)}
    per = sorted(((r["n3"]["psnr"] - r["input"]["psnr"], r["name"]) for r in rows))
    result["worst_vs_input"] = per[:5]
    result["best_vs_input"] = per[-5:]
    # timing on a processor
    img = pairs.read(names[0])[0]
    big = np.asarray(__import__("PIL.Image", fromlist=["Image"]).fromarray(img).resize((4000, 3000)))
    t = []
    for _ in range(5):
        t0 = time.perf_counter(); lut, _ = n3.predict(img); t.append(time.perf_counter() - t0)
    t1 = time.perf_counter(); correct(big, finalise_lut(lut, shadow_limit=cap)); t_big = time.perf_counter() - t1
    result["timing"] = {"predict_seconds_median": float(np.median(t)), "apply_12mp_seconds": t_big, "picture_12mp": [3000, 4000]}
    result["files"] = {"n3_onnx_bytes": (Path(args.n3) / "predictor.onnx").stat().st_size, "n1_onnx_bytes": (Path(args.n1) / "predictor.onnx").stat().st_size,
                       "n3_parameters": int(sum(p.numel() for p in torch_model.parameters()))}
    result["machine"] = {"python": platform.python_version(), "onnxruntime": onnxruntime.__version__, "torch": torch.__version__, "cpu": platform.processor(), "threads_default": True}
    result["rows"] = rows
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("rows",)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
