"""A look at a short training run on the tuning side only, before any mark is written.

    python tools/pilot.py --data data --n3 runs/pilot3/predictor.onnx --n1 runs/pilot1/predictor.onnx --out results/pilot.json

Prints how steep the learned tables are near black, how the banding score behaves, and how the methods score on the
250 tuning pictures. The test pictures are not read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import _data
import _run
from adaptivelut.banding import banding_score, gain_lut
from adaptivelut.controls import limit_shadow_gain, shadow_gain
from adaptivelut.infer import OnnxPredictor


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n3", required=True)
    ap.add_argument("--n1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limits", type=float, nargs="*", default=[1.25, 1.5, 2.0, 3.0])
    args = ap.parse_args()
    data = Path(args.data)
    _, tune, _ = _data.split(data)
    pairs = _data.Pairs(data)
    n3, n1 = OnnxPredictor(args.n3), OnnxPredictor(args.n1)
    rows = [_run.score_pair(*pairs.read(n), n3, n1, args.limits) for n in tune]
    methods = ["input", "greyworld", "n1", "n3"] + [f"n3_cap_{g}" for g in args.limits]
    summary = {m: {k: _run.mean_of(rows, m, k) for k in ("psnr", "ssim", "de2000")} for m in methods}
    for m in methods[2:]:
        summary[m].update(mean_band=_run.mean_of(rows, m, "band"), mean_gain=_run.mean_of(rows, m, "gain"))
    for m in ("n1", "n3"):
        g = np.array([r[m]["gain"] for r in rows])
        b = np.array([r[m]["band"] for r in rows])
        summary[m].update(gain_percentiles={p: float(np.percentile(g, p)) for p in (5, 50, 95, 100)},
                          band_percentiles={p: float(np.percentile(b, p)) for p in (5, 50, 95, 100)})
    sweep = {str(g): banding_score(gain_lut(g)) for g in (1, 1.5, 2, 3, 4, 6, 8)}
    sweep_limited = {str(g): banding_score(limit_shadow_gain(gain_lut(g), 2.0)) for g in (1, 1.5, 2, 3, 4, 6, 8)}
    out = {"n": len(rows), "summary": summary, "synthetic_gain_sweep": sweep, "synthetic_gain_sweep_capped_at_2": sweep_limited}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
