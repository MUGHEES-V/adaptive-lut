"""Choose the cap on the slope near black, on the tuning pictures only.

    python tools/tune.py --data data --n3 runs/n3/predictor.onnx --n1 runs/n1/predictor.onnx

Rule (PROTOCOL.md): the smallest G in the grid whose mean tuning PSNR is within 0.05 dB of no cap and whose mean tuning
CIEDE2000 is at most 0.1 above no cap; none qualifying means no cap. Writes results/tuning.json and tools/frozen.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _data
import _run
from adaptivelut.infer import OnnxPredictor

ROOT = Path(__file__).resolve().parent.parent
GRID = [1.25, 1.5, 2.0, 3.0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n3", required=True)
    ap.add_argument("--n1", required=True)
    args = ap.parse_args()
    data = Path(args.data)
    _, tune, _ = _data.split(data)
    pairs = _data.Pairs(data)
    n3, n1 = OnnxPredictor(args.n3), OnnxPredictor(args.n1)
    rows = [_run.score_pair(*pairs.read(n), n3, n1, GRID) for n in tune]
    methods = ["input", "greyworld", "n1", "n3"] + [f"n3_cap_{g}" for g in GRID]
    summary = {m: {k: _run.mean_of(rows, m, k) for k in ("psnr", "ssim", "de2000")} for m in methods}
    for m in methods[2:]:
        summary[m].update(band=_run.mean_of(rows, m, "band"), band_mid=_run.mean_of(rows, m, "band_mid"), gain=_run.mean_of(rows, m, "gain"))
    base = summary["n3"]
    chosen = None
    for g in GRID:
        s = summary[f"n3_cap_{g}"]
        if s["psnr"] >= base["psnr"] - 0.05 and s["de2000"] <= base["de2000"] + 0.1:
            chosen = g
            break
    out = {"n": len(rows), "grid": GRID, "chosen": chosen, "summary": summary}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "tuning.json").write_text(json.dumps(out, indent=1))
    (ROOT / "tools" / "frozen.json").write_text(json.dumps({"shadow_limit": chosen}, indent=1) + "\n")
    for m, s in summary.items():
        print(m, {k: round(v, 3) for k, v in s.items()})
    print("chosen cap:", chosen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
