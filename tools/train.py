"""Train the predictor and the basis tables on the training pictures (256 x 256 squashed, from tools/prepare.py).

    python <gpu launcher> --name adaptive-lut-train -- python tools/train.py --data data --out runs/n3 --count 3

Loss is mean squared error against the retouched target, plus 1e-4 times the smoothness penalty and 10 times the
monotonicity penalty on the basis tables (the paper's weights). `--count 1` learns one table for every photo.
Every run takes the same number of steps and keeps the last state; nothing is chosen on the tuning pictures.
The tuning pictures are scored for a log line only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from adaptivelut.predictor import AdaptiveLut
from adaptivelut.regularisers import monotonicity, smoothness
from adaptivelut.trilinear import apply_lut_torch


def to_t(a: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(a).to(device).permute(0, 3, 1, 2).float().div(255.0)


@torch.no_grad()
def score(model, a, b, device) -> float:
    """PSNR of the 8-bit output on the tuning pictures, mean over pictures."""
    model.eval()
    out = []
    for i in range(0, len(a), 50):
        x, y = to_t(a[i:i + 50], device), to_t(b[i:i + 50], device)
        p = (model(x)[0].clamp(0, 1) * 255).round() / 255
        mse = ((p - y) ** 2).mean(dim=(1, 2, 3))
        out += (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).tolist()
    model.train()
    return float(np.mean(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smooth", type=float, default=1e-4)
    ap.add_argument("--mono", type=float, default=10.0)
    ap.add_argument("--budget-seconds", type=float, default=3000)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    a, b = np.load(data / "train_in.npy"), np.load(data / "train_tgt.npy")
    ta, tb = np.load(data / "tune_in.npy"), np.load(data / "tune_tgt.npy")
    model = AdaptiveLut(args.count).to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    log = open(out / "log.jsonl", "a")
    t0 = time.time()
    done = 0
    for step in range(1, args.steps + 1):
        idx = rng.integers(len(a), size=args.batch)
        x, y = to_t(a[idx], device), to_t(b[idx], device)
        if rng.random() < 0.5:
            x, y = x.flip(3), y.flip(3)
        pred, lut, _ = model(x)
        mse = ((pred - y) ** 2).mean()
        sm, mo = smoothness(model.basis), monotonicity(model.basis)
        loss = mse + args.smooth * sm + args.mono * mo
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        done = step
        if step % 1000 == 0 or step == args.steps:
            rec = {"step": step, "mse": float(mse), "smooth": float(sm), "mono": float(mo), "tune_psnr": score(model, ta, tb, device),
                   "seconds": round(time.time() - t0)}
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if time.time() - t0 > args.budget_seconds:
            print("budget reached", flush=True)
            break
    torch.save({"model": model.state_dict(), "count": args.count, "n": model.n, "steps": done}, out / "model.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
