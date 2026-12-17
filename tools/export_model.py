"""Export a trained run to ONNX (thumbnail in, table and weights out).

    python tools/export_model.py --run runs/n3 --out runs/n3/predictor.onnx
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from adaptivelut.export import export_onnx, load_model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model = load_model(str(Path(args.run) / "model.pt"))
    export_onnx(model, args.out)
    data = Path(args.out).read_bytes()
    print(f"{args.out}: {len(data)} bytes, SHA-256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
