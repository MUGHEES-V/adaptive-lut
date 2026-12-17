"""Write the training and tuning pictures as 256 x 256 arrays (squashed to a square), once.

    python tools/prepare.py --data data

Makes data/train_in.npy, train_tgt.npy, tune_in.npy, tune_tgt.npy (uint8) and data/split.json. The test pictures are
not touched here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import _data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    data = Path(args.data)
    train, tune, test = _data.split(data)
    pairs = _data.Pairs(data)
    for tag, group in (("train", train), ("tune", tune)):
        a = np.empty((len(group), 256, 256, 3), np.uint8)
        b = np.empty_like(a)
        for i, n in enumerate(group):
            x, y = pairs.read(n)
            a[i], b[i] = _data.squash(x), _data.squash(y)
        np.save(data / f"{tag}_in.npy", a)
        np.save(data / f"{tag}_tgt.npy", b)
        print(tag, len(group), flush=True)
    (data / "split.json").write_text(json.dumps({"train": train, "tune": tune, "test": test}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
