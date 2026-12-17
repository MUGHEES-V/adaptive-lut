"""Fetch the two picture sets and the two name lists, and check them against SHA-256 values.

    python tools/fetch_data.py --out data

The pictures are MIT-Adobe FiveK (Bychkovsky et al., CVPR 2011), as packed by the RSFNet authors on Hugging Face
(Vicky0522/MIT-Adobe5k-for-RSFNet). That copy has no licence card of its own. FiveK is under the Adobe/MIT research
licence: research use only, not commercial, copyright notice kept. Nothing from it is put in this repository.

  zeroed_as_shot.zip   the input: the raw file rendered flat, as a Lightroom zero setting would
  expertC.zip          the target: the same frame retouched by expert C
  train.txt, test.txt  the copy's own split (4500 and 498 names)

The pictures in this copy are 512 pixels on the long side, not the 480p of the paper. Each zip is about 4.5 GB.
The zip hashes are the ones the host publishes, and they match the copies I downloaded. The two name lists have no
published hash; the values here are those of the copies I used.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/Vicky0522/MIT-Adobe5k-for-RSFNet/resolve/de2c50501b7f37cb2318a9c76e46f759aeecb37b/"
FILES = {
    "zeroed_as_shot.zip": "cd61113b2d54e8c54510cb25c86603ab7e974621c8ae78b04a3fbef61b6f9f45",
    "expertC.zip": "ae63f673e51d11db69a42137d19bf714dc39615bcf4387cdae7beda4ff400c2f",
    "train.txt": "d8641a536b15ea19a04790a6d286afe65651249d23584443ea1683ad9b9d0483",
    "test.txt": "215d69b7b747750d616a6763dab2ca6778f6d092de0f3a5473a4417ac5aab709",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, want in FILES.items():
        path = out / name
        if not path.exists():
            print(f"fetching {name}", flush=True)
            with urllib.request.urlopen(BASE + name, timeout=120) as r, open(path, "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
        got = sha256(path)
        if want is None:
            print(f"{name}: SHA-256 {got} (no published hash; record it)")
        elif got != want:
            print(f"{name}: SHA-256 is {got}, expected {want}", file=sys.stderr)
            bad += 1
        else:
            print(f"{name}: ok")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
