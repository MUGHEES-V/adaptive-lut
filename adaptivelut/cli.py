"""Command line: adaptive-lut photo.jpg --model predictor.onnx --out fixed.jpg"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .render import correct, finalise_lut


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="adaptive-lut", description="Correct a photo with a table predicted from the photo itself.")
    p.add_argument("photo")
    p.add_argument("--model", required=True, help="the exported predictor (.onnx)")
    p.add_argument("--out", required=True, help="where to write the corrected picture")
    p.add_argument("--strength", type=float, default=1.0, help="0 leaves the photo alone, 1 is the predicted table (default 1)")
    p.add_argument("--exposure", type=float, default=0.0, help="-100 to 100, 0 is no change")
    p.add_argument("--contrast", type=float, default=0.0, help="-100 to 100, 0 is no change")
    p.add_argument("--saturation", type=float, default=0.0, help="-100 to 100, 0 is no change")
    p.add_argument("--shadow-limit", type=float, default=None, help="cap the table's slope near black at this value (1 is the identity)")
    p.add_argument("--threads", type=int, default=0)
    return p


def _run(args) -> int:
    if not Path(args.photo).is_file() or not Path(args.model).is_file():
        print("error: the photo or the model file does not exist", file=sys.stderr)
        return 2
    for name in ("strength", "exposure", "contrast", "saturation"):
        v = getattr(args, name)
        if v != v or abs(v) == float("inf"):
            print(f"error: {name} is not a finite number", file=sys.stderr)
            return 2
    from .infer import OnnxPredictor

    with Image.open(args.photo) as im:
        icc = im.info.get("icc_profile")
        im = ImageOps.exif_transpose(im)
        img = np.asarray(im.convert("RGB"))
    lut, _ = OnnxPredictor(args.model, args.threads).predict(img)
    lut = finalise_lut(lut, args.strength, args.exposure, args.contrast, args.saturation, args.shadow_limit)
    out = correct(img, lut)
    Image.fromarray(out).save(args.out, quality=95, icc_profile=icc) if str(args.out).lower().endswith((".jpg", ".jpeg")) \
        else Image.fromarray(out).save(args.out, icc_profile=icc)
    return 0


def main(argv=None) -> int:
    try:
        return _run(build_parser().parse_args(argv))
    except SystemExit as e:
        return 2 if e.code not in (0, None) else 0
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
