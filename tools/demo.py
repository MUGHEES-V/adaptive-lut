"""Make the three demonstration pictures in media/ from the credited photos (see tools/photos.json).

    python tools/fetch_photos.py --out photos
    python tools/demo.py --photos photos --model runs/n3/predictor.onnx --out media

The photos are ordinary well-exposed pictures, not FiveK inputs, so a flat dark stand-in is made from each by lowering
the exposure by about a stop and a half and washing the colour out a little. That stand-in is what the model sees. The
original photo is shown beside the result for comparison only; it is not the target of anything.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from adaptivelut.banding import banding_score, grey_response
from adaptivelut.infer import OnnxPredictor
from adaptivelut.render import correct, finalise_lut

ROOT = Path(__file__).resolve().parent.parent
CELL = (400, 300)


def load(path: Path, long_side: int = 1200) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((long_side, long_side), Image.LANCZOS)
        return np.asarray(im)


def cell(img: np.ndarray, label: str, size=CELL) -> Image.Image:
    im = ImageOps.fit(Image.fromarray(img), size, Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, size[0], 16], fill=(0, 0, 0))
    d.text((4, 2), label, fill=(255, 255, 255))
    return im


def sheet(rows: list[list[Image.Image]]) -> Image.Image:
    w, h = rows[0][0].size
    out = Image.new("RGB", (w * len(rows[0]), h * len(rows)))
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            out.paste(im, (c * w, r * h))
    return out


def flat(img: np.ndarray, stops: float = 1.5, wash: float = 0.15) -> np.ndarray:
    """A dull, dark stand-in for a raw rendering."""
    f = img.astype(np.float32) / 255.0
    lin = np.where(f <= 0.04045, f / 12.92, ((f + 0.055) / 1.055) ** 2.4) * 2.0 ** -stops
    y = (lin * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(axis=-1, keepdims=True)
    lin = y + (lin - y) * (1 - wash)
    enc = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.maximum(lin, 0) ** (1 / 2.4) - 0.055)
    return np.clip(np.rint(enc * 255), 0, 255).astype(np.uint8)


def save(im: Image.Image, path: Path) -> None:
    for q in (88, 80, 72, 64):
        im.save(path, quality=q, optimize=True)
        if path.stat().st_size < 480_000:
            return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cap = json.loads((ROOT / "tools" / "frozen.json").read_text())["shadow_limit"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    onnx = OnnxPredictor(args.model)
    photos = Path(args.photos)

    # 1. before and after on dull dark stand-ins
    rows = []
    for name in ("room-a", "house-a", "room-d"):
        orig = load(photos / f"{name}.jpg")
        dull = flat(orig)
        lut, _ = onnx.predict(dull)
        rows.append([cell(dull, "input (dull stand-in)"), cell(correct(dull, finalise_lut(lut, shadow_limit=cap)), f"corrected, cap {cap}"), cell(orig, "the photo as published")])
    save(sheet(rows), out / "before-after.jpg")

    # 2. banding: a dark smooth region, and a ramp, through the table with no cap and with two caps
    sky = load(photos / "sky-a.jpg")
    crop = sky[: sky.shape[0] // 4, sky.shape[1] // 4: sky.shape[1] // 4 + 800]
    dark = flat(crop, stops=5.5, wash=0.0)  # the bright sky becomes a smooth dark gradient, codes of about 10 to 40
    lut, _ = onnx.predict(dark)
    stretch = lambda a: np.clip(a.astype(np.float32) * 4.0, 0, 255).astype(np.uint8)  # only for the dark input, so that it can be seen
    ramp = np.repeat((np.arange(48, dtype=np.uint8)[None, :, None]).repeat(3, axis=2), 1, axis=0).repeat(8, axis=1).repeat(60, axis=0)
    panels = []
    for tag, c in (("input", None), ("no cap", "none"), (f"cap {cap} (frozen)", cap), ("cap 1.25", 1.25)):
        if c is None:
            table, shown, rr = None, dark, ramp
            score = 0.0
        else:
            table = finalise_lut(lut, shadow_limit=None if c == "none" else c)
            shown, rr = correct(dark, table), correct(ramp, table)
            score = banding_score(table)
        show = stretch if c is None else (lambda a: a)
        top = cell(show(shown), f"{tag}, banding {score:.2f}", (400, 200))
        bottom = Image.fromarray(show(rr)).resize((400, 60))
        panel = Image.new("RGB", (400, 260))
        panel.paste(top, (0, 0)); panel.paste(bottom, (0, 200))
        panels.append(panel)
    note = Image.new("RGB", (1600, 18), (0, 0, 0))
    ImageDraw.Draw(note).text((4, 3), "the input panel is shown four times brighter so that it can be seen; the others are as the table gives them. Lower strip: grey codes 0 to 47", fill=(255, 255, 255))
    page = Image.new("RGB", (1600, 278))
    page.paste(sheet([panels]), (0, 0)); page.paste(note, (0, 260))
    save(page, out / "banding.jpg")

    # 3. failure: well-exposed photos sent in as they are. The two that the table changes most (mean absolute change) are shown.
    shown = []
    for name in ("room-a", "room-f", "house-a", "room-d", "sky-a"):
        orig = load(photos / f"{name}.jpg")
        lut, _ = onnx.predict(orig)
        res = correct(orig, finalise_lut(lut, shadow_limit=cap))
        shown.append((float(np.abs(res.astype(int) - orig).mean()), name, orig, res))
    shown.sort(key=lambda s: -s[0])
    print("mean change of each photo sent in as it is:", [(n, round(d, 1)) for d, n, _, _ in shown])
    rows = [[cell(o, f"{n} as published, sent in as it is"), cell(r, "corrected")] for _, n, o, r in shown[:2]]
    save(sheet(rows), out / "failure.jpg")
    for f in sorted(out.glob("*.jpg")):
        print(f.name, f.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
