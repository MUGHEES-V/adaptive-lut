"""The short clip at the top of the README, made with the trained predictor on the demonstration photos.

    python tools/clip.py --photos photos --model runs/n3/predictor.onnx --out media/clip.gif --mp4 clip.mp4

It uses the photos of tools/demo.py and nothing else, with the same dull stand-ins and the same frozen shadow cap. The
three dull stand-ins of the first README picture come first, each wiped from the input to the corrected picture. The
last beat is the failure picture: of the five photos, the one that the table changes most when it is sent in as it is
(the same rule as demo.py, mean absolute change), wiped from the photo as published to the corrected one. Every
picture is the predictor's own output, and the pace is set for reading, not the speed of the tool. Needs Pillow and
ffmpeg, which the package does not.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from demo import flat, load
from PIL import Image, ImageDraw, ImageFont, ImageOps

from adaptivelut.infer import OnnxPredictor
from adaptivelut.render import correct, finalise_lut

ROOT = Path(__file__).resolve().parent.parent
GOOD = ("room-a", "house-a", "room-d")  # the rows of before-after.jpg, in order
CANDIDATES = ("room-a", "room-f", "house-a", "room-d", "sky-a")  # the photos that demo.py ranks for failure.jpg
DARK = (24, 20, 17)
FADE = 0.2
# One scene per photo: (start, end, first caption, second caption), seconds. Each scene holds the first picture, wipes
# over 0.8 s, then holds the second. The captions switch at the wipe.
SCENES = [(0.0, 2.8, "A dull, dark stand-in input", "After the predicted table"),
          (2.8, 5.2, "Another dull input", "After the predicted table"),
          (5.2, 7.6, "Another dull input", "After the predicted table"),
          (7.6, 10.6, "Where it fails: a good photo as it is", "It adds a stronger yellow cast")]
WIPE_AT, WIPE = 1.0, 0.8  # seconds after the start of a scene to the start of the wipe, and its length
LAST_WIPE_AT = 1.2  # the same, for the last scene
END = SCENES[-1][1]


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def ramp(t: float, start: float, length: float = FADE) -> float:
    return ease((t - start) / length)


def credit_of(photos: list[dict], name: str) -> str:
    row = next(p for p in photos if p["file"] == f"{name}.jpg")
    return f"Photo: {row['author'].split(' from ')[0]}, {row['licence']}"


def fit(img: np.ndarray, size) -> np.ndarray:
    return np.asarray(ImageOps.fit(Image.fromarray(img), size, Image.LANCZOS))


def frame_at(t, scenes, width, height, area, fonts):
    index = next(i for i, s in enumerate(SCENES) if t < s[1])
    start, end, cap_a, cap_b = SCENES[index]
    first, second, credit = scenes[index]
    at = LAST_WIPE_AT if index == len(SCENES) - 1 else WIPE_AT
    p = ease((t - start - at) / WIPE)
    a, b = fit(first, (width, area)), fit(second, (width, area))
    edge = round(p * width)
    pic = a.copy()
    pic[:, :edge] = b[:, :edge]
    out = np.zeros((height, width, 3), np.uint8)
    out[:] = DARK[::-1]
    out[:area] = pic
    pil = Image.fromarray(out).convert("RGBA")
    text = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(text)
    s = width / 800
    mid = area + (height - area) / 2
    switch = start + at + WIPE / 2
    for lo, hi, caption in ((start, switch, cap_a), (switch, end, cap_b)):
        alpha = min(ramp(t, lo, 0.2), 1 - ramp(t, hi - 0.2, 0.2)) if hi < END else ramp(t, lo, 0.2)
        if alpha > 0:
            draw.text((round(18 * s), mid), caption, font=fonts[0], fill=(242, 242, 242, round(255 * alpha)),
                      anchor="lm")
    draw.text((width - round(14 * s), mid), credit, font=fonts[1], fill=(150, 156, 163, 255), anchor="rm")
    pil.alpha_composite(text)
    return np.asarray(pil.convert("RGB"))


def render(scenes, width, fps, folder: Path):
    area = round(width * 3 / 4)
    height = area + round(58 * width / 800)
    height += height % 2
    fonts = (ImageFont.load_default(size=round(21 * width / 800)), ImageFont.load_default(size=round(12 * width / 800)))
    n = round(END * fps)
    for i in range(n):
        Image.fromarray(frame_at(i / fps, scenes, width, height, area, fonts)).save(folder / f"{i:04d}.png")
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="the GIF")
    ap.add_argument("--mp4", help="also write an MP4 at 1280 pixels wide")
    args = ap.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is not on the PATH")
    cap = json.loads((ROOT / "tools" / "frozen.json").read_text())["shadow_limit"]
    credits = json.loads((ROOT / "tools" / "photos.json").read_text(encoding="utf-8"))
    onnx = OnnxPredictor(args.model)
    photos = Path(args.photos)
    scenes = []
    for name in GOOD:
        orig = load(photos / f"{name}.jpg")
        dull = flat(orig)
        lut, _ = onnx.predict(dull)
        scenes.append((dull, correct(dull, finalise_lut(lut, shadow_limit=cap)), credit_of(credits, name)))
    ranked = []
    for name in CANDIDATES:
        orig = load(photos / f"{name}.jpg")
        lut, _ = onnx.predict(orig)
        res = correct(orig, finalise_lut(lut, shadow_limit=cap))
        ranked.append((float(np.abs(res.astype(int) - orig).mean()), name, orig, res))
    ranked.sort(key=lambda r: -r[0])
    _, name, orig, res = ranked[0]
    print("failure photo:", name)
    scenes.append((orig, res, credit_of(credits, name)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        n = render(scenes, 800, 12, Path(tmp))
        subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", "12", "-i", str(Path(tmp) / "%04d.png"), "-vf",
                        "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
                        ":diff_mode=rectangle", "-loop", "0", str(out)], check=True)
        print(out, out.stat().st_size, "bytes,", n, "frames")
    if args.mp4:
        with tempfile.TemporaryDirectory() as tmp:
            n = render(scenes, 1280, 24, Path(tmp))
            subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", "24", "-i", str(Path(tmp) / "%04d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "slow", "-movflags",
                            "+faststart", "-an", args.mp4], check=True)
            print(args.mp4, Path(args.mp4).stat().st_size, "bytes,", n, "frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
