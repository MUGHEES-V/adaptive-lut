"""Reading the two zips and the split. Nothing here writes pixels outside the data folder."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from adaptivelut.predictor import THUMB

BLOCK = 25      # tuning images are taken in runs of this many neighbouring names
EVERY = 18      # one run in this many goes to the tuning side (250 of 4500)


def names(path: Path) -> list[str]:
    return sorted(Path(path).read_text().split())


def split(data: Path):
    """(train, tune, test). Tuning is whole runs of 25 consecutive names, so that burst shots of one scene
    stay on one side. Test is the copy's own test list."""
    pool, test = names(data / "train.txt"), names(data / "test.txt")
    if set(pool) & set(test):
        raise SystemExit("a name is in both the train list and the test list")
    tune = [n for i, n in enumerate(pool) if (i // BLOCK) % EVERY == 0]
    train = [n for n in pool if n not in set(tune)]
    return train, tune, test


class Pairs:
    """Reads (input, target) pictures by name from the two zips."""

    def __init__(self, data: Path):
        self.inp = zipfile.ZipFile(data / "zeroed_as_shot.zip")
        self.tgt = zipfile.ZipFile(data / "expertC.zip")

    def read(self, name: str):
        a = np.asarray(Image.open(io.BytesIO(self.inp.read(name))).convert("RGB"))
        b = np.asarray(Image.open(io.BytesIO(self.tgt.read(name))).convert("RGB"))
        if a.shape != b.shape:
            raise ValueError(f"{name}: input and target differ in size {a.shape} {b.shape}")
        return a, b


def squash(img: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(img).resize((THUMB, THUMB), Image.BILINEAR))
