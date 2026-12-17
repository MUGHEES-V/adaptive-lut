"""Scoring helpers shared by the tuning, evaluation and pilot scripts."""
from __future__ import annotations

import numpy as np

from adaptivelut.banding import DARK_CODES, banding_score
from adaptivelut.baselines import grey_world_auto_levels
from adaptivelut.controls import shadow_gain
from adaptivelut.infer import OnnxPredictor
from adaptivelut.metrics import all_metrics
from adaptivelut.render import correct, finalise_lut


def score_pair(img, target, n3: OnnxPredictor, n1: OnnxPredictor, limits) -> dict:
    """Scores of every method on one picture. `limits` is a list of shadow-gain caps (None means no cap).
    Keys: input, greyworld, n1, n3 (no cap) and n3_cap_<limit> for each cap. Each holds psnr, ssim, de2000;
    the tables also hold gain (slope near black) and band (banding score)."""
    row = {"input": all_metrics(img, target), "greyworld": all_metrics(grey_world_auto_levels(img), target)}
    lut1, _ = n1.predict(img)
    lut3, w = n3.predict(img)
    for key, lut in (("n1", lut1), ("n3", lut3)):
        lut = finalise_lut(lut)
        row[key] = {**all_metrics(correct(img, lut), target), "gain": shadow_gain(lut), "band": banding_score(lut), "band_mid": banding_score(lut, first=DARK_CODES)}
    row["n3"]["weights"] = [float(v) for v in w]
    base = finalise_lut(lut3)
    for g in limits:
        if g is None:
            continue
        lut = finalise_lut(lut3, shadow_limit=g)
        row[f"n3_cap_{g}"] = {**all_metrics(correct(img, lut), target), "gain": shadow_gain(lut), "band": banding_score(lut), "band_mid": banding_score(lut, first=DARK_CODES),
                              "changed": bool(not np.array_equal(lut, base))}
    return row


def mean_of(rows, method: str, key: str) -> float:
    return float(np.mean([r[method][key] for r in rows]))
