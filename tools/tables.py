"""Print the README's tables and the pass marks from results/heldout.json (and the paper's figures from results/paper.json),
so that no figure is typed by hand.

    python tools/tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"input": "Untouched input", "greyworld": "Grey-world and auto-levels", "n1": "One learned table (N = 1)",
         "n3": "Predicted table (N = 3)"}


def main() -> int:
    r = json.loads((ROOT / "results" / "heldout.json").read_text(encoding="utf-8"))
    paper = json.loads((ROOT / "results" / "paper.json").read_text(encoding="utf-8"))
    s, cmp_, cap = r["summary"], r["compare"], r["cap_effect"]
    n = r["n"]
    c = f"n3_cap_{r['cap']}"
    print(f"Test pictures: {n}\n")
    print("| Method | PSNR (dB) | SSIM | CIEDE2000 | Slope near black | Banding score, darkest codes |\n|---|---|---|---|---|---|")
    for k, name in list(NAMES.items()) + [(c, f"Predicted table, slope near black capped at {r['cap']}")]:
        v = s[k]
        g = f"{v['gain']:.2f}" if "gain" in v else "1.00"
        b = f"{v['band']:.3f}" if "band" in v else "0.000"
        print(f"| {name} | {v['psnr']:.2f} | {v['ssim']:.3f} | {v['de2000']:.2f} | {g} | {b} |")

    print("\n| Predicted table (N = 3) against | Mean PSNR difference | Standard error | Pictures ahead |\n|---|---|---|---|")
    for o, name in (("input", "the untouched input"), ("greyworld", "grey-world and auto-levels"), ("n1", "one learned table")):
        v = cmp_[f"n3_vs_{o}"]["psnr"]
        print(f"| {name} | {v['mean_diff']:+.2f} dB | {v['stderr']:.2f} | {v['ahead']} of {v['of']} |")
    print(f"\nCIEDE2000 lower than the input on {cmp_['n3_de2000_lower_than_input']} of {n} pictures, lower than grey-world on {cmp_['n3_de2000_lower_than_greyworld']} of {n}.")
    gp = r["gain_percentiles"]
    print(f"Slope near black of the predicted tables: median {gp['50']:.2f}, 5th to 95th percentile {gp['5']:.2f} to {gp['95']:.2f}, largest {gp['100']:.2f} (the identity is 1).")

    print("\n| Cap on the slope near black | Before | After |\n|---|---|---|")
    print(f"| Banding score, darkest 32 codes | {cap['band_before']:.3f} | {cap['band_after']:.3f} |")
    print(f"| Banding score, codes 32 to 64 | {cap['band_mid_before']:.3f} | {cap['band_mid_after']:.3f} |")
    pc, dc = cap["psnr_change"], cap["de2000_change"]
    print(f"| Mean PSNR change | | {pc['mean_diff']:+.3f} dB (standard error {pc['stderr']:.3f}) |")
    print(f"| Mean CIEDE2000 change | | {dc['mean_diff']:+.3f} (standard error {dc['stderr']:.3f}) |")
    above = sum(x["n3"]["gain"] > r["cap"] + 1e-6 for x in r["rows"])
    print(f"Tables changed by the cap, as the result file flags them: {cap['changed']} of {n}. That flag also counts float rounding in the rebuild; "
          f"tables whose slope near black was above the cap before capping: {above} of {n}.")

    sy = r["synthetic"]
    print("\nSynthetic gain tables, banding score (darkest 32 codes): " + ", ".join(f"gain {k}: {v:.2f}" for k, v in sy["scores"].items())
          + f"; gain 8 capped at 2: {sy['gain8_capped_at_2']:.2f}")

    t, f = r["timing"], r["files"]
    print(f"\nPredictor on a processor: {1000 * t['predict_seconds_median']:.1f} ms median per picture (thumbnail and network). "
          f"Applying the table to a {t['picture_12mp'][1]} x {t['picture_12mp'][0]} picture: {t['apply_12mp_seconds']:.1f} s. "
          f"Predictor file {f['n3_onnx_bytes'] / 1e6:.2f} MB, {f['n3_parameters']:,} parameters in the model with its three tables.")
    oo = r["onnx_vs_torch"]
    print(f"Exported against PyTorch table, largest difference {oo['max_abs_difference']:.1e} on {oo['pictures']} pictures.")
    ct = r["controls"]
    print(f"Controls on real tables: zero changes nothing on {ct['zero_identical']} of {n}; old scale byte-identical on {ct['legacy_identical']} of {n}; extremes safe on {ct['extremes_safe']} of {n}.")

    p3, pn1, pw = paper["table_3_ours"], paper["table_2_ablation"]["N=1"], paper["table_2_ablation"]["N=1 without CNN"]
    print(f"\nPaper ({paper['source']}), {paper['setting']}\n  N=3 (Table 3): PSNR {p3['psnr']}, SSIM {p3['ssim']}, Delta E* {p3['delta_e']}\n"
          f"  N=1 without the CNN, the nearest to my N = 1 (Table 2): {pw['psnr']}, {pw['ssim']}, {pw['delta_e']}; N=1 with the CNN: {pn1['psnr']}, {pn1['ssim']}, {pn1['delta_e']}")
    w = r["worst_vs_input"]
    print("Worst against the input (PSNR change, picture): " + ", ".join(f"{d:+.1f} {nm}" for d, nm in w))

    marks = [
        ("1 PSNR over input by 1 dB", s["n3"]["psnr"] >= s["input"]["psnr"] + 1.0, f"{s['n3']['psnr'] - s['input']['psnr']:+.2f} dB"),
        ("2 CIEDE2000 below input", s["n3"]["de2000"] < s["input"]["de2000"], f"{s['n3']['de2000']:.2f} against {s['input']['de2000']:.2f}"),
        ("3 beats grey-world on both", s["n3"]["psnr"] > s["greyworld"]["psnr"] and s["n3"]["de2000"] < s["greyworld"]["de2000"],
         f"{s['n3']['psnr']:.2f} against {s['greyworld']['psnr']:.2f} dB, {s['n3']['de2000']:.2f} against {s['greyworld']['de2000']:.2f}"),
        ("4 beats N = 1 by 0.1 dB", s["n3"]["psnr"] >= s["n1"]["psnr"] + 0.1, f"{s['n3']['psnr'] - s['n1']['psnr']:+.2f} dB"),
        ("5 ahead of input on 80 percent", cmp_["n3_vs_input"]["psnr"]["ahead"] >= 0.8 * n, f"{cmp_['n3_vs_input']['psnr']['ahead']} of {n}"),
        ("6 synthetic score rises, cap cuts gain 8 to a quarter",
         list(sy["scores"].values()) == sorted(set(sy["scores"].values())) and sy["gain8_capped_at_2"] <= 0.25 * sy["scores"]["8"],
         f"{sy['gain8_capped_at_2']:.2f} against {sy['scores']['8']:.2f}"),
        ("7 cap lowers banding by 30 percent", cap["band_after"] <= 0.7 * cap["band_before"], f"{100 * (1 - cap['band_after'] / cap['band_before']):.1f} percent"),
        ("8 cap costs at most 0.1 dB and 0.2 CIEDE2000", -pc["mean_diff"] <= 0.1 and dc["mean_diff"] <= 0.2, f"{pc['mean_diff']:+.3f} dB, {dc['mean_diff']:+.3f}"),
        ("9 codes 32 to 64 rise by at most 0.1", cap["band_mid_after"] - cap["band_mid_before"] <= 0.1, f"{cap['band_mid_after'] - cap['band_mid_before']:+.3f}"),
        ("10 cap changes at least 10 percent of tables", cap["changed"] >= 0.1 * n, f"flagged {cap['changed']} of {n}, slope above the cap on {above} of {n}"),
        ("11 zero is byte-identical", ct["zero_identical"] == n, f"{ct['zero_identical']} of {n}"),
        ("12 old scale is byte-identical", ct["legacy_identical"] == n, f"{ct['legacy_identical']} of {n}"),
        ("13 extremes and flat frames safe", ct["extremes_safe"] == n, f"{ct['extremes_safe']} of {n}"),
        ("14 ONNX matches PyTorch within 1e-4", oo["max_abs_difference"] <= 1e-4, f"{oo['max_abs_difference']:.1e}"),
    ]
    print()
    for name, ok, detail in marks:
        print(f"mark {name}: {'met' if ok else 'MISSED'} ({detail})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
