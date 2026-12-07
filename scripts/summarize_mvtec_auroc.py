"""Summarize AnomalyDINO 1-shot image AUROC over seeds and compare with the paper.
Usage: python scripts/summarize_mvtec_auroc.py results/<run> [out_dir=reports]  -> writes <out_dir>/mvtec_1shot_auroc_<run>.md"""
import json, sys
from pathlib import Path
import numpy as np

run = Path(sys.argv[1])
# WACV 2025 supplement, Table 6: AnomalyDINO-S (672), 1-shot, image AUROC mean and std over 3 runs
PAPER672 = {"bottle": (99.7, .2), "cable": (92.7, .8), "capsule": (90.2, 5.5), "carpet": (100.0, 0), "grid": (99.1, .2),
            "hazelnut": (97.5, 2.6), "leather": (100.0, 0), "metal_nut": (99.9, .1), "pill": (93.7, .9), "screw": (93.2, .3),
            "tile": (100.0, 0), "toothbrush": (97.4, .5), "transistor": (90.9, 1.2), "wood": (98.0, .2), "zipper": (97.4, .9)}
PAPER_MEAN = {448: (96.5, .4), 672: (96.6, .4)}  # main paper Table 2 (448) and supplement Table 6 (672)

res = {}
for r in (448, 672):
    files = sorted(run.glob(f"results_MVTec/*_{r}/*/metrics_seed=*.json"))
    seeds = [json.loads(f.read_text()) for f in files]
    res[r] = {c: 100 * np.array([s[c]["classification_AUROC"] for s in seeds]) for c in PAPER672}
    res[r]["_mean"] = np.mean([res[r][c] for c in PAPER672], axis=0)  # category mean, per seed
    res[r]["_n"] = len(seeds)
    t = np.concatenate([np.loadtxt(f, delimiter=",", skiprows=1, usecols=4) for f in run.glob(f"results_MVTec/*_{r}/*/measurements_seed=*.csv")])
    res[r]["_ms"] = np.median(t) * 1000

f = lambda a: f"{a.mean():.1f} ± {a.std(ddof=0):.1f}"
lines = [f"# AnomalyDINO 1-shot image AUROC on MVTec AD ({run.name})", "",
         f"Our runs: official code, DINOv2 ViT-S/14, agnostic preprocessing, 1 normal reference image, {res[448]['_n']} seeds per resolution, A100 1g.10gb slice. "
         "Paper: WACV 2025 supplement Table 6 (672 px, per category) and main paper Table 2 (448 px mean). Mean ± std over seeds, in %.", "",
         "| Category | Ours 448 px | Ours 672 px | Paper 672 px | Ours 672 − paper |", "|---|---|---|---|---|"]
for c in PAPER672:
    p = PAPER672[c]
    lines.append(f"| {c} | {f(res[448][c])} | {f(res[672][c])} | {p[0]:.1f} ± {p[1]:.1f} | {res[672][c].mean() - p[0]:+.1f} |")
lines.append(f"| **Mean (15 categories)** | **{f(res[448]['_mean'])}** (paper {PAPER_MEAN[448][0]}) | **{f(res[672]['_mean'])}** | **{PAPER_MEAN[672][0]} ± {PAPER_MEAN[672][1]}** | **{res[672]['_mean'].mean() - PAPER_MEAN[672][0]:+.1f}** |")
lines += ["", f"Median inference time per test image (official runner, all seeds): {res[448]['_ms']:.0f} ms at 448 px, {res[672]['_ms']:.0f} ms at 672 px."]
out = Path(sys.argv[2] if len(sys.argv) > 2 else "reports") / f"mvtec_1shot_auroc_{run.name}.md"; out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
