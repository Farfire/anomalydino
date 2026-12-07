"""Summarize AnomalyDINO 1-shot PRO (segmentation) over seeds and compare with the paper.
Usage: python scripts/summarize_mvtec_pro.py results/<run> [out_dir=reports]  -> writes <out_dir>/mvtec_1shot_pro_<run>.md"""
import json, sys
from pathlib import Path
import numpy as np

run = Path(sys.argv[1])
# WACV 2025 supplement, Table 6: AnomalyDINO-S (672), 1-shot, PRO mean and std over 3 runs
PAPER672 = {"bottle": (95.9, .3), "cable": (89.4, .4), "capsule": (97.1, .3), "carpet": (97.8, 0), "grid": (97.2, .1),
            "hazelnut": (97.4, .4), "leather": (97.9, .1), "metal_nut": (94.2, 0), "pill": (97.3, .1), "screw": (93.4, .4),
            "tile": (88.0, .2), "toothbrush": (94.0, .8), "transistor": (67.3, 2.1), "wood": (94.7, .1), "zipper": (89.2, 1.2)}
PAPER_MEAN = {448: (91.7, .1), 672: (92.7, .1)}  # main paper Table 2 (448) and supplement Table 6 (672)

res = {}
for r in (448, 672):
    seeds = [json.loads(f.read_text()) for f in sorted(run.glob(f"results_MVTec/*_{r}/*/metrics_seed=*.json"))]
    res[r] = {c: 100 * np.array([s[c][k] for s in seeds]) for c in PAPER672 for k in ["seg_AUPRO"]}
    res[r]["_mean"] = np.mean([res[r][c] for c in PAPER672], axis=0)  # category mean, per seed
    res[r]["_pix"] = 100 * np.mean([[s[c]["seg_AUROC"] for c in PAPER672] for s in seeds], axis=1)
    res[r]["_n"] = len(seeds)

f = lambda a: f"{a.mean():.1f} ± {a.std(ddof=0):.1f}"
lines = [f"# AnomalyDINO 1-shot PRO on MVTec AD ({run.name})", "",
         f"Our runs: official code, DINOv2 ViT-S/14, agnostic preprocessing, 1 normal reference image, {res[448]['_n']} seeds per resolution, A100 3g.40gb slice. "
         "PRO = area under the per-region overlap curve up to 30% false-positive rate, normalized (`seg_AUPRO`). "
         "Paper: WACV 2025 supplement Table 6 (672 px, per category) and main paper Table 2 (448 px mean). Mean ± std over seeds, in %.", "",
         "| Category | Ours 448 px | Ours 672 px | Paper 672 px | Ours 672 − paper |", "|---|---|---|---|---|"]
for c, p in PAPER672.items():
    lines.append(f"| {c} | {f(res[448][c])} | {f(res[672][c])} | {p[0]:.1f} ± {p[1]:.1f} | {res[672][c].mean() - p[0]:+.1f} |")
lines.append(f"| **Mean (15 categories)** | **{f(res[448]['_mean'])}** (paper {PAPER_MEAN[448][0]} ± {PAPER_MEAN[448][1]}) | **{f(res[672]['_mean'])}** "
             f"| **{PAPER_MEAN[672][0]} ± {PAPER_MEAN[672][1]}** | **{res[672]['_mean'].mean() - PAPER_MEAN[672][0]:+.1f}** |")
lines += ["", f"Pixel AUROC (mean of 15 categories): {f(res[448]['_pix'])} at 448 px, {f(res[672]['_pix'])} at 672 px."]
out = Path(sys.argv[2] if len(sys.argv) > 2 else "reports") / f"mvtec_1shot_pro_{run.name}.md"; out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
