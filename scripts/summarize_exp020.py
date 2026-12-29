"""EXP-020 tables from per-category JSON files. Usage: summarize_exp020.py <folder with mvtec_*.json / ad2_*.json> [out.json]"""
import json
import sys
from pathlib import Path

import numpy as np

src = Path(sys.argv[1])
summary = {}
for kind, n_cat in (("mvtec", 15), ("ad2", 8)):
    files = sorted(src.rglob(f"{kind}_*.json"))
    cats = {(d := json.loads(f.read_text()))["category"]: d["shots"] for f in files}
    print(f"\n### {kind}: {len(cats)}/{n_cat} categories")
    if not cats:
        continue
    any_cat = next(iter(cats.values()))
    for k in any_cat:
        names = any_cat[k]["0"]["metrics"]
        print(f"\n| {k}-shot | " + " | ".join(("Image AUROC", "AU-PRO 30%", "AU-PRO 5%", "vs DINOv2", "categories better / worse")) + " |\n|---|---|---|---|---|---|")
        # value[metric][variant] = array (categories, seeds)
        base = np.array([[c[k][s]["metrics"]["dino"]["image_auroc"] for s in c[k]] for c in cats.values()]) * 100
        for n in names:
            cell, row = {}, {}
            for m in ("image_auroc", "seg_AUPRO@0.3", "seg_AUPRO@0.05"):
                if m in names[n]:
                    v = np.array([[c[k][s]["metrics"][n][m] for s in c[k]] for c in cats.values()]) * 100
                    per_seed = v.mean(0)
                    row[m] = {"mean": per_seed.mean(), "std": per_seed.std(), "per_category": dict(zip(cats, v.mean(1)))}
                    cell[m] = f"{per_seed.mean():.2f} ± {per_seed.std():.2f}"
                    if m == "image_auroc":
                        d = (v - base).mean(1)
                        row["delta_per_seed"] = list((v - base).mean(0))
                        extra = f"{d.mean():+.2f} | {(d > .05).sum()} / {(d < -.05).sum()}"
            summary.setdefault(kind, {}).setdefault(k, {})[n] = row
            print(f"| {n} | " + " | ".join(cell.get(m, "") for m in ("image_auroc", "seg_AUPRO@0.3", "seg_AUPRO@0.05")) + f" | {extra} |")
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(summary, indent=1))
