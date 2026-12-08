"""MVTec AD 2 examples: for 5 categories, one good and one bad test_public image (regular lighting), the
ground-truth mask (red contour) and AnomalyDINO's 1-shot anomaly map (job 13162, seed 0) with its image score.
Inputs pulled from the DGX into data/ad2_samples/ (git-ignored).
Usage: .venv/bin/python scripts/plot_ad2_examples.py data/ad2_samples <out.png>"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

src, out = Path(sys.argv[1]), sys.argv[2]
R = next(p for p in src.rglob("mvtec_ad_2") if (p / "vial").is_dir())
M = next(src.rglob("seed=0"))
scores = {}
for line in (src / "scores_seed0.csv").read_text().split():
    obj, sample, s = line.split(",")[:3]
    scores[(obj.split("__")[0], sample.split("/")[0])] = float(s)

cats = [("vial", "good"), ("sheet_metal", "good"), ("walnuts", "ok"), ("can", "fails"), ("wallplugs", "fails")]
fig, ax = plt.subplots(len(cats), 4, figsize=(16, 3.6 * len(cats)))
for r, (c, verdict) in enumerate(cats):
    for j, kind in enumerate(("good", "bad")):
        img = np.array(Image.open(R / c / "test_public" / kind / "000_regular.png").convert("RGB"))
        amap = np.load(M / f"{c}__regular" / "test" / kind / "000_regular.npy")
        a = ax[r, 2 * j]
        a.imshow(img)
        if kind == "bad":
            mask = np.array(Image.open(R / c / "test_public" / "ground_truth" / "bad" / "000_regular_mask.png").convert("L")) > 0
            a.contour(mask, levels=[0.5], colors="red", linewidths=1.5)
        a.set_title(f"{c}: {'NORMAL' if kind == 'good' else 'DEFECT (red = mask)'}", fontsize=10)
        b = ax[r, 2 * j + 1]
        im = b.imshow(amap, cmap="inferno", vmin=0, vmax=0.6)
        b.set_title(f"anomaly map, image score {scores[(c, kind)]:.3f}", fontsize=10)
    ax[r, 0].set_ylabel(f"{c}\n(method {verdict})", fontsize=12)
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
fig.colorbar(im, ax=ax, shrink=0.4, label="cosine distance to nearest reference patch")
fig.suptitle("MVTec AD 2 test_public, regular lighting, AnomalyDINO 1-shot 448 px (job 13162, seed 0). "
             "A working method gives the DEFECT a higher score than the NORMAL image.", fontsize=12)
fig.savefig(out, dpi=80, bbox_inches="tight")
print("saved", out)
