"""MVTec AD 2: 5 categories x (one normal image, one defective image) under different lighting conditions, plus a zoom
on the defect with the DINOv2 patch grid at 448 px (one cell = what the model sees as one token).
Inputs pulled from the DGX into data/ad2_samples/ (git-ignored).
Usage: .venv/bin/python scripts/plot_ad2_lighting_examples.py data/ad2_samples <out.png>"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

src, out = Path(sys.argv[1]), sys.argv[2]
R = next(p for p in src.rglob("mvtec_ad_2") if (p / "vial").is_dir())
rows = [("can", "overexposed", "shift_2"), ("wallplugs", "underexposed", "shift_1"), ("fabric", "shift_3", "overexposed"),
        ("walnuts", "shift_1", "underexposed"), ("vial", "regular", "shift_3")]
load = lambda p: np.array(Image.open(p).convert("RGB"))

fig, ax = plt.subplots(len(rows), 3, figsize=(15, 4.2 * len(rows)), gridspec_kw={"width_ratios": [1, 1, 0.8]})
for r, (c, lg, lb) in enumerate(rows):
    tp = R / c / "test_public"
    good, bad = load(tp / "good" / f"001_{lg}.png"), load(tp / "bad" / f"002_{lb}.png")
    mask = np.array(Image.open(tp / "ground_truth" / "bad" / f"002_{lb}_mask.png").convert("L")) > 0
    ax[r, 0].imshow(good); ax[r, 0].set_title(f"{c}: NORMAL, lighting = {lg}", fontsize=11)
    ax[r, 1].imshow(bad); ax[r, 1].contour(mask, levels=[0.5], colors="red", linewidths=1.5)
    ys, xs = np.nonzero(mask)
    patch = min(mask.shape) / 32  # 448 px short side / 14 px DINOv2 patches = 32 tokens
    pad = int(max(3 * patch, (np.ptp(ys) + np.ptp(xs)) / 2))
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, mask.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, mask.shape[1])
    ax[r, 1].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="yellow", lw=2))
    ax[r, 1].set_title(f"{c}: DEFECT, lighting = {lb} (red = defect, {100 * mask.mean():.2f}% of image)", fontsize=11)
    z = ax[r, 2]
    z.imshow(bad[y0:y1, x0:x1], extent=(x0, x1, y1, y0)); z.contour(np.arange(x0, x1), np.arange(y0, y1), mask[y0:y1, x0:x1], levels=[0.5], colors="red", linewidths=1.5)
    for g in np.arange(0, mask.shape[1], patch):
        if x0 <= g <= x1: z.axvline(g, color="cyan", lw=0.6, alpha=0.7)
    for g in np.arange(0, mask.shape[0], patch):
        if y0 <= g <= y1: z.axhline(g, color="cyan", lw=0.6, alpha=0.7)
    z.set_xlim(x0, x1); z.set_ylim(y1, y0)
    z.set_title(f"zoom (yellow box); cyan grid = one model patch\n({patch:.0f} x {patch:.0f} original pixels)", fontsize=10)
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("MVTec AD 2 test_public: real images, normal vs defective, under different lighting conditions", fontsize=14, y=1.0)
fig.tight_layout()
fig.savefig(out, dpi=70, bbox_inches="tight")
print("saved", out)
