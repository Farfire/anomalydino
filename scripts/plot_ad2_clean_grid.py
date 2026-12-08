"""MVTec AD 2: plain grid, nothing drawn on the images. Per category: normal image | defective image | zoom on the
defect (a plain crop around the largest ground-truth region, mask used only to choose where to crop).
Usage: .venv/bin/python scripts/plot_ad2_clean_grid.py data/ad2_samples <out.png>"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

src, out = Path(sys.argv[1]), sys.argv[2]
R = next(p for p in src.rglob("mvtec_ad_2") if (p / "vial").is_dir())
rows = [("can", "overexposed", "shift_2"), ("wallplugs", "underexposed", "shift_1"), ("fabric", "shift_3", "overexposed"),
        ("walnuts", "shift_1", "underexposed"), ("vial", "regular", "shift_3")]

fig, ax = plt.subplots(len(rows), 3, figsize=(15, 4.3 * len(rows)))
for r, (c, lg, lb) in enumerate(rows):
    tp = R / c / "test_public"
    good = np.array(Image.open(tp / "good" / f"001_{lg}.png").convert("RGB"))
    bad = np.array(Image.open(tp / "bad" / f"002_{lb}.png").convert("RGB"))
    mask = np.array(Image.open(tp / "ground_truth" / "bad" / f"002_{lb}_mask.png").convert("L")) > 0
    lab, n = ndimage.label(mask)
    big = lab == (1 + np.argmax(ndimage.sum(mask, lab, range(1, n + 1))))
    ys, xs = np.nonzero(big)
    cy, cx = int(ys.mean()), int(xs.mean())
    h = int(max(150, 1.5 * max(np.ptp(ys), np.ptp(xs))))  # crop half-size in original pixels
    y0, x0 = max(cy - h, 0), max(cx - h, 0)
    crop = bad[y0:cy + h, x0:cx + h]
    H, W = mask.shape
    where = f"{'top' if cy < H / 3 else 'bottom' if cy > 2 * H / 3 else 'middle'}-{'left' if cx < W / 3 else 'right' if cx > 2 * W / 3 else 'center'}"
    ax[r, 0].imshow(good); ax[r, 0].set_title(f"{c}: NORMAL  (lighting: {lg})", fontsize=12)
    ax[r, 1].imshow(bad); ax[r, 1].set_title(f"{c}: DEFECTIVE  (lighting: {lb})\ndefect is in the {where} area", fontsize=12)
    ax[r, 2].imshow(crop); ax[r, 2].set_title(f"zoom on the defect (centre of this crop)\n{crop.shape[1]}x{crop.shape[0]} of {W}x{H} pixels", fontsize=11)
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("MVTec AD 2 (real test images, nothing drawn on them)", fontsize=15)
fig.tight_layout()
fig.savefig(out, dpi=75, bbox_inches="tight")
print("saved", out)
