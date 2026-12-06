"""Simulated figures explaining image AUROC and PRO. Writes reports/figures/{auroc_explained,pro_explained}.png."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

FIG = Path("reports/figures"); FIG.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def auroc(neg, pos):  # probability that a random defective image scores above a random normal one
    return (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()


def roc(neg, pos):
    th = np.sort(np.concatenate([neg, pos]))[::-1]
    return np.r_[0, [(neg >= t).mean() for t in th]], np.r_[0, [(pos >= t).mean() for t in th]]


# Figure 1: image-level scores and ROC curves for a good and a weak detector
cases = {"good detector": (rng.normal(0.30, 0.05, 41), rng.normal(0.50, 0.08, 119)),
         "weak detector": (rng.normal(0.35, 0.08, 41), rng.normal(0.42, 0.08, 119))}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for i, (name, (neg, pos)) in enumerate(cases.items()):
    ax[i].hist(neg, bins=15, alpha=.6, label="normal images", color="tab:green")
    ax[i].hist(pos, bins=15, alpha=.6, label="defective images", color="tab:red")
    ax[i].set(title=f"{name}: AUROC = {auroc(neg, pos):.2f}", xlabel="image anomaly score (no unit)", ylabel="number of images")
    ax[i].legend(fontsize=8)
    f, t = roc(neg, pos); ax[2].plot(f, t, label=f"{name} (area = {auroc(neg, pos):.2f})")
ax[2].plot([0, 1], [0, 1], "k--", lw=1, label="random guess (0.50)")
ax[2].set(title="ROC curves", xlabel="false positive rate (normal flagged)", ylabel="true positive rate (defects caught)")
ax[2].legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "auroc_explained.png", dpi=110)

# Figure 2: one defective image with two defect regions, three possible anomaly maps
yy, xx = np.mgrid[:64, :64]
gt = ((xx - 20) ** 2 + (yy - 22) ** 2 < 64) | ((xx - 46) ** 2 + (yy - 44) ** 2 < 9)   # big + small defect
noise = rng.normal(0, .05, gt.shape)
maps = {"A: both defects lit\n(good AUROC, good PRO)": ndimage.gaussian_filter(gt * 1.0, 1.5) + noise,
        "B: small defect missed\n(good AUROC, poor PRO)": ndimage.gaussian_filter(((xx - 20) ** 2 + (yy - 22) ** 2 < 64) * 1.0, 1.5) + noise,
        "C: blob far too large\n(good AUROC, poor PRO)": ndimage.gaussian_filter(((xx - 28) ** 2 + (yy - 30) ** 2 < 500) * 1.0, 3) + noise}
labels, n = ndimage.label(gt)
fig, ax = plt.subplots(1, 4, figsize=(13, 4.4))
ax[0].imshow(gt, cmap="gray"); ax[0].set_title("ground-truth mask\n(2 defect regions)"); ax[0].axis("off")
for a, (name, m) in zip(ax[1:], maps.items()):
    th = np.quantile(m[~gt], 0.95)  # threshold that flags 5% of normal pixels (FPR = 0.05)
    overlap = [((m > th) & (labels == k)).sum() / (labels == k).sum() for k in range(1, n + 1)]
    a.imshow(m, cmap="jet"); a.contour(gt, colors="white", linewidths=1)
    a.set_title(f"{name}\nregion overlap at FPR 5%: {overlap[0]:.0%} / {overlap[1]:.0%}", fontsize=9); a.axis("off")
fig.tight_layout(); fig.savefig(FIG / "pro_explained.png", dpi=110)
print("ok")
