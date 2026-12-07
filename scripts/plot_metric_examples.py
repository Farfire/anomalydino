"""Real-data illustrations of image AUROC and PRO from an AnomalyDINO run (672 px, seed 0).
Usage: python scripts/plot_metric_examples.py results/<run> data/mvtec_ad <out_dir>
Writes auroc_real.png (score histograms + ROC curves) and pro_real.png (image, true mask, anomaly map)."""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import gaussian_filter

def roc_curve(y, s):  # false/true positive rates for every threshold, highest score first
    o = np.argsort(-s); y = y[o]
    return np.r_[0, np.cumsum(1 - y) / (1 - y).sum()], np.r_[0, np.cumsum(y) / y.sum()]

def roc_auc_score(y, s):  # area under the ROC curve (trapezoid rule; ties are rare with float scores)
    return np.trapezoid(*roc_curve(y, s)[::-1])

run, data, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
d = next(run.glob("results_MVTec/*_672/*_full"))

def scores(cat):
    rows = [r for r in csv.DictReader(open(d / "measurements_seed=0.csv")) if r["Object"] == cat]
    y = np.array([0 if r["Sample"].startswith("good/") else 1 for r in rows])
    return np.array([float(r["Anomaly_Score"]) for r in rows]), y

# --- AUROC: one easy and one hard category
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for i, (cat, col) in enumerate([("bottle", "#2a6fdb"), ("capsule", "#e08a1e")]):
    s, y = scores(cat); auc = roc_auc_score(y, s)
    bins = np.linspace(s.min(), s.max(), 25)
    ax[i].hist(s[y == 0], bins, alpha=.7, color="#3a9d5d", label=f"good images ({(y == 0).sum()})")
    ax[i].hist(s[y == 1], bins, alpha=.6, color="#d0453a", label=f"defective images ({(y == 1).sum()})")
    ax[i].set(title=f"{cat}: image AUROC = {100 * auc:.1f}%", xlabel="image anomaly score (no unit)", ylabel="number of images")
    ax[i].legend()
    fpr, tpr = roc_curve(y, s)
    ax[2].plot(fpr, tpr, color=col, label=f"{cat} (area = {auc:.3f})")
ax[2].plot([0, 1], [0, 1], "k--", label="random guess (0.5)")
ax[2].set(title="ROC curves", xlabel="false positive rate (good images flagged)", ylabel="true positive rate (defects caught)")
ax[2].legend(loc="lower right"); fig.tight_layout(); fig.savefig(out / "auroc_real.png", dpi=130)

# --- PRO: anomaly maps against the true defect masks
examples = [("carpet", "cut/000"), ("screw", "scratch_head/000"), ("transistor", "misplaced/000")]
fig, ax = plt.subplots(len(examples), 3, figsize=(11, 3.6 * len(examples)))
for i, (cat, name) in enumerate(examples):
    typ, idx = name.split("/")
    img = Image.open(data / cat / "test" / typ / f"{idx}.png").convert("RGB")
    mask = np.array(Image.open(data / cat / "ground_truth" / typ / f"{idx}_mask.png")) > 0
    amap = np.load(d / "anomaly_maps" / "seed=0" / cat / "test" / typ / f"{idx}.npy")
    up = lambda a: gaussian_filter(np.array(Image.fromarray(a.astype(np.float32)).resize(img.size, Image.BILINEAR)), 4)  # as in the official eval
    amap = up(amap)
    good = np.concatenate([up(np.load(f)).ravel() for f in (d / "anomaly_maps" / "seed=0" / cat / "test" / "good").glob("*.npy")])
    thr = np.percentile(good, 95)  # threshold that flags 5% of the pixels of good images (false positive rate 5%)
    hit = (amap > thr)[mask].mean()
    ax[i, 0].imshow(img); ax[i, 0].set_title(f"{cat}: {typ}")
    ax[i, 1].imshow(mask, cmap="gray"); ax[i, 1].set_title("true defect mask (hand-drawn)")
    ax[i, 2].imshow(img); ax[i, 2].imshow(amap, cmap="jet", alpha=.5, vmin=0, vmax=2 * thr)  # same color scale per category
    ax[i, 2].contour(mask, [0.5], colors="white", linewidths=1.2)
    ax[i, 2].set_title(f"anomaly map, white = true defect\n{100 * hit:.0f}% of defect flagged at 5% false alarms")
    for a in ax[i]: a.axis("off")
fig.tight_layout(); fig.savefig(out / "pro_real.png", dpi=110)
