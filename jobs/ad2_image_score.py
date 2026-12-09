"""Compare image-level score rules on saved AnomalyDINO patch-distance maps (no new inference).
For every unit in ~/anomalydino/results/ad2-night/runs/<unit>/ (patch-distance .npy per test image, good/bad from the
folder name), compute image AUROC with several ways to turn the patch map into one image score:
  top1%   mean of the top 1% patch distances (AnomalyDINO default; must match the stored classification_AUROC)
  top0.1% mean of the top 0.1% (at least 1 patch)
  top5%   mean of the top 5%
  max     maximum patch distance
  smooth  maximum after a Gaussian blur of the patch grid (sigma = 1 patch), less sensitive to one noisy patch
Background patches (distance exactly 0 after masking) are ignored.
Usage (on the DGX): python ad2_image_score.py <runs_dir> <done_dir> <out.json>"""
import glob
import json
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score


def top(v, q):
    k = max(1, int(len(v) * q))
    return float(np.mean(np.sort(v)[-k:]))


RULES = {
    "top1%": lambda m, v: top(v, 0.01) if int(len(v) * 0.01) else float(v.max()),
    "top0.1%": lambda m, v: top(v, 0.001),
    "top5%": lambda m, v: top(v, 0.05),
    "max": lambda m, v: float(v.max()),
    "smooth": lambda m, v: float(gaussian_filter(m.astype(np.float32), 1).max()),
}

runs_dir, done_dir, out = sys.argv[1:4]
res = {}
for u in sorted(os.listdir(runs_dir)):
    d = json.load(open(f"{done_dir}/{u}.json"))
    files = glob.glob(f"{runs_dir}/{u}/anomaly_maps/seed=*/*/test/*/*.npy")
    if not files:
        continue
    y, s = [], {k: [] for k in RULES}
    for f in files:
        m = np.load(f)
        v = m.ravel()  # upstream mean_top1p uses all patches of the masked map
        y.append(0 if f.split("/")[-2] == "good" else 1)
        for k, fn in RULES.items():
            s[k].append(fn(m, v))
    res[u] = {k: roc_auc_score(y, s[k]) for k in RULES}
    res[u].update(stored=d["classification_AUROC"], model=d["model"], shots=d["shots"], seed=d["seed"],
                  object=d["object"], resolution=d.get("resolution", 448), preprocess=d.get("preprocess", "agnostic"))
json.dump(res, open(out, "w"), indent=0)
ok = sum(abs(r["top1%"] - r["stored"]) < 1e-6 for r in res.values())
print(f"{len(res)} units, top1% reproduces stored AUROC in {ok}")
