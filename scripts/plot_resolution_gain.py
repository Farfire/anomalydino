"""Bar chart of the per-category gain of 672 px over 448 px (PRO and image AUROC), mean over seeds.
Usage: python scripts/plot_resolution_gain.py results/<run> <out.png>"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run, out = Path(sys.argv[1]), sys.argv[2]
m = {}
for r in (448, 672):
    S = [json.loads(f.read_text()) for f in sorted(run.glob(f"results_MVTec/*_{r}/*/metrics_seed=*.json"))]
    cats = [c for c in S[0] if isinstance(S[0][c], dict)]
    m[r] = {k: np.array([100 * np.mean([s[c][k] for s in S]) for c in cats]) for k in ("seg_AUPRO", "classification_AUROC")}
d_pro, d_auc = m[672]["seg_AUPRO"] - m[448]["seg_AUPRO"], m[672]["classification_AUROC"] - m[448]["classification_AUROC"]
order = np.argsort(d_pro)[::-1]
y = np.arange(len(cats))
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.barh(y - 0.2, d_pro[order], 0.4, label="PRO (localization)", color="#2a6fdb")
ax.barh(y + 0.2, d_auc[order], 0.4, label="Image AUROC (detection)", color="#e08a1e")
ax.set_yticks(y, [cats[i] for i in order]); ax.invert_yaxis()
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("672 px minus 448 px (percentage points)")
ax.set_title("Gain from 672 px over 448 px, MVTec AD 1-shot (mean of 3 seeds)")
ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(out, dpi=150)
