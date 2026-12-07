"""Per-lighting summary of MVTec AD 2 test_public runs: mean over 8 categories and over seeds.
Usage: python ad2_summary.py <results_dir> > summary.md"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

print("| Run | Lighting | Image AUROC | PRO | Pixel AUROC | seeds |\n|---|---|---|---|---|---|")
for d in sorted(Path(sys.argv[1]).glob("ad2-*/results_MVTecAD2/*/*")):
    files = sorted(d.glob("metrics_seed=*.json"))
    if not files:
        continue
    per = defaultdict(lambda: defaultdict(list))  # light -> metric -> per-seed means over categories
    for f in files:
        m = {k: v for k, v in json.loads(f.read_text()).items() if isinstance(v, dict)}
        by_light = defaultdict(list)
        for obj, v in m.items():
            by_light[obj.split("__")[1]].append(v)
        for l, vs in by_light.items():
            for k in ("classification_AUROC", "seg_AUPRO", "seg_AUROC"):
                if k in vs[0]:
                    per[l][k].append(100 * np.mean([v[k] for v in vs]))
    for l in ["regular", "overexposed", "underexposed", "shift_1", "shift_2", "shift_3"] + sorted(set(per) - {"regular", "overexposed", "underexposed", "shift_1", "shift_2", "shift_3"}):
        if l in per:
            f = lambda k: f"{np.mean(per[l][k]):.1f} ± {np.std(per[l][k]):.1f}" if per[l][k] else "-"
            print(f"| {d.parent.parent.parent.name}/{d.name} | {l} | {f('classification_AUROC')} | {f('seg_AUPRO')} | {f('seg_AUROC')} | {len(files)} |")
