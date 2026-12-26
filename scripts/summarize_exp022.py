"""Summarize EXP-022: python scripts/summarize_exp022.py <results folder> <output json>. Mean over categories, then mean and SD over seeds."""
import json
import sys
from pathlib import Path

import numpy as np

out = {}
for kind in ("mvtec", "ad2"):
    C = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob(f"{kind}_*.json"))]
    out[kind] = {"categories": len(C)}
    for shot in ("1", "16"):
        r = out[kind][shot] = {}
        for v in C[0]["shots"][shot]["0"]["metrics"]:
            for m in ("image_auroc", "seg_AUPRO@0.3", "seg_AUPRO@0.05"):
                if m in C[0]["shots"][shot]["0"]["metrics"][v]:
                    s = [100 * np.mean([c["shots"][shot][k]["metrics"][v][m] for c in C]) for k in "012"]
                    r.setdefault(v, {})[m] = {"mean": round(float(np.mean(s)), 2), "sd": round(float(np.std(s)), 2), "seeds": [round(float(x), 2) for x in s]}
        print(kind, len(C), shot, "shot")
        for v, d in r.items():
            print("  ", v, {m: (x["mean"], x["sd"], x["seeds"]) for m, x in d.items()})
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
