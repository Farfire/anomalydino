"""EXP-016 part B: transfer our MVTec-tuned extensions to VisA with FROZEN settings (no re-tuning on VisA).
  knn16      : AnomalyDINO, 16 normal shots, 448 px (baseline of our own implementation)
  dual_a0.25 : dual memory s = d_normal - 0.25 * d_defect + 0.25, 4 setup defects removed from test (EXP-010 default)
  feature_ae : Feature-AE (384->128->64->128->384, EXP-012 recipe) trained on all train/good patches, no memory bank
All variants of a seed are scored on the same held-out split (4 setup defects removed). Fusion is EXP-015 --kind visa.
Usage: python exp016_visa_extensions.py <VisA_pytorch/1cls> <out>
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fewshot_common import (build_normal_bank, categories, dino_transform, dists2map, encode, evaluate,
                            extract_defect_patches_from_image, list_split, load_ckpt, macro, mean_top1p, min_cos_dist_gpu,
                            pick_stratified_defects, save_json, use_mask)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp012_autoencoders import train_feature_ae  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    ck = a.out / "exp016_visa_extensions.json"
    res = load_ckpt(ck) or {"resolution": 448, "normal_shots": 16, "defect_shots": 4, "alpha": 0.25, "categories": {}}
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(dev)
    tfm = dino_transform(448)
    cats = categories("visa")
    for ci, cat in enumerate(cats):
        if cat in res["categories"]:
            continue
        t0 = time.monotonic()
        sp = list_split(a.root, "visa", cat)
        masked = use_mask("visa", cat)
        items = {str(p): encode(dino, tfm, p, masked, dev, mp) for p, _, mp in sp["test"]}
        label = {str(p): int(l != "good") for p, l, _ in sp["test"]}
        # Feature-AE on all normal train patches (capped at 200k, EXP-012 recipe)
        feats = [encode(dino, tfm, p, masked, dev, keep_gt=False) for p in sp["train"]]
        X = np.concatenate([f["feat"][f["mask"]] for f in feats])
        X = X[np.random.default_rng(0).permutation(len(X))[:200_000]]
        ae, ae_s = train_feature_ae(X, dev)
        del feats, X
        out = {"feature_ae_train_s": ae_s}
        bad = [s for s in sp["test"] if s[1] != "good"]
        for seed in a.seeds:
            setup, _ = pick_stratified_defects(bad, 4, seed)
            setup_p = {str(s[0]) for s in setup}
            ev = [p for p in items if p not in setup_p]
            refs = sp["train"][seed * 16:(seed + 1) * 16]
            nbank = build_normal_bank(dino, tfm, refs, masked, dev, rotate=True)
            dbank = F.normalize(torch.tensor(np.concatenate(
                [extract_defect_patches_from_image(dino, tfm, p, mp, dev) for p, _, mp in setup]), device=dev), dim=1)
            maps = {"knn16": [], "dual_a0.25": [], "feature_ae": []}
            scores = {k: [] for k in maps}
            for p in ev:
                it = items[p]
                dn = np.zeros(it["mask"].shape[0], np.float32)
                dd = np.ones_like(dn)
                dn[it["mask"]] = min_cos_dist_gpu(it["qf"], nbank)
                dd[it["mask"]] = min_cos_dist_gpu(it["qf"], dbank)
                dual = np.where(it["mask"], np.maximum(0, dn - 0.25 * dd + 0.25), 0).astype(np.float32)
                with torch.inference_mode():
                    xh, _ = ae(it["qf"])
                    rec = np.zeros_like(dn)
                    rec[it["mask"]] = (1 - (it["qf"] * xh).sum(-1)).cpu().numpy()
                for k, d in (("knn16", dn), ("dual_a0.25", dual), ("feature_ae", rec)):
                    scores[k].append(mean_top1p(d))
                    maps[k].append(dists2map(d.reshape(it["grid"]), it["size_wh"]))
            for k in maps:
                out.setdefault(k, {})[str(seed)] = evaluate(maps[k], scores[k], [label[p] for p in ev],
                                                             [items[p]["gt_info"] for p in ev])
            del nbank, dbank, maps
            torch.cuda.empty_cache()
        res["categories"][cat] = out
        print(f"[{ci + 1}/{len(cats)}] {cat}: " + " | ".join(
            f"{k} {np.mean([out[k][s]['image_auroc'] for s in out[k]]) * 100:.1f}/"
            f"{np.mean([out[k][s]['seg_AUPRO@0.3'] for s in out[k]]) * 100:.1f}"
            for k in ("knn16", "dual_a0.25", "feature_ae")) + f" ({time.monotonic() - t0:.0f}s)", flush=True)
        save_json(ck, res)
        (a.out / "progress_ext.txt").write_text(f"{ci + 1}/{len(cats)}\n")
    res["summary"] = {}
    for k in ("knn16", "dual_a0.25", "feature_ae"):
        per = [macro({c: res["categories"][c][k][str(s)] for c in res["categories"]}) for s in a.seeds]
        res["summary"][k] = {m: {"mean": float(np.mean([p[m] for p in per])), "std": float(np.std([p[m] for p in per]))}
                             for m in per[0]}
    save_json(ck, res)
    (a.out / "DONE_ext").write_text("ok\n")
    print({k: round(v["image_auroc"]["mean"] * 100, 2) for k, v in res["summary"].items()})


if __name__ == "__main__":
    main()
