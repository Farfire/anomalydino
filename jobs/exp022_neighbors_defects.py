"""EXP-022: number of nearest neighbors (k) and number of defect images in AnomalyDINO, plus matching WinCLIP+ and DINOv2 maps.

DINOv2 ViT-S/14 at 448 px, settings of EXP-020. The defect images of the largest setting are removed from the test of
every variant, so all numbers of one dataset use the same test images ("k1_first4" repeats the EXP-020 split as a check).
Usage: python exp022_neighbors_defects.py sweep <root> <out> --kind mvtec|ad2
       python exp022_neighbors_defects.py maps <root> <out> --kind mvtec      (AD_CATEGORIES=a,b runs a subset)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from exp020_clip_dual_fusion import Clip
from fewshot_common import (build_normal_bank, categories, dino_transform, dists2map, encode, evaluate,
                            extract_defect_patches_from_image, list_split, mean_top1p, min_cos_dist_gpu,
                            pick_stratified_defects, save_json, use_mask)

KS, SHOTS, ALPHA = (1, 2, 3, 5, 10, 20), (1, 16), 0.25
N_DEF = {"mvtec": (1, 2, 4, 8, 16), "ad2": (1, 2, 4, 8)}
PIXEL = ("k1", "k5", "def4", "def8", "def16")                 # 16-shot only


@torch.inference_mode()
def knn_dists(qf, bank):
    """Mean cosine distance to the k closest normal patches, for every k in KS."""
    top = None
    for s in range(0, bank.shape[0], 16384):
        v = (qf @ bank[s:s + 16384].T).topk(min(max(KS), len(bank[s:s + 16384])), 1).values
        top = v if top is None else torch.cat([top, v], 1).topk(max(KS), 1).values
    c = (1 - top).cumsum(1)
    return {k: (c[:, k - 1] / k).cpu().numpy() for k in KS}


def grid(item, v):
    out = np.zeros(item["mask"].shape[0], np.float32)
    out[item["mask"]] = v
    return out


def refs_for(sp, seed, k):
    r = sp["train"][seed * k:(seed + 1) * k]
    return r if len(r) == k else sp["train"][:k]


def sweep(a, dino, tfm, dev):
    for cat in categories(a.kind):
        ck = a.out / f"{a.kind}_{cat}.json"
        if ck.is_file():
            continue
        t0, masked, sp = time.monotonic(), use_mask(a.kind, cat), list_split(a.root, a.kind, cat)
        items = {str(p): encode(dino, tfm, Path(p), masked, dev, mp) for p, _, mp in sp["test"]}
        label = {str(p): int(lab != "good") for p, lab, _ in sp["test"]}
        bad = [s for s in sp["test"] if s[1] != "good"]
        ns, out = N_DEF[a.kind], {}
        for seed in range(3):
            setup, _ = pick_stratified_defects(bad, max(ns), seed)
            sid = [str(s[0]) for s in setup]
            ev = [p for p in items if p not in sid]
            ev4 = [p for p in items if p not in sid[:4]]
            parts = [F.normalize(torch.tensor(extract_defect_patches_from_image(dino, tfm, p, mp, dev), device=dev), dim=1) for p, _, mp in setup]
            dd = {n: {p: min_cos_dist_gpu(items[p]["qf"], torch.cat(parts[:n])) for p in ev4} for n in ns}
            for shot in SHOTS:
                bank = build_normal_bank(dino, tfm, refs_for(sp, seed, shot), masked, dev, rotate=True)
                nd = {p: knn_dists(items[p]["qf"], bank) for p in ev4}
                maps = {f"k{k}": {p: grid(items[p], nd[p][k]) for p in ev4} for k in KS}
                maps |= {f"def{n}": {p: grid(items[p], np.maximum(0, nd[p][1] - ALPHA * dd[n][p] + ALPHA)) for p in ev4} for n in ns}
                auc = lambda m, P: float(roc_auc_score([label[p] for p in P], [mean_top1p(m[p]) for p in P]))
                res = {v: {"image_auroc": auc(m, ev)} for v, m in maps.items()}
                res |= {f"{v}_first4": {"image_auroc": auc(maps[v], ev4)} for v in ("k1", "def4")}
                if shot == 16:
                    for v in PIXEL:
                        if v in maps:
                            m = evaluate([dists2map(maps[v][p].reshape(items[p]["grid"]), items[p]["size_wh"]) for p in ev],
                                         [0.0] * len(ev), [label[p] for p in ev], [items[p]["gt_info"] for p in ev])
                            m.pop("image_auroc")
                            res[v].update(m)
                out.setdefault(str(shot), {})[str(seed)] = {"metrics": res, "n_test": [len(ev) - sum(label[p] for p in ev), sum(label[p] for p in ev)]}
                del bank
        save_json(ck, {"category": cat, "seconds": time.monotonic() - t0, "shots": out})
        m = out["16"]["0"]["metrics"]
        print(cat, {v: round(100 * m[v]["image_auroc"], 1) for v in m}, f"{time.monotonic() - t0:.0f}s", flush=True)


def maps(a, dino, tfm, dev):
    """Patch-level maps of every defective test image outside the 4 setup defects: seed 0, 1 and 16 normal images."""
    clip = Clip(dev)
    for cat in categories(a.kind):
        masked, sp = use_mask(a.kind, cat), list_split(a.root, a.kind, cat)
        setup, rest = pick_stratified_defects([s for s in sp["test"] if s[1] != "good"], 4, 0)
        protos = clip.protos(cat)["full"]
        dbank = torch.cat([F.normalize(torch.tensor(extract_defect_patches_from_image(dino, tfm, p, mp, dev), device=dev), dim=1) for p, _, mp in setup])
        cw = [clip.defect_windows(p, mp) for p, _, mp in setup]
        cdef = [torch.cat([w[s] for w in cw]) for s in range(3)]
        bank, cbank = {}, {}
        for k in SHOTS:
            r = refs_for(sp, 0, k)
            f = [clip.feats(Image.open(p).convert("RGB")) for p in r]
            bank[k], cbank[k] = build_normal_bank(dino, tfm, r, masked, dev, rotate=True), [torch.cat([x[s] for x in f]) for s in (1, 2, 3)]
        z = {"setup": np.array([str(Path(p).relative_to(a.root)) for p, _, _ in setup])}
        for p, _, mp in rest:
            it, f = encode(dino, tfm, Path(p), masked, dev, mp), clip.feats(Image.open(p).convert("RGB"))
            text, key = clip.text(f, protos)[1], str(Path(p).relative_to(a.root / cat / "test")).replace("/", "_")[:-4]
            z[f"{key}|winclip_text"], dd, cd = text, min_cos_dist_gpu(it["qf"], dbank), clip.dist(f, cdef)
            for k in SHOTS:
                dn, cn = min_cos_dist_gpu(it["qf"], bank[k]), clip.dist(f, cbank[k])
                z[f"{key}|dino_{k}"] = grid(it, dn).reshape(it["grid"])
                z[f"{key}|dino_def_{k}"] = grid(it, np.maximum(0, dn - ALPHA * dd + ALPHA)).reshape(it["grid"])
                z[f"{key}|winclip+_{k}"] = .5 * text + .5 * cn
                z[f"{key}|winclip+_def_{k}"] = .5 * text + .5 * (cn - ALPHA * cd + .5 * ALPHA)
        np.savez_compressed(a.out / f"maps_{cat}.npz", **{n: v.astype(np.float16) if v.dtype.kind == "f" else v for n, v in z.items()})
        print("maps", cat, len(rest), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["sweep", "maps"]), ap.add_argument("root", type=Path), ap.add_argument("out", type=Path)
    ap.add_argument("--kind", default="mvtec", choices=["mvtec", "ad2"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(dev)
    globals()[a.part](a, dino, dino_transform(448), dev)
