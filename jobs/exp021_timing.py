"""EXP-021: time per image of DINOv2 (448 px) and WinCLIP(+), measured with one code path on one GPU.

From the photo on disk to its image score and anomaly map; the memory banks are built beforehand. Nearest neighbors run on the GPU
for both models. Usage: python exp021_timing.py <root> <out>   (AD_CATEGORIES=a,b runs a subset)
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from exp020_clip_dual_fusion import Clip
from fewshot_common import (build_normal_bank, categories, dino_transform, encode, extract_defect_patches_from_image, list_split,
                            mean_top1p, min_cos_dist_gpu, pick_stratified_defects, save_json, use_mask)

N, WARMUP = 40, 5


@torch.inference_mode()
def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    dev = torch.device("cuda")
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(dev)
    tfm, clip = dino_transform(448), Clip(dev)
    rows = {}
    for cat in categories("mvtec"):
        masked, sp = use_mask("mvtec", cat), list_split(root, "mvtec", cat)
        setup, _ = pick_stratified_defects([s for s in sp["test"] if s[1] != "good"], 4, 0)
        photos = [p for p, *_ in sp["test"] if p not in {s[0] for s in setup}]
        photos = [photos[i] for i in np.linspace(0, len(photos) - 1, N + WARMUP).astype(int)]
        dbank = torch.cat([F.normalize(torch.tensor(extract_defect_patches_from_image(dino, tfm, p, mp, dev), device=dev), dim=1) for p, _, mp in setup])
        proto = clip.protos(cat)["full"]

        def dino_run(p, bank, defects):
            it = encode(dino, tfm, Path(p), masked, dev, keep_gt=False)
            s = np.zeros(it["mask"].shape[0], np.float32)
            s[it["mask"]] = min_cos_dist_gpu(it["qf"], bank)
            if defects:
                s[it["mask"]] += 0.25 - 0.25 * min_cos_dist_gpu(it["qf"], dbank)
            return mean_top1p(s)

        def clip_run(p, bank):
            f = clip.feats(Image.open(p).convert("RGB"))
            s, m = clip.text(f, proto)
            return s + float((m + clip.dist(f, bank)).max()) if bank else s

        runs = {"winclip_0": lambda p: clip_run(p, None)}
        for k in (1, 4, 16):
            refs = sp["train"][:k]
            nb = build_normal_bank(dino, tfm, refs, masked, dev, rotate=True)
            fs = [clip.feats(Image.open(r).convert("RGB")) for r in refs]
            cb = [torch.cat([f[s] for f in fs]) for s in (1, 2, 3)]
            runs[f"dino_{k}"] = lambda p, nb=nb: dino_run(p, nb, False)
            runs[f"dino_def_{k}"] = lambda p, nb=nb: dino_run(p, nb, True)
            runs[f"winclip+_{k}"] = lambda p, cb=cb: clip_run(p, cb)
            runs[f"both_def_{k}"] = lambda p, nb=nb, cb=cb: (dino_run(p, nb, True), clip_run(p, cb))
        rows[cat] = {}
        for name, run in runs.items():
            t = []
            for p in photos:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                run(p)
                torch.cuda.synchronize()
                t.append(1000 * (time.perf_counter() - t0))
            rows[cat][name] = {"median_ms": float(np.median(t[WARMUP:])), "p95_ms": float(np.percentile(t[WARMUP:], 95))}
        print(cat, {n: round(v["median_ms"], 1) for n, v in rows[cat].items()}, flush=True)
        mean = {n: float(np.mean([rows[c][n]["median_ms"] for c in rows])) for n in runs}
        save_json(out / "timing.json", {"gpu": torch.cuda.get_device_name(0), "photos_per_category": N, "mean_of_medians_ms": mean, "categories": rows})


if __name__ == "__main__":
    main()
