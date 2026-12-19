"""EXP-019: MVTec AD 2 official-server submission.
Stage `select`: compare candidate configs on test_public (all 6 lightings pooled per category, which mimics
  test_private_mixed); the 4 setup defects (regular light) and their scene IDs are removed from every lighting.
  Metrics: AU-PRO 5% (leaderboard metric), image AUROC, and SegF1 at a threshold = mean + 3 std of the pixel scores
  of the normal `validation` images (the server's suggested baseline rule).
Stage `export`: write float16 TIFF anomaly maps (full size) + binarized PNG maps for test_private and
  test_private_mixed for one config, seed 0.
Usage: python exp019_ad2_leaderboard.py select <ad2_root> <out>
       python exp019_ad2_leaderboard.py export <ad2_root> <out> --config dual16_896
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
from PIL import Image
from torch.nn import functional as F

from fewshot_common import (categories, AD2_LIGHTINGS, _imgs, build_normal_bank, dino_transform, dists2map, encode,
                            evaluate, extract_defect_patches_from_image, list_split, load_ckpt, macro, mean_top1p,
                            min_cos_dist_gpu, save_json, scene_id)

CONFIGS = {  # name: (resolution, normal refs, alpha) ; alpha 0 = plain AnomalyDINO
    "baseline4_448": (448, 4, 0.0),
    "dual16_448": (448, 16, 0.25),
    "dual16_896": (896, 16, 0.25),
}


def setup_defects(root, cat, seed, k=4):
    bad = [s for s in list_split(root, "ad2", cat, "regular")["test"] if s[1] == "bad"]
    start = (seed * k) % max(1, len(bad) - k)
    return bad[start:start + k]


class Scorer:
    def __init__(self, dino, root, cat, cfg, seed, dev):
        res, k, self.alpha = CONFIGS[cfg]
        self.dino, self.dev, self.tfm = dino, dev, dino_transform(res)
        train = list_split(root, "ad2", cat)["train"]
        self.nbank = build_normal_bank(dino, self.tfm, train[seed * k:(seed + 1) * k], False, dev, rotate=True)
        self.setup = setup_defects(root, cat, seed)
        self.dbank = None
        if self.alpha > 0:
            self.dbank = F.normalize(torch.tensor(np.concatenate(
                [extract_defect_patches_from_image(dino, self.tfm, p, mp, dev) for p, _, mp in self.setup]),
                device=dev), dim=1)

    def __call__(self, path, mask_path=None, keep_gt=False):
        it = encode(self.dino, self.tfm, Path(path), False, self.dev, mask_path, keep_gt=keep_gt)
        d = min_cos_dist_gpu(it["qf"], self.nbank)
        if self.dbank is not None:
            d = np.maximum(0, d - self.alpha * min_cos_dist_gpu(it["qf"], self.dbank) + self.alpha)
        return mean_top1p(d), dists2map(d.reshape(it["grid"]), it["size_wh"]), it.get("gt_info")


def pixel_threshold(scorer, root, cat):
    vals = np.concatenate([scorer(p)[1][::4, ::4].ravel() for p in _imgs(root / cat / "validation" / "good")])
    return float(vals.mean() + 3 * vals.std())


def seg_f1(maps, gts, thr):
    tp = sum(int(((m > thr) & g["gt"]).sum()) for m, g in zip(maps, gts))
    fp = sum(int(((m > thr) & ~g["gt"]).sum()) for m, g in zip(maps, gts))
    fn = sum(int((~(m > thr) & g["gt"]).sum()) for m, g in zip(maps, gts))
    return 2 * tp / max(2 * tp + fp + fn, 1)


def cfg_seeds(a, cfg):  # 896 px costs ~5x per seed: run it on the first seed only (time budget, 2026-12-19)
    return a.seeds[:1] if CONFIGS[cfg][0] >= 896 else a.seeds


def select(a, dino, dev):
    ck = a.out / "exp019_select.json"
    res = load_ckpt(ck) or {"configs": {k: list(v) for k, v in CONFIGS.items()}, "categories": {}}
    for cat in categories("ad2"):
        for cfg in CONFIGS:
            for seed in cfg_seeds(a, cfg):
                key = f"{cfg}/{seed}"
                if key in res["categories"].get(cat, {}):
                    continue
                t0 = time.monotonic()
                sc = Scorer(dino, a.root, cat, cfg, seed, dev)
                excl = {scene_id(p) for p, _, _ in sc.setup}
                thr = pixel_threshold(sc, a.root, cat)
                maps, scores, labels, gts = [], [], [], []
                for lt in AD2_LIGHTINGS:
                    for p, lab, mp in list_split(a.root, "ad2", cat, lt)["test"]:
                        if lab == "bad" and scene_id(p) in excl:  # good/bad folders reuse numbers: only drop setup defect scenes
                            continue
                        s, m, g = sc(p, mp, keep_gt=True)
                        maps.append(m); scores.append(s); labels.append(int(lab == "bad")); gts.append(g)
                r = evaluate(maps, scores, labels, gts)
                r.update(seg_F1_valthr=seg_f1(maps, gts, thr), pixel_threshold=thr, n_images=len(labels),
                         seconds=time.monotonic() - t0)
                res["categories"].setdefault(cat, {})[key] = r
                print(f"{cat} {key}: AUROC {r['image_auroc'] * 100:.1f} PRO5 {r['seg_AUPRO@0.05'] * 100:.1f} "
                      f"SegF1 {r['seg_F1_valthr'] * 100:.1f} ({r['seconds']:.0f}s)", flush=True)
                save_json(ck, res)
                del sc, maps
                torch.cuda.empty_cache()
    res["summary"] = {}
    for cfg in CONFIGS:
        per = [macro({c: res["categories"][c][f"{cfg}/{s}"] for c in categories("ad2")},
                     keys=("image_auroc", "seg_AUPRO@0.05", "seg_AUPRO@0.3", "seg_F1", "seg_F1_valthr")) for s in cfg_seeds(a, cfg)]
        res["summary"][cfg] = {m: {"mean": float(np.mean([p[m] for p in per])), "std": float(np.std([p[m] for p in per]))}
                               for m in per[0]}
    best = max(CONFIGS, key=lambda c: res["summary"][c]["seg_AUPRO@0.05"]["mean"])
    res["best_by_AUPRO5"] = best
    save_json(ck, res)
    (a.out / "DONE_select").write_text(best + "\n")
    print("BEST", best, flush=True)


def export(a, dino, dev):
    out = a.out / f"submission_{a.config}"
    for cat in categories("ad2"):
        sc = Scorer(dino, a.root, cat, a.config, 0, dev)
        thr = pixel_threshold(sc, a.root, cat)
        for split in ("test_private", "test_private_mixed"):
            dc = out / "anomaly_images" / cat / split
            db = out / "anomaly_images_thresholded" / cat / split
            dc.mkdir(parents=True, exist_ok=True); db.mkdir(parents=True, exist_ok=True)
            for p in _imgs(a.root / cat / split):
                if (db / f"{p.stem}.png").is_file():
                    continue
                _, m, _ = sc(p)
                tifffile.imwrite(dc / f"{p.stem}.tiff", m.astype(np.float16))
                cv2.imwrite(str(db / f"{p.stem}.png"), ((m > thr) * 255).astype(np.uint8))
        print(f"exported {cat} (thr {thr:.4f})", flush=True)
        del sc
        torch.cuda.empty_cache()
    (a.out / f"DONE_export_{a.config}").write_text("ok\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select", "export"])
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--config", choices=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(dev)
    select(a, dino, dev) if a.stage == "select" else export(a, dino, dev)


if __name__ == "__main__":
    main()
