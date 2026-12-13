"""EXP-010: Dual-memory AnomalyDINO (normal patch bank + few-shot defect patch bank).

Compares pure normal-only AnomalyDINO (16 normal references, alpha=0) against dual-memory
scoring s(p) = d_normal(p) - alpha * d_defect(p) using 1 or 4 labeled setup defective
images (defect patches extracted from setup masks, rotated x8), evaluated strictly on
held-out test images across:
  1. Original MVTec AD (15 categories, 448 px, 3 seeds)
  2. MVTec AD 2 (8 categories, 448 px, regular light + lighting shifts, 3 seeds)
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label as cc_label
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ad2_eval_stream import NBINS, summarize_curves
from mvtec_study import (
    DINOV2_MASKING_DEFAULT,
    MVTEC_CATEGORIES,
    augment_rotations,
    compute_dino_pca_mask,
    dino_features_and_attn,
    dino_transform,
    dists2map,
    list_mvtec_test,
    list_mvtec_train,
    load_mask_bool,
    mean_top1p,
    prepare_dino_tensor,
    save_json,
)

AD2_CATEGORIES = ("can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts")
AD2_LIGHTINGS = ("regular", "overexposed", "underexposed", "shift_1", "shift_2", "shift_3")
ALPHAS = (0.0, 0.25, 0.5, 1.0)


@torch.inference_mode()
def min_cos_dist_gpu(qf: torch.Tensor, bank: torch.Tensor) -> np.ndarray:
    max_sim = torch.full((qf.shape[0],), -1e9, device=qf.device)
    for s0 in range(0, bank.shape[0], 8192):
        max_sim = torch.maximum(max_sim, (qf @ bank[s0:s0 + 8192].T).max(dim=1).values)
    return (1.0 - max_sim).cpu().numpy().astype(np.float32)


def extract_defect_patches_from_image(dino, tfm, photo_path: Path, mask_path: Path,
                                      device: torch.device, rotate: bool = True) -> np.ndarray:
    """Extract DINOv2 embeddings of patches overlapping the ground-truth defect mask."""
    rgb = np.asarray(Image.open(photo_path).convert("RGB"))
    gt = (np.asarray(Image.open(mask_path).convert("L")) > 0).astype(np.uint8)
    angles = (0, 45, 90, 135, 180, 225, 270, 315) if rotate else (0,)
    parts = []
    for a in angles:
        if a == 0:
            r_img, r_gt = rgb, gt
        else:
            c = (rgb.shape[1] / 2.0, rgb.shape[0] / 2.0)
            mat = cv2.getRotationMatrix2D(c, a, 1.0)
            r_img = cv2.warpAffine(rgb, mat, (rgb.shape[1], rgb.shape[0]),
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_DEFAULT)
            r_gt = cv2.warpAffine(gt, mat, (gt.shape[1], gt.shape[0]),
                                  flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        tensor, grid = prepare_dino_tensor(Image.fromarray(r_img), tfm)
        feats, _ = dino_features_and_attn(dino, tensor, device, need_attn=False)
        gt_grid = cv2.resize(r_gt.astype(np.float32), (grid[1], grid[0]), interpolation=cv2.INTER_AREA).reshape(-1)
        keep = gt_grid > 0.05
        if not keep.any():
            # For tiny sub-patch defects (e.g. MVTec AD 2 can), keep the single highest-overlap patch
            keep[int(np.argmax(gt_grid))] = True
        parts.append(feats[keep])
    return np.concatenate(parts, axis=0).astype(np.float32)


@torch.inference_mode()
def build_normal_bank(dino, tfm, train_paths, use_mask: bool, device: torch.device, rotate: bool = True):
    parts = []
    for p in train_paths:
        rgb = np.asarray(Image.open(p).convert("RGB"))
        imgs = augment_rotations(rgb) if rotate else [rgb]
        for aug in imgs:
            t, g = prepare_dino_tensor(Image.fromarray(aug), tfm)
            f, _ = dino_features_and_attn(dino, t, device, need_attn=False)
            m = compute_dino_pca_mask(f, g, use_mask)
            parts.append(f[m])
    return F.normalize(torch.tensor(np.concatenate(parts, axis=0), device=device, dtype=torch.float32), dim=1)


def pick_stratified_defects(defective_samples, k_def: int, seed: int):
    """Deterministically pick k_def setup defects spread across defect types; return (setup, heldout)."""
    by_type = {}
    for s in defective_samples:
        by_type.setdefault(s[1], []).append(s)
    types = sorted(by_type)
    # Round-robin across defect types with seed offset
    ordered = []
    max_len = max(len(v) for v in by_type.values())
    for idx in range(max_len):
        for t in types:
            arr = by_type[t]
            pos = (idx + seed) % len(arr)
            if idx < len(arr):
                ordered.append(arr[pos])
    # Deduplicate preserving order
    seen, unique = set(), []
    for s in ordered:
        key = str(s[0])
        if key not in seen:
            seen.add(key)
            unique.append(s)
    setup = unique[:k_def]
    setup_set = {str(s[0]) for s in setup}
    heldout = [s for s in defective_samples if str(s[0]) not in setup_set]
    return setup, heldout


def fast_curves_from_maps(amaps, gt_info):
    """Exact same histogram curves as ad2_eval_stream.curves_from_maps, using precomputed GT components."""
    lo = min(float(a.min()) for a in amaps)
    hi = max(float(a.max()) for a in amaps)
    scale = (NBINS - 1) / max(hi - lo, 1e-12)
    fp = np.zeros(NBINS, np.float64)
    pos = np.zeros(NBINS, np.float64)
    pro = np.zeros(NBINS, np.float64)
    n_ok = n_pos = n_regions = 0
    for a, gi in zip(amaps, gt_info):
        b = ((a - lo) * scale).astype(np.int64)
        g = gi["gt"]
        fp += np.bincount(b[~g], minlength=NBINS)
        n_ok += gi["n_ok"]
        if gi["has_pos"]:
            bl = b[g]
            pos += np.bincount(bl, minlength=NBINS)
            pro += np.bincount(bl, weights=gi["weights"], minlength=NBINS)
            n_pos += gi["n_pos"]
            n_regions += gi["n_reg"]
    fpr = np.cumsum(fp[::-1]) / n_ok
    tpr = np.cumsum(pos[::-1]) / max(n_pos, 1)
    pros = np.cumsum(pro[::-1]) / max(n_regions, 1)
    tp, fpc = np.cumsum(pos[::-1]), np.cumsum(fp[::-1])
    return fpr, tpr, pros, tp, fpc, n_pos


def precompute_gt_info(gt: np.ndarray) -> dict:
    has_pos = bool(gt.any())
    info = {"gt": gt, "n_ok": int((~gt).sum()), "has_pos": has_pos, "n_pos": 0, "n_reg": 0, "weights": None}
    if has_pos:
        lab, n = cc_label(gt, np.ones((3, 3), int))
        sizes = np.bincount(lab.ravel())
        info["weights"] = 1.0 / sizes[lab[gt]]
        info["n_pos"] = int(gt.sum())
        info["n_reg"] = int(n)
    return info


@torch.inference_mode()
def eval_dual_memory_split(test_cache, normal_bank, defect_bank, alphas):
    """Evaluate alphas=(0.0, 0.25, 0.5, 1.0) on cached test features (same exact held-out split!)."""
    d_norms, d_anoms = [], []
    for item in test_cache:
        qf = item["qf"]
        dn = np.zeros(item["mask"].shape[0], dtype=np.float32)
        da = np.ones(item["mask"].shape[0], dtype=np.float32)  # masked bg gets large distance to defect
        dn[item["mask"]] = min_cos_dist_gpu(qf, normal_bank)
        da[item["mask"]] = min_cos_dist_gpu(qf, defect_bank)
        d_norms.append(dn)
        d_anoms.append(da)

    y_true = [0 if item["is_good"] else 1 for item in test_cache]
    gt_info = [item["gt_info"] for item in test_cache]
    out = {}
    for alpha in alphas:
        img_scores = []
        amaps = []
        for dn, da, item in zip(d_norms, d_anoms, test_cache):
            comb = np.zeros_like(dn)
            if alpha == 0.0:
                comb[item["mask"]] = dn[item["mask"]]
            else:
                # Shift by +alpha so scores remain non-negative inside foreground while background stays 0
                comb[item["mask"]] = np.maximum(0.0, dn[item["mask"]] - alpha * da[item["mask"]] + alpha)
            img_scores.append(mean_top1p(comb))
            amaps.append(dists2map(comb.reshape(item["grid"]), item["size_wh"], sigma=4.0))

        m = summarize_curves(fast_curves_from_maps(amaps, gt_info), len(test_cache))
        m["image_auroc"] = float(roc_auc_score(y_true, img_scores))
        out[str(alpha)] = m
    return out


@torch.inference_mode()
def run_mvtec_ad(dino, tfm, dataset: Path, device: torch.device, seeds=(0, 1, 2), k_defs=(1, 4)):
    print("=== EXP-010 Part 1: Dual-Memory AnomalyDINO on MVTec AD (15 categories, 448 px) ===", flush=True)
    per_k = {str(k): {"seeds": {str(s): {"categories": {}, "macro": {}} for s in seeds}, "summary": {}} for k in k_defs}

    for cat in MVTEC_CATEGORIES:
        use_mask = DINOV2_MASKING_DEFAULT[cat]
        train_photos = list_mvtec_train(dataset, cat)
        all_test = list_mvtec_test(dataset, cat)
        good_test = [s for s in all_test if s[1] == "good"]
        bad_test = [s for s in all_test if s[1] != "good"]

        # Cache test features once per category
        feat_map = {}
        for photo, defect, mask_path in all_test:
            pil = Image.open(photo).convert("RGB")
            size_wh = pil.size
            t, g = prepare_dino_tensor(pil, tfm)
            f, _ = dino_features_and_attn(dino, t, device, need_attn=False)
            m = compute_dino_pca_mask(f, g, use_mask)
            qf = F.normalize(torch.tensor(f[m], device=device, dtype=torch.float32), dim=1)
            gt = load_mask_bool(mask_path, size_wh)
            feat_map[str(photo)] = {
                "qf": qf, "mask": m, "grid": g, "size_wh": size_wh,
                "is_good": (defect == "good"), "gt_info": precompute_gt_info(gt),
            }

        for seed in seeds:
            ref_norm = train_photos[seed * 16:(seed + 1) * 16]
            if len(ref_norm) < 16:
                ref_norm = train_photos[:16]
            norm_bank = build_normal_bank(dino, tfm, ref_norm, use_mask, device, rotate=True)

            for k_def in k_defs:
                setup_bad, heldout_bad = pick_stratified_defects(bad_test, k_def, seed)
                def_parts = [extract_defect_patches_from_image(dino, tfm, p, mp, device, rotate=True)
                             for p, _, mp in setup_bad]
                def_bank = F.normalize(torch.tensor(np.concatenate(def_parts, axis=0), device=device, dtype=torch.float32), dim=1)
                eval_cache = [feat_map[str(p)] for p, _, _ in (good_test + heldout_bad)]
                metrics_by_alpha = eval_dual_memory_split(eval_cache, norm_bank, def_bank, ALPHAS)
                per_k[str(k_def)]["seeds"][str(seed)]["categories"][cat] = metrics_by_alpha
                del def_bank
            del norm_bank
            if device.type == "cuda":
                torch.cuda.empty_cache()

        a0 = mean(per_k["4"]["seeds"][str(s)]["categories"][cat]["0.0"]["image_auroc"] * 100 for s in seeds)
        a5 = mean(per_k["4"]["seeds"][str(s)]["categories"][cat]["0.5"]["image_auroc"] * 100 for s in seeds)
        p0 = mean(per_k["4"]["seeds"][str(s)]["categories"][cat]["0.0"]["seg_AUPRO@0.3"] * 100 for s in seeds)
        p5 = mean(per_k["4"]["seeds"][str(s)]["categories"][cat]["0.5"]["seg_AUPRO@0.3"] * 100 for s in seeds)
        print(f"  [AD1 {cat:11s}] 4-def: AUROC {a0:5.1f}->{a5:5.1f} ({a5-a0:+4.1f}) | PRO30 {p0:5.1f}->{p5:5.1f} ({p5-p0:+4.1f})", flush=True)
        del feat_map
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for k_def in k_defs:
        ks = str(k_def)
        for s in seeds:
            per_k[ks]["seeds"][str(s)]["macro"] = {
                str(a): {
                    mk: float(mean(per_k[ks]["seeds"][str(s)]["categories"][c][str(a)][mk] for c in MVTEC_CATEGORIES))
                    for mk in ("image_auroc", "seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")
                }
                for a in ALPHAS
            }
        per_k[ks]["summary"] = {
            str(a): {
                mk: {
                    "mean": float(np.mean([per_k[ks]["seeds"][str(s)]["macro"][str(a)][mk] for s in seeds])),
                    "std": float(np.std([per_k[ks]["seeds"][str(s)]["macro"][str(a)][mk] for s in seeds])),
                }
                for mk in ("image_auroc", "seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")
            }
            for a in ALPHAS
        }
    return per_k


def list_ad2_lighting(ad2_root: Path, cat: str, lighting: str):
    tp = ad2_root / cat / "test_public"
    gt_root = tp / "ground_truth" / "bad"
    goods = sorted((tp / "good").glob(f"*_{lighting}.png"))
    bads = sorted((tp / "bad").glob(f"*_{lighting}.png"))
    if not goods or not bads:
        return [], []
    good_items = [(p, "good", None) for p in goods]
    bad_items = []
    for p in bads:
        m = gt_root / f"{p.stem}_mask.png"
        if not m.is_file():
            raise FileNotFoundError(m)
        bad_items.append((p, "bad", m))
    return good_items, bad_items


@torch.inference_mode()
def run_mvtec_ad2(dino, tfm, ad2_root: Path, device: torch.device,
                  seeds=(0, 1, 2), k_defs=(1, 4), checkpoint_path: Path | None = None):
    print("=== EXP-010 Part 2: Dual-Memory AnomalyDINO on MVTec AD 2 (8 categories x lightings, 448 px) ===", flush=True)
    out = {str(k): {lt: {"seeds": {str(s): {"categories": {}, "macro": {}} for s in seeds}, "summary": {}}
                    for lt in AD2_LIGHTINGS} for k in k_defs}

    for cat in AD2_CATEGORIES:
        train_photos = sorted((ad2_root / cat / "train" / "good").glob("*.png"))
        assert len(train_photos) >= 48, f"Not enough AD2 train images for {cat}"
        # Cache all lighting splits for this category once
        light_cache = {}
        reg_good, reg_bad = list_ad2_lighting(ad2_root, cat, "regular")
        for lt in AD2_LIGHTINGS:
            gs, bs = list_ad2_lighting(ad2_root, cat, lt)
            if not gs or not bs:
                continue
            items = []
            for p, lbl, mp in (gs + bs):
                pil = Image.open(p).convert("RGB")
                size_wh = pil.size
                t, g = prepare_dino_tensor(pil, tfm)
                f, _ = dino_features_and_attn(dino, t, device, need_attn=False)
                m = np.ones(f.shape[0], dtype=bool)  # AD2 uses no PCA masking (per EXP-002)
                qf = F.normalize(torch.tensor(f, device=device, dtype=torch.float32), dim=1)
                gt = load_mask_bool(mp, size_wh)
                items.append({
                    "path": str(p), "qf": qf, "mask": m, "grid": g, "size_wh": size_wh,
                    "is_good": (lbl == "good"), "gt_info": precompute_gt_info(gt),
                })
            light_cache[lt] = items

        for seed in seeds:
            ref_norm = train_photos[seed * 16:(seed + 1) * 16]
            norm_bank = build_normal_bank(dino, tfm, ref_norm, False, device, rotate=True)

            for k_def in k_defs:
                # Pick k_def setup defects from regular lighting ONLY; exclude those exact physical
                # scene IDs (e.g. "000") across ALL lighting conditions so there is zero scene leakage!
                setup_start = (seed * k_def) % max(1, len(reg_bad) - k_def)
                setup_bad = reg_bad[setup_start:setup_start + k_def]
                setup_scene_ids = {Path(p).stem.split("_", 1)[0] for p, _, _ in setup_bad}
                def_parts = [extract_defect_patches_from_image(dino, tfm, p, mp, device, rotate=True)
                             for p, _, mp in setup_bad]
                def_bank = F.normalize(torch.tensor(np.concatenate(def_parts, axis=0), device=device, dtype=torch.float32), dim=1)

                for lt, items in light_cache.items():
                    eval_items = [
                        it for it in items
                        if not ((not it["is_good"]) and Path(it["path"]).stem.split("_", 1)[0] in setup_scene_ids)
                    ]
                    out[str(k_def)][lt]["seeds"][str(seed)]["categories"][cat] = eval_dual_memory_split(
                        eval_items, norm_bank, def_bank, ALPHAS
                    )
                del def_bank
            del norm_bank
            if device.type == "cuda":
                torch.cuda.empty_cache()

        a0 = mean(out["4"]["regular"]["seeds"][str(s)]["categories"][cat]["0.0"]["image_auroc"] * 100 for s in seeds)
        a5 = mean(out["4"]["regular"]["seeds"][str(s)]["categories"][cat]["0.5"]["image_auroc"] * 100 for s in seeds)
        p0 = mean(out["4"]["regular"]["seeds"][str(s)]["categories"][cat]["0.0"]["seg_AUPRO@0.05"] * 100 for s in seeds)
        p5 = mean(out["4"]["regular"]["seeds"][str(s)]["categories"][cat]["0.5"]["seg_AUPRO@0.05"] * 100 for s in seeds)
        print(f"  [AD2 {cat:11s}] regular 4-def: AUROC {a0:5.1f}->{a5:5.1f} ({a5-a0:+4.1f}) | PRO5 {p0:5.1f}->{p5:5.1f} ({p5-p0:+4.1f})", flush=True)
        if checkpoint_path is not None:
            save_json(checkpoint_path, out)
        del light_cache
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for k_def in k_defs:
        ks = str(k_def)
        for lt in AD2_LIGHTINGS:
            present_cats = sorted(out[ks][lt]["seeds"]["0"]["categories"].keys())
            if not present_cats:
                continue
            for s in seeds:
                out[ks][lt]["seeds"][str(s)]["macro"] = {
                    str(a): {
                        mk: float(mean(out[ks][lt]["seeds"][str(s)]["categories"][c][str(a)][mk] for c in present_cats))
                        for mk in ("image_auroc", "seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")
                    }
                    for a in ALPHAS
                }
            out[ks][lt]["summary"] = {
                str(a): {
                    mk: {
                        "mean": float(np.mean([out[ks][lt]["seeds"][str(s)]["macro"][str(a)][mk] for s in seeds])),
                        "std": float(np.std([out[ks][lt]["seeds"][str(s)]["macro"][str(a)][mk] for s in seeds])),
                    }
                    for mk in ("image_auroc", "seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")
                }
                for a in ALPHAS
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mvtec_ad", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mvtec-ad2", type=Path, default=None)
    parser.add_argument("--skip-ad1", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t0 = time.monotonic()

    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(device)
    tfm = dino_transform(448)

    res = {
        "backbone": "dinov2_vits14",
        "resolution": 448,
        "normal_shots": 16,
        "defect_shots": [1, 4],
        "alphas": list(ALPHAS),
    }
    if not args.skip_ad1:
        res["mvtec_ad"] = run_mvtec_ad(dino, tfm, args.mvtec_ad, device)
        save_json(args.output / "exp010_dual_memory.json", res)

    if args.mvtec_ad2 is not None and (args.mvtec_ad2 / "can" / "test_public").is_dir():
        res["mvtec_ad2"] = run_mvtec_ad2(
            dino, tfm, args.mvtec_ad2, device,
            checkpoint_path=args.output / "exp010_ad2_partial.json",
        )
    else:
        print("MVTec AD 2 directory not found; skipping Part 2.", flush=True)

    res["total_seconds"] = time.monotonic() - t0
    save_json(args.output / ("exp010_ad2_dual_memory.json" if args.skip_ad1 else "exp010_dual_memory.json"), res)
    print(f"EXP-010 FINISHED in {res['total_seconds']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
