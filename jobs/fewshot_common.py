"""Shared helpers for EXP-015..019: dataset listing (MVTec AD, MVTec AD 2, VisA), cached DINOv2 features,
normal-bank nearest-neighbour scoring and held-out evaluation. Reuses EXP-010 / mvtec_study code."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from ad2_eval_stream import summarize_curves
from exp010_dual_memory import (AD2_CATEGORIES, AD2_LIGHTINGS, build_normal_bank, extract_defect_patches_from_image,
                                fast_curves_from_maps, min_cos_dist_gpu, pick_stratified_defects, precompute_gt_info)
from mvtec_study import (DINOV2_MASKING_DEFAULT, MVTEC_CATEGORIES, compute_dino_pca_mask, dino_features_and_attn,
                         dino_transform, dists2map, load_mask_bool, mean_top1p, prepare_dino_tensor, save_json)

VISA_CATEGORIES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
                   "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum")
IMG_EXT = (".png", ".jpg", ".jpeg", ".JPG", ".PNG")
METRIC_KEYS = ("image_auroc", "seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")


def _imgs(folder: Path):
    return sorted(p for p in folder.glob("*") if p.suffix in IMG_EXT) if folder.is_dir() else []


def _mask_for(gt_dir: Path, photo: Path):
    for name in (f"{photo.stem}_mask.png", f"{photo.stem}.png"):
        if (gt_dir / name).is_file():
            return gt_dir / name
    raise FileNotFoundError(f"mask for {photo}")


def categories(kind: str):
    only = os.environ.get("AD_CATEGORIES")  # comma list, for smoke tests and resumable partial runs
    cats = {"mvtec": MVTEC_CATEGORIES, "visa": VISA_CATEGORIES, "ad2": AD2_CATEGORIES}[kind]
    return tuple(c for c in cats if c in only.split(",")) if only else cats


def use_mask(kind: str, cat: str) -> bool:
    # Official AnomalyDINO 'agnostic': MVTec per-category table, VisA always masked, custom (AD 2) never masked.
    return {"mvtec": DINOV2_MASKING_DEFAULT.get(cat, False), "visa": True, "ad2": False}[kind]


def list_split(root: Path, kind: str, cat: str, lighting: str = "regular"):
    """Return dict: train (normal paths), calib (held-out normal paths, never references), test [(path, label, mask)]."""
    if kind == "ad2":
        tp = root / cat / "test_public"
        good = [(p, "good", None) for p in _imgs(tp / "good") if p.stem.endswith(f"_{lighting}")]
        bad = [(p, "bad", _mask_for(tp / "ground_truth" / "bad", p)) for p in _imgs(tp / "bad")
               if p.stem.endswith(f"_{lighting}")]
        return {"train": _imgs(root / cat / "train" / "good"),
                "calib": _imgs(root / cat / "validation" / "good")[:8],
                "test": good + bad}
    test = []
    for d in sorted(p for p in (root / cat / "test").iterdir() if p.is_dir()):
        for p in _imgs(d):
            test.append((p, d.name, None if d.name == "good" else _mask_for(root / cat / "ground_truth" / d.name, p)))
    train = _imgs(root / cat / "train" / "good")
    return {"train": train[:-8], "calib": train[-8:], "test": test}


def scene_id(path) -> str:
    return Path(path).stem.split("_", 1)[0]


@torch.inference_mode()
def encode(dino, tfm, path: Path, masked: bool, device, mask_path=None, keep_gt=True):
    pil = Image.open(path).convert("RGB")
    t, g = prepare_dino_tensor(pil, tfm)
    f, _ = dino_features_and_attn(dino, t, device, need_attn=False)
    m = compute_dino_pca_mask(f, g, masked)
    item = {"path": str(path), "feat": f, "qf": F.normalize(torch.tensor(f[m], device=device), dim=1),
            "mask": m, "grid": g, "size_wh": pil.size}
    if keep_gt:
        item["gt_info"] = precompute_gt_info(load_mask_bool(mask_path, pil.size))
    return item


def patch_dists(item, bank) -> np.ndarray:
    d = np.zeros(item["mask"].shape[0], dtype=np.float32)
    d[item["mask"]] = min_cos_dist_gpu(item["qf"], bank)
    return d


def evaluate(amaps, scores, labels, gt_infos) -> dict:
    m = summarize_curves(fast_curves_from_maps(amaps, gt_infos), len(labels))
    m["image_auroc"] = float(roc_auc_score(labels, scores))
    return m


def macro(per_cat: dict, keys=METRIC_KEYS) -> dict:
    cats = sorted(per_cat)
    return {k: float(np.mean([per_cat[c][k] for c in cats])) for k in keys if all(k in per_cat[c] for c in cats)}


def load_ckpt(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}

