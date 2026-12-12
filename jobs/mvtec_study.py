"""Unified MVTec AD study: AnomalyDINO 0-shot PRO, full WinCLIP/WinCLIP+ (0/1/4/16-shot),
DINOv2 vs OpenCLIP self-attention analysis, and SAM ViT-B defect localization refinement.

Saves results incrementally after each part so partial progress is never lost.
"""

import argparse
import gc
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from statistics import mean, median

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, label as cc_label
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ad2_eval_stream import curves_from_maps, summarize_curves

MVTEC_CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
)
TEXTURE_CATEGORIES = {"carpet", "grid", "leather", "tile", "wood"}
DINOV2_MASKING_DEFAULT = {
    c: (c in {"capsule", "hazelnut", "pill", "screw", "toothbrush"})
    for c in MVTEC_CATEGORIES
}

# CVPR 2023 WinCLIP Compositional Prompt Ensemble (Jeong et al., Table 10)
WINCLIP_TEMPLATES_22 = (
    "a cropped photo of the {}.",
    "a cropped photo of a {}.",
    "a close-up photo of a {}.",
    "a close-up photo of the {}.",
    "a bright photo of a {}.",
    "a bright photo of the {}.",
    "a dark photo of a {}.",
    "a dark photo of the {}.",
    "a jpeg corrupted photo of a {}.",
    "a jpeg corrupted photo of the {}.",
    "a blurry photo of a {}.",
    "a blurry photo of the {}.",
    "a photo of a {}.",
    "a photo of the {}.",
    "a photo of a small {}.",
    "a photo of the small {}.",
    "a photo of a large {}.",
    "a photo of the large {}.",
    "a photo of the {} for visual inspection.",
    "a photo of a {} for visual inspection.",
    "a photo of the {} for anomaly detection.",
    "a photo of a {} for anomaly detection.",
)
WINCLIP_NORMAL_STATES_7 = (
    "{}",
    "flawless {}",
    "perfect {}",
    "unblemished {}",
    "{} without flaw",
    "{} without defect",
    "{} without damage",
)
WINCLIP_ABNORMAL_STATES_4 = (
    "damaged {}",
    "{} with flaw",
    "{} with defect",
    "{} with damage",
)
WINCLIP_ABNORMAL_STATES_EXTENDED = WINCLIP_ABNORMAL_STATES_4 + (
    "broken {}",
    "{} with scratch",
    "{} with stain",
    "{} with hole",
    "{} with crack",
)
COMPACT_TEMPLATES_3 = ("a photo of {}", "a close-up of {}", "an inspection image of {}")
COMPACT_NORMAL_3 = ("{} without damage", "{} in normal condition", "{} without defects")
COMPACT_ABNORMAL_3 = ("{} with a defect", "{} with damage", "{} with an anomaly")

SAM_VIT_B_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"


def category_display_name(category: str) -> str:
    return category.replace("_", " ")


def list_mvtec_test(dataset: Path, category: str):
    """Return sorted list of (photo_path, defect_type, mask_path_or_None)."""
    test_root = dataset / category / "test"
    gt_root = dataset / category / "ground_truth"
    samples = []
    for defect_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
        defect = defect_dir.name
        for photo in sorted(defect_dir.glob("*.png")):
            mask = None
            if defect != "good":
                mask = gt_root / defect / f"{photo.stem}_mask.png"
                if not mask.is_file():
                    raise FileNotFoundError(mask)
            samples.append((photo, defect, mask))
    assert samples, f"No test images found for {category}"
    return samples


def list_mvtec_train(dataset: Path, category: str):
    train_root = dataset / category / "train" / "good"
    photos = sorted(train_root.glob("*.png"))
    assert photos, f"No train/good images found for {category}"
    return photos


def load_mask_bool(mask_path, size_wh):
    if mask_path is None:
        return np.zeros((size_wh[1], size_wh[0]), dtype=bool)
    with Image.open(mask_path) as im:
        return np.asarray(im.convert("L")) > 0


def mean_top1p(distances: np.ndarray) -> float:
    flat = distances.reshape(-1)
    k = int(len(flat) * 0.01)
    if k <= 0:
        return float(np.max(flat))
    return float(np.mean(np.partition(flat, -k)[-k:]))


def dists2map(dists_2d: np.ndarray, size_wh: tuple[int, int], sigma: float = 4.0) -> np.ndarray:
    resized = cv2.resize(dists_2d.astype(np.float32), size_wh, interpolation=cv2.INTER_LINEAR)
    if sigma > 0:
        resized = gaussian_filter(resized, sigma=sigma)
    return resized.astype(np.float32)


def rotate_image_rgb(image: np.ndarray, angle: float) -> np.ndarray:
    center = (image.shape[1] / 2.0, image.shape[0] / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, mat, (image.shape[1], image.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_DEFAULT)


def augment_rotations(image: np.ndarray, angles=(0, 45, 90, 135, 180, 225, 270, 315)):
    return [rotate_image_rgb(image, a) for a in angles]


def dino_transform(resolution: int):
    return transforms.Compose([
        transforms.Resize(size=resolution, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def prepare_dino_tensor(pil_rgb: Image.Image, tfm, patch_size: int = 14):
    t = tfm(pil_rgb)
    h, w = t.shape[1:]
    ch, cw = h - h % patch_size, w - w % patch_size
    t = t[:, :ch, :cw]
    return t, (ch // patch_size, cw // patch_size)


def compute_dino_pca_mask(features: np.ndarray, grid_size: tuple[int, int], use_mask: bool,
                          threshold: float = 10.0, kernel_size: int = 3, border: float = 0.2) -> np.ndarray:
    if not use_mask:
        return np.ones(features.shape[0], dtype=bool)
    pca = PCA(n_components=1, svd_solver="randomized", random_state=0)
    first_pc = pca.fit_transform(features.astype(np.float32))
    mask = first_pc > threshold
    gh, gw = grid_size
    m = mask.reshape(grid_size)[int(gh * border):int(gh * (1 - border)),
                                int(gw * border):int(gw * (1 - border))]
    if m.sum() <= m.size * 0.35:
        mask = -first_pc > threshold
    # Match upstream AnomalyDINO backbones.py (flattened morphology kept for exact reproduction)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    return mask.squeeze()


def sync_if_cuda(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def dino_features_and_attn(model, img_tensor: torch.Tensor, device: torch.device, need_attn: bool = False):
    batch = img_tensor.unsqueeze(0).to(device)
    if not need_attn:
        tokens = model.get_intermediate_layers(batch)[0][0]
        return tokens.float().cpu().numpy(), None
    x = model.prepare_tokens_with_masks(batch)
    for blk in model.blocks[:-1]:
        x = blk(x)
    blk = model.blocks[-1]
    x_norm = blk.norm1(x)
    b, n, c = x_norm.shape
    num_heads = blk.attn.num_heads
    qkv = blk.attn.qkv(x_norm).reshape(b, n, 3, num_heads, c // num_heads).permute(2, 0, 3, 1, 4)
    q_cls = qkv[0][:, :, :1, :]
    k = qkv[1]
    attn_logits = (q_cls @ k.transpose(-2, -1)) * blk.attn.scale
    attn = attn_logits.softmax(dim=-1)[0, :, 0, 1:].mean(dim=0)  # (N_patches,)
    x_out = model.norm(blk(x))
    tokens = x_out[0, 1:]
    return tokens.float().cpu().numpy(), attn.float().cpu().numpy()


def eval_maps_and_auroc(samples, maps_iter_fn, image_scores):
    y_true = [0 if defect == "good" else 1 for _, defect, _ in samples]
    metrics = summarize_curves(curves_from_maps(maps_iter_fn), len(samples))
    metrics["image_auroc"] = float(roc_auc_score(y_true, image_scores))
    return metrics


def save_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


# =============================================================================
# PART 1: AnomalyDINO (DINOv2-S/14) batched 0-shot PRO + 1-shot seed 0 maps/timing
# =============================================================================
@torch.inference_mode()
def run_part1_dinov2(dataset: Path, output: Path, categories, device: torch.device, resolutions=(448, 672)):
    print("=== PART 1: AnomalyDINO DINOv2 batched 0-shot + 1-shot seed 0 benchmark ===", flush=True)
    t0 = time.monotonic()
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model.eval().to(device)
    model_setup_s = time.monotonic() - t0

    maps_dir = output / "cache_maps" / "dinov2_1shot_672"
    maps_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "backbone": "dinov2_vits14",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "model_setup_seconds": model_setup_s,
        "batched_0shot": {},
        "oneshot_seed0_672": {"categories": {}, "macro": {}},
    }

    for res in resolutions:
        tfm = dino_transform(res)
        cat_metrics = {}
        all_inf_times = []
        for cat in categories:
            samples = list_mvtec_test(dataset, cat)
            use_mask = DINOV2_MASKING_DEFAULT[cat]
            feats_list, masks_list, grids_list, sizes_list = [], [], [], []
            extract_times = []
            for photo, _, _ in samples:
                with Image.open(photo) as im:
                    rgb = im.convert("RGB")
                    size_wh = rgb.size
                    tensor, grid = prepare_dino_tensor(rgb, tfm)
                sync_if_cuda(device)
                ts = time.monotonic()
                feats, _ = dino_features_and_attn(model, tensor, device, need_attn=False)
                sync_if_cuda(device)
                extract_times.append(time.monotonic() - ts)
                mask = compute_dino_pca_mask(feats, grid, use_mask)
                feats_list.append(feats)
                masks_list.append(mask)
                grids_list.append(grid)
                sizes_list.append(size_wh)

            # Mutual scoring (exact upstream run_anomalydino_batched.py, row-chunked to fit 10 GB VRAM)
            normed = [F.normalize(torch.tensor(f, device=device, dtype=torch.float32), dim=1) for f in feats_list]
            patch_maps = []
            image_scores = []
            score_times = []
            for idx in range(len(normed)):
                sync_if_cuda(device)
                ts = time.monotonic()
                sample_f = normed[idx]
                others_f = torch.cat([normed[j] for j in range(len(normed)) if j != idx], dim=0)
                k = max(1, int(0.001 * others_f.shape[0]))
                means_chunks = []
                for r0 in range(0, sample_f.shape[0], 256):
                    cos_dist = 1.0 - (sample_f[r0:r0 + 256] @ others_f.T)
                    q_dist = torch.kthvalue(cos_dist, k, dim=1).values.unsqueeze(1)
                    low_mask = (cos_dist < q_dist) if k > 1 else (cos_dist <= q_dist)
                    denom = low_mask.sum(dim=1, dtype=torch.float32).clamp(min=1.0)
                    means_chunks.append((cos_dist * low_mask).sum(dim=1) / denom)
                    del cos_dist, q_dist, low_mask
                dists = torch.cat(means_chunks, dim=0).cpu().numpy()
                dists[~masks_list[idx]] = 0.0
                sync_if_cuda(device)
                score_times.append(time.monotonic() - ts)
                patch_maps.append(dists.reshape(grids_list[idx]).astype(np.float32))
                image_scores.append(mean_top1p(dists))
                del others_f, means_chunks

            del normed
            if device.type == "cuda":
                torch.cuda.empty_cache()

            total_per_img = [e + s for e, s in zip(extract_times, score_times)]
            all_inf_times.extend(total_per_img)

            def read_maps():
                for i, (_, _, mask_path) in enumerate(samples):
                    amap = dists2map(patch_maps[i], sizes_list[i], sigma=4.0)
                    yield amap, load_mask_bool(mask_path, sizes_list[i])

            m = eval_maps_and_auroc(samples, read_maps, image_scores)
            m["median_inference_seconds"] = float(median(total_per_img))
            m["median_extract_seconds"] = float(median(extract_times))
            m["median_mutual_score_seconds"] = float(median(score_times))
            cat_metrics[cat] = m
            print(f"  [DINOv2 0-shot {res}px] {cat:11s}: AUROC={m['image_auroc']*100:5.1f}% "
                  f"PRO30={m['seg_AUPRO@0.3']*100:5.1f}% PxAUROC={m['seg_AUROC']*100:5.1f}% "
                  f"({m['median_inference_seconds']*1000:5.1f} ms)", flush=True)

        keys = ("image_auroc", "seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")
        result["batched_0shot"][str(res)] = {
            "categories": cat_metrics,
            "macro": {k: float(mean(cat_metrics[c][k] for c in categories)) for k in keys},
            "median_inference_seconds": float(median(all_inf_times)),
        }
        save_json(output / "part1_dinov2_0shot.json", result)

    # Also run AnomalyDINO 1-shot seed 0 at 672 px on this exact GPU (same-GPU timing + cached maps for Parts 3 & 4)
    if 672 in resolutions:
        tfm672 = dino_transform(672)
        os_cats = {}
        os_times = []
        for cat in categories:
            samples = list_mvtec_test(dataset, cat)
            ref_path = list_mvtec_train(dataset, cat)[0]  # seed 0, 1-shot
            use_mask = DINOV2_MASKING_DEFAULT[cat]
            ref_rgb = np.asarray(Image.open(ref_path).convert("RGB"))
            bank_parts = []
            sync_if_cuda(device)
            t_bank = time.monotonic()
            for aug_img in augment_rotations(ref_rgb):
                tensor, grid = prepare_dino_tensor(Image.fromarray(aug_img), tfm672)
                feats, _ = dino_features_and_attn(model, tensor, device, need_attn=False)
                mask = compute_dino_pca_mask(feats, grid, use_mask)
                bank_parts.append(feats[mask])
            bank = F.normalize(torch.tensor(np.concatenate(bank_parts, axis=0), device=device, dtype=torch.float32), dim=1)
            sync_if_cuda(device)
            bank_s = time.monotonic() - t_bank

            cat_map_dir = maps_dir / cat
            cat_map_dir.mkdir(exist_ok=True)
            patch_maps, sizes_list, scores_list, inf_times = [], [], [], []
            for photo, defect, _ in samples:
                with Image.open(photo) as im:
                    rgb = im.convert("RGB")
                    size_wh = rgb.size
                sync_if_cuda(device)
                ts = time.monotonic()
                tensor, grid = prepare_dino_tensor(rgb, tfm672)
                feats, _ = dino_features_and_attn(model, tensor, device, need_attn=False)
                mask = compute_dino_pca_mask(feats, grid, use_mask)
                qf = F.normalize(torch.tensor(feats[mask], device=device, dtype=torch.float32), dim=1)
                # Chunked exact cosine 1-NN on GPU
                max_sim = torch.full((qf.shape[0],), -1e9, device=device)
                for s0 in range(0, bank.shape[0], 8192):
                    sim = qf @ bank[s0:s0 + 8192].T
                    max_sim = torch.maximum(max_sim, sim.max(dim=1).values)
                dists = np.zeros(mask.shape[0], dtype=np.float32)
                dists[mask] = (1.0 - max_sim).cpu().numpy()
                sync_if_cuda(device)
                inf_times.append(time.monotonic() - ts)
                pmap = dists.reshape(grid)
                patch_maps.append(pmap)
                sizes_list.append(size_wh)
                scores_list.append(mean_top1p(dists))
                np.save(cat_map_dir / f"{defect}_{photo.stem}.npy", pmap.astype(np.float16))

            del bank
            if device.type == "cuda":
                torch.cuda.empty_cache()

            os_times.extend(inf_times)

            def read_os_maps():
                for i, (_, _, mask_path) in enumerate(samples):
                    yield dists2map(patch_maps[i], sizes_list[i], sigma=4.0), load_mask_bool(mask_path, sizes_list[i])

            m = eval_maps_and_auroc(samples, read_os_maps, scores_list)
            m["bank_setup_seconds"] = float(bank_s)
            m["median_inference_seconds"] = float(median(inf_times))
            os_cats[cat] = m
            print(f"  [DINOv2 1-shot 672px s0] {cat:11s}: AUROC={m['image_auroc']*100:5.1f}% "
                  f"PRO30={m['seg_AUPRO@0.3']*100:5.1f}% ({m['median_inference_seconds']*1000:5.1f} ms)", flush=True)

        keys = ("image_auroc", "seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")
        result["oneshot_seed0_672"] = {
            "categories": os_cats,
            "macro": {k: float(mean(os_cats[c][k] for c in categories)) for k in keys},
            "median_inference_seconds": float(median(os_times)),
        }

    result["total_seconds"] = time.monotonic() - t0
    save_json(output / "part1_dinov2_0shot.json", result)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("PART 1 finished.", flush=True)
    return result


# =============================================================================
# PART 2: Paper-faithful WinCLIP (0-shot, 3 prompt sets) + WinCLIP+ (1/4/16-shot x 3 seeds)
# =============================================================================
def build_winclip_prompt_sets(category: str):
    obj = category_display_name(category)
    return {
        "cpe_paper": (
            [t.format(s.format(obj)) for s in WINCLIP_NORMAL_STATES_7 for t in WINCLIP_TEMPLATES_22],
            [t.format(s.format(obj)) for s in WINCLIP_ABNORMAL_STATES_4 for t in WINCLIP_TEMPLATES_22],
        ),
        "cpe_extended": (
            [t.format(s.format(obj)) for s in WINCLIP_NORMAL_STATES_7 for t in WINCLIP_TEMPLATES_22],
            [t.format(s.format(obj)) for s in WINCLIP_ABNORMAL_STATES_EXTENDED for t in WINCLIP_TEMPLATES_22],
        ),
        "compact_9": (
            [t.format(s.format(obj)) for s in COMPACT_NORMAL_3 for t in COMPACT_TEMPLATES_3],
            [t.format(s.format(obj)) for s in COMPACT_ABNORMAL_3 for t in COMPACT_TEMPLATES_3],
        ),
    }


def winclip_window_geometry(grid_shape: tuple[int, int], device: torch.device):
    grid = torch.arange(grid_shape[0] * grid_shape[1], device=device).reshape(grid_shape)
    out = []
    for size in (2, 3):
        indices = grid.unfold(0, size, 1).unfold(1, size, 1).reshape(-1, size * size)
        coverage = F.one_hot(indices, num_classes=grid.numel()).sum(dim=1).float()  # (N_win, N_patch)
        cls_idx = torch.zeros_like(indices[:, :1])
        out.append((torch.cat((cls_idx, indices + 1), dim=1), coverage))
    return out


@torch.inference_mode()
def encode_winclip_prototypes(model, tokenizer, prompt_sets: dict, device: torch.device):
    """Return {variant: (normal_proto, abnormal_proto)} as L2-normalized vectors."""
    protos = {}
    for name, (norm_texts, anom_texts) in prompt_sets.items():
        def encode_mean(texts):
            chunks = []
            for i in range(0, len(texts), 128):
                toks = tokenizer(texts[i:i + 128]).to(device)
                emb = F.normalize(model.encode_text(toks).float(), dim=-1)
                chunks.append(emb)
            return F.normalize(torch.cat(chunks, dim=0).mean(dim=0), dim=0)
        protos[name] = (encode_mean(norm_texts), encode_mean(anom_texts))
    return protos


@torch.inference_mode()
def extract_winclip_multiscale(model, img_batch: torch.Tensor, geometry):
    """Extract normalized global, patch (pre-proj), 2x2 window, and 3x3 window features."""
    visual = model.visual
    tokens = visual._embeds(img_batch)
    encoded_full = visual.transformer(tokens)
    pooled_full, _ = visual._pool(encoded_full)
    global_feat = F.normalize((pooled_full @ visual.proj).float(), dim=-1)[0]
    patch_raw = encoded_full[0, 1:]
    if hasattr(visual, "ln_post") and visual.ln_post is not None:
        patch_raw = visual.ln_post(patch_raw)
    patch_feat = F.normalize(patch_raw.float(), dim=-1)

    win_feats = []
    for indices, _ in geometry:
        enc = visual.transformer(tokens[0, indices])
        pooled, _ = visual._pool(enc)
        win_feats.append(F.normalize((pooled @ visual.proj).float(), dim=-1))
    return global_feat, patch_feat, win_feats[0], win_feats[1]


def score_winclip_text(global_feat, w2_feat, w3_feat, norm_p, anom_p, geometry, grid_shape, temp: float = 0.07):
    diff = anom_p - norm_p
    s_full = ((global_feat @ diff) / temp).sigmoid().clamp(min=1e-6)
    s_w2 = ((w2_feat @ diff) / temp).sigmoid().clamp(min=1e-6)
    s_w3 = ((w3_feat @ diff) / temp).sigmoid().clamp(min=1e-6)
    cov2, cov3 = geometry[0][1], geometry[1][1]
    inv = (
        s_full.reciprocal()
        + (cov2.T @ s_w2.reciprocal()) / cov2.sum(0)
        + (cov3.T @ s_w3.reciprocal()) / cov3.sum(0)
    )
    amap = (3.0 / inv).reshape(grid_shape)
    return float(s_full.item()), amap


def score_winclip_visual(patch_feat, w2_feat, w3_feat, bank_p, bank_w2, bank_w3, geometry, grid_shape):
    d_p = 0.5 * (1.0 - (patch_feat @ bank_p.T).max(dim=1).values).clamp(min=0.0, max=1.0)
    d_w2 = 0.5 * (1.0 - (w2_feat @ bank_w2.T).max(dim=1).values).clamp(min=0.0, max=1.0)
    d_w3 = 0.5 * (1.0 - (w3_feat @ bank_w3.T).max(dim=1).values).clamp(min=0.0, max=1.0)
    cov2, cov3 = geometry[0][1], geometry[1][1]
    g_w2 = (cov2.T @ d_w2) / cov2.sum(0)
    g_w3 = (cov3.T @ d_w3) / cov3.sum(0)
    return ((d_p + g_w2 + g_w3) / 3.0).reshape(grid_shape)


@torch.inference_mode()
def run_part2_winclip(dataset: Path, output: Path, categories, device: torch.device,
                      shots_list=(1, 4, 16), seeds=(0, 1, 2)):
    import open_clip
    from torchvision.transforms.functional import InterpolationMode, resize

    print("=== PART 2: Paper-faithful WinCLIP (0-shot) + WinCLIP+ (1/4/16-shot x 3 seeds) ===", flush=True)
    t0 = time.monotonic()
    backbone, weights = "ViT-B-16-plus-240", "laion400m_e31"
    model, _, transform = open_clip.create_model_and_transforms(backbone, pretrained=weights, device=device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(backbone)
    model_setup_s = time.monotonic() - t0

    grid_shape = tuple(model.visual.grid_size)
    img_h, img_w = model.visual.image_size
    geometry = winclip_window_geometry(grid_shape, device)

    cache_wc0 = output / "cache_maps" / "winclip_0shot_cpe"
    cache_wc4 = output / "cache_maps" / "winclip_4shot_seed0"
    cache_wc0.mkdir(parents=True, exist_ok=True)
    cache_wc4.mkdir(parents=True, exist_ok=True)

    result = {
        "model": backbone,
        "weights": weights,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "open_clip": open_clip.__version__,
        "image_size": [img_w, img_h],
        "grid_size": list(grid_shape),
        "model_setup_seconds": model_setup_s,
        "zero_shot": {v: {"categories": {}, "macro": {}} for v in ("cpe_paper", "cpe_extended", "compact_9")},
        "few_shot": {
            str(k): {
                "seeds": {str(s): {"categories": {}, "macro": {}} for s in seeds},
                "visual_only_seeds": {str(s): {"categories": {}, "macro": {}} for s in seeds},
                "summary": {},
            }
            for k in shots_list
        },
        "timing": {},
    }

    all_encode_times = []
    all_lookup_times = {str(k): [] for k in shots_list}

    for cat in categories:
        samples = list_mvtec_test(dataset, cat)
        train_photos = list_mvtec_train(dataset, cat)
        protos = encode_winclip_prototypes(model, tokenizer, build_winclip_prompt_sets(cat), device)

        # Determine unique training reference images needed across all (shots, seeds)
        max_needed = max(k * (max(seeds) + 1) for k in shots_list)
        needed_train = train_photos[:min(len(train_photos), max_needed)]

        def encode_photo(photo_path: Path):
            with Image.open(photo_path) as im:
                rgb = im.convert("RGB")
                size_wh = rgb.size
                batch = transform(resize(rgb, [img_h, img_w], InterpolationMode.BICUBIC)).unsqueeze(0).to(device)
            sync_if_cuda(device)
            ts = time.monotonic()
            feats = extract_winclip_multiscale(model, batch, geometry)
            sync_if_cuda(device)
            return feats, size_wh, time.monotonic() - ts

        # Encode reference images once
        train_feats = []
        for p in needed_train:
            feats, _, _ = encode_photo(p)
            train_feats.append(feats)

        # Encode test images once
        test_feats, test_sizes = [], []
        for photo, _, _ in samples:
            feats, size_wh, dt = encode_photo(photo)
            test_feats.append(feats)
            test_sizes.append(size_wh)
            all_encode_times.append(dt)

        # Evaluate 0-shot across all 3 prompt sets
        cpe_text_scores, cpe_text_maps = [], []
        for variant in ("cpe_paper", "cpe_extended", "compact_9"):
            norm_p, anom_p = protos[variant]
            g_scores, p_scores, maps_np = [], [], []
            for gf, _, w2, w3 in test_feats:
                gs, amap = score_winclip_text(gf, w2, w3, norm_p, anom_p, geometry, grid_shape)
                arr = amap.cpu().numpy().astype(np.float32)
                g_scores.append(gs)
                p_scores.append(float(arr.max()))
                maps_np.append(arr)
            if variant == "cpe_paper":
                cpe_text_scores = g_scores
                cpe_text_maps = maps_np
                cdir = cache_wc0 / cat
                cdir.mkdir(exist_ok=True)
                for i, (photo, defect, _) in enumerate(samples):
                    np.save(cdir / f"{defect}_{photo.stem}.npy", maps_np[i].astype(np.float16))

            def read_zs():
                for i, (_, _, mask_path) in enumerate(samples):
                    resized = np.asarray(Image.fromarray(maps_np[i]).resize(test_sizes[i], Image.Resampling.BILINEAR))
                    yield resized, load_mask_bool(mask_path, test_sizes[i])

            m = eval_maps_and_auroc(samples, read_zs, g_scores)
            m["image_auroc_peak"] = float(roc_auc_score([0 if d == "good" else 1 for _, d, _ in samples], p_scores))
            result["zero_shot"][variant]["categories"][cat] = m

        print(f"  [WinCLIP 0-shot] {cat:11s}: CPE AUROC={result['zero_shot']['cpe_paper']['categories'][cat]['image_auroc']*100:5.1f}% "
              f"PRO30={result['zero_shot']['cpe_paper']['categories'][cat]['seg_AUPRO@0.3']*100:5.1f}% | "
              f"Ext={result['zero_shot']['cpe_extended']['categories'][cat]['image_auroc']*100:5.1f}% | "
              f"C9={result['zero_shot']['compact_9']['categories'][cat]['image_auroc']*100:5.1f}%", flush=True)

        # Evaluate WinCLIP+ (1, 4, 16-shot x 3 seeds)
        for k in shots_list:
            for seed in seeds:
                start_i = seed * k
                ref_slice = train_feats[start_i:start_i + k]
                if len(ref_slice) < k:
                    ref_slice = train_feats[:k]
                bank_p = torch.cat([f[1] for f in ref_slice], dim=0)
                bank_w2 = torch.cat([f[2] for f in ref_slice], dim=0)
                bank_w3 = torch.cat([f[3] for f in ref_slice], dim=0)

                plus_scores, vis_scores = [], []
                plus_maps, vis_maps = [], []
                for i, (_, pf, w2, w3) in enumerate(test_feats):
                    sync_if_cuda(device)
                    ts = time.monotonic()
                    mv = score_winclip_visual(pf, w2, w3, bank_p, bank_w2, bank_w3, geometry, grid_shape)
                    mv_np = mv.cpu().numpy().astype(np.float32)
                    sync_if_cuda(device)
                    all_lookup_times[str(k)].append(time.monotonic() - ts)

                    mp_np = 0.5 * cpe_text_maps[i] + 0.5 * mv_np
                    plus_maps.append(mp_np)
                    vis_maps.append(mv_np)
                    vis_scores.append(float(mv_np.max()))
                    plus_scores.append(0.5 * cpe_text_scores[i] + 0.5 * float(mv_np.max()))

                if k == 4 and seed == 0:
                    cdir = cache_wc4 / cat
                    cdir.mkdir(exist_ok=True)
                    for i, (photo, defect, _) in enumerate(samples):
                        np.save(cdir / f"{defect}_{photo.stem}.npy", plus_maps[i].astype(np.float16))

                def read_plus():
                    for i, (_, _, mask_path) in enumerate(samples):
                        resized = np.asarray(Image.fromarray(plus_maps[i]).resize(test_sizes[i], Image.Resampling.BILINEAR))
                        yield resized, load_mask_bool(mask_path, test_sizes[i])

                def read_vis():
                    for i, (_, _, mask_path) in enumerate(samples):
                        resized = np.asarray(Image.fromarray(vis_maps[i]).resize(test_sizes[i], Image.Resampling.BILINEAR))
                        yield resized, load_mask_bool(mask_path, test_sizes[i])

                result["few_shot"][str(k)]["seeds"][str(seed)]["categories"][cat] = eval_maps_and_auroc(samples, read_plus, plus_scores)
                result["few_shot"][str(k)]["visual_only_seeds"][str(seed)]["categories"][cat] = eval_maps_and_auroc(samples, read_vis, vis_scores)

        print(f"  [WinCLIP+ s0]    {cat:11s}: " + " | ".join(
            f"{k}-shot {result['few_shot'][str(k)]['seeds']['0']['categories'][cat]['image_auroc']*100:5.1f}/"
            f"{result['few_shot'][str(k)]['seeds']['0']['categories'][cat]['seg_AUPRO@0.3']*100:5.1f}"
            for k in shots_list
        ), flush=True)

        del train_feats, test_feats
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate macro summaries
    keys = ("image_auroc", "seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")
    for variant in ("cpe_paper", "cpe_extended", "compact_9"):
        cats_d = result["zero_shot"][variant]["categories"]
        result["zero_shot"][variant]["macro"] = {
            **{k: float(mean(cats_d[c][k] for c in categories)) for k in keys},
            "image_auroc_peak": float(mean(cats_d[c]["image_auroc_peak"] for c in categories)),
        }

    for k in shots_list:
        ks = str(k)
        for bucket in ("seeds", "visual_only_seeds"):
            for s in seeds:
                cats_d = result["few_shot"][ks][bucket][str(s)]["categories"]
                result["few_shot"][ks][bucket][str(s)]["macro"] = {
                    m_key: float(mean(cats_d[c][m_key] for c in categories)) for m_key in keys
                }
        summary = {}
        for m_key in keys:
            vals = [result["few_shot"][ks]["seeds"][str(s)]["macro"][m_key] for s in seeds]
            vis_vals = [result["few_shot"][ks]["visual_only_seeds"][str(s)]["macro"][m_key] for s in seeds]
            summary[m_key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
            summary[f"visual_only_{m_key}"] = {"mean": float(np.mean(vis_vals)), "std": float(np.std(vis_vals, ddof=0))}
        result["few_shot"][ks]["summary"] = summary

    enc_med = float(median(all_encode_times))
    result["timing"] = {
        "encode_median_seconds": enc_med,
        "encode_p95_seconds": float(np.percentile(all_encode_times, 95)),
        "total_per_image_seconds": {
            "0": enc_med,
            **{str(k): enc_med + float(median(all_lookup_times[str(k)])) for k in shots_list},
        },
    }
    result["total_seconds"] = time.monotonic() - t0
    save_json(output / "part2_winclip_shots.json", result)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("PART 2 finished.", flush=True)
    return result


# =============================================================================
# PART 3: Self-attention vs defect localization maps (DINOv2 vs OpenCLIP)
# =============================================================================
@torch.inference_mode()
def extract_clip_cls_attn(model, img_batch: torch.Tensor):
    visual = model.visual
    x = visual._embeds(img_batch)
    batch_first = getattr(visual.transformer, "batch_first", True)
    if not batch_first:
        x = x.permute(1, 0, 2)
    for blk in visual.transformer.resblocks[:-1]:
        x = blk(x)
    blk = visual.transformer.resblocks[-1]
    x_norm = blk.ln_1(x)
    _, attn_w = blk.attn(x_norm, x_norm, x_norm, need_weights=True, average_attn_weights=True)
    cls_to_patch = attn_w[0, 0, 1:]
    return cls_to_patch.float().cpu().numpy().reshape(visual.grid_size)


@torch.inference_mode()
def run_part3_attention(dataset: Path, output: Path, categories, device: torch.device):
    import open_clip
    from torchvision.transforms.functional import InterpolationMode, resize

    print("=== PART 3: DINOv2 vs OpenCLIP self-attention and localization comparison ===", flush=True)
    t0 = time.monotonic()
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(device)
    tfm_dino = dino_transform(672)

    clip_model, _, clip_tfm = open_clip.create_model_and_transforms(
        "ViT-B-16-plus-240", pretrained="laion400m_e31", device=device
    )
    clip_model.eval()
    ch, cw = clip_model.visual.image_size

    panels_dir = output / "panels_attention"
    panels_dir.mkdir(parents=True, exist_ok=True)
    dino_cache = output / "cache_maps" / "dinov2_1shot_672"
    wc4_cache = output / "cache_maps" / "winclip_4shot_seed0"
    wc0_cache = output / "cache_maps" / "winclip_0shot_cpe"

    per_cat = {}
    selected_examples = []

    for cat in categories:
        samples = list_mvtec_test(dataset, cat)
        dino_attns, clip_attns, sizes = [], [], []
        dino_hits, clip_hits = [], []
        dino_ratio, clip_ratio = [], []

        for photo, defect, mask_path in samples:
            with Image.open(photo) as im:
                rgb = im.convert("RGB")
                size_wh = rgb.size
            dtensor, dgrid = prepare_dino_tensor(rgb, tfm_dino)
            _, d_attn_1d = dino_features_and_attn(dino, dtensor, device, need_attn=True)
            d_attn = d_attn_1d.reshape(dgrid).astype(np.float32)

            cbatch = clip_tfm(resize(rgb, [ch, cw], InterpolationMode.BICUBIC)).unsqueeze(0).to(device)
            c_attn = extract_clip_cls_attn(clip_model, cbatch).astype(np.float32)
            assert np.isfinite(d_attn).all() and np.isfinite(c_attn).all()

            dino_attns.append(d_attn)
            clip_attns.append(c_attn)
            sizes.append(size_wh)

            if mask_path is not None:
                gt = load_mask_bool(mask_path, size_wh)
                d_up = cv2.resize(d_attn, size_wh, interpolation=cv2.INTER_LINEAR)
                c_up = cv2.resize(c_attn, size_wh, interpolation=cv2.INTER_LINEAR)
                dino_hits.append(bool(gt[np.unravel_index(np.argmax(d_up), d_up.shape)]))
                clip_hits.append(bool(gt[np.unravel_index(np.argmax(c_up), c_up.shape)]))
                dino_ratio.append(float(d_up[gt].mean() / max(d_up[~gt].mean(), 1e-8)))
                clip_ratio.append(float(c_up[gt].mean() / max(c_up[~gt].mean(), 1e-8)))

        def iter_dino_attn():
            for i, (_, _, mp) in enumerate(samples):
                yield cv2.resize(dino_attns[i], sizes[i], interpolation=cv2.INTER_LINEAR), load_mask_bool(mp, sizes[i])

        def iter_clip_attn():
            for i, (_, _, mp) in enumerate(samples):
                yield cv2.resize(clip_attns[i], sizes[i], interpolation=cv2.INTER_LINEAR), load_mask_bool(mp, sizes[i])

        dm = summarize_curves(curves_from_maps(iter_dino_attn), len(samples))
        cm = summarize_curves(curves_from_maps(iter_clip_attn), len(samples))
        per_cat[cat] = {
            "dinov2_attn": {
                **dm,
                "peak_in_mask_rate": float(np.mean(dino_hits)),
                "mean_defect_to_bg_ratio": float(np.mean(dino_ratio)),
            },
            "clip_attn": {
                **cm,
                "peak_in_mask_rate": float(np.mean(clip_hits)),
                "mean_defect_to_bg_ratio": float(np.mean(clip_ratio)),
            },
        }
        print(f"  [Attn] {cat:11s}: DINOv2 PxAUROC={dm['seg_AUROC']*100:5.1f}% PRO30={dm['seg_AUPRO@0.3']*100:5.1f}% "
              f"hit={np.mean(dino_hits)*100:4.1f}% | CLIP PxAUROC={cm['seg_AUROC']*100:5.1f}% "
              f"PRO30={cm['seg_AUPRO@0.3']*100:5.1f}% hit={np.mean(clip_hits)*100:4.1f}%", flush=True)

        # Render 1 representative defective example panel per category
        defective_indices = [i for i, (_, d, _) in enumerate(samples) if d != "good"]
        pick = defective_indices[len(defective_indices) // 3]
        photo, defect, mask_path = samples[pick]
        rgb_np = np.asarray(Image.open(photo).convert("RGB"))
        gt_np = load_mask_bool(mask_path, sizes[pick])
        d_attn_up = cv2.resize(dino_attns[pick], sizes[pick], interpolation=cv2.INTER_LINEAR)
        c_attn_up = cv2.resize(clip_attns[pick], sizes[pick], interpolation=cv2.INTER_LINEAR)

        d_map_p = dino_cache / cat / f"{defect}_{photo.stem}.npy"
        w_map_p = wc4_cache / cat / f"{defect}_{photo.stem}.npy"
        if not w_map_p.is_file():
            w_map_p = wc0_cache / cat / f"{defect}_{photo.stem}.npy"
        d_map = dists2map(np.load(d_map_p).astype(np.float32), sizes[pick], sigma=4.0) if d_map_p.is_file() else None
        w_map = cv2.resize(np.load(w_map_p).astype(np.float32), sizes[pick], interpolation=cv2.INTER_LINEAR) if w_map_p.is_file() else None

        fig, axes = plt.subplots(1, 6, figsize=(18, 3.2))
        titles = ["Photo + GT contour", "Ground-truth mask", "AnomalyDINO 1-shot map",
                  "DINOv2 self-attention", "WinCLIP+ 4-shot map", "OpenCLIP self-attention"]
        axes[0].imshow(rgb_np)
        axes[0].contour(gt_np.astype(float), levels=[0.5], colors="lime", linewidths=1.4)
        axes[1].imshow(gt_np, cmap="gray")
        for ax, mat, cmap in (
            (axes[2], d_map, "inferno"),
            (axes[3], d_attn_up, "viridis"),
            (axes[4], w_map, "inferno"),
            (axes[5], c_attn_up, "viridis"),
        ):
            if mat is not None:
                ax.imshow(rgb_np)
                lo, hi = np.percentile(mat, [2, 99.5])
                norm = np.clip((mat - lo) / max(hi - lo, 1e-8), 0, 1)
                ax.imshow(norm, cmap=cmap, alpha=0.62)
                ax.contour(gt_np.astype(float), levels=[0.5], colors="lime", linewidths=1.0)
            else:
                ax.text(0.5, 0.5, "n/a", ha="center", va="center")
        for ax, title in zip(axes, titles):
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        fig.suptitle(f"{cat} / {defect} ({photo.name})", fontsize=10.5, fontweight="bold")
        fig.tight_layout()
        panel_name = f"{cat}_{defect}_{photo.stem}.png"
        fig.savefig(panels_dir / panel_name, dpi=130)
        plt.close(fig)
        selected_examples.append({"category": cat, "defect": defect, "file": photo.name, "panel": panel_name})

    keys = ("seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "peak_in_mask_rate", "mean_defect_to_bg_ratio")
    result = {
        "macro": {
            "dinov2_attn": {k: float(mean(per_cat[c]["dinov2_attn"][k] for c in categories)) for k in keys},
            "clip_attn": {k: float(mean(per_cat[c]["clip_attn"][k] for c in categories)) for k in keys},
        },
        "categories": per_cat,
        "panels": selected_examples,
        "total_seconds": time.monotonic() - t0,
    }
    save_json(output / "part3_attention.json", result)
    del dino, clip_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("PART 3 finished.", flush=True)
    return result


# =============================================================================
# PART 4: SAM ViT-B defect localization refinement (zero GT leakage)
# =============================================================================
def ensure_sam_checkpoint(ckpt_path: Path) -> Path:
    if ckpt_path.is_file() and ckpt_path.stat().st_size > 300_000_000:
        return ckpt_path
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading SAM ViT-B checkpoint to {ckpt_path}...", flush=True)
    urllib.request.urlretrieve(SAM_VIT_B_URL, ckpt_path)
    return ckpt_path


def build_hotspot_prompts(amap: np.ndarray):
    """Derive positive peak point, hotspot bounding box, and 2 negative points from amap alone."""
    h, w = amap.shape
    py, px = np.unravel_index(np.argmax(amap), amap.shape)
    peak = float(amap[py, px])
    med = float(np.median(amap))
    thresh = max(med + 0.5 * (peak - med), float(np.percentile(amap, 95)))
    binary = amap >= thresh
    labeled, _ = cc_label(binary)
    comp_id = labeled[py, px]
    ys, xs = np.where(labeled == comp_id) if comp_id > 0 else (np.array([py]), np.array([px]))
    pad_x = max(8, int(0.1 * (xs.max() - xs.min() + 1)))
    pad_y = max(8, int(0.1 * (ys.max() - ys.min() + 1)))
    box = np.array([
        max(0, int(xs.min()) - pad_x),
        max(0, int(ys.min()) - pad_y),
        min(w - 1, int(xs.max()) + pad_x),
        min(h - 1, int(ys.max()) + pad_y),
    ], dtype=np.float32)

    # Pick 2 well-separated low-scoring background points
    flat_order = np.argsort(amap.reshape(-1))
    neg_pts = []
    for idx in flat_order[::max(1, len(flat_order) // 500)]:
        ny, nx = divmod(int(idx), w)
        if not (box[0] <= nx <= box[2] and box[1] <= ny <= box[3]):
            if all((nx - ox) ** 2 + (ny - oy) ** 2 > (0.15 * min(h, w)) ** 2 for ox, oy in neg_pts):
                neg_pts.append((nx, ny))
                if len(neg_pts) == 2:
                    break
    pts = np.array([(px, py)] + neg_pts, dtype=np.float32)
    lbls = np.array([1] + [0] * len(neg_pts), dtype=np.int32)
    return pts, lbls, box


@torch.inference_mode()
def sam_prompt_refine(predictor, amap: np.ndarray, device: torch.device):
    """Mode A: Prompt SAM with anomaly hotspot; return (prompt_modulate, prompt_fill) maps."""
    pts, lbls, box = build_hotspot_prompts(amap)
    masks, _, low_res = predictor.predict(
        point_coords=pts, point_labels=lbls, box=box[None, :], multimask_output=True
    )
    # Choose the SAM candidate mask with highest mean anomaly contrast (zero GT used!)
    best_idx, best_contrast = 0, -1e9
    for i in range(masks.shape[0]):
        m = masks[i]
        area_frac = float(m.mean())
        if area_frac < 1e-4 or area_frac > 0.6:
            continue
        contrast = float(amap[m].mean() - amap[~m].mean())
        if contrast > best_contrast:
            best_contrast = contrast
            best_idx = i

    lr = torch.tensor(low_res[best_idx:best_idx + 1, None], device=device, dtype=torch.float32)
    prob = torch.sigmoid(predictor.model.postprocess_masks(
        lr, predictor.input_size, predictor.original_size
    )[0, 0]).cpu().numpy().astype(np.float32)

    peak_val = float(np.percentile(amap, 99.5))
    modulate = (amap * (0.5 + 0.5 * prob)).astype(np.float32)
    fill = (0.5 * amap + 0.5 * (peak_val * prob)).astype(np.float32)
    return modulate, fill


@torch.inference_mode()
def sam_grid_regions(predictor, size_wh: tuple[int, int], device: torch.device, grid_n: int = 10):
    """Extract deduplicated SAM candidate region masks from the ALREADY-computed image embedding."""
    w, h = size_wh
    xs = np.linspace(w / (2 * grid_n), w - w / (2 * grid_n), grid_n)
    ys = np.linspace(h / (2 * grid_n), h - h / (2 * grid_n), grid_n)
    gx, gy = np.meshgrid(xs, ys)
    pts_np = np.stack([gx.ravel(), gy.ravel()], axis=-1).astype(np.float32)
    pts_t = torch.as_tensor(predictor.transform.apply_coords(pts_np, (h, w)), device=device)[:, None, :]
    lbl_t = torch.ones((pts_t.shape[0], 1), dtype=torch.int, device=device)

    masks_out = []
    for s0 in range(0, pts_t.shape[0], 16):
        p_chunk = pts_t[s0:s0 + 16]
        l_chunk = lbl_t[s0:s0 + 16]
        sparse_emb, dense_emb = predictor.model.prompt_encoder(points=(p_chunk, l_chunk), boxes=None, masks=None)
        low_res, iou_preds = predictor.model.mask_decoder(
            image_embeddings=predictor.features,
            image_pe=predictor.model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
            multimask_output=True,
        )
        # Keep the best-IoU mask per point above quality threshold; work at 256x256 then upsample
        best_k = iou_preds.argmax(dim=1)
        best_iou = iou_preds[torch.arange(len(best_k), device=device), best_k]
        keep = best_iou >= 0.72
        if not keep.any():
            continue
        selected = low_res[torch.arange(len(best_k), device=device)[keep], best_k[keep]]
        # Downsample check at 64x64 for fast deduplication
        bin64 = (F.interpolate(selected[:, None], size=(64, 64), mode="bilinear", align_corners=False)[:, 0] > 0).cpu().numpy()
        for j, m64 in enumerate(bin64):
            area = float(m64.mean())
            if area < 0.0005 or area > 0.45:
                continue
            dup = False
            for prev_m64, _ in masks_out:
                inter = np.logical_and(m64, prev_m64).sum()
                union = np.logical_or(m64, prev_m64).sum()
                if union > 0 and inter / union > 0.85:
                    dup = True
                    break
            if not dup:
                masks_out.append((m64, float(best_iou[keep][j].item())))
    return [m64 for m64, _ in masks_out]


def sam_region_rerank(amap: np.ndarray, masks_64: list[np.ndarray]):
    """Mode B: Score each SAM mask by its mean raw anomaly score and project onto the grid."""
    h, w = amap.shape
    if not masks_64:
        return amap.copy(), amap.copy()
    amap64 = cv2.resize(amap, (64, 64), interpolation=cv2.INTER_AREA)
    region64 = np.full((64, 64), -1.0, dtype=np.float32)
    for m64 in masks_64:
        score = float(amap64[m64].mean())
        region64[m64] = np.maximum(region64[m64], score)
    uncovered = region64 < 0
    region64[uncovered] = amap64[uncovered]
    region_full = cv2.resize(region64, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    blend = (0.5 * amap + 0.5 * region_full).astype(np.float32)
    return blend, region_full


@torch.inference_mode()
def run_part4_sam(dataset: Path, output: Path, categories, device: torch.device, ckpt_path: Path):
    from segment_anything import SamPredictor, sam_model_registry

    print("=== PART 4: SAM ViT-B defect localization refinement ===", flush=True)
    t0 = time.monotonic()
    ensure_sam_checkpoint(ckpt_path)
    sam = sam_model_registry["vit_b"](checkpoint=str(ckpt_path)).to(device)
    sam.eval()
    predictor = SamPredictor(sam)
    model_setup_s = time.monotonic() - t0

    sources = {
        "anomalydino_1shot_672": (output / "cache_maps" / "dinov2_1shot_672", 4.0),
        "winclip_4shot_seed0": (output / "cache_maps" / "winclip_4shot_seed0", 0.0),
    }
    available_sources = {k: v for k, v in sources.items() if v[0].is_dir() and any(v[0].rglob("*.npy"))}
    assert available_sources, "Part 4 requires cached anomaly maps from Part 1 or Part 2."

    modes = ("raw", "prompt_modulate", "prompt_fill", "region_blend", "region_only")
    panels_dir = output / "panels_sam"
    panels_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "sam_model": "vit_b",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "model_setup_seconds": model_setup_s,
        "sources": {s: {"categories": {}, "macro": {}} for s in available_sources},
        "timing": {},
        "panels": [],
    }

    enc_times, prompt_times, region_times = [], [], []

    for cat in categories:
        samples = list_mvtec_test(dataset, cat)
        # Store per-source, per-mode maps at 256x256 float16? No, stream directly per category!
        # Wait: 167 images x 1024x1024 x 4 bytes is ~700 MB per mode — keep maps at 256x256?
        # Better: compute SAM maps into a temp dir on disk per category (zero RAM spike!) then stream eval!
        tmp_dir = output / "_tmp_sam" / cat
        tmp_dir.mkdir(parents=True, exist_ok=True)
        sizes = []

        defective_indices = [i for i, (_, d, _) in enumerate(samples) if d != "good"]
        pick = defective_indices[len(defective_indices) // 3]

        for idx, (photo, defect, mask_path) in enumerate(samples):
            rgb = np.asarray(Image.open(photo).convert("RGB"))
            size_wh = (rgb.shape[1], rgb.shape[0])
            sizes.append(size_wh)

            sync_if_cuda(device)
            ts = time.monotonic()
            predictor.set_image(rgb)
            sync_if_cuda(device)
            enc_times.append(time.monotonic() - ts)

            sync_if_cuda(device)
            tr = time.monotonic()
            masks_64 = sam_grid_regions(predictor, size_wh, device, grid_n=10)
            sync_if_cuda(device)
            region_times.append(time.monotonic() - tr)

            for src_name, (src_dir, sigma) in available_sources.items():
                raw_patch = np.load(src_dir / cat / f"{defect}_{photo.stem}.npy").astype(np.float32)
                amap = dists2map(raw_patch, size_wh, sigma=sigma)

                sync_if_cuda(device)
                tp = time.monotonic()
                p_mod, p_fill = sam_prompt_refine(predictor, amap, device)
                sync_if_cuda(device)
                prompt_times.append(time.monotonic() - tp)

                r_blend, r_only = sam_region_rerank(amap, masks_64)
                np.savez(
                    tmp_dir / f"{src_name}_{idx:04d}.npz",
                    raw=amap.astype(np.float16),
                    prompt_modulate=p_mod.astype(np.float16),
                    prompt_fill=p_fill.astype(np.float16),
                    region_blend=r_blend.astype(np.float16),
                    region_only=r_only.astype(np.float16),
                )

                if idx == pick:
                    gt = load_mask_bool(mask_path, size_wh)
                    fig, axes = plt.subplots(1, 5, figsize=(16, 3.3))
                    for ax, (title, mat) in zip(axes, [
                        ("Photo + GT", None),
                        ("Raw anomaly map", amap),
                        ("SAM prompt modulate", p_mod),
                        ("SAM prompt fill", p_fill),
                        ("SAM region blend", r_blend),
                    ]):
                        ax.imshow(rgb)
                        if mat is not None:
                            lo, hi = np.percentile(mat, [2, 99.5])
                            norm = np.clip((mat - lo) / max(hi - lo, 1e-8), 0, 1)
                            ax.imshow(norm, cmap="inferno", alpha=0.62)
                        ax.contour(gt.astype(float), levels=[0.5], colors="lime", linewidths=1.2)
                        ax.set_title(title, fontsize=9)
                        ax.axis("off")
                    fig.suptitle(f"SAM ViT-B on {src_name}: {cat} / {defect} ({photo.name})", fontsize=10, fontweight="bold")
                    fig.tight_layout()
                    pname = f"sam_{src_name}_{cat}_{defect}_{photo.stem}.png"
                    fig.savefig(panels_dir / pname, dpi=130)
                    plt.close(fig)
                    result["panels"].append({"source": src_name, "category": cat, "defect": defect, "panel": pname})

        for src_name in available_sources:
            cat_res = {}
            for mode in modes:
                def iter_mode(sn=src_name, md=mode):
                    for i, (_, _, mp) in enumerate(samples):
                        with np.load(tmp_dir / f"{sn}_{i:04d}.npz") as z:
                            arr = z[md].astype(np.float32)
                        yield arr, load_mask_bool(mp, sizes[i])
                cat_res[mode] = summarize_curves(curves_from_maps(iter_mode), len(samples))
            result["sources"][src_name]["categories"][cat] = cat_res
            print(f"  [SAM {src_name:21s}] {cat:11s}: PRO30 raw={cat_res['raw']['seg_AUPRO@0.3']*100:5.1f} "
                  f"pMod={cat_res['prompt_modulate']['seg_AUPRO@0.3']*100:5.1f} "
                  f"pFill={cat_res['prompt_fill']['seg_AUPRO@0.3']*100:5.1f} "
                  f"rBld={cat_res['region_blend']['seg_AUPRO@0.3']*100:5.1f} | "
                  f"F1 raw={cat_res['raw']['seg_F1']*100:4.1f} pMod={cat_res['prompt_modulate']['seg_F1']*100:4.1f} "
                  f"rBld={cat_res['region_blend']['seg_F1']*100:4.1f}", flush=True)

        # Clean category temp files immediately to keep disk usage tiny
        for f in tmp_dir.glob("*.npz"):
            f.unlink()
        tmp_dir.rmdir()

    if (output / "_tmp_sam").is_dir():
        try:
            (output / "_tmp_sam").rmdir()
        except OSError:
            pass

    keys = ("seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")
    for src_name in available_sources:
        result["sources"][src_name]["macro"] = {
            mode: {k: float(mean(result["sources"][src_name]["categories"][c][mode][k] for c in categories)) for k in keys}
            for mode in modes
        }

    result["timing"] = {
        "sam_encode_median_seconds": float(median(enc_times)),
        "sam_prompt_decode_median_seconds": float(median(prompt_times)),
        "sam_grid_region_median_seconds": float(median(region_times)),
    }
    result["total_seconds"] = time.monotonic() - t0
    save_json(output / "part4_sam.json", result)
    del sam, predictor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("PART 4 finished.", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to extracted MVTec AD root (with bottle/, screw/, ...)")
    parser.add_argument("output", type=Path, help="Output directory")
    parser.add_argument("--parts", nargs="+", type=int, default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    parser.add_argument("--categories", nargs="+", default=list(MVTEC_CATEGORIES))
    parser.add_argument("--resolutions", nargs="+", type=int, default=[448, 672])
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--sam-checkpoint", type=Path, default=Path("/tmp/sam_vit_b_01ec64.pth"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"Running MVTec AD study parts={args.parts} on device={device} ({len(args.categories)} categories)", flush=True)

    if 1 in args.parts:
        run_part1_dinov2(args.dataset, args.output, args.categories, device, resolutions=tuple(args.resolutions))
    if 2 in args.parts:
        run_part2_winclip(args.dataset, args.output, args.categories, device,
                          shots_list=tuple(args.shots), seeds=tuple(args.seeds))
    if 3 in args.parts:
        run_part3_attention(args.dataset, args.output, args.categories, device)
    if 4 in args.parts:
        run_part4_sam(args.dataset, args.output, args.categories, device, ckpt_path=args.sam_checkpoint)
    print("ALL REQUESTED PARTS FINISHED.", flush=True)


if __name__ == "__main__":
    main()
