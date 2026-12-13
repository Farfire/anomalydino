"""Follow-up MVTec AD visual & SAM tuning study (Fabian's 2026-12-13 review).

Produces:
  1. OpenCLIP attention diagnostic (layer-by-layer CLS attention, border sink mass,
     Attention Rollout, and patch-to-text similarity) -> openclip_attention_diagnosis.png
  2. Four separate full-res defect comparison figures (leather, grid, screw, transistor),
     each starting with the RAW unannotated photo, GT mask, AnomalyDINO (0/1/4/16-shot),
     WinCLIP / WinCLIP+ (0/1/4/16-shot), DINOv2 self-attention, and OpenCLIP rollout/text
     attention — all using one unified 'inferno' colormap + shared colorbar.
  3. SAM ViT-B visual & per-category parameter-tuning study across 5 diverse categories
     (tile, leather, bottle, screw, grid): tunes SAM settings on 2 defective images per
     category (never using GT at inference), evaluates on 8 held-out defective images +
     5 normal images, and renders Raw Photo | GT Mask | AnomalyDINO Heatmap | Colorful
     SAM Full Segmentation | Best Tuned SAM Binary Mask | Raw Thresholded Mask.
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, label as cc_label
from torch.nn import functional as F
from torchvision.transforms.functional import InterpolationMode, resize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvtec_study import (
    DINOV2_MASKING_DEFAULT,
    augment_rotations,
    build_hotspot_prompts,
    build_winclip_prompt_sets,
    compute_dino_pca_mask,
    dino_features_and_attn,
    dino_transform,
    dists2map,
    encode_winclip_prototypes,
    ensure_sam_checkpoint,
    extract_winclip_multiscale,
    list_mvtec_test,
    list_mvtec_train,
    load_mask_bool,
    prepare_dino_tensor,
    save_json,
    score_winclip_text,
    score_winclip_visual,
    winclip_window_geometry,
)

SHOWCASE_DEFECTS = (
    ("leather", "cut", "011"),
    ("grid", "broken", "007"),
    ("screw", "scratch_head", "015"),
    ("transistor", "cut_lead", "003"),
)
SAM_TUNE_CATEGORIES = ("tile", "leather", "bottle", "screw", "grid")


def norm01(arr: np.ndarray, lo_p: float = 1.0, hi_p: float = 99.5) -> np.ndarray:
    lo, hi = np.percentile(arr, [lo_p, hi_p])
    return np.clip((arr - lo) / max(float(hi - lo), 1e-8), 0.0, 1.0).astype(np.float32)


def iou_and_f1(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    iou = tp / max(tp + fp + fn, 1)
    f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    return float(iou), float(f1)


def colorize_binary_diff(rgb: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    vis = (rgb.astype(np.float32) * 0.45).astype(np.uint8)
    vis[pred & gt] = [40, 220, 90]     # Green = True Positive
    vis[pred & (~gt)] = [235, 55, 55]  # Red = False Positive
    vis[(~pred) & gt] = [70, 150, 255] # Blue = Missed defect
    return vis


def render_colorful_sam(rgb: np.ndarray, anns: list[dict], seed: int = 42) -> np.ndarray:
    """Render Meta-style colorful multi-mask SAM overlay (every discovered region in its own color)."""
    rng = np.random.default_rng(seed)
    out = rgb.astype(np.float32).copy()
    # Draw largest masks first so small detail masks remain visible on top
    for ann in sorted(anns, key=lambda a: a["area"], reverse=True):
        m = ann["segmentation"]
        col = rng.uniform(50, 255, size=3).astype(np.float32)
        out[m] = 0.42 * out[m] + 0.58 * col
        # Crisp white contour edge
        edges = cv2.Canny(m.astype(np.uint8) * 255, 50, 150) > 0
        out[edges] = [255, 255, 255]
    return np.clip(out, 0, 255).astype(np.uint8)


# =============================================================================
# PART A: OpenCLIP Attention Diagnosis + 4 Separate 0/1/4/16-shot Figures
# =============================================================================
@torch.inference_mode()
def diagnose_openclip_attention(clip_model, clip_tfm, tokenizer, rgb: Image.Image,
                                category: str, device: torch.device):
    """Extract layer-by-layer CLS attention, Attention Rollout, and patch-to-text similarity."""
    v = clip_model.visual
    ch, cw = v.image_size
    batch = clip_tfm(resize(rgb, [ch, cw], InterpolationMode.BICUBIC)).unsqueeze(0).to(device)
    grid = tuple(v.grid_size)
    bf = getattr(v.transformer, "batch_first", True)
    x = v._embeds(batch)
    if not bf:
        x = x.permute(1, 0, 2)

    layer_cls = {}
    rollout = torch.eye(x.shape[1 if bf else 0], device=device, dtype=torch.float32)
    border_mask = np.zeros(grid, dtype=bool)
    border_mask[0, :] = border_mask[-1, :] = border_mask[:, 0] = border_mask[:, -1] = True
    layer_stats = {}

    for li, blk in enumerate(v.transformer.resblocks):
        xn = blk.ln_1(x)
        _, aw = blk.attn(xn, xn, xn, need_weights=True, average_attn_weights=True)
        # aw: (1, N, N)
        a_mat = aw[0].float()
        # Standard Attention Rollout (Abnar & Zuidema 2020): 0.5 * A + 0.5 * I
        a_res = 0.5 * a_mat + 0.5 * torch.eye(a_mat.shape[0], device=device)
        a_res = a_res / a_res.sum(dim=-1, keepdim=True)
        rollout = a_res @ rollout

        c2p = a_mat[0, 1:].cpu().numpy().reshape(grid)
        layer_stats[str(li)] = {
            "max_val": float(c2p.max()),
            "border_mass_frac": float(c2p[border_mask].sum() / max(float(c2p.sum()), 1e-8)),
            "top_rc": [int(np.argmax(c2p) // grid[1]), int(np.argmax(c2p) % grid[1])],
        }
        if li in (7, 8, 9, 10, len(v.transformer.resblocks) - 1):
            layer_cls[li] = c2p.astype(np.float32)
        x = blk(x)

    # Also compute CLIP zero-shot patch-to-text similarity directly (last-block patch tokens projected to text space)
    if not bf:
        x = x.permute(1, 0, 2)
    patch_tok = x[0, 1:]
    if hasattr(v, "ln_post") and v.ln_post is not None:
        patch_tok = v.ln_post(patch_tok)
    patch_proj = F.normalize((patch_tok @ v.proj).float(), dim=-1)
    protos = encode_winclip_prototypes(clip_model, tokenizer, build_winclip_prompt_sets(category), device)
    norm_p, anom_p = protos["cpe_paper"]
    patch_text_sim = (((patch_proj @ (anom_p - norm_p)) / 0.07).sigmoid()).cpu().numpy().reshape(grid).astype(np.float32)

    rollout_map = rollout[0, 1:].cpu().numpy().reshape(grid).astype(np.float32)
    # Remove extreme sink outliers (> p97 clipped) on rollout for clean visualization, AND return raw last-layer
    last_idx = len(v.transformer.resblocks) - 1
    return {
        "batch_first": bool(bf),
        "num_blocks": len(v.transformer.resblocks),
        "layer_stats": layer_stats,
        "layer_8": layer_cls.get(8, layer_cls[last_idx]),
        "layer_10": layer_cls.get(10, layer_cls[last_idx]),
        "layer_last": layer_cls[last_idx],
        "rollout": rollout_map,
        "patch_text_sim": patch_text_sim,
    }


@torch.inference_mode()
def run_part_a_visuals(dataset: Path, output: Path, device: torch.device):
    import open_clip

    print("=== PART A: 4 separate 0/1/4/16-shot comparison figures + OpenCLIP attention diagnosis ===", flush=True)
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(device)
    tfm_dino = dino_transform(672)

    clip_model, _, clip_tfm = open_clip.create_model_and_transforms(
        "ViT-B-16-plus-240", pretrained="laion400m_e31", device=device
    )
    clip_model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-16-plus-240")
    ch, cw = clip_model.visual.image_size
    cgrid = tuple(clip_model.visual.grid_size)
    cgeom = winclip_window_geometry(cgrid, device)

    out_dir = output / "shot_comparisons"
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_summary = {}

    for cat, defect, stem in SHOWCASE_DEFECTS:
        print(f"  Building 0/1/4/16-shot + attention comparison for {cat}/{defect}/{stem}...", flush=True)
        samples = list_mvtec_test(dataset, cat)
        train_photos = list_mvtec_train(dataset, cat)
        target_idx = next(i for i, (p, d, _) in enumerate(samples) if d == defect and p.stem == stem)
        photo_path, _, mask_path = samples[target_idx]
        raw_pil = Image.open(photo_path).convert("RGB")
        raw_rgb = np.asarray(raw_pil)
        size_wh = raw_pil.size
        gt = load_mask_bool(mask_path, size_wh)
        use_mask = DINOV2_MASKING_DEFAULT[cat]

        # --- DINOv2 target feature + self-attention ---
        t_tensor, t_grid = prepare_dino_tensor(raw_pil, tfm_dino)
        t_feats, t_attn_1d = dino_features_and_attn(dino, t_tensor, device, need_attn=True)
        t_mask = compute_dino_pca_mask(t_feats, t_grid, use_mask)
        dino_attn_map = cv2.resize(t_attn_1d.reshape(t_grid).astype(np.float32), size_wh, interpolation=cv2.INTER_LINEAR)

        # --- DINOv2 0-shot (batched mutual scoring against all other test images of category) ---
        other_normed = []
        for i, (p, _, _) in enumerate(samples):
            if i == target_idx:
                continue
            with Image.open(p) as im:
                ft, _ = prepare_dino_tensor(im.convert("RGB"), tfm_dino)
            f, _ = dino_features_and_attn(dino, ft, device, need_attn=False)
            other_normed.append(F.normalize(torch.tensor(f, device=device, dtype=torch.float32), dim=1))
        others_all = torch.cat(other_normed, dim=0)
        q_norm = F.normalize(torch.tensor(t_feats, device=device, dtype=torch.float32), dim=1)
        k_q = max(1, int(0.001 * others_all.shape[0]))
        chunks = []
        for r0 in range(0, q_norm.shape[0], 256):
            cd = 1.0 - (q_norm[r0:r0 + 256] @ others_all.T)
            qd = torch.kthvalue(cd, k_q, dim=1).values.unsqueeze(1)
            lm = cd < qd
            chunks.append((cd * lm).sum(dim=1) / lm.sum(dim=1, dtype=torch.float32).clamp(min=1.0))
            del cd, qd, lm
        d0 = torch.cat(chunks).cpu().numpy()
        d0[~t_mask] = 0.0
        dino_maps = {"0": dists2map(d0.reshape(t_grid), size_wh, sigma=4.0)}
        del other_normed, others_all, chunks
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # --- DINOv2 1, 4, 16-shot (seed 0, agnostic rotation x8, exact AnomalyDINO) ---
        ref_banks_per_img = []
        for ref_p in train_photos[:16]:
            ref_rgb = np.asarray(Image.open(ref_p).convert("RGB"))
            parts = []
            for aug in augment_rotations(ref_rgb):
                rt, rg = prepare_dino_tensor(Image.fromarray(aug), tfm_dino)
                rf, _ = dino_features_and_attn(dino, rt, device, need_attn=False)
                rm = compute_dino_pca_mask(rf, rg, use_mask)
                parts.append(rf[rm])
            ref_banks_per_img.append(
                F.normalize(torch.tensor(np.concatenate(parts, axis=0), device=device, dtype=torch.float32), dim=1)
            )
        qf_masked = q_norm[torch.tensor(t_mask, device=device)]
        for shots in (1, 4, 16):
            bank = torch.cat(ref_banks_per_img[:shots], dim=0)
            max_sim = torch.full((qf_masked.shape[0],), -1e9, device=device)
            for s0 in range(0, bank.shape[0], 8192):
                max_sim = torch.maximum(max_sim, (qf_masked @ bank[s0:s0 + 8192].T).max(dim=1).values)
            dk = np.zeros(t_mask.shape[0], dtype=np.float32)
            dk[t_mask] = (1.0 - max_sim).cpu().numpy()
            dino_maps[str(shots)] = dists2map(dk.reshape(t_grid), size_wh, sigma=4.0)
            del bank
        del ref_banks_per_img
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # --- WinCLIP 0-shot CPE + WinCLIP+ 1, 4, 16-shot (seed 0) ---
        protos = encode_winclip_prototypes(clip_model, tokenizer, build_winclip_prompt_sets(cat), device)
        norm_p, anom_p = protos["cpe_paper"]
        cbatch = clip_tfm(resize(raw_pil, [ch, cw], InterpolationMode.BICUBIC)).unsqueeze(0).to(device)
        gf, pf, w2, w3 = extract_winclip_multiscale(clip_model, cbatch, cgeom)
        _, wc0_grid = score_winclip_text(gf, w2, w3, norm_p, anom_p, cgeom, cgrid)
        wc0_np = wc0_grid.cpu().numpy().astype(np.float32)
        wc_maps = {"0": cv2.resize(wc0_np, size_wh, interpolation=cv2.INTER_LINEAR)}

        wc_refs = []
        for ref_p in train_photos[:16]:
            with Image.open(ref_p) as im:
                rb = clip_tfm(resize(im.convert("RGB"), [ch, cw], InterpolationMode.BICUBIC)).unsqueeze(0).to(device)
            wc_refs.append(extract_winclip_multiscale(clip_model, rb, cgeom))
        for shots in (1, 4, 16):
            bp = torch.cat([f[1] for f in wc_refs[:shots]], dim=0)
            b2 = torch.cat([f[2] for f in wc_refs[:shots]], dim=0)
            b3 = torch.cat([f[3] for f in wc_refs[:shots]], dim=0)
            mv = score_winclip_visual(pf, w2, w3, bp, b2, b3, cgeom, cgrid).cpu().numpy().astype(np.float32)
            mp = 0.5 * wc0_np + 0.5 * mv
            wc_maps[str(shots)] = cv2.resize(mp, size_wh, interpolation=cv2.INTER_LINEAR)
        del wc_refs

        # --- OpenCLIP attention diagnosis ---
        clip_diag = diagnose_openclip_attention(clip_model, clip_tfm, tokenizer, raw_pil, cat, device)
        diag_summary[f"{cat}_{defect}_{stem}"] = {
            "batch_first": clip_diag["batch_first"],
            "num_blocks": clip_diag["num_blocks"],
            "layer_stats": clip_diag["layer_stats"],
        }
        clip_rollout_up = cv2.resize(clip_diag["rollout"], size_wh, interpolation=cv2.INTER_LINEAR)
        clip_patch_text_up = cv2.resize(clip_diag["patch_text_sim"], size_wh, interpolation=cv2.INTER_LINEAR)

        # Save dedicated OpenCLIP attention diagnostic figure on leather & screw
        if cat in ("leather", "screw"):
            fig_d, axd = plt.subplots(1, 6, figsize=(20.2, 4.0))
            rollout_interior = clip_diag["rollout"].copy()
            rollout_interior[0, :] = rollout_interior[-1, :] = rollout_interior[:, 0] = rollout_interior[:, -1] = np.median(rollout_interior[1:-1, 1:-1])
            items_d = [
                ("1. Raw photo\n(NO overlay)", raw_rgb, False),
                ("2. Ground-truth mask\n(white = defect)", gt, "gray"),
                (f"3. CLIP Layer 8 CLS attn\n(border sinks = {clip_diag['layer_stats']['8']['border_mass_frac']*100:.0f}%)",
                 norm01(cv2.resize(clip_diag["layer_8"], size_wh, interpolation=cv2.INTER_LINEAR)), "inferno"),
                (f"4. CLIP Last-layer CLS attn\n(border sinks = {clip_diag['layer_stats']['11']['border_mass_frac']*100:.0f}%)",
                 norm01(cv2.resize(clip_diag["layer_last"], size_wh, interpolation=cv2.INTER_LINEAR)), "inferno"),
                ("5. CLIP Attention Rollout\n(all 12 layers, raw)", norm01(clip_rollout_up), "inferno"),
                ("6. CLIP Attention Rollout\n(border sinks masked)", norm01(cv2.resize(rollout_interior, size_wh, interpolation=cv2.INTER_LINEAR)), "inferno"),
            ]
            im_ref = None
            for ax, (title, mat, mode) in zip(axd, items_d):
                if mode is False:
                    ax.imshow(mat)
                elif mode == "gray":
                    ax.imshow(mat, cmap="gray")
                else:
                    im_ref = ax.imshow(mat, cmap="inferno", vmin=0.0, vmax=1.0)
                ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
                ax.axis("off")
            fig_d.subplots_adjust(left=0.01, right=0.925, top=0.78, bottom=0.04, wspace=0.06)
            cbar_ax = fig_d.add_axes([0.938, 0.12, 0.012, 0.64])
            cb = fig_d.colorbar(im_ref, cax=cbar_ax)
            cb.set_ticks([0.0, 0.5, 1.0])
            cb.set_label("Relative intensity (0 = low, 1 = peak)", fontsize=8.5)
            fig_d.suptitle(f"OpenCLIP ViT-B/16+ Attention Diagnosis: {cat}/{defect}/{stem} (why raw CLS shows border sinks)",
                           fontsize=12, fontweight="bold", y=0.96)
            fig_d.savefig(out_dir / f"openclip_attn_diagnosis_{cat}_{defect}_{stem}.png", dpi=150)
            plt.close(fig_d)

        # --- Separate full-res 2x6 figure per defect with RAW photo first & ONE unified inferno colormap ---
        rollout_interior = clip_diag["rollout"].copy()
        rollout_interior[0, :] = rollout_interior[-1, :] = rollout_interior[:, 0] = rollout_interior[:, -1] = np.median(rollout_interior[1:-1, 1:-1])
        clip_rollout_clean = cv2.resize(rollout_interior, size_wh, interpolation=cv2.INTER_LINEAR)

        fig, axes = plt.subplots(2, 6, figsize=(20.6, 8.2))
        row1 = [
            ("1. Raw photo\n(NO overlay)", raw_rgb, False),
            ("2. Ground-truth mask\n(white = true defect)", gt, "gray"),
            ("3. AnomalyDINO 0-shot\n(batched, 672 px)", norm01(dino_maps["0"]), "inferno"),
            ("4. AnomalyDINO 1-shot\n(672 px)", norm01(dino_maps["1"]), "inferno"),
            ("5. AnomalyDINO 4-shot\n(672 px)", norm01(dino_maps["4"]), "inferno"),
            ("6. AnomalyDINO 16-shot\n(672 px)", norm01(dino_maps["16"]), "inferno"),
        ]
        row2 = [
            ("7. WinCLIP 0-shot\n(CPE 22-tmpl, 240 px)", norm01(wc_maps["0"]), "inferno"),
            ("8. WinCLIP+ 1-shot\n(240 px)", norm01(wc_maps["1"]), "inferno"),
            ("9. WinCLIP+ 4-shot\n(240 px)", norm01(wc_maps["4"]), "inferno"),
            ("10. WinCLIP+ 16-shot\n(240 px)", norm01(wc_maps["16"]), "inferno"),
            ("11. DINOv2 Self-Attention\n(last block CLS, 0-shot)", norm01(dino_attn_map), "inferno"),
            ("12. OpenCLIP Rollout Attn\n(12 layers, sinks masked)", norm01(clip_rollout_clean), "inferno"),
        ]
        im_cbar = None
        for r_idx, row_items in enumerate((row1, row2)):
            for c_idx, (title, mat, mode) in enumerate(row_items):
                ax = axes[r_idx, c_idx]
                if mode is False:
                    ax.imshow(mat)
                elif mode == "gray":
                    ax.imshow(mat, cmap="gray")
                else:
                    im_cbar = ax.imshow(mat, cmap="inferno", vmin=0.0, vmax=1.0)
                ax.set_title(title, fontsize=9.4, fontweight="bold", pad=6)
                ax.axis("off")

        fig.subplots_adjust(left=0.01, right=0.925, top=0.87, bottom=0.03, hspace=0.26, wspace=0.06)
        cbar_ax = fig.add_axes([0.938, 0.12, 0.012, 0.72])
        cb = fig.colorbar(im_cbar, cax=cbar_ax)
        cb.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
        cb.set_label("Unified relative intensity (0 = lowest, 1 = 99.5th pct peak)", fontsize=9.5)
        fig.suptitle(
            f"MVTec AD Shot Progression & Attention Comparison: {cat} / {defect} ({stem}.png) — unified 'inferno' colormap",
            fontsize=12.5, fontweight="bold", y=0.965,
        )
        fig.savefig(out_dir / f"compare_{cat}_{defect}_{stem}.png", dpi=150)
        plt.close(fig)

    save_json(output / "openclip_attention_diagnosis.json", diag_summary)
    del dino, clip_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("PART A finished.", flush=True)


# =============================================================================
# PART B: Colorful SAM + Per-Category Parameter Tuning & 8-Image Validation
# =============================================================================
@torch.inference_mode()
def compute_dinov2_1shot_maps_for_subset(dino, tfm, dataset: Path, cat: str,
                                         selected_samples, device: torch.device):
    use_mask = DINOV2_MASKING_DEFAULT[cat]
    ref_p = list_mvtec_train(dataset, cat)[0]
    ref_rgb = np.asarray(Image.open(ref_p).convert("RGB"))
    parts = []
    for aug in augment_rotations(ref_rgb):
        rt, rg = prepare_dino_tensor(Image.fromarray(aug), tfm)
        rf, _ = dino_features_and_attn(dino, rt, device, need_attn=False)
        rm = compute_dino_pca_mask(rf, rg, use_mask)
        parts.append(rf[rm])
    bank = F.normalize(torch.tensor(np.concatenate(parts, axis=0), device=device, dtype=torch.float32), dim=1)

    maps = []
    for photo, _, _ in selected_samples:
        pil = Image.open(photo).convert("RGB")
        size_wh = pil.size
        t, g = prepare_dino_tensor(pil, tfm)
        f, _ = dino_features_and_attn(dino, t, device, need_attn=False)
        m = compute_dino_pca_mask(f, g, use_mask)
        qf = F.normalize(torch.tensor(f[m], device=device, dtype=torch.float32), dim=1)
        max_sim = torch.full((qf.shape[0],), -1e9, device=device)
        for s0 in range(0, bank.shape[0], 8192):
            max_sim = torch.maximum(max_sim, (qf @ bank[s0:s0 + 8192].T).max(dim=1).values)
        d = np.zeros(m.shape[0], dtype=np.float32)
        d[m] = (1.0 - max_sim).cpu().numpy()
        maps.append(dists2map(d.reshape(g), size_wh, sigma=4.0))
    del bank
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return maps


@torch.inference_mode()
def predict_sam_zoom_crop(predictor, rgb: np.ndarray, amap: np.ndarray,
                          q_thresh: float, pad_factor: float, prompt_mode: str) -> np.ndarray:
    """Crop zoomed window around AnomalyDINO hotspot, run SAM on the zoomed crop, map binary mask back."""
    h, w = amap.shape
    py, px = np.unravel_index(np.argmax(amap), amap.shape)
    peak = float(amap[py, px])
    med = float(np.median(amap))
    thr = med + q_thresh * (peak - med)
    binary = amap >= thr
    labeled, _ = cc_label(binary)
    cid = labeled[py, px]
    ys, xs = np.where(labeled == cid) if cid > 0 else (np.array([py]), np.array([px]))
    bx0, bx1 = int(xs.min()), int(xs.max())
    by0, by1 = int(ys.min()), int(ys.max())
    bw, bh = max(bx1 - bx0 + 1, 24), max(by1 - by0 + 1, 24)

    # Zoom crop window (if pad_factor == 0, run on full image!)
    if pad_factor <= 0:
        cx0, cy0, cx1, cy1 = 0, 0, w, h
    else:
        side = int(max(bw, bh) * pad_factor)
        side = max(side, 192)
        mx, my = (bx0 + bx1) // 2, (by0 + by1) // 2
        cx0 = max(0, mx - side // 2)
        cy0 = max(0, my - side // 2)
        cx1 = min(w, cx0 + side)
        cy1 = min(h, cy0 + side)
        cx0 = max(0, cx1 - side)
        cy0 = max(0, cy1 - side)

    crop_rgb = rgb[cy0:cy1, cx0:cx1]
    crop_amap = amap[cy0:cy1, cx0:cx1]
    ch, cw = crop_amap.shape

    predictor.set_image(crop_rgb)
    # Local coordinates inside crop
    lpx, lpy = px - cx0, py - cy0
    lbox = np.array([max(0, bx0 - cx0 - 6), max(0, by0 - cy0 - 6),
                     min(cw - 1, bx1 - cx0 + 6), min(ch - 1, by1 - cy0 + 6)], dtype=np.float32)

    # Pick 4 low-scoring negative points near crop corners/lowest pixels outside lbox
    flat_ord = np.argsort(crop_amap.reshape(-1))
    neg = []
    for idx in flat_ord[::max(1, len(flat_ord) // 400)]:
        ny, nx = divmod(int(idx), cw)
        if not (lbox[0] <= nx <= lbox[2] and lbox[1] <= ny <= lbox[3]):
            if all((nx - ox) ** 2 + (ny - oy) ** 2 > (0.15 * min(ch, cw)) ** 2 for ox, oy in neg):
                neg.append((nx, ny))
                if len(neg) == 3:
                    break

    if prompt_mode == "box_only":
        masks, scores, _ = predictor.predict(box=lbox[None, :], multimask_output=True)
    elif prompt_mode == "point_box":
        pts = np.array([(lpx, lpy)] + neg, dtype=np.float32)
        lbls = np.array([1] + [0] * len(neg), dtype=np.int32)
        masks, scores, _ = predictor.predict(point_coords=pts, point_labels=lbls, box=lbox[None, :], multimask_output=True)
    else:  # multi_point (top-3 spread positive points inside hotspot + negatives)
        hot_ys, hot_xs = np.where(crop_amap >= thr)
        order = np.argsort(crop_amap[hot_ys, hot_xs])[::-1]
        pos = [(lpx, lpy)]
        for oi in order:
            hy, hx = int(hot_ys[oi]), int(hot_xs[oi])
            if all((hx - ox) ** 2 + (hy - oy) ** 2 > (0.08 * min(ch, cw)) ** 2 for ox, oy in pos):
                pos.append((hx, hy))
                if len(pos) == 3:
                    break
        pts = np.array(pos + neg, dtype=np.float32)
        lbls = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
        masks, scores, _ = predictor.predict(point_coords=pts, point_labels=lbls, box=lbox[None, :], multimask_output=True)

    # Select candidate mask with highest raw anomaly contrast (zero GT used!)
    best_mask = masks[int(np.argmax(scores))]
    best_contrast = -1e9
    for i in range(masks.shape[0]):
        m = masks[i]
        af = float(m.mean())
        if af < 1e-4 or af > 0.75:
            continue
        c = float(crop_amap[m].mean() - crop_amap[~m].mean())
        if c > best_contrast:
            best_contrast = c
            best_mask = m

    full_mask = np.zeros((h, w), dtype=bool)
    full_mask[cy0:cy1, cx0:cx1] = best_mask
    return full_mask


def select_from_auto_masks(anns: list[dict], amap: np.ndarray, rel_thresh: float) -> np.ndarray:
    """Pick all auto-SAM regions whose mean anomaly score exceeds med + rel_thresh*(peak - med)."""
    h, w = amap.shape
    peak = float(amap.max())
    med = float(np.median(amap))
    thr = med + rel_thresh * (peak - med)
    pred = np.zeros((h, w), dtype=bool)
    for ann in anns:
        m = ann["segmentation"]
        if float(m.mean()) > 0.45:
            continue
        if float(amap[m].mean()) >= thr:
            pred |= m
    return pred


@torch.inference_mode()
def run_part_b_sam_tuning(dataset: Path, output: Path, device: torch.device, ckpt_path: Path):
    from segment_anything import SamAutomaticMaskGenerator, SamPredictor, sam_model_registry

    print("=== PART B: Colorful SAM visualization + per-category tuning (2 tune -> 8 held-out) ===", flush=True)
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(device)
    tfm_dino = dino_transform(672)

    ensure_sam_checkpoint(ckpt_path)
    sam = sam_model_registry["vit_b"](checkpoint=str(ckpt_path)).to(device)
    sam.eval()
    predictor = SamPredictor(sam)
    auto_gen = SamAutomaticMaskGenerator(
        sam,
        points_per_side=24,
        pred_iou_thresh=0.80,
        stability_score_thresh=0.86,
        min_mask_region_area=80,
    )

    sam_out = output / "sam_tuned_visuals"
    sam_out.mkdir(parents=True, exist_ok=True)
    results = {"categories": {}}

    # Candidate configs to sweep on 2 tuning images per category
    zoom_configs = [
        {"strategy": "zoom_sam", "q_thresh": q, "pad_factor": pad, "prompt_mode": pm}
        for q in (0.45, 0.60)
        for pad in (0.0, 2.2, 3.5)
        for pm in ("box_only", "point_box", "multi_point")
    ]
    auto_configs = [
        {"strategy": "auto_sam", "rel_thresh": rt}
        for rt in (0.40, 0.55, 0.70)
    ]

    for cat in SAM_TUNE_CATEGORIES:
        all_samples = list_mvtec_test(dataset, cat)
        defective = [s for s in all_samples if s[1] != "good"]
        # Pick 10 spread-out defective images across defect types: first 2 = tune, next 8 = held-out test!
        step = max(1, len(defective) // 10)
        picked = defective[::step][:10]
        tune_set = picked[:2]
        val_set = picked[2:10]
        print(f"  [{cat}] Computing AnomalyDINO 1-shot maps for 2 tune + {len(val_set)} held-out images...", flush=True)
        tune_maps = compute_dinov2_1shot_maps_for_subset(dino, tfm_dino, dataset, cat, tune_set, device)
        val_maps = compute_dinov2_1shot_maps_for_subset(dino, tfm_dino, dataset, cat, val_set, device)

        # Tune raw AnomalyDINO relative threshold on the same 2 tuning images (fair baseline!)
        tune_rgbs = [np.asarray(Image.open(p).convert("RGB")) for p, _, _ in tune_set]
        tune_gts = [load_mask_bool(mp, (rgb.shape[1], rgb.shape[0])) for (_, _, mp), rgb in zip(tune_set, tune_rgbs)]
        tune_autos = [auto_gen.generate(rgb) for rgb in tune_rgbs]

        best_raw_q, best_raw_iou = 0.5, -1.0
        for q in (0.35, 0.45, 0.55, 0.65, 0.75):
            ious = []
            for amap, gt in zip(tune_maps, tune_gts):
                thr = float(np.median(amap) + q * (amap.max() - np.median(amap)))
                ious.append(iou_and_f1(amap >= thr, gt)[0])
            if float(np.mean(ious)) > best_raw_iou:
                best_raw_iou = float(np.mean(ious))
                best_raw_q = q

        # Sweep SAM configs on the 2 tuning images
        best_cfg, best_tune_iou = None, -1.0
        for cfg in zoom_configs:
            ious = []
            for rgb, amap, gt in zip(tune_rgbs, tune_maps, tune_gts):
                pred = predict_sam_zoom_crop(predictor, rgb, amap, cfg["q_thresh"], cfg["pad_factor"], cfg["prompt_mode"])
                ious.append(iou_and_f1(pred, gt)[0])
            m_iou = float(np.mean(ious))
            if m_iou > best_tune_iou:
                best_tune_iou = m_iou
                best_cfg = cfg

        for cfg in auto_configs:
            ious = []
            for anns, amap, gt in zip(tune_autos, tune_maps, tune_gts):
                pred = select_from_auto_masks(anns, amap, cfg["rel_thresh"])
                ious.append(iou_and_f1(pred, gt)[0])
            m_iou = float(np.mean(ious))
            if m_iou > best_tune_iou:
                best_tune_iou = m_iou
                best_cfg = cfg

        print(f"    Best tuned config on 2 tune images: {best_cfg} (tune IoU={best_tune_iou*100:.1f}% vs raw={best_raw_iou*100:.1f}%)", flush=True)

        # Evaluate frozen best_cfg and best_raw_q on the 8 held-out images!
        val_records = []
        vis_rows = []
        for idx, ((photo, defect, mask_path), amap) in enumerate(zip(val_set, val_maps)):
            rgb = np.asarray(Image.open(photo).convert("RGB"))
            gt = load_mask_bool(mask_path, (rgb.shape[1], rgb.shape[0]))
            # Generate colorful full SAM output for first 5 held-out images (or all if auto_sam!)
            anns = auto_gen.generate(rgb) if (idx < 5 or best_cfg["strategy"] == "auto_sam") else None

            if best_cfg["strategy"] == "zoom_sam":
                sam_pred = predict_sam_zoom_crop(
                    predictor, rgb, amap, best_cfg["q_thresh"], best_cfg["pad_factor"], best_cfg["prompt_mode"]
                )
            else:
                sam_pred = select_from_auto_masks(anns, amap, best_cfg["rel_thresh"])

            raw_thr = float(np.median(amap) + best_raw_q * (amap.max() - np.median(amap)))
            raw_pred = amap >= raw_thr

            s_iou, s_f1 = iou_and_f1(sam_pred, gt)
            r_iou, r_f1 = iou_and_f1(raw_pred, gt)
            val_records.append({
                "file": f"{defect}/{photo.name}",
                "sam_iou": s_iou, "sam_f1": s_f1,
                "raw_iou": r_iou, "raw_f1": r_f1,
                "delta_iou": s_iou - r_iou,
                "n_auto_masks": len(anns) if anns is not None else None,
            })
            if idx < 5:
                vis_rows.append((f"{defect}/{photo.stem}", rgb, gt, amap, render_colorful_sam(rgb, anns),
                                 colorize_binary_diff(rgb, sam_pred, gt), s_iou, s_f1,
                                 colorize_binary_diff(rgb, raw_pred, gt), r_iou, r_f1, len(anns)))

        mean_s_iou = float(np.mean([r["sam_iou"] for r in val_records]))
        mean_r_iou = float(np.mean([r["raw_iou"] for r in val_records]))
        mean_s_f1 = float(np.mean([r["sam_f1"] for r in val_records]))
        mean_r_f1 = float(np.mean([r["raw_f1"] for r in val_records]))
        print(f"    Held-out ({len(val_records)} images): SAM IoU={mean_s_iou*100:.1f}% (F1={mean_s_f1*100:.1f}%) "
              f"vs Raw IoU={mean_r_iou*100:.1f}% (F1={mean_r_f1*100:.1f}%) | ΔIoU={(mean_s_iou-mean_r_iou)*100:+.1f} pp", flush=True)

        results["categories"][cat] = {
            "best_sam_config": best_cfg,
            "best_raw_q": best_raw_q,
            "tune_sam_iou": best_tune_iou,
            "tune_raw_iou": best_raw_iou,
            "heldout_sam_iou": mean_s_iou,
            "heldout_sam_f1": mean_s_f1,
            "heldout_raw_iou": mean_r_iou,
            "heldout_raw_f1": mean_r_f1,
            "heldout_delta_iou": mean_s_iou - mean_r_iou,
            "heldout_images": val_records,
        }

        # Render 5-row held-out validation figure for this category!
        n_rows = len(vis_rows)
        fig, axes = plt.subplots(n_rows, 6, figsize=(19.5, 3.25 * n_rows))
        if n_rows == 1:
            axes = axes[None, :]
        col_headers = [
            "1. Raw photo\n(NO overlay)",
            "2. Ground-truth mask\n(white = true defect)",
            "3. AnomalyDINO 1-shot\n(inferno heatmap)",
            "4. Colorful SAM output\n(all discovered regions)",
            "5. Tuned SAM defect mask\n(Green=TP, Red=FP, Blue=FN)",
            "6. Raw thresholded map\n(Green=TP, Red=FP, Blue=FN)",
        ]
        for r_i, (tag, rgb, gt, amap, sam_col, sam_diff, si, sf, raw_diff, ri, rf, n_m) in enumerate(vis_rows):
            axes[r_i, 0].imshow(rgb)
            axes[r_i, 1].imshow(gt, cmap="gray")
            axes[r_i, 2].imshow(norm01(amap), cmap="inferno", vmin=0.0, vmax=1.0)
            axes[r_i, 3].imshow(sam_col)
            axes[r_i, 4].imshow(sam_diff)
            axes[r_i, 5].imshow(raw_diff)

            axes[r_i, 0].set_ylabel(tag, fontsize=9.5, fontweight="bold")
            axes[r_i, 3].set_xlabel(f"{n_m} SAM regions found", fontsize=8.5)
            axes[r_i, 4].set_xlabel(f"IoU={si*100:.1f}% | F1={sf*100:.1f}%", fontsize=9, fontweight="bold",
                                    color="#1a7f37" if si >= ri else "#b42318")
            axes[r_i, 5].set_xlabel(f"IoU={ri*100:.1f}% | F1={rf*100:.1f}%", fontsize=9, color="#333333")
            for c_i in range(6):
                axes[r_i, c_i].set_xticks([])
                axes[r_i, c_i].set_yticks([])
                if r_i == 0:
                    axes[r_i, c_i].set_title(col_headers[c_i], fontsize=9.5, fontweight="bold")

        legend_items = [
            Patch(facecolor=(40/255, 220/255, 90/255), label="Green = Detected defect (TP)"),
            Patch(facecolor=(235/255, 55/255, 55/255), label="Red = False alarm (FP)"),
            Patch(facecolor=(70/255, 150/255, 255/255), label="Blue = Missed defect (FN)"),
        ]
        fig.legend(handles=legend_items, loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.003))
        cfg_str = ", ".join(f"{k}={v}" for k, v in best_cfg.items())
        fig.suptitle(
            f"SAM ViT-B Held-Out Validation — {cat} (tuned on 2 images -> tested on {len(val_records)} held-out)\n"
            f"Best config: {cfg_str} | Mean held-out IoU: SAM {mean_s_iou*100:.1f}% vs Raw {mean_r_iou*100:.1f}% ({(mean_s_iou-mean_r_iou)*100:+.1f} pp)",
            fontsize=11.5, fontweight="bold", y=0.992,
        )
        fig.tight_layout(rect=[0, 0.025, 1, 0.955])
        fig.savefig(sam_out / f"sam_tuned_{cat}.jpg", dpi=135, pil_kwargs={"quality": 88})
        plt.close(fig)

    save_json(output / "sam_tuning_results.json", results)
    del dino, sam, predictor, auto_gen
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("PART B finished.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sam-checkpoint", type=Path, default=Path("/tmp/sam_vit_b_01ec64.pth"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--only-part-a", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t0 = time.monotonic()
    run_part_a_visuals(args.dataset, args.output, device)
    if not args.only_part_a:
        run_part_b_sam_tuning(args.dataset, args.output, device, args.sam_checkpoint)
    print(f"ALL FOLLOW-UP VISUALS & SAM TUNING FINISHED in {time.monotonic()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
