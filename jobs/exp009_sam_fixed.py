"""EXP-009: Fixed SAM defect localization with multi-hotspot prompting and anti-whole-object guard.

Fixes two bugs discovered in EXP-008:
  1. Single-hotspot limitation -> now prompts ALL disconnected anomaly blobs above threshold.
  2. Whole-object false positive (e.g., entire screw flagged red) -> enforces an explicit
     max-area guard relative to the foreground object (or image for textures), rejecting
     oversized whole-object masks and auto-tightening the threshold or selecting smaller
     nested child SAM masks.

Also generates step-by-step visual walkthrough diagrams showing SAM in action (Raw Photo ->
AnomalyDINO Heatmap -> Multi-Blob Prompts -> Colorful SAM -> Anti-Whole-Object Filter -> Final).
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
from matplotlib.patches import Patch, Rectangle
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label as cc_label
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvtec_study import (
    DINOV2_MASKING_DEFAULT,
    MVTEC_CATEGORIES,
    TEXTURE_CATEGORIES,
    augment_rotations,
    compute_dino_pca_mask,
    dino_features_and_attn,
    dino_transform,
    dists2map,
    ensure_sam_checkpoint,
    list_mvtec_test,
    list_mvtec_train,
    load_mask_bool,
    prepare_dino_tensor,
    save_json,
)
from mvtec_visuals_and_sam_tune import colorize_binary_diff, iou_and_f1, norm01, render_colorful_sam


@torch.inference_mode()
def compute_dinov2_maps_and_fg(dino, tfm, dataset: Path, cat: str, selected_samples, device: torch.device):
    """Return list of (amap, fg_mask_full) for selected_samples using AnomalyDINO 1-shot 672px seed 0."""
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

    outputs = []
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
        amap = dists2map(d.reshape(g), size_wh, sigma=4.0)
        fg_full = cv2.resize(m.reshape(g).astype(np.uint8), size_wh, interpolation=cv2.INTER_NEAREST) > 0
        outputs.append((amap, fg_full))
    del bank
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return outputs


def max_allowed_area_px(fg_mask: np.ndarray, is_texture: bool, max_fg_frac: float) -> int:
    """Maximum defect mask area in pixels: caps whole-object masks (like flagging the entire screw)."""
    h, w = fg_mask.shape
    total_px = h * w
    if is_texture:
        return int(total_px * max_fg_frac)
    fg_px = int(fg_mask.sum())
    # If PCA mask wasn't enabled (e.g. bottle/cable/metal_nut), use full image area capped conservatively
    ref_px = fg_px if fg_px < int(0.85 * total_px) else total_px
    return max(400, int(ref_px * max_fg_frac))


def extract_multi_hotspots(amap: np.ndarray, q_thresh: float, max_blobs: int = 4, min_px: int = 64):
    """Find up to max_blobs disconnected anomaly hotspots above med + q*(peak - med)."""
    h, w = amap.shape
    peak = float(amap.max())
    med = float(np.median(amap))
    thr = med + q_thresh * (peak - med)
    binary = amap >= thr
    labeled, n_comp = cc_label(binary)
    blobs = []
    for cid in range(1, n_comp + 1):
        ys, xs = np.where(labeled == cid)
        if len(ys) < min_px:
            continue
        b_peak = float(amap[ys, xs].max())
        # Ignore weak secondary blobs (< 60% of global peak above median)
        if b_peak < med + 0.60 * (peak - med):
            continue
        p_idx = int(np.argmax(amap[ys, xs]))
        py, px = int(ys[p_idx]), int(xs[p_idx])
        pad = 6
        box = np.array([
            max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(w - 1, int(xs.max()) + pad), min(h - 1, int(ys.max()) + pad),
        ], dtype=np.float32)
        blobs.append({"peak": b_peak, "px": px, "py": py, "box": box, "ys": ys, "xs": xs})
    blobs.sort(key=lambda b: b["peak"], reverse=True)
    if not blobs:
        py, px = np.unravel_index(np.argmax(amap), amap.shape)
        box = np.array([max(0, px - 16), max(0, py - 16), min(w - 1, px + 16), min(h - 1, py + 16)], dtype=np.float32)
        blobs = [{"peak": peak, "px": int(px), "py": int(py), "box": box, "ys": np.array([py]), "xs": np.array([px])}]
    return blobs[:max_blobs], thr


@torch.inference_mode()
def predict_sam_multiblob_guarded(predictor, rgb: np.ndarray, amap: np.ndarray, fg_mask: np.ndarray,
                                  is_texture: bool, q_thresh: float, prompt_mode: str, max_fg_frac: float):
    """Prompt SAM on EVERY disconnected hotspot and guard against oversized whole-object masks."""
    h, w = amap.shape
    max_px = max_allowed_area_px(fg_mask, is_texture, max_fg_frac)
    predictor.set_image(rgb)

    # Pick 3 global cold negative points once
    flat_ord = np.argsort(amap.reshape(-1))
    global_negs = []
    for idx in flat_ord[::max(1, len(flat_ord) // 400)]:
        ny, nx = divmod(int(idx), w)
        if all((nx - ox) ** 2 + (ny - oy) ** 2 > (0.18 * min(h, w)) ** 2 for ox, oy in global_negs):
            global_negs.append((nx, ny))
            if len(global_negs) == 3:
                break

    guard_triggered = False
    rejected_masks = []
    final_mask = np.zeros((h, w), dtype=bool)
    used_blobs = []
    cur_q = q_thresh

    for attempt in range(3):
        blobs, thr = extract_multi_hotspots(amap, cur_q, max_blobs=4)
        used_blobs = blobs
        attempt_mask = np.zeros((h, w), dtype=bool)
        oversized_any = False

        for b in blobs:
            box = b["box"]
            negs = [pt for pt in global_negs if not (box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3])]
            if prompt_mode == "box_only":
                masks, _, _ = predictor.predict(box=box[None, :], multimask_output=True)
            else:  # multi_point: up to 3 spread positive points inside blob + negatives + box
                pos = [(b["px"], b["py"])]
                order = np.argsort(amap[b["ys"], b["xs"]])[::-1]
                for oi in order:
                    hy, hx = int(b["ys"][oi]), int(b["xs"][oi])
                    if all((hx - ox) ** 2 + (hy - oy) ** 2 > 18 ** 2 for ox, oy in pos):
                        pos.append((hx, hy))
                        if len(pos) == 3:
                            break
                pts = np.array(pos + negs, dtype=np.float32)
                lbls = np.array([1] * len(pos) + [0] * len(negs), dtype=np.int32)
                masks, _, _ = predictor.predict(point_coords=pts, point_labels=lbls, box=box[None, :], multimask_output=True)

            # Filter out oversized masks (anti-whole-object guard!) and choose best contrast among valid masks
            valid = []
            for i in range(masks.shape[0]):
                m = masks[i]
                area = int(m.sum())
                if area < 20:
                    continue
                if area > max_px:
                    oversized_any = True
                    guard_triggered = True
                    rejected_masks.append(m)
                    continue
                contrast = float(amap[m].mean() - amap[~m].mean())
                valid.append((contrast, m))
            if valid:
                valid.sort(key=lambda x: x[0], reverse=True)
                attempt_mask |= valid[0][1]

        if attempt_mask.sum() > 0 and attempt_mask.sum() <= max_px * 1.5:
            final_mask = attempt_mask
            break
        # If everything was oversized (or empty after rejecting oversized), tighten threshold and retry!
        if oversized_any and attempt < 2:
            cur_q = min(0.88, cur_q + 0.14)
        else:
            # Fallback to tight raw blob if SAM only proposed whole-object masks
            final_mask = (amap >= (float(np.median(amap)) + min(0.75, cur_q + 0.15) * (float(amap.max()) - float(np.median(amap)))))
            guard_triggered = True
            break

    return final_mask, {
        "guard_triggered": guard_triggered,
        "final_q": cur_q,
        "n_blobs": len(used_blobs),
        "blobs": used_blobs,
        "negs": global_negs,
        "rejected_masks": rejected_masks,
    }


def select_auto_sam_guarded(anns: list[dict], amap: np.ndarray, fg_mask: np.ndarray,
                            is_texture: bool, rel_thresh: float, max_fg_frac: float):
    """Guarded auto-SAM: rejects whole-object masks and auto-tightens threshold if union is oversized."""
    h, w = amap.shape
    max_px = max_allowed_area_px(fg_mask, is_texture, max_fg_frac)
    peak = float(amap.max())
    med = float(np.median(amap))

    guard_triggered = False
    rejected_masks = []
    cur_rel = rel_thresh
    pred = np.zeros((h, w), dtype=bool)

    for attempt in range(4):
        thr = med + cur_rel * (peak - med)
        cand = np.zeros((h, w), dtype=bool)
        for ann in anns:
            m = ann["segmentation"]
            area = int(m.sum())
            if area > max_px:
                if float(amap[m].mean()) >= thr:
                    guard_triggered = True
                    rejected_masks.append(m)
                continue
            if float(amap[m].mean()) >= thr:
                cand |= m
        if 0 < int(cand.sum()) <= max_px:
            pred = cand
            break
        if int(cand.sum()) > max_px:
            guard_triggered = True
            cur_rel = min(0.90, cur_rel + 0.12)
        else:
            # No small SAM mask passed -> relax slightly or fallback cleanly to tight anomaly hotspot
            if attempt < 2:
                cur_rel = max(0.25, cur_rel - 0.10)
            else:
                pred = amap >= (med + 0.65 * (peak - med))
                break

    return pred, {"guard_triggered": guard_triggered, "final_rel": cur_rel, "rejected_masks": rejected_masks}


def render_step_by_step(rgb, gt, amap, anns, blobs_info, final_mask, cat, tag, out_path: Path):
    """6-panel step-by-step visual showing how guarded SAM works (Raw Photo FIRST!)."""
    s_iou, s_f1 = iou_and_f1(final_mask, gt)
    fig, axes = plt.subplots(1, 6, figsize=(21.0, 4.1))

    # 1. Raw unannotated photo
    axes[0].imshow(rgb)
    axes[0].set_title("1. Raw photo\n(NO overlay)", fontsize=9.5, fontweight="bold")

    # 2. AnomalyDINO heatmap + colorbar
    im_hm = axes[1].imshow(norm01(amap), cmap="inferno", vmin=0.0, vmax=1.0)
    axes[1].set_title("2. AnomalyDINO map\n(1-shot 672 px)", fontsize=9.5, fontweight="bold")

    # 3. Multi-blob prompts drawn on dimmed photo
    axes[2].imshow(rgb)
    blobs = blobs_info.get("blobs", [])
    for b in blobs:
        bx0, by0, bx1, by1 = b["box"]
        axes[2].add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, edgecolor="#00e5ff", lw=2.0))
        axes[2].scatter([b["px"]], [b["py"]], c="#00ff55", s=65, marker="*", edgecolor="black", lw=0.6, zorder=5)
    for nx, ny in blobs_info.get("negs", []):
        axes[2].scatter([nx], [ny], c="#ff3333", s=45, marker="x", lw=2.0, zorder=5)
    axes[2].set_title(f"3. Multi-blob prompts\n({len(blobs)} blob(s): * pos, x neg)", fontsize=9.5, fontweight="bold")

    # 4. Colorful full SAM segmentation
    axes[3].imshow(render_colorful_sam(rgb, anns))
    axes[3].set_title(f"4. Colorful SAM output\n({len(anns)} discovered regions)", fontsize=9.5, fontweight="bold")

    # 5. Anti-whole-object filter (rejected oversized mask in red outline, kept mask in bright green)
    filt_vis = (rgb.astype(np.float32) * 0.55).astype(np.uint8)
    for rm in blobs_info.get("rejected_masks", [])[:2]:
        edges = cv2.Canny(rm.astype(np.uint8) * 255, 50, 150) > 0
        filt_vis[edges] = [255, 50, 50]
    filt_vis[final_mask] = np.clip(0.35 * filt_vis[final_mask] + 0.65 * np.array([40, 230, 90]), 0, 255).astype(np.uint8)
    axes[4].imshow(filt_vis)
    g_txt = "GUARD TRIGGERED" if blobs_info.get("guard_triggered") else "passed area guard"
    axes[4].set_title(f"5. Area-guard filter\n({g_txt})", fontsize=9.5, fontweight="bold",
                      color="#b42318" if blobs_info.get("guard_triggered") else "#1a7f37")

    # 6. Final mask vs Ground Truth
    axes[5].imshow(colorize_binary_diff(rgb, final_mask, gt))
    axes[5].set_title(f"6. Final SAM vs GT\nIoU={s_iou*100:.1f}% | F1={s_f1*100:.1f}%", fontsize=9.5, fontweight="bold")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.subplots_adjust(left=0.01, right=0.93, top=0.78, bottom=0.06, wspace=0.06)
    cbar_ax = fig.add_axes([0.942, 0.14, 0.011, 0.62])
    cb = fig.colorbar(im_hm, cax=cbar_ax)
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.set_label("Anomaly intensity", fontsize=8.5)
    fig.suptitle(f"SAM Step-by-Step Pipeline (EXP-009): {cat} / {tag}", fontsize=12, fontweight="bold", y=0.96)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--categories", nargs="+", default=["tile", "screw", "leather", "bottle", "grid"])
    parser.add_argument("--sam-checkpoint", type=Path, default=Path("/tmp/sam_vit_b_01ec64.pth"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t0 = time.monotonic()

    print(f"=== EXP-009: Fixed Multi-Blob + Anti-Whole-Object SAM ({len(args.categories)} categories) ===", flush=True)
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(device)
    tfm_dino = dino_transform(672)

    from segment_anything import SamAutomaticMaskGenerator, SamPredictor, sam_model_registry
    ensure_sam_checkpoint(args.sam_checkpoint)
    sam = sam_model_registry["vit_b"](checkpoint=str(args.sam_checkpoint)).to(device).eval()
    predictor = SamPredictor(sam)
    auto_gen = SamAutomaticMaskGenerator(
        sam, points_per_side=24, pred_iou_thresh=0.80, stability_score_thresh=0.86, min_mask_region_area=60
    )

    # Candidate per-category configs (all guarded against oversized whole-object masks!)
    prompt_configs = [
        {"strategy": "multiblob_sam", "q_thresh": q, "prompt_mode": pm, "max_fg_frac": mf}
        for q in (0.45, 0.60)
        for pm in ("box_only", "multi_point")
        for mf in (0.20, 0.35)
    ]
    auto_configs = [
        {"strategy": "auto_sam_guarded", "rel_thresh": rt, "max_fg_frac": mf}
        for rt in (0.40, 0.55)
        for mf in (0.15, 0.30)
    ]

    results = {"categories": {}, "summary": {}}
    all_s_iou, all_r_iou, all_s_f1, all_r_f1 = [], [], [], []

    for cat in args.categories:
        is_tex = cat in TEXTURE_CATEGORIES
        all_samples = list_mvtec_test(args.dataset, cat)
        defective = [s for s in all_samples if s[1] != "good"]
        step = max(1, len(defective) // 10)
        picked = defective[::step][:10]
        tune_set, val_set = picked[:2], picked[2:10]

        tune_data = compute_dinov2_maps_and_fg(dino, tfm_dino, args.dataset, cat, tune_set, device)
        val_data = compute_dinov2_maps_and_fg(dino, tfm_dino, args.dataset, cat, val_set, device)
        tune_rgbs = [np.asarray(Image.open(p).convert("RGB")) for p, _, _ in tune_set]
        tune_gts = [load_mask_bool(mp, (rgb.shape[1], rgb.shape[0])) for (_, _, mp), rgb in zip(tune_set, tune_rgbs)]
        tune_autos = [auto_gen.generate(rgb) for rgb in tune_rgbs]

        # Fair raw threshold tuning on the same 2 tuning images
        best_raw_q, best_raw_iou = 0.5, -1.0
        for q in (0.35, 0.45, 0.55, 0.65, 0.75):
            ious = [iou_and_f1(amap >= (float(np.median(amap)) + q * (float(amap.max()) - float(np.median(amap)))), gt)[0]
                    for (amap, _), gt in zip(tune_data, tune_gts)]
            if float(np.mean(ious)) > best_raw_iou:
                best_raw_iou, best_raw_q = float(np.mean(ious)), q

        # Sweep guarded SAM configs on the 2 tuning images
        best_cfg, best_tune_iou = None, -1.0
        for cfg in prompt_configs:
            ious = []
            for rgb, (amap, fg), gt in zip(tune_rgbs, tune_data, tune_gts):
                pred, _ = predict_sam_multiblob_guarded(
                    predictor, rgb, amap, fg, is_tex, cfg["q_thresh"], cfg["prompt_mode"], cfg["max_fg_frac"]
                )
                ious.append(iou_and_f1(pred, gt)[0])
            if float(np.mean(ious)) > best_tune_iou:
                best_tune_iou, best_cfg = float(np.mean(ious)), cfg

        for cfg in auto_configs:
            ious = []
            for anns, (amap, fg), gt in zip(tune_autos, tune_data, tune_gts):
                pred, _ = select_auto_sam_guarded(anns, amap, fg, is_tex, cfg["rel_thresh"], cfg["max_fg_frac"])
                ious.append(iou_and_f1(pred, gt)[0])
            if float(np.mean(ious)) > best_tune_iou:
                best_tune_iou, best_cfg = float(np.mean(ious)), cfg

        # Evaluate frozen config on the 8 held-out images
        val_records = []
        vis_rows = []
        guard_count = 0
        for idx, ((photo, defect, mask_path), (amap, fg)) in enumerate(zip(val_set, val_data)):
            rgb = np.asarray(Image.open(photo).convert("RGB"))
            gt = load_mask_bool(mask_path, (rgb.shape[1], rgb.shape[0]))
            need_auto = (idx < 5) or (best_cfg["strategy"] == "auto_sam_guarded")
            anns = auto_gen.generate(rgb) if need_auto else None

            if best_cfg["strategy"] == "multiblob_sam":
                sam_pred, info = predict_sam_multiblob_guarded(
                    predictor, rgb, amap, fg, is_tex,
                    best_cfg["q_thresh"], best_cfg["prompt_mode"], best_cfg["max_fg_frac"]
                )
            else:
                sam_pred, info = select_auto_sam_guarded(
                    anns, amap, fg, is_tex, best_cfg["rel_thresh"], best_cfg["max_fg_frac"]
                )
                blobs, _ = extract_multi_hotspots(amap, 0.55)
                info["blobs"] = blobs
                info["negs"] = []

            if info["guard_triggered"]:
                guard_count += 1
            raw_pred = amap >= (float(np.median(amap)) + best_raw_q * (float(amap.max()) - float(np.median(amap))))
            si, sf = iou_and_f1(sam_pred, gt)
            ri, rf = iou_and_f1(raw_pred, gt)
            val_records.append({
                "file": f"{defect}/{photo.name}",
                "sam_iou": si, "sam_f1": sf, "raw_iou": ri, "raw_f1": rf,
                "delta_iou": si - ri, "guard_triggered": info["guard_triggered"],
            })
            if idx < 5:
                vis_rows.append((f"{defect}/{photo.stem}", rgb, gt, amap, render_colorful_sam(rgb, anns),
                                 colorize_binary_diff(rgb, sam_pred, gt), si, sf,
                                 colorize_binary_diff(rgb, raw_pred, gt), ri, rf, len(anns), info["guard_triggered"]))

            # Render step-by-step SAM walkthrough for screw/scratch_head/020 (the former red-screw bug!), grid/bent/010, and tile/crack/016!
            if (cat == "screw" and defect == "scratch_head" and photo.stem == "020") or \
               (cat == "grid" and idx == 0) or \
               (cat == "tile" and idx == 0):
                render_step_by_step(rgb, gt, amap, anns, info, sam_pred, cat, f"{defect}_{photo.stem}",
                                    args.output / f"sam_step_by_step_{cat}_{defect}_{photo.stem}.png")

        ms_iou = float(np.mean([r["sam_iou"] for r in val_records]))
        mr_iou = float(np.mean([r["raw_iou"] for r in val_records]))
        ms_f1 = float(np.mean([r["sam_f1"] for r in val_records]))
        mr_f1 = float(np.mean([r["raw_f1"] for r in val_records]))
        all_s_iou.append(ms_iou); all_r_iou.append(mr_iou); all_s_f1.append(ms_f1); all_r_f1.append(mr_f1)
        print(f"  [{cat:11s}] best={best_cfg} | Held-out: SAM IoU={ms_iou*100:5.1f}% (F1={ms_f1*100:5.1f}%) "
              f"vs Raw IoU={mr_iou*100:5.1f}% (F1={mr_f1*100:5.1f}%) | ΔIoU={(ms_iou-mr_iou)*100:+5.1f} pp "
              f"| guard={guard_count}/{len(val_records)}", flush=True)

        results["categories"][cat] = {
            "best_sam_config": best_cfg,
            "best_raw_q": best_raw_q,
            "heldout_sam_iou": ms_iou, "heldout_sam_f1": ms_f1,
            "heldout_raw_iou": mr_iou, "heldout_raw_f1": mr_f1,
            "heldout_delta_iou": ms_iou - mr_iou,
            "guard_triggers": guard_count,
            "heldout_images": val_records,
        }

        # Render 5-row held-out validation sheet for key categories (all 5 in 5-cat mode, or all 15)
        n_rows = len(vis_rows)
        fig, axes = plt.subplots(n_rows, 6, figsize=(19.5, 3.25 * n_rows))
        if n_rows == 1:
            axes = axes[None, :]
        col_headers = [
            "1. Raw photo\n(NO overlay)",
            "2. Ground-truth mask\n(white = defect)",
            "3. AnomalyDINO 1-shot\n(inferno heatmap)",
            "4. Colorful SAM output\n(all discovered regions)",
            "5. Fixed SAM mask\n(multi-blob + area guard)",
            "6. Raw thresholded map\n(Green=TP, Red=FP, Blue=FN)",
        ]
        for r_i, (tag, rgb, gt, amap, sam_col, sam_diff, si, sf, raw_diff, ri, rf, n_m, g_flag) in enumerate(vis_rows):
            axes[r_i, 0].imshow(rgb)
            axes[r_i, 1].imshow(gt, cmap="gray")
            axes[r_i, 2].imshow(norm01(amap), cmap="inferno", vmin=0.0, vmax=1.0)
            axes[r_i, 3].imshow(sam_col)
            axes[r_i, 4].imshow(sam_diff)
            axes[r_i, 5].imshow(raw_diff)
            axes[r_i, 0].set_ylabel(tag, fontsize=9.5, fontweight="bold")
            axes[r_i, 3].set_xlabel(f"{n_m} SAM regions", fontsize=8.5)
            g_str = " [guard]" if g_flag else ""
            axes[r_i, 4].set_xlabel(f"IoU={si*100:.1f}% | F1={sf*100:.1f}%{g_str}", fontsize=9, fontweight="bold",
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
            f"EXP-009 Fixed SAM Held-Out Validation — {cat} (2 tune -> {len(val_records)} held-out)\n"
            f"Config: {cfg_str} | Mean IoU: SAM {ms_iou*100:.1f}% vs Raw {mr_iou*100:.1f}% ({(ms_iou-mr_iou)*100:+.1f} pp)",
            fontsize=11.5, fontweight="bold", y=0.992,
        )
        fig.tight_layout(rect=[0, 0.025, 1, 0.955])
        fig.savefig(args.output / f"sam_fixed_{cat}.jpg", dpi=135, pil_kwargs={"quality": 86})
        plt.close(fig)

    results["summary"] = {
        "n_categories": len(args.categories),
        "mean_sam_iou": float(np.mean(all_s_iou)),
        "mean_raw_iou": float(np.mean(all_r_iou)),
        "mean_delta_iou": float(np.mean(all_s_iou) - np.mean(all_r_iou)),
        "mean_sam_f1": float(np.mean(all_s_f1)),
        "mean_raw_f1": float(np.mean(all_r_f1)),
        "total_seconds": time.monotonic() - t0,
    }
    save_json(args.output / "exp009_sam_fixed.json", results)
    print(f"EXP-009 FINISHED: mean SAM IoU={results['summary']['mean_sam_iou']*100:.1f}% "
          f"vs Raw={results['summary']['mean_raw_iou']*100:.1f}% "
          f"(Δ={results['summary']['mean_delta_iou']*100:+.1f} pp) in {results['summary']['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
