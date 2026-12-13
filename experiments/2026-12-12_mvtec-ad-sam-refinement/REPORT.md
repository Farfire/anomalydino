# EXP-007: Segment Anything (SAM ViT-B) defect localization refinement on MVTec AD

**Date** 2026-12-12. **Status** completed (visuals and parameter tuning extended per Fabian's 2026-12-13 review). **Backend** HubIA DGX A100 (`prod10`, MIG `1g.10gb`, Slurm job `13611`).

> **Review note (Fabian, 2026-12-13):** Original figures kept for record, but flagged as unsatisfactory because: (1) the raw unannotated photo was not shown first; (2) the soft-modulated heatmaps looked visually almost identical to the raw map and did not display SAM's actual colorful multi-mask segmentation output or binary predicted defect mask; and (3) SAM parameters and per-category settings were not tuned to visually verify clean defect segmentation across multiple images. Addressed in the follow-up SAM tuning study.

## 1. Objective

Test whether Segment Anything (SAM ViT-B), prompted strictly from a predicted anomaly map with zero ground-truth mask leakage, improves pixel-level defect localization (AU-PRO 30%, AU-PRO 5%, pixel AUROC, Seg-F1) across all 15 MVTec AD categories on both AnomalyDINO 1-shot (672 px) and WinCLIP+ 4-shot (240 px).

## 2. Hypotheses

- **H1** Hotspot-prompted SAM soft modulation (`amap * (0.5 + 0.5 * P_sam)`) sharpens defect contours and improves AU-PRO 30%, AU-PRO 5%, and Seg-F1 over raw AnomalyDINO 1-shot 672 px maps. Verdict: confirmed (+0.63 pp AU-PRO 30%, +2.53 pp AU-PRO 5%, +0.16 pp pixel AUROC, +1.16 pp Seg-F1 across all 15 categories).
- **H2** SAM region reranking (scoring automatic SAM masks by mean anomaly score and blending with the raw map) outperforms hotspot-prompted SAM. Verdict: unsupported overall (-0.36 pp AU-PRO 30% and -2.44 pp AU-PRO 5% on AnomalyDINO, though it improves pixel AUROC by +0.35 pp and boosts chunky defects like `pill` and `hazelnut`).
- **H3** SAM refinement improves coarse WinCLIP+ 4-shot 240 px maps by a larger margin than AnomalyDINO. Verdict: unsupported (hotspot-prompted SAM lowered WinCLIP+ AU-PRO 30% by -2.11 pp and Seg-F1 by -5.53 pp because coarse 15 x 15 peaks often miss the exact defect edge, causing SAM to segment the wrong object or background region).

## 3. Setup

- **Model** Meta Segment Anything `vit_b` (`sam_vit_b_01ec64.pth`, 358 MB), frozen. Each image's SAM embedding is computed once per image (`predictor.set_image`) and shared across both refinement modes and both source anomaly maps.
- **Source maps (all 15 categories, 1,725 test images)**
  1. `anomalydino_1shot_672`: AnomalyDINO 1-shot 672 px seed 0 (`dists2map` with Gaussian sigma=4).
  2. `winclip_4shot_seed0`: WinCLIP+ 4-shot 240 px seed 0 (bilinear upsampling).
- **Refinement modes (zero GT leakage)**
  - `prompt_modulate`: Extract top anomaly hotspot connected component above `max(median + 0.5*(peak - median), p95)`, prompt `SamPredictor` with peak positive point, padded hotspot bounding box, and 2 lowest-scoring negative points (`multimask_output=True`), pick the candidate mask with highest raw anomaly contrast (`mean_in - mean_out`), take its continuous sigmoid mask probability `P_sam`, and output `amap * (0.5 + 0.5 * P_sam)`. Preserves low global scores on normal images while suppressing halo spillover outside SAM's boundary.
  - `prompt_fill`: `0.5 * amap + 0.5 * (p99.5(amap) * P_sam)` (fills the entire SAM mask uniformly).
  - `region_blend` and `region_only`: Generate deduplicated SAM region masks from a 10 x 10 prompt grid over the cached image embedding (IoU >= 0.72, area 0.05% to 45%), assign each mask its mean raw anomaly score, project back to full resolution (`region_only`), and average `0.5 * amap + 0.5 * region_only` (`region_blend`).
- **Metrics** Streaming AU-PRO 30%, AU-PRO 5%, pixel AUROC, and optimal pixel Seg-F1 via [jobs/ad2_eval_stream.py](../../jobs/ad2_eval_stream.py). Code: [jobs/mvtec_study.py](../../jobs/mvtec_study.py) (Part 4, commit `5db51eb`).

## 4. Runs and hardware

- Executed as Part 4 of Slurm job `13611` on HubIA DGX `prod10` (A100 `1g.10gb`, 4 CPUs, 14 GB RAM). Total Part 4 wall time across all 1,725 images, 2 sources, 5 modes, and 30 visual panels: **2,885.5 s** (48.1 min).
- **Per-image SAM latency overhead (median on A100 `1g.10gb`):**
  - SAM ViT-B image encoder (`set_image`): **668.8 ms**
  - Mode A hotspot prompt decoder: **73.1 ms** (total Mode A overhead: **+741.9 ms/img**, bringing AnomalyDINO 1-shot 672 px from 127 ms to ~869 ms/img)
  - Mode B 10 x 10 grid region masks: **448.1 ms** (total Mode B overhead: **+1,116.9 ms/img**)

## 5. Results

### 5.1 Macro summary across all 15 MVTec AD categories (%)

| Base anomaly map | Refinement mode | AU-PRO 30% | Δ PRO 30% | AU-PRO 5% | Δ PRO 5% | Pixel AUROC | Seg-F1 | Δ Seg-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AnomalyDINO 1-shot (672 px) | Raw baseline | 92.65 | 0.00 | 77.18 | 0.00 | 96.92 | 61.23 | 0.00 |
| AnomalyDINO 1-shot (672 px) | **SAM prompt modulate** | **93.28** | **+0.63** | **79.71** | **+2.53** | 97.08 | **62.39** | **+1.16** |
| AnomalyDINO 1-shot (672 px) | SAM prompt fill | 92.64 | -0.01 | 76.56 | -0.62 | 96.87 | 59.25 | -1.98 |
| AnomalyDINO 1-shot (672 px) | SAM region blend | 92.29 | -0.36 | 74.74 | -2.44 | **97.27** | 61.04 | -0.19 |
| AnomalyDINO 1-shot (672 px) | SAM region only | 82.26 | -10.39 | 55.95 | -21.23 | 96.06 | 56.73 | -4.50 |
| WinCLIP+ 4-shot (240 px) | Raw baseline | **85.23** | 0.00 | **58.35** | 0.00 | 94.50 | 45.54 | 0.00 |
| WinCLIP+ 4-shot (240 px) | SAM prompt modulate | 83.12 | -2.11 | 50.15 | -8.20 | 93.79 | 40.01 | -5.53 |
| WinCLIP+ 4-shot (240 px) | SAM prompt fill | 82.65 | -2.58 | 48.69 | -9.66 | 93.67 | 39.02 | -6.52 |
| WinCLIP+ 4-shot (240 px) | SAM region blend | 83.80 | -1.43 | 55.02 | -3.33 | **94.68** | **45.91** | **+0.37** |
| WinCLIP+ 4-shot (240 px) | SAM region only | 76.02 | -9.21 | 44.04 | -14.31 | 93.44 | 44.02 | -1.52 |

### 5.2 Per-category breakdown on AnomalyDINO 1-shot 672 px (PRO 30% / PRO 5% / Seg-F1, %)

| Category | Raw PRO 30% / PRO 5% / F1 | SAM Prompt Mod PRO 30% / PRO 5% / F1 | SAM Region Blend PRO 30% / PRO 5% / F1 |
|---|---|---|---|
| bottle | 96.3 / 81.5 / 79.0 | 97.0 / 84.4 / 80.3 | 96.8 / 83.6 / 81.1 |
| cable | 89.5 / 74.0 / 64.4 | 89.8 / 75.4 / 68.0 | 88.6 / 68.5 / 64.7 |
| capsule | 97.4 / 86.7 / 54.4 | 97.5 / 87.0 / 51.4 | 96.5 / 81.2 / 53.9 |
| carpet | 97.8 / 89.0 / 65.5 | 98.4 / 91.8 / 67.9 | 97.9 / 88.9 / 65.3 |
| grid | 97.3 / 87.3 / 56.0 | 96.7 / 83.6 / 50.8 | 97.0 / 85.6 / 54.8 |
| hazelnut | 97.4 / 86.4 / 79.8 | 97.5 / 86.3 / 73.0 | 95.9 / 78.3 / 79.4 |
| leather | 97.8 / 86.8 / 41.3 | 98.4 / 90.4 / 48.1 | 97.9 / 87.5 / 42.2 |
| metal_nut | 94.2 / 77.8 / 78.7 | 94.5 / 78.4 / 77.6 | 94.5 / 78.1 / 78.3 |
| pill | 97.2 / 88.0 / 64.1 | 97.6 / 89.8 / 62.7 | 97.1 / 86.6 / 72.0 |
| screw | 93.1 / 77.7 / 44.4 | 93.2 / 78.4 / 51.1 | 91.8 / 73.2 / 38.3 |
| tile | 87.8 / 55.5 / 64.4 | **93.2 / 78.2 / 73.3** | 88.8 / 56.7 / 65.6 |
| toothbrush | 94.6 / 73.9 / 65.2 | 94.9 / 75.6 / 69.5 | 91.4 / 65.2 / 60.0 |
| transistor | 65.4 / 44.5 / 43.0 | 66.1 / 46.8 / 42.7 | 66.5 / 43.0 / 45.6 |
| wood | 94.8 / 79.6 / 66.2 | 94.8 / 79.2 / 66.3 | 95.0 / 79.9 / 66.5 |
| zipper | 89.0 / 69.0 / 52.0 | 89.7 / 70.3 / 53.0 | 88.8 / 64.8 / 47.8 |

### 5.3 Per-category breakdown on WinCLIP+ 4-shot 240 px (PRO 30% / PRO 5% / Seg-F1, %)

| Category | Raw PRO 30% / PRO 5% / F1 | SAM Prompt Mod PRO 30% / PRO 5% / F1 | SAM Region Blend PRO 30% / PRO 5% / F1 |
|---|---|---|---|
| bottle | 85.9 / 59.5 / 62.6 | 86.4 / 57.3 / 54.7 | 86.8 / 63.2 / 65.0 |
| cable | 73.5 / 38.5 / 34.0 | 68.5 / 29.0 / 28.8 | 69.8 / 33.5 / 32.2 |
| capsule | 91.8 / 63.9 / 35.7 | 92.0 / 64.0 / 35.5 | 88.3 / 53.6 / 35.3 |
| carpet | 94.1 / 74.3 / 63.4 | 91.8 / 62.8 / 47.6 | 93.7 / 74.1 / 63.6 |
| grid | 82.6 / 56.5 / 28.0 | 79.6 / 39.0 / 16.8 | 80.7 / 55.6 / 27.9 |
| hazelnut | 94.0 / 72.8 / 61.0 | 91.2 / 58.8 / 49.4 | 91.7 / 68.8 / 70.2 |
| leather | 98.0 / 88.0 / 46.1 | 95.6 / 73.6 / 43.3 | 98.0 / 88.0 / 46.0 |
| metal_nut | 78.7 / 52.2 / 39.2 | 78.6 / 51.3 / 39.9 | 78.3 / 52.3 / 38.7 |
| pill | 92.1 / 74.5 / 46.0 | 86.8 / 55.6 / 34.1 | 90.3 / 68.2 / 55.8 |
| screw | 88.1 / 59.7 / 26.0 | 86.1 / 55.0 / 32.1 | 86.8 / 53.8 / 23.2 |
| tile | 76.1 / 39.2 / 53.2 | **81.9 / 57.3 / 52.1** | 76.7 / 39.5 / 55.2 |
| toothbrush | 80.4 / 39.4 / 40.1 | 79.8 / 36.4 / 44.8 | 76.4 / 34.9 / 37.1 |
| transistor | 67.2 / 39.9 / 42.9 | 68.2 / 35.9 / 35.8 | 67.6 / 33.2 / 42.1 |
| wood | 85.6 / 51.8 / 55.4 | 81.7 / 38.9 / 50.6 | 85.5 / 52.0 / 55.7 |
| zipper | 90.5 / 65.0 / 49.4 | 78.6 / 37.3 / 34.7 | 86.4 / 54.8 / 40.5 |

![Per-category SAM ViT-B localization gains and drops on AnomalyDINO and WinCLIP+](sam_refinement_gains.png)

Real measured deltas across all 15 categories. Look at the contrast between the left panel (AnomalyDINO 1-shot 672 px: `prompt_modulate` improves AU-PRO 30% in 13 of 15 categories, with a +22.7 pp AU-PRO 5% jump on `tile`) and the right panel (WinCLIP+ 4-shot 240 px: `prompt_modulate` hurts in 11 of 15 categories because coarse 15 x 15 prompts miss defect edges).

![Four-category visual showcase of SAM ViT-B refinement on AnomalyDINO](sam_showcase.jpg)

Real MVTec AD examples (top to bottom: `tile/glue_strip`, `leather/cut`, `bottle/broken_small`, `grid/broken`) with green ground-truth contours. Look at how `SAM prompt modulate` (column 3) trims halo spillover on `tile`, `leather`, and `bottle` while preserving exact peak magnitude, whereas `grid` (row 4) shows a failure case where thin wire mesh confuses SAM's mask boundaries.

## 6. Observations

- **Why multiplicative modulation (`amap * (0.5 + 0.5 * P_sam)`) works while uniform fill and region-only fail.** Multiplying the raw map by `(0.5 + 0.5 * P_sam)` keeps normal images low-scoring (preventing false-positive explosions across the category threshold sweep) while tightening defect boundaries onto SAM's mask edges. In contrast, `region_only` drops AU-PRO 30% by -10.4 pp because coarse SAM proposals merge tiny scratches with surrounding metal or miss multi-region defects.
- **SAM amplifies base-map quality.** When the base anomaly map already hits the defect accurately (AnomalyDINO 672 px), SAM hotspot modulation improves **13 of 15 categories on AU-PRO 30%** (+0.63 pp macro, +2.53 pp on strict AU-PRO 5%, +1.16 pp Seg-F1), pushing 1-shot AnomalyDINO's PRO 30% (93.28%) nearly to 4-shot AnomalyDINO (93.4%) without extra references. When the base map is coarse (WinCLIP+ 240 px, 15 x 15 grid), the hotspot prompt frequently falls on adjacent object parts, so SAM locks onto the wrong segment and drops PRO 30% by -2.11 pp.
- **Selective deployment saves 6x latency.** Running SAM ViT-B on every image adds +742 ms/image (6.8x slower than AnomalyDINO alone). In practice, running SAM only on images whose AnomalyDINO image-level score exceeds a detection threshold (which is already 96.6% AUROC) would keep average latency near 127 ms on normal production frames while retaining the full boundary sharpening on flagged defects.
- **Fundamental missing-part limitation (detailed in [EXP-008](../2026-12-13_mvtec-ad-sam-per-category-tuning/REPORT.md)):** SAM segments visible image structures and cannot segment an absent region (such as a broken-off screw tip or a missing transistor lead, where the ground-truth mask lies over empty background).

## 7. Conclusion

Hotspot-prompted SAM ViT-B soft modulation (`amap * (0.5 + 0.5 * P_sam)`) is a verified, zero-leakage localization upgrade on top of AnomalyDINO 1-shot 672 px (**+0.63 pp AU-PRO 30%**, **+2.53 pp AU-PRO 5%**, **+1.16 pp Seg-F1**, largest gain on `tile` +5.4 PRO 30% / +22.7 PRO 5% / +8.9 F1). It should not be applied blindly to coarse 240 px WinCLIP+ maps, where imprecise prompts cause net localization loss (-2.11 pp PRO 30%).

## 8. Next steps

- Gate SAM execution behind AnomalyDINO's image-level anomaly score so normal images skip the 742 ms SAM pass, and benchmark a lighter backbone (MobileSAM or SAM 2.1 Tiny) for production latency.
- Test multi-hotspot prompting (prompting the top-2 or top-3 separated hotspots instead of only the single highest peak) for multi-defect categories like `grid`, `cable`, and `hazelnut`.

## 9. Files

- [Machine-readable per-category SAM metrics and timings](metrics.json)
- [Per-category gains chart](sam_refinement_gains.png) and [4-category visual showcase](sam_showcase.jpg)
- All 30 individual 5-panel figures (git-ignored): `results/mvtec-study-13611/panels_sam/`
- [Runner script](../../jobs/mvtec_study.py) (Part 4)
- [Chronological index](../../EXPERIMENTS.md)
