# EXP-008: Colorful SAM visualization and per-category SAM parameter tuning on MVTec AD

**Date** 2026-12-13. **Status** completed. **Backend** HubIA DGX A100 (`prod10`, MIG `1g.10gb`, Slurm job `13634`).

## 1. Objective

Follow up on [EXP-007](../2026-12-12_mvtec-ad-sam-refinement/REPORT.md) by (1) showing the raw unannotated defect photo first alongside SAM ViT-B's full colorful multi-mask segmentation output and exact binary defect masks, and (2) tuning SAM prompting and region-selection parameters per category on 2 defective tuning images, then validating frozen settings on 8 held-out defective images across 5 diverse categories (`tile`, `leather`, `bottle`, `screw`, `grid`).

## 2. Hypotheses

- **H1** Tuning SAM prompting strategy (`box_only`, `point_box`, `multi_point`, zoomed crop vs full image, or `auto_sam` region selection) per category improves binary defect IoU and Seg-F1 on held-out images over a thresholded AnomalyDINO 1-shot map. Verdict: confirmed on average (**+13.6 pp held-out IoU**, **+9.5 pp held-out F1** across the 5 categories), with large gains on `tile` (+61.3 pp IoU), `screw` (+12.3 pp), and `leather` (+10.4 pp), and losses on `bottle` (-5.0 pp) and `grid` (-10.8 pp).
- **H2** Inspecting SAM's colorful full-image segmentation reveals why SAM succeeds on some categories and fails on others. Verdict: confirmed (`tile` defects and `screw` scratches map cleanly to distinct SAM regions, whereas on `grid` SAM segments the ~145 empty diamond holes between wires rather than broken wires).

## 3. Setup

- **Base anomaly map** AnomalyDINO 1-shot (DINOv2 ViT-S/14, 672 px, seed 0, `dists2map` Gaussian sigma=4).
- **SAM model** Frozen Meta Segment Anything `vit_b` (`sam_vit_b_01ec64.pth`). Colorful full-image visualization uses `SamAutomaticMaskGenerator(points_per_side=24, pred_iou_thresh=0.80, stability_score_thresh=0.86, min_mask_region_area=80)`.
- **Tuning vs held-out protocol (zero GT leakage at inference)** Because MVTec AD `train/` contains only normal images (no defective images), we sampled 10 spread-out defective images per category from `test/`: the first **2 images** tuned both SAM's config (18 prompted configs across `q_thresh`, zoom `pad_factor`, and `prompt_mode`, plus 3 `auto_sam` thresholds) and the baseline raw AnomalyDINO relative threshold `q in {0.35..0.75}`; the frozen winner for each was evaluated strictly on the **8 held-out defective images**. At inference, SAM receives only prompts derived from the AnomalyDINO map and never sees ground-truth masks.
- **Code** [jobs/mvtec_visuals_and_sam_tune.py](../../jobs/mvtec_visuals_and_sam_tune.py) (Part B, commit `54eec43`).

## 4. Runs and hardware

- Slurm job `13634` (`prod10`, A100 MIG `1g.10gb`, 4 CPUs, 14 GB RAM, 45 min limit). Total wall time for Part A (shot comparisons + OpenCLIP diagnosis) and Part B (5-category SAM tuning + colorful renders): **10 m 44 s** (`COMPLETED`).
- Outputs backed up to DGX HOME `~/anomalydino/results/mvtec-vis-sam-13634/` and pulled to Mac `results/mvtec-vis-sam-13634/`.

## 5. Results

### 5.1 Per-category held-out binary segmentation results (2 tune -> 8 held-out images)

| Category | Best SAM strategy (tuned on 2 images) | Tune IoU (SAM vs Raw) | Held-out 8-img SAM IoU / F1 | Held-out 8-img Raw IoU / F1 | Δ IoU (pp) | Δ F1 (pp) |
|---|---|---:|---:|---:|---:|---:|
| tile | `multi_point` (`q=0.45`, full image) | 80.2% vs 42.5% | **84.2% / 91.0%** | 22.9% / 35.9% | **+61.3** | **+55.2** |
| screw | `auto_sam` (`rel=0.40`) | 19.4% vs 16.1% | **37.3% / 42.0%** | 25.0% / 36.8% | **+12.3** | **+5.2** |
| leather | `box_only` (`q=0.45`, full image) | 87.4% vs 30.8% | **43.8% / 55.2%** | 33.4% / 48.2% | **+10.4** | **+7.1** |
| bottle | `multi_point` (`q=0.60`, full image) | 50.8% vs 68.8% | 67.1% / 78.1% | **72.1% / 83.6%** | -5.0 | -5.5 |
| grid | `box_only` (`q=0.60`, full image) | 18.9% vs 46.5% | 35.6% / 48.0% | **46.4% / 62.6%** | -10.8 | -14.6 |
| **Mean (5 categories)** | per-category | | **53.6% / 62.9%** | **40.0% / 53.4%** | **+13.6** | **+9.5** |

### 5.2 Visual held-out validation sheets (Raw photo first, colorful SAM, binary masks)

Each sheet shows 5 held-out defective images with: (1) raw unannotated photo, (2) ground-truth mask, (3) AnomalyDINO 1-shot `inferno` heatmap, (4) colorful full-image SAM segmentation, (5) tuned SAM binary mask (green = TP, red = FP, blue = FN), and (6) raw thresholded AnomalyDINO mask.

- **Tile (big SAM win, +61.3 pp IoU):**
  ![Tile held-out SAM validation](sam_tuned_tile.jpg)
- **Screw (auto-SAM win +12.3 pp IoU, with visible failure mode on row 3):**
  ![Screw held-out SAM validation](sam_tuned_screw.jpg)
- **Leather (+10.4 pp IoU, strong on color/poke, noisy on subtle folds):**
  ![Leather held-out SAM validation](sam_tuned_leather.jpg)
- **Bottle (-5.0 pp IoU, sharp on small breaks up to 92.0% IoU, splits on reflections in large breaks):**
  ![Bottle held-out SAM validation](sam_tuned_bottle.jpg)
- **Grid (-10.8 pp IoU, SAM segments empty mesh holes rather than broken wires):**
  ![Grid held-out SAM validation](sam_tuned_grid.jpg)

## 6. Observations

- **Tile is a textbook SAM win.** On held-out `tile` images, SAM reaches **85.3% IoU** on thin three-way cracks (`crack/016` vs 29.7% raw), **93.7% to 97.2% IoU** on glue strips (`glue_strip/007`, `015` vs 21.5% to 36.1% raw), and **77.8% IoU** on `gray_stroke/005` (vs 27.1% raw). Full-image `multi_point` prompting lets SAM trace thin cracks and fill translucent strips cleanly without hollow centers.
- **Screw reveals two distinct SAM failure modes (essential for the final report):**
  1. **Fundamental limit on missing-part defects (`manipulated_front/022`, row 1, 8.0% IoU):** When the tip of the screw is missing, the ground-truth defect mask sits over empty gray background where the tip should have been. SAM can only segment visible pixel boundaries that exist in the photo, so it fundamentally cannot segment an absent part (the same limit applies to missing transistor leads or missing cable wires).
  2. **Whole-object false positive in `auto_sam` (`scratch_head/020`, row 3, 2.5% IoU):** `auto_sam` keeps every SAM mask covering `< 45%` of the image whose mean AnomalyDINO score exceeds `median + 0.40 * (peak - median)`. Because this screw occupies only ~8% of the frame (well under 45%) and had a noisy AnomalyDINO heatmap along its body, the whole-screw SAM mask crossed the `0.40` threshold and got flagged entirely in red. On clean scratch rows (`scratch_head/009`, `scratch_neck/007`, `018`), `auto_sam` isolated only the scratch mask and jumped from 41.5% to 51.4% raw IoU up to **86.8% to 93.2% IoU**. Fix for future work: reject masks covering the entire foreground object (cap mask area relative to the object, or pick the highest-contrast smallest child mask when SAM masks are nested).
- **Why zoomed crops did not win over full-image SAM.** Across all 4 prompted categories, `pad_factor=0.0` (full-image SAM) beat zoomed crops (`2.2` or `3.5`) on the tuning split because SAM benefits from global background context to separate defects from normal object structure.
- **Why SAM fails on `grid` and large `bottle` breaks.** Column 4 on `grid` shows SAM carving the image into ~145 colorful background diamond holes; prompting a broken wire makes SAM select an adjacent diamond hole instead of the wire, and single-hotspot prompting misses a second separated break (`bent/010`, `broken/003`). On `grid/glue/006` (a solid blob filling a hole), SAM still wins (**77.5% vs 53.5% IoU**).

## 7. Conclusion

Per-category SAM ViT-B tuning substantially improves binary defect segmentation on held-out images (**53.6% vs 40.0% mean IoU**, **+13.6 pp**; **+61.3 pp on `tile`**, **+12.3 pp on `screw`**, **+10.4 pp on `leather`**), while revealing clear category-dependent limits (`grid` wire mesh and specular `bottle` reflections perform better with AnomalyDINO's thresholded map directly). Use SAM selectively on categories where defects correspond to visually segmentable surfaces, cracks, or regions, and cap maximum mask area to prevent whole-object false positives.

## 8. Next steps

- Add a maximum-region-area cap (`< 5%` to `15%` depending on category) to `auto_sam` and test multi-hotspot prompting (prompting every disconnected anomaly hotspot, not only the single peak) for multi-defect images like `grid` and `bottle`.
- Extend the per-category binary IoU evaluation to all 15 MVTec AD categories and include normal-image false-positive gating via AnomalyDINO's image-level anomaly score.

## 9. Files

- [Machine-readable SAM tuning and held-out per-image results](sam_tuning_results.json)
- Held-out visual sheets: [tile](sam_tuned_tile.jpg), [screw](sam_tuned_screw.jpg), [leather](sam_tuned_leather.jpg), [bottle](sam_tuned_bottle.jpg), [grid](sam_tuned_grid.jpg)
- [Runner script](../../jobs/mvtec_visuals_and_sam_tune.py) (Part B)
- [Previous full-dataset soft-modulation study (EXP-007)](../2026-12-12_mvtec-ad-sam-refinement/REPORT.md)
- [Chronological index](../../EXPERIMENTS.md)
