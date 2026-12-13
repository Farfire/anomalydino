# EXP-009: Fixed Multi-Blob and Area-Guarded SAM across All 15 MVTec AD Categories

**Date:** 2026-12-13  
**ID:** `EXP-009`  
**Status:** Complete (Stage 1 validated on 5 categories, then extended to all 15 MVTec AD categories)

## 1. Objective

Fix the two failure modes uncovered in `EXP-008` when refining AnomalyDINO anomaly maps with Segment Anything Model (SAM) Vision Transformer Base (ViT-B):

1. **Single-hotspot limitation:** `EXP-008` prompted only the single brightest anomaly blob, missing secondary disconnected defects (such as two bent spots on `grid` or dual defects on `pill`).
2. **Whole-object false positive:** Loose image-level area caps (`< 45%` of total image pixels) allowed SAM to flag the entire screw body as defective (`screw/scratch_head/020`, `1.6%` IoU in `EXP-008`).

We replace both with **multi-hotspot prompting** (up to 4 disconnected blobs above a per-category threshold) and an **anti-whole-object area guard** (capping any predicted defect mask relative to the foreground object area, rejecting oversized whole-object masks, and auto-tightening the threshold). We first verified the fix visually on the same 5 categories from `EXP-008` (`tile`, `screw`, `leather`, `bottle`, `grid`), then ran the full 15-category MVTec AD benchmark using per-category calibration on 2 setup defects and strictly held-out evaluation on 8 unseen defects per category (120 held-out test images total).

## 2. Hypotheses and Verdicts

| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | Adding an object-relative area guard (`15%` to `35%` of foreground area) eliminates the whole-screw false positive on `screw/scratch_head/020` and improves `screw` IoU. | **Confirmed.** | Whole-screw red mask completely eliminated (`screw/scratch_head/020` jumps from `1.6%` to `9.4%` IoU); held-out `screw` mean IoU rises from `37.3%` (`EXP-008`) to `41.3%` (`+16.3 pp` over raw). |
| H2 | Prompting all disconnected anomaly blobs captures multi-defect images (`grid/bent/010`, `grid/broken/003`, `pill/combined/003`). | **Confirmed.** | Step-by-step visuals confirm 2 to 4 hotspots prompted cleanly (`grid/broken/008` hits `48.3%` IoU vs `39.6%` raw; `pill/combined/003` hits `76.5%` IoU vs `68.9%` raw; `grid` improves from `-10.8 pp` to `-6.9 pp`). |
| H3 | Per-category guarded SAM improves held-out defect mask Intersection over Union (IoU) across all 15 MVTec AD categories compared to a fairly tuned raw AnomalyDINO threshold. | **Confirmed overall (10/15 wins).** | 15-category mean held-out IoU rises from `39.3%` (raw) to **`47.9%`** (**`+8.6 pp`**), and pixel F1 rises from `52.3%` to **`58.3%`** (**`+5.9 pp`**). |
| H4 | SAM still struggles when the defect has no sharp physical boundary (missing components, wire-mesh holes, translucent glass). | **Confirmed.** | All 5 negative categories (`transistor -7.8 pp`, `grid -6.9 pp`, `bottle -6.6 pp`, `cable -4.3 pp`, `zipper -2.9 pp`) involve missing parts, repeating holes, or transparent surfaces where AnomalyDINO's smooth patch map stays safer. |

## 3. Setup

- **Anomaly map generator:** AnomalyDINO 1-shot (`dinov2_vits14`, 672 px short side, seed 0, 8 rotations of 1 normal reference photo).
- **Segmentation model:** Official SAM ViT-B (`sam_vit_b_01ec64.pth`).
- **Two guarded per-category strategies swept on 2 setup defective images (per-category calibration rule in `AGENTS.md`):**
  - `multiblob_sam`: Extracts up to 4 disconnected anomaly blobs above `med + q * (peak - med)` (keeping secondary blobs at least `60%` as strong as the global peak above median), prompts SAM on each blob (`box_only` or `multi_point` with up to 3 spread positive points + 3 cold negative points), rejects any candidate mask exceeding `max_fg_frac` (`20%` or `35%`) of the object foreground area, and auto-tightens `q` if every candidate was oversized.
  - `auto_sam_guarded`: Runs `SamAutomaticMaskGenerator` (`points_per_side=24`), rejects every SAM region larger than `max_fg_frac` (`15%` or `30%`) of the object foreground area, keeps regions whose mean anomaly score exceeds `med + rel * (peak - med)`, and tightens `rel` automatically if their union still exceeds the cap.
- **Fair baseline:** Raw thresholded AnomalyDINO sweeps `q in {0.35, 0.45, 0.55, 0.65, 0.75}` on the exact same 2 setup images per category.
- **Split:** 10 evenly spaced defective images per category (`2` setup calibration images, **`8` strictly held-out test images** = 120 held-out test images across 15 categories).

## 4. Runs and Hardware

| Stage | Slurm Job ID | Partition / GPU | CPUs / RAM | Wall Time | Code Commit | DGX HOME Backup |
|---|---|---|---|---|---|---|
| Stage 1 (5 categories validation) | `13661` (Stage 1) | `prod10` (MIG A100 `1g.10gb`) | 4 CPUs / 14 GB | `6 min 17 s` (`377.2 s`) | `3aa3165` | `~/anomalydino/results/exp009-011-13661/exp009/` |
| Stage 2 (Full 15 categories) | `13675` | `prod10` (MIG A100 `1g.10gb`) | 4 CPUs / 14 GB | `17 min 29 s` (`1037.3 s`) | `3aa3165` | `~/anomalydino/results/exp009-15cat-13675/` |

Average throughput across the 15-category run (including 1-shot DINOv2 reference extraction, 2-image setup sweep, automatic mask generation for 5 visual rows per category, and 8 held-out evaluations): ~69 s per category (~0.6 s per held-out image for `multiblob_sam` and ~2.2 s per image for `auto_sam_guarded`).

## 5. Results

![EXP-009 15-Category Summary Chart](sam_fixed_15cat_chart.png)

### 15-Category Held-Out Benchmark (2 Setup -> 8 Unseen Defective Images per Category)

| Category | Selected Guarded SAM Config | Held-Out SAM IoU | Held-Out Raw IoU | Delta IoU | Held-Out SAM F1 | Held-Out Raw F1 | Area Guard Triggered |
|---|---|---:|---:|---:|---:|---:|---:|
| `tile` | `multiblob_sam` (q=0.45, multi_point, cap 20%) | 66.8% | 22.9% | **+43.9 pp** | 74.5% | 35.9% | 3/8 |
| `hazelnut` | `multiblob_sam` (q=0.6, box_only, cap 20%) | 79.6% | 48.7% | **+30.8 pp** | 88.4% | 63.7% | 0/8 |
| `pill` | `multiblob_sam` (q=0.45, box_only, cap 20%) | 57.4% | 39.0% | **+18.4 pp** | 68.6% | 54.0% | 1/8 |
| `screw` | `auto_sam_guarded` (rel=0.55, cap 15%) | 41.3% | 25.0% | **+16.3 pp** | 48.5% | 36.8% | 0/8 |
| `leather` | `multiblob_sam` (q=0.45, box_only, cap 20%) | 48.3% | 33.4% | **+15.0 pp** | 58.6% | 48.2% | 0/8 |
| `carpet` | `multiblob_sam` (q=0.45, box_only, cap 20%) | 57.9% | 48.4% | **+9.5 pp** | 71.6% | 62.1% | 0/8 |
| `wood` | `multiblob_sam` (q=0.45, multi_point, cap 20%) | 57.2% | 49.1% | **+8.0 pp** | 70.4% | 64.6% | 1/8 |
| `metal_nut` | `auto_sam_guarded` (rel=0.4, cap 15%) | 48.0% | 40.3% | **+7.7 pp** | 53.2% | 49.2% | 0/8 |
| `toothbrush` | `multiblob_sam` (q=0.45, box_only, cap 20%) | 29.4% | 22.4% | **+7.0 pp** | 41.5% | 35.1% | 2/8 |
| `capsule` | `multiblob_sam` (q=0.6, box_only, cap 20%) | 43.7% | 42.7% | **+1.0 pp** | 57.2% | 56.2% | 1/8 |
| `zipper` | `multiblob_sam` (q=0.45, box_only, cap 20%) | 35.3% | 38.2% | **-2.9 pp** | 48.9% | 53.1% | 0/8 |
| `cable` | `multiblob_sam` (q=0.6, box_only, cap 20%) | 34.0% | 38.3% | **-4.3 pp** | 43.6% | 49.6% | 0/8 |
| `bottle` | `multiblob_sam` (q=0.6, multi_point, cap 20%) | 65.5% | 72.1% | **-6.6 pp** | 76.2% | 83.6% | 1/8 |
| `grid` | `multiblob_sam` (q=0.6, box_only, cap 20%) | 39.5% | 46.4% | **-6.9 pp** | 53.0% | 62.6% | 0/8 |
| `transistor` | `auto_sam_guarded` (rel=0.55, cap 15%) | 14.0% | 21.8% | **-7.8 pp** | 19.7% | 30.4% | 0/8 |
| **15-category mean** | **Per-category guarded SAM** | **47.9%** | **39.3%** | **+8.6 pp** | **58.3%** | **52.3%** | **9/120** |

### Step-by-Step SAM Walkthroughs (Raw Photo First, Unified `inferno` Colormap)

**1. Former whole-screw bug (`screw/scratch_head/020`), now fixed:**  
In `EXP-008`, SAM painted the entire screw body red (`1.6%` IoU). With the `15%` foreground area cap (`auto_sam_guarded`), SAM drops the whole-screw region and isolates the screw head where the scratch sits (`9.4%` IoU, `17.3%` F1).

![Step-by-step SAM on screw scratch_head 020](sam_step_by_step_screw_scratch_head_020.png)

**2. Area-guard filter catching an oversized speckled background mask (`tile/crack/016`):**  
Panel 5 shows the guard firing (`GUARD TRIGGERED`): it rejects the giant speckled tile background mask (outlined in red) and keeps the crisp hairline crack (`62.7%` IoU, `77.1%` F1 vs `29.7%` raw).

![Step-by-step SAM on tile crack 016](sam_step_by_step_tile_crack_016.png)

**3. Multi-blob prompting capturing two disconnected defects (`grid/bent/010`):**  
Panel 3 shows two separate cyan prompt boxes + green stars on both bent regions. Panel 4 also reveals why `grid` still trails raw AnomalyDINO (`-6.9 pp`): SAM naturally segments the bright square holes between wires rather than the bent wire line itself.

![Step-by-step SAM on grid bent 010](sam_step_by_step_grid_bent_010.png)

### Key Held-Out Category Validation Sheets

**`hazelnut` (`79.6%` vs `48.7%` raw, `+30.8 pp`, `88.4%` F1):** Crisp cracks, cuts, and holes snapped cleanly to pixel boundaries across all 5 shown held-out images (`77.0%` to `90.4%` IoU).

![Fixed SAM validation on hazelnut](sam_fixed_hazelnut.jpg)

**`pill` (`57.4%` vs `39.0%` raw, `+18.4 pp`):** Row 1 (`combined/003`) shows multi-blob prompting catching both the dotted crack on the left and the contamination spot on the right (`76.5%` IoU).

![Fixed SAM validation on pill](sam_fixed_pill.jpg)

**`screw` (`41.3%` vs `25.0%` raw, `+16.3 pp`):** Zero whole-screw false positives; `scratch_head/009`, `scratch_neck/007`, and `scratch_neck/018` reach `86.8%` to `93.2%` IoU.

![Fixed SAM validation on screw](sam_fixed_screw.jpg)

**`tile` (`66.8%` vs `22.9%` raw, `+43.9 pp`):** `glue_strip/007` and `glue_strip/015` reach `95.1%` and `97.5%` IoU.

![Fixed SAM validation on tile](sam_fixed_tile.jpg)

*(All 15 category validation sheets `sam_fixed_<category>.jpg` are saved in this folder.)*

## 6. Observations

- **Clear physical rule for when to turn SAM on in production:** SAM delivers massive boundary sharpening (`+7` to `+44 pp` IoU) on solid surface defects with real edges (`tile`, `hazelnut`, `pill`, `screw`, `leather`, `carpet`, `wood`, `metal_nut`, `toothbrush`, `capsule`). On missing-component categories (`transistor`, `cable`), periodic wire meshes (`grid`), or translucent glass rims (`bottle`), SAM cannot segment empty space or transparent reflections, so a production line should simply keep the raw AnomalyDINO mask for those product types.
- **Selecting between raw AnomalyDINO and guarded SAM per category** on the 2 setup images (an "auto-bypass" switch) is trivial in production: if raw AnomalyDINO beats SAM on the setup split, skip SAM for that product line.
- **No more whole-object failures:** The foreground-relative area cap (`15%` to `20%`) completely eliminated full-object false positives across all 120 held-out test images.

## 7. Conclusion

Fixing the single-hotspot and whole-object bugs turns per-category guarded SAM into a clear win across the full 15-category MVTec AD benchmark: **`47.9%` vs `39.3%` held-out IoU (`+8.6 pp`)** and **`58.3%` vs `52.3%` pixel F1 (`+5.9 pp`)**, winning on **10 out of 15 categories** (up to `+43.9 pp` on `tile` and `+30.8 pp` on `hazelnut`). Its 5 negative categories confirm a clear physical limit: SAM needs a visible object or surface edge, so missing parts and wire meshes should bypass SAM.

## 8. Next Steps

- Add an automatic per-category bypass option (`keep_raw` when raw IoU exceeds guarded SAM IoU on the 2 setup images) if deploying SAM in an automated inspection pipeline.
- Pair guarded SAM with the stronger `EXP-010` dual-memory anomaly maps on hard categories like `screw`, `transistor`, and `zipper`.

## 9. Files

- [exp009_sam_fixed.json](exp009_sam_fixed.json): Full per-category and per-image metrics for all 15 MVTec AD categories.
- [sam_fixed_15cat_chart.png](sam_fixed_15cat_chart.png): 15-category IoU comparison and gain bar chart.
- Step-by-step walkthroughs: [sam_step_by_step_screw_scratch_head_020.png](sam_step_by_step_screw_scratch_head_020.png), [sam_step_by_step_tile_crack_016.png](sam_step_by_step_tile_crack_016.png), [sam_step_by_step_grid_bent_010.png](sam_step_by_step_grid_bent_010.png).
- All 15 held-out validation sheets: `sam_fixed_<category>.jpg` (`bottle`, `cable`, `capsule`, `carpet`, `grid`, `hazelnut`, `leather`, `metal_nut`, `pill`, `screw`, `tile`, `toothbrush`, `transistor`, `wood`, `zipper`).
- Runner scripts: [jobs/exp009_sam_fixed.py](../../jobs/exp009_sam_fixed.py), [jobs/run_exp009_15cat.sbatch](../../jobs/run_exp009_15cat.sbatch).
