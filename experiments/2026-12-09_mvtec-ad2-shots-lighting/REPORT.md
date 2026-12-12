# EXP-002: AnomalyDINO on MVTec AD 2: reference images, lighting conditions, DINOv3

| Field | Value |
|---|---|
| ID | EXP-002 |
| Dates | 2026-12-07 (data), 2026-12-08 (1-shot job 13162, 4/16-shot seed 0 job 13285), night of 2026-12-08 to 09 (work queue: seeds 1-2, 2/8/32-shot, DINOv3, memory-light evaluation) |
| Status | **Done** |
| Roadmap item | Lighting robustness on MVTec AD 2; number of reference images; DINOv3 vs DINOv2 |
| Author | Fabian Arfire, run by a coding agent |

## 0. Answers at a glance
Common to every row unless stated: **method** AnomalyDINO (official code, commit `dd35b0f`): frozen backbone, no training; every test patch is compared with all patches of the reference (normal training) images by cosine distance to the nearest neighbor (k = 1, faiss); image score = mean of the top 1% patch distances; pixel map = patch distances upsampled and smoothed. **Data**: MVTec AD 2 `test_public` (the only split with public ground truth): 8 categories, 184 regular-light test images (1,084 over all conditions); references taken from `train` (regular light only). **Seeds**: 0, 1, 2 (disjoint reference images). **Numbers**: mean over the 8 categories, then mean ± std over the 3 seeds; image AUROC = detection, AU-PRO 5% = localization (section 3).

| # | Question | Answer | Exactly what was run | Compute |
|---|---|---|---|---|
| 1 | Do more reference images help? | **Up to 4 only.** Image AUROC 1 → 67.7, 2 → 70.0, **4 → 72.6**, 8 → 71.3, 16 → 72.1, 32 → 70.9, all → 71.6. AU-PRO 5% keeps rising slowly: 37.6 → 41.1 (4) → 42.9 (32) → 43.2 (all). | DINOv2 ViT-S/14, 448 px, references 1/2/4/8/16/32 × 3 seeds, plus "all" (137 to 432 images per category, 1 deterministic run, rotation augmentation off). Regular light only, 8 categories, 184 test images. 144 units. | 1 ref: job 13162 (full A100 80 GB, ~4 h, all lightings). 4/16 refs seed 0: job 13285 (full A100, 3 h 59 min). Rest: 4 × MIG 1g.10gb slices overnight, 103 min of summed inference time (32 refs dominates: exact CPU search, 4.4 s/image). "All": job 13363, MIG 3g.40gb, 20 min. |
| 2 | Are 16 references worse than 4? | **No.** 16 minus 4 = −0.5 ± 1.7 (standard error) under regular light; within ±1.4 under every lighting. The seed-0 gap (72.5 vs 75.2) was chance in which references were drawn. | Same model and resolution, 4 and 16 references × 3 seeds × all 47 category × lighting objects (1,084 test images per seed). Paired by category and seed. | Inside rows 1 and 3. |
| 3 | Does lighting hurt? | **A little.** Paired with regular light on the same 7 categories (4 refs): overexposed −0.6, underexposed +1.1, shift_1 −2.0, shift_2 −2.5, shift_3 −3.8 image AUROC. | DINOv2, 448 px, 1/4/16 refs × 3 seeds on all 6 conditions. Comparison restricted to the 7 categories that have all six conditions (fruit_jelly has no shift_2/3; vial's shift_4 left out), each condition vs regular for the same category and seed. 156 inference units + 195 re-evaluations. | 1 ref from job 13162; 4/16 refs: 4 × 1g.10gb slices, 52 min summed inference. |
| 4 | Is DINOv3 better? | **No.** −3.5 to −4.6 image AUROC and **−11 to −14 AU-PRO 5%** at 1, 4 and 16 refs. Slightly more robust to lighting, from a lower level. | DINOv3 ViT-S/16 (`timm` `vit_small_patch16_dinov3.lvd1689m`) at 512 px, so the same 32 patches per short side as DINOv2 at 448 px. 1 ref: regular × 3 seeds; 4 refs: all 47 objects × 3 seeds; 16 refs: regular × 3 seeds + other lightings seed 0. 228 units. | 4 × 1g.10gb slices, 83 min summed inference (0.36 to 0.59 s/image). |
| 5 | Does higher resolution help? | **For localization, not detection.** AU-PRO 5%: 41.1 (448) → 43.1 (672) → 46.7 (896) → 47.6 (1120); fabric 19 → 58. Image AUROC stays 70.7 to 73.4 (noise). | DINOv2, 4 refs × 3 seeds, regular light, 8 categories, short side 672/896/1120 px (48/64/80 patches). 72 units. | Jobs 13367/13370/13372, MIG 3g.40gb, 04:25 to 06:50; 0.54/1.03/2.21 s/image. |
| 6 | Does rotation augmentation matter? | **No** (about 1 point, within noise). | DINOv2, 448 px, 4 and 16 refs × 3 seeds, regular, `agnostic` (8 rotations of the references) vs `force_no_mask_no_rotation`. 48 units. | Job 13366, MIG 3g.40gb, 24 min. |
| 7 | Is "mean of top 1%" the best image score? | **Not in general.** Top 0.1% or max gains +1.3 to +3.4 image AUROC on MVTec AD 2 (best 76.8 at 672 px), but **loses 1.5** on MVTec AD. Chosen after seeing test results, so optimistic. | Post-hoc on the 616 saved patch-distance maps of rows 1 and 5 (no new inference); held-out check on the EXP-001 MVTec AD maps (job 12971, 15 categories, 3 seeds). | Job 13374 (CPU only), a few minutes. |
| 8 | Can the PRO evaluation run on a small GPU slice? | **Yes.** Streaming histogram version, results identical to the official code (to 1e-7), RAM 55 GB → 0.3 to 0.45 GB, 7 to 12 s per object. | Synthetic data + 3 real objects compared with the official `compute_pro` (jobs 13329/13330). | 1g.10gb slice. |

## 1. Objective
Measure how well AnomalyDINO (frozen DINOv2, nearest-neighbor patch matching, no training) works on **MVTec AD 2**, a harder dataset with tiny defects and 6 lighting conditions, and answer three questions:
1. Does it hold up under **changed lighting**?
2. Do **more reference (normal) images** help? A 1-seed run suggested that 16 references were *worse* than 4.
3. Is **DINOv3** a better backbone than DINOv2 here?

## 2. Hypotheses
| ID | Hypothesis | Verdict |
|---|---|---|
| H1 | 16 references score lower than 4 (seed-0 result: 72.5 vs 75.2 image AUROC). | ❌ **Rejected.** Over 3 seeds, 16 minus 4 = −0.5 ± 1.7 (standard error) under normal light, and within ±1.4 under every lighting condition. The seed-0 gap was noise from the choice of reference images. |
| H2 | More references keep improving detection, as on MVTec AD. | ⚠️ **Only up to 4.** Image AUROC rises from 67.7 (1) to 72.6 (4), then plateaus (71 to 72 for 8, 16, 32 and even **all 137 to 432 training images: 71.6**). Localization (AU-PRO 5%) keeps rising slowly: 37.6 → 41.1 → 42.9 → 43.2 (all). |
| H3 | Lighting changes hurt AnomalyDINO strongly. | ❌ **Rejected.** On the same 7 categories, paired with normal light: brightness changes cost 0 to 1 point, the colored/directional shifts 1 to 4 points (worst: shift_3, −3.8 at 4 references). |
| H4 | DINOv3 beats DINOv2. | ❌ **Rejected.** DINOv3-S/16 is 3.5 to 4.6 points lower on image AUROC and **11 to 14 points lower on AU-PRO 5%** at every reference count. It is slightly more robust to lighting, but from a lower level. |
| H5 | The low scores are caused by a code bug. | ❌ **Rejected** (2026-12-08 investigation). The defects are tiny relative to a model patch, and normal images vary more than defects (section 6). |

## 3. Setup
| Item | Value |
|---|---|
| Method | AnomalyDINO, official code [dammsi/AnomalyDINO](https://github.com/dammsi/AnomalyDINO) commit `dd35b0f`, `run_anomalydino.py` |
| Backbones | DINOv2 ViT-S/14 at 448 px (32 patches on the short side); DINOv3 ViT-S/16 at 512 px (`timm` `vit_small_patch16_dinov3.lvd1689m`, also 32 patches) |
| Preprocessing | `agnostic` on a custom dataset = rotation augmentation of the references, no masking |
| Scoring | nearest neighbor (k = 1), cosine distance, image score = mean of the top 1% patch distances |
| References ("shots") | 1, 2, 4, 8, 16, 32 normal training images; seed k takes training images k·n to (k+1)·n−1 (disjoint between seeds); seeds 0, 1, 2 |
| Dataset | MVTec AD 2 `test_public` (the only split with public masks): 8 categories, 47 category × lighting objects, 19 to 27 test images per object (1,084 in total). Lighting: regular, overexposed, underexposed, shift_1 to shift_3 (fruit_jelly has no shift_2/shift_3), shift_4 (vial only) |
| Metrics | Image AUROC (detection), AU-PRO up to 30% FPR (as in EXP-001) and up to **5% FPR** (MVTec AD 2 benchmark limit), pixel AUROC. Per seed, average over categories; then mean ± std over seeds |

AU-PRO is the normalized area under the per-region-overlap curve:

$$
\text{AU-PRO}_{\ell} = \frac{1}{\ell}\int_{0}^{\ell} \mathrm{PRO}(\mathrm{FPR}^{-1}(f))\, df,
\qquad
\mathrm{PRO}(t) = \frac{1}{K}\sum_{k=1}^{K} \frac{|\{p \in C_k : s(p) > t\}|}{|C_k|}
$$

| Symbol | Meaning |
|---|---|
| $t$ | threshold on the pixel anomaly score $s(p)$ |
| $C_k$ | the $k$-th connected defect region, over all test images of the object; $K$ regions in total |
| $\mathrm{FPR}(t)$ | share of all normal pixels of all test images with $s(p) > t$ |
| $\ell$ | integration limit on the FPR: 0.30 (common) or 0.05 (MVTec AD 2) |

In words: for each threshold, the average fraction of every defect region that is flagged, integrated while the false-positive rate stays below the limit. One threshold is shared by all test images, so the curve needs information from every image at once.

### 3.1 The lighting conditions of MVTec AD 2
Source: the MVTec AD 2 paper ([arXiv 2503.21622](https://arxiv.org/abs/2503.21622)), Sections III-B, III-C, III-E and Tables V and VI. Quotes are verbatim.

- **Same scene, only the light changes.** "When varying the lighting condition, all other parameters such as the position of the object or the camera parameters (apart from the exposure time) were kept constant." In `test_public`, file `000_regular.png`, `000_overexposed.png`, ... of a category show the same physical scene.
- **Training uses regular light only**: "The training data consists of scenes acquired with regular lighting only".
- **Over- and underexposure** are a camera setting, not a different lamp: "brighter or darker than the images seen during training" "by adjusting the exposure time accordingly." The Figure 3 caption calls them "minor over- and underexposure".
- **shift_1 to shift_3** add LED spotlights to the regular light: "we varied the exposure time and installed additional light sources that are used in combination with the regular lighting". Effects named in the Figure 3 caption: "reflections (Vial), uneven illumination (Wall Plugs), or slight changes in color temperature (Rice, Walnuts)".
- **shift_4** (vial only) exists in the data but is not described in the paper.
- Per category (Section III-E, Table VI; B = bar light, F = flat light, R = ring light, S = spotlight). Reading of Table VI: its four value columns are regular (also used for over/under), shift_1, shift_2, shift_3.

| Category | Regular light (paper) | shift_1 | shift_2 | shift_3 | Camera (from the images) |
|---|---|---|---|---|---|
| can | "A large bar light ... from above", white paper behind for diffuse light | B + S1 | B + S2 | B + S1 + S2 | color |
| fabric | "a flat light that illuminates the fabric piece from above" | F + S1 | F + S2 | F + S1 + S2 | color |
| fruit_jelly | flat light as back light + front spotlight (F + S1) | F + S1 + S2 | none | none | color |
| rice | "a large flat light, ensuring that no disturbing shadows occur" | F + S1 | F + S2 | F + S1 + S2 | color |
| sheet_metal | "dark field illumination with a low angle of incidence ... using a ring light" (R1) | R2 | R2 | R2 | grayscale |
| vial | "a flat light as back light illumination" | F + S1 | F + S2 | F + S3 | grayscale |
| wallplugs | "illuminated from above using a large flat light" | F + S1 | F + S2 | F + S1 + S2 | grayscale |
| walnuts | flat light "along with two additional LED spotlights" | F + S1 | F + S2 | F + S1 + S2 | color |

For sheet_metal, the second ring light R2 sits at a steeper angle and the three shifts use three exposure times ("both ring lights deploy three distinct exposure times"). The paper gives no spotlight positions, colors or distances.

![Same scene under every lighting](ad2_lighting_grid.jpg)

*Real images: one normal `test_public` scene per category (rows) under each condition (columns), downscaled. Look at rice and walnuts turning warmer (yellow) under the shifts, wallplugs getting darker and uneven under shift_2/3, and how small the over/under change is.*

![Light setups](ad2_lighting_setups.png)

*Schematic, not to scale. Main light types and which lights are on per condition come from Table VI of the paper; the spotlight positions are drawn for illustration only because the paper does not give them.*

Measured on the thumbnails above (mean gray level 0 to 255, and red/blue ratio in brackets; grayscale cameras have ratio 1.00):

| Category | regular | overexposed | underexposed | shift_1 | shift_2 | shift_3 |
|---|---|---|---|---|---|---|
| can | 143 (1.47) | 150 (1.51) | 135 (1.43) | 148 (1.50) | 146 (1.49) | 157 (1.54) |
| fabric | 115 (0.91) | 126 (0.91) | 104 (0.91) | 118 (0.96) | 112 (0.99) | 114 (1.02) |
| fruit_jelly | 222 (1.19) | 226 (1.20) | 218 (1.18) | 223 (1.21) | none | none |
| rice | 151 (1.03) | 170 (1.03) | 132 (1.03) | 134 (1.14) | 141 (1.10) | 141 (1.18) |
| sheet_metal | 50 | 59 | 42 | 53 | 60 | 45 |
| vial | 207 | 214 | 185 | 208 | 209 | 207 |
| wallplugs | 59 | 65 | 53 | 49 | 35 | 41 |
| walnuts | 48 (1.47) | 57 (1.48) | 37 (1.48) | 43 (1.66) | 49 (1.79) | 41 (1.89) |

Over/underexposure changes brightness by about ±10%; the shifts change color (rice, walnuts: warmer), local brightness (wallplugs: up to −40%) and reflections, which matches the larger drop under shift_1 to shift_3 in section 6.3.

## 4. Memory-light evaluation (engineering result)
**Problem.** The official evaluation (`src/post_eval.py::compute_pro`, adapted from MVTec's reference script) stacks every full-resolution anomaly map of an object into one array (~110 million pixels on MVTec AD 2, images up to 4224 × 1056), builds two more arrays of that size (8 bytes per pixel for the overlap weights), argsorts all pixels and keeps sorted copies and cumulative sums; scikit-learn's pixel AUROC and F1 sort another full copy. Peak RAM was **~55 GB** (job 13162), so it ran only on a full A100 node, and a 1g.10gb slice (15 GB RAM) was killed (job 13313). This is a scaling problem of an exact, simple method written for 1-megapixel MVTec AD images, not a wrong metric.

**Fix** ([`jobs/ad2_eval_stream.py`](../../jobs/ad2_eval_stream.py)). Stream the images twice: pass 1 finds the global score range; pass 2 adds each image to fixed-size histograms (2^20 bins) of normal pixels, defect pixels and region-overlap weights. The curves are cumulative sums of the histograms. Memory = one image + a few histograms, independent of the test-set size.

| Check (job 13329/13330, 1g.10gb slice) | Old | New |
|---|---|---|
| Synthetic data, AU-PRO 5% / 30% | 0.99999999999997 | identical to 1e-13 |
| vial__regular AU-PRO 30% / pixel AUROC / pixel F1 | 0.935511 / 0.942978 / 0.330524 | 0.935511 / 0.942978 / 0.330524 |
| can__regular | 0.347365 / 0.724264 / 0.001081 | 0.347365 / 0.724264 / 0.001081 |
| fabric__shift_3 | 0.483673 / 0.975664 / 0.418653 | 0.483673 / 0.975664 / 0.418652 |
| **Peak RAM per object** | **~55 GB** | **0.3 to 0.45 GB** |
| Time per object | minutes (sort) | 7 to 12 s |

This turned a ~4 h full-A100 job into ~45 to 80 s units that run on the small 1g.10gb slices.

## 5. Runs and hardware
| Run | Jobs | Hardware | Wall time | Content |
|---|---|---|---|---|
| 1-shot, 3 seeds | 13162 | full A100 80 GB (prod80) | ~4 h (2026-12-08) | 47 objects; maps re-evaluated by the new evaluator for AU-PRO 5% |
| 4- and 16-shot, seed 0 | 13285 | full A100 80 GB | 3 h 59 min | 47 objects, old evaluation; re-evaluated for AU-PRO 5% |
| Small-slice test (old evaluation) | 13313 | 1g.10gb | killed after 12 min | out of memory in PRO (motivated section 4) |
| Work queue (night) | 13353 to 13356 (earlier attempts 13331-13334, 13344-13347, 13349-13352 cancelled for fixes) | 4 × MIG 1g.10gb (prod10), 4 CPU, 14 GB RAM each | 00:36 to 03:24 (2 h 47 min) | 723 units: 488 inference + evaluation, 235 evaluation-only |
| All-image setting, rotation x8 | 13362 | MIG 3g.40gb (prod40), 8 CPU, 56 GB RAM | cancelled | memory bank would need ~100 GB RAM (35 GB at 36% of can) |
| All-image setting, rotation off | 13363 | MIG 3g.40gb (prod40) | 03:40 to 04:00 | 8 objects, regular light, 1 to 2.5 min per category |
| Rotation-off control, 4 and 16 refs, 3 seeds | 13366 | MIG 3g.40gb (prod40) | 03:55 to 04:19 | 48 units, regular light |

**Work queue design** ([`jobs/ad2_worker.sbatch`](../../jobs/ad2_worker.sbatch)). A unit is one backbone × shots × seed × object. Workers on any GPU claim the next unit with an atomic `mkdir`, write `done/<unit>.json`, and release claims of dead jobs, so the run is resumable and nothing runs twice. The cluster allows 4 running jobs per user, so 4 small slices were used; the big GPUs were busy with other teams all night.

**Bugs found and fixed during the night:**
1. A worker could release a claim whose job id was not written yet, so a few units ran twice and one copy failed. Fix: never release a claim younger than 5 min.
2. faiss GPU search intermittently ran out of the 10 GB slice at 16 references. Fix: automatic retry with exact CPU search (`--faiss_on_cpu`, same result), and CPU search by default for 32+ references.
3. All-image (up to 432 references with 8 rotations each) exceeded 14 GB RAM on the small slices and would need ~100 GB on a 3g.40gb slice; it was rerun **without rotation augmentation** (`--preprocess force_no_mask_no_rotation`), with a rotation-off control at 4 and 16 references.

The overnight queue and follow-up runs produced 851 result JSON files used in the analysis. Four additional units from stopped job 13375 are retained separately and excluded from the analysis.

**Inference time per test image** on a 1g.10gb slice (median over units, DINOv2): 0.27 s (2 refs), 0.42 s (4), 0.49 s (8), 0.68 s (16), 4.4 s (32, CPU search). DINOv3: 0.36 s (4), 0.59 s (16). For reference, a full A100 needs ~0.15 s at 1 reference.

## 6. Results
### 6.1 Number of reference images (normal light, DINOv2, mean ± std over 3 seeds)
| References | Image AUROC | AU-PRO 30% | AU-PRO 5% | Pixel AUROC |
|---|---|---|---|---|
| 1 | 67.7 ± 2.2 | 60.8 ± 1.1 | 37.6 ± 1.7 | 88.6 ± 0.2 |
| 2 | 70.0 ± 2.4 | 61.9 ± 0.9 | 39.1 ± 0.5 | 89.2 ± 0.6 |
| **4** | **72.6 ± 2.7** | 62.8 ± 0.1 | 41.1 ± 0.9 | 89.8 ± 0.7 |
| 8 | 71.3 ± 4.6 | 63.1 ± 0.3 | 41.7 ± 0.6 | 90.0 ± 0.4 |
| 16 | 72.1 ± 1.7 | 63.8 ± 0.1 | 42.6 ± 0.2 | 90.4 ± 0.2 |
| 32 | 70.9 ± 1.9 | **64.6 ± 0.5** | **42.9 ± 0.2** | **90.5 ± 0.3** |

![Shots and lighting](ad2_shots_lighting.png)

*Real results. Left: image AUROC per category vs number of references (normal light, mean over 3 seeds); dashed = mean; dotted line = random (50%). Right: image AUROC per lighting condition, on the 7 categories that have all six conditions; error bars = std over seeds. Look at how flat the mean is after 4 references, and how can and wallplugs stay below 50% at every count.*

**Per category, image AUROC** (normal light, mean ± std over 3 seeds; full table in [`tables.md`](tables.md)):

| Category | 1 | 4 | 16 | 32 | Trend |
|---|---|---|---|---|---|
| vial | 73.3 ± 2.9 | 86.7 ± 5.4 | 93.3 ± 1.1 | 91.1 ± 2.3 | ✅ large defects: references help a lot |
| sheet_metal | 83.3 ± 1.4 | 88.3 ± 3.6 | 90.6 ± 2.1 | 89.4 ± 0.8 | ✅ helps |
| fruit_jelly | 84.0 ± 2.2 | 91.6 ± 1.3 | 89.3 ± 2.2 | 87.1 ± 4.5 | ✅ saturates at 4 |
| rice | 79.0 ± 2.1 | 78.7 ± 0.4 | 83.8 ± 2.1 | 80.3 ± 4.3 | ➖ small gain |
| walnuts | 79.6 ± 2.8 | 81.8 ± 1.9 | 82.0 ± 1.1 | 81.8 ± 0.3 | ➖ flat |
| fabric | 64.0 ± 12.6 | 61.0 ± 9.6 | 57.6 ± 4.9 | 54.7 ± 1.5 | ❌ declines |
| can | 44.1 ± 5.3 | 49.4 ± 7.3 | 40.9 ± 11.6 | 45.4 ± 5.3 | ❌ below chance at every count |
| wallplugs | 34.0 ± 14.7 | 43.3 ± 4.7 | 39.6 ± 1.4 | 37.3 ± 1.1 | ❌ below chance at every count |

### 6.2 Is 16 worse than 4? (paired by category and seed, image AUROC)
| Lighting | 4 refs | 16 refs | 16 minus 4 (± standard error) | Pairs where 16 > 4 |
|---|---|---|---|---|
| regular | 72.6 ± 2.7 | 72.1 ± 1.7 | −0.5 ± 1.7 | 14/24 |
| overexposed | 71.7 ± 1.7 | 71.3 ± 1.1 | −0.5 ± 1.8 | 10/24 |
| underexposed | 73.7 ± 2.8 | 72.8 ± 1.4 | −0.9 ± 1.5 | 9/24 |
| shift_1 | 70.5 ± 2.2 | 70.1 ± 2.5 | −0.4 ± 1.5 | 11/24 |
| shift_2 | 67.4 ± 1.7 | 68.8 ± 0.2 | +1.4 ± 1.6 | 11/21 |
| shift_3 | 66.1 ± 2.0 | 65.6 ± 1.1 | −0.6 ± 1.6 | 9/21 |

**No difference** in any lighting condition: every gap is within about one standard error. 16 references give more stable results (smaller std over seeds) and better localization (+1.5 AU-PRO 5%).

### 6.3 Lighting (same 7 categories, change vs normal light, image AUROC / AU-PRO 5%, points)
| Backbone, refs | overexposed | underexposed | shift_1 | shift_2 | shift_3 |
|---|---|---|---|---|---|
| DINOv2, 1 | −0.4 / −0.5 | +0.3 / −0.9 | −0.9 / −2.2 | −0.6 / +1.2 | −2.0 / −0.4 |
| DINOv2, 4 | −0.6 / −0.5 | +1.1 / −1.1 | −2.0 / −3.4 | −2.5 / +0.1 | −3.8 / −2.0 |
| DINOv2, 16 | −0.8 / −0.3 | +1.0 / −0.8 | −2.0 / −4.4 | −0.9 / −0.3 | −4.1 / −2.9 |
| DINOv3, 4 | −0.3 / −0.5 | +0.4 / −0.8 | −0.8 / −1.6 | +1.8 / +0.1 | +0.8 / −0.7 |

Comparing raw means per lighting exaggerates the drop (−6.5 for shift_3), because fruit_jelly, an easy category, has no shift_2/shift_3 images; the paired table removes that bias.

### 6.4 DINOv3 vs DINOv2 (normal light, 3 seeds)
| Refs | Backbone | Image AUROC | AU-PRO 30% | AU-PRO 5% | Pixel AUROC | s/image (1g slice) |
|---|---|---|---|---|---|---|
| 1 | DINOv2-S/14 448 | **67.7 ± 2.2** | **60.8 ± 1.1** | **37.6 ± 1.7** | **88.6 ± 0.2** | n/a |
| 1 | DINOv3-S/16 512 | 64.2 ± 5.6 | 46.6 ± 0.9 | 23.5 ± 0.7 | 87.6 ± 0.9 | 0.45 |
| 4 | DINOv2-S/14 448 | **72.6 ± 2.7** | **62.8 ± 0.1** | **41.1 ± 0.9** | 89.8 ± 0.7 | 0.48 |
| 4 | DINOv3-S/16 512 | 68.0 ± 4.4 | 50.3 ± 1.2 | 29.3 ± 0.8 | **90.0 ± 0.5** | 0.56 |
| 16 | DINOv2-S/14 448 | **72.1 ± 1.7** | **63.8 ± 0.1** | **42.6 ± 0.2** | 90.4 ± 0.2 | 0.86 |
| 16 | DINOv3-S/16 512 | 68.3 ± 2.8 | 54.6 ± 1.4 | 31.3 ± 1.4 | **91.7 ± 0.4** | 1.18 |

This agrees with the official README, which reports DINOv3 below DINOv2 on MVTec AD and VisA ("With the default settings, DINOv2 seems to stay the better choice").

**Why DINOv3 loses (hypotheses, not tested):**
- **Not the patch size.** DINOv3 uses 16-pixel patches and DINOv2 14-pixel patches, but we ran DINOv3 at 512 px and DINOv2 at 448 px, so both cut the image into the same 32 patches per short side, and each patch covers the same area of the object.
- **The loss is mainly in localization at low false-positive rates.** Pixel AUROC is equal or higher with DINOv3 (90.0 vs 89.8 at 4 refs), but AU-PRO 5% is 12 points lower. So DINOv3 ranks pixels about as well overall, but its normal regions produce more high-distance patches, which use up the 5% false-positive budget before the defects are found.
- **Possible causes:** DINOv3 was trained to give dense features that work well for segmentation and depth (with "Gram anchoring" to keep patch features consistent over long training); such features may group a small scratch with the surrounding normal texture, while k-NN anomaly detection needs features that change with small local differences. The AnomalyDINO defaults (448 px, top 1%, smoothing) were tuned on DINOv2. DINOv3 ViT-S is distilled from a 7B teacher and may keep less fine detail.

Testing these would need e.g. intermediate-layer features or a per-layer comparison; not done here.

### 6.5 All training images and rotation augmentation (normal light, DINOv2)
| References | Rotation of references | Image AUROC | AU-PRO 30% | AU-PRO 5% | Pixel AUROC |
|---|---|---|---|---|---|
| 4 | on (x8) | 72.6 ± 2.7 | 62.8 ± 0.1 | 41.1 ± 0.9 | 89.8 ± 0.7 |
| 4 | off | 71.7 ± 1.9 | 63.2 ± 0.5 | 41.0 ± 0.5 | 89.7 ± 0.5 |
| 16 | on (x8) | 72.1 ± 1.7 | 63.8 ± 0.1 | 42.6 ± 0.2 | 90.4 ± 0.2 |
| 16 | off | 71.1 ± 1.7 | 64.5 ± 0.6 | 42.9 ± 0.4 | 90.3 ± 0.1 |
| **all (137 to 432)** | off | **71.6** (1 run, deterministic) | **65.8** | **43.2** | **91.4** |

Rotation augmentation changes image AUROC by about 1 point (within seed noise) at 4 and 16 references, so the all-image row can be compared with the others. **Using every training image does not improve detection** (71.6 vs 72.6 at 4 references); it gives the best localization (AU-PRO 30% 65.8). Per category (image AUROC / AU-PRO 5%): vial 94.7 / 79.6, walnuts 85.3 / 61.5, fruit_jelly 86.7 / 46.1, sheet_metal 85.0 / 52.0, rice 78.1 / 60.3, fabric 57.6 / 17.6, can 47.2 / 14.4, wallplugs 38.0 / 14.4: can and wallplugs stay below chance even with all training images.

### 6.6 Resolution (DINOv2, 4 references, normal light, 3 seeds)
| Short side (px) | Patches per short side | Image AUROC | AU-PRO 30% | AU-PRO 5% | Pixel AUROC | s/image (3g.40gb) |
|---|---|---|---|---|---|---|
| 448 | 32 | 72.6 ± 2.7 | 62.8 ± 0.1 | 41.1 ± 0.9 | 89.8 ± 0.7 | 0.42 (1g slice) |
| 672 | 48 | **73.4 ± 2.1** | 64.6 ± 0.6 | 43.1 ± 0.5 | 90.3 ± 0.9 | 0.54 |
| **896** | 64 | 70.7 ± 2.9 | 68.8 ± 1.4 | 46.7 ± 1.0 | **90.6 ± 1.2** | 1.03 |
| 1120 | 80 | 71.2 ± 1.6 | **70.3 ± 1.4** | **47.6 ± 1.2** | 90.4 ± 1.1 | 2.21 |

Per category, image AUROC / AU-PRO 5% (mean of 3 seeds):

| Category | 448 px | 672 px | 896 px | 1120 px |
|---|---|---|---|---|
| fabric | 61.0 / 19.1 | 56.0 / 30.7 | 48.7 / 45.6 | 52.1 / **57.5** |
| wallplugs | 43.3 / 10.7 | 46.4 / 24.1 | 51.1 / **29.0** | 45.6 / 22.0 |
| walnuts | 81.8 / 59.3 | 82.2 / 64.6 | 84.2 / **68.7** | 85.3 / 67.5 |
| vial | 86.7 / 72.6 | 92.0 / 74.8 | **95.1** / 73.4 | 93.8 / 72.9 |
| fruit_jelly | 91.6 / 46.3 | 90.7 / 47.5 | 89.8 / 47.0 | **96.0** / 46.8 |
| rice | 78.7 / 57.5 | **89.5** / 54.1 | 75.2 / 55.9 | 76.5 / 55.2 |
| sheet_metal | **88.3 / 50.6** | 77.8 / 43.0 | 72.8 / 47.1 | 71.7 / 49.7 |
| can | 49.4 / **12.7** | 52.2 / 5.7 | 48.3 / 6.5 | 48.3 / 9.1 |

**Resolution is the strongest lever for localization:** AU-PRO 5% rises from 41.1 (448 px) to 46.7 (896 px) and 47.6 (1120 px), mainly from fabric (19 → 58) and wallplugs (11 → 29), whose defects then cover several patches. **Detection does not improve** (70.7 to 73.4, within seed noise), and sheet_metal gets worse. 896 px gives most of the localization gain at half the time of 1120 px. Jobs 13367 (672), 13370 (896), 13372 (1120), prod40 3g.40gb, 04:25 to 06:50.

### 6.7 Image score rule (post-hoc, no new inference)
The image score is computed from the saved patch-distance maps ([`jobs/ad2_image_score.py`](../../jobs/ad2_image_score.py), job 13374, 616 units of the night runs; the default rule reproduces the stored AUROC in all 616). Image AUROC, normal light, mean over 8 categories and the seeds available in these runs:

| Setting | top 1% (default) | top 0.1% | top 5% | max | max of blurred map |
|---|---|---|---|---|---|
| 4 refs, 448 px (seeds 1-2) | 71.3 | **73.5** | 68.9 | 73.2 | 71.7 |
| 4 refs, 672 px | 73.4 | **76.8** | 68.6 | 75.5 | 73.2 |
| 4 refs, 896 px | 70.7 | 74.1 | 66.7 | **75.0** | 74.2 |
| 4 refs, 1120 px | 71.2 | 74.1 | 67.3 | **74.3** | 72.2 |
| 16 refs, 448 px (seeds 1-2) | 71.9 | **73.2** | 68.0 | **73.2** | 72.6 |
| 32 refs, 448 px | 70.9 | **73.8** | 67.8 | 73.6 | 72.0 |

Averaging fewer patches (top 0.1% or the max) gains 1.3 to 3.4 points at every setting, and more at high resolution: at 896 px the top 1% covers ~160 patches, far more than a tiny defect. ⚠️ **This rule was chosen after looking at test results**, so these gains are optimistic; they must be confirmed on data not used for the choice (MVTec AD 2 `test_private` through the server, or MVTec AD). DINOv3 gains almost nothing from it.

**Check on MVTec AD (data not used to choose the rule):** on the saved EXP-001 maps (job 12971, 1 reference, 15 categories, 3 seeds), top 1% gives the paper's 96.5 ± 0.4 (448 px) and 96.6 ± 0.4 (672 px), but **top 0.1% gives 95.0 ± 0.5 and 95.2 ± 0.3, and max 95.0 / 94.6**. So a smaller top fraction is **not a general improvement**: it helps when defects are tiny compared with the image (MVTec AD 2) and hurts when they are larger (MVTec AD). The fraction should be chosen per dataset on held-out data with defects, or related to the expected defect size.

### 6.8 Context: published MVTec AD 2 baselines (not directly comparable)
The MVTec AD 2 paper ([arXiv 2503.21622](https://arxiv.org/abs/2503.21622)) reports AU-PRO 5% on the **private** test set with **all** training images: mean 20 to 31% at 256 × 256 input (Table VII; e.g. EfficientAD 30.8, PatchCore 28.8), and up to 62.3% (PatchCore) at half the original resolution (Table XI). It states that "All methods achieve less than 31% segmentation performance on the TESTpriv of MVTec AD 2" at the default size. Our 41 to 43% AU-PRO 5% with 4 to 32 references is on `test_public`, so it is indicative only; a fair comparison needs a submission of `test_private` maps to the evaluation server.

## 7. Observations
1. **Tiny test sets make detection scores noisy.** With 19 to 27 test images per object, one image changes AUROC by several points; per-category std over seeds reaches 5 to 15 points (can, fabric, wallplugs). Only seed-averaged results should be trusted.
2. **Below-chance categories are systematic, not noise.** can and wallplugs stay at 34 to 49% at every reference count: normal images get *higher* scores than defective ones. The normal variation (rotation and print side of the can, the pile layout of the wall plugs) produces more unusual patches than a defect a few pixels wide (see the clean image grid below).
3. **More references help large defects** (vial +20 points from 1 to 16) but not tiny ones (fabric declines). Hypothesis, not tested: a bigger memory bank also contains patches that look like the tiny defects, so their nearest-neighbor distance shrinks.
4. **Localization improves steadily** with references even when detection plateaus, because pixel scores of normal regions get lower when more normal variation is covered.
5. **Lighting matters little for this method**: frozen DINO features are largely brightness-invariant; the colored/directional shifts cost a few points.

![Clean examples](ad2_clean_grid.png)

*Real test images, nothing drawn on them. Columns: normal | defective | plain zoom on the defect. Rows: can, wallplugs, fabric, walnuts, vial.*

### 7.1 Original-resolution defect examples

Six regular-light images from the public test split were copied from the original dataset and verified by SHA-256 against the DGX copies. Each example has an untouched PNG, a close-up and an outline derived from its dataset ground-truth mask.

| Category | Original size | Image IDs | Annotated pixels in ID order |
|---|---|---|---|
| Can | 2232 × 1024 | 000, 002, 008 | 60, 25, 450 |
| Walnuts | 2448 × 2048 | 000, 003, 013 | 12,406, 1,340, 119,115 |

These are selected examples for inspection. The can marks are small even at native resolution. Walnut 003 shows a small dark defect amid the shell texture. The 4-reference, 448 px model scored 49.4 ± 7.3 image AUROC on can and 81.8 ± 1.9 on walnuts. The examples illustrate defect visibility. Establishing what caused each model error requires comparing the anomaly maps with the masks.

The originals, matching masks, checksums and individual viewers are under `results/ad2-defect-originals/` on the Mac (git-ignored). To recover any original from the dataset, use `<category>/test_public/bad/<ID>_regular.png` and `<category>/test_public/ground_truth/bad/<ID>_regular_mask.png`.

## 8. Conclusion
- **AnomalyDINO is robust to lighting on MVTec AD 2** (0 to 4 points), but its absolute level is low: ~72% image AUROC, ~42% AU-PRO 5%, versus 96.5% AUROC on MVTec AD.
- **4 reference images are enough for detection**: 16, 32 and even all training images give the same ~72% image AUROC, with slightly better localization and more stable results. The "16 is worse" result was seed noise.
- **Keep DINOv2**: DINOv3 is clearly worse here, especially for localization.
- The bottleneck is **small defects relative to the patch size and large normal variation** (can, wallplugs, fabric), not lighting.
- **Higher resolution fixes localization, not detection**: 896 px raises AU-PRO 5% from 41 to 47 (fabric 19 → 46) at ~2.5× the time per image; image AUROC stays ~71 to 73. Detection on can and wallplugs needs a different idea (object-centric crops, a different image score).

## 9. Next steps
- Use 896 px for localization. The top 0.1% image score helps on MVTec AD 2 (post-hoc best: 672 px + top 0.1%, 76.8 image AUROC) but hurts on MVTec AD (−1.5): choose the top fraction on held-out data before using it (MVTec AD 2's `validation` split has only normal images, so it cannot rank rules by AUROC; the `test_private` server score can).
- Object-centric crops for wallplugs (one plug per crop) to remove the pile-layout variation.
- Submit `test_private` and `test_private_mixed` maps to the MVTec AD 2 benchmark server ([benchmark.mvtec.com](https://benchmark.mvtec.com), MVTec AD 2 only) for a fair comparison with the paper's baselines. Rules read from the site on 2026-12-09: "You have **two** uploads available within 7 days. Starting an upload counts towards your upload contingent."; "By uploading your submission you consent to your results being published on this page." (a submission can be deleted from the leaderboard later). The leaderboard reports AucPro_0.05, ClassF1 and SegF1 on `private` (regular light) and `private_mixed` (random seen and unseen lighting), so SegF1 needs binarized maps too; the site's suggested baseline threshold is the mean + 3 std of the pixel scores on the normal `validation` images. Not submitted: needs Fabian's go.
- Upstream the memory-light evaluator (it makes MVTec AD 2 evaluation feasible on small GPUs).

## 10. Files and storage
| What | Where |
|---|---|
| This report, tables, figures | `experiments/2026-12-09_mvtec-ad2-shots-lighting/` (in git) |
| Lighting sample thumbnails (110 images) | Mac `results/ad2-lighting-samples/`, DGX `~/anomalydino/results/ad2-lighting-samples/` (git-ignored); figures made by [`scripts/plot_ad2_lighting.py`](../../scripts/plot_ad2_lighting.py) |
| One JSON per unit (851 files) | Mac `results/ad2-night/done/`, DGX `~/anomalydino/results/ad2-night/done/` (git-ignored) |
| Per-unit run outputs (patch-distance maps, metrics, logs) | DGX `~/anomalydino/results/ad2-night/runs/` and `logs/` |
| Earlier runs | `results/ad2-lshots-13285/` (Mac and DGX), DGX `~/anomalydino/results/ad2-l448-13162/` |
| Code | [`jobs/ad2_eval_stream.py`](../../jobs/ad2_eval_stream.py), [`jobs/ad2_worker.sbatch`](../../jobs/ad2_worker.sbatch), [`jobs/ad2_night_slack.sh`](../../jobs/ad2_night_slack.sh), [`scripts/summarize_ad2_night.py`](../../scripts/summarize_ad2_night.py), [`scripts/plot_ad2_clean_grid.py`](../../scripts/plot_ad2_clean_grid.py) |
| Chronological log | [`EXPERIMENTS.md`](../../EXPERIMENTS.md), entries 2026-12-07 16:40 to 2026-12-09 |
