# EXP-002: AnomalyDINO on MVTec AD 2: reference images, lighting conditions, DINOv3

| Field | Value |
|---|---|
| ID | EXP-002 |
| Dates | 2026-12-07 (data), 2026-12-08 (1-shot job 13162, 4/16-shot seed 0 job 13285), night of 2026-12-08 to 09 (work queue: seeds 1-2, 2/8/32-shot, DINOv3, memory-light evaluation) |
| Status | **Done** |
| Roadmap item | Lighting robustness on MVTec AD 2; number of reference images; DINOv3 vs DINOv2 |
| Author | Fabian Arfire, run by a coding agent |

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

Every one of the 779 result files was checked to parse; no unit failed permanently.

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

## 8. Conclusion
- **AnomalyDINO is robust to lighting on MVTec AD 2** (0 to 4 points), but its absolute level is low: ~72% image AUROC, ~42% AU-PRO 5%, versus 96.5% AUROC on MVTec AD.
- **4 reference images are enough for detection**: 16, 32 and even all training images give the same ~72% image AUROC, with slightly better localization and more stable results. The "16 is worse" result was seed noise.
- **Keep DINOv2**: DINOv3 is clearly worse here, especially for localization.
- The bottleneck is **small defects relative to the patch size and large normal variation** (can, wallplugs, fabric), not lighting.
- **Higher resolution fixes localization, not detection**: 896 px raises AU-PRO 5% from 41 to 47 (fabric 19 → 46) at ~2.5× the time per image; image AUROC stays ~71 to 73. Detection on can and wallplugs needs a different idea (object-centric crops, a different image score).

## 9. Next steps
- Use 896 px for localization. The top 0.1% image score helps on MVTec AD 2 (post-hoc best: 672 px + top 0.1%, 76.8 image AUROC) but hurts on MVTec AD (−1.5): choose the top fraction on held-out data before using it (MVTec AD 2's `validation` split has only normal images, so it cannot rank rules by AUROC; the `test_private` server score can).
- Object-centric crops for wallplugs (one plug per crop) to remove the pile-layout variation.
- Submit `test_private` maps (best setting: 16 references) to the MVTec benchmark server for a fair comparison with the paper's baselines (needs Fabian's go: it publishes results).
- Upstream the memory-light evaluator (it makes MVTec AD 2 evaluation feasible on small GPUs).

## 10. Files and storage
| What | Where |
|---|---|
| This report, tables, figures | `experiments/2026-12-09_mvtec-ad2-shots-lighting/` (in git) |
| One JSON per unit (723 files) | Mac `results/ad2-night/done/`, DGX `~/anomalydino/results/ad2-night/done/` (git-ignored) |
| Per-unit run outputs (patch-distance maps, metrics, logs) | DGX `~/anomalydino/results/ad2-night/runs/` and `logs/` |
| Earlier runs | `results/ad2-lshots-13285/` (Mac and DGX), DGX `~/anomalydino/results/ad2-l448-13162/` |
| Code | [`jobs/ad2_eval_stream.py`](../../jobs/ad2_eval_stream.py), [`jobs/ad2_worker.sbatch`](../../jobs/ad2_worker.sbatch), [`jobs/ad2_night_slack.sh`](../../jobs/ad2_night_slack.sh), [`scripts/summarize_ad2_night.py`](../../scripts/summarize_ad2_night.py), [`scripts/plot_ad2_clean_grid.py`](../../scripts/plot_ad2_clean_grid.py) |
| Chronological log | [`EXPERIMENTS.md`](../../EXPERIMENTS.md), entries 2026-12-07 16:40 to 2026-12-09 |
