# EXP-001: AnomalyDINO 1-shot reproduction on MVTec AD (448 and 672 px)

| Field | Value |
|---|---|
| ID | EXP-001 |
| Dates | 2026-12-06 (job 12972, detection) and 2026-12-07 (job 12971, detection + localization) |
| Status | **Done: reproduced exactly** |
| Roadmap item | 2: reproduce the official AnomalyDINO results; image-size to-do (448 vs 672 px) |
| Author | Fabian Arfire, run by a coding agent |

## 1. Objective
Check that the official AnomalyDINO code reproduces the paper's 1-shot MVTec AD results for detection (image AUROC) and localization (PRO), and measure what 672 px brings over 448 px, per category and in time per image.

## 2. Hypotheses
| ID | Hypothesis | Verdict |
|---|---|---|
| H1 | The official code gives the paper's 1-shot image AUROC: 96.6 ± 0.4 (672 px) and 96.5 ± 0.4 (448 px). | ✅ Confirmed: 96.6 ± 0.4 and 96.5 ± 0.4 |
| H2 | The official code gives the paper's 1-shot PRO: 92.7 ± 0.1 (672 px), 91.7 ± 0.1 (448 px), screw 93.4 ± 0.4 (672 px). | ✅ Confirmed: 92.7 ± 0.1, 91.7 ± 0.1, screw 93.4 ± 0.4; all 15 categories within 0.1 points of the supplement |
| H3 | 672 px mainly helps categories with small or thin defects. | ✅ Confirmed: largest PRO gains on zipper, transistor, screw, cable, grid |
| H4 | 448 px is close enough to 672 px on average (within ~1 point). | ✅ Confirmed: −1.0 PRO and −0.1 image AUROC on average, at about half the time per image |

## 3. Setup
| Item | Value |
|---|---|
| Method | AnomalyDINO (Damm et al., WACV 2025), official code, commit `dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0` |
| Backbone | DINOv2 ViT-S/14 (frozen, no training) |
| Setting | 1-shot (1 normal reference image per category), 3 seeds (seeds 0, 1, 2 pick different reference images) |
| Preprocessing | `agnostic`, the official default ("apply masking whenever PCA-based masking works well & augment reference samples by rotations", official README): rotation augmentation for all 15 categories, PCA foreground masking for capsule, hazelnut, pill, screw and toothbrush |
| Scoring | nearest neighbor (k = 1), cosine distance (`L2_normalized`), image score = mean of the top 1% patch distances |
| Resolutions | shorter side 448 px and 672 px |
| Dataset | MVTec AD (official release, SHA-256 `cf4313b1…cd3d`), 15 categories, 1,725 test images per seed (467 good, 1,258 defective), audited with 0 issues |
| Command | `python run_anomalydino.py --dataset MVTec --shots 1 --num_seeds 3 --preprocess agnostic --resolution {448,672} --eval_segm` |
| Job script | [`jobs/mvtec_1shot.sbatch`](../../jobs/mvtec_1shot.sbatch) |
| Software | Python 3.12.3, PyTorch 2.15.0 (CUDA 13.2), faiss-gpu 1.14.1, OpenCV 4.11.0, scikit-learn 1.9.1 |
| Paper reference | Detection and PRO per category: WACV 2025 supplement, Table 6 (672 px). 448 px means: main paper, Table 2. |

## 4. Runs and hardware
| | Job 12971 (main run) | Job 12972 (detection only) |
|---|---|---|
| Date | 2026-12-07, 09:06 to 13:08 | 2026-12-06, 13:08 to 14:13 |
| **Wall time** | **4 h 02 min** (448 px: ~2 h 07 min incl. data staging; 672 px: ~1 h 53 min) | **1 h 05 min** (both resolutions) |
| Metrics | image AUROC, pixel AUROC, **PRO** | image AUROC only (`--no-eval_segm`) |
| Machine | HubIA DGX A100 (CentraleSupélec), Slurm partition `prod40` | same DGX, partition `prod10` |
| GPU | NVIDIA A100-SXM4-80GB, **MIG slice 3g.40gb** (3/7 of one A100, 40 GB) | MIG slice **1g.10gb** (1/7 of one A100, 10 GB) |
| CPU / RAM allocated | 16 cores of an AMD EPYC 7742 / 60 GB | 4 cores / 15 GB |
| Peak RAM used | 34.7 GB | 5.0 GB |
| Images processed | 10,350 (1,725 × 3 seeds × 2 resolutions) | 10,350 |

The first attempt with PRO (job 12967, `prod10`) was killed out of memory: PRO scoring needs more than the 15 GB of that partition. Job 12971 waited ~18 h in the queue because of a DGX outage (NVIDIA driver maintenance, 2026-12-06 14:37 to 2026-12-07 ~09:05).

## 5. Results
### 5.1 Mean over the 15 categories (mean ± std over 3 seeds, %)
| Metric | Ours 448 px | Paper 448 px | Ours 672 px | Paper 672 px |
|---|---|---|---|---|
| **Image AUROC** (detection) | **96.5 ± 0.4** | 96.5 ± 0.4 | **96.6 ± 0.4** | 96.6 ± 0.4 |
| **PRO** (localization) | **91.7 ± 0.1** | 91.7 ± 0.1 | **92.7 ± 0.1** | 92.7 ± 0.1 |
| Pixel AUROC | 96.3 ± 0.1 | not compared | 96.8 ± 0.1 | not compared |

Full per-category tables vs the paper: [`pro_per_category.md`](pro_per_category.md) (job 12971) and [`auroc_per_category.md`](auroc_per_category.md) (job 12972; job 12971 gives the same image AUROC).

### 5.2 Time per image
| Measure | 448 px | 672 px | Source |
|---|---|---|---|
| **Inference per test image, median** (features + nearest-neighbor search + score, as logged by the official runner) | **114 ms** (mean 113, p95 129) | **218 ms** (mean 219, p95 232) | job 12971, 3g.40gb, 5,175 images per resolution |
| Same, on the smaller 1g.10gb slice | 99 ms (mean 133, p95 226) | 231 ms (mean 254, p95 352) | job 12972 |
| Memory-bank build per category (1 reference image), median | 0.8 s | 1.7 s | both jobs |
| **Wall time per test image incl. PRO evaluation** | ~1.5 s | ~1.3 s | job 12971 wall time / 5,175 |
| Wall time per test image, detection only | ~0.38 s (both resolutions together) | | job 12972 |

**672 px costs ~1.9× the inference time of 448 px.** The full run is dominated by the PRO evaluation on the CPU, not by the model.

### 5.3 Effect of 672 px vs 448 px, per category (mean of 3 seeds, percentage points)
![Gain from 672 px over 448 px](resolution_gain.png)

*Real data from job 12971. Blue: PRO gain; orange: image AUROC gain. Bars to the right mean 672 px is better.*

| Category | PRO 448 | PRO 672 | **Δ PRO** | AUROC 448 | AUROC 672 | **Δ AUROC** |
|---|---|---|---|---|---|---|
| zipper | 83.2 | 89.2 | **+6.0** | 98.9 | 97.4 | −1.5 |
| transistor | 64.4 | 67.3 | **+2.9** | 90.9 | 90.9 | 0.0 |
| screw | 90.8 | 93.4 | **+2.7** | 89.2 | 93.2 | **+4.0** |
| cable | 88.2 | 89.4 | **+1.2** | 91.6 | 92.7 | **+1.1** |
| grid | 96.1 | 97.2 | **+1.1** | 99.2 | 99.1 | −0.1 |
| wood | 93.9 | 94.7 | +0.8 | 98.8 | 98.0 | −0.8 |
| pill | 96.7 | 97.3 | +0.6 | 92.3 | 93.7 | **+1.4** |
| capsule | 96.6 | 97.1 | +0.6 | 90.0 | 90.2 | +0.2 |
| metal_nut | 93.8 | 94.2 | +0.4 | 99.9 | 99.9 | 0.0 |
| leather | 97.9 | 97.9 | +0.1 | 100.0 | 100.0 | 0.0 |
| hazelnut | 97.4 | 97.4 | 0.0 | 98.0 | 97.5 | −0.5 |
| carpet | 97.9 | 97.8 | 0.0 | 100.0 | 100.0 | 0.0 |
| bottle | 96.1 | 95.9 | −0.2 | 99.5 | 99.7 | +0.3 |
| toothbrush | 94.3 | 94.0 | −0.3 | 99.6 | 97.4 | **−2.2** |
| tile | 88.6 | 88.0 | −0.6 | 100.0 | 100.0 | 0.0 |
| **Mean** | **91.7** | **92.7** | **+1.0** | **96.5** | **96.6** | **+0.1** |

## 6. Observations
1. **Exact match.** Every per-category PRO at 672 px equals the supplement's Table 6 to 0.1 points, and so does every mean. The official seeds select the same reference images as the authors, so the results are deterministic.
2. **672 px helps localization of small or thin defects**: zipper (+6.0 PRO), transistor (+2.9), screw (+2.7), cable (+1.2), grid (+1.1).
3. **672 px helps detection only on screw (+4.0), pill (+1.4) and cable (+1.1)**, and hurts it on toothbrush (−2.2), zipper (−1.5) and wood (−0.8). On average it changes image AUROC by only +0.1.
4. **Textures (carpet, leather, tile) and large objects (bottle, hazelnut) gain nothing** from 672 px.
5. **Transistor is the weak spot** (PRO 64–67%). Hypothesis, not tested: its defects include missing or misplaced parts, which a nearest-neighbor patch comparison may localize poorly.
6. **Capsule detection is unstable across reference images** (paper: 90.2 ± 5.5); the choice of the single reference image matters in 1-shot.
7. PRO evaluation needs a lot of RAM (34.7 GB peak) and CPU time; it does not fit the 15 GB `prod10` partition.

## 7. Conclusion
- **The AnomalyDINO 1-shot MVTec AD results are reproduced exactly**, for both detection (image AUROC 96.6 / 96.5) and localization (PRO 92.7 / 91.7) at 672 / 448 px. Our setup (data, code, DGX environment, metrics) can be trusted as the baseline for the next experiments.
- **448 px is the better default**: on average it loses only 1.0 PRO and 0.1 image AUROC against 672 px, at about half the inference time (114 vs 218 ms per image on an A100 3g.40gb slice).
- **Use 672 px when defects are small or thin** (zipper, screw, transistor, cable, grid): there it gains 1–6 PRO points.

## 8. Context: the authors' results for other numbers of normal images (not rerun by us)

**Decision (2026-12-07): we only tested 1-shot.** For the other settings we trust the authors' figures and will not rerun them. Reason: our 1-shot run matched the paper to 0.1 points in all 15 categories, and the 2/4/8/16-shot and full-shot runs use the same script (`run_anomalydino.py`) with only the number of shots changed. Batched zero-shot uses a different script (`run_anomalydino_batched.py`) that we have not run; it will be run only if an experiment depends on it (for example the repeated-defect test below). The values below are **reported by the authors, not reproduced by us**.

MVTec AD, AnomalyDINO with DINOv2 ViT-S/14, 672 px unless stated, mean of the 15 categories, in %:

| Normal images per category | Image AUROC | PRO | Tested by us? | Source |
|---|---|---|---|---|
| **0** (batched zero-shot) | 94.2 (93.0 at 448) | not reported | ❌ not rerun | main paper, Table 4 |
| **1** | 96.6 ± 0.4 | 92.7 ± 0.1 | ✅ exact match (this report) | supplement, Table 6 |
| 2 | 96.9 ± 0.7 | 93.1 ± 0.2 | ❌ not rerun | supplement, Table 6 |
| 4 | 97.7 ± 0.2 | 93.4 ± 0.1 | ❌ not rerun | supplement, Table 6 |
| 8 | 98.2 ± 0.2 | 93.8 ± 0.1 | ❌ not rerun | supplement, Table 6 |
| 16 | 98.4 ± 0.1 | 94.0 ± 0.1 | ❌ not rerun | supplement, Table 6 |
| **All** (full-shot: 60 to 391 training images per category) | 99.5 (99.3 at 448) | 95.0 (93.9 at 448) | ❌ not rerun | supplement, Table 5 (deterministic, no std) |

More normal images help, but most of the gain is reached by 8 images. The official README also compares DINOv3-S/16 as the backbone: it is lower than DINOv2-S/14 at every shot count (1-shot image AUROC 93.0 at 512 px vs 96.5 at 448 px), measured "with updated dependencies (so numbers differ slightly from the paper results)".

### 8.1 Batched zero-shot: how it works and where it fails
**Setting.** No normal reference image is given. Instead, all test images of a category are processed together (the paper calls this "batched zero-shot", following the "mutual scoring" idea of MuSc).

**Method** (main paper, Appendix D; code `run_anomalydino_batched.py`, function `calculate_cosine_distances`, official commit `dd35b0f`):
1. Every test image of the category goes through DINOv2; PCA masking marks background patches (the script's default preprocessing is `masking_only`, with no rotation augmentation).
2. For a test image, the memory bank is made of **all patches of all other test images** of that category. In the paper's words: "We score a test sample $x^{(j)}$ in comparison to all remaining test samples".
3. A plain nearest neighbor no longer works, because "the nearest neighbor in $\mathcal M_j$ for (the representation of) an anomalous patch might also be abnormal". So each patch gets the **mean of its distances below the 0.1% quantile**: the average cosine distance to its closest 0.1% of patches from the other images. Background patches get a score of 0.
4. The image score is again the mean of the top 1% patch scores.

$$
s(p) = \operatorname{mean}\Big( L_{\alpha}\big(\{\, d(p, q) \mid q \in \mathcal{M}_j \,\}\big) \Big), \qquad \alpha = 0.1\%
$$

| Symbol | Meaning |
|---|---|
| $p$ | a patch of the test image $x^{(j)}$ |
| $\mathcal M_j$ | all patches of the other test images of the same category |
| $d(p,q)$ | cosine distance between the DINOv2 embeddings of $p$ and $q$ |
| $L_\alpha(\cdot)$ | the distances below the $\alpha$ quantile (the closest 0.1%) |

In plain words: a patch is normal if it has many close look-alikes in the other images, and abnormal if even its closest 0.1% are far away.

**Main assumption and limit.** The paper states that the "underlying (and necessary) assumption ... is that the majority of samples (or in our case, patches) at test time are from the nominal data distribution". At 448 px an MVTec AD category has 43,008 to 171,008 test patches (paper, footnote 7), so the 0.1% quantile averages over roughly **40 to 170 nearest patches**. Consequence (our reasoning, not tested yet): a defect is detected only while **fewer look-alike defect patches than that** exist in the other images. If the **same defect repeats** on enough images (for example a systematic defect caused by a broken tool on a production line), its patches find each other as close neighbors, get a low score and are **missed**. Nothing in the method tells it that a repeated cluster is abnormal. On MVTec AD, defects vary in shape and position and cover few patches, which is why it still reaches 94.2% image AUROC; few-shot avoids the problem because "normal" is defined by verified reference images, not by the majority of the batch. The paper reports ~60 ms per image for batched zero-shot at 448 px (NVIDIA A40).

## 9. Next steps
- Image-size study (roadmap item 2): add an intermediate size (e.g. 560 px) and check whether it keeps most of 672's gain on zipper and screw.
- Number of normal reference images (1, 2, 4, 8, 16 shots), and the variance from the choice of reference (capsule).
- Same protocol on MVTec AD 2 and VisA.
- No shot-count sweep: the authors' 2/4/8/16-shot and full-shot figures are used as they are (section 8).
- Optional: test the repeated-defect limit of batched zero-shot (give the same defect type to a growing share of a batch and find when it stops being detected, compared with 1-shot). This would first need one validation run of the batched zero-shot script.

## 10. Files and storage
| What | Where |
|---|---|
| This report, tables, figure | `experiments/2026-12-07_mvtec-1shot-reproduction/` (in git) |
| Raw outputs (metrics JSON, per-image CSV, anomaly maps), git-ignored | Mac `results/mvtec-1shot-12971/` (437 MB, 11,017 files) and `results/mvtec-1shot-12972/`; DGX `~/anomalydino/results/<run>/` |
| Scripts | [`scripts/summarize_mvtec_pro.py`](../../scripts/summarize_mvtec_pro.py), [`scripts/summarize_mvtec_auroc.py`](../../scripts/summarize_mvtec_auroc.py), [`scripts/plot_resolution_gain.py`](../../scripts/plot_resolution_gain.py) |
| Chronological log | [`EXPERIMENTS.md`](../../EXPERIMENTS.md), entries from 2026-12-06 11:07 to 2026-12-07 13:20 |
