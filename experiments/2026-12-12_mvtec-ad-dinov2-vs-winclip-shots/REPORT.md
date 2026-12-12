# EXP-005: AnomalyDINO vs Full WinCLIP and WinCLIP+ (0, 1, 4, 16 shots) on MVTec AD

**Date** 2026-12-12. **Status** completed. **Backend** HubIA DGX A100 (`prod10`, MIG `1g.10gb`, Slurm job `13611`).

## 1. Objective

Compare AnomalyDINO (DINOv2 ViT-S/14) and paper-faithful WinCLIP / WinCLIP+ (OpenCLIP ViT-B/16+ at 240 px) across 0, 1, 4, and 16 normal reference shots on all 15 categories of original MVTec AD (1,725 test images) for detection (image AUROC), localization (AU-PRO 30%, AU-PRO 5%, pixel AUROC, Seg-F1), and same-GPU inference speed. Also fill the missing AU-PRO 30% for AnomalyDINO batched 0-shot (unreported in the AnomalyDINO paper) and ablate WinCLIP 0-shot prompt ensembles.

## 2. Hypotheses

- **H1** AnomalyDINO batched 0-shot matches the WACV 2025 paper Table 4 image AUROC (93.0% at 448 px, 94.2% at 672 px) and achieves strong localization PRO. Verdict: confirmed (93.01% AUROC / 88.68% AU-PRO 30% at 448 px; 94.25% AUROC / 91.56% AU-PRO 30% at 672 px).
- **H2** Upgrading WinCLIP 0-shot from our 9-prompt pilot (EXP-004) to the CVPR 2023 22-template Compositional Prompt Ensemble (CPE) substantially improves AUROC and PRO, and adding WinCLIP+ visual memory closes part of the gap to AnomalyDINO at 1, 4, and 16 shots. Verdict: confirmed (0-shot jumps +7.8 pp AUROC and +10.3 pp PRO over compact 9; WinCLIP+ reaches 94.2% / 95.4% / 96.1% AUROC and 84.2% / 85.4% / 86.3% PRO at 1 / 4 / 16 shots).
- **H3** WinCLIP at 240 px runs faster per image than AnomalyDINO at 672 px. Verdict: unsupported on this hardware (WinCLIP/WinCLIP+ takes 363 to 365 ms/image on A100 `1g.10gb`, about 2.9x slower than AnomalyDINO 1-shot 672 px at 127 ms/image, because sliding-window encoding runs 366 transformer passes per image).

## 3. Setup

- **Dataset** Official MVTec AD test split (15 categories: 5 textures, 10 objects; 1,725 test images: 467 normal, 1,258 defective; 1,258 pixel masks). Ground-truth masks were used only for evaluation.
- **AnomalyDINO (Part 1)** Frozen `dinov2_vits14` (torch.hub). Batched 0-shot follows upstream `run_anomalydino_batched.py` (`dd35b0f`): `masking_only` PCA foreground masking on capsule, hazelnut, pill, screw, and toothbrush; mutual scoring via mean of the lowest 0.1% cosine distances to all other test images in the category; image score = mean of top 1% patches; anomaly map resized bilinearly and smoothed with Gaussian sigma=4 (`dists2map`). Evaluated at 448 and 672 px. Also ran 1-shot seed 0 at 672 px (`agnostic` with 8 rotations) on the exact same GPU slice for apples-to-apples timing and cached maps. For 1-shot (3 seeds), 4-shot, and 16-shot AnomalyDINO metrics, we reuse [EXP-001](../2026-12-07_mvtec-1shot-reproduction/REPORT.md) (our exact 1-shot reproduction plus paper supplement Table 6 for 4 and 16 shots).
- **WinCLIP and WinCLIP+ (Part 2)** Frozen OpenCLIP `ViT-B-16-plus-240` (`laion400m_e31`), 240 x 240 bicubic input (15 x 15 patch grid), `2x2` (196 windows) and `3x3` (169 windows) masked sliding windows plus full-image embedding.
  - **0-shot prompt sets (evaluated on identical cached features):** `cpe_paper` (CVPR 2023 Table 10: 22 templates x 7 normal states and 4 abnormal states, L2-normalized per prompt before averaging, temperature 0.07), `cpe_extended` (22 templates x 7 normal and 9 abnormal states adding broken, scratch, stain, hole, crack), and `compact_9` (3 templates x 3 states, EXP-004 style).
  - **Few-shot WinCLIP+ (1, 4, 16 shots, 3 seeds `0, 1, 2`):** Uses the exact same deterministic reference slices as AnomalyDINO (`sorted(train/good)[seed*k:(seed+1)*k]`). Multi-scale visual memory stores normalized pre-projection patch tokens (`1x1`), `2x2` window embeddings, and `3x3` window embeddings. Visual map `M_v` averages minimum cosine distances across the three scales; combined map `M_plus = 0.5 * M_0 + 0.5 * M_v` and image score `0.5 * s_text_global + 0.5 * max(M_v)`. Visual-only `M_v` is also logged.
- **Evaluator** Streaming low-RAM evaluator [jobs/ad2_eval_stream.py](../../jobs/ad2_eval_stream.py) (AU-PRO 30%, AU-PRO 5%, pixel AUROC, Seg-F1). Code commit `5db51eb` in [jobs/mvtec_study.py](../../jobs/mvtec_study.py).

## 4. Runs and hardware

- **Slurm job `13611`** (`prod10`, NVIDIA A100-SXM4-80GB MIG `1g.10gb`, 4 CPUs, 14 GB RAM, 3 h limit, commit `5db51eb`). Total job wall time across all four study parts: **2 h 08 m 30 s** (`COMPLETED`). Part 1 took **2,488.4 s** (41.5 min); Part 2 took **1,913.6 s** (31.9 min).
- Prior attempt job `13610` completed 448 px 0-shot identically (93.0% AUROC, 88.7% PRO) before hitting 10 GB VRAM OOM on 672 px `cable`; row-chunking the mutual-scoring distance matrix in blocks of 256 rows fixed VRAM usage with identical numerical output.
- Outputs copied to DGX HOME `~/anomalydino/results/mvtec-study-13611/` and pulled to Mac `results/mvtec-study-13611/`.

## 5. Results

### 5.1 Master comparison across shot counts (15-category macro mean, %, higher is better)

| Method | Metric | 0-shot | 1-shot | 4-shot | 16-shot | Source |
|---|---|---:|---:|---:|---:|---|
| AnomalyDINO (DINOv2-S/14, 672 px) | Image AUROC | **94.2** (batched) | **96.6 ± 0.4** | **97.7 ± 0.2** | **98.4 ± 0.1** | 0-shot: this run; 1-shot: EXP-001; 4/16: paper Table 6 |
| AnomalyDINO (DINOv2-S/14, 672 px) | AU-PRO 30% | **91.6** (batched) | **92.7 ± 0.1** | **93.4 ± 0.1** | **94.0 ± 0.1** | 0-shot: this run; 1-shot: EXP-001; 4/16: paper Table 6 |
| AnomalyDINO (DINOv2-S/14, 448 px) | Image AUROC / PRO 30% | 93.0 / 88.7 | 96.5 / 91.7 | n/a | n/a | 0-shot: this run; 1-shot: EXP-001 |
| WinCLIP / WinCLIP+ (CPE 22-tmpl, 240 px) | Image AUROC | 90.4 | 94.2 ± 0.7 | 95.4 ± 0.3 | 96.1 ± 0.1 | This run (3 seeds for 1/4/16-shot) |
| WinCLIP / WinCLIP+ (CPE 22-tmpl, 240 px) | AU-PRO 30% | 62.1 | 84.2 ± 0.6 | 85.4 ± 0.1 | 86.3 ± 0.2 | This run (3 seeds for 1/4/16-shot) |
| WinCLIP+ visual memory only (no text) | Image AUROC | n/a | 90.0 ± 0.9 | 93.1 ± 0.3 | 95.4 ± 0.1 | This run (ablation) |
| WinCLIP+ visual memory only (no text) | AU-PRO 30% | n/a | 86.6 ± 0.4 | 88.2 ± 0.2 | 89.6 ± 0.2 | This run (ablation) |
| WinCLIP+ minus AnomalyDINO 672 (pp) | Image AUROC / PRO 30% | -3.9 / -29.5 | -2.4 / -8.5 | -2.3 / -8.0 | -2.3 / -7.7 | Paired gap |

![AnomalyDINO vs WinCLIP and WinCLIP+ scaling across 0, 1, 4, and 16 shots](shots_auroc_pro_curves.png)

Real measured data across all 15 MVTec AD categories (with AnomalyDINO 4- and 16-shot taken from paper Table 6 as validated in EXP-001). Look at how WinCLIP+ narrows the detection gap to ~2.3 points with visual references, while localization stays 7.7 to 8.5 points below AnomalyDINO; notice also that WinCLIP+ visual memory alone beats fused WinCLIP+ on AU-PRO 30% (dashed purple above orange on the right) because blending the coarse text map lowers localization sharpness even as it boosts image AUROC (left).

### 5.2 WinCLIP 0-shot prompt ablation (15 categories, %)

| Prompt variant | Image AUROC (global) | Image AUROC (peak) | Pixel AUROC | AU-PRO 30% | AU-PRO 5% | Seg-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Compact 9 (3 templates x 3 states) | 82.6 | 81.1 | 76.8 | 51.8 | 21.0 | 21.8 |
| CVPR 2023 CPE (22 templates x 7 normal / 4 abnormal) | 90.4 | 85.4 | 82.4 | **62.1** | **28.0** | **24.8** |
| Extended CPE (22 templates x 7 normal / 9 abnormal) | **90.5** | **86.3** | **82.4** | 60.9 | 26.9 | 23.9 |

### 5.3 Same-GPU speed vs accuracy benchmark (NVIDIA A100 MIG `1g.10gb`)

| Configuration | Res (px) | Median ms/img | Relative latency | Image AUROC (%) | AU-PRO 30% (%) |
|---|---:|---:|---:|---:|---:|
| AnomalyDINO 1-shot (EXP-001 job `12972`, same slice) | 448 | **99.0** | 0.78x | 96.5 | 91.7 |
| AnomalyDINO 1-shot (seed 0, this run) | 672 | **127.2** | 1.00x | 96.6 (s0: 97.0) | 92.7 (s0: 92.7) |
| AnomalyDINO 0-shot batched (this run) | 448 | 152.0 | 1.19x | 93.0 | 88.7 |
| WinCLIP 0-shot CPE (this run) | 240 | 363.1 | 2.85x | 90.4 | 62.1 |
| WinCLIP+ 1-shot (this run) | 240 | 363.6 | 2.86x | 94.2 | 84.2 |
| WinCLIP+ 4-shot (this run) | 240 | 363.7 | 2.86x | 95.4 | 85.4 |
| WinCLIP+ 16-shot (this run) | 240 | 364.9 | 2.87x | 96.1 | 86.3 |
| AnomalyDINO 0-shot batched (this run) | 672 | 677.7 | 5.33x | 94.2 | 91.6 |

![Speed vs localization tradeoff on A100 1g.10gb and WinCLIP 0-shot prompt ablation](speed_vs_accuracy.png)

Real measured timings on the same A100 `1g.10gb` slice. Look at the top-left corner of the left panel: 1-shot AnomalyDINO (448 and 672 px) dominates WinCLIP and WinCLIP+ on both speed (~2.9x to 3.7x faster) and localization (+6 to +31 PRO points).

### 5.4 Per-category breakdown (AUROC / AU-PRO 30%, %, 3-seed means for WinCLIP+)

| Category | DINOv2 0-shot 448 AUROC / PRO | DINOv2 0-shot 672 AUROC / PRO | WinCLIP 0-shot CPE AUROC / PRO | WinCLIP+ 1-shot AUROC / PRO | WinCLIP+ 4-shot AUROC / PRO | WinCLIP+ 16-shot AUROC / PRO |
|---|---|---|---|---|---|---|
| bottle | 97.9 / 96.0 | 98.3 / 96.1 | 98.6 / 70.5 | 99.5 / 85.7 | 99.6 / 86.0 | 99.8 / 86.0 |
| cable | 91.2 / 89.0 | 92.6 / 91.5 | 85.0 / 40.2 | 91.7 / 72.9 | 91.5 / 74.8 | 92.2 / 76.6 |
| capsule | 92.7 / 97.2 | 94.2 / 97.7 | 68.7 / 66.8 | 77.5 / 89.2 | 86.0 / 91.4 | 86.8 / 92.0 |
| carpet | 96.7 / 96.7 | 99.3 / 97.3 | 99.3 / 66.9 | 99.7 / 95.4 | 99.7 / 94.7 | 99.7 / 93.5 |
| grid | 93.7 / 91.0 | 95.5 / 95.5 | 99.2 / 49.8 | 99.3 / 80.1 | 99.4 / 85.6 | 99.6 / 85.6 |
| hazelnut | 79.9 / 84.8 | 82.5 / 87.3 | 92.4 / 81.3 | 96.8 / 93.0 | 97.6 / 93.6 | 98.1 / 93.8 |
| leather | 100.0 / 96.4 | 100.0 / 98.0 | 100.0 / 86.1 | 100.0 / 98.0 | 100.0 / 97.8 | 100.0 / 97.3 |
| metal_nut | 86.2 / 84.5 | 87.4 / 84.7 | 95.4 / 37.0 | 99.4 / 74.6 | 99.5 / 78.7 | 99.8 / 80.8 |
| pill | 92.7 / 96.7 | 94.2 / 97.2 | 81.5 / 68.1 | 91.9 / 91.9 | 93.5 / 92.3 | 94.1 / 92.7 |
| screw | 86.7 / 92.1 | 86.9 / 94.5 | 72.1 / 70.9 | 82.1 / 85.0 | 82.7 / 86.7 | 86.7 / 89.5 |
| tile | 99.4 / 81.6 | 99.3 / 86.6 | 99.9 / 50.4 | 99.9 / 76.4 | 99.9 / 75.9 | 100.0 / 75.5 |
| toothbrush | 100.0 / 96.5 | 100.0 / 96.9 | 85.8 / 67.3 | 96.0 / 80.6 | 97.2 / 79.9 | 95.4 / 83.3 |
| transistor | 95.1 / 72.4 | 93.8 / 74.8 | 89.0 / 45.8 | 88.0 / 65.5 | 89.3 / 65.7 | 93.6 / 70.7 |
| wood | 84.4 / 77.3 | 90.3 / 87.3 | 97.6 / 57.0 | 99.2 / 86.0 | 99.3 / 86.5 | 99.4 / 86.5 |
| zipper | 98.7 / 78.1 | 99.3 / 88.0 | 91.1 / 72.8 | 92.5 / 89.6 | 96.2 / 90.8 | 96.9 / 91.3 |

## 6. Observations

- **AnomalyDINO 0-shot PRO is surprisingly high (91.6% at 672 px, 88.7% at 448 px).** Even without any labeled normal references, mutual patch scoring across the test batch comes within 1.1 points of 1-shot AnomalyDINO localization (92.7%) and beats 16-shot WinCLIP+ (86.3%) by 5.3 points. Its two tradeoffs are that it requires a batch of mostly normal test images and mutual scoring at 672 px slows down to 678 ms/image because each image compares 2,304 patches against 100k to 380k batch patches.
- **Prompt engineering matters enormously for 0-shot WinCLIP.** Switching from 9 prompts (`compact_9`) to the CVPR 2023 22-template CPE raised image AUROC from 82.6% to 90.4% (+7.8 pp) and AU-PRO 30% from 51.8% to 62.1% (+10.3 pp) using identical visual features. Adding 5 extra defect words (`cpe_extended`) barely moved AUROC (+0.1 pp) and slightly lowered PRO (-1.1 pp), confirming EXP-003 and EXP-004's pattern that extra defect-word prompts dilute localization.
- **WinCLIP+ text vs visual tradeoff.** At 1, 4, and 16 shots, fusing text prompts with the visual memory bank boosts image AUROC (+4.2 pp at 1-shot, +2.3 pp at 4-shot, +0.7 pp at 16-shot over visual-only), because text priors help reject normal pose/appearance variation when references are scarce. For pixel localization, however, visual-only CLIP memory actually beats fused WinCLIP+ at every shot count (86.6% vs 84.2% at 1-shot; 89.6% vs 86.3% at 16-shot) because the text map is much noisier than nearest-neighbor visual matching.
- **WinCLIP is slower, not faster, than AnomalyDINO.** On the same A100 `1g.10gb` slice, WinCLIP/WinCLIP+ spends 363 ms/image encoding 366 masked sliding windows (`1 + 196 + 169`) through ViT-B/16+, whereas 1-shot AnomalyDINO needs only a single forward pass of ViT-S/14 plus a fast nearest-neighbor lookup (99 ms at 448 px, 127 ms at 672 px). Scaling WinCLIP+ from 1 to 16 shots adds less than 1.5 ms/image because the memory lookup is tiny compared with window encoding.

## 7. Conclusion

On MVTec AD, AnomalyDINO (DINOv2-S/14) beats WinCLIP / WinCLIP+ at every shot count (0, 1, 4, and 16 shots) on both image AUROC (+2.3 to +3.9 points) and localization AU-PRO 30% (+7.7 to +29.5 points), while also running **2.9x faster** in few-shot mode (127 ms vs 364 ms per image at 672 vs 240 px on the same A100 slice). WinCLIP's unique advantage is **true single-image zero-shot detection** (90.4% AUROC with zero references and no test batch, where AnomalyDINO cannot operate on a single isolated image).

## 8. Next steps

- Inspect why DINOv2 and OpenCLIP localize differently via self-attention maps in [EXP-006](../2026-12-12_mvtec-ad-attention-localization/REPORT.md).
- Test whether SAM ViT-B refines AnomalyDINO and WinCLIP+ localization boundaries in [EXP-007](../2026-12-12_mvtec-ad-sam-refinement/REPORT.md).
- If combining both models is explored later, fuse WinCLIP 0-shot global text score with AnomalyDINO visual scores (specifically on categories where WinCLIP excels, such as `hazelnut`, `metal_nut`, `wood`, and `transistor`).

## 9. Files

- [Full machine-readable metrics (Parts 1 and 2)](metrics.json)
- [Shot scaling figure](shots_auroc_pro_curves.png) and [speed vs accuracy figure](speed_vs_accuracy.png)
- [Runner script](../../jobs/mvtec_study.py), [Slurm job](../../jobs/mvtec_study.sbatch), and [Colab launcher](../../jobs/run_mvtec_study_colab.sh)
- Raw job outputs (git-ignored): `results/mvtec-study-13611/` (Mac) and `~/anomalydino/results/mvtec-study-13611/` (DGX HOME)
- [Chronological index](../../EXPERIMENTS.md)
