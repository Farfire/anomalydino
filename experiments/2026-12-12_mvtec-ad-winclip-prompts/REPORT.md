# EXP-004: Zero-shot WinCLIP prompt comparison on original MVTec AD

**Date** 2026-12-12. **Status** completed. **Backend** Google Colab, NVIDIA L4.

## 1. Objective

Evaluate zero-shot WinCLIP with paired generic and defect-specific prompts across all 15 categories of the original MVTec AD benchmark (1,725 test images), and compare macro whole-image AUROC and localization AU-PRO 30% against the 1-reference AnomalyDINO DINOv2 baseline from [EXP-001](../2026-12-07_mvtec-1shot-reproduction/REPORT.md).

## 2. Hypotheses

- **H1** Defect-specific prompts improve 15-category macro whole-image AUROC over generic prompts. Verdict: unsupported (-7.2 percentage points, lower in 11 of 15 categories).
- **H2** Defect-specific prompts improve 15-category macro AU-PRO 30% over generic prompts. Verdict: unsupported (-13.1 percentage points, lower in 11 of 15 categories).
- **H3** Zero-shot WinCLIP matches the 1-shot AnomalyDINO DINOv2 672 px baseline (96.6% image AUROC, 92.7% AU-PRO 30%). Verdict: unsupported overall (-12.8 points image AUROC, -36.8 points AU-PRO 30% for generic WinCLIP), though generic WinCLIP matches AnomalyDINO on whole-image AUROC across the 5 texture categories (99.4% vs 99.4%).

## 3. Setup

- **Dataset** Official MVTec AD test split: 15 categories (5 textures, 10 objects), 1,725 test images (467 normal, 1,258 defective) and all 1,258 binary pixel masks. The archive uploaded to Colab matched the official SHA-256 checksum (`cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d`). Ground-truth masks were used only during evaluation.
- **Model** Frozen OpenCLIP `ViT-B-16-plus-240` with `laion400m_e31` weights, zero normal reference images. Runner commit `357fe7d`, OpenCLIP `2.32.0`, PyTorch `2.14.1+cu130`.
- **Inputs and scoring** Each image is resized to 240 x 240 with bicubic resampling. Overlapping 2 x 2 and 3 x 3 masked patch windows are combined with the full-image embedding by harmonic averaging, producing a 15 x 15 score grid.
- **Prompts** Both variants share the same 3 templates (`a photo of {}`, `a close-up of {}`, `an inspection image of {}`) and 3 normal state descriptions per category. Generic prompts use 3 generic anomaly phrases (`with a defect`, `with damage`, `with an anomaly`); specific prompts average the text embeddings of 3 category-tailored defect descriptions. Exact wording is in [jobs/ad2_winclip.py](../../jobs/ad2_winclip.py) and [metrics.json](metrics.json).
- **Difference from the published WinCLIP paper** This pilot uses a compact 9-prompt ensemble per state (3 templates x 3 states) and a single-sigmoid margin score (`(cos(x, e_anom - e_norm)) / 0.07`), rather than the paper's larger compositional prompt ensemble (22 templates x 7 normal and 5 anomalous states) and softmax over normalized prototypes. The CVPR 2023 WinCLIP paper reports 91.8% image AUROC, 85.1% pixel AUROC, and 64.6% PRO for zero-shot MVTec AD; our compact prompt setup is expected to score lower.
- **Baseline reference** [EXP-001](../2026-12-07_mvtec-1shot-reproduction/REPORT.md): AnomalyDINO DINOv2 ViT-S/14, 1 normal reference image, 3 seeds, agnostic preprocessing, at 672 px (96.6% image AUROC, 96.8% pixel AUROC, 92.7% AU-PRO 30%) and 448 px (96.5% image AUROC, 96.3% pixel AUROC, 91.7% AU-PRO 30%).

[WinCLIP paper](https://arxiv.org/abs/2303.14814) · [AnomalyDINO paper](https://arxiv.org/abs/2405.14529)

## 4. Runs and hardware

The completed run executed on Google Colab with an NVIDIA L4 GPU (`2.14.1+cu130`, OpenCLIP `2.32.0`). Total wall time inside the script for model setup, scoring all 1,725 images, saving compressed `.npz` maps, and computing streaming pixel metrics was **359.3 s** (6.0 min), including **13.7 s** for model setup. Overall median GPU inference time per image was **81.6 ms** (p95: **85.2 ms**; category medians ranged from 78.4 ms on cable to 85.3 ms on zipper).

DGX fallback job `13607` (`prod10`, A100 `1g.10gb`, 4 CPU, 12 GB RAM, 1 h limit, commit `357fe7d`) remained pending for GPU resources and was cancelled at `2026-12-12 13:09:31` with `00:00:00` elapsed once Colab began scoring. All 1,725 `.npz` score-map files, `summary.json`, and `macro_comparison.json` were downloaded to `results/mvtec-winclip-colab/output/` on the Mac and verified (15 categories, 467 normal, 1,258 defective, all 1,725 arrays finite with expected shapes).

## 5. Results

### 5.1 Macro summary (15 categories, %)

| Method | Refs | Res (px) | Whole-image AUROC | Peak-map AUROC | Pixel AUROC | AU-PRO 30% | AU-PRO 5% | Median ms/img |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WinCLIP generic (this run) | 0 | 240 | 83.9 | 83.2 | 78.5 | 55.9 | 22.8 | 81.6 (L4) |
| WinCLIP specific (this run) | 0 | 240 | 76.7 | 76.7 | 73.0 | 42.8 | 16.3 | 81.6 (L4) |
| Specific minus generic (pp) | 0 | 240 | -7.2 | -6.4 | -5.5 | -13.1 | -6.5 | shared pass |
| AnomalyDINO 1-shot (EXP-001) | 1 | 448 | 96.5 | n/a | 96.3 | 91.7 | n/a | 114 (A100 3g) |
| AnomalyDINO 1-shot (EXP-001) | 1 | 672 | 96.6 | n/a | 96.8 | 92.7 | n/a | 218 (A100 3g) |

### 5.2 Subgroup averages: 5 textures vs 10 objects (%)

| Subgroup | WinCLIP generic Img AUROC | WinCLIP specific Img AUROC | AnomalyDINO 672 Img AUROC | WinCLIP generic AU-PRO 30% | WinCLIP specific AU-PRO 30% | AnomalyDINO 672 AU-PRO 30% |
|---|---:|---:|---:|---:|---:|---:|
| 5 textures | 99.4 | 98.5 | 99.4 | 58.6 | 54.1 | 95.1 |
| 10 objects | 76.1 | 65.8 | 95.3 | 54.6 | 37.2 | 91.5 |
| All 15 categories | 83.9 | 76.7 | 96.6 | 55.9 | 42.8 | 92.7 |

### 5.3 Per-category breakdown (%)

| Category | Type | N | Gen Img AUROC | Spc Img AUROC | Spc - Gen | DINO 672 Img AUROC | Gen Px AUROC | Spc Px AUROC | Gen AU-PRO 30% | Spc AU-PRO 30% | Spc - Gen | DINO 672 AU-PRO 30% | Median ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| carpet | texture | 117 | 98.2 | 100.0 | +1.7 | 100.0 | 92.7 | 88.1 | 74.8 | 57.0 | -17.8 | 97.8 | 79.5 |
| grid | texture | 78 | 99.9 | 97.0 | -2.9 | 99.1 | 79.4 | 78.8 | 49.9 | 47.3 | -2.6 | 97.2 | 81.5 |
| leather | texture | 124 | 100.0 | 100.0 | +0.0 | 100.0 | 92.0 | 92.1 | 67.1 | 68.3 | +1.2 | 97.9 | 80.5 |
| tile | texture | 117 | 99.2 | 95.8 | -3.4 | 100.0 | 76.8 | 72.3 | 51.2 | 40.7 | -10.5 | 88.0 | 82.4 |
| wood | texture | 79 | 99.6 | 99.6 | -0.1 | 98.0 | 80.3 | 86.3 | 49.9 | 57.1 | +7.2 | 94.7 | 82.0 |
| bottle | object | 83 | 91.8 | 88.7 | -3.2 | 99.7 | 77.1 | 70.9 | 56.0 | 55.8 | -0.2 | 95.9 | 78.9 |
| cable | object | 150 | 68.2 | 49.4 | -18.8 | 92.7 | 48.2 | 58.6 | 11.7 | 17.8 | +6.1 | 89.4 | 78.4 |
| capsule | object | 132 | 65.8 | 70.4 | +4.6 | 90.2 | 85.8 | 64.1 | 60.4 | 15.4 | -45.0 | 97.1 | 78.9 |
| hazelnut | object | 110 | 86.4 | 72.1 | -14.3 | 97.5 | 89.0 | 84.4 | 68.1 | 62.6 | -5.5 | 97.4 | 79.9 |
| metal_nut | object | 115 | 96.5 | 64.6 | -31.9 | 99.9 | 80.8 | 81.6 | 46.2 | 23.1 | -23.0 | 94.2 | 83.6 |
| pill | object | 167 | 68.7 | 50.8 | -17.8 | 93.7 | 49.5 | 22.5 | 65.0 | 21.7 | -43.4 | 97.3 | 82.4 |
| screw | object | 160 | 65.8 | 65.9 | +0.1 | 93.2 | 92.6 | 56.1 | 73.2 | 32.9 | -40.3 | 93.4 | 83.8 |
| toothbrush | object | 42 | 79.2 | 70.6 | -8.6 | 97.4 | 86.6 | 94.0 | 62.4 | 60.1 | -2.3 | 94.0 | 81.5 |
| transistor | object | 100 | 74.0 | 73.5 | -0.5 | 90.9 | 68.6 | 74.1 | 45.9 | 46.6 | +0.7 | 67.3 | 81.7 |
| zipper | object | 151 | 64.7 | 52.3 | -12.4 | 97.4 | 78.5 | 71.2 | 56.8 | 36.1 | -20.7 | 89.2 | 85.3 |

![Per-category comparison of zero-shot WinCLIP and 1-shot AnomalyDINO on MVTec AD](mvtec-winclip-comparison.png)

Real measured data across all 15 MVTec AD categories. Look at the gap between the top five texture rows and the ten object rows on the left panel: zero-shot WinCLIP generic matches 1-shot AnomalyDINO on texture image detection (99.4% vs 99.4%), while lagging on almost every object category and across all 15 categories on AU-PRO 30% (right panel).

## 6. Observations

- **Specific prompts hurt across MVTec AD just as they did in EXP-003.** Averaged over 15 categories, specific wording reduced whole-image AUROC by 7.2 points (losses in 11 categories, gains only in capsule +4.6, carpet +1.7, screw +0.1; leather tied at 100.0%) and AU-PRO 30% by 13.1 points (losses in 11 categories, gains in wood +7.2, cable +6.1, leather +1.2, transistor +0.7). The largest drops were on object categories: metal_nut (-31.9 AUROC, -23.0 AU-PRO 30%), cable (-18.8 AUROC), pill (-17.8 AUROC, -43.4 AU-PRO 30%), capsule (-45.0 AU-PRO 30%), and screw (-40.3 AU-PRO 30%).
- **Why specific prompts degrade (hypothesis, untested).** Averaging three heterogeneous defect descriptions into one text prototype (for example, `a bent or scratched metal nut`, `a discolored metal nut`, and `an upside-down metal nut`) may dilute the text direction against normal parts or trigger spurious matches on normal object geometry. Evaluating the individual defect maps already saved inside the `.npz` files (taking the per-pixel or per-image max across defect prompts instead of averaging their text embeddings) would test this without rerunning inference.
- **Textures vs objects.** Zero-shot WinCLIP generic reaches 99.4% whole-image AUROC on the 5 textures (matching 1-shot AnomalyDINO's 99.4%, slightly ahead on wood 99.6% vs 98.0% and grid 99.9% vs 99.1%). On the 10 objects, it drops to 76.1% vs 95.3% for AnomalyDINO (-19.2 points), with the widest gaps on zipper (-32.7), screw (-27.4), pill (-25.1), cable (-24.4), and capsule (-24.4).
- **Coarse localization.** Generic WinCLIP AU-PRO 30% is 55.9% vs 92.7% for AnomalyDINO 672 px (-36.8 points), and AU-PRO 5% is 22.8%. Resizing images to 240 x 240 yields a 15 x 15 patch grid (one patch spans about 68 x 68 pixels on a 1024 px image), which blurs fine boundaries and small defects even when whole-image detection succeeds.
- **Whole-image vs peak-map score.** Aggregating the image score from the peak of the 15 x 15 map gave almost the same macro AUROC as the full-image embedding (83.2% vs 83.9% generic, 76.7% vs 76.7% specific), though individual categories shifted (zipper +10.3 and transistor +6.1 with peak; metal_nut -11.8 and toothbrush -8.1).

## 7. Conclusion

On all 15 original MVTec AD categories, our compact zero-shot WinCLIP pilot scores **83.9% whole-image AUROC** and **55.9% AU-PRO 30%** with generic prompts, trailing 1-shot AnomalyDINO 672 px (96.6% / 92.7%) by 12.8 and 36.8 points. Switching to averaged defect-specific prompts worsens every macro metric (-7.2 AUROC, -13.1 AU-PRO 30%), replicating the EXP-003 finding from MVTec AD 2 at full benchmark scale. Zero-shot generic WinCLIP is competitive with 1-shot AnomalyDINO on texture-level image classification (99.4% vs 99.4%), but 1 normal reference image with DINOv2 remains much stronger on industrial objects and on pixel localization.

## 8. Next steps

- Test post-hoc max-over-defect-prompts scoring on the saved 1,725 `.npz` files (no GPU needed) to check whether averaging specific text embeddings caused the drop relative to taking the strongest defect-prompt response.
- If a closer reproduction of the published WinCLIP baseline (91.8% AUROC / 64.6% PRO) is wanted, test the full CVPR 2023 compositional prompt ensemble (22 templates x 7 normal and 5 anomalous states) and softmax scoring before combining WinCLIP with AnomalyDINO.
- Return to the MVTec AD 2 roadmap priorities (for example, object-centric cropping or tiled high-resolution inference for tiny defects on can and wallplugs, or combining zero-shot text signals with few-shot DINOv2).

## 9. Files

- [Machine-readable metrics, subgroup averages, and prompt sets](metrics.json)
- [Comparison figure](mvtec-winclip-comparison.png)
- [Local raw outputs and 1,725 score maps](../../results/mvtec-winclip-colab/output/) (git-ignored)
- [Driver](../../jobs/ad2_winclip.py), [DGX fallback script](../../jobs/mvtec_winclip.sbatch), and [streaming evaluator](../../jobs/ad2_eval_stream.py)
- [Chronological index](../../EXPERIMENTS.md)
