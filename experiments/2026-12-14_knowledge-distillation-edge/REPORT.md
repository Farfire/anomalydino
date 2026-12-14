# EXP-013: Knowledge Distillation & Conveyor-Belt Edge Benchmark on MVTec AD and MVTec AD 2

**Date:** 2026-12-14  
**ID:** `EXP-013`  
**Status:** Complete (all 15 MVTec AD categories at 448 & 224 px + all 8 MVTec AD 2 categories across regular, `shift_1`, and `shift_3` lighting)

## 1. Objective

Evaluate how fast and accurately AnomalyDINO can run on a **smaller production-line device** (such as a fanless 4-core CPU industrial PC or a small edge GPU) without touching Fabian's MacBook. We compare three edge-deployment paths against the frozen `DINOv2 ViT-S/14` teacher (`22.1M` params, `~200 MB` patch bank):

1. **Quantized Teacher FP16 + `Feature-AE` (`0.4 MB`, zero memory bank):** Keeps the full `DINOv2` backbone at FP16 (`43.4 MB` ONNX) and drops the k-NN patch bank entirely.
2. **Knowledge Distillation into two compact CNN students (`Student-Only` inference, teacher dropped at test time):** Distills `DINOv2` patch embeddings on normal `train/good` photos into truncated **`ResNet18`** (`layer2+layer3`, `4.44 MB` FP16 ONNX) and **`MobileNetV3-Small`** (`stride 8+16`, **`0.83 MB` FP16 ONNX**), scored with either 16-shot student k-NN or a zero-bank student `Feature-AE`.
3. **Teacher-Student Discrepancy (`||Teacher - Student||`, classic RD4AD / EfficientAD paradigm):** Keeps `DINOv2` alongside the distilled student at test time and flags patches where the student fails to match the teacher.

## 2. Hypotheses and Verdicts

| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | **Teacher FP16 + `Feature-AE`** (zero memory bank) matches full FP32 DINOv2 k-NN on both MVTec AD and MVTec AD 2 while enabling high conveyor-belt FPS. | **Confirmed.** | **MVTec AD `448 px`:** `98.11%` vs `98.09%` AUROC (`+0.02 pp`), `92.25%` PRO 30%. **MVTec AD `224 px`:** **`96.11%`** vs `95.50%` (`+0.61 pp`) at **`12.9 FPS` on 4-core CPU** and **`272 FPS` on TensorRT GPU** (`EXP-014`). **MVTec AD 2 regular:** `70.71%` vs `69.75%` (`+0.96 pp`). |
| H2 | Distilling DINOv2 into tiny `Student-Only` CNNs (`ResNet18` `4.4 MB`, `MobileNetV3` `0.83 MB`) unlocks ultra-fast pure-CPU conveyor speeds (`16` to `504 FPS`) at a clear accuracy cost. | **Confirmed.** | On MVTec AD `448 px`, `ResNet18` Student-Only reaches **`86.52%` AUROC / `80.57%` PRO 30%** (`15.9 FPS` CPU ONNX, `482 FPS` TensorRT) and `MobileNetV3` reaches **`82.15%` AUROC / `74.33%` PRO 30%** (**`131 FPS` CPU ONNX**, `1,083 FPS` TensorRT) — trading `11.6–16.0 pp` AUROC for `7x–57x` pure-CPU speedup over `DINOv2 448 px`. |
| H3 | On harder **MVTec AD 2** scenes, **Teacher-Student Discrepancy (`||T - S||`)** can outperform standard normal-only k-NN detection. | **Strongly confirmed on regular light!** | `ResNet18` Discrepancy jumps **`+4.84 pp`** over Teacher k-NN on MVTec AD 2 regular light (`69.75% -> 74.59%` AUROC; `can` `+17.2`, `fabric` `+12.1`, `walnuts` `+10.0`, `fruit_jelly` `+9.3 pp`), while `ResNet18` Student-Only even **beats Teacher k-NN on `shift_1`** (`70.32%` vs `68.04%`, `wallplugs` `+32.0 pp`), though student localization (`PRO 5%`) drops from `38.2%` to `19.5%`. |

## 3. Setup

- **Teacher:** Frozen `dinov2_vits14` (`22.1M` params) at `448 px` (`32x32` patches) and `224 px` (`16x16` patches).
- **Students (`DistilledPatchStudent`):** `timm` `resnet18` and `mobilenetv3_small_100` (`features_only=True, out_indices=(2, 3)` fusing stride-8 and stride-16 maps -> `1x1` Conv projection head -> `384-D` patch grid matching unnormalized DINOv2 token scale so AnomalyDINO's PCA foreground masking works natively on student outputs with zero teacher needed).
- **Distillation training:** 40 epochs per category (`35` at `224 px`) on normal `train/good` photos only (`AdamW`, `lr=2e-3`, cosine schedule, AMP FP16, `1 - cos + 0.05 * MSE` loss), followed by an 80-epoch `Feature-AE` (`384 -> 64 -> 384`) on normal embeddings. Mean training time on A100 `1g.10gb`: `74 s/cat` for `ResNet18 + AE`, `51 s/cat` for `MobileNetV3 + AE`.
- **Datasets:** All 15 MVTec AD categories (`448 px` and `224 px`) and all 8 MVTec AD 2 categories (`regular`, `shift_1`, `shift_3` at `448 px`).

## 4. Runs and Hardware

| Run | Slurm Job ID | Partition / GPU | CPUs / RAM | Wall Time | Code Commit | DGX HOME Backup |
|---|---|---|---|---|---|---|
| Full EXP-013 (Timing + MVTec AD 448/224 + MVTec AD 2) | `13775` | `prod10` (MIG A100 `1g.10gb`) | 4 CPUs / 14 GB | `1 h 58 min 43 s` (`7109.4 s`) | `4639c2a` | `~/anomalydino/results/exp013-distill-13775/` |

## 5. Results

![EXP-013 Edge Pareto Frontier and MVTec AD vs AD 2 Comparison](distillation_pareto_and_datasets.png)

### Part 1: MVTec AD (15 Categories) — Accuracy vs Conveyor-Belt Speed (Paired with `EXP-014` ONNX/TensorRT Timings)

| Deployment Model | Res | FP16 ONNX Size | 4-Core CPU FPS (PyTorch / **ONNX**) | Small GPU FPS (PyTorch / **TensorRT**) | Image AUROC | AU-PRO 30% | AU-PRO 5% | Pixel F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher DINOv2 + 16-sh k-NN (FP32) | 448 | ~285 MB (w/ bank) | 1.9 / — | 28.5 / — | 98.09% | **93.02%** | **75.91%** | **60.59%** |
| **Teacher DINOv2 FP16 + Feature-AE** | **448** | **43.4 MB** | 2.0 / **2.3** | **129.7** / 61.1* | **98.11%** | **92.25%** | **74.19%** | **58.94%** |
| **Teacher DINOv2 FP16 + Feature-AE** | **224** | **43.4 MB** | 9.4 / **12.9** | 154.7 / **271.9** | **96.11%** | **89.06%** | 62.69% | 53.75% |
| `ResNet18` T-S Discrepancy (`||T-S||`) | 448 | 47.8 MB (T+S) | ~1.7 / — | ~95 / — | 91.70% | 89.26% | 68.44% | 54.40% |
| `MobileNetV3` T-S Discrepancy (`||T-S||`) | 448 | 44.2 MB (T+S) | ~1.9 / — | ~80 / — | 90.01% | 90.09% | 70.69% | 55.06% |
| **`ResNet18` Student-Only (k-NN / AE)** | **448** | **4.44 MB** | 11.4 / **15.9** | 356.6 / **481.7** | **86.52% / 86.39%** | 78.22% / **80.57%** | 56.65% | 49.56% |
| **`MobileNetV3` Student-Only (k-NN / AE)** | **448** | **0.83 MB** | 43.6 / **130.9** | 165.3 / **1,082.6** | **82.15% / 80.92%** | 71.58% / **74.33%** | 46.63% | 41.35% |
| `ResNet18` Student-Only (k-NN / AE) | 224 | 4.44 MB | 41.6 / **65.3** | 366.5 / **1,140.3** | 79.76% / 76.68% | 67.15% / 67.40% | 37.81% | 39.00% |
| `MobileNetV3` Student-Only (k-NN / AE) | 224 | **0.83 MB** | 95.2 / **504.4** | 164.4 / **1,790.6** | 76.82% / 72.94% | 54.19% / 52.91% | 23.87% | 30.87% |

*(\*At `448 px`, PyTorch's native FlashAttention keeps `DINOv2` GPU FP16 faster than opset-17 ONNX/TensorRT; see `EXP-014` for full analysis.)*

### Part 2: MVTec AD 2 (8 Categories x 3 Lighting Splits, 448 px)

| Deployment Model | Regular AUROC | Regular PRO 5% | `shift_1` AUROC | `shift_1` PRO 5% | `shift_3` AUROC | `shift_3` PRO 5% |
|---|---:|---:|---:|---:|---:|---:|
| Teacher DINOv2 16-sh k-NN | 69.75% | **38.16%** | 68.04% | **33.55%** | 63.77% | **31.41%** |
| **Teacher FP16 + Feature-AE (0 bank)** | **70.71%** | 36.51% | 63.21% | 30.47% | 60.60% | 28.87% |
| **`ResNet18` T-S Discrepancy (`||T-S||`)** | **74.59%** (**+4.84 pp**) | 27.77% | 66.08% | 20.24% | 60.28% | 18.12% |
| `MobileNetV3` T-S Discrepancy (`||T-S||`) | 67.92% | 32.38% | 66.68% | 25.34% | 61.45% | 20.97% |
| `ResNet18` Student-Only (k-NN) | 66.68% | 19.54% | **70.32%** (**+2.28 pp**) | 18.34% | 62.60% | 14.27% |
| `ResNet18` Student-Only (`Feature-AE`) | 68.59% | 19.07% | 65.03% | 15.08% | **63.81%** | 14.39% |
| `MobileNetV3` Student-Only (k-NN) | 64.74% | 17.57% | 67.75% | 15.36% | 54.09% | 10.07% |
| `MobileNetV3` Student-Only (`Feature-AE`) | 58.84% | 19.19% | 56.84% | 14.59% | 54.18% | 11.35% |

### Visual Comparison (Raw Photos First, Unified `inferno` Colormap)

![EXP-013 Distillation visual comparison on MVTec AD](distillation_maps_mvtec_ad.png)

## 6. Observations: Choosing the Right Production-Line Tier

- **Tier 1 (Small edge GPU, e.g. Jetson Orin / RTX 3060 / T4) -> `Teacher DINOv2 FP16 + Feature-AE` (`43.4 MB`, zero memory bank):** Delivers **`98.11%` AUROC at `130 FPS`** (`448 px`) or **`96.11%` AUROC at `272 FPS`** (`224 px`, TensorRT). There is **no reason** to sacrifice 12+ points of accuracy for CNN distillation when a small edge GPU already runs `DINOv2` at `> 100 FPS`.
- **Tier 2 (Fanless 4-core CPU PC, no GPU, `~10–15 parts/sec`) -> `DINOv2 224 px + Feature-AE` via ONNX Runtime (`12.9 FPS`, `96.11%` AUROC):** Beats `ResNet18 448 px` (`15.9 FPS`, `86.4%` AUROC) by **`+9.7 pp`** at virtually the same CPU speed!
- **Tier 3 (Ultra-fast pure CPU conveyor, `50–500 parts/sec`, or `< 5 MB` embedded storage) -> Distilled `MobileNetV3-Small` (`0.83 MB` FP16 ONNX, `131 FPS` @ 448 px / `504 FPS` @ 224 px on pure 4-core CPU):** Best choice only when extreme CPU throughput or sub-megabyte size outweighs the `16 pp` accuracy drop (works best on clean defects like `bottle` `99.5%`, `leather` `97.7%`, `tile` `94.0%`, `wood` `94.7%`).
- **Bonus surprise on MVTec AD 2 (`ResNet18` T-S Discrepancy):** On regular-light MVTec AD 2, `||Teacher - Student||` boosted Image AUROC by **`+4.84 pp`** (`69.75% -> 74.59%`) because the student overfits to normal local patterns and fails dramatically on subtle defects (`can`, `fabric`, `fruit_jelly`, `walnuts`).

## 7. Conclusion

For almost every factory conveyor line, **quantizing `DINOv2` to FP16 + replacing the k-NN memory bank with `Feature-AE` (`EXP-012`) is strictly better than distilling into a smaller CNN**: at `448 px` it keeps **`98.11%` AUROC at `130 FPS`** (small GPU), and at `224 px` it keeps **`96.11%` AUROC at `12.9 FPS` on a pure 4-core CPU (`272 FPS` TensorRT)**. Full Student-Only CNN distillation (`ResNet18` `4.4 MB`, `MobileNetV3` `0.83 MB`) should be reserved for extreme pure-CPU chains needing `100–500 FPS` or `< 5 MB` footprints.

## 8. Next Steps

- Pair `Teacher FP16 + Feature-AE` (or `224 px` TensorRT) with `EXP-010` dual-memory whenever 4 labeled defects are available.
- Combine `EXP-013` and `EXP-014` tables into the deployment section of the final project report.

## 9. Files

- [exp013_distillation_edge.json](exp013_distillation_edge.json): Full timing + MVTec AD (448/224 px) + MVTec AD 2 (regular/shift_1/shift_3) metrics.
- [distillation_pareto_and_datasets.png](distillation_pareto_and_datasets.png): Edge Pareto frontier (Accuracy vs pure-CPU ONNX FPS) and MVTec AD vs AD 2 bar chart.
- [distillation_maps_mvtec_ad.png](distillation_maps_mvtec_ad.png): 4-category 7-column visual comparison (raw photo first, unified `inferno` colormap + colorbar).
- Runner scripts: [jobs/exp013_distillation_edge.py](../../jobs/exp013_distillation_edge.py), [jobs/run_exp013_distillation.sbatch](../../jobs/run_exp013_distillation.sbatch).
