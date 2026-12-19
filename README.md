# AnomalyDINO: Few-Shot Industrial Visual Anomaly Detection

Reproducing and extending [AnomalyDINO](https://arxiv.org/abs/2405.14088) (WACV 2025) for few-shot and zero-shot industrial defect detection and pixel-level localization across **MVTec AD** (15 categories) and **MVTec AD 2** (8 categories, multiple lighting conditions).

The project compares frozen **DINOv2** patch embeddings against a small normal reference bank, then benchmarks **DINOv3**, **WinCLIP / WinCLIP+** (OpenCLIP), self-attention localization, **Segment Anything (SAM ViT-B)** mask refinement, **dual-memory (normal + few defect shots)** scoring, unsupervised defect **clustering & 2D PCA/t-SNE maps**, **autoencoder embeddings** (`MAE`, `Feature-AE`, `Conv-AE`), **knowledge distillation** (`ResNet18`, `MobileNetV3-Small`), and **ONNX Runtime / NVIDIA TensorRT** edge deployment across controlled shot counts, resolutions, and lighting shifts.

## Key results

All experiments are logged with full hardware, runtime, and per-category tables in [`EXPERIMENTS.md`](EXPERIMENTS.md).

| ID | Experiment | Headline result | Report |
|---|---|---|---|
| **EXP-001** | AnomalyDINO 1-shot reproduction on MVTec AD (672 vs 448 px) | Exact paper match: **96.6%** image AUROC / **92.7%** PRO at 672 px (**96.5% / 91.7%** at 448 px, ~2x faster) | [REPORT](experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md) |
| **EXP-002** | MVTec AD 2: 1 to 32 shots, 6 lighting conditions, DINOv3, memory-light PRO | 4 shots: **72.6 ± 2.7%** image AUROC, **41.1%** AU-PRO 5%; lighting shifts cost 0 to 4 pts; DINOv3 trails DINOv2 (-4 AUROC, -12 AU-PRO 5%); PRO RAM cut from 55 GB to 0.4 GB | [REPORT](experiments/2026-12-09_mvtec-ad2-shots-lighting/REPORT.md) |
| **EXP-003** | Zero-shot WinCLIP generic vs specific prompts on MVTec AD 2 (`can`, `walnuts`) | Specific prompts underperform generic prompts (-4.1 pp and -3.2 pp AU-PRO 5%) | [REPORT](experiments/2026-12-12_mvtec-ad2-winclip-prompts/REPORT.md) |
| **EXP-004** | Zero-shot WinCLIP generic vs specific prompts on MVTec AD (15 categories) | Generic: **83.9%** AUROC / **55.9%** AU-PRO 30% (matches 1-shot DINOv2 on 5 textures at 99.4%); specific prompts drop -7.2 / -13.1 pp | [REPORT](experiments/2026-12-12_mvtec-ad-winclip-prompts/REPORT.md) |
| **EXP-005** | AnomalyDINO vs WinCLIP & WinCLIP+ (0/1/4/16 shots) + same-GPU timing | DINOv2 batched 0-shot: **94.2%** AUROC / **91.6%** PRO; WinCLIP+ 0/1/4/16-shot: 90.4 / 94.2 / 95.4 / 96.1% AUROC; AnomalyDINO 1-shot is **2.9x faster** (127 vs 364 ms) | [REPORT](experiments/2026-12-12_mvtec-ad-dinov2-vs-winclip-shots/REPORT.md) |
| **EXP-006** | DINOv2 vs OpenCLIP self-attention localization on MVTec AD (1,725 images) | Raw CLS attention PRO 30%: **66.7%** for DINOv2 (35.6% peak-in-mask) vs **46.4%** for OpenCLIP (1.9% peak-in-mask due to border attention sinks) | [REPORT](experiments/2026-12-12_mvtec-ad-attention-localization/REPORT.md) |
| **EXP-007** | Hotspot-prompted SAM (ViT-B) refinement on MVTec AD (15 categories) | Improves 1-shot AnomalyDINO 672 px (**+0.63 pp** PRO 30% to **93.3%**, **+2.53 pp** PRO 5% to **79.7%**, **+1.16 pp** F1); degrades coarse 240 px WinCLIP+ (-2.11 pp PRO) | [REPORT](experiments/2026-12-12_mvtec-ad-sam-refinement/REPORT.md) |
| **EXP-008** | Per-category SAM parameter tuning (5 categories, 2 tune / 8 held-out) | Beats raw AnomalyDINO by **+13.6 pp held-out IoU** (53.6% vs 40.0%) and **+9.5 pp F1** (`tile` +61.3 pp IoU to 84.2%, `screw` +12.3 pp, `leather` +10.4 pp) | [REPORT](experiments/2026-12-13_mvtec-ad-sam-per-category-tuning/REPORT.md) |
| **EXP-009** | Fixed multi-blob & area-guarded SAM across all 15 MVTec AD categories | Whole-screw false positive eliminated; **47.9% vs 39.3% raw held-out IoU (+8.6 pp, 10/15 wins)** and **58.3% vs 52.3% F1** (`tile` +43.9, `hazelnut` +30.8, `pill` +18.4, `screw` +16.3 pp) | [REPORT](experiments/2026-12-13_mvtec-ad-sam-fixed/REPORT.md) |
| **EXP-010** | Dual-memory AnomalyDINO (16 normal + 1/4 defect shots) on MVTec AD & MVTec AD 2 | MVTec AD: **98.17% -> 99.14% AUROC** (`screw` +6.3 pp) & **+1.86 pp PRO 30%** (`transistor` +13.4, `zipper` +10.1 pp). MVTec AD 2 (zero scene leakage): **+1.7 to +7.3 pp AUROC** & **+3.3 to +5.9 pp PRO 5%** across all 6 lighting shifts (`fabric` +15.2 pp) | [REPORT](experiments/2026-12-13_dual-memory-normal-defect/REPORT.md) |
| **EXP-011** | Defect-type clustering, classification & 2D PCA/t-SNE maps (14 MVTec AD cats) | Zero-GT DINOv2 embeddings: **K-Means 75.6% Purity / 0.56 ARI** (beats GMM 0.52, Hier. 0.29, HDBSCAN 0.26); **4-shot cosine 76.4% F1** (`0.003 ms`), **5-fold LogReg 86.7% F1** (`0.57` Cross-Entropy); 2D `screw` patch map separates normal parts from all 5 defects | [REPORT](experiments/2026-12-13_defect-clustering-classification-2d/REPORT.md) |
| **EXP-012** | Autoencoder embeddings benchmark (`MAE`, `Feature-AE` on DINOv2, `Conv-AE`) on MVTec AD | **Feature-AE on DINOv2** (`384->64->384`) hits **98.14% AUROC** with **zero memory bank (0.4 MB) & 67x faster scoring (`0.69 ms`)**, and 64-D latent k-NN **ties DINOv2 (98.31%)** at 6x smaller size; pixel AEs lag (MAE 84.6%, Conv-AE 79.8% / 68.8%) | [REPORT](experiments/2026-12-14_autoencoder-embeddings-benchmark/REPORT.md) |
| **EXP-013** | Knowledge Distillation (`ResNet18`, `MobileNetV3-Small`) & edge benchmark on AD1 & AD2 | **Teacher FP16 + Feature-AE** (43 MB, zero bank) wins overall (**98.11% @ 448 px**, **96.11% @ 224 px**, **70.7% AD2**); Student-Only CNNs trade AUROC (`86.5%` / `82.2%`) for extreme CPU speed; **`ResNet18` T-S Discrepancy beats Teacher on AD2 regular (`74.6% vs 69.8%`, +4.8 pp)** | [REPORT](experiments/2026-12-14_knowledge-distillation-edge/REPORT.md) |
| **EXP-014** | Production runtime benchmark: PyTorch vs ONNX Runtime 1.32 vs NVIDIA TensorRT 11.5 | Bit-exact parity (`TRT max diff <= 0.00038`); **ONNX CPU** gives **1.2x–5.3x** (`MobileNetV3` **504 FPS**, `DINOv2 224px` **12.9 FPS** on 4-core CPU); **TensorRT FP16** gives **1.4x–10.9x** (`DINOv2 224px` **272 FPS**, `ResNet18` **1,140 FPS**, `MobileNetV3` **1,791 FPS**) | [REPORT](experiments/2026-12-14_onnx-tensorrt-runtime/REPORT.md) |

## Repository layout

- [`EXPERIMENTS.md`](EXPERIMENTS.md): full chronological experiment index and summary table.
- [`PROJECT_ROADMAP.md`](PROJECT_ROADMAP.md): question-led research roadmap and planned extensions.
- [`MVTEC_AD_OVERVIEW.md`](MVTEC_AD_OVERVIEW.md): dataset statistics, defect-size distribution in DINOv2 patches, and audit findings.
- `experiments/`: dated experiment folders, each containing a `REPORT.md`, compact tables, and figures.
- `scripts/`: dataset audit, evaluation, visualization, and benchmark scripts.
- `jobs/`: Slurm batch scripts for GPU runs.
- `reports/`: dataset audits and shared summary artifacts.

## Data and reproducibility

- **Datasets:** MVTec AD and MVTec AD 2 (CC BY-NC-SA 4.0, non-commercial) are excluded from Git under `data/`. Place official archives in `data/archives/` and extract MVTec AD to `data/mvtec_ad/`.
- **Integrity check:** `.venv/bin/python scripts/audit_mvtec_ad.py data/mvtec_ad reports/mvtec_ad_audit.md` (0 issues expected).
- **Large outputs:** Raw anomaly maps, embeddings, and per-run artifacts stay git-ignored under `results/`.

## Stack

**Python · PyTorch · DINOv2 · DINOv3 · OpenCLIP · MAE · Segment Anything (SAM) · ONNX Runtime · TensorRT · scikit-learn · FAISS · SciPy · Matplotlib**
