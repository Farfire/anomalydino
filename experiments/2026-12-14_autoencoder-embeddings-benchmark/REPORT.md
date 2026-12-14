# EXP-012: Autoencoder Embeddings Benchmark vs Frozen DINOv2 on MVTec AD (15 Categories)

**Date:** 2026-12-14  
**ID:** `EXP-012`  
**Status:** Complete (all 15 MVTec AD categories, detection, localization, 14-category clustering/classification, and 2D maps)

## 1. Objective

Test whether **Autoencoder (AE)** embeddings can match or improve upon frozen DINOv2 (`ViT-S/14`) across anomaly detection, pixel localization, defect-type clustering/classification, and deployment speed on all 15 MVTec AD categories. We compare **three distinct autoencoder paradigms** side-by-side against frozen DINOv2 (`16-shot`, `448 px`):

1. **Pretrained Masked Autoencoder (`MAE ViT-B/16`):** Meta's flagship Vision Transformer pretrained by masking 75% of image patches and reconstructing raw pixels (zero per-category training; `1/4/16-shot` patch k-Nearest Neighbors (k-NN) at `224 px` and `448 px`).
2. **Feature Bottleneck Autoencoder (`Feature-AE`, `384 -> 128 -> 64 -> 128 -> 384`):** Lightweight Multi-Layer Perceptron (MLP) autoencoder trained per category for 100 epochs on normal DINOv2 patch embeddings (`16-shot` and full `train/good`), evaluated both via **zero-memory-bank reconstruction error** and via **64-D compressed latent k-NN** (6x smaller memory bank).
3. **Convolutional Autoencoder (`Conv-AE`, `256x256 -> 16x16x64 -> 256x256`):** Trained from scratch per category for 100 epochs on normal RGB photos (`16-shot` and full `train/good`, `L1 + SSIM` loss), evaluated both via **classic pixel reconstruction error** and via **AnomalyDINO-style spatial patch k-NN** on its `16x16` bottleneck grid (64-D patch embeddings in one forward pass, no slow cropping).

## 2. Hypotheses and Verdicts

| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | A **Feature-AE** trained on normal DINOv2 embeddings can replace the large k-NN memory bank with near-zero accuracy loss while speeding up scoring dramatically. | **Strongly confirmed.** | On full `train/good` (`16 s/cat` training), `Feature-AE Recon` hits **`98.14%` AUROC / `92.21%` AU-PRO 30%** (within `0.17 pp` of frozen DINOv2's `98.31%`), with **zero memory bank** (`~0.4 MB` MLP) and **`0.69 ms/image` scoring (`67x` faster** than k-NN's `46.05 ms`). Its `64-D` latent k-NN **ties DINOv2 at `98.31%` AUROC** with `6x` smaller embeddings (`5.24 ms`). |
| H2 | Pretrained **MAE** (`ViT-B/16`, pixel-reconstruction pretraining) trails frozen **DINOv2** (self-distillation) on anomaly detection and defect clustering. | **Confirmed.** | MAE `16-shot` reaches only **`84.62%` AUROC** (`224 px`) / **`84.45%` PRO 30%** (`448 px`), trailing DINOv2 by **`-13.7 pp` AUROC** and **`-8.5 pp` PRO 30%**. On 14-category clustering, MAE gets `0.25` K-Means ARI (`64.5%` LogReg F1) vs DINOv2's `0.57` ARI (`86.4%` F1). |
| H3 | On a from-scratch **Conv-AE**, running AnomalyDINO-style patch k-NN on the `16x16` bottleneck embeddings beats classic pixel reconstruction error, though both trail pretrained DINOv2. | **Confirmed.** | Full-train `Conv-AE Latent k-NN` jumps **`+10.95 pp` AUROC** over pixel reconstruction (`68.84% -> 79.79%`; `metal_nut` `+48.3 pp`, `capsule` `+26.1 pp`, `toothbrush` `100.0%`), yet still trails DINOv2 by `-18.5 pp` and collapses in 16-shot (`62.4%` / `64.4%`). |
| H4 | Compressing normal DINOv2 embeddings (`384-D -> 64-D`) loses some defect-type clustering resolution because the autoencoder only sees normal patches during training. | **Confirmed.** | `Feature-AE 64-D` stays strong on 4-shot classification (`73.1%` vs `77.8%`) and K-Means Purity (`70.5%` vs `76.8%`), even beating DINOv2 on `tile` (`0.88` vs `0.85` ARI), but drops on 5-fold LogReg (`56.1%` vs `86.4%`) because dimensions distinguishing defect subtypes are compressed away. |

## 3. Setup

- **Dataset:** Full original MVTec AD (15 categories, 1,725 held-out test images for detection/localization; 14 multi-defect categories, 1,228 defective images for clustering/classification).
- **Pretrained MAE:** `timm` `vit_base_patch16_224.mae` (`dynamic_img_size=True`) at `224 px` (`14x14` patches) and `448 px` (`28x28` patches), L2-normalized patch tokens, `1/4/16-shot` normal banks (8 rotations each).
- **Feature-AE:** `384 -> 128 -> 64 -> 128 -> 384` MLP with LayerNorm + GELU, trained 100 epochs (`AdamW`, `lr=2e-3`, cosine schedule, `1 - cos + 0.5 * MSE` loss) on either `16-shot` normal patches (8 rotations) or full `train/good` normal patches (capped at 200k patches).
- **Conv-AE:** 4-stage strided Conv2d encoder (`3 -> 32 -> 64 -> 128 -> 64`, `256x256 -> 16x16x64`) + 4-stage ConvTranspose2d decoder, trained 100 epochs (`AdamW`, `lr=1e-3`, `0.5 * L1 + 0.5 * (1 - SSIM)` loss) on `16-shot` or full `train/good`.
- **Metrics:** Whole-image Area Under the Receiver Operating Characteristic curve (AUROC), pixel Area Under the Per-Region Overlap curve at 30% and 5% false positive rate (AU-PRO 30% and AU-PRO 5%), Pixel F1, K-Means / GMM / Hierarchical / HDBSCAN Adjusted Rand Index (ARI) and Purity, 1-shot / 4-shot / 5-fold Logistic Regression Macro-F1 and Cross-Entropy, plus training time and scoring latency.

## 4. Runs and Hardware

| Run | Slurm Job ID | Partition / GPU | CPUs / RAM | Wall Time | Code Commit | DGX HOME Backup |
|---|---|---|---|---|---|---|
| Full 3-architecture AE benchmark (15 categories) | `13720` | `prod10` (MIG A100 `1g.10gb`) | 4 CPUs / 14 GB | `1 h 21 min 52 s` (`4898.0 s`) | `b620acb` | `~/anomalydino/results/exp012-ae-13720/` |

## 5. Results

![EXP-012 Full Autoencoder Benchmark Summary](ae_benchmark_summary.png)

### Master Comparison Table: Detection, Localization, Training Cost, and Scoring Speed (15 MVTec AD Categories)

| Method | Training Data | Train / Cat | Scoring / Img | Memory Footprint | Image AUROC | AU-PRO 30% | AU-PRO 5% | Pixel F1 |
|---|---|---:|---:|---|---:|---:|---:|---:|
| **Frozen DINOv2 (`384-D` 448 px k-NN)** | 16 normal (no train) | 0.0 s | 46.05 ms | ~200 MB patch bank | **98.31%** | **92.92%** | **76.12%** | **59.88%** |
| **Feature-AE `64-D` Latent k-NN (full)** | Full `train/good` | 16.0 s | **5.24 ms** (8.8x faster) | ~15 MB (6x smaller) | **98.31%** | **92.63%** | 72.46% | 59.04% |
| **Feature-AE Recon Error (full)** | Full `train/good` | 16.0 s | **0.69 ms** (**67x faster**) | **~0.4 MB MLP (NO bank!)** | **98.14%** | **92.21%** | 74.08% | 59.02% |
| Feature-AE `64-D` Latent k-NN (16-shot) | 16 normal | 10.0 s | 11.25 ms | ~33 MB | 97.05% | 91.32% | 71.09% | 56.13% |
| Feature-AE Recon Error (16-shot) | 16 normal | 10.0 s | **0.74 ms** | **~0.4 MB MLP (NO bank!)** | 96.95% | 91.26% | 72.87% | 57.14% |
| Pretrained MAE `ViT-B/16` (224 px, 16-shot) | 16 normal (no train) | 0.0 s | 28.6 ms (feat) | ~75 MB patch bank | 84.62% | 84.23% | 55.40% | 47.71% |
| Pretrained MAE `ViT-B/16` (448 px, 16-shot) | 16 normal (no train) | 0.0 s | 91.2 ms (feat) | ~300 MB patch bank | 84.01% | 84.45% | 59.00% | 47.20% |
| **Conv-AE `64-D` Latent k-NN (full)** | Full `train/good` | 98.7 s | 3.25 ms | ~15 MB latent bank | **79.79%** | 66.65% | 38.39% | 33.50% |
| Conv-AE Pixel Recon `L1+SSIM` (full) | Full `train/good` | 98.7 s | 1.30 ms | ~1.5 MB CNN | 68.84% | 70.42% | 39.91% | 32.78% |
| Conv-AE `64-D` Latent k-NN (16-shot) | 16 normal | 6.4 s | 1.82 ms | ~1 MB | 64.44% | 45.74% | 18.58% | 21.07% |
| Conv-AE Pixel Recon `L1+SSIM` (16-shot) | 16 normal | 6.4 s | 1.31 ms | ~1.5 MB CNN | 62.42% | 56.57% | 29.16% | 26.66% |

*(Pretrained MAE scaling by shot count: at `224 px`, `1/4/16-shot` AUROC = `80.04% / 82.57% / 84.62%`, PRO 30% = `78.05% / 82.07% / 84.23%`; at `448 px`, `1/4/16-shot` AUROC = `78.37% / 81.64% / 84.01%`, PRO 30% = `79.45% / 82.45% / 84.45%`.)*

### Defect-Type Clustering and Classification (14 Multi-Defect Categories, Zero Ground-Truth Masks)

| Embedding Space | Dim | K-Means ARI | K-Means NMI | K-Means Purity | GMM / EM ARI | 1-Shot F1 | 4-Shot F1 | 5-Fold LogReg F1 | Cross-Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Frozen DINOv2 (448 px)** | 384 | **0.57** | **0.67** | **76.8%** | **0.48** | **63.3%** | **77.8%** | **86.4%** | **0.56** |
| **Feature-AE Bottleneck (full)** | 64 | 0.47 | 0.58 | 70.5% | 0.42 | 55.8% | 73.1% | 56.1% | 1.45 |
| Pretrained MAE (448 px) | 768 | 0.25 | 0.37 | 53.6% | 0.19 | 40.3% | 52.4% | 64.5% | 1.07 |
| Conv-AE Bottleneck (scratch, full) | 64 | 0.10 | 0.21 | 42.9% | 0.10 | 27.6% | 35.5% | 39.0% | 1.38 |

### Per-Category Image AUROC Breakdown (15 Categories)

| Category | Frozen DINOv2 | Feature-AE Full Recon | Feature-AE Full 64-D k-NN | Pretrained MAE (448 px) | Conv-AE Full 64-D k-NN | Conv-AE Full Pixel Recon |
|---|---:|---:|---:|---:|---:|---:|
| `bottle` | 100.0% | 99.8% | 99.9% | 96.0% | 97.4% | 53.1% |
| `cable` | 95.9% | 93.3% | 92.7% | 59.4% | 44.7% | 31.9% |
| `capsule` | 95.9% | 96.0% | **97.6%** | 77.2% | 80.3% | 54.2% |
| `carpet` | 100.0% | 100.0% | 100.0% | 99.1% | 72.0% | 74.9% |
| `grid` | 99.3% | **100.0%** | 99.9% | 76.1% | 88.1% | 85.0% |
| `hazelnut` | 100.0% | 100.0% | 99.4% | 88.2% | 93.1% | 83.3% |
| `leather` | 100.0% | 100.0% | 100.0% | 99.3% | 79.1% | 78.4% |
| `metal_nut` | 100.0% | 100.0% | 99.9% | 95.3% | 70.5% | 22.2% |
| `pill` | 97.8% | 97.9% | **98.8%** | 87.8% | 73.3% | 76.5% |
| `screw` | 89.6% | 88.9% | 88.6% | 65.7% | 83.8% | 64.7% |
| `tile` | 100.0% | 100.0% | 100.0% | 98.3% | 52.1% | 97.9% |
| `toothbrush` | 99.7% | **100.0%** | **100.0%** | 52.8% | **100.0%** | 77.2% |
| `transistor` | 98.0% | 97.7% | **99.7%** | 75.7% | 76.0% | 44.2% |
| `wood` | 98.8% | 99.0% | 98.6% | **100.0%** | 92.3% | 95.6% |
| `zipper` | 99.5% | 99.5% | **99.6%** | 89.4% | 94.3% | 93.5% |

### Visual Evidence (Raw Photos First, Unified `inferno` Colormap)

**1. Localization heatmaps across all 4 methods (`screw`, `tile`, `leather`, `hazelnut`):**  
Columns 3 (Frozen DINOv2) and 5 (`Feature-AE Recon`, zero memory bank!) are nearly indistinguishable on every category. By contrast, Pretrained MAE (Column 4) works on textures (`tile`, `leather`) but lights up entire object edges on `screw` and `hazelnut`, and Conv-AE pixel reconstruction (Column 6) suffers from blurry normal-edge residuals.

![Visual localization comparison across all 4 methods](ae_localization_comparison.png)

**2. Why from-scratch Conv-AE pixel reconstruction fails (`ae_reconstructions_showcase.png`):**  
In Column 2, the Conv-AE suffers from the classic **identity shortcut + blurring failure**: it partially reconstructs the defects themselves (look at the `hazelnut` crack and `screw` scratch still visible in the reconstruction!) while blurring sharp normal edges (`screw` head, `hazelnut` rim), causing high error on normal borders instead of the defect.

![Conv-AE reconstructions showing identity shortcut and blurring](ae_reconstructions_showcase.png)

**3. 2D t-SNE embedding comparison (`tile` and `screw`, zero GT masks):**  
On `tile`, DINOv2 (`0.85` ARI, `100%` F1), Feature-AE 64-D (`0.88` ARI, `93.6%` F1), and MAE (`0.85` ARI, `96.3%` F1) all form 5 crisp islands, while from-scratch Conv-AE is random noise (`-0.01` ARI). On `screw`, only DINOv2 (`0.52` ARI, `84.7%` F1) and Feature-AE 64-D (`0.39` ARI) separate defect types cleanly; MAE (`0.00` ARI) forms an S-curve ordered by **screw rotation angle** rather than defect type!

![2D t-SNE embedding comparison on tile](ae_2d_embedding_comparison_tile.png)

![2D t-SNE embedding comparison on screw](ae_2d_embedding_comparison_screw.png)

## 6. Observations: What Works Best and Why

1. **Best for maximum accuracy & defect clustering -> Frozen DINOv2 (`384-D`)** (especially paired with `EXP-010` dual-memory when a few defect photos exist):
   - **Why:** Self-distillation pretraining on 142M images forces DINOv2 to encode **semantic, pose-invariant object parts** rather than raw pixels. That is why a scratched screw neck separates cleanly from normal threads regardless of screw rotation angle.
2. **Best for real-time / edge production deployment -> `Feature-AE` on top of DINOv2 (`384 -> 64 -> 384`):**
   - **Why:** Instead of forcing an autoencoder to learn vision from scratch on 200 images (which fails!), putting a tiny 16-second MLP bottleneck autoencoder **on top of frozen DINOv2 patches** lets the autoencoder learn the exact manifold of *normal semantic features* for that product. At test time you delete the entire ~200 MB patch memory bank, keep a **`0.4 MB` MLP**, score **`67x` faster (`0.69 ms` vs `46 ms`)**, and retain **`98.14%` AUROC / `92.21%` PRO 30%** (or **`98.31%` AUROC** with `6x`-smaller 64-D latent k-NN)!
3. **Why pixel-reconstruction autoencoders (`MAE` and `Conv-AE`) fall short:**
   - **Pretrained MAE (`84.6%` AUROC):** Pretraining to predict raw masked RGB pixels optimizes for low-level color/texture interpolation, not semantic invariance. It works well on textures (`wood` `100%`, `leather` `99.3%`, `carpet` `99.1%`, `tile` `98.3%`), but fails on rotated/structural objects (`cable` `59.4%`, `screw` `65.7%`, `toothbrush` `52.8%`).
   - **From-scratch Conv-AE (`68.8%` pixel recon / `79.8%` latent k-NN):** With only 16 to 300 normal images, a CNN either underfits fine textures (blurring normal edges) or generalizes too well and reconstructs defects too ("identity shortcut"). Extracting its `16x16` spatial bottleneck embeddings and running AnomalyDINO-style k-NN recovers `+11 pp` AUROC (`79.8%`), proving patch-space k-NN is stronger than pixel residuals, yet it still cannot match foundation-model semantics.

## 7. Conclusion

Do **not** replace DINOv2 with a pixel-level autoencoder (`MAE` or from-scratch `Conv-AE`): pixel reconstruction drops MVTec AD detection by **-13.7 to -29.5 pp AUROC** and collapses semantic defect clustering (`0.10` to `0.25` ARI vs DINOv2's `0.57`). Instead, **combine them**: training a tiny **Feature-AE (`384 -> 64 -> 384`) on top of DINOv2 embeddings** delivers a major engineering win: **`98.14%` AUROC (`92.21%` PRO 30%) with zero memory bank and `67x` faster scoring (`0.69 ms`)**, or **`98.31%` AUROC (tying full DINOv2) at `6x` smaller memory** via 64-D latent k-NN.

## 8. Next Steps

- Test `Feature-AE` (`384 -> 64 -> 384`) on **MVTec AD 2** to see whether replacing the memory bank with a learned normal manifold improves robustness or speed under lighting shifts.
- Keep full `384-D` DINOv2 features for downstream defect-type classification (`EXP-011`) and dual-memory detection (`EXP-010`), while using `Feature-AE` whenever edge memory or scoring latency is the bottleneck.

## 9. Files

- [exp012_autoencoders.json](exp012_autoencoders.json): Complete per-category and macro metrics for MAE (`224/448 px`), Feature-AE (`16-shot/full`, recon & 64-D k-NN), and Conv-AE (`16-shot/full`, pixel recon & 64-D k-NN) plus 14-category clustering/classification.
- [ae_benchmark_summary.png](ae_benchmark_summary.png): Master 2-panel benchmark chart (Detection/Localization + Clustering/Classification).
- [ae_localization_comparison.png](ae_localization_comparison.png): 4-category side-by-side localization comparison (raw photo first, unified `inferno` colormap + colorbar).
- [ae_reconstructions_showcase.png](ae_reconstructions_showcase.png): Raw photo vs Conv-AE reconstruction vs pixel residual map.
- [ae_2d_embedding_comparison_tile.png](ae_2d_embedding_comparison_tile.png), [ae_2d_embedding_comparison_screw.png](ae_2d_embedding_comparison_screw.png): 4-model t-SNE 2D defect-cluster comparisons.
- Runner scripts: [jobs/exp012_autoencoders.py](../../jobs/exp012_autoencoders.py), [jobs/run_exp012_autoencoders.sbatch](../../jobs/run_exp012_autoencoders.sbatch).
