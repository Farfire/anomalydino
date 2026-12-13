# EXP-011: Defect-Type Clustering, Classification, and 2D PCA/t-SNE Embedding Maps

**Date:** 2026-12-13  
**ID:** `EXP-011`  
**Status:** Complete (all 14 multi-defect MVTec AD categories)

## 1. Objective

Beyond binary pass/fail detection, a real factory line needs to know **which type of defect** happened (for example, `scratch_head` vs `manipulated_front` vs `thread_side` on a screw) and inspect those clusters visually. In this experiment we test how well frozen DINOv2 (`dinov2_vits14`, 672 px) patch embeddings separate defect types across all **14 multi-defect MVTec AD categories** (`toothbrush` has only 1 defect type and is excluded):

1. **Unsupervised defect clustering:** Compare **K-Means**, **Gaussian Mixture Model with Expectation-Maximization (GMM / EM)**, **Hierarchical (Agglomerative) clustering**, and **Hierarchical Density-Based Spatial Clustering of Applications with Noise (HDBSCAN)** on Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), Purity, and runtime (ms).
2. **Supervised defect-type classification:** Evaluate 1-shot cosine nearest-centroid, 4-shot cosine nearest-centroid, and 5-fold stratified L2 Logistic Regression using **Cross-Entropy loss**, **Macro-F1**, **Accuracy**, and latency (ms/image).
3. **2D embedding maps (PCA + t-SNE):**
   - **Patch-level map on `screw`:** Show normal part clusters (`Background`, `Screw Head`, `Shaft / Neck`, `Threads`, `Tip`) alongside all 5 defect clusters, with a strictly held-out test screw's normal patches and defect patches overlaid as stars.
   - **Image-level defect-type maps:** Side-by-side Principal Component Analysis (PCA) and t-Distributed Stochastic Neighbor Embedding (t-SNE) plots for `tile`, `cable`, and `screw` using zero ground-truth masks.

## 2. Hypotheses and Verdicts

| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | Anomaly-guided DINOv2 defect embeddings (weighted pool of top-1% anomaly patches, zero ground-truth masks) separate defect types cleanly without any fine-tuning. | **Confirmed.** | Across 14 categories, K-Means achieves **`75.6%` Purity / `0.68` NMI / `0.56` ARI**, 4-shot cosine centroid hits **`76.4%` Macro-F1** (`0.003 ms/img`), and 5-fold Logistic Regression reaches **`86.7%` Macro-F1** (`87.8%` Accuracy, **`0.57` Cross-Entropy**). |
| H2 | K-Means and GMM / EM outperform density-based HDBSCAN on small industrial defect sets (40 to 141 images per category). | **Confirmed.** | K-Means (`0.56` ARI, `75.6%` Purity) and GMM / EM (`0.52` ARI, `72.0%` Purity) beat Hierarchical (`0.29` ARI) and HDBSCAN (`0.26` ARI), because HDBSCAN labels `41.0%` of sparse points as noise (`-1`). |
| H3 | On a 2D PCA map of `screw` patches, normal parts form distinct clusters away from defects, and a held-out defective screw's defect patches land inside the matching defect cluster. | **Confirmed.** | In `screw_patch_2d_pca_tsne.png`, normal background and normal screw parts sit on the right while all 5 defect types cluster on the left; every defect patch (red stars) of held-out `scratch_head/015` lands squarely inside the orange `scratch_head` cluster, while its normal patches (green stars) land inside normal clusters. |
| H4 | Adding t-SNE next to PCA resolves overlapping defect clusters when 2 linear principal components capture only 28% to 38% of variance. | **Confirmed.** | On `tile`, PCA separates 3 of 5 defects cleanly while `gray_stroke` and `rough` overlap; t-SNE splits all 5 defect classes into disjoint islands (`97.3%` 4-shot F1, `0.24` Cross-Entropy). |

## 3. Setup

- **Backbone:** Frozen `dinov2_vits14` at 672 px short side (no fine-tuning).
- **Normal reference bank:** 4 normal training images per category (8 rotations each) used solely to compute each defective test image's AnomalyDINO patch distance map.
- **Two defect representations compared per defective image:**
  - `anomaly_guided` (**deployment setting, zero ground-truth mask needed**): Weighted average of the top-1% highest-scoring AnomalyDINO patch embeddings (L2-normalized).
  - `mask_pooled` (**oracle upper bound**): Average of patch embeddings inside the ground-truth defect mask.
- **Clustering algorithms:** K-Means (`n_init=20` on L2-normalized embeddings), GMM / EM (`covariance_type="diag"`, `n_init=5` on 24-D PCA), Hierarchical (`cosine`, `average` linkage), and HDBSCAN (`metric="cosine"`, automatic cluster count).
- **Classifiers:**
  - `cosine_1shot` and `cosine_4shot`: Nearest-centroid cosine classifier (temperature `0.10` softmax for Cross-Entropy), averaged over 3 random stratified splits.
  - `logreg_cv`: 5-fold stratified L2-regularized Logistic Regression (`C=5.0`) producing calibrated class probabilities for Cross-Entropy.
- **Dataset:** All 14 multi-defect MVTec AD categories (1,228 defective test images across 72 defect classes).

## 4. Runs and Hardware

| Run | Slurm Job ID | Partition / GPU | CPUs / RAM | Wall Time | Code Commit | DGX HOME Backup |
|---|---|---|---|---|---|---|
| Full 14-category clustering, classification & 2D maps | `13661` (Stage 2) | `prod10` (MIG A100 `1g.10gb`) | 4 CPUs / 14 GB | `6 min 09 s` (`368.5 s`) | `3aa3165` | `~/anomalydino/results/exp009-011-13661/exp011/` |

Once DINOv2 embeddings are extracted during normal anomaly detection (127 ms/image at 672 px), defect-type classification takes **0.002 to 0.003 ms/image** for nearest-centroid cosine matching and **1.5 ms/image** for Logistic Regression; clustering an entire category takes **14 to 121 ms** on CPU.

## 5. Results

![EXP-011 Clustering and Classification Summary](clustering_and_classification_summary.png)

### Macro Summary across All 14 Multi-Defect MVTec AD Categories

#### Unsupervised Clustering

| Representation | Algorithm | ARI | NMI | Purity | Noise Fraction | Runtime / Category |
|---|---|---:|---:|---:|---:|---:|
| **Anomaly-guided (zero GT mask)** | **K-Means** | **0.56** | **0.68** | **75.6%** | 0.0% | 121.0 ms |
| Anomaly-guided (zero GT mask) | **GMM / EM** | **0.52** | **0.64** | **72.0%** | 0.0% | 69.3 ms |
| Anomaly-guided (zero GT mask) | Hierarchical (Agglomerative) | 0.29 | 0.49 | 52.0% | 0.0% | 13.8 ms |
| Anomaly-guided (zero GT mask) | HDBSCAN | 0.26 | 0.41 | 51.9% | 41.0% | 17.3 ms |
| *GT mask-pooled (upper bound)* | *K-Means* | *0.62* | *0.73* | *79.2%* | *0.0%* | *142.7 ms* |
| *GT mask-pooled (upper bound)* | *GMM / EM* | *0.56* | *0.69* | *75.1%* | *0.0%* | *63.4 ms* |

#### Supervised Defect-Type Classification

| Representation | Classifier | Accuracy | Macro-F1 | Cross-Entropy (lower is better) | Latency / Image |
|---|---|---:|---:|---:|---:|
| **Anomaly-guided (zero GT mask)** | Cosine 1-shot | 62.2% | 60.8% | 1.01 | 0.002 ms |
| **Anomaly-guided (zero GT mask)** | **Cosine 4-shot** | **77.5%** | **76.4%** | **0.77** | **0.003 ms** |
| **Anomaly-guided (zero GT mask)** | **5-fold L2 LogReg** | **87.8%** | **86.7%** | **0.57** | **1.54 ms** |
| *GT mask-pooled (upper bound)* | *Cosine 4-shot* | *84.1%* | *83.5%* | *0.68* | *0.003 ms* |
| *GT mask-pooled (upper bound)* | *5-fold L2 LogReg* | *91.3%* | *90.4%* | *0.49* | *1.36 ms* |

### Per-Category Breakdown (Anomaly-Guided, Zero Ground-Truth Masks)

| Category | Defect Types | Images | K-Means ARI | GMM / EM ARI | Hier. ARI | HDBSCAN ARI | 1-shot F1 | 4-shot F1 | 5-fold LogReg F1 | LogReg Cross-Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bottle` | 3 | 63 | 0.34 | 0.38 | 0.02 | 0.00 | 40.9% | 64.1% | **90.3%** | 0.51 |
| `cable` | 8 | 92 | 0.72 | 0.70 | 0.60 | 0.53 | 64.0% | 75.9% | **78.8%** | 0.69 |
| `capsule` | 5 | 109 | 0.43 | 0.46 | 0.12 | 0.06 | 54.1% | 71.2% | **78.3%** | 0.69 |
| `carpet` | 5 | 89 | 0.58 | 0.70 | 0.40 | 0.37 | 66.3% | 85.9% | **90.6%** | 0.44 |
| `grid` | 5 | 57 | 0.43 | 0.53 | 0.16 | 0.14 | 62.7% | 82.0% | **91.2%** | 0.65 |
| `hazelnut` | 4 | 70 | 0.82 | 0.58 | 0.38 | 0.29 | 84.0% | 89.1% | **97.2%** | 0.29 |
| `leather` | 5 | 92 | 0.60 | 0.45 | 0.19 | 0.20 | 60.9% | 86.1% | **93.5%** | 0.47 |
| `metal_nut` | 4 | 93 | 0.81 | 0.62 | 0.41 | 0.44 | 70.6% | 74.7% | **97.8%** | 0.27 |
| `pill` | 7 | 141 | 0.50 | 0.46 | 0.19 | 0.05 | 47.5% | 66.0% | **76.1%** | 0.81 |
| `screw` | 5 | 119 | 0.56 | 0.42 | 0.17 | 0.08 | 58.9% | 73.3% | **85.2%** | 0.66 |
| `tile` | 5 | 84 | 0.80 | 0.94 | 0.79 | 0.81 | 85.6% | 97.3% | **97.5%** | 0.24 |
| `transistor` | 4 | 40 | 0.64 | 0.25 | 0.26 | 0.39 | 63.6% | 80.0% | **94.8%** | 0.51 |
| `wood` | 5 | 60 | 0.37 | 0.42 | 0.14 | 0.18 | 47.1% | 66.6% | **78.4%** | 0.79 |
| `zipper` | 7 | 119 | 0.32 | 0.35 | 0.21 | 0.07 | 44.6% | 58.2% | **63.6%** | 0.97 |

### 2D PCA and t-SNE Embedding Maps

**1. Patch-level `screw` map: Normal parts vs 5 defect clusters + held-out test screw (`scratch_head/015`):**  
In both PCA (left, `32.9%` variance explained) and t-SNE (right), `Normal: Background` and normal screw parts (`Screw Head`, `Shaft / Neck`, `Threads`, `Tip`) occupy distinct regions away from the 5 defect clusters. Every defect patch (red stars) of the held-out test screw lands directly inside the orange `Defect: scratch_head` cluster, while its normal patches (green stars) land inside the normal clusters.

![Screw patch-level 2D PCA and t-SNE map](screw_patch_2d_pca_tsne.png)

**2. Image-level defect clusters on `tile` (5 defect types, zero GT mask):**  
PCA cleanly separates `crack`, `glue_strip`, and `oil`; t-SNE resolves the remaining overlap between `gray_stroke` and `rough` into 5 completely distinct islands (`97.3%` 4-shot F1, `0.24` Cross-Entropy).

![Tile defect-type 2D PCA and t-SNE map](defect_2d_pca_tsne_tile.png)

**3. Image-level defect clusters on `cable` (8 defect types, zero GT mask):**  
Seven single-defect types form separate clusters in t-SNE while `combined` (green) sits naturally between the constituent defect clusters (`75.9%` 4-shot F1, `0.69` Cross-Entropy).

![Cable defect-type 2D PCA and t-SNE map](defect_2d_pca_tsne_cable.png)

**4. Image-level defect clusters on `screw` (5 defect types, zero GT mask):**  
`manipulated_front`, `scratch_head`, and `scratch_neck` separate cleanly, while visually similar `thread_side` and `thread_top` sit adjacent (`73.3%` 4-shot F1, `85.2%` 5-fold LogReg F1).

![Screw defect-type 2D PCA and t-SNE map](defect_2d_pca_tsne_screw.png)

## 6. Observations

- **Anomaly-guided pooling is remarkably close to oracle masks:** Using zero ground-truth masks (only AnomalyDINO's top-1% hottest patches) recovers `86.7%` vs `90.4%` Macro-F1 (`-3.7 pp` gap) and `0.56` vs `0.62` K-Means ARI, proving that AnomalyDINO localizes defects accurately enough to drive downstream defect-type classification automatically.
- **Why HDBSCAN trails K-Means and GMM / EM here:** With only 8 to 25 images per defect class in 384-dimensional DINOv2 space, local density estimates are sparse, causing HDBSCAN to mark `41%` of samples as noise (`-1`). It shines only when classes are extremely compact (`tile`, `0.81` ARI). For small-sample industrial lines, **K-Means** (when the number of defect modes is roughly known) or **GMM / EM** (when soft probabilities are needed) is the clear winner.
- **Fast enough for real-time production:** Classifying the defect type from already-computed DINOv2 patches adds `< 0.01 ms` (cosine centroid) or `1.5 ms` (Logistic Regression), making multi-class defect triage essentially free on top of AnomalyDINO.

## 7. Conclusion

Frozen DINOv2 patch embeddings already organize normal object parts and defect types into clean geometric clusters. Without any model training or ground-truth masks, **K-Means** reaches **`75.6%` Purity (`0.68` NMI)** in unsupervised discovery, **4-shot cosine matching** hits **`76.4%` Macro-F1** in `0.003 ms/image`, and **5-fold Logistic Regression** reaches **`86.7%` Macro-F1** (`0.57` Cross-Entropy) across 14 MVTec AD categories (up to `97.5%` on `tile` and `97.8%` on `metal_nut`). The 2D PCA + t-SNE patch map on `screw` visually confirms why dual-memory scoring (`EXP-010`) works: defective test patches land far from normal parts and right on top of their defect cluster.

## 8. Next Steps

- Combine K-Means cluster discovery with an automated Vision-Language Model (VLM) labeler to name newly discovered defect clusters on unlabeled factory batches.
- Pair defect-type classification probabilities directly with `EXP-010` dual-memory detection in a single unified DINOv2 pass.

## 9. Files

- [exp011_clustering_and_2d.json](exp011_clustering_and_2d.json): Full per-category and macro clustering/classification metrics (`anomaly_guided` and `mask_pooled`).
- [clustering_and_classification_summary.png](clustering_and_classification_summary.png): Macro comparison chart for all 4 clusterers and 3 classifiers.
- [screw_patch_2d_pca_tsne.png](screw_patch_2d_pca_tsne.png): Patch-level 2D PCA + t-SNE map showing normal screw parts vs 5 defects + held-out test screw stars.
- [defect_2d_pca_tsne_tile.png](defect_2d_pca_tsne_tile.png), [defect_2d_pca_tsne_cable.png](defect_2d_pca_tsne_cable.png), [defect_2d_pca_tsne_screw.png](defect_2d_pca_tsne_screw.png): Image-level defect-type 2D maps.
- Runner script: [jobs/exp011_clustering_and_2d.py](../../jobs/exp011_clustering_and_2d.py).
