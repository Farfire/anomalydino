# EXP-017: Meta's e-means vs k-means on MVTec AD (defect clustering and memory-bank compression)

## Objective

Test Meta FAIR's e-means (Faiss ≥ 1.16, `faiss.contrib.e_means`, arXiv 2611.09501) against k-means, random sampling and greedy coreset for the project's two uses of clustering:

- **Part A:** clustering defect images by defect type (and intact vs defective) without labels.
- **Part B:** compressing the AnomalyDINO normal memory bank to 10% or 1% of its patches.

## Hypotheses

| Hypothesis | Verdict |
|---|---|
| e-means clusters defect types better than k-means | ❌ Rejected: sklearn k-means (k-means++, 20 restarts) is best (ARI 0.570 vs 0.535); e-means beats faiss Lloyd k-means (0.459) |
| e-means centroids compress the memory bank with less loss than random sampling | ✅ Supported at 1%: 97.37 vs 95.94 image AUROC (full bank 98.17) |
| e-means beats k-means and greedy coreset for compression | ⚠️ Tie: at 1%, e-means 97.37 / k-means 97.27 / coreset 97.38 image AUROC; e-means has the best AU-PRO 5% (75.01) and builds 4× faster than k-means |

## Setup

- **Part A (clustering):** EXP-011 embeddings (anomaly-guided DINOv2 pooling, 672 px, 4 normal references, no ground-truth masks). K = number of defect types (14 multi-defect categories) and K = 2 intact vs defective (all 15 categories). Methods: sklearn k-means (k-means++, `n_init=20`), faiss Lloyd k-means, e-means; 5 seeds each. Metrics: ARI (adjusted Rand index, 0 = random, 1 = perfect), NMI (normalized mutual information), purity, time.
- **Part B (compression):** AnomalyDINO, DINOv2 ViT-S/14, 448 px, 16 normal references × 8 rotations (~105k patches per category), seeds 0–2. Keep 10% or 1% of the bank with: random sampling, faiss k-means centroids (20 iterations), e-means centroids, greedy coreset (PatchCore k-center on a random projection). Full bank = reference. Test on the full MVTec AD test split, 15 categories.

## Runs and hardware

| Item | Value |
|---|---|
| Platform | Google Colab Pro, NVIDIA A100-SXM4-40GB, High-RAM (DGX SSH refused this day) |
| Code | GitHub `107e409` + embedded package of commit `6838433`; faiss 1.16.1 |
| Notebook | Drive `anomalydino_runs/anomalydino_exp015-019_runner_v4_a100.ipynb` (4th experiment in the runner) |
| Wall time | ~115 min (Part A ~3 min, Part B ~7.5 min per category; k-means and e-means run on CPU) |
| Outputs | Mac `results/colab_v4/exp017/`; copied here: `exp017_emeans.json`, `run_info.txt` |

## Results

### Part A: defect clustering (mean over categories, 5 seeds each)

K = number of defect types (14 categories):

| Method | ARI | NMI | Purity | Time per run (ms) | ARI std across seeds |
|---|---|---|---|---|---|
| sklearn k-means (k-means++, 20 restarts) | **0.570** | **0.678** | **0.761** | 55.6 | 0.022 |
| faiss k-means (Lloyd) | 0.459 | 0.590 | 0.684 | **3.8** | 0.096 |
| e-means | 0.535 | 0.647 | 0.744 | 20.2 | 0.047 |

K = 2, intact vs defective (15 categories):

| Method | ARI | NMI | Purity | Time per run (ms) | ARI std across seeds |
|---|---|---|---|---|---|
| sklearn k-means | **0.452** | **0.503** | **0.852** | 38.6 | 0.012 |
| faiss k-means | 0.347 | 0.410 | 0.828 | **4.0** | 0.159 |
| e-means | 0.416 | 0.473 | 0.842 | 20.9 | 0.112 |

### Part B: memory-bank compression (mean over 15 categories × 3 seeds)

| Bank | Image AUROC | AU-PRO 30% | AU-PRO 5% | Patches kept | Build time (s) | Nearest-neighbor time per image (ms) |
|---|---|---|---|---|---|---|
| Full bank | 98.17 | 92.87 | 76.07 | 105,362 | 0 | 6.86 |
| Random, 10% | 97.66 | 92.17 | 75.49 | 10,536 | 0 | 1.08 |
| k-means, 10% | 98.04 | 92.63 | **75.91** | 10,536 | 62.96 | 1.09 |
| e-means, 10% | 98.12 | **92.67** | 75.81 | 10,536 | 10.70 | 1.08 |
| Greedy coreset, 10% | **98.18** | 92.64 | 75.58 | 10,536 | 5.36 | 1.09 |
| Random, 1% | 95.94 | 90.67 | 73.96 | 1,053 | 0 | 0.40 |
| k-means, 1% | 97.27 | 91.86 | 74.95 | 1,053 | 4.92 | 0.38 |
| e-means, 1% | 97.37 | **91.96** | **75.01** | 1,053 | 1.23 | 0.39 |
| Greedy coreset, 1% | **97.38** | 90.64 | 73.03 | 1,053 | **0.54** | 0.39 |

Hardest categories at 1% (image AUROC, full → random / k-means / e-means / coreset): `screw` 90.8 → 82.3 / 87.8 / 87.8 / 84.9; `pill` 96.8 → 88.8 / 92.9 / 94.5 / 96.4; `transistor` 98.3 → 91.7 / 95.7 / 96.6 / 96.4.

## Observations

- **Clustering:** e-means sits between the two k-means implementations. It is more accurate and more stable across seeds than faiss Lloyd k-means, but well-initialized sklearn k-means with 20 restarts is still best on these small sets (tens of images per category), where speed does not matter.
- **Compression at 10%:** all structured methods are within 0.15 pp image AUROC of the full bank, at 6× faster nearest-neighbor search. Random sampling loses 0.5 pp.
- **Compression at 1%:** this is where the methods separate. Random loses 2.2 pp; k-means, e-means and coreset lose ~0.8–0.9 pp image AUROC. Coreset keeps detection but loses 2.4 AU-PRO 30% points (it keeps outlier patches, not representative ones); e-means and k-means keep localization better.
- **Build cost:** e-means builds a 10% bank 6× faster than faiss k-means (10.7 s vs 63 s per bank on CPU); greedy coreset on GPU is fastest.
- Faiss warned that both k-means and e-means had fewer than 39 training points per centroid at 10%; results are still close to the full bank.

## Conclusion

- **For memory-bank compression,** e-means is a good default: at 1% of the bank, it matches the best image AUROC (97.37 vs 97.38 coreset), gives the best localization (AU-PRO 5% 75.01), and builds 4–6× faster than k-means.
- **For defect-type clustering on small sets,** keep sklearn k-means with multiple restarts.

## Next steps

1. Use an e-means 1% bank in the speed benchmark (EXP-014 pipeline) to measure end-to-end throughput.
2. Try e-means compression on the larger MVTec AD 2 banks (896 px), where the full bank is much bigger.

## Files

- [`exp017_emeans.json`](exp017_emeans.json): Part A per category and method (5 seeds), Part B per category, bank and seed.
- [`run_info.txt`](run_info.txt): commit, GPU, start time.
- Code: [`jobs/exp017_emeans.py`](../../jobs/exp017_emeans.py).
