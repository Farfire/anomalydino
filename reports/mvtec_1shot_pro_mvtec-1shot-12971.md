# AnomalyDINO 1-shot PRO on MVTec AD (mvtec-1shot-12971)

Our runs: official code, DINOv2 ViT-S/14, agnostic preprocessing, 1 normal reference image, 3 seeds per resolution, A100 3g.40gb slice. PRO = area under the per-region overlap curve up to 30% false-positive rate, normalized (`seg_AUPRO`). Paper: WACV 2025 supplement Table 6 (672 px, per category) and main paper Table 2 (448 px mean). Mean ± std over seeds, in %.

| Category | Ours 448 px | Ours 672 px | Paper 672 px | Ours 672 − paper |
|---|---|---|---|---|
| bottle | 96.1 ± 0.3 | 95.9 ± 0.3 | 95.9 ± 0.3 | +0.0 |
| cable | 88.2 ± 0.7 | 89.4 ± 0.4 | 89.4 ± 0.4 | -0.0 |
| capsule | 96.6 ± 0.4 | 97.1 ± 0.3 | 97.1 ± 0.3 | +0.0 |
| carpet | 97.9 ± 0.1 | 97.8 ± 0.0 | 97.8 ± 0.0 | +0.0 |
| grid | 96.1 ± 0.0 | 97.2 ± 0.1 | 97.2 ± 0.1 | -0.0 |
| hazelnut | 97.4 ± 0.4 | 97.4 ± 0.4 | 97.4 ± 0.4 | +0.0 |
| leather | 97.9 ± 0.2 | 97.9 ± 0.1 | 97.9 ± 0.1 | +0.0 |
| metal_nut | 93.8 ± 0.1 | 94.2 ± 0.0 | 94.2 ± 0.0 | +0.0 |
| pill | 96.7 ± 0.2 | 97.3 ± 0.1 | 97.3 ± 0.1 | -0.0 |
| screw | 90.8 ± 0.1 | 93.4 ± 0.4 | 93.4 ± 0.4 | +0.0 |
| tile | 88.6 ± 0.2 | 88.0 ± 0.2 | 88.0 ± 0.2 | +0.0 |
| toothbrush | 94.3 ± 0.1 | 94.0 ± 0.8 | 94.0 ± 0.8 | -0.0 |
| transistor | 64.4 ± 0.5 | 67.3 ± 2.1 | 67.3 ± 2.1 | -0.0 |
| wood | 93.9 ± 0.3 | 94.7 ± 0.1 | 94.7 ± 0.1 | +0.0 |
| zipper | 83.2 ± 0.4 | 89.2 ± 1.2 | 89.2 ± 1.2 | +0.0 |
| **Mean (15 categories)** | **91.7 ± 0.1** (paper 91.7 ± 0.1) | **92.7 ± 0.1** | **92.7 ± 0.1** | **+0.0** |

Pixel AUROC (mean of 15 categories): 96.3 ± 0.1 at 448 px, 96.8 ± 0.1 at 672 px.
