# AnomalyDINO 1-shot image AUROC on MVTec AD (mvtec-1shot-12972)

Our runs: official code, DINOv2 ViT-S/14, agnostic preprocessing, 1 normal reference image, 3 seeds per resolution, A100 1g.10gb slice. Paper: WACV 2025 supplement Table 6 (672 px, per category) and main paper Table 2 (448 px mean). Mean ± std over seeds, in %.

| Category | Ours 448 px | Ours 672 px | Paper 672 px | Ours 672 − paper |
|---|---|---|---|---|
| bottle | 99.5 ± 0.4 | 99.7 ± 0.2 | 99.7 ± 0.2 | +0.0 |
| cable | 91.6 ± 1.2 | 92.7 ± 0.8 | 92.7 ± 0.8 | -0.0 |
| capsule | 90.0 ± 5.7 | 90.2 ± 5.5 | 90.2 ± 5.5 | -0.0 |
| carpet | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 |
| grid | 99.2 ± 0.1 | 99.1 ± 0.2 | 99.1 ± 0.2 | -0.0 |
| hazelnut | 98.0 ± 1.1 | 97.5 ± 2.6 | 97.5 ± 2.6 | +0.0 |
| leather | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 |
| metal_nut | 99.9 ± 0.2 | 99.9 ± 0.1 | 99.9 ± 0.1 | -0.0 |
| pill | 92.3 ± 1.5 | 93.7 ± 0.9 | 93.7 ± 0.9 | +0.0 |
| screw | 89.2 ± 0.9 | 93.2 ± 0.3 | 93.2 ± 0.3 | -0.0 |
| tile | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | -0.0 |
| toothbrush | 99.6 ± 0.3 | 97.4 ± 0.5 | 97.4 ± 0.5 | +0.0 |
| transistor | 90.9 ± 2.1 | 90.9 ± 1.2 | 90.9 ± 1.2 | +0.0 |
| wood | 98.8 ± 0.4 | 98.0 ± 0.2 | 98.0 ± 0.2 | +0.0 |
| zipper | 98.9 ± 0.1 | 97.4 ± 0.9 | 97.4 ± 0.9 | +0.0 |
| **Mean (15 categories)** | **96.5 ± 0.4** (paper 96.5) | **96.6 ± 0.4** | **96.6 ± 0.4** | **+0.0** |

Median inference time per test image (official runner, all seeds): 99 ms at 448 px, 231 ms at 672 px.
