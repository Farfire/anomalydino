# AnomalyDINO poster (A1 portrait, 594 x 841 mm)

Print deadline: **2026-12-28**. Session: 2027-01-05, 13:45 to 17:00. Compare the versions in the [report](../reports/2026-12-25_poster-concepts.md).

| Path | Use |
|---|---|
| [`versions/`](versions/) | The posters, one `.tex` file each. `v1` is the previous draft; `v2`, `v3` and `v4` present the paper in three ways; `v5` is version 4 with technical titles; `v6` adds one-shot wording and outlined defects; `v7` is version 6 with AnomalyDINO in the title; `v8` has one title per section, detection and localization scores, DINOv2 + WinCLIP, QR code at the top; `v9` is version 8 with the goal and vocabulary first, and the combined DINOv2 + WinCLIP result after its two ideas; **current: `v10` (black top and left panel), `v11` (same content, all white) and `v12` (all white, fewer sections)**: existing work on the left, our work on the right, far less text `v13` and `v14` come from `v10`: full hazelnut method diagram, counts per dataset, WinCLIP+ and DINOv2 maps, charts without grid; `v14` has three columns; `v15` is `v13` with bigger clean photos, whole images, WinCLIP+ and DINOv2 maps with defect images, and named settings. |
| [`pdf/`](pdf/) | Compiled posters, ready to print |
| [`poster.sty`](poster.sty) | Names, project title, link, fonts, and the sentence for each result (shared by all versions) |
| [`make_figures.py`](make_figures.py), [`embed.py`](embed.py), [`gallery.py`](gallery.py), [`lighting.py`](lighting.py), [`marks.py`](marks.py) | Rebuild the pictures; `embed.py` first, for the clustering maps |

## Open in Overleaf

To build the v17 color proof, run `python poster/make_v17.py` from the repository root with `pypdf` installed. It recolors the existing vector figures and writes `versions/v17.tex`. Compile that file with pdfLaTeX from `poster/`. [v17 color proof](pdf/v17.pdf)

Use [v16](pdf/v16.pdf) for the labeled separation between the paper method and the team's experiments, or [v15](pdf/v15.pdf) for the preceding layout. Generate the v16 source with `python poster/make_v16.py`.

To rebuild the v16 charts, run `python poster/v15_figures.py v16_charts`. The chart and legend colors come from `v16_palette.py`. To rebuild the robustness images, run `python poster/v15_figures.py v16_maps` with `ANOMALYDINO_ROOT` pointing to the checkout with the dataset and `results/ad2-lighting-samples/`.

1. From the repo root: `git archive --format=zip -o anomalydino-poster.zip HEAD:poster`
2. Overleaf: New Project, Upload Project, choose the zip.
3. Compiler pdfLaTeX, main document `versions/v16.tex` (or another version).

Blocks are placed with `\at{x}{y}{width}{text}` and `\img{x}{y}{width}{file}`, in mm from the top-left corner. Text does not push other blocks down, so look at the PDF after changing a sentence.

## Where the numbers come from

| Poster | Setup | Source |
|---|---|---|
| 96.6 % image AUROC and the 15 product scores | MVTec AD, 1 good photo per product, 672 px, mean of 3 seeds, 1,725 test photos. The paper reports 96.6 | [EXP-001](../experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md) |
| 93.4 to 95.6 % image AUROC | VisA, 16 good photos, then 4 defect photos added and removed from the test. Weight 0.25 chosen on MVTec AD. 3 seeds | [EXP-016](../experiments/2026-12-20_visa-reproduction-extensions/REPORT.md) |
| 39 to 48 % mean IoU | Thresholded heatmap, then SAM. 120 held-out photos, tuned on 2 others per product. 10 of 15 products improve | [EXP-009](../experiments/2026-12-13_mvtec-ad-sam-fixed/REPORT.md) |
| 3 in 4 (75.6 % purity) and 88 % (87.8 % accuracy) | 14 products, 72 defect types, 4 good photos. k-means is given the number of types. Classifier: logistic regression, 5-fold cross-validation | [EXP-011](../experiments/2026-12-13_defect-clustering-classification-2d/REPORT.md) |
| 3 to 24 % false alarms (2.9 to 23.9) | MVTec AD 2, 8 products, 4 good photos, threshold set under regular light. The other two lightings give 18.8 and 22.1 | [EXP-018](../experiments/2026-12-19_ad2-lighting-threshold-refs/REPORT.md) |

Also used:

| Poster | Setup | Source |
|---|---|---|
| 96.5 and 67.7 % image AUROC | MVTec AD and MVTec AD 2 (usual light), 1 good photo, 448 px, 3 seeds | [EXP-001](../experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md), [EXP-002](../experiments/2026-12-09_mvtec-ad2-shots-lighting/REPORT.md) |
| WinCLIP 94.2 %, DINOv2 about 3 times faster | 1 good photo; 364 and 127 ms per photo | [EXP-005](../experiments/2026-12-12_mvtec-ad-dinov2-vs-winclip-shots/REPORT.md) |
| 2, 16 and 131 photos per second; 98, 86 and 81 % | 448 px, 4 CPU cores, ONNX Runtime, autoencoder score trained on all good photos | [EXP-013](../experiments/2026-12-14_knowledge-distillation-edge/REPORT.md) |
| k-means 76 %, e-means 74 % (76.1 and 74.4 % purity) | Same clustering task, 5 seeds. Compression (v5): 1 % of the good patches kept, 16 good photos, 448 px, 98.17 to 97.37 | [EXP-017](../experiments/2026-12-19_emeans-vs-kmeans/REPORT.md) |
| Zero-shot and few-shot chart, WinCLIP 90.4 % | MVTec AD, 0, 1, 4 and 16 good photos. DINOv2 with 0 compares the test photos with each other. "Exact defect names did worse" comes from a smaller test (76.7 against 83.9 %) | [EXP-005](../experiments/2026-12-12_mvtec-ad-dinov2-vs-winclip-shots/REPORT.md) |
| MVTec AD 2 chart | 1, 2, 4, 8, 16, 32 good photos: 67.7, 70.0, 72.6, 71.3, 72.1, 70.9 % | [EXP-002](../experiments/2026-12-09_mvtec-ad2-shots-lighting/REPORT.md) |
| Autoencoder embeddings, 98.1 % | Small autoencoder on DINOv2 embeddings, all good training photos, no memory bank | [EXP-012](../experiments/2026-12-14_autoencoder-embeddings-benchmark/REPORT.md) |
| ONNX Runtime and TensorRT | ONNX Runtime fastest on CPU; TensorRT fastest on GPU for the small networks, but plain PyTorch is faster for DINOv2 at 448 px. No real embedded device was tested | [Runtime report](../experiments/2026-12-14_onnx-tensorrt-runtime/REPORT.md), [EXP-013](../experiments/2026-12-14_knowledge-distillation-edge/REPORT.md) |
| v6 one-shot chart: CLIP images only 90.0, WinCLIP+ 94.2, DINOv2 96.6 | Our runs, 3 seeds, 240 px for CLIP and 672 px for DINOv2 | [EXP-005](../experiments/2026-12-12_mvtec-ad-dinov2-vs-winclip-shots/REPORT.md), [EXP-001](../experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md) |
| Not on the poster: DINOv2 + WinCLIP 96.9 | Average of both scores, 448 px, 96.9 ± 0.6. DINOv2 alone in that test: 96.5 ± 0.4, so the gain is within the variation between seeds | [EXP-015](../experiments/2026-12-19_winclip-anomalydino-fusion/REPORT.md) |
| v6 speed: 99, 127 and 364 ms | One-shot, same A100 slice (`1g.10gb`) | [EXP-005](../experiments/2026-12-12_mvtec-ad-dinov2-vs-winclip-shots/REPORT.md) |
| v6 nearest-neighbor picture, 0.40 and 0.97 | Real DINOv2 ViT-S/14 cosine similarities, `bottle/broken_small/016` against one reference, 672 px, computed by `marks.py` | not a benchmark |
| v6 red outlines | Dataset masks, enlarged and smoothed by `marks.py` | not a prediction |
| v8 score table, one-shot: AU-PRO 30 % and 5 % | PatchCore 83.4 / 79.7 as published. CLIP and WinCLIP+: EXP-005 metrics. DINOv2 77.0 % AU-PRO 5 %: recomputed from the saved EXP-001 maps, 3 seeds (77.3, 76.6, 77.0) | [EXP-005](../experiments/2026-12-12_mvtec-ad-dinov2-vs-winclip-shots/REPORT.md), [EXP-001](../experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md) |
| v8 16-shot table and 0 to 16-shot charts | Same test images for every method, 3 seeds, defect weight 0.25, equal fusion weights | [EXP-020](../experiments/2026-12-25_winclip-defect-memory-fusion/REPORT.md) |
| v8 distillation: 98.1 / 86.4 / 80.9 AUROC, images per second | Autoencoder score, no memory bank. CPU: ONNX Runtime, 4 cores. GPU: half precision, fastest runtime for each model. The speed chart on the left is the official code with a memory bank, so its speeds differ | [EXP-013](../experiments/2026-12-14_knowledge-distillation-edge/REPORT.md), [EXP-014](../experiments/2026-12-14_onnx-tensorrt-runtime/REPORT.md) |
| v8 red ellipses | Fitted to the dataset masks and enlarged by `v8_figures.py` | not a prediction |
| v10 to v12 comparison charts | 1, 4, 16 normal images, 448 px, 3 seeds. Localization: AU-PRO 30 %, both datasets | [EXP-020](../experiments/2026-12-25_winclip-defect-memory-fusion/REPORT.md) |
| v10 to v12 speed chart | Times: one code path, 5 categories. Scores: EXP-020 | [EXP-021](../experiments/2026-12-25_inference-time/REPORT.md) |
| v10 to v12 overlap chart (39 to 48, tile 23 to 67, transistor 22 to 14) | Mean IoU on 8 held-out photos per category. SAM gains in 10 of 15 categories; tile is the best and transistor the worst | [EXP-009](../experiments/2026-12-13_mvtec-ad-sam-fixed/REPORT.md) |
| v10 to v12 bottle pipeline | Grid drawn with 12 x 12 cells for legibility (48 x 48 in reality). Red patches: the real 23 highest distances (1 %) at 672 px, one reference, no rotation | `v10_figures.py` |
| v10 to v12 t-SNE outlines | Support vector machine fitted on the 2D map, a drawing aid only. The 88 % comes from logistic regression on the embeddings | `v10_figures.py` |
| v13, v14 hazelnut: cosine 0.96 and 0.53, image score 0.43, normal hazelnuts 0.24 on average (highest 0.32) | `hazelnut/crack/014`, one normal image with 8 rotations, 672 px, distances saved by the official code; values in `v13_method.json`. The grid is drawn with 12 x 12 cells (48 x 48 in reality) | [EXP-001](../experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md), `v13_figures.py` |
| v15 wood comparison | `wood/scratch/005`, held out from the 4 defect images. Maps use seed 0, 16 normal images and, where indicated, 4 defect images at weight 0.25. Wood image AUROC and AU-PRO at 30% false-positive rate are category scores averaged over 3 seeds. The prompt examples come from the full generic ensemble used for the maps | [EXP-020](../experiments/2026-12-25_winclip-defect-memory-fusion/REPORT.md), [prompt templates](../jobs/mvtec_study.py), `v15_figures.py` |
| v15 memory illustration | Two of the 16 normal tile references and two of the 4 known defects for seed 0, `tile/test/crack/000.png` and `tile/test/glue_strip/000.png` | [EXP-020](../experiments/2026-12-25_winclip-defect-memory-fusion/REPORT.md), [tile and grid comparison](../reports/figures/poster_tile_vs_grid.jpg) |
| v15 robustness examples | DINOv2 with 16 normal references, seed 0. The screw is `screw/manipulated_front/001`. Walnut, wall-plug and fabric images are test scene 000 in their named lighting conditions. Cyan marks on the screw, wall-plug and fabric heatmaps use the dataset masks. The scores are computed across each category and lighting condition | [EXP-020](../experiments/2026-12-25_winclip-defect-memory-fusion/REPORT.md) for screw, [EXP-002](../experiments/2026-12-09_mvtec-ad2-shots-lighting/REPORT.md) for the other four cases |
| v16 "Best with 1 neighbor (1 to 20 tested)" and "4 are enough: 8 or 16 add nothing on MVTec AD" | Image AUROC, 16 normal images, 3 seeds. Neighbors 1, 2, 3, 5, 10, 20: 98.1 down to 97.8 on MVTec AD, 72.0 down to 69.0 on MVTec AD 2. Defect images 4, 8, 16: 98.8, 98.8, 98.7 on MVTec AD. On MVTec AD 2, 8 gives 74.6 against 73.3, with only 7 defective test images per category | [EXP-022](../experiments/2026-12-26_neighbors-defect-count/REPORT.md) |
| v15 image totals: 5,354 and 8,004 | All photos of each dataset. MVTec AD 2: 3,914 public and 4,090 in the two private tests (one with regular, one with mixed lighting) | file lists |
| v15 model sizes: 43, 4.4 and 0.8 MB | Half-precision ONNX files. ResNet18 is cut after its third block | [EXP-014](../experiments/2026-12-14_onnx-tensorrt-runtime/REPORT.md) |
| v13, v14 images per category: 273 normal and 84 defective, 401 and 88 | Files counted. MVTec AD: train + test. MVTec AD 2: train + validation + public test, all lightings (the private test has no public labels) | `v13_counts.json` |
| v13, v14 "Total time" and "Model time" | Total: photo on disk to score and map. Model: network and small autoencoder only | [EXP-021](../experiments/2026-12-25_inference-time/REPORT.md), [EXP-014](../experiments/2026-12-14_onnx-tensorrt-runtime/REPORT.md) |
| PatchCore 83.4, WinCLIP+ 93.1, AnomalyDINO 96.6 % | As published in the paper, 1 good photo. Our own WinCLIP+ run gives 94.2 | [Paper](https://arxiv.org/abs/2405.14529) |
| Maps of walnuts, wall plugs and fabric | Illustration made by `lighting.py`: 1 good photo in usual light, 700 px copies, one color scale per product | not a benchmark |

## Be ready to explain

- **Why MVTec AD 2 is harder:** our report points to tiny defects and good parts that vary a lot. New lighting costs only 0 to 4 AUROC points, so it is not the main reason, but it breaks a fixed threshold. The number of objects was not tested on its own.

- **The pictures are good cases, picked by hand.** The bottle outline (93.7 % overlap) is far better than the 48 % mean.
- **Heatmap colour scales** are relative. In v15 the four wood maps are scaled individually, and the five DINOv2 robustness maps share one scale.
- **The maps are t-SNE.** Distances are approximate. One dot is one photo: the score-weighted mean embedding of its 1 % most unusual patches.
- **Purity** counts, in each group, the share of the most common type.

## Rebuild the pictures

`ANOMALYDINO_ROOT=<checkout with data/ and results/> FIRA_DIR=<folder with FiraSans .otf files> python poster/make_figures.py`, then the same with `poster/v8_figures.py` for version 8. `python poster/make_v8.py` (from the repository root) rewrites `versions/v8.tex`. Version 9: `poster/v9_figures.py` (charts), then `poster/make_v9.py`. Version 15: `poster/v15_figures.py`, then `poster/make_v15.py`. Versions 13 (one white area) and 14 (three columns): `poster/v13_figures.py`, then `poster/make_v13.py`. Versions 10 to 12: `poster/v10_figures.py`, then `poster/make_v10.py`; the letter in `build(..., tsne="B")` picks the t-SNE drawing (A to D).

`logo_centralesupelec.png` is the emblem cropped from the logo on centralesupelec.fr. Photos: MVTec AD, CC BY-NC-SA 4.0, non-commercial.
