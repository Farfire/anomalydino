# AnomalyDINO poster (A1 portrait, 594 x 841 mm)

Print deadline: **2026-12-28**. Session: 2027-01-05, 13:45 to 17:00. Compare the five versions in the [report](../reports/2026-12-25_poster-concepts.md).

| Path | Use |
|---|---|
| [`versions/`](versions/) | The posters, one `.tex` file each. **Current draft: `6_all_questions.tex`** |
| [`pdf/`](pdf/) | Compiled posters, ready to print |
| [`poster.sty`](poster.sty) | Names, project title, link, fonts, and the sentence for each result (shared by all versions) |
| [`make_figures.py`](make_figures.py), [`embed.py`](embed.py), [`gallery.py`](gallery.py), [`lighting.py`](lighting.py) | Rebuild the pictures; `embed.py` first, for the clustering maps |

## Open in Overleaf

1. From the repo root: `git archive --format=zip -o anomalydino-poster.zip HEAD:poster`
2. Overleaf: New Project, Upload Project, choose the zip.
3. Compiler pdfLaTeX, main document `versions/1_half_hazelnut.tex` (or another version).

Blocks are placed with `\at{x}{y}{width}{text}` and `\img{x}{y}{width}{file}`, in mm from the top-left corner. Text does not push other blocks down, so look at the PDF after changing a sentence.

## Where the numbers come from

| Poster | Setup | Source |
|---|---|---|
| 96.6 % image AUROC and the 15 product scores | MVTec AD, 1 good photo per product, 672 px, mean of 3 seeds, 1,725 test photos. The paper reports 96.6 | [EXP-001](../experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md) |
| 93.4 to 95.6 % image AUROC | VisA, 16 good photos, then 4 defect photos added and removed from the test. Weight 0.25 chosen on MVTec AD. 3 seeds | [EXP-016](../experiments/2026-12-20_visa-reproduction-extensions/REPORT.md) |
| 39 to 48 % mean IoU | Thresholded heatmap, then SAM. 120 held-out photos, tuned on 2 others per product. 10 of 15 products improve | [EXP-009](../experiments/2026-12-13_mvtec-ad-sam-fixed/REPORT.md) |
| 3 in 4 (75.6 % purity) and 88 % (87.8 % accuracy) | 14 products, 72 defect types, 4 good photos. k-means is given the number of types. Classifier: logistic regression, 5-fold cross-validation | [EXP-011](../experiments/2026-12-13_defect-clustering-classification-2d/REPORT.md) |
| 3 to 24 % false alarms (2.9 to 23.9) | MVTec AD 2, 8 products, 4 good photos, threshold set under regular light. The other two lightings give 18.8 and 22.1 | [EXP-018](../experiments/2026-12-19_ad2-lighting-threshold-refs/REPORT.md) |

Only in version 6:

| Poster | Setup | Source |
|---|---|---|
| 96.5 and 67.7 % image AUROC | MVTec AD and MVTec AD 2 (usual light), 1 good photo, 448 px, 3 seeds | [EXP-001](../experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md), [EXP-002](../experiments/2026-12-09_mvtec-ad2-shots-lighting/REPORT.md) |
| WinCLIP 94.2 %, DINOv2 about 3 times faster | 1 good photo; 364 and 127 ms per photo | [EXP-005](../experiments/2026-12-12_mvtec-ad-dinov2-vs-winclip-shots/REPORT.md) |
| 2, 16 and 131 photos per second; 98, 86 and 81 % | 448 px, 4 CPU cores, ONNX Runtime, autoencoder score trained on all good photos | [EXP-013](../experiments/2026-12-14_knowledge-distillation-edge/REPORT.md) |
| Maps of walnuts, wall plugs and fabric | Illustration made by `lighting.py`: 1 good photo in usual light, 700 px copies, one color scale per product | not a benchmark |

## Be ready to explain

- **Why MVTec AD 2 is harder:** our report points to tiny defects and good parts that vary a lot. New lighting costs only 0 to 4 AUROC points, so it is not the main reason, but it breaks a fixed threshold. The number of objects was not tested on its own.

- **The pictures are good cases, picked by hand.** The chipped pill outline is far better than the 48 % mean.
- **Each heatmap has its own colour scale**, so brightness does not compare between photos.
- **The maps are t-SNE.** Distances are approximate, and circles were pushed apart so that none overlap, with a wider gap between products. They use 1 good photo per product; the 3 in 4 score uses 4.
- **The SAM outline** was recovered from the saved EXP-009 picture, because the raw mask was not kept.
- **Purity** counts, in each group, the share of the most common type.

## Rebuild the pictures

`ANOMALYDINO_ROOT=<checkout with data/ and results/> FIRA_DIR=<folder with FiraSans .otf files> python poster/make_figures.py`

`logo_centralesupelec.png` is the emblem cropped from the logo on centralesupelec.fr. Photos: MVTec AD, CC BY-NC-SA 4.0, non-commercial.
