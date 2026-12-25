# AnomalyDINO poster (A1 portrait, 594 x 841 mm)

Print deadline: **2026-12-28**. Session: 2027-01-05, 13:45 to 17:00.

| File | Use |
|---|---|
| [`main.tex`](main.tex) | Poster to edit (concept 1). Names and title are at the top |
| [`main.pdf`](main.pdf) | Compiled version |
| [`poster.sty`](poster.sty) | Fonts, colours and placement macros |
| [`concepts/`](concepts/) | A1 mockups of the four other concepts |
| [`preview/`](preview/) | Small images of all five |
| [`make_figures.py`](make_figures.py) | Rebuilds every figure from saved results |

## Open in Overleaf

1. From the repo root: `git archive --format=zip -o anomalydino-poster.zip HEAD:poster`
2. Overleaf: New Project, Upload Project, choose the zip.
3. Compiler pdfLaTeX, main document `main.tex` (or a file in `concepts/`).

Blocks are placed with `\at{x}{y}{width}{text}` and `\img{x}{y}{width}{file}`, in mm from the top-left corner. Text does not reflow between blocks, so look at the PDF after changing a length.

## Where the numbers come from

| Poster | Source |
|---|---|
| 96.6 % AUROC, 92.7 % PRO, same as the paper | [EXP-001](../experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md) (1 photo, 672 px, 3 seeds) |
| VisA matches the paper (image AUROC); 93.4 to 95.6 % with 4 defect photos | [EXP-016](../experiments/2026-12-20_visa-reproduction-extensions/REPORT.md) (16 good photos, alpha frozen at 0.25) |
| MVTec AD 98.2 to 98.9 %, AD 2 rows, sheet metal loss, cans and wall plugs below 50 % | [EXP-010](../experiments/2026-12-13_dual-memory-normal-defect/REPORT.md) (alpha 0.25 for the chart; cans and wall plugs stay below 50 % at 0.25 and 0.50) |
| 39.3 to 47.9 % IoU, change per category | [EXP-009](../experiments/2026-12-13_mvtec-ad-sam-fixed/REPORT.md) (2 tuning and 8 held-out photos per category) |
| False alarms per lighting (8 categories); 18.5 to 7.0 % and misses 64.9 to 73.2 % (5 categories, mean of 5 lightings) | [EXP-018](../experiments/2026-12-19_ad2-lighting-threshold-refs/REPORT.md) |
| Attention 66.7 % PRO | [EXP-006](../experiments/2026-12-12_mvtec-ad-attention-localization/REPORT.md) |

## Be ready to explain

- The hero photos are among the best cases (the poster says so). `hazelnut/hole/000` has an IoU of 90.4 %, against a mean of 47.9 %.
- SAM outlines were recovered from the saved EXP-009 sheets, because the raw masks were not kept. Their IoU is 0.2 to 5.3 points below the logged value (`make_figures.py` prints both).
- Each heatmap is scaled on its own image, so colours do not compare between photos.
- Alpha was chosen after looking at MVTec AD test results. VisA is the clean check.

## Rebuild the figures

`ANOMALYDINO_ROOT=<checkout with data/ and results/> FIRA_DIR=<folder with FiraSans .otf files> python poster/make_figures.py`

Photos: MVTec AD and MVTec AD 2, CC BY-NC-SA 4.0, non-commercial.
