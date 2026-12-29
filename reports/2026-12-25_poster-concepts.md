# Posters for the deep learning session

## Version v18

[![v18](../poster/preview/v18.jpg)](../poster/pdf/v18.pdf)

Fabian chose option 1, Raspberry, with round markers. The distillation chart uses hollow circles for graphics-processor timings and filled circles for processor timings. The 58 placed images, text and values match the option 1 proof, and the pixel changes are confined to the marker regions.

Generate the source and vector figures with `python poster/make_v18.py`, then compile `versions/v18.tex` with pdfLaTeX from `poster/`.

## Five palette options

The five proofs restore the exact v15 method colors. WinCLIP+ is blue, DINOv2 is orange, and DINOv2 with four defect images is green. The left published-results bars follow the same colors. The cluster options keep gray and muted gold and vary the raspberry, coral, rose, peach, or plum accent with purple and teal. Each proof includes its own distillation and mean intersection over union colors.

[Cluster options](../poster/preview/cluster-palette-options.jpg) · [Distillation and overlap options](../poster/preview/secondary-palette-options.jpg)

Each proof renders to one A1 page. All 58 placed images, the text and numbers, and pixels outside the four edited areas match v16. Cluster label contrast is at least 4.98:1 across the five original palettes. Marker shapes also distinguish the classes in grayscale and three color-vision simulations.

Generate the proofs from the repository root with `python poster/compare_palettes.py results/poster-palette-options`. From `poster/`, set `TEXINPUTS` to the absolute output directory plus a trailing colon and run pdfLaTeX twice on each numbered source.

## Version v17

[![v17](../poster/preview/v17.jpg)](../poster/pdf/v17.pdf)

WinCLIP+ is red, DINOv2 is blue, and DINOv2 with four defect images is green. The line charts and localization bars match the legend's circle, square, and triangle. The speed chart names each point. Distillation keeps the blue teacher and uses ochre and charcoal for the two named students.

The hazelnut classes use slate gray, brown, purple, teal, and gold. Each class keeps the same color across its points, density cloud, and photo frame, and the marker beside each photo matches its points.

The one-page A1 proof was compared with v16 at 120 dots per inch. All 58 placed images and their positions match. The extracted text and numbers match, and there are zero changed pixels outside the four edited areas. Updated labels have at least 4.98:1 contrast in the original palette and 4.63:1 across the three simulated color-vision deficiencies. [Build notes](../poster/README.md#open-in-overleaf)

## Version v16

[![v16](../poster/preview/v16.jpg)](../poster/pdf/v16.pdf)

The blue band identifies the paper method reproduced in the project. The rust band introduces the team's extensions and experiments. The Segment Anything refinement is marked as a team addition where it branches from the paper's anomaly map. The left column explicitly labels the published AnomalyDINO results.

The revised layout adds space above and inside both bands and balances the published one-shot results against the dataset gallery. In the robustness section, red outlines identify the labeled defects directly on all five photos, including both walnut lighting conditions. The maps use the original shared Inferno scale. The side-lit walnut photo uses the regular-light mask for the same scene after checking image alignment.

The method charts use a separate palette from the defect classes. WinCLIP+ is purple across the published results, comparison, and speed charts. The original AnomalyDINO and its DINOv2 baseline use brown, including DINOv2 as the distillation teacher. Teal identifies DINOv2 with four defect images, and the two student models each have their own color.

Two GPT-6.1-Terra reviewers inspected the first render as a student and a teacher. Their feedback led to taller bands and more separation before classification. Both reviewed the revised render and found no overlaps or blocked labels. The comparison captions remain dense at full-poster scale.

Two lines state the results of [EXP-022](../experiments/2026-12-26_neighbors-defect-count/REPORT.md): one neighbor is best (orange, as our addition, under "Nearest neighbor"), and four defect images are enough on MVTec AD (under "Memory of known defects"). A Sonnet 5.6 reader who had not seen the project understood both.

## Version v15

[![v15](../poster/preview/v15.jpg)](../poster/pdf/v15.pdf)

- Used a held-out wood scratch for the WinCLIP+ and DINOv2 comparison. Added two verbatim prompts from the full WinCLIP+ ensemble.
- Compared tile and grid samples for the memory illustration. The tile crack and glue strip are easier to distinguish at poster size, so the poster shows those two tile defects. [Tile and grid comparison](figures/poster_tile_vs_grid.jpg).
- Replaced the regular-light walnut example with a screw missing its tip and framed it in a wider side view. Marked the labeled defects in cyan on the screw, wall-plug and fabric maps, keeping the raw photos above them and retaining both walnut views.
- Added image AUROC and AU-PRO at 30% false-positive rate under the examples. The wood scores average three runs. The robustness scores use the same category, lighting and seed as the displayed maps, with 16 normal references.
- Removed “our choice” from the comparison legend.

The wood and screw maps use the [EXP-020 settings](../experiments/2026-12-25_winclip-defect-memory-fusion/REPORT.md) via the [EXP-022 map code](../jobs/exp022_neighbors_defects.py) on the selected images. The other robustness maps and scores come from [EXP-002](../experiments/2026-12-09_mvtec-ad2-shots-lighting/REPORT.md), job 13285, seed 0. [Source and rebuild notes](../poster/README.md).

## Version v6

[![v6](../poster/preview/v6.jpg)](../poster/pdf/v6.pdf)

Changes from v5, asked by Fabian:

- Same technical wording everywhere: one-shot, image AUROC, categories, reference image.
- Chart by method: the duplicate bar is gone; CLIP with images only is added; all are our own runs except PatchCore. DINOv2 + WinCLIP (96.9 ± 0.6) was removed again: the gain is within the variation between seeds.
- The method steps now give the patch size: 14 x 14 px, so 48 x 48 patches at 672 px.
- Thin red outline around each true defect, from the dataset masks.
- Step 3 shows two real nearest neighbors (cosine similarity 0.40 for the broken patch, 0.97 for a normal one) instead of a second copy of the anomaly map.
- Zipper, tile, cable and metal nut examples moved to the top; the freed space shows speed on the same GPU. The main example is now the hazelnut, so the bottle map appears once.
- Removed for space: the e-means memory compression sentence.

One Claude Sonnet reader reviewed it as a technical audience; the fixes were checked by the lead agent only.

## Version v5

[![v5](../poster/preview/v5.jpg)](../poster/pdf/v5.pdf)

Fabian chose the layout of v4 and asked for more technical titles. v4 is kept unchanged.

| v4 | v5 |
|---|---|
| Can we outline the defect? | Defect detection and localization |
| What type of defect is it? | Defect classification and clustering |
| Where does it still struggle? | Robustness to lighting and scene complexity |
| What if it also sees defects? | Memory bank of known defects |
| Can WinCLIP find defects from words? | WinCLIP: zero-shot with text prompts |
| How many good photos are enough? | Zero-shot vs few-shot (0 to 32 photos) |
| Distillation: can it fit a small device? | Distillation for edge devices |

Descriptions use standard terms (cosine distance, IoU, purity, false positive rate), and the e-means memory compression result was added. One Claude Sonnet reader reviewed it as a technical audience; the fixes were checked by the lead agent only.

## Versions v1 to v4

**Recommended at that time: v3.** It explains the paper inside the main example and shows at once what is ours.

| v1 | v2 | v3 | v4 |
|---|---|---|---|
| [![v1](../poster/preview/v1.jpg)](../poster/pdf/v1.pdf) | [![v2](../poster/preview/v2.jpg)](../poster/pdf/v2.pdf) | [![v3](../poster/preview/v3.jpg)](../poster/pdf/v3.pdf) | [![v4](../poster/preview/v4.jpg)](../poster/pdf/v4.pdf) |
| Previous draft, unchanged | All fixes, paper in a corner box | All fixes, paper explained step by step in the main example | All fixes, paper in a left column, our work on the right |
| Weak: paper only in the footer | Weak: the box comes after the method | Weak: more small text at the top | Weak: crowded, no hazelnut or metal nut pair |

Changes from v1 to v2, v3 and v4: "Where" and "What shape" merged; open zipper instead of the burnt one; section on what is still difficult, with the lighting problem; WinCLIP from words; zero-shot against few-shot chart; Distillation with ONNX Runtime and TensorRT; e-means and autoencoder embeddings; dots explained; GitHub logo and small QR code.

One Claude Sonnet reader played a classmate, the teacher and Fabian: v3 preferred by the first two, v2 by the third. Its main points were fixed (cut dots, small chart text, "exact outline", conditions missing beside scores); those fixes were checked by the lead agent only. Not tested on Overleaf.

# Earlier versions (history, last present in commit `b30ba45`)

## First five posters

**Recommendation at that time: version 1.** It has the strongest picture and still shows every result, the graph of all products and the defect clustering. Files and number sources: [`poster/README.md`](../poster/README.md).

| 1. Half hazelnut | 2. Spot the defect | 3. Defect map | 4. Fifteen products | 5. Four questions |
|---|---|---|---|---|
| [Poster 1](https://github.com/Farfire/anomalydino/blob/b30ba45/poster/pdf/1_half_hazelnut.pdf) | [Poster 2](https://github.com/Farfire/anomalydino/blob/b30ba45/poster/pdf/2_spot_the_defect.pdf) | [Poster 3](https://github.com/Farfire/anomalydino/blob/b30ba45/poster/pdf/3_defect_map.pdf) | [Poster 4](https://github.com/Farfire/anomalydino/blob/b30ba45/poster/pdf/4_fifteen_products.pdf) | [Poster 5](https://github.com/Farfire/anomalydino/blob/b30ba45/poster/pdf/5_four_questions.pdf) |

## What changes between versions

| | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| **Title** | Show it one good hazelnut. It spots the damaged ones. | Spot the defect. | Similar defects end up side by side. | 15 products. One good photo of each. | Four questions about a defect |
| **Main picture** | One giant hazelnut, half photo, half heatmap | Eight photos to search, heatmaps as answers | Clustering map made of 520 defect photos | Wall of 15 photos, each beside its heatmap | Four large panels: broken? where? what shape? what kind? |
| **Comes first** | Anomaly detection | A game for people walking past | Defect clustering | Performance on every product | The four tasks, by name |
| **Products shown large** | 1 (all 15 in the graph) | 8 | 6 | 15 | 3 (all 15 in a strip) |
| **Score per product** | Graph | No | No | On each photo | Strip |
| **Clustering** | Small map | Small map | Two large maps | Small map | One large map |
| **Classification (88 %)** | No | No | Yes | No | Yes |
| **Background** | Black, then white | White with a dark band | Dark | Dark | White with orange and dark bands |
| **Weak point** | The split hides half of the defect; a small full view is beside it | The eight examples were picked by hand | Least room for detection | Little room for our own work | Least striking from far away |

**The same in all five:** project title, both names, DINOv2 and Segment Anything, CentraleSupélec emblem, QR code, and four results (96.6 %, 93.4 to 95.6 %, 39 to 48 %, 3 to 24 %) plus 3 in 4 for clustering.

## Reader reviews

Claude Sonnet played a student, the teacher and Fabian over three rounds (three reviewers, three reviewers, then one cold read). Main changes made because of them:

- "The paper, rerun by us" is separated from "What we added", and every result starts with the name of its task.
- The old version 4 (DINOv2 features as colours) was replaced: all three first-round readers ranked it low because its colours explained nothing.
- The lighting result is marked "Not solved", with its setup. It had looked like progress.
- Clustering now says k-means was given the number of defect types.
- Version 3's title no longer says "nobody told it the types".
- Version 5 keeps the same bottle for its first two questions.

The last fixes, made after the cold read, were checked by the lead agent and not by another reviewer. Reviewers disagreed on the best version: 2, 5, 5, then 4.

**Checks:** all five compile from a clean folder with pdfLaTeX to one A1 page, fonts are embedded, and every QR code opens the repo. Not tested on Overleaf itself.

**To decide:** the version, and whether the printer needs bleed. The first five concepts are in commit `c0a05fe`.

## Next version: pictures to choose from

Fabian finds the photo circles of the defect maps unreadable and wants one section per question, with the technologies named. Candidates in [`poster/gallery/`](../poster/gallery/): step-by-step rows for [bottle](../poster/gallery/steps_bottle.png), [zipper](../poster/gallery/steps_zipper.png), [tile](../poster/gallery/steps_tile.png) and [hazelnut](../poster/gallery/steps_hazelnut.png), dot-style t-SNE graphs, and a [score graph](../poster/gallery/scores.png). The other candidates are existing experiment figures.

## Version 6, now v1: every part of the project

[Poster 6](https://github.com/Farfire/anomalydino/blob/b30ba45/poster/pdf/6_all_questions.pdf)

One question per section, with its technologies: detection, localization and segmentation (DINOv2, SAM); clustering and classification; easy against hard dataset (many objects, tiny defects, new light); defect memory; WinCLIP; small networks; score of all 15 products. One Claude Sonnet reader reviewed it; its seven main points were fixed, and the fixes were checked by the lead agent only.
