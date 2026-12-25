# Five posters for the deep learning session

**Recommendation: version 1.** It has the strongest picture and still shows every result, the graph of all products and the defect clustering. Files and number sources: [`poster/README.md`](../poster/README.md).

| 1. Half hazelnut | 2. Spot the defect | 3. Defect map | 4. Fifteen products | 5. Four questions |
|---|---|---|---|---|
| [![1](../poster/preview/1_half_hazelnut.jpg)](../poster/pdf/1_half_hazelnut.pdf) | [![2](../poster/preview/2_spot_the_defect.jpg)](../poster/pdf/2_spot_the_defect.pdf) | [![3](../poster/preview/3_defect_map.jpg)](../poster/pdf/3_defect_map.pdf) | [![4](../poster/preview/4_fifteen_products.jpg)](../poster/pdf/4_fifteen_products.pdf) | [![5](../poster/preview/5_four_questions.jpg)](../poster/pdf/5_four_questions.pdf) |

Click a picture for the full PDF.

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

## Version 6: every part of the project

[![6](../poster/preview/6_all_questions.jpg)](../poster/pdf/6_all_questions.pdf)

One question per section, with its technologies: detection, localization and segmentation (DINOv2, SAM); clustering and classification; easy against hard dataset (many objects, tiny defects, new light); defect memory; WinCLIP; small networks; score of all 15 products. One Claude Sonnet reader reviewed it; its seven main points were fixed, and the fixes were checked by the lead agent only.
