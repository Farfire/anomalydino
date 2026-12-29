# EXP-022: number of nearest neighbors and number of defect images

**Date:** 2026-12-26. **Status:** complete (15 MVTec AD and 8 MVTec AD 2 categories, 3 seeds).

## 1. Objective

AnomalyDINO compares each patch with its single closest normal patch, and our defect memory uses 4 defect images. Check whether several neighbors, or more defect images, work better.

## 2. Hypotheses

| Hypothesis | Verdict |
|---|---|
| Averaging several neighbors is more accurate than one | **No.** 2 to 5 neighbors are level with 1 on MVTec AD; on MVTec AD 2 the score falls from 72.0 (1) to 69.0 (20) |
| More than 4 defect images help | **Not on MVTec AD:** 98.8 (4), 98.8 (8), 98.7 (16). **Perhaps on MVTec AD 2:** 73.3 (4), 74.6 (8), higher in all 3 seeds but with only 7 defective test images per category |

## 3. Setup

- DINOv2 ViT-S/14, 448 px, 8 rotations of the references, same masking and image score (mean of the top 1 % distances) as EXP-020.
- Neighbors: mean cosine distance to the 1, 2, 3, 5, 10 or 20 closest normal patches. No defect image.
- Defect images: 0, 1, 2, 4, 8, 16 (up to 8 on MVTec AD 2, regular light), weight 0.25 fixed in advance, 1 neighbor.
- **Same test images for every variant of a dataset:** the 16 (or 8) defect images of the largest setting are removed for all. This makes the absolute numbers differ slightly from EXP-020.
- **Check:** with only 4 defect images removed, as in EXP-020, the results are the same: 98.17 and 98.91 on MVTec AD, 71.24 and 72.05 on MVTec AD 2.

## 4. Runs and hardware

Google Colab, NVIDIA T4, session `anomalydino-exp022`, 2026-12-26 14:48 to 16:07. Compute time: 43 min for MVTec AD, 23 min for MVTec AD 2. Code commit `b8eb84b`. The DGX account was at its 4-job limit. Outputs on the Mac: `results/exp022-colab/`.

## 5. Results

16 normal images. Mean ± standard deviation over 3 seeds, in %.

![Neighbors and defect images](neighbors_and_defects.png)

| Neighbors | MVTec AD AUROC | AU-PRO 30 % | MVTec AD 2 AUROC | AU-PRO 30 % |
|---|---|---|---|---|
| **1** | **98.06 ± 0.17** | **93.17** | **72.02 ± 0.45** | 65.95 |
| 2 | 98.05 ± 0.17 | | 71.52 ± 0.87 | |
| 3 | 98.04 ± 0.18 | | 70.69 ± 0.74 | |
| 5 | 98.03 ± 0.19 | 92.98 | 70.24 ± 1.15 | 66.25 |
| 10 | 97.95 ± 0.22 | | 70.01 ± 0.91 | |
| 20 | 97.77 ± 0.24 | | 69.02 ± 0.97 | |

| Defect images | MVTec AD AUROC | AU-PRO 30 % | MVTec AD 2 AUROC | AU-PRO 30 % |
|---|---|---|---|---|
| 0 | 98.06 ± 0.17 | 93.17 | 72.02 ± 0.45 | 65.95 |
| 1 | 98.34 ± 0.14 | | 73.40 ± 0.64 | |
| 2 | 98.69 ± 0.16 | | 73.25 ± 1.64 | |
| **4** | **98.81 ± 0.18** | 95.00 | 73.32 ± 0.21 | 72.46 |
| 8 | 98.76 ± 0.25 | 95.23 | **74.60 ± 0.90** | 73.65 |
| 16 | 98.71 ± 0.12 | 95.27 | too few defects | |

With 1 normal image, 1 to 3 neighbors are level (96.4, 96.4, 96.3 on MVTec AD) and 4, 8 and 16 defect images give the same 97.3.

## 6. Observations

- A likely reason why more neighbors do not help: a rare but normal patch may have only one good match in the memory, so averaging pushes its distance up. Not tested.
- MVTec AD is close to its ceiling. The gain from defect images comes mainly from screw (90.4 to 95.1) and pill (96.7 to 98.4).

## 7. Conclusion

Keep **1 neighbor** and **4 defect images**.

## 8. Limits and next steps

- MVTec AD 2 keeps only 7 defective test images per category here, so the gain from 8 images is not established. Defects under the other lightings could give a larger test.
- The defect weight stayed at 0.25; a larger memory might prefer another weight.

## 9. Files

`summary.json`, `neighbors_and_defects.png`, [`jobs/exp022_neighbors_defects.py`](../../jobs/exp022_neighbors_defects.py), [`scripts/summarize_exp022.py`](../../scripts/summarize_exp022.py).
