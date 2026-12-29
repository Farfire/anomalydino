# EXP-020: WinCLIP+ with a defect memory, and fusion with DINOv2

**Date:** 2026-12-25. **Status:** complete (15 MVTec AD and 8 MVTec AD 2 categories, 3 seeds).

## 1. Objective

Give WinCLIP+ the memory DINOv2 got in EXP-010 (normal images plus 4 defect images), try several text prompts, then combine WinCLIP+ and DINOv2.

## 2. Hypotheses

| Hypothesis | Verdict |
|---|---|
| Defect images improve WinCLIP+ | **Barely, and only on MVTec AD:** +0.2 to +0.4 points of image AUROC; −0.6 on MVTec AD 2 at 16-shot |
| Four prompts are enough | **No:** 0.8 to 1.1 points below the full prompt set for WinCLIP+ on MVTec AD. Adding the known defect names changes nothing clear |
| Combining both models improves detection | **Yes:** best image AUROC at every shot count among the settings fixed in advance (alpha 0.25, w 0.5), on both datasets |
| Combining both models improves localization | **No:** with defect images, adding WinCLIP+ lowers AU-PRO 5% (78.7 → 76.8 on MVTec AD, 45.0 → 40.4 on MVTec AD 2) |
| A weight chosen on the setup images beats an equal average | **No clear gain:** differences stay within the variation between seeds |

## 3. Setup

- DINOv2 ViT-S/14 at 448 px (8 rotations of the references, EXP-010 masking); OpenCLIP ViT-B/16+ at 240 px with 1x1, 2x2 and 3x3 windows (EXP-005).
- 1, 4 or 16 normal images and 4 defect images per category. Seeds 0, 1, 2.
- **Same test images for every variant:** the 4 setup defects of each seed are removed. MVTec AD 2 uses regular light only.
- Defect memory of WinCLIP+: windows that overlap the defect mask by more than 5%, 8 rotations. Score of a patch or window:

$$
s = d_{\text{normal}} - \alpha\, d_{\text{defect}} + c
$$

| Symbol | Meaning |
|---|---|
| $d_{\text{normal}}$, $d_{\text{defect}}$ | distance to the closest normal, or defect, embedding |
| $\alpha$ | weight of the defect memory: 0.25, fixed in advance from EXP-010 (0.5 also in the metrics file) |
| $c$ | constant that keeps scores positive; it does not change WinCLIP+ rankings |

In plain words: a patch scores higher when it is far from normal patches and close to known defects.

- **Fusion:** average of the two z-scores, with mean and standard deviation from 8 held-out normal training images. Main variant: equal weights, fixed in advance.
- Tuned weights use only those 8 images and the 4 setup defects. Each setup defect is scored against the other 3, never against itself.
- Four prompts: "a photo of a flawless X.", "a photo of a X without defect.", "a photo of a damaged X.", "a photo of a X with defect."

## 4. Runs and hardware

| Slurm job | Part | Hardware | Wall time |
|---|---|---|---|
| 14327 | MVTec AD, 8 categories | `prod10`, A100 `1g.10gb`, 4 CPUs, 14 GB | 38 min |
| 14328 | MVTec AD, 7 categories | same | 35 min |
| 14329 | MVTec AD 2, 4 categories | same | 20 min |
| 14330 | MVTec AD 2, 4 categories | same | 22 min |

Code commit `7508418`. Slurm marks the jobs `FAILED` because the last cleanup line could not delete read-only dataset files; all 23 result files were already written. Outputs: DGX HOME `~/anomalydino/results/exp020-*`, Mac `results/exp020/`.

## 5. Results

Mean ± standard deviation over 3 seeds, in %.

### MVTec AD (15 categories)

| Variant | AUROC 1-shot | 4-shot | 16-shot | AU-PRO 30%, 16-shot | AU-PRO 5%, 16-shot |
|---|---|---|---|---|---|
| WinCLIP text, 4 prompts | 88.2 ± 0.1 | 88.2 ± 0.1 | 88.2 ± 0.1 | n/a | n/a |
| WinCLIP text, full prompt set | 90.3 ± 0.0 | 90.3 ± 0.0 | 90.3 ± 0.0 | n/a | n/a |
| WinCLIP text, full set + known defect names | 89.9 ± 0.1 | 89.9 ± 0.1 | 89.9 ± 0.1 | n/a | n/a |
| CLIP images only | 90.5 ± 1.0 | 93.5 ± 0.4 | 95.5 ± 0.4 | n/a | n/a |
| CLIP images + 4 defect images | 91.2 ± 0.9 | 94.2 ± 0.3 | 96.2 ± 0.3 | n/a | n/a |
| WinCLIP+, 4 prompts | 93.3 ± 0.7 | 94.7 ± 0.2 | 95.3 ± 0.1 | n/a | n/a |
| WinCLIP+ | 94.4 ± 0.7 | 95.6 ± 0.3 | 96.2 ± 0.2 | 86.5 ± 0.1 | 59.9 ± 0.3 |
| WinCLIP+ + 4 defect images | 94.8 ± 0.7 | 96.0 ± 0.2 | 96.4 ± 0.2 | 87.2 ± 0.1 | 60.7 ± 0.1 |
| DINOv2 | 96.4 ± 0.4 | 97.5 ± 0.1 | 98.2 ± 0.2 | 93.0 ± 0.1 | 76.4 ± 0.1 |
| DINOv2 + 4 defect images | 97.4 ± 0.4 | 98.3 ± 0.2 | 98.9 ± 0.2 | 94.8 ± 0.2 | 78.7 ± 0.2 |
| DINOv2 + WinCLIP+ | 97.2 ± 0.7 | 98.1 ± 0.1 | 98.6 ± 0.1 | 93.8 ± 0.0 | 77.4 ± 0.1 |
| **Both + 4 defect images (main variant)** | 97.8 ± 0.7 | 98.7 ± 0.1 | 99.1 ± 0.2 | 94.2 ± 0.1 | 76.8 ± 0.1 |
| Same, weight tuned on setup images | 97.9 ± 0.5 | 98.6 ± 0.1 | 99.1 ± 0.2 | n/a | n/a |
| Same, weight from setup reliability | 97.8 ± 0.7 | 98.7 ± 0.2 | 99.1 ± 0.2 | 94.3 ± 0.2 | 77.5 ± 0.3 |

### MVTec AD 2, regular light (8 categories)

| Variant | AUROC 1-shot | 4-shot | 16-shot | AU-PRO 30%, 16-shot | AU-PRO 5%, 16-shot |
|---|---|---|---|---|---|
| WinCLIP text, 4 prompts | 55.5 ± 0.3 | 55.5 ± 0.3 | 55.5 ± 0.3 | n/a | n/a |
| WinCLIP text, full prompt set | 55.8 ± 0.4 | 55.8 ± 0.4 | 55.8 ± 0.4 | n/a | n/a |
| CLIP images only | 64.4 ± 1.8 | 69.6 ± 2.8 | 70.4 ± 1.4 | n/a | n/a |
| CLIP images + 4 defect images | 65.6 ± 2.6 | 68.5 ± 3.1 | 70.7 ± 1.8 | n/a | n/a |
| WinCLIP+, 4 prompts | 61.8 ± 1.5 | 62.7 ± 1.3 | 62.0 ± 1.0 | n/a | n/a |
| WinCLIP+ | 64.0 ± 0.7 | 66.1 ± 1.6 | 64.4 ± 1.3 | 48.9 ± 0.4 | 22.9 ± 0.9 |
| WinCLIP+ + 4 defect images | 64.0 ± 1.3 | 65.0 ± 0.8 | 63.8 ± 0.3 | 47.3 ± 0.8 | 22.1 ± 1.0 |
| DINOv2 | 65.8 ± 2.6 | 71.6 ± 1.2 | 71.2 ± 1.3 | 63.3 ± 0.7 | 41.1 ± 0.9 |
| DINOv2 + 4 defect images | 66.4 ± 3.1 | 72.0 ± 1.4 | 72.1 ± 1.3 | 70.2 ± 1.6 | 45.0 ± 2.0 |
| DINOv2 + WinCLIP+ | 68.5 ± 2.2 | 73.8 ± 2.2 | 73.1 ± 0.3 | 64.2 ± 1.4 | 41.1 ± 0.6 |
| **Both + 4 defect images (main variant)** | 70.3 ± 1.2 | 74.2 ± 1.9 | 75.4 ± 1.4 | 65.0 ± 1.1 | 40.4 ± 0.6 |
| Same, weight tuned on setup images | 70.4 ± 1.1 | 73.7 ± 3.0 | 73.9 ± 2.0 | n/a | n/a |
| Same, weight from setup reliability | 70.3 ± 1.7 | 73.9 ± 2.1 | 75.0 ± 0.6 | 68.4 ± 0.9 | 43.7 ± 0.8 |

### Per category, 16-shot image AUROC: DINOv2 → both + 4 defect images

| Category | DINOv2 | Main variant | Change |
|---|---|---|---|
| bottle | 100.0 | 100.0 | +0.0 |
| cable | 94.4 | 97.2 | +2.8 |
| capsule | 95.4 | 96.0 | +0.6 |
| carpet | 100.0 | 100.0 | +0.0 |
| grid | 99.8 | 99.9 | +0.1 |
| hazelnut | 100.0 | 100.0 | +0.0 |
| leather | 100.0 | 100.0 | +0.0 |
| metal_nut | 100.0 | 100.0 | +0.0 |
| pill | 96.9 | 98.6 | +1.7 |
| screw | 90.8 | 96.1 | +5.2 |
| tile | 100.0 | 100.0 | +0.0 |
| toothbrush | 99.6 | 99.0 | -0.5 |
| transistor | 98.2 | 99.7 | +1.5 |
| wood | 98.1 | 100.0 | +1.9 |
| zipper | 99.3 | 99.9 | +0.6 |
| can (AD 2) | 37.4 | 52.5 | +15.2 |
| fabric (AD 2) | 55.9 | 54.3 | -1.7 |
| fruit_jelly (AD 2) | 89.1 | 92.1 | +3.0 |
| rice (AD 2) | 83.1 | 85.7 | +2.6 |
| sheet_metal (AD 2) | 90.2 | 87.9 | -2.3 |
| vial (AD 2) | 90.9 | 91.5 | +0.6 |
| wallplugs (AD 2) | 37.9 | 48.8 | +10.9 |
| walnuts (AD 2) | 85.5 | 90.0 | +4.5 |

## 6. Observations

- **Consistency check:** DINOv2 at 16-shot gives 98.17, and 99.14 with 4 defect images at alpha 0.5, the same values as EXP-010.
- On MVTec AD, DINOv2 + 4 defect images already reaches 98.9; adding WinCLIP+ gives 99.1, a difference close to the variation between seeds. The larger gain is on MVTec AD 2 (72.1 → 75.4).
- At alpha 0.5, DINOv2 + 4 defect images reaches 99.14 on MVTec AD without WinCLIP+.
- On MVTec AD 2, WinCLIP text alone is near chance (55.8), yet it still helps the combination.
- Cost: the combination needs both models, and WinCLIP+ alone takes about 364 ms per image (EXP-005). The combined time was not measured.

## 7. Conclusion

Use both models for the image score, and keep the DINOv2 map with the defect memory for localization. This split was noticed after seeing the results, so it still needs a check on new data.

## 8. Next steps

- Test that split on VisA.
- Test other MVTec AD 2 lights.

## 9. Files

- [`summary.json`](summary.json): means over categories. [`metrics.json`](metrics.json): every category, shot count, seed and variant.
- Code: [`jobs/exp020_clip_dual_fusion.py`](../../jobs/exp020_clip_dual_fusion.py), [`jobs/run_exp020.sbatch`](../../jobs/run_exp020.sbatch), [`scripts/summarize_exp020.py`](../../scripts/summarize_exp020.py).
