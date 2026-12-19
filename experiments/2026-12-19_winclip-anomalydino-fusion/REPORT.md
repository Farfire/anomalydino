# EXP-015: WinCLIP (0-shot) + AnomalyDINO (1/4 shots) score fusion

## Objective

Test whether adding a zero-shot text-based score (WinCLIP) to the few-shot AnomalyDINO score improves detection and localization, on MVTec AD and MVTec AD 2 (regular light).

## Hypotheses

| Hypothesis | Verdict |
|---|---|
| Fixed fusion (w = 0.5) improves image AUROC over AnomalyDINO alone | ✅ Small gain: MVTec AD +0.3–0.4 pp, MVTec AD 2 +0.9–1.3 pp |
| A weight tuned on 2 setup defects beats w = 0.5 | ⚠️ Mixed: better on MVTec AD 2 (+1.0–1.9 pp over w = 0.5), not on MVTec AD (−0.1 to −0.2 pp) |
| Fusion improves localization (AU-PRO) | ❌ No: within ±1.5 pp of AnomalyDINO alone; slightly lower on MVTec AD AU-PRO 5% |
| Fusion helps the categories where AnomalyDINO fails | ✅ On MVTec AD 2: `can` +7–19 pp and `wallplugs` +14–21 pp image AUROC (tuned), but `fabric` and `fruit_jelly` lose 6–16 pp |

## Setup

- **AnomalyDINO:** frozen DINOv2 ViT-S/14, patch k-NN (cosine) to 1 or 4 normal reference images (seeds 0, 1, 2), image score = mean of top 1% patch distances, anomaly map from patch distances.
- **WinCLIP:** zero-shot, compositional prompt ensemble (CPE), image score and window-based anomaly map; no reference images (identical across shots and seeds).
- **Normalization:** each score and map is z-normalized per category using held-out normal "calib" images (never references, never test):

$$
z = \frac{x - \mu_{\text{calib}}}{\sigma_{\text{calib}}}
$$

- **Fusion** (image score and pixel map):

$$
s_{\text{fused}} = w \, z_{\text{DINO}} + (1 - w) \, z_{\text{WinCLIP}}
$$

| Symbol | Meaning |
|---|---|
| $x$ | raw image score or pixel value of one method |
| $\mu_{\text{calib}}, \sigma_{\text{calib}}$ | mean and std of that method's scores on the calib normal images of the category |
| $z$ | normalized score; 0 means "typical normal image" |
| $w$ | weight on AnomalyDINO (1 = DINO only, 0 = WinCLIP only) |

Both methods are put on the same "how unusual for a normal image" scale before averaging.

- **Variants:** `dino`, `winclip`, `fused_w0.5`, `fused_tuned` (w from the grid 0.0–1.0, step 0.1, maximizing image AUROC + pixel AUROC on the calib normals + 2 setup defect images; ties go to the value closest to 0.5).
- **Evaluation:** held-out test split with the 2 setup defects removed. MVTec AD: 15 categories, 448 px. MVTec AD 2: 8 categories, `test_public` regular light only.

## Runs and hardware

| Item | Value |
|---|---|
| Platform | Google Colab Pro, NVIDIA A100-SXM4-40GB, High-RAM (DGX SSH refused this day) |
| Code | GitHub `107e409` + embedded package of commit `6838433` |
| Notebook | Drive `anomalydino_runs/anomalydino_exp015-019_runner_v4_a100.ipynb` (3rd experiment in the runner) |
| Wall time | ~57 min: MVTec AD ~30 min (67–204 s per category), MVTec AD 2 regular ~25 min (~190 s per category) |
| Outputs | Mac `results/colab_v4/exp015/`; copied here: `exp015_mvtec.json`, `exp015_ad2.json`, `run_info.txt` |

## Results

Macro average over categories, mean over 3 seeds (%). AU-PRO 30% / 5% = area under the per-region-overlap curve up to 30% / 5% false-positive rate.

### MVTec AD (15 categories)

| Shots | Variant | Image AUROC | AU-PRO 30% | AU-PRO 5% |
|---|---|---|---|---|
| 1 | DINO only | 96.5 ± 0.4 | **91.8** | **75.1** |
| 1 | WinCLIP only | 90.4 | 62.2 | 28.0 |
| 1 | Fused, w = 0.5 | **96.9 ± 0.6** | 91.4 | 73.2 |
| 1 | Fused, w tuned | 96.8 ± 0.4 | 91.0 | 72.7 |
| 4 | DINO only | 97.5 ± 0.1 | **92.4** | **75.7** |
| 4 | WinCLIP only | 90.4 | 62.2 | 28.0 |
| 4 | Fused, w = 0.5 | **97.8 ± 0.2** | 92.1 | 74.2 |
| 4 | Fused, w tuned | 97.6 ± 0.1 | 92.3 | 75.1 |

### MVTec AD 2, regular light (8 categories)

| Shots | Variant | Image AUROC | AU-PRO 30% | AU-PRO 5% |
|---|---|---|---|---|
| 1 | DINO only | 66.6 ± 2.5 | 60.7 | 37.7 |
| 1 | WinCLIP only | 56.2 | 37.0 | 13.2 |
| 1 | Fused, w = 0.5 | 67.9 ± 1.9 | 61.5 | 37.9 |
| 1 | Fused, w tuned | **69.8 ± 1.8** | **61.9** | **38.1** |
| 4 | DINO only | 72.1 ± 1.7 | 62.9 | 40.8 |
| 4 | WinCLIP only | 56.2 | 37.0 | 13.2 |
| 4 | Fused, w = 0.5 | 73.0 ± 2.6 | 62.3 | 40.3 |
| 4 | Fused, w tuned | **74.0 ± 2.0** | **63.4** | **41.2** |

### Per category: fused (w tuned) minus DINO only, image AUROC (pp)

| MVTec AD 2 | 1 shot | 4 shots |
|---|---|---|
| can | +18.6 | +7.3 |
| fabric | −6.1 | −9.3 |
| fruit_jelly | −16.4 | −9.7 |
| rice | +3.3 | +5.5 |
| sheet_metal | 0.0 | 0.0 |
| vial | +5.1 | +7.2 |
| wallplugs | +20.8 | +14.4 |
| walnuts | −0.3 | −0.3 |

On MVTec AD, per-category differences stay within −1.6 to +1.9 pp (largest gains: `cable` +1.7–1.9, `transistor` +1.0).

Tuned weights: mean w ≈ 0.63–0.68 on both datasets, spanning the full grid (0.0–1.0) on MVTec AD 2.

## Observations

- WinCLIP alone matches EXP-005 on MVTec AD (90.4% image AUROC, 62.2% AU-PRO 30%), a consistency check on the CPE implementation.
- On MVTec AD, AnomalyDINO is already near the ceiling; fusion adds at most 0.4 pp image AUROC and slightly blurs localization (−1.5 to −2.4 pp AU-PRO 5% at 1 shot).
- On MVTec AD 2, fusion is a per-category bet: it rescues `can` and `wallplugs`, the two categories where AnomalyDINO is near chance (EXP-019), and hurts `fabric` and `fruit_jelly`. The setup-tuned weight captures part of this (+1.9 pp macro at 1 shot), but 2 setup defects are a noisy signal.
- Localization barely moves: WinCLIP's coarse window maps (AU-PRO 5% 13.2% on MVTec AD 2) add little to DINO's patch maps.

## Conclusion

Score fusion is a modest image-level gain (+0.3 pp on MVTec AD, +1.9–3.2 pp tuned on MVTec AD 2) and no localization gain. Its real value is on the categories where few-shot DINO fails (`can`, `wallplugs`), which makes it a candidate for a per-category switch in the leaderboard entry, chosen on the setup split.

## Next steps

1. Combine the setup-tuned fusion with the dual-memory bank (EXP-019) on MVTec AD 2 and check `can` and `wallplugs`.
2. VisA fusion runs inside EXP-016.

## Files

- [`exp015_mvtec.json`](exp015_mvtec.json), [`exp015_ad2.json`](exp015_ad2.json): per-category, per-shot, per-seed metrics and tuned weights.
- [`run_info.txt`](run_info.txt): commit, GPU, start time.
- Code: [`jobs/exp015_fusion.py`](../../jobs/exp015_fusion.py).
