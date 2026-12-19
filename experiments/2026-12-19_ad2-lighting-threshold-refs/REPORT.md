# EXP-018: MVTec AD 2 lighting, fixed-threshold errors and references under the new lighting

## Objective

Answer two production questions from the brief for a line where the lighting changes:

- **Part A:** with one image threshold set on regular light, how many false alarms and misses happen under each lighting?
- **Part B:** does adding 1, 2 or 4 normal images taken under the new lighting to the reference set fix it?

## Hypotheses

| Hypothesis | Verdict |
|---|---|
| A threshold calibrated on regular light raises false alarms under shifted lighting | ✅ Supported: 2.9% false alarms on regular light vs 18.8–23.9% under `shift_1/2/3` (4 refs) |
| More regular-light references (16 vs 4) make the threshold more robust | ❌ Rejected: 16 refs raise false alarms under `shift_*` (27.0–45.1%) while lowering misses |
| Adding a few normal images under the new lighting improves detection | ✅ Supported on a matched category set: image AUROC 60.2 → 67.1, AU-PRO 5% 29.8 → 33.1, false alarms 18.5% → 7.0% with 0 → 4 lit references |

## Setup

- Model: frozen DINOv2 ViT-S/14, 448 px, patch k-NN (cosine), image score = mean of top 1% patch distances; no defect bank.
- References: normal images from `train/good` (regular light), disjoint slice per seed, rotation augmentation. Seeds 0, 1, 2.
- Threshold: mean + 3 std of the image scores of all `validation/good` images (regular light, never used as references or test).
- Test: `test_public`, per lighting (`regular`, `overexposed`, `underexposed`, `shift_1`, `shift_2`, `shift_3`).
- Part A: 4 or 16 regular references; false-alarm rate on good test images, miss rate on defective ones.
- Part B: 4 regular references + n ∈ {0, 1, 2, 4} normal `test_public` images of lighting L (random per seed). The scenes of those lit references are removed from the lighting-L evaluation (good images only; `good/` and `bad/` reuse numbers, fixed in commit `b0b1e90`). The threshold is recomputed from the new bank. n = 4 runs only when at least 2 good images remain to score, so `fruit_jelly`, `sheet_metal` and `vial` (4–5 good images per lighting) have no n = 4 row.

## Runs and hardware

| Item | Value |
|---|---|
| Platform | Google Colab Pro, NVIDIA A100-SXM4-40GB, High-RAM (DGX SSH refused this day) |
| Code | GitHub `107e409` + embedded package of commit `6838433` |
| Notebook | Drive `anomalydino_runs/anomalydino_exp015-019_runner_v4_a100.ipynb` (2nd experiment in the runner) |
| Wall time | 80 min (data reused from EXP-019); 222–809 s per category |
| Outputs | Mac `results/colab_v4/exp018/`; copied here: `exp018_ad2_lighting_refs.json`, `run_info.txt` |

## Results

### Part A: fixed threshold from regular light

Mean over 8 categories × 3 seeds, %:

| Lighting | 4 refs false alarms | 4 refs misses | 16 refs false alarms | 16 refs misses |
|---|---|---|---|---|
| regular | 2.9 | 74.7 | 2.9 | 69.2 |
| overexposed | 3.3 | 75.6 | 2.9 | 70.6 |
| underexposed | 2.9 | 75.8 | 3.3 | 69.7 |
| shift_1 | 18.8 | 57.8 | 27.0 | 49.2 |
| shift_2 | 23.9 | 53.3 | 32.0 | 40.3 |
| shift_3 | 22.1 | 52.7 | 45.1 | 35.9 |

### Part B: references under the new lighting

Matched set (`can`, `fabric`, `rice`, `wallplugs`, `walnuts`: the categories with an n = 4 run), mean over the 5 non-regular lightings × 3 seeds, %:

| Lit references added | Image AUROC | AU-PRO 5% | False alarms | Misses |
|---|---|---|---|---|
| 0 | 60.2 | 29.8 | 18.5 | 64.9 |
| 1 | 64.0 | 31.8 | 13.3 | 67.6 |
| 2 | 64.9 | 33.0 | 10.2 | 70.3 |
| 4 | **67.1** | **33.1** | **7.0** | 73.2 |

All 8 categories, n ≤ 2 only (mean over 5 lightings × 3 seeds), %:

| Lit references added | Image AUROC | AU-PRO 5% | False alarms | Misses |
|---|---|---|---|---|
| 0 | 69.9 | 39.5 | 14.2 | 63.0 |
| 1 | 71.5 | 41.0 | 9.7 | 65.0 |
| 2 | 71.5 | 41.8 | 7.0 | 67.1 |

Per lighting, all available categories:

| Lighting | n | Image AUROC | AU-PRO 5% | False alarms | Misses |
|---|---|---|---|---|---|
| overexposed | 0 | 71.7 | 40.7 | 3.3 | 75.6 |
| overexposed | 2 | 71.9 | 41.3 | 2.1 | 72.8 |
| underexposed | 0 | 73.7 | 40.1 | 2.9 | 75.8 |
| underexposed | 2 | 73.6 | 41.5 | 2.1 | 73.6 |
| shift_1 | 0 | 70.5 | 38.2 | 18.8 | 57.8 |
| shift_1 | 2 | 74.7 | 41.4 | 6.2 | 65.8 |
| shift_2 | 0 | 67.4 | 40.4 | 23.9 | 53.3 |
| shift_2 | 2 | 67.9 | 42.5 | 9.9 | 64.4 |
| shift_3 | 0 | 66.1 | 38.3 | 22.1 | 52.7 |
| shift_3 | 2 | 69.5 | 42.0 | 14.7 | 58.7 |

(The n = 4 row in an all-category average drops to 67.1 / 33.1 only because the three easiest categories are missing from it; the matched table above is the valid comparison.)

## Observations

- **The regular-light threshold is too strict for defects and too loose for `shift_*`.** On regular, over- and underexposed light, it misses about 75% of defective images at ~3% false alarms. Under the `shift_*` lightings, normal images score higher, so false alarms jump to 19–24% (and misses drop because everything scores higher).
- **16 regular references do not help robustness.** They lower misses (sharper bank) but raise false alarms under `shift_3` to 45%: the bank becomes more specific to regular light.
- **A few lit references are the cheap fix.** Two normal images under the new lighting cut false alarms under `shift_1` from 18.8% to 6.2% and raise image AUROC by 4.2 pp. Gains continue up to 4 images on the matched set.
- Misses rise as false alarms fall: the threshold moves up, so it is a precision–recall trade-off, not a free gain. The mean + 3 std rule is conservative; a lower multiplier would trade some false alarms back for fewer misses.

## Conclusion

For a line whose lighting can shift, do not reuse a regular-light threshold. Capture 2–4 normal images under each new lighting, add them to the reference bank and recompute the threshold: false alarms fall about 2–3×, and AUROC and AU-PRO 5% improve. Adding more regular-light references is not a substitute.

## Next steps

1. Tune the threshold multiplier (for example mean + 1–2 std) per category on a setup split to balance misses and false alarms.
2. Combine lit references with the dual-memory bank selected in EXP-019.

## Files

- [`exp018_ad2_lighting_refs.json`](exp018_ad2_lighting_refs.json): all per-category, per-lighting, per-seed metrics.
- [`run_info.txt`](run_info.txt): commit, GPU, start time.
- Code: [`jobs/exp018_ad2_lighting_refs.py`](../../jobs/exp018_ad2_lighting_refs.py).
