# EXP-019: MVTec AD 2 leaderboard, config selection on test_public

## Objective

Pick the AnomalyDINO configuration to submit to the public MVTec AD 2 benchmark server, using only `test_public` (which has ground truth), before exporting anomaly maps for `test_private` / `test_private_mixed`.

## Hypotheses

| Hypothesis | Verdict |
|---|---|
| Dual memory (16 normal + 2 setup defect images, α = 0.25) beats plain 4-reference AnomalyDINO on AU-PRO 5% | ✅ Supported: +5.5 pp mean over 3 seeds (45.4 vs 39.9), better on 8/8 categories |
| 896 px beats 448 px for dual memory | ⚠️ Inconclusive: on seed 0 only, 896 px is +1.0 pp AU-PRO 5% and +4.3 pp SegF1 over 448 px seed 0, but −3.8 pp image AUROC; below the 448 px 3-seed mean |

## Setup

- Model: frozen DINOv2 ViT-S/14, patch k-NN (cosine), image score = mean of the top 1% patch distances.
- Dual memory score, per patch:

$$
s = d_{\text{normal}} - \alpha \, d_{\text{defect}} + \alpha
$$

| Symbol | Meaning |
|---|---|
| $s$ | patch anomaly score |
| $d_{\text{normal}}$ | cosine distance to the nearest patch in the normal memory bank |
| $d_{\text{defect}}$ | cosine distance to the nearest patch in the defect memory bank |
| $\alpha$ | defect-bank weight (0.25; 0 = plain AnomalyDINO) |

A patch scores higher when it is far from all normal patches and close to a known defect patch.

- Configs: `baseline4_448` (4 normal refs, 448 px, α = 0), `dual16_448` (16 normal refs + defect bank, 448 px), `dual16_896` (same at 896 px).
- References: normal refs from `train/good` (seed selects a disjoint slice, rotation augmentation). Setup defects: 2 images per category from `test_public/bad`, chosen by seed; they also set the per-category pixel threshold for "SegF1 (setup thr)".
- Evaluation: all 6 lighting conditions pooled per category, `test_public` minus the setup defect scenes. Exclusion rule: drop only `bad/` images whose scene id matches a setup defect (the `good/` and `bad/` folders reuse image numbers; the earlier buggy run also dropped good images, fixed in commit `b0b1e90`).
- Seeds: 0, 1, 2 for the 448 px configs; seed 0 only for 896 px (time budget on Colab, commit `6838433`).
- Selection rule: highest mean AU-PRO 5% across seeds.

## Runs and hardware

| Item | Value |
|---|---|
| Platform | Google Colab Pro, NVIDIA A100-SXM4-40GB, High-RAM (DGX SSH refused this day) |
| Code | GitHub `107e409` + embedded package of commit `6838433` |
| Notebook | Drive `anomalydino_runs/anomalydino_exp015-019_runner_v4_a100.ipynb` |
| Wall time | 100 min (≈ 18 min download + 4 min unpack + 78 min scoring) |
| Time per seed (A100) | ~50 s `baseline4_448`, ~63–115 s `dual16_448`, ~133–177 s `dual16_896` per category |
| Outputs | Mac `results/colab_v4/exp019/`; copied here: `exp019_select.json`, `run_info.txt` |

Earlier attempts the same day (L4 GPU, buggy exclusion, two runtime losses while the Mac slept) produced no valid numbers and are superseded by this run.

## Results

Macro average over 8 categories (%, mean ± std over seeds):

| Config | Seeds | Image AUROC | AU-PRO 5% | AU-PRO 30% | SegF1 (oracle thr) | SegF1 (setup thr) |
|---|---|---|---|---|---|---|
| `baseline4_448` | 3 | 70.3 ± 1.4 | 39.9 ± 2.6 | 60.6 ± 1.9 | 33.0 ± 0.9 | 18.9 ± 2.0 |
| `dual16_448` | 3 | **73.5 ± 1.3** | **45.4 ± 3.4** | **68.1 ± 5.4** | 35.4 ± 0.3 | **27.1 ± 3.5** |
| `dual16_896` | 1 | 68.9 | 42.3 | 64.6 | **36.8** | 26.7 |

Same seed only (seed 0), for a fair resolution comparison:

| Config | Image AUROC | AU-PRO 5% | SegF1 (setup thr) |
|---|---|---|---|
| `baseline4_448` | 71.0 | 37.1 | 16.1 |
| `dual16_448` | 72.7 | 41.3 | 22.4 |
| `dual16_896` | 68.9 | 42.3 | 26.7 |

Per category, AU-PRO 5% / SegF1 (setup thr), seed mean:

| Category | baseline4_448 | dual16_448 | dual16_896 (seed 0) |
|---|---|---|---|
| can | 11.4 / 0.1 | 14.3 / 0.1 | 7.4 / 0.0 |
| fabric | 22.1 / 19.6 | 29.7 / 32.9 | 46.0 / 4.1 |
| fruit_jelly | 50.5 / 29.5 | 51.4 / 32.9 | 48.1 / 40.4 |
| rice | 58.6 / 13.3 | 59.1 / 26.6 | 31.7 / 47.1 |
| sheet_metal | 52.6 / 11.1 | 56.9 / 25.8 | 47.4 / 25.7 |
| vial | 67.3 / 27.9 | 74.9 / 28.2 | 71.9 / 23.8 |
| wallplugs | 4.4 / 1.3 | 12.9 / 5.1 | 11.3 / 3.2 |
| walnuts | 52.2 / 48.3 | 64.1 / 65.2 | 74.4 / 68.8 |

**Selected config: `dual16_448`.**

## Observations

- Dual memory is the clear win: +3.2 pp image AUROC, +5.5 pp AU-PRO 5% and +8.2 pp SegF1 (setup threshold) over the 4-reference baseline, consistent with EXP-010.
- 896 px helps some categories a lot (walnuts +10 pp AU-PRO 5%, fabric +16 pp) and hurts others (rice −27 pp). Its single seed makes the comparison noisy: seed 1 of `dual16_448` alone moves the 448 px mean up by several points.
- `can` and `wallplugs` are near failure for every config (AU-PRO 5% ≤ 14, SegF1 ≤ 5). They pull the macro average down most.
- Reference point (public leaderboard, private test, mostly full-training-set methods): AU-PRO 5% median 54.3, SegF1 median 32.7. Our `test_public` numbers are not directly comparable (different split, few-shot), but they suggest a below-median entry.

## Conclusion

Submit `dual16_448` (plus `baseline4_448` as the reference entry). Resolution is not settled: 896 px is worth a per-category choice later, not a global switch.

## Next steps

1. Export `test_private` / `test_private_mixed` maps for `baseline4_448` and `dual16_448` (needs Drive mounted in Colab, or the DGX), validate the format with the official MVTec AD 2 utilities, then submit.
2. Investigate `can` and `wallplugs` against the top leaderboard methods.
3. Optional: run `dual16_896` on seeds 1–2 to settle the resolution question.

## Files

- [`exp019_select.json`](exp019_select.json): all per-category, per-seed metrics and the summary.
- [`run_info.txt`](run_info.txt): commit, GPU, start time, dataset archive size.
- Code: [`jobs/exp019_ad2_leaderboard.py`](../../jobs/exp019_ad2_leaderboard.py), [`jobs/colab_run.sh`](../../jobs/colab_run.sh).
