# EXP-016: VisA reproduction (1–16 shots × 3 seeds) and frozen MVTec extensions

## Objective

1. Reproduce official AnomalyDINO few-shot detection on VisA (448 px, 1/2/4/8/16 shots, 3 seeds) with the authors' code.
2. Transfer our MVTec-tuned extensions to VisA with **frozen settings** (no re-tuning): dual memory, Feature-AE, and WinCLIP fusion.

## Hypotheses

| Hypothesis | Verdict |
|---|---|
| Official AnomalyDINO detection reproduces the paper on VisA | ✅ Exact match at every shot count: 85.6 / 88.3 / 91.2 / 92.5 / 93.8 image AUROC (paper target from `PROJECT_ROADMAP.md`) |
| Our own 16-shot implementation matches the official code | ✅ Supported: 93.4 vs 93.8 image AUROC (our split removes 4 setup defects per category) |
| Dual memory (α = 0.25, 4 defect shots, from EXP-010) transfers to VisA without re-tuning | ✅ Supported: +2.2 pp image AUROC (95.6 vs 93.4), +1.8 pp AU-PRO 5% |
| Feature-AE (no memory bank, EXP-012 recipe) matches k-NN on VisA | ✅ Supported: 94.1 vs 93.4 image AUROC, identical AU-PRO 30% (93.6) |
| WinCLIP fusion improves VisA detection | ⚠️ Only at 1 shot: +1.4 pp image AUROC (tuned); neutral at 4 shots; localization drops (−1.8 to −5.4 pp AU-PRO 5%) |

## Setup

- **Data:** VisA (12 categories), `VisA_pytorch/1cls` split.
- **Part A (official):** `dammsi/AnomalyDINO` at commit `dd35b0f`, `run_anomalydino.py --dataset VisA --shots 1 2 4 8 16 --num_seeds 3 --preprocess agnostic --resolution 448 --faiss_on_cpu`. Detection metrics only (the official script reports image-level AUROC, AP, F1-max).
- **Part B (extensions, frozen):** DINOv2 ViT-S/14, 448 px, 3 seeds. Every variant of a seed is scored on the same held-out split (4 setup defect images per category removed).
  - `knn16`: AnomalyDINO, 16 normal shots (our implementation).
  - `dual_a0.25`: dual memory, 16 normal + 4 defect shots, α = 0.25 (EXP-010 default, defined in [EXP-019](../2026-12-19_ad2-leaderboard-config-select/REPORT.md#setup)).
  - `feature_ae`: Feature-AE 384→128→64→128→384 trained on all `train/good` patches (EXP-012 recipe), no memory bank.
- **Part C (fusion):** EXP-015 script with `--kind visa`: WinCLIP 0-shot + AnomalyDINO 1/4 shots, z-normalized on calib normals, w = 0.5 or tuned on 2 setup defects (formulas in [EXP-015](../2026-12-19_winclip-anomalydino-fusion/REPORT.md#setup)).

## Runs and hardware

| Item | Value |
|---|---|
| Platform | Google Colab Pro, NVIDIA A100-SXM4-40GB, High-RAM (DGX SSH refused this day) |
| Code | GitHub `107e409` + embedded package of commit `6838433`; official AnomalyDINO `dd35b0f` |
| Notebook | Drive `anomalydino_runs/anomalydino_exp015-019_runner_v4_a100.ipynb` (5th and last experiment in the runner) |
| Wall time | 215 min, 2026-12-19 23:07 → 2026-12-20 02:42: official ~113 min, extensions ~57 min (222–316 s per category, Feature-AE training ~26 s per category), fusion ~45 min |
| Outputs | Mac `results/colab_v4/exp016/` (official JSON/CSV/YAML, extensions and fusion JSON); copied here: `official_metrics/`, `exp016_visa_extensions.json`, `exp015_visa.json`, `run_info.txt` |

## Results

### Part A: official AnomalyDINO on VisA (mean over 12 categories, 3 seeds, %)

| Shots | Image AUROC | AP | F1-max | Inference per image (median, ms) |
|---|---|---|---|---|
| 1 | 85.6 ± 1.5 | 86.6 | 83.1 | 78.7 |
| 2 | 88.3 ± 1.7 | 89.2 | 84.8 | 102.5 |
| 4 | 91.2 ± 0.8 | 91.8 | 87.5 | 148.1 |
| 8 | 92.5 ± 0.1 | 92.9 | 88.6 | 207.1 |
| 16 | 93.8 ± 0.0 | 94.3 | 89.9 | 317.4 |

Inference times include the k-NN search on CPU (`--faiss_on_cpu`), so they grow with the bank size; they are not comparable to GPU timings. The image AUROC values match the paper targets listed in `PROJECT_ROADMAP.md` (85.6 / 88.3 / 91.2 / 92.5 / 93.8) to one decimal.

### Part B: frozen extensions on VisA (16 normal shots, mean over 12 categories, 3 seeds, %)

| Variant | Image AUROC | Pixel AUROC | AU-PRO 30% | AU-PRO 5% | SegF1 |
|---|---|---|---|---|---|
| k-NN (our AnomalyDINO) | 93.4 | 98.2 | 93.6 | 77.6 | 47.9 |
| **Dual memory, α = 0.25** | **95.6** | 97.7 | 93.6 | **79.4** | **49.6** |
| Feature-AE (no bank) | 94.1 | **98.4** | 93.6 | 77.5 | 47.1 |

Largest dual-memory gains (image AUROC, k-NN → dual): `macaroni2` 76.3 → 86.1, `macaroni1` 86.8 → 92.2, `pcb1` 94.0 → 97.0.

### Part C: WinCLIP fusion on VisA (mean over 12 categories, 3 seeds, %)

| Shots | Variant | Image AUROC | AU-PRO 30% | AU-PRO 5% |
|---|---|---|---|---|
| 1 | DINO only | 84.7 ± 1.6 | **90.1** | **70.5** |
| 1 | WinCLIP only | 75.3 | 51.1 | 26.2 |
| 1 | Fused, w = 0.5 | 85.9 ± 0.9 | 86.0 | 65.6 |
| 1 | Fused, w tuned | **86.1 ± 1.8** | 88.7 | 69.4 |
| 4 | DINO only | **90.6 ± 0.9** | **92.2** | **74.6** |
| 4 | WinCLIP only | 75.3 | 51.1 | 26.2 |
| 4 | Fused, w = 0.5 | 90.4 ± 1.1 | 87.8 | 69.2 |
| 4 | Fused, w tuned | 90.4 ± 1.2 | 89.2 | 71.0 |

Per category at 1 shot (fused tuned minus DINO only, image AUROC): `candle` +7.4, `macaroni1` +7.3, `cashew` +5.2, `pcb4` +3.7, `pcb1` +3.6, but `pcb2` −12.0.

## Observations

- **Reproduction:** detection rises smoothly with shots and seed variance vanishes by 8 shots. Our own k-NN at 16 shots (93.4) is within 0.4 pp of the official code (93.8), on a slightly smaller test split.
- **Dual memory transfers:** with α and defect-shot count frozen from MVTec, it gives the best image AUROC and AU-PRO 5% on VisA, with the largest gains on the hardest categories (`macaroni1/2`). Pixel AUROC drops slightly (−0.5 pp), as on MVTec.
- **Feature-AE transfers:** a 64-D bottleneck autoencoder with no memory bank matches or beats k-NN on detection and pixel AUROC, after ~26 s of training per category.
- **Fusion:** as on MVTec AD 2, it is a per-category bet. It helps when DINO has only 1 shot and WinCLIP is strong (`candle`, `macaroni1`), and costs localization everywhere (WinCLIP maps are coarse).

## Conclusion

The official AnomalyDINO VisA results reproduce exactly (to one decimal, all 5 shot counts). Both of our MVTec extensions generalize to a new dataset with no re-tuning: dual memory is the best detector (+2.2 pp image AUROC, +1.8 pp AU-PRO 5%), and the Feature-AE matches k-NN without a memory bank. WinCLIP fusion is only worth it at 1 shot.

## Next steps

1. Combine dual memory and Feature-AE (AE score as the normal-side distance) on VisA and MVTec AD 2.

## Files

- [`official_metrics/`](official_metrics/): official per-shot, per-seed `metrics_seed=*.json` and `args.yaml`.
- [`exp016_visa_extensions.json`](exp016_visa_extensions.json): Part B per category and seed.
- [`exp015_visa.json`](exp015_visa.json): Part C per category, shot and seed, with tuned weights.
- [`run_info.txt`](run_info.txt): commit, GPU, start time.
- Code: [`jobs/exp016_visa_extensions.py`](../../jobs/exp016_visa_extensions.py), [`jobs/exp015_fusion.py`](../../jobs/exp015_fusion.py), [`jobs/colab_run.sh`](../../jobs/colab_run.sh).
