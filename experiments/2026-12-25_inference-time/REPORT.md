# EXP-021: time per image of DINOv2 and WinCLIP+ with one code path

**Date:** 2026-12-25. **Status:** complete (5 MVTec AD categories, 40 test images each).

## 1. Objective

Compare the speed of both models at 1, 4 and 16 normal images. Earlier timings used different code for each model: the official AnomalyDINO runner for DINOv2 (EXP-001), our own code for WinCLIP+ (EXP-005).

## 2. Hypotheses

| Hypothesis | Verdict |
|---|---|
| DINOv2 stays faster than WinCLIP+ at 16-shot | **Yes:** 144 against 373 ms per image |
| The 4 defect images cost almost nothing | **Yes:** +2.1 ms at 16-shot |

## 3. Setup

- DINOv2 ViT-S/14 at 448 px, 8 rotations of the references; OpenCLIP ViT-B/16+ at 240 px. Same settings as EXP-020.
- Time from the photo on disk to the image score and anomaly map, one image at a time, 32-bit precision. Memory banks are built beforehand.
- 40 timed images per category after 5 warm-up images. Value: median per category, then mean over the 5 categories. Seed 0 references.

## 4. Runs and hardware

Slurm job 14339, `prod10`, A100 `1g.10gb` (1/7 of the GPU), 4 CPUs, 14 GB, wall time 00:17:03. Code commit `c0c59b9`. Outputs: DGX HOME `~/anomalydino/results/exp021-14339/`, Mac `results/exp021-14339/`. Job 14338 was cancelled after 31 s (one file missing).

## 5. Results

Milliseconds per image:

| Method | 1-shot | 4-shot | 16-shot |
|---|---|---|---|
| WinCLIP, text only | 371 (0-shot) |  |  |
| WinCLIP+ | 372 | 372 | 373 |
| DINOv2 | 115 | 121 | 144 |
| DINOv2 + 4 defect images | 119 | 120 | 146 |
| DINOv2 + WinCLIP+ + 4 defect images | 488 | 491 | 513 |

Per category (ms):

| Category | DINOv2 1-shot | DINOv2 16-shot | DINOv2 16-shot + 4 defects | WinCLIP+ 16-shot |
|---|---|---|---|---|
| bottle | 67 | 110 | 111 | 364 |
| cable | 84 | 127 | 128 | 382 |
| carpet | 82 | 125 | 126 | 380 |
| hazelnut | 181 | 185 | 187 | 380 |
| screw | 159 | 171 | 177 | 360 |

## 6. Observations

- DINOv2 slows down with more references because the memory bank grows. WinCLIP+ does not, since encoding its 366 windows takes nearly all the time.
- Hazelnut and screw are slower with DINOv2, mainly at 1-shot. They are the two categories here that use foreground masking (5 of the 15 categories do), which is the likely cause; it was not timed separately.
- EXP-001 gave 99 ms at 1-shot with the official runner over all 15 categories, so the two values are not directly comparable.

## 7. Conclusion

DINOv2 with 16 normal and 4 defect images is 2.6 times faster than WinCLIP+ and 3.5 times faster than both models together.

## 8. Next steps

- Time the half-precision version, which is faster (EXP-013).

## 9. Files

- [`timing.json`](timing.json); code: [`jobs/exp021_timing.py`](../../jobs/exp021_timing.py), [`jobs/run_exp021.sbatch`](../../jobs/run_exp021.sbatch).
