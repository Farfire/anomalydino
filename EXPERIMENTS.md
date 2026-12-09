# Experiment and findings index

No weekly experiment reports or experiment records were present during the 2026-12-03 review. This index is the root record until weekly reports are established; it links no separate records yet.

## Experiment reports (one dated folder per experiment)

Each finished experiment has a folder `experiments/YYYY-MM-DD_<short-name>/` with a `REPORT.md` (objective, hypotheses, setup, runs and hardware, results, conclusion) plus its small tables and figures. Raw outputs stay git-ignored in `results/<run>/`. The chronological log below keeps the step-by-step details.

| ID | Date | Experiment | Key result | Report |
|---|---|---|---|---|
| EXP-001 | 2026-12-07 | AnomalyDINO 1-shot reproduction on MVTec AD, 448 vs 672 px | Paper reproduced exactly: image AUROC 96.6 / 96.5, PRO 92.7 / 91.7 (672 / 448 px); 448 px is ~2× faster for −1.0 PRO | [REPORT](experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md) |
| EXP-002 | 2026-12-09 | AnomalyDINO on MVTec AD 2: 1-32 reference images, 6 lighting conditions, DINOv3, memory-light PRO | 4 refs: 72.6 ± 2.7 image AUROC, 41.1 AU-PRO 5%; 16 refs not worse than 4 (−0.5 ± 1.7); lighting costs 0-4 points; DINOv3 lower (−4 AUROC, −12 AU-PRO 5%); evaluation RAM 55 GB → 0.4 GB | [REPORT](experiments/2026-12-09_mvtec-ad2-shots-lighting/REPORT.md) |

## Project setup evidence

- 2026-11-28 22:31 +0100 — Commit [`2751226`](https://github.com/Farfire/anomalydino/commit/27512267f9eff1530aee5d093ae2510ad04e5eb1) created the project scaffolding (`.gitignore`, `AGENTS.md`, `CLAUDE.md`). It contains no experiment results.
- The supplied `AnomalyDINO-visual-project-brief-EN.pdf` describes the project as reproducing a published method and then testing a proposed extension with DINOv3, WinCLIP, or lighting changes. Those are proposal items, not evidence that the experiments were run.

## Scheduled weekly report review

- 2026-12-03 21:02 +0100 — Reviewed available records and commits for the current week (2026-11-30–2026-12-06) and previous week (2026-11-23–2026-11-29). No weekly reports, experiment records, or commits were found for either week; the only relevant commit is the project setup commit above. No experiment findings can be added from available evidence.

## Project roadmap review

- 2026-12-04 19:50 +0100 — Inspected the repository tree, current Git history, project rules, experiment index, and all roadmap-relevant sections of `AnomalyDINO-visual-project-brief-EN.pdf` to prepare an ordered learning roadmap. The repository has setup files and the brief only; no implementation, baseline run, or measured experiment is evidenced. The brief proposes reproducing the published MVTec AD method first, then selecting extensions; DINOv3, WinCLIP, lighting robustness, SAM, clustering, and reference-bank compression remain proposals. No experiment was run.

## Question-led project goals

- 2026-12-04 21:17 +0100 — Checked the WACV 2025 AnomalyDINO paper, its supplemental screw-category table, the official implementation README, and the CVPR 2023 WinCLIP paper to turn the brief into a question-led roadmap. The proposed first reproduction targets are the published MVTec-AD 1-shot means: 96.6% image-level AUROC and 92.7% PRO at 672 resolution; the supplemental Screw row is 93.2% image AUROC and 93.4% PRO. These are reported reference values, not project measurements or pass/fail tolerances. The paper reports three runs and warns against using pixel AUROC alone because anomalous pixels are rare. WinCLIP compares image/window features to text prompts; SAM refinement should be judged against the anomaly-map mask baseline. No experiment was run.

## Editable question-led roadmap

- 2026-12-04 21:26 +0100 — Created a private editable ChatGPT Page, [AnomalyDINO Project Questions and Approaches](https://chatgpt.com/space/page_7c6c94f1f7e88191bedee40f5f68aa72), with only the requested “Questions and ways to answer them” section. Reordered it to start with dataset inventory, baseline reproduction and its published targets, then reference-count and lighting studies, method comparisons, localization/SAM, attention maps, and defect classification versus clustering. Moved E-means and K-means under clustering; no reference-bank compression experiment is proposed here. Read the saved Page back and confirmed its title, section order, and final clustering content. No experiment was run.

## Local Markdown roadmap

- 2026-12-04 21:31 +0100 — Created and read back [`PROJECT_ROADMAP.md`](PROJECT_ROADMAP.md) as a local, editable Markdown version for opening in Orca. It contains only the “Questions and ways to answer them” section, in the agreed order, with the dataset audit first and reference-count/lighting questions early. Preserved the reproduction targets and question-led approaches, and placed E-means/K-means under clustering. No experiment was run.

## Reference requirements, inference, and offline deployment roadmap

- 2026-12-05 11:31 +0100 — Updated [`PROJECT_ROADMAP.md`](PROJECT_ROADMAP.md) with official-repository reproduction, normal-reference-count and batched zero-shot questions, controlled lighting tests, per-image/per-object inference benchmarking, and offline small-device evaluation with a possible distilled student. Verified in the paper that standard AnomalyDINO is few-shot and requires normal references for a single query image; its separate batched zero-shot variant instead assumes most patches in a test batch are normal and reports 94.2% MVTec AD image AUROC at 672 resolution. Clarified that basic AnomalyDINO predicts image-level normal/anomalous status and localizes regions, while naming defect types requires a separate classification task. The official code logs per-image inference and reference-bank setup times; no experiments were run.

## Approved roadmap update

- 2026-12-05 11:51 +0100 — Applied Fabian’s explicit approval to write the exact reviewed draft to [`PROJECT_ROADMAP.md`](PROJECT_ROADMAP.md). Read the file back and confirmed the nine sections cover dataset audit, AnomalyDINO reproduction and outputs, few-shot versus batched zero-shot detection, reference counts and lighting, inference timing, localization/SAM, attention maps, defect classification, clustering, and offline deployment/distillation. No experiment was run.

## Approved pipeline explanation

- 2026-12-05 12:15 +0100 — Applied Fabian’s approval to append the reviewed section to [`PROJECT_ROADMAP.md`](PROJECT_ROADMAP.md). It documents the frozen DINOv2 patch-embedding pipeline, optional PCA foreground filtering, the unclustered normal patch memory bank and nearest-neighbor scoring, image-level score and anomaly-map generation, and quantitative evaluation against image labels and pixel masks. It also adds two proposed SAM studies: foreground masking and defect-region refinement. No experiments were run.

## Dataset audit (PROJECT_ROADMAP item 1)

- 2026-12-05 16:58 +0100 — Audited locally available data and official dataset information; no dataset was downloaded, no source file changed, no model run.
  - **Local data:** the project has no dataset (`data/` is absent; it is git-ignored). The only MVTec AD files on the machine are 30 screw **test** PNGs in `~/Documents/Codex/2026-11-20/va-sur-ce-site-chez-et-4/outputs/MVTec AD - Screw photo samples/` (5 per folder: good, manipulated_front, scratch_head, scratch_neck, thread_side, thread_top), extracted on 2026-11-21 from an unofficial Hugging Face mirror (`jiang-cc/MMAD`, `MVTec-AD.zip`). PNG headers: all 1024×1024, 8-bit, single-channel grayscale. No training images, no ground-truth masks, no lighting metadata. Not usable for modeling.
  - **MVTec AD official (CVPR 2019 paper, Table 1, MVTec-hosted PDF):** 15 categories, 3,629 train (defect-free) / 467 test good / 1,258 test defective, 73 defect types, 1,888 annotated regions. Screw: 320 train, 41 test good, 119 test defective, 5 defect groups, 1024 px. Paper: "pixel-precise ground truth labels for each defective image region"; grid, screw, zipper are "single-channel images"; "highly controlled illumination conditions. For some object classes, however, the illumination was altered intentionally" (classes not named, no per-image lighting labels). Licence CC BY-NC-SA 4.0, download via form.
  - **Screw per-defect counts (inferred, not official):** last file indices in the mirror sample imply manipulated_front 24, scratch_head 24, scratch_neck 25, thread_side 23, thread_top 23 (sum 119) and good 41, matching Table 1. To verify on the official download.
  - **MVTec AD 2 (official page + arXiv 2503.21622):** 8 categories, 8,004 images (train 2,528, val 302, TESTpub 1,084, TESTpriv 2,045, TESTpriv,mix 2,045), 2.6–5 MP, RGB except Sheet Metal, Vial, Wall Plugs (grayscale). Masks only for TESTpub; private test ground truth is evaluated only on MVTec's server. "At least four different lighting conditions"; TESTpriv,mix "includes both seen and unseen lighting conditions". CC BY-NC-SA 4.0.
  - **VisA (spot-diff README + arXiv 2207.14315):** 12 categories, 10,821 RGB images (9,621 normal, 1,200 anomalous), pixel masks for anomalous images, 1-class split `split_csv/1cls.csv`, "only slight global differences in lighting". CC BY 4.0, public S3 tarball. README and paper disagree on Pipe fryum anomaly classes (9 vs 6).
  - **Conclusion:** the dataset inventory cannot be completed from local files. Next step: download official MVTec AD into `data/` and run a read-only audit script (counts, mask-to-image pairing, sizes, channels). VisA is the cleaner second dataset (open, masks for all test anomalies); MVTec AD 2 is the lighting-shift dataset, but only TESTpub has local masks.

## Roadmap filename

- 2026-12-05 17:10 +0100 — Renamed the repository-root roadmap to `PROJECT_ROADMAP.md` at Fabian’s request and updated local experiment-index links. Pushed the rename to GitHub; roadmap content is unchanged.

## Defect-type names and download plan

- 2026-12-05 17:16 +0100 — Looked up defect-type names and download routes; nothing downloaded, no model run.
  - **MVTec AD:** the CVPR paper gives only counts per category (73 types). Screw folder names (manipulated_front, scratch_head, scratch_neck, thread_side, thread_top) are confirmed by local files; the other 14 categories' folder names come from knowledge of the official release and match Table 1 counts, but must be confirmed after download. Cable, pill, wood and zipper include a `combined` folder (several defects in one image).
  - **VisA:** per-category defect names are published in `utils/id2class.py` of amazon-science/spot-diff; Pipe fryum has 9 names, supporting the README over the paper (6).
  - **MVTec AD 2:** only free-text defect descriptions (paper Table III), no defect-type folders verified.
  - **Pooling:** AnomalyDINO builds one normal reference bank per category, so detection is evaluated per category and per dataset; pooling only makes sense later for defect classification/clustering/distillation, with care for licences, gray vs RGB, resolutions and label vocabularies.
  - **Download routes:** MVTec AD and MVTec AD 2 through a form on mvtec.com; VisA through a public S3 tar. Recommended order: MVTec AD first (reproduction), VisA after the baseline, MVTec AD 2 for the lighting study.

## How AnomalyDINO handles image sizes (code reading)

- 2026-12-05 17:26 +0100 — Read the official `src/backbones.py`, `src/detection.py` and `src/utils.py` (dammsi/AnomalyDINO, main). Images are loaded as RGB (grayscale is copied to 3 channels), resized with bicubic interpolation so the **smaller edge** equals `smaller_edge_size` (default 448 in `get_model`, aspect ratio kept), ImageNet-normalized, then **top-left cropped** to a multiple of the patch size (14 for DINOv2). MVTec AD images are square, so 448 gives a 32×32 patch grid and 672 a 48×48 grid with no crop; non-square images (e.g. MVTec AD 2, 2448×2048 → 535×448 → 532×448) lose a few right/bottom pixels. The anomaly map is resized back to the original image size with `cv2.resize` (bilinear) and smoothed with a Gaussian (sigma=4 px) only when TIFFs are saved; the image score is the mean of the top 1% patch distances. No experiment was run.

## Roadmap: image-size study added

- 2026-12-05 22:41 +0100 — At Fabian's request, added a to-do to [`PROJECT_ROADMAP.md`](PROJECT_ROADMAP.md) (item 2, "Image resolution and preprocessing"): compare shorter sides of 448 and 672 (and possibly other sizes) on image AUROC, PRO, small defects, latency and memory, check border cropping on rectangular datasets, and keep the smallest size close to the best. 448 may suffice. No experiment was run.

## MVTec AD downloaded, extracted and fully audited

- 2026-12-05 22:51 +0100 — Moved Fabian's official download `mvtec_anomaly_detection.tar.xz` (5,264,982,680 bytes) to `data/archives/` and extracted it to `data/mvtec_ad/` without errors (6,612 PNGs = 5,354 images + 1,258 masks; per-category readme and CC BY-NC-SA 4.0 licence included). Ran the new read-only script [`scripts/audit_mvtec_ad.py`](scripts/audit_mvtec_ad.py); full table in [`reports/mvtec_ad_audit.md`](reports/mvtec_ad_audit.md).
  - **Result: 0 issues.** All 15 categories match the CVPR 2019 Table 1 (3,629 train normal, 467 test good, 1,258 test defective, 73 defect types, side lengths 700–1024 px, all square). Every defective test image has exactly one same-size binary (0/255), non-empty mask; no orphan masks; no `ground_truth/good`; no byte-identical files across or within splits.
  - Grid, screw, zipper are single-channel (`L`); the other 12 are RGB. Screw per-defect counts are now confirmed: manipulated_front 24, scratch_head 24, scratch_neck 25, thread_side 23, thread_top 23. Smallest defect classes: wood/color 8, pill/pill_type 9.
  - Not checked: visual label quality (whether masks are drawn accurately), near-duplicate images.
  - Created the local `.venv` (Python 3.12, NumPy, Pillow) for the audit; added Mac-vs-A100 and DGX connection/storage rules to `AGENTS.md` after read-only checks on the DGX (SSH key login works, Slurm partitions interactive10/prod10/prod40/prod80, MIG layout 7×1g.10gb + 2×3g.40gb + 2×A100 80GB, SCRATCH quota 600G/800G, PyPI and Hugging Face reachable). No model experiment was run.

## DGX folders, SCRATCH rule and VPN control

- 2026-12-05 23:01 +0100 — Created separate DGX folders per project (`~/anomalydino/`, `~/sia_fraud/`, and the same under `~/scratch/`) and moved the SIA `gpu_test.py` into `~/sia_fraud/`; `~/venv` and `~/slurm-prod10.sbatch` were left at the HOME root (moving a venv breaks it). Added the 4 am SCRATCH-wipe rule (quoted from the admins' email) and the folder table to `AGENTS.md`, plus a pointer line in the SIA project's `AGENTS.md` (uncommitted there). Tested Mac control: set the output volume from 25 to 50 with `osascript`; Tunnelblick answers AppleScript (school VPN profile = CONNECTED, credentials stored in the Keychain), so agents can connect the VPN without the UI. Disconnect/reconnect not tested yet because the MVTec AD upload to the DGX was running (~0.8–1.5 MB/s through the VPN).

## A100 skill, private config, MVTec AD 2 download on the DGX

- 2026-12-05 23:18 +0100 — Created the shared skill `hubia-dgx` (`~/.agents/skills/hubia-dgx/`, linked for Claude Code and Cursor; setup check OK) with `dgx-connect.sh`, which turns on the VPN through Tunnelblick's AppleScript interface when the DGX is unreachable and then tests SSH; tested with the VPN already on (exit 0). Moved private connection values (login, hostname, VPN profile) out of this public repo into `~/.ssh/config` (alias `hubia-dgx`) and `~/.config/hubia-dgx/env`; the project `AGENTS.md` now only references the skill. Added global rules (commit finished work, report uncommitted non-ignored files, keep private values out of repos, use `hubia-dgx` for heavy compute). Git-ignored `results/` (large run outputs pulled from the DGX) and `.env`.
  - Started the MVTec AD 2 download directly on the DGX from the official direct link on mvtec.com (`mvtec_ad_2.tar.gz`, 32,739,596,982 bytes, last modified 2026-11-27) into `~/anomalydino/data/archives/`: ~80 MB/s, versus ~1 MB/s for the Mac→DGX upload through the VPN. The official page links Vial and Wallplugs per-category downloads to `sheet_metal.tar.gz` (page error); the whole-dataset archive was used instead.

## Dataset archives on the DGX, VPN drop

- 2026-12-05 23:28 +0100 — The Mac→DGX upload of MVTec AD stalled at 2.83 GB when the VPN tunnel died: the Tunnelblick log shows "Inactivity timeout (--ping-restart), restarting" at 23:20:36 and an automatic reconnect at 23:20:50 with a new VPN address, which killed the rsync session. Stopped the upload and downloaded MVTec AD directly on the DGX from MVTec's direct link instead (~1 min). **SHA-256 matches the Mac copy:** `cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d` (stored in `~/anomalydino/data/archives/mvtec_anomaly_detection.sha256` on the DGX). The MVTec AD 2 download also finished (32,739,596,982 bytes, matching the server size; `gzip -t` OK); MVTec publishes no checksum for it. `dgx-connect.sh` now also restarts a VPN that reports CONNECTED while the DGX is unreachable.

## Results-backup rule and SIA git review launched

- 2026-12-05 23:45 +0100 — Added the DGX → Mac → GitHub results-backup rule to `AGENTS.md` (jobs copy SCRATCH to DGX HOME, the Mac pulls with rsync into git-ignored `results/`, only small metrics/reports are committed and pushed from the Mac, no GitHub credentials on the DGX). The `hubia-dgx` skill now says exactly where the private connection values are read (`~/.ssh/config` alias and `~/.config/hubia-dgx/env`). Launched an Orca worker (Claude Sonnet 5.5, medium) in the SIA project to explain its hidden worktrees and the 27-commits-behind `main`; no result is recorded here.

## Slack alerts set up (webhook pending)

- 2026-12-05 23:52 +0100 — Created the shared `slack-alert` skill (`~/.agents/skills/slack-alert/alert.sh`): posts a ❌ alert to the project's Slack channel (webhooks read from private `~/.config/slack-alerts/env`, one per project, `WEBHOOK_ANOMALYDINO` for this project), exits non-zero so agents fall back to email when Slack is not configured. Verified against a local fake Slack server (channel mapping and JSON escaping correct); not yet tested on real Slack because the webhooks do not exist yet. The `hubia-dgx` skill and the global rules now send Slack alerts (plus email) when an agent is blocked and needs Fabian.
- 2026-12-06 00:06 +0100 — Slack alerts now live: the "Agent alerts" bot (token in private `~/.config/slack-alerts/env`) created `#anomalydino`, `#sia-fraud` and `#agent-alerts`; Fabian is a member of all three. Two rounds of test alerts were accepted by Slack for each channel, and an unknown project slug correctly fell back to `#agent-alerts`.

## MVTec AD overview report

- 2026-12-06 10:33 +0100 — Added [`scripts/dataset_overview.py`](scripts/dataset_overview.py) and its output [`reports/mvtec_ad_overview.md`](reports/mvtec_ad_overview.md) (moved to [`MVTEC_AD_OVERVIEW.md`](MVTEC_AD_OVERVIEW.md) on 2026-12-06) with two figures in `reports/figures/`: per-category and per-defect-type tables, defect area measured in DINOv2 patches at 448 px (1 patch = 1/1024 of the image), a normal/defective example grid with mask outlines, and a defect-size boxplot. Findings (from the masks, no model run): screw has the smallest defects (median 2.9 patches at 448 px), then capsule (4.4) and leather (4.7); defects smaller than one patch occur only in capsule (5%), pill (5%) and leather (1%); grid, toothbrush and wood have several defect regions in at least half of their masks. Installed Matplotlib and SciPy in the local `.venv`.

## AnomalyDINO installed on the DGX, MVTec AD 1-shot benchmark submitted

- 2026-12-06 11:07 +0100 — Moved the overview report to the root as [`MVTEC_AD_OVERVIEW.md`](MVTEC_AD_OVERVIEW.md). Cloned the official AnomalyDINO repo on the DGX at commit `dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0` (2026-11-12, "update README") into `~/anomalydino/AnomalyDINO`, created `~/anomalydino/venv` from its `requirements.txt` (torch 2.15.0, faiss-gpu-cu12 1.14.1, opencv 4.11.0.86); the repo's own test suite passes (84 passed). Verified the targets in the WACV supplement, Table 6 (AnomalyDINO-S, 672 px, default preprocessing, mean ± std over 3 runs): **Screw 1-shot image AUROC 93.2 ± 0.3, PRO 93.4 ± 0.4**; MVTec AD 1-shot mean 96.6 ± 0.4 / 92.7 ± 0.1. Main paper Table 2 gives the 448 px 1-shot mean: 96.5 ± 0.4 AUROC, 91.7 ± 0.1 PRO. Submitted [`jobs/mvtec_1shot.sbatch`](jobs/mvtec_1shot.sbatch) as Slurm job 12967 (`prod10`, A100 1g.10gb slice; the 3g.40gb slices were busy): full MVTec AD, 1-shot, 3 seeds, agnostic preprocessing, 448 and 672 px, with segmentation metrics. Results pending. Added [`scripts/explain_metrics.py`](scripts/explain_metrics.py) (simulated AUROC/PRO illustration figures). The DGX IP is now pinned in the private SSH config because the VPN's DNS fails intermittently.
- 2026-12-06 11:23 +0100 — Job 12967 (`prod10`, 1g.10gb) was **killed out of memory** after 14 min (MaxRSS 15.7 GB, the partition's 15 GB RAM cap) during the segmentation evaluation of seed 0 at 448 px; no metrics were produced. Inference itself finished for all 1,725 test images: **median 126 ms per image (p95 179 ms)** at 448 px on the 1g.10gb slice (1/7 of an A100), memory bank built in ~1.7 s per category. Partial outputs kept in DGX `~/anomalydino/results/mvtec-1shot-12967-oom/`. Resubmitted unchanged as job 12968 on `prod40` (3g.40gb, 60 GB RAM), queued.
- 2026-12-06 13:04 +0100 — Job 12968 (`prod40`) **failed after 1 s** without running anything: "Failed to initialize NVML: Driver/library version mismatch". On the DGX, the loaded NVIDIA kernel module is 580.178.04 while the installed NVML library is 580.196 (driver updated without a reboot), so no new GPU job can start until the admins reboot or reload the driver. Not a problem with our code or job script. Sent one Slack alert to `#anomalydino`. Benchmark still pending.
- 2026-12-06 13:09 +0100 — Correction to the previous entry: the GPUs still work. The DGX's NVIDIA packages were upgraded by the system at 11:37 (dpkg log: `nvidia-driver-580-open 580.196.11`, root-installed, unrelated to our venv), which breaks only NVML/`nvidia-smi`; an `interactive10` test (job 12970) showed `torch.cuda.is_available() = True` and a working matmul. Job 12968 failed because our script ran `nvidia-smi` under `set -e`. Fixed the script (GPU name via PyTorch, per-run tags so jobs don't collide) and submitted job 12971 (`prod40`, full run with PRO, queued for a free slice) and job 12972 (`prod10`, same run without PRO to fit 15 GB RAM, running).

## Mac M1 Pro vs A100 slice: inference speed

- 2026-12-06 13:18 +0100 — Benchmarked DINOv2 ViT-S/14 (AnomalyDINO's backbone) with [`scripts/bench_inference.py`](scripts/bench_inference.py) (screw, 1 reference, 40 test images, batch 1, including image loading and preprocessing) and [`scripts/bench_gpu_throughput.py`](scripts/bench_gpu_throughput.py) (pure forward passes, random 448×448 input). Median ms per image, end to end: Mac MPS 51.2 (448) / 108.1 (672); Mac CPU 90.1 (448); A100 1g.10gb slice 63.9 (448) / 122.8 (672) via `interactive10`; DGX CPU (4 allocated cores) 570.2 (448). Pure model throughput at 448: Mac MPS 36 images/s (batch 32), A100 1g.10gb slice 35 images/s (batch 32). **Conclusion: a 1g.10gb slice (1/7 of an A100) is about as fast as the M1 Pro GPU for this small model**; real speedups need the 3g.40gb or full 80 GB A100. The full MVTec AD test set needs ~1.5 min of model inference at 448 on either; the official runner's time is dominated by preprocessing, evaluation and file writing on the CPU. Full-A100 speed not measured (all 80 GB GPUs busy). Job 12972 finished seed 0 at 448 px in about 4 minutes.

## Result: AnomalyDINO 1-shot image AUROC reproduced exactly (job 12972)

- 2026-12-06 14:16 +0100 — Slurm job **12972** (`prod10`, A100 1g.10gb slice, 65 min wall time, COMPLETED), official AnomalyDINO commit `dd35b0f`, DINOv2 ViT-S/14, agnostic preprocessing, 1-shot, 3 seeds, 448 and 672 px, image-level metrics only (`--no-eval_segm`). Outputs: DGX `~/anomalydino/results/mvtec-1shot-12972/`; metrics and timings pulled to `results/mvtec-1shot-12972/`; summary [`experiments/2026-12-07_mvtec-1shot-reproduction/auroc_per_category.md`](experiments/2026-12-07_mvtec-1shot-reproduction/auroc_per_category.md) (moved there on 2026-12-07) from [`scripts/summarize_mvtec_auroc.py`](scripts/summarize_mvtec_auroc.py).
  - **Mean image AUROC: 96.6 ± 0.4 at 672 px (paper 96.6 ± 0.4) and 96.5 ± 0.4 at 448 px (paper 96.5 ± 0.4).** All 15 per-category means and stds at 672 px match the supplement's Table 6 to 0.1 points. **Screw: 93.2 ± 0.3 at 672 px (paper 93.2 ± 0.3), but 89.2 ± 0.9 at 448 px.**
  - 672 vs 448: screw +4.0, pill +1.4, cable +1.1 (small defects benefit), but toothbrush −2.2, zipper −1.5, wood −0.8; the category mean barely changes (+0.1).
  - Median inference time per test image in the official runner: 99 ms (448) and 231 ms (672) on the 1g.10gb slice. PRO still pending (job 12971 queued on `prod40`).
- 2026-12-06 14:59 +0100 — Backed up the full job 12972 run (11,017 files, 445 MB: plots, anomaly maps, metrics) from DGX HOME to git-ignored `results/mvtec-1shot-12972/`; file counts match on both sides. Five uncapped rsync attempts each died after ~40 MB when the VPN tunnel restarted; with `--bwlimit=400` the copy finished in one attempt. Added the cap to the `hubia-dgx` skill.
- 2026-12-06 18:53 +0100 — PRO job 12971 still queued: since 2026-12-06 14:37 the admins have drained the DGX node for "Maintenance NVIDIA" (all Slurm partitions inactive, `nvidia-smi` still reports the driver/library mismatch). The job starts automatically when maintenance ends; no ETA published.

## 2026-12-07 08:17 — DGX still unavailable after the NVIDIA maintenance
- Job 12971 (PRO run, prod40) is still PENDING (`PartitionInactive`); it has not started.
- All partitions are still inactive. The drain reason changed from "Maintenance NVIDIA - redemarrage prepare 2026-12-06" to "gres/gpu count reported lower than configured (0 < 11)": the node came back, but Slurm sees 0 of its 11 GPU (MIG) slices, so it stays drained. Admin action is needed; the job will start automatically once the GPUs are back.

## 2026-12-07 09:20 — DGX back; PRO job 12971 running
- All Slurm partitions are `up` again (no drain reason). Job 12971 (`prod40`, full MVTec AD 1-shot, 3 seeds, 448 + 672 px, with PRO) started at about 09:06 and was RUNNING for 13:56 at 09:20. Expected wall time ~1.5 h. Results will be copied to DGX `~/anomalydino/results/mvtec-1shot-12971/`.

## 2026-12-07 11:25 — Job 12971: 448 px part finished, PRO matches the paper
- The 448 px part (15 categories x 3 seeds) finished at 11:13 (about 2 h 07 min after the 09:06 start, data staging included); 672 px started at 11:15.
- Mean over 15 categories, mean ± std over 3 seeds (std of per-seed means), read from DGX `~/anomalydino/AnomalyDINO/results_MVTec/dinov2_vits14_448/1-shot_preprocess=agnostic_res448_full/metrics_seed=*.json`: **PRO (seg_AUPRO) 91.7 ± 0.1** (paper Table 2, 448 px: 91.7 ± 0.1), pixel AUROC 96.3 ± 0.1, image AUROC 96.5 ± 0.4 (same as job 12972).
- Screw at 448 px: PRO 90.9 / 90.9 / 90.6 per seed (paper target 93.4 ± 0.4 is at 672 px).
- Results not yet copied to the Mac: the job copies everything to DGX HOME `~/anomalydino/results/mvtec-1shot-12971/` when it ends.

## 2026-12-07 13:20 — Job 12971 done: PRO reproduced exactly at 448 and 672 px
- Slurm job **12971** (`prod40`, A100 MIG 3g.40gb, 16 CPUs), official AnomalyDINO commit `dd35b0f`, DINOv2 ViT-S/14, agnostic preprocessing, 1-shot, 3 seeds, 448 and 672 px, with segmentation metrics. COMPLETED, wall time **4 h 02 min** (09:06 to 13:08; 448 px part ~2 h 07 min including data staging, 672 px ~1 h 53 min). Delayed ~18 h by the DGX outage (NVIDIA driver maintenance, then GPUs undetected until ~09:05).
- Outputs: DGX `~/anomalydino/results/mvtec-1shot-12971/` (441 MB), pulled to `results/mvtec-1shot-12971/` (11,017 files). Summary [`experiments/2026-12-07_mvtec-1shot-reproduction/pro_per_category.md`](experiments/2026-12-07_mvtec-1shot-reproduction/pro_per_category.md) (moved there on 2026-12-07) from [`scripts/summarize_mvtec_pro.py`](scripts/summarize_mvtec_pro.py).
- **PRO (mean of 15 categories, mean ± std over 3 seeds): 92.7 ± 0.1 at 672 px (paper 92.7 ± 0.1), 91.7 ± 0.1 at 448 px (paper 91.7 ± 0.1).** Every per-category 672 px PRO matches supplement Table 6 to 0.1 points, including **screw 93.4 ± 0.4** (paper 93.4 ± 0.4). Image AUROC again 96.6 ± 0.4 (672) and 96.5 ± 0.4 (448), as in job 12972. Pixel AUROC 96.8 ± 0.1 (672), 96.3 ± 0.1 (448).
- 448 vs 672 px for PRO: 672 helps most on zipper (+6.0), screw (+2.6), transistor (+2.9), grid (+1.1) and cable (+1.2); 448 is slightly better on tile (+0.6), toothbrush (+0.3) and bottle (+0.2). Mean gain of 672: +1.0 PRO, at ~1.9x the inference time (median 114 vs 218 ms per image on the 3g.40gb slice).
- Conclusion: the official 1-shot MVTec AD results (detection and localization) are reproduced exactly; the reproduction step of the roadmap is complete.

## 2026-12-07 13:50 — EXP-001 report and experiment-folder structure
- Wrote [`experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md`](experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md): hypotheses H1–H4 (all confirmed), setup, jobs 12971/12972 with hardware and wall times, mean and per-category results, time per image, 448 vs 672 px per category, conclusion. Added the figure `resolution_gain.png` (real data, [`scripts/plot_resolution_gain.py`](scripts/plot_resolution_gain.py)).
- Moved the two per-category tables into that folder (`pro_per_category.md`, `auroc_per_category.md`) and updated their links above; the summary scripts now take an optional output folder.
- New structure: one `experiments/YYYY-MM-DD_<short-name>/` folder per finished experiment, indexed in the "Experiment reports" table at the top of this file; rule added to `AGENTS.md`.

## 2026-12-07 14:10 — Real-data figures explaining image AUROC and PRO
- Pushed `main` to GitHub. Added [`scripts/plot_metric_examples.py`](scripts/plot_metric_examples.py) and two figures from job 12971 (672 px, seed 0): [`reports/figures/auroc_real.png`](reports/figures/auroc_real.png) (score histograms and ROC curves: bottle 100.0%, capsule 93.6% image AUROC) and [`reports/figures/pro_real.png`](reports/figures/pro_real.png) (image, true mask and anomaly map; at a threshold flagging 5% of good pixels, 100% of the carpet cut and screw head scratch is flagged, but only 52% of the transistor "misplaced" region).

## 2026-12-07 14:45 — EXP-001 report: authors' results for 0 to all shots, batched zero-shot explained
- Added section 8 to [`experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md`](experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md): table of the authors' MVTec AD results for 0 (batched zero-shot, main paper Table 4: 94.2 / 93.0 image AUROC at 672 / 448 px), 1, 2, 4, 8, 16 shots (supplement Table 6) and full-shot (supplement Table 5: 99.5 / 95.0 at 672 px), and the README's DINOv3 comparison. Not tested by us yet.
- Explained batched zero-shot after re-reading the paper (Appendix D, footnote 7) and the official code (`run_anomalydino_batched.py`, `calculate_cosine_distances`, commit `dd35b0f`): each patch is scored by the mean of its distances below the 0.1% quantile to all patches of the other test images of the category (~40 to 170 nearest patches at 448 px). Stated limit (our reasoning, untested): a defect repeated on enough images of the batch gets low scores and is missed; added a test of this to the next steps.

## 2026-12-07 15:00 — Decision: no shot-count sweep
- Fabian decided we only test 1-shot and trust the authors' figures for 2/4/8/16-shot, full-shot and batched zero-shot (not rerun). Reason: exact 1-shot match, same script for the other shot counts. Batched zero-shot (separate script) will be run only if an experiment needs it. Recorded in section 8 of the [EXP-001 report](experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md).

## 2026-12-07 16:45 — MVTec AD 2 lighting study launched on the DGX (EXP-002, running)
- MVTec AD 2 is being unpacked into DGX SCRATCH `~/scratch/anomalydino/data/mvtec_ad_2/` (from the HOME archive). Layout checked on `can`: `train/good` 412 `regular`, `validation/good` 46 `regular`; **`test_public` has 6 lighting conditions with masks**: `regular`, `overexposed`, `underexposed`, `shift_1`, `shift_2`, `shift_3` (can: 12 good + 15 bad each); `test_private` 321 `regular`, `test_private_mixed` 321 `mixed` (no labels).
- MVTec's evaluation server (https://benchmark.mvtec.com) is the only way to score the private sets ("Official evaluation of the private part of the test data is only possible via our public evaluation server"); upload format from MVTec's `MVTecAD2_public_code_utils`: float16 TIFF anomaly maps under `anomaly_images/<cat>/{test_private,test_private_mixed}/`.
- Pipeline (`jobs/ad2_pipeline.sh`, started detached on the DGX login node at 16:38): waits for the unpack, builds symlink layouts with [`jobs/ad2_prepare.py`](jobs/ad2_prepare.py) (one object per category x lighting condition), then submits [`jobs/ad2_run.sbatch`](jobs/ad2_run.sbatch) jobs on `prod40`: A = 1-shot, 3 seeds, 448 px; B = 16-shot and all training images, 1 seed, 448 px; C = 1-shot, 3 seeds, 672 px (after A); E = 1-shot 448 px on the private sets with [`jobs/ad2_export_submission.py`](jobs/ad2_export_submission.py) (after B); then a summary job writes DGX `~/anomalydino/results/ad2_summary.md` with [`jobs/ad2_summary.py`](jobs/ad2_summary.py). Controller log: DGX `~/anomalydino/results/ad2_pipeline.log`. Code: official AnomalyDINO `dd35b0f`, custom-dataset mode (rotation augmentation, no PCA masking). Results pending.
- 2026-12-07 16:40 — Unpack finished (exit 0; walnuts `test_private_mixed` has 228 files, matching MVTec's expected count). Layouts built: 47 category x lighting objects (one category has only 5 of the 6 conditions) and 16 private objects. Submitted jobs: A 13162 (1-shot 448), B 13163 (16-shot + all, 448), C 13164 (1-shot 672, after A), E 13165 (private export, after B), S 13166 (summary). A and B queued for a free `prod40` slice.
- 2026-12-07 16:41 — Started [`jobs/ad2_watchdog.sh`](jobs/ad2_watchdog.sh) detached on the DGX login node (a cloud agent cannot reach the DGX, which is only reachable from the school network or VPN). Every 15 min it logs the queue to DGX `~/anomalydino/results/ad2_watchdog.log`, moves a job pending on `prod40` for more than 45 min to a full A100 (`prod80`), and cancels a running job whose log has not changed for more than 60 min so the chain continues. It stops when no ad2 job is left.

### 2026-12-08 10:25 — MVTec AD 2 job A (13162) interim scores, 2 of 3 seeds
- Job 13162 waited 14 h (watchdog moved it to prod80 after 46 min pending), started 2026-12-08 07:00 on a full A100 80 GB. About 77 min per seed (seed 0 done 08:18, seed 1 done 09:34); seed 2 running.
- Interim mean over categories (1-shot, 448 px, agnostic, seeds 0-1), image AUROC / PRO: regular 66.7 / 60.6, overexposed 66.2 / 60.5, underexposed 66.8 / 59.7, shift_1 65.6 / 58.4, shift_2 64.8 / 59.6, shift_3 63.6 / 59.3. Pixel AUROC 87.8-88.7 for all six.
- Caveat: the lighting sets differ by category (fruit_jelly has no shift_2/shift_3; vial also has shift_4), so the shift rows average different categories.
- Suspicious: wallplugs image AUROC 16.7 (seed 0) and can 38-40 (seed 0), below chance; to investigate before the report.
- B (13163, 16 and 1000 shots) pending on prod80 (Resources); C, E, S wait on dependencies. Outputs not yet copied to HOME results (copied at job end).

### 2026-12-08 10:45 — Why AnomalyDINO 1-shot scores low on MVTec AD 2 (findings, job 13162 seeds 0-1)
- **Dataset in use:** MVTec AD 2, `test_public` split (the only split with labels), 8 categories x 6 lighting conditions; reference images from `train/good` (regular lighting). Not MVTec AD.
- **Not a code bug (checked):** wallplugs and can have varied per-image scores (no NaN or constant scores); normal images simply score higher than defective ones. Example, wallplugs regular seed 0: mean score good 0.273 vs bad 0.218; can seed 0: good 0.408 vs bad 0.375. Custom-dataset preprocessing = rotation on, masking off (`src/utils.py` `get_dataset_info`).
- **Finding 1, defects are tiny compared with a patch:** at 448 px the image is downscaled so one DINOv2 patch covers about 32x32 original pixels (can, 2232x1024 image -> 32x69 patch map). Can defect 000 = 0.003% of the image (about 1/15 of one patch); sheet_metal 0.26%, walnuts 0.25%, wallplugs 0.40%, vial 1.07% (vial is the best category, PRO about 90).
- **Finding 2, normal variation is larger than the defect signal with 1 reference:** can shows a different side of its label in each image, so a normal can that shows another side than the single reference scores high (figure: normal 0.504 > defect 0.331). Wallplugs are random piles of many parts. Hypothesis (not yet tested): more reference shots fix part of this.
- **Finding 3, seed variance is large at 1 shot:** the seed picks which training image is the reference. can image AUROC 38.3 (seed 0) vs 51.1 (seed 1); wallplugs 16.7 vs 52.7.
- **Finding 4, lighting barely matters:** at most -3.1 AUROC and -2.2 PRO vs regular (see 10:25 entry).
- **Metric caveat:** our PRO uses a 30% false-positive limit (as for MVTec AD); the MVTec AD 2 benchmark uses AU-PRO up to 5% because defects are small, so our PRO is not directly comparable to published MVTec AD 2 numbers. A secondary source (SuperAD, arXiv 2505.19750) quotes EfficientAD 58.7% and PatchCore 53.8% AU-PRO_0.05 on the private set; not checked against the original paper yet.
- Figure: `reports/figures/ad2_examples.png` (script `scripts/plot_ad2_examples.py`, inputs pulled to git-ignored `data/ad2_samples/`).

### 2026-12-08 10:50 — AD 2 queue replaced; Slack progress reporter
- Decision (Fabian): keep 1-shot with 3 seeds (job 13162, nearly done), then 4-shot and 16-shot with 1 seed on all 8 categories x all lighting conditions. Dropped: 672 px (gained only +0.1 AUROC on MVTec AD), 1000-shot, private-set export (postponed until the best shot count is known).
- Cancelled 13163 (16+1000 shot), 13164 (672 px), 13165 (export), 13166 (old summary). Submitted 13285 (4+16 shot, 1 seed, 448 px, prod80 full A100, tag lshots) and 13286 (summary after 13162 + 13285).
- Timing observation from 13162's log: inference is fast (0.15 s/image, 6.5 images/s); about 90% of the ~77 min per seed goes to evaluation (PRO sorts ~110 M pixel scores per object at full resolution). So more shots barely change run time; fewer categories or lighting conditions would.
- `jobs/ad2_progress_slack.sh`: plain script, launchd on the Mac every 15 min (`~/Library/LaunchAgents/com.fabian.ad2-progress.plist`), posts to Slack #anomalydino: state, % done, ETA, and a stuck warning if no part finished and the log was silent for >15 min. Takes no action; stops itself when no AD 2 job is left. Needs the Mac awake and the DGX reachable.

### 2026-12-08 11:50 — MVTec AD 2 1-shot final (job 13162, 3 seeds) and Slack reporter rewritten
- Job 13162 COMPLETED 2026-12-08 07:00-11:04 (4h03, prod80 full A100, 141 evaluated objects). Outputs: DGX `~/anomalydino/results/ad2-l448-13162/`.
- Final, mean over categories, 3 seeds, image AUROC / PRO: regular 67.7 / 60.8, overexposed 67.3 / 60.7, underexposed 68.0 / 59.9, shift_1 66.7 / 58.8, shift_2 64.8 / 60.0, shift_3 63.3 / 59.6 (shift_4 = vial only: 72.4 / 90.1). Lighting costs at most 4.4 AUROC points (shift_3).
- Job 13285 (4+16 shot) still pending: both full A100s and both 3g.40gb slices are busy with other teams' 1-day jobs; Slurm gives no start estimate. prod10 (1g.10gb) is not an option: its 15 GB RAM cap is below 13162's peak of 55 GB. Lowered 13285's time limit to 4 h (backfill-friendly) and gave it a readable label in its comment.
- Fabian found the Slack messages too technical. `jobs/ad2_progress_slack.sh` now posts plain-language lines: % done and end time for running experiments, a "waiting for a GPU" line at most hourly, each finished experiment's result (AUROC, PRO, worst lighting), a stuck warning, and no bookkeeping jobs.

### 2026-12-08 12:15 — MVTec AD 2 lighting example figure; GPU availability check
- `reports/figures/ad2_lighting_examples.png` (script `scripts/plot_ad2_lighting_examples.py`): 5 categories (can, wallplugs, fabric, walnuts, vial) x 1 normal + 1 defective test_public image under different lighting, with a zoom on the defect and the DINOv2 448 px patch grid. Can defect 002 (shift_2) is smaller than one patch (32x32 px); wallplugs defect is a thin crack across about 2 patches; vial defect spans many patches.
- GPU check 12:10: Slurm exposes 2 full A100 80 GB (prod80), 2 MIG 3g.40gb (prod40), 7 MIG 1g.10gb (prod10). Both 80 GB and both 3g.40gb are taken by other teams' up-to-24 h jobs; 3 of 7 1g.10gb slices free. Partitions enforce the GPU type (prod40 = 3g only, prod80 = 80 GB only) and prod10 caps RAM at 15 GB, below job 13162's 55 GB peak (MaxRSS), so the full 4/16-shot job cannot simply move to a 1g slice.

### 2026-12-08 12:40 — Clean MVTec AD 2 image grid; quick small-GPU test; full 4/16-shot run started
- Fabian could not see the defects under the drawn contours. New `reports/figures/ad2_clean_grid.png` (`scripts/plot_ad2_clean_grid.py`): normal | defective | plain zoom, nothing drawn. The 10 raw images are copied with readable names to git-ignored `data/ad2_samples/clean/`.
- Visual reading: can defect is a few pixels and practically invisible even at full resolution; wallplugs = a small notch on one plug among ~40; fabric = a tiny red speck in the pattern; walnuts = a crack that looks like natural shell texture; vial = large dark blob (easy).
- Job 13285 (4+16 shot, all 47 objects, prod80 full A100) started about 12:35. Also submitted 13313: same shots, normal lighting only (8 objects, layout `ad2_layout/regular`), prod10 1g.10gb, 4 CPU, 15 GB RAM, tag `reg`, to test whether a small slice is enough.

### 2026-12-08 16:00 — MVTec AD 2 4-shot result (job 13285, first half, 1 seed)
- 4-shot finished at about 15:50 (13285 started about 13:07 on a full A100; the 4-shot half took about 2h45 for 47 objects). 16-shot half running, expected end about 18:40.
- 4-shot image AUROC / PRO (mean over categories): regular 75.2 / 62.9 (1-shot: 67.7 / 60.8), overexposed 73.3 / 62.7, underexposed 76.2 / 61.7, shift_1 72.4 / 61.4, shift_2 69.2 / 61.2, shift_3 68.8 / 61.2. More references help image-level detection (+7.5 AUROC under regular light) much more than localisation (+2.1 PRO).
- Per category, regular light, image AUROC: fruit_jelly 91, vial 87, walnuts 84, sheet_metal 83, rice 78, fabric 75, can 57, wallplugs 47 (still at chance).

### 2026-12-08 19:00 — Investigation: VLM object detection (Roboflow RF-ODv2) and AnomalyDINO paper takeaways
- No experiment run. Read Roboflow's RF-ODv2 post (Skalski, 2026-12-03) and "Best VLMs for Object Detection" (2026-11-27): general VLMs get a fixed class list in the prompt and return boxes + labels as text, no task-specific training; scored by mAP@50 against mask-derived boxes. Weak spots reported: small objects (best ~23% mAP on the smallest), recall 56-72% at low effort, 17-60 s per image via API. Prompt, coordinate format and confidence scoring are not published.
- Confirmed the AnomalyDINO GitHub repo (dammsi/AnomalyDINO) holds no PDF; the README links arXiv 2405.14529; the WACV 2025 PDF is on CVF Open Access.
- Paper takeaways relevant here: masking + rotation preprocessing ~+2% AUROC; top-1% mean distance beats max; 448 px best speed/accuracy; ViT-S best on single-object MVTec AD, larger ViTs better on multi-object VisA; fails on semantic/logical anomalies (Cable swap AUROC 50.2%).
- Idea for wallplugs (still at chance, 47 AUROC at 4-shot): object-centric crops (detect or segment each plug, crop, run AnomalyDINO per crop against a bank of normal plug crops). Proposal only, not run.

### 2026-12-08 19:15 — MVTec AD 2 16-shot result (job 13285 complete, 1 seed); small-slice test ran out of memory
- 13285 (prod80, full A100 80 GB) COMPLETED at 17:06, 3h59 total for 4- and 16-shot on all 47 category x lighting objects. Results pulled to `results/ad2-lshots-13285/` (Mac) from `~/anomalydino/results/ad2-lshots-13285/` (DGX HOME). Repo commit at logging time: 4649ff1.
- 16-shot image AUROC / PRO / pixel AUROC (mean over categories): regular 72.5 / 63.7 / 90.2, overexposed 71.0 / 63.3, underexposed 74.0 / 62.3, shift_1 69.9 / 59.7, shift_2 68.8 / 60.7, shift_3 65.9 / 60.8. Mean over all 6 lightings: 70.4 (4-shot: 72.5).
- 16-shot is **not** better than 4-shot on image AUROC (72.5 vs 75.2 under regular light); PRO is flat (63.7 vs 62.9). Per category, regular light: sheet_metal 93 (4-shot 83), vial 93 (87), fruit_jelly 92 (91), rice 86 (78), walnuts 81 (84), fabric 52 (75), can 42 (57), wallplugs 41 (47). Easy, large-defect categories improve with more references; the tiny-defect categories (fabric, can, wallplugs) get worse or stay at chance. Hypothesis (not tested): a larger memory bank also covers patches that look like the tiny defects, so their nearest-neighbour distance shrinks. Single seed, small test sets (fabric 26 images), so per-category swings of 10-20 points are within seed noise.
- Lighting effect stays small at every shot count: worst lighting (shift_3) costs 6-7 AUROC points vs regular.
- Quick test 13313 (prod10 1g.10gb, 15 GB RAM cap, regular lighting only) was OOM-killed after 12 min during evaluation of the 2nd object: the PRO evaluation needs far more than 15 GB RAM (13162 peaked at 55 GB). A 1g.10gb slice is not usable for full evaluation without making the evaluation stream the pixel scores.
- Summary job 13286 FAILED immediately (its script ran under /bin/sh: `source: not found`); not needed, the summary above was computed on the Mac.
- Best setting so far for a server submission: 4-shot.

### 2026-12-09 02:15 — Night run: memory-light PRO, 3 seeds x 6 lightings x 1/4/16 refs, DINOv3 (main queue done)
- **Why the old evaluation needed ~55 GB:** `AnomalyDINO/src/post_eval.py::compute_pro` (from MVTec's reference script) stacks every full-resolution map of an object (~110M pixels on MVTec AD 2), builds two same-size arrays (FP change uint32, PRO change float64), argsorts all pixels at once and keeps sorted copies and cumsums; scikit-learn pixel AUROC/F1 sort another full copy. PRO cannot be computed per image (one threshold is shared across the test set), but it does not need all pixels in memory.
- **New evaluator** `jobs/ad2_eval_stream.py`: two streaming passes (global min/max, then 2^20-bin histograms of false positives, defect pixels and region-overlap weights), curves from cumulative sums. Verified (job 13329/13330, prod10 1g.10gb): synthetic data identical to upstream `compute_pro`; on 13285 4-shot seed 0, vial / can / fabric__shift_3 AU-PRO@0.3, pixel AUROC and pixel F1 match upstream to 1e-7. Peak RAM 0.3-0.45 GB (was ~55 GB), 7-12 s per object. Also reports AU-PRO@0.05 (MVTec AD 2 benchmark limit).
- **Work queue** `jobs/ad2_worker.sbatch`: units = model x shots x seed x object, claimed with atomic mkdir in `~/anomalydino/results/ad2-night/claims/`, done = `done/<unit>.json`, resumable. QOS allows 4 running jobs per user, so 4 workers on prod10 1g.10gb (14 GB RAM, 4 CPU): jobs 13331-13334 (cancelled, first version), 13344-13347 (cancelled: claim race), 13349-13352 (cancelled: faiss GPU OOM), 13353-13356 (current). Bugs fixed during the night: (1) a worker could release a claim before its job id was written, so a unit ran twice and one copy failed (fix: claims younger than 5 min are never released); (2) faiss GPU search intermittently ran out of the 10 GB slice for 16-shot (fix: retry with `--faiss_on_cpu`, exact search, same result; CPU search by default for >= 32 refs). ~45-80 s per unit on a 1g slice (was ~3.5 min per object on a full A100 with the old evaluation).
- **All-image (1000-shot) runs deferred:** memory bank with rotation augmentation of ~400 images exceeds the 14 GB RAM of a small slice (can, fabric killed after building the bank). Needs a big-GPU node (up to 120 GB RAM).
- **Results (DINOv2-S/14 448 px, regular light, mean over 8 categories, mean ± std over 3 seeds):** image AUROC 1-shot 67.7 ± 2.2, 4-shot 72.6 ± 2.7, 16-shot 72.1 ± 1.7, 32-shot 73.6 (1 seed); AU-PRO@0.05 37.6 / 41.1 / 42.6 / 42.8. **16 is not worse than 4:** paired over category x seed, 16 minus 4 = -0.5 ± 1.7 (s.e.) under regular light, and within ±1.4 under every lighting with 7+ categories. The seed-0 gap (75.2 vs 72.5) was seed noise; per category, std over seeds reaches 5-12 points (can, fabric, wallplugs).
- **Lighting (fair comparison, 7 categories that have all six lightings, paired with regular):** 4-shot image AUROC change overexposed -0.6, underexposed +1.1, shift_1 -2.0, shift_2 -2.5, shift_3 -3.8. The unpaired means exaggerated the shift_2/shift_3 drop because fruit_jelly (an easy category) has no shift_2/shift_3 images.
- **DINOv3-S/16 512 px vs DINOv2-S/14 448 px (regular, 3 seeds):** image AUROC 64.2 vs 67.7 (1-shot), 68.0 vs 72.6 (4), 68.3 vs 72.1 (16); AU-PRO@0.05 23.5 vs 37.6, 29.3 vs 41.1, 31.3 vs 42.6. DINOv3 is clearly worse on MVTec AD 2, especially for localization, in line with the upstream README's MVTec AD/VisA comparison.
- Extra units queued at 01:55 to use the free slices: 32-shot seeds 1-2, 2- and 8-shot seeds 0-2, DINOv3 4-shot (3 seeds) and 16-shot (seed 0) on the other lighting conditions.

### 2026-12-09 03:45 — Night queue finished; EXP-002 report written
- Work queue complete at 03:24: 723/723 units (jobs 13353-13356, prod10 4 × 1g.10gb, 00:36-03:24). All 723 JSON files parse; no permanent failure. Results pulled to Mac `results/ad2-night/done/`.
- Extras done: 2/8/32 references (3 seeds, regular light) and DINOv3 4-shot (3 seeds) and 16-shot (seed 0) on all lighting conditions. Image AUROC plateaus after 4 references (2: 70.0, 4: 72.6, 8: 71.3, 16: 72.1, 32: 70.9), AU-PRO 5% keeps rising (39.1 → 42.9). DINOv3 loses less under lighting changes (shift_3: +0.8 vs −3.8 for DINOv2 at 4 refs) but from a lower level.
- Fair lighting figure: bars now use the 7 categories with all six lighting conditions (fruit_jelly lacks shift_2/3).
- All-image setting (1000-shot, regular light, 8 objects) running as job 13362 on prod40 3g.40gb (56 GB RAM, GPU faiss).
- Report: [EXP-002](experiments/2026-12-09_mvtec-ad2-shots-lighting/REPORT.md).

### 2026-12-09 04:25 — All training images (rotation off) and rotation-off control; EXP-002 updated
- Job 13362 (all training images, rotation x8, prod40 3g.40gb, 56 GB RAM) cancelled at 03:40: 35 GB RSS at 36% of the can memory bank, ~100 GB projected. Rerun without rotation augmentation (`--preprocess force_no_mask_no_rotation`, worker `PREPROC` override): job 13363 (prod40 3g.40gb, 03:40-04:00, 8 objects, 1-2.5 min each, GPU faiss). Control: 4 and 16 refs x 3 seeds without rotation, job 13366 (prod40 3g.40gb, 03:55-04:19); 13364/13365 (prod10) were pending and cancelled.
- Results (regular light, image AUROC / AU-PRO 5%): all training images 71.6 / 43.2 (AU-PRO 30% 65.8, best localization); rotation off vs on: 4 refs 71.7 vs 72.6, 16 refs 71.1 vs 72.1 (within seed noise). Detection plateaus from 4 references to all 137-432 images; can (47.2) and wallplugs (38.0) stay below chance even with all images.
- Total: 779 unit results on Mac `results/ad2-night/done/`, all parse. EXP-002 report sections 2, 5, 6.5 and 8 updated.

### 2026-12-09 04:45 — Resolution 672 px on MVTec AD 2 (4 refs, 3 seeds, regular light)
- Job 13367 (prod40 3g.40gb, 04:25-04:42, worker `RES_OVERRIDE=672`, 24 units; 13368/13369 on prod10 stayed pending and were cancelled). 0.54 s per test image (median).
- Mean over 8 categories, 448 → 672 px: image AUROC 72.6 ± 2.7 → 73.4 ± 2.1 (within noise), AU-PRO 30% 62.8 → 64.6, AU-PRO 5% 41.1 → 43.1, pixel AUROC 89.8 → 90.3.
- Per category (image AUROC; AU-PRO 5%): wallplugs 43.3 → 46.4; 10.7 → **24.1**; fabric 61.0 → 56.0; 19.1 → **30.7**; rice **78.7 → 89.5**; 57.5 → 54.1; vial 86.7 → 92.0; 72.6 → 74.8; walnuts 81.8 → 82.2; 59.3 → 64.6; sheet_metal **88.3 → 77.8**; 50.6 → 43.0; can 49.4 → 52.2; 12.7 → 5.7; fruit_jelly 91.6 → 90.7; 46.3 → 47.5. Higher resolution mainly helps **localization of small defects** (wallplugs, fabric), not detection on average. Started 896 px (job 13370) to test the trend.

### 2026-12-09 05:30 — Resolution 896 px (4 refs, 3 seeds, regular light)
- Job 13370 (prod40 3g.40gb, 04:43-05:25, 24 units), 1.03 s per test image (median).
- 448 / 672 / 896 px, mean over 8 categories: image AUROC 72.6 / 73.4 / 70.7 (flat within noise); **AU-PRO 5% 41.1 / 43.1 / 46.7**; AU-PRO 30% 62.8 / 64.6 / 68.8; pixel AUROC 89.8 / 90.3 / 90.6. Localization improves steadily with resolution, detection does not.
- Per category, image AUROC / AU-PRO 5% at 448 → 896: fabric 61.0 / 19.1 → 48.7 / **45.6**; wallplugs 43.3 / 10.7 → 51.1 / **29.0**; walnuts 81.8 / 59.3 → 84.2 / 68.7; vial 86.7 / 72.6 → 95.1 / 73.4; sheet_metal 88.3 / 50.6 → 72.8 / 47.1; can 49.4 / 12.7 → 48.3 / 6.5. Started 1120 px (job 13372) to see where the localization gain stops.

### 2026-12-09 06:51 — Resolution 1120 px; EXP-002 resolution section
- Job 13372 (prod40 3g.40gb, 05:26-06:50, 24 units, 2.21 s per test image). 448 / 672 / 896 / 1120 px (4 refs, 3 seeds, regular light): image AUROC 72.6 / 73.4 / 70.7 / 71.2; AU-PRO 5% 41.1 / 43.1 / 46.7 / **47.6**; AU-PRO 30% 62.8 / 64.6 / 68.8 / 70.3.
- Localization gain saturates around 896-1120 px (fabric keeps improving: AU-PRO 5% 19.1 → 57.5; wallplugs peaks at 896 px: 29.0). Detection unchanged. Added as EXP-002 section 6.6 with tables in `tables.md`.
- Night total: 851 unit results (Mac `results/ad2-night/done/`). No GPU job of ours left after 13372.

### 2026-12-09 06:52 — Image score rule, post-hoc on saved patch maps
- `jobs/ad2_image_score.py`, job 13374 (prod40 3g.40gb, 51 s): 616 night units, the default rule (mean of top 1% patch distances) reproduces the stored image AUROC in 616/616.
- Normal light, mean image AUROC, top 1% → top 0.1% / max: 4 refs 448 px 71.3 → 73.5 / 73.2; 672 px 73.4 → **76.8** / 75.5; 896 px 70.7 → 74.1 / 75.0; 1120 px 71.2 → 74.1 / 74.3; 32 refs 70.9 → 73.8 / 73.6. top 5% is worse everywhere (−2 to −4). Interpretation: tiny defects cover far fewer than 1% of patches, especially at high resolution.
- Caveat: chosen after seeing test results (no validation split), so optimistic; needs confirmation on held-out data. Added as EXP-002 section 6.7; raw output `results/ad2-night/image_score_rules.json`.

### 2026-12-09 06:53 — Image score rule checked on MVTec AD (held-out)
- On the saved EXP-001 patch maps (job 12971, 1-shot, 15 categories, 3 seeds; computed on the Mac in 8 s, rank-based AUROC): top 1% = 96.5 ± 0.4 (448 px) / 96.6 ± 0.4 (672 px), reproducing the paper; **top 0.1% = 95.0 ± 0.5 / 95.2 ± 0.3; max = 95.0 ± 0.5 / 94.6 ± 0.2.**
- Conclusion: the smaller top fraction that gains +1.3 to +3.4 on MVTec AD 2 loses ~1.5 on MVTec AD. It is dataset-dependent (defect size relative to the image), not a general fix; select it on a validation split. EXP-002 section 6.7 updated.

### 2026-12-09 07:45 — 896 px with 16 refs: stopped (too slow on a 3g.40gb slice)
- Job 13375 (prod40 3g.40gb, 06:55-07:43): 16 refs x 8 rotations at 896 px makes a memory bank too large for GPU faiss on the 40 GB slice (faiss `allocMemory` failure on sheet_metal); the CPU fallback needed ~335 s per test image (~1.5 h per object), so the run could not finish before morning. Cancelled after 4 of 24 units (seed 0: can, fabric, fruit_jelly, rice); partial results are not reported. Feasible later on a full A100 80 GB, or without rotation augmentation (which changed image AUROC by only ~1 point, EXP-002 section 6.5).
- No GPU job of ours left on the DGX.
