# Deep Learning AnomalyDINO Project rules

Project-only rules and facts go here. Global rules: ~/.agents/AGENTS.md.

## Working as a teammate (anyone other than Fabian)
Two people work in this repo: Fabian (owner, GitHub `Farfire`) and Timothée. If you are not running on Fabian's Mac, these points win over anything else in this file:
- `~/.agents/AGENTS.md` and the skills named here (such as `hubia-dgx`) exist only on Fabian's Mac. If they are missing, continue without them: this file is enough.
- **Identity:** commit and push with your own Git name, email and GitHub account, never Fabian's. Pushing needs write access: if it is refused, ask Fabian to add you as a collaborator.
- **Branches only, never `main`:** GitHub blocks direct pushes to `main`. Run `git pull` on `main`, create a branch (`git switch -c timothee/<short-topic>`), commit and push it, then open a pull request (`gh pr create --base main`). Fabian approves it before it is merged. Wherever this file says "commit and push", this is what it means for you.
- **Compute:** the DGX account, VPN and `ssh hubia-dgx` are Fabian's. Run heavy work on your own GPU access (for example Google Colab) and record the hardware used instead of the Slurm details.
- **Data:** `data/`, `results/` and `.venv/` are not in Git. Download MVTec AD from the official MVTec site, extract it to `data/mvtec_ad/`, then run the integrity check in "Data" below. MVTec AD 2 and VisA also come from their official sites. Ask Fabian for raw outputs of past runs.
- **Language:** everything in the repo is in English.

## Sharing the repo (everyone)
- Fabian (and agents on that Mac) may push to `main`; everyone else goes through a pull request. Run `git pull --rebase` on `main` before starting, and bring your branch up to date with `main` before opening or merging a pull request. Never force-push `main`, and never rewrite or delete the other person's log entries: if both added a row, keep both.
- Take the next free `EXP-NNN` in the "Experiment reports" table of `HISTORY.md` after pulling. If the other person pushed the same number first, renumber yours before pushing.
- This repo is public: never commit passwords, tokens, private hostnames or dataset images in bulk.

## Startup reading, `HISTORY.md`, and `reports/`
- At the start of any task (small or big), read `AGENTS.md`, `PROJECT.md` / `PROJECT_ROADMAP.md`, and `HISTORY.md` first.
- `HISTORY.md` is the only log: never create a second one (such as `EXPERIMENTS.md`), and never delete or overwrite its entries. Publish a concise report in `reports/YYYY-MM-DD_<short-slug>.md` (or `experiments/YYYY-MM-DD_<short-name>/REPORT.md` for experiments; update the existing report on same-task follow-ups, create a new file for a different task), update the entry when it is the same task or a follow-up, otherwise append one dated entry (`YYYY-MM-DD HH:MM`, ≤5-line recap, link to report) to `HISTORY.md` in the format that file already uses, and always commit and push to GitHub.

## Reference material
- `AnomalyDINO-visual-project-brief-EN.pdf` is the visual project brief supplied by Fabian; consult it for project framing and distinguish planned extensions from completed results.

## Experiment records
- After every experiment, run, benchmark or investigation, append a timestamped (`YYYY-MM-DD HH:MM`) recap to `HISTORY.md`.
- Project addition: for runs on the DGX, also record the Slurm job ID, partition/GPU slice, code commit, and where outputs were copied in HOME.
- **One dated folder per finished experiment:** `experiments/YYYY-MM-DD_<short-name>/REPORT.md` with, in order: objective, hypotheses (with verdicts), setup, runs and hardware (job IDs, wall time, GPU slice, CPU/RAM), results (tables, time per image), observations, conclusion, next steps, files. Put **all report tables, metrics JSONs, and visual figures/images** (charts, comparison panels, attention maps, SAM overlays) inside that same `experiments/YYYY-MM-DD_<short-name>/` folder, embed them in `REPORT.md`, and commit and push them to GitHub so teammates and future agents can inspect every visual directly. Only bulky raw arrays/caches (`.npy`, `.npz`, `.tiff`, checkpoints) stay git-ignored in `results/<run>/`. Then add one row (ID `EXP-NNN`, date, key result, link) to the "Experiment reports" table at the top of `HISTORY.md`. Template: `experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md`.

## Data
- MVTec AD (official, CC BY-NC-SA 4.0, non-commercial) is extracted at `data/mvtec_ad/` (read-only files); the original archive is `data/archives/mvtec_anomaly_detection.tar.xz`. `data/` is git-ignored: never commit data.
- Re-check integrity with `.venv/bin/python scripts/audit_mvtec_ad.py data/mvtec_ad reports/mvtec_ad_audit.md` (expects 0 issues).
- Do not modify original images or masks; preprocessing variants are separate experiments.

## Visual inspection rules
- Whenever showing an image of a defect (in reports, panels, or chat figures), **always show the raw, unannotated photo first** (no contour, mask, heatmap, or label drawn on top) so the defect itself is visible before any overlay.
- Use one consistent colormap (with a visible colorbar legend) across heatmaps compared in the same figure.

## Modeling and calibration rules
- Per-category calibration thresholds, SAM parameters, and area caps are explicitly allowed (matching a real production inspection line tuned per product type using a small setup split of normal and defective images). Always evaluate on strictly held-out test images and report the exact setup vs held-out split.

## Compute: always use the A100 for heavy work
- **Any heavy work that runs drastically faster on the A100 must run there**, not on Fabian's MacBook Pro M1 Pro (16 GB, no CUDA): full MVTec AD runs, multi-seed reproductions, reference-count and resolution sweeps, GPU timing benchmarks, training, distillation, large downloads. The Mac is for code, reading results and checks that finish in a few minutes.
- **Follow the `hubia-dgx` skill** for everything DGX: turning on the VPN by command (you always have access; never ask Fabian to click), SSH (`ssh hubia-dgx`), Slurm jobs, storage, backups, and alerting Fabian on his iPhone with the `blocked-alert` skill if access fails (never by email).
- Private connection values (login, hostname, VPN profile) live only in `~/.ssh/config` and `~/.config/hubia-dgx/env` on the Mac. Never write them into this public repo.

### This project on the DGX
- Folders: HOME `~/anomalydino/` (code, `venv/`, `data/archives/`, `results/`), SCRATCH `~/scratch/anomalydino/` (unpacked data, live runs). Never touch `~/sia_fraud/` or the SIA legacy files at the HOME root (`~/venv`, `~/slurm-prod10.sbatch`).
- Dataset archives on DGX HOME: `~/anomalydino/data/archives/mvtec_anomaly_detection.tar.xz` (MVTec AD) and `mvtec_ad_2.tar.gz` (MVTec AD 2, downloaded on the DGX).
- **Results backup (DGX → Mac → GitHub):**
  1. Every job copies its outputs from SCRATCH to DGX HOME `~/anomalydino/results/<run>/` (HOME is persistent but not backed up).
  2. After each job, the agent **pulls** the run to the Mac: `rsync -a hubia-dgx:anomalydino/results/<run>/ results/<run>/` (`results/` is git-ignored). The DGX cannot reach the Mac, so the Mac always pulls.
  3. All report figures, visual panels, metrics JSON/CSV files, and summary tables go into their dated experiment folder `experiments/YYYY-MM-DD_<short-name>/` (or `reports/` for dataset-wide audits) and are committed and pushed to GitHub **from the Mac** so every chart and visual result is shareable directly inside its `REPORT.md`. Large raw outputs (`.npy`/`.npz` anomaly maps, embeddings, checkpoints) stay on the Mac and DGX HOME only (`results/` is git-ignored).
  4. Never put GitHub credentials on the DGX (the account is shared with another project) and never push from it.
- **⚠️ SCRATCH is wiped at 4 am** for the whole account when the last Slurm job ended more than 4 days ago and none is pending or running (see the skill). Never leave work only in SCRATCH: every job copies results to `~/anomalydino/results/<run>/`, then agents pull them to `results/` on the Mac, commit small metrics/reports to GitHub, and log the run in `HISTORY.md` (job ID, partition, commit, paths).
