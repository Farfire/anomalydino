#!/bin/bash
#SBATCH --job-name=exp021
#SBATCH -p prod10
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:40:00
#SBATCH --output=%x-%j.out
# Usage: sbatch run_exp021.sbatch <jobs_dir> <cat1,cat2,...>
set -euo pipefail
project=~/anomalydino
work="$project/results/exp021-$SLURM_JOB_ID"; root="$HOME/scratch/anomalydino/data/exp021-$SLURM_JOB_ID"
mkdir -p "$work" "$root"
trap 'cp "$1/COMMIT" "$work"/; chmod -R u+w "$root"; rm -rf "$root"' EXIT
export PYTHONPATH="$project/pilot-deps/openclip-2.32.0" HF_HOME="$project/model-cache/huggingface" \
  TORCH_HOME="$project/model-cache/torch" OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" AD_CATEGORIES="$2"
IFS=, read -ra cats <<< "$2"
tar -xJf "$project/data/archives/mvtec_anomaly_detection.tar.xz" -C "$root" "${cats[@]}"
nvidia-smi -L; cd "$1"
"$project/venv/bin/python" -u exp021_timing.py "$root" "$work" 2>&1 | tee "$work/run.log"
