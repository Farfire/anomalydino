#!/bin/bash
#SBATCH --job-name=mvtec-winclip
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
set -euo pipefail

project=~/anomalydino
results="$project/results/mvtec-winclip-$SLURM_JOB_ID"
dataset=~/scratch/anomalydino/data/mvtec_anomaly_detection
mkdir -p "$results"
exec > >(tee -a "$results/run.log") 2>&1
export PYTHONPATH="$project/pilot-deps/openclip-2.32.0"
export HF_HOME="$project/model-cache/huggingface"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
if [[ ! -d "$dataset/screw/test/good" || ! -d "$dataset/zipper/ground_truth" ]]; then
    mkdir -p "$dataset"
    tar -xJf "$project/data/archives/mvtec_anomaly_detection.tar.xz" -C "$dataset"
fi
cd "$project/AnomalyDINO"
git rev-parse HEAD > "$results/upstream_commit.txt"
"$project/venv/bin/python" -u "$1/ad2_winclip.py" "$dataset" "$results" --commit "$2" --benchmark mvtec-ad
