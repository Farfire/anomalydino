#!/bin/bash
#SBATCH --job-name=exp012-ae
#SBATCH --partition=prod10
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

project=~/anomalydino
run_id="exp012-ae-${SLURM_JOB_ID}"
work="$HOME/scratch/anomalydino/runs/$run_id"
dest="$project/results/$run_id"
ad1="$HOME/scratch/anomalydino/data/mvtec_anomaly_detection"
mkdir -p "$work" "$dest"

trap 'rsync -a "$work"/ "$dest"/' EXIT

export HF_HOME="$project/model-cache/huggingface"
export TORCH_HOME="$project/model-cache/torch"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ ! -d "$ad1/bottle/test/good" || ! -d "$ad1/zipper/ground_truth" ]]; then
    mkdir -p "$ad1"
    tar -xJf "$project/data/archives/mvtec_anomaly_detection.tar.xz" -C "$ad1"
fi

cd "$project/AnomalyDINO"
PY="$project/venv/bin/python"

"$PY" -u "$1/exp012_autoencoders.py" "$ad1" "$work"
echo "EXP-012 AUTOENCODERS FINISHED."
