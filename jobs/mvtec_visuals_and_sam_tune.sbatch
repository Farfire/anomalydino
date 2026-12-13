#!/bin/bash
#SBATCH --job-name=mvtec-vis-sam
#SBATCH --partition=prod10
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.out
set -euo pipefail

project=~/anomalydino
run_id="mvtec-vis-sam-${SLURM_JOB_ID}"
work="$HOME/scratch/anomalydino/runs/$run_id"
dest="$project/results/$run_id"
dataset="$HOME/scratch/anomalydino/data/mvtec_anomaly_detection"
mkdir -p "$work" "$dest"

trap 'rsync -a "$work"/ "$dest"/' EXIT

export PYTHONPATH="$project/pilot-deps/openclip-2.32.0:$project/pilot-deps/sam:${PYTHONPATH:-}"
export HF_HOME="$project/model-cache/huggingface"
export TORCH_HOME="$project/model-cache/torch"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ ! -d "$dataset/bottle/test/good" || ! -d "$dataset/zipper/ground_truth" ]]; then
    mkdir -p "$dataset"
    tar -xJf "$project/data/archives/mvtec_anomaly_detection.tar.xz" -C "$dataset"
fi

cd "$project/AnomalyDINO"
"$project/venv/bin/python" -u "$1/mvtec_visuals_and_sam_tune.py" \
    "$dataset" \
    "$work" \
    --sam-checkpoint "$project/model-cache/sam_vit_b_01ec64.pth" \
    "${@:2}"
