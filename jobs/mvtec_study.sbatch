#!/bin/bash
#SBATCH --job-name=mvtec-study
#SBATCH --partition=prod10
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

project=~/anomalydino
run_id="mvtec-study-${SLURM_JOB_ID}"
work="$HOME/scratch/anomalydino/runs/$run_id"
dest="$project/results/$run_id"
dataset="$HOME/scratch/anomalydino/data/mvtec_anomaly_detection"
mkdir -p "$work" "$dest"

trap 'rsync -a --exclude="_tmp_sam" --exclude="cache_maps" "$work"/ "$dest"/' EXIT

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
"$project/venv/bin/python" -u "$1/mvtec_study.py" \
    "$dataset" \
    "$work" \
    --parts 1 2 3 4 \
    --sam-checkpoint "$project/model-cache/sam_vit_b_01ec64.pth"
