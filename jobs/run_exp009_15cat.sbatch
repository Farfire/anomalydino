#!/bin/bash
#SBATCH --job-name=exp009-15cat
#SBATCH --partition=prod10
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.out
set -euo pipefail

project=~/anomalydino
run_id="exp009-15cat-${SLURM_JOB_ID}"
work="$HOME/scratch/anomalydino/runs/$run_id"
dest="$project/results/$run_id"
ad1="$HOME/scratch/anomalydino/data/mvtec_anomaly_detection"
mkdir -p "$work" "$dest"

trap 'rsync -a "$work"/ "$dest"/' EXIT

export PYTHONPATH="$project/pilot-deps/sam:${PYTHONPATH:-}"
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

"$PY" -u "$1/exp009_sam_fixed.py" "$ad1" "$work" \
    --categories bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper \
    --sam-checkpoint "$project/model-cache/sam_vit_b_01ec64.pth"

echo "EXP-009 15-CATEGORY RUN FINISHED."
