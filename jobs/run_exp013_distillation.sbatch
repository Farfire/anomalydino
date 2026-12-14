#!/bin/bash
#SBATCH --job-name=exp013-distill
#SBATCH --partition=prod10
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

project=~/anomalydino
run_id="exp013-distill-${SLURM_JOB_ID}"
work="$HOME/scratch/anomalydino/runs/$run_id"
dest="$project/results/$run_id"
ad1="$HOME/scratch/anomalydino/data/mvtec_anomaly_detection"
ad2_base="$HOME/scratch/anomalydino/data/mvtec_ad_2"
ad2="$ad2_base/mvtec_ad_2"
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
if [[ ! -d "$ad2/can/test_public" && -d "$ad2_base/can/test_public" ]]; then
    ad2="$ad2_base"
elif [[ ! -d "$ad2/can/test_public" && -f "$project/data/archives/mvtec_ad_2.tar.gz" ]]; then
    mkdir -p "$ad2_base"
    tar -xzf "$project/data/archives/mvtec_ad_2.tar.gz" -C "$ad2_base" \
        --wildcards 'mvtec_ad_2/*/train/good/*' 'mvtec_ad_2/*/test_public/*'
fi

cd "$project/AnomalyDINO"
PY="$project/venv/bin/python"

"$PY" -u "$1/exp013_distillation_edge.py" "$ad1" "$work" --mvtec-ad2 "$ad2"
echo "EXP-013 DISTILLATION FINISHED."
