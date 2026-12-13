#!/bin/bash
#SBATCH --job-name=exp009-011
#SBATCH --partition=prod10
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

project=~/anomalydino
run_id="exp009-011-${SLURM_JOB_ID}"
work="$HOME/scratch/anomalydino/runs/$run_id"
dest="$project/results/$run_id"
ad1="$HOME/scratch/anomalydino/data/mvtec_anomaly_detection"
ad2_base="$HOME/scratch/anomalydino/data/mvtec_ad_2"
ad2="$ad2_base/mvtec_ad_2"
mkdir -p "$work/exp009" "$work/exp010" "$work/exp011" "$dest"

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
if [[ ! -d "$ad2/can/test_public" && -d "$ad2_base/can/test_public" ]]; then
    ad2="$ad2_base"
elif [[ ! -d "$ad2/can/test_public" && -f "$project/data/archives/mvtec_ad_2.tar.gz" ]]; then
    mkdir -p "$ad2_base"
    tar -xzf "$project/data/archives/mvtec_ad_2.tar.gz" -C "$ad2_base" \
        --wildcards 'mvtec_ad_2/*/train/good/*' 'mvtec_ad_2/*/test_public/*'
fi

cd "$project/AnomalyDINO"
PY="$project/venv/bin/python"

echo ">>> STAGE 1: EXP-009 (Fixed SAM on 5 categories first)"
"$PY" -u "$1/exp009_sam_fixed.py" "$ad1" "$work/exp009" \
    --categories tile screw leather bottle grid \
    --sam-checkpoint "$project/model-cache/sam_vit_b_01ec64.pth"

echo ">>> STAGE 2: EXP-011 (Clustering, Classification & 2D PCA/t-SNE Maps)"
"$PY" -u "$1/exp011_clustering_and_2d.py" "$ad1" "$work/exp011"

echo ">>> STAGE 3: EXP-010 (Dual-Memory AnomalyDINO on MVTec AD + MVTec AD 2)"
"$PY" -u "$1/exp010_dual_memory.py" "$ad1" "$work/exp010" --mvtec-ad2 "$ad2"

echo "ALL 3 EXPERIMENTS FINISHED."
