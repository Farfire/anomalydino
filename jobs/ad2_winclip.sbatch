#!/bin/bash
#SBATCH --job-name=ad2-winclip
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:40:00
set -euo pipefail

project=~/anomalydino
results="$project/results/ad2-winclip-$SLURM_JOB_ID"
dataset=~/scratch/anomalydino/data/mvtec_ad_2/mvtec_ad_2
mkdir -p "$results"
exec > >(tee -a "$results/run.log") 2>&1
export PYTHONPATH="$project/pilot-deps/openclip-2.32.0"
export HF_HOME="$project/model-cache/huggingface"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
if [[ ! -d "$dataset/can/test_public" || ! -d "$dataset/walnuts/test_public" ]]; then
    dataset=~/scratch/anomalydino/data/winclip
    mkdir -p "$dataset"
    tar -xzf "$project/data/archives/mvtec_ad_2.tar.gz" -C "$dataset" \
        --wildcards 'mvtec_ad_2/can/test_public/*' 'mvtec_ad_2/walnuts/test_public/*'
    dataset="$dataset/mvtec_ad_2"
fi
cd "$project/AnomalyDINO"
"$project/venv/bin/python" "$1/ad2_winclip.py" "$dataset" "$results" --commit "$2"
