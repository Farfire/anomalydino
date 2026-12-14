#!/bin/bash
#SBATCH --job-name=exp014-ort-trt
#SBATCH --partition=prod10
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail

project=~/anomalydino
run_id="exp014-ort-trt-${SLURM_JOB_ID}"
work="$HOME/scratch/anomalydino/runs/$run_id"
dest="$project/results/$run_id"
mkdir -p "$work" "$dest"

trap 'rsync -a "$work"/ "$dest"/' EXIT

export HF_HOME="$project/model-cache/huggingface"
export TORCH_HOME="$project/model-cache/torch"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

# Expose pip-installed NVIDIA TensorRT / cuDNN libs to ONNX Runtime & TensorRT if present
NV_LIBS=$(find "$project/venv/lib" -type d \( -name "lib" -o -name "tensorrt_libs" \) 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:-}"

cd "$project/AnomalyDINO"
PY="$project/venv/bin/python"

"$PY" -u "$1/exp014_onnx_tensorrt.py" "$work"
echo "EXP-014 ONNX/TENSORRT FINISHED."
