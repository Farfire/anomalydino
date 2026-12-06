#!/bin/bash
# Reproduce AnomalyDINO 1-shot on full MVTec AD (3 seeds) at 448 and 672 px, with segmentation metrics (PRO).
# Submit from the DGX: sbatch ~/anomalydino/jobs/mvtec_1shot.sbatch
# Variant without PRO (fits the 15 GB RAM of prod10): sbatch --export=ALL,TAG=clf,EVAL=--no-eval_segm -p prod10 --gres=gpu:nvidia_a100_1g.10gb:1 --cpus-per-task=4 --mem=15G mvtec_1shot.sbatch
#SBATCH --job-name=mvtec-1shot
#SBATCH -p prod40
#SBATCH --gres=gpu:nvidia_a100_3g.40gb:1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
P=~/anomalydino; RUN=${SLURM_JOB_NAME}-${SLURM_JOB_ID}
W=~/scratch/anomalydino/runs/$RUN; DATA=~/scratch/anomalydino/data/mvtec_anomaly_detection
mkdir -p "$W"
# SCRATCH can be wiped: results always go back to HOME, even on failure
trap 'mkdir -p $P/results/$RUN && rsync -a "$W"/ $P/results/$RUN/ && cp ~/anomalydino/jobs/$SLURM_JOB_NAME-$SLURM_JOB_ID.out $P/results/$RUN/ 2>/dev/null || true' EXIT

if [ ! -f "$DATA/screw/readme.txt" ]; then
  mkdir -p "$DATA" && tar -xJf $P/data/archives/mvtec_anomaly_detection.tar.xz -C "$DATA"
fi

source $P/venv/bin/activate
cd $P/AnomalyDINO
TAG=${TAG:-full}; EVAL=${EVAL:---eval_segm}
git rev-parse HEAD > "$W/code_commit.txt"
# nvidia-smi can fail (NVML mismatch after a driver update) while CUDA still works: never let it stop the job
python -c "import torch; print(torch.cuda.get_device_name(0))" > "$W/gpu.txt"
for RES in 448 672; do
  python run_anomalydino.py --dataset MVTec --shots 1 --num_seeds 3 --preprocess agnostic \
    --resolution $RES $EVAL --data_root "$DATA" --tag res${RES}_$TAG
done
# shortcut: results are written inside the code folder by the official script; move them to the run folder
for d in results_MVTec/*/*_res*_$TAG; do mkdir -p "$W/$(dirname $d)" && rsync -a --remove-source-files "$d" "$W/$(dirname $d)/"; done
