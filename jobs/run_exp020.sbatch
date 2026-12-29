#!/bin/bash
#SBATCH --job-name=exp020
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# Usage: sbatch -p <partition> run_exp020.sbatch <jobs_dir> <mvtec|ad2> <cat1,cat2,...>
set -euo pipefail
project=~/anomalydino
run_id="exp020-${2}-${SLURM_JOB_ID}"
work="$HOME/scratch/anomalydino/runs/$run_id"; dest="$project/results/$run_id"
data="$HOME/scratch/anomalydino/data"
mkdir -p "$work" "$dest" "$data"
trap 'cp "$1/COMMIT" "$work"/; rsync -a "$work"/ "$dest"/' EXIT
export PYTHONPATH="$project/pilot-deps/openclip-2.32.0" HF_HOME="$project/model-cache/huggingface" \
  TORCH_HOME="$project/model-cache/torch" OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" AD_CATEGORIES="$3"
# Unpack only this job's categories into its own folder, so parallel jobs never share a half-unpacked tree
root="$data/exp020-$SLURM_JOB_ID"; mkdir -p "$root"
IFS=, read -ra cats <<< "$3"
if [[ $2 == mvtec ]]; then
  tar -xJf "$project/data/archives/mvtec_anomaly_detection.tar.xz" -C "$root" "${cats[@]}"
else
  pats=(); for c in "${cats[@]}"; do pats+=("mvtec_ad_2/$c/train/good/*" "mvtec_ad_2/$c/validation/good/*" "mvtec_ad_2/$c/test_public/*"); done
  tar -xzf "$project/data/archives/mvtec_ad_2.tar.gz" -C "$root" --wildcards "${pats[@]}"
  root="$root/mvtec_ad_2"
fi
echo "unpacked in ${SECONDS}s"; nvidia-smi -L
cd "$1"
(while sleep 60; do rsync -a "$work"/ "$dest"/; done) & sync=$!
"$project/venv/bin/python" -u exp020_clip_dual_fusion.py "$root" "$work" --kind "$2" 2>&1 | tee "$work/run.log"
kill $sync
rm -rf "$data/exp020-$SLURM_JOB_ID"
echo "EXP-020 $2 $3 finished in ${SECONDS}s"
