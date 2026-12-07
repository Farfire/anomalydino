#!/bin/bash
# AnomalyDINO on MVTec AD 2. Env: LAYOUT=lighting|private, SHOTS="1", SEEDS=3, RES=448, EVAL="--eval_segm", TAG=name
# Submit from the DGX: sbatch --export=ALL,LAYOUT=lighting,SHOTS=1,SEEDS=3,TAG=l1 ~/anomalydino/jobs/ad2_run.sbatch
#SBATCH --job-name=ad2
#SBATCH -p prod40
#SBATCH --gres=gpu:nvidia_a100_3g.40gb:1
#SBATCH --cpus-per-task=16
#SBATCH --time=10:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
P=~/anomalydino; RUN=${SLURM_JOB_NAME}-${TAG}-${SLURM_JOB_ID}
W=~/scratch/anomalydino/runs/$RUN; L=~/scratch/anomalydino/data/ad2_layout
mkdir -p "$W"
trap 'mkdir -p $P/results/$RUN && rsync -a "$W"/ $P/results/$RUN/ && cp $P/jobs/$SLURM_JOB_NAME-$SLURM_JOB_ID.out $P/results/$RUN/ 2>/dev/null || true' EXIT
source $P/venv/bin/activate
cd $P/AnomalyDINO
git rev-parse HEAD > "$W/code_commit.txt"
python -c "import torch; print(torch.cuda.get_device_name(0))" > "$W/gpu.txt"
for S in ${SHOTS:-1}; do
  python run_anomalydino.py --dataset MVTecAD2 --data_root "$L/$LAYOUT" --shots $S --num_seeds ${SEEDS:-3} \
    --preprocess agnostic --resolution ${RES:-448} ${EVAL:---eval_segm} --tag ${TAG}_s$S
done
for d in results_MVTecAD2/*/*_${TAG}_s*; do mkdir -p "$W/$(dirname $d)" && rsync -a --remove-source-files "$d" "$W/$(dirname $d)/"; done
if [ "$LAYOUT" = private ]; then python $P/jobs/ad2_export_submission.py "$W" ~/scratch/anomalydino/data/mvtec_ad_2/mvtec_ad_2 "$W/submission"; fi
