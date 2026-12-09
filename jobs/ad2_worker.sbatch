#!/bin/bash
# Work-queue worker for MVTec AD 2 experiments. Any number of workers (small 1g.10gb slices, or big GPUs whenever
# they free up) pull units from the same queue file, so nothing runs twice and an interrupted night resumes where it
# stopped: a unit is done when $OUT/done/<unit>.json exists; a claim whose job is gone is released.
# Unit line: kind|model|shots|seed|object   kind = run (inference + streaming eval) | eval (streaming eval of an
# existing run dir, given in the 6th field). Order of the file = priority.
# RES_OVERRIDE=<px> overrides the resolution (unit names get _r<px>).
# PREPROC=<AnomalyDINO --preprocess option> overrides 'agnostic' (unit names get a suffix).
# Submit from the DGX: sbatch -p prod10 --gres=gpu:nvidia_a100_1g.10gb:1 --mem=14G ~/anomalydino/jobs/ad2_worker.sbatch
#SBATCH --job-name=ad2w
#SBATCH --cpus-per-task=4
#SBATCH --time=10:00:00
#SBATCH --output=%x-%j.out
set -uo pipefail
P=~/anomalydino; OUT=$P/results/ad2-night; Q=${QUEUE:-$OUT/queue.txt}
D=~/scratch/anomalydino/data/ad2_layout/lighting
mkdir -p $OUT/done $OUT/claims $OUT/runs $OUT/logs
source $P/venv/bin/activate
T_END=$(( $(date +%s) + $(squeue -h -j $SLURM_JOB_ID -o %L | awk -F'[-:]' '{if(NF==4)print ($1*86400+$2*3600+$3*60+$4); else if(NF==3)print ($1*3600+$2*60+$3); else print ($1*60+$2)}') ))
echo "worker $SLURM_JOB_ID on $(hostname) $(python -c 'import torch;print(torch.cuda.get_device_name(0))')"

release_stale() {  # claims of jobs that are no longer running and never finished
  local live; live=" $(squeue -h -u $USER -n ad2w -t R -o %i | tr '\n' ' ') "
  for c in $OUT/claims/*; do
    [ -e "$c" ] || continue; u=$(basename $c); [[ "$u" == *.failed-* ]] && continue
    [ -f $OUT/done/$u.json ] && continue
    [ $(( $(date +%s) - $(stat -c %Y $c) )) -lt 300 ] && continue  # just claimed: its job id may not be written yet
    [[ "$live" == *" $(cat $c/job 2>/dev/null) "* ]] || rm -rf "$c"
  done
}

run_unit() {  # $1 kind $2 model $3 shots $4 seed $5 object $6 src ; $u unit name
  local W=~/scratch/anomalydino/units/$u; rm -rf $W; mkdir -p $W/data
  if [ "$1" = run ]; then
    ln -s $D/$5 $W/data/$5
    local RES=448; [[ $2 == dinov3* ]] && RES=512  # same 32 patches per short side (448/14 = 512/16)
    [ -n "${RES_OVERRIDE:-}" ] && RES=$RES_OVERRIDE
    # faiss on GPU runs out of the 10 GB slice for big memory banks: CPU search for >= 32 refs, and as a fallback
    local args="--dataset MVTecAD2 --data_root $W/data --model_name $2 --shots $3 --just_seed $4 --preprocess ${PREPROC:-agnostic}
       --resolution $RES --eval_clf --no-eval_segm --no-save_examples --warmup_iters 0 --tag u"
    local cpu=""; [ "$3" -ge ${CPU_FAISS_MIN:-32} ] && cpu=--faiss_on_cpu  # set CPU_FAISS_MIN high on big GPUs
    if ! (cd $W && python $P/AnomalyDINO/run_anomalydino.py $args $cpu); then
      [ -n "$cpu" ] && return 1
      echo "GPU faiss failed, retrying with --faiss_on_cpu"; rm -rf $W/results_MVTecAD2
      (cd $W && python $P/AnomalyDINO/run_anomalydino.py $args --faiss_on_cpu) || return 1
    fi
    R=$(ls -d $W/results_MVTecAD2/*/*-shot*_u | head -1)
  else
    R=$6
  fi
  (cd $P/AnomalyDINO && python $P/jobs/ad2_eval_stream.py $D "$R/anomaly_maps/seed=$4" $5 $W/seg.json) || return 1
  python - "$R" "$4" "$5" "$W/seg.json" "$OUT/done/$u.json" "$1" "$2" "$3" <<'PY' || return 1
import csv, json, sys
R, seed, obj, seg, out, kind, model, shots = sys.argv[1:9]
m = json.load(open(f"{R}/metrics_seed={seed}.json"))[obj]
r = {k: v for k, v in m.items() if k.startswith("classification")}
r.update(json.load(open(seg)))
t = [float(x["Inference_Time"]) for x in csv.DictReader(open(f"{R}/measurements_seed={seed}.csv")) if x["Object"] == obj]
r.update(preprocess=__import__('os').environ.get('PREPROC', 'agnostic'), resolution=int(__import__('os').environ.get('RES_OVERRIDE') or (512 if model.startswith('dinov3') else 448)), kind=kind, model=model, shots=int(shots), seed=int(seed), object=obj, sec_per_image=sum(t) / len(t),
         source=R)
json.dump(r, open(out, "w"), indent=1)
PY
  if [ "$1" = run ]; then rsync -a --exclude '*.tiff' $R/ $OUT/runs/$u/; fi  # done json 'source' points to the scratch copy; the kept copy is runs/<unit>
  rm -rf $W
}

while true; do
  [ $(( T_END - $(date +%s) )) -lt 1500 ] && { echo "less than 25 min left, stopping"; break; }
  release_stale; picked=""
  while IFS='|' read kind model shots seed obj src; do
    [ -z "$kind" ] && continue
    u=${kind}_${model}_s${shots}_seed${seed}_${obj}; [ "${PREPROC:-agnostic}" != agnostic ] && u=${u}_$PREPROC; [ -n "${RES_OVERRIDE:-}" ] && u=${u}_r$RES_OVERRIDE
    [ -f $OUT/done/$u.json ] && continue
    nf=$(grep -cx "$u" $OUT/failed.txt 2>/dev/null); [ "${nf:-0}" -ge 2 ] && continue  # failed twice: give up on it
    mkdir $OUT/claims/$u 2>/dev/null || continue
    echo $SLURM_JOB_ID > $OUT/claims/$u/job; picked=1
    echo "=== UNIT $u $(date '+%F %T')"
    s=$(date +%s)
    if run_unit "$kind" "$model" "$shots" "$seed" "$obj" "$src" >> $OUT/logs/$u.log 2>&1; then
      echo "=== DONE $u $(( $(date +%s) - s ))s"
    else
      echo "=== FAIL $u (see logs/$u.log)"; rm -rf $OUT/claims/$u
      echo "$u" >> $OUT/failed.txt
    fi
    break
  done < "$Q"
  [ -z "$picked" ] && { echo "queue empty"; break; }
done
