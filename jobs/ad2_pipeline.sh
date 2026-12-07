#!/bin/bash
# Run on the DGX login node with nohup: waits for the MVTec AD 2 unpack, builds the layouts, submits the jobs.
set -u
P=~/anomalydino; D=~/scratch/anomalydino/data; LOG=$P/results/ad2_pipeline.log
mkdir -p $P/results; exec >> $LOG 2>&1
echo "$(date '+%F %T') waiting for unpack"
sleep 60; while pgrep -u $USER -f "tar -xzf .*mvtec_ad_2.tar.gz" >/dev/null; do sleep 30; done
echo "$(date '+%F %T') unpack finished, walnuts test_private_mixed files: $(ls $D/mvtec_ad_2/mvtec_ad_2/walnuts/test_private_mixed 2>/dev/null | wc -l)"
source $P/venv/bin/activate
python $P/jobs/ad2_prepare.py $D/mvtec_ad_2/mvtec_ad_2 $D/ad2_layout || exit 1
cd $P/jobs
A=$(sbatch --parsable --export=ALL,LAYOUT=lighting,SHOTS=1,SEEDS=3,RES=448,TAG=l448 ad2_run.sbatch)
B=$(sbatch --parsable --export=ALL,LAYOUT=lighting,"SHOTS=16 1000",SEEDS=1,RES=448,TAG=lmany ad2_run.sbatch)
C=$(sbatch --parsable --dependency=afterany:$A --export=ALL,LAYOUT=lighting,SHOTS=1,SEEDS=3,RES=672,TAG=l672 ad2_run.sbatch)
E=$(sbatch --parsable --dependency=afterany:$B --export=ALL,LAYOUT=private,SHOTS=1,SEEDS=1,RES=448,EVAL=--no-eval_clf,TAG=priv ad2_run.sbatch)
S=$(sbatch --parsable --dependency=afterany:$A:$B:$C:$E -p prod10 --gres=gpu:nvidia_a100_1g.10gb:1 --cpus-per-task=2 --mem=8G --time=00:20:00 --job-name=ad2-summary \
  --wrap "source $P/venv/bin/activate; python $P/jobs/ad2_summary.py $P/results > $P/results/ad2_summary.md; du -sh $P/results/ad2-* >> $P/results/ad2_summary.md")
echo "$(date '+%F %T') submitted A=$A (1-shot 448) B=$B (16-shot + all 448) C=$C (1-shot 672) E=$E (private export) S=$S (summary)"
