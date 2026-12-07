#!/bin/bash
# Watchdog for the MVTec AD 2 jobs, run on the DGX login node with nohup (a cloud agent cannot reach the DGX).
# Every 15 min: log the queue; move a job stuck PENDING on prod40 for >45 min to a full A100 (prod80);
# cancel a RUNNING job whose log has not changed for >60 min (hung), so the next jobs can start. Stops when no ad2 job is left.
# Usage: nohup setsid ./ad2_watchdog.sh >/dev/null 2>&1 </dev/null &
P=~/anomalydino; LOG=$P/results/ad2_watchdog.log
exec >> $LOG 2>&1
while true; do
  now=$(date +%s)
  echo "=== $(date '+%F %T')"
  squeue -u $USER -h -n ad2,ad2-summary -o "%i %j %P %T %M %r"
  [ -z "$(squeue -u $USER -h -n ad2,ad2-summary -o %i)" ] && { echo "no ad2 jobs left, watchdog stops"; cat $P/results/ad2_summary.md 2>/dev/null; exit 0; }
  squeue -u $USER -h -n ad2 -o "%i %P %T %r %V" | while read id part state reason submit; do
    age=$(( now - $(date -d "$submit" +%s) ))
    if [ "$state" = PENDING ] && [ "$part" = prod40 ] && [ "$reason" = Resources -o "$reason" = Priority ] && [ $age -gt 2700 ]; then
      if scontrol update JobId=$id Partition=prod80 TresPerNode=gres/gpu:nvidia_a100-sxm4-80gb:1; then
        echo "job $id pending ${age}s on prod40 -> moved to prod80 (full A100)"
      else
        echo "job $id pending ${age}s, move to prod80 refused"
      fi
    fi
    if [ "$state" = RUNNING ]; then
      out=$(ls $P/jobs/ad2-$id.out 2>/dev/null)
      if [ -n "$out" ] && [ $(( now - $(stat -c %Y "$out") )) -gt 3600 ]; then
        echo "job $id: log unchanged for >60 min, looks hung -> scancel"; scancel $id
      fi
    fi
  done
  sacct -u $USER -S today -n -X --name=ad2,ad2-summary -o JobID,State,Elapsed | grep -vE "PENDING|RUNNING" | sed 's/^/  ended: /'
  sleep 900
done
