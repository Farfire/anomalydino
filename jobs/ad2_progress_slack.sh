#!/bin/bash
# Plain progress reporter for the MVTec AD 2 experiments (no AI, takes no action). Runs on the Mac every 15 min
# (launchd), reads the DGX queue over ssh and posts a short, supervisor-level message to Slack #anomalydino:
# - running experiment: % done, expected end time, warning if no progress in 15 min (every check);
# - waiting experiment: "waiting for a free GPU" (once per hour, not every check);
# - finished experiment: its result in ML terms (image AUROC, PRO, effect of lighting), once.
# Progress unit = one "=== Evaluate <object> ===" line in the job log; total and label come from the job comment
# "total=N;label=...". Bookkeeping jobs (ad2-summary) are not reported. Stops itself when no experiment is left.
set -u
source ~/.config/slack-alerts/env
ST=~/.cache/ad2-progress; mkdir -p $ST
CHANNEL=anomalydino
SEC_PER_PART=98   # measured on 13162 (full A100): 4h03 for 141 parts; used until the job has its own rate

post() {
  local p r
  for ch in $CHANNEL ${SLACK_DEFAULT_CHANNEL:-agent-alerts}; do
    p=$(python3 -c 'import json,sys; print(json.dumps({"channel": sys.argv[1], "text": sys.argv[2]}))' "$ch" "$1")
    r=$(curl -sS -m 15 -X POST https://slack.com/api/chat.postMessage -H "Authorization: Bearer $SLACK_BOT_TOKEN" \
        -H 'Content-type: application/json; charset=utf-8' --data "$p")
    echo "$r" | grep -q '"error":"channel_not_found"' || break
  done
  echo "$(date '+%F %T') $r" | cut -c1-120 >> $ST/post.log
}

host=$(ssh -G hubia-dgx | awk '/^hostname /{print $2}')
if ! nc -z -G 10 "$host" 22 2>/dev/null; then
  [ -f $ST/unreachable ] || post ":warning: AnomalyDINO: my Mac cannot reach the GPU server (VPN off?). The experiments keep running; updates resume when it is reachable."
  touch $ST/unreachable; exit 0
fi
rm -f $ST/unreachable

# remote: running/pending experiments as "id|state|elapsed_s|done|total|log_age_s|label", then finished results
out=$(ssh -o BatchMode=yes -o ConnectTimeout=20 hubia-dgx "bash -s $(ls $ST | grep -E '^[0-9]+$' | tr '\n' ' ')" <<'EOF' 2>/dev/null
now=$(date +%s); live=""
while IFS='|' read id state start comment; do
  live="$live $id"; el=0; [ "$state" = RUNNING ] && el=$(( now - $(date -d "$start" +%s) ))
  total=$(echo "$comment" | sed -n 's/.*total=\([0-9]*\).*/\1/p'); label=$(echo "$comment" | sed -n 's/.*label=//p')
  log=~/anomalydino/jobs/ad2-$id.out; done=0; age=0
  [ -f $log ] && { done=$(tr '\r' '\n' < $log | grep -c '^=== Evaluate '); age=$(( now - $(stat -c %Y $log) )); }
  echo "JOB|$id|$state|$el|$done|${total:-0}|$age|${label:-AnomalyDINO experiment}"
done < <(squeue -u $USER -h -n ad2 -o "%i|%T|%S|%k")
for id in "$@"; do  # experiments seen running before and now gone -> report their result
  [[ " $live " == *" $id "* ]] && continue
  st=$(sacct -j $id -n -X -o State | head -1 | tr -d ' ')
  d=$(ls -d ~/anomalydino/results/ad2-*-$id 2>/dev/null | head -1)
  echo "END|$id|$st"
  [ -n "$d" ] && ~/anomalydino/venv/bin/python - "$d" <<'PY'
import json, sys, glob, numpy as np
from collections import defaultdict
L = ["regular", "overexposed", "underexposed", "shift_1", "shift_2", "shift_3"]
for run in sorted(glob.glob(sys.argv[1] + "/results_MVTecAD2/*/*")):
    per = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(run + "/metrics_seed=*.json"):
        m = {k: v for k, v in json.load(open(f)).items() if isinstance(v, dict)}
        by = defaultdict(list)
        for o, v in m.items(): by[o.split("__")[1]].append(v)
        for l in L:
            if l in by:
                for k in ("classification_AUROC", "seg_AUPRO"): per[l][k].append(100 * np.mean([v[k] for v in by[l]]))
    if "regular" not in per: continue
    a = {l: np.mean(per[l]["classification_AUROC"]) for l in per}; p = {l: np.mean(per[l]["seg_AUPRO"]) for l in per}
    worst = min((l for l in a if l != "regular"), key=a.get)
    print(f"RES|{run.split('/')[-1].split('-shot')[0]}-shot|{a['regular']:.0f}|{p['regular']:.0f}|{worst}|{a[worst]:.0f}")
PY
done
EOF
)
[ $? -ne 0 ] && { post ":warning: AnomalyDINO: could not read the GPU server this time; I will retry in 15 min."; exit 0; }

msg=""
# finished experiments: ML result, once
while IFS='|' read tag id st; do
  rm -f $ST/$id
  [ "$st" = COMPLETED ] || { msg="$msg"$'\n'":x: An experiment ended without finishing (state: $st). Ask Claude to look at it."; continue; }
done < <(echo "$out" | grep '^END|')
while IFS='|' read tag shots auc pro worst wauc; do
  msg="$msg"$'\n'":white_check_mark: *$shots finished.* Normal light: spots defective images with AUROC *$auc%*, localises defects with PRO *$pro%*. Hardest lighting ($worst): AUROC $wauc%. (For reference: 1-shot on the easier MVTec AD reached 96.5% AUROC.)"
done < <(echo "$out" | grep '^RES|')

hourly=$(( $(date +%M) < 15 ))
while IFS='|' read tag id state el done total age label; do
  case $state in
    RUNNING)
      prev=$(cat $ST/$id 2>/dev/null || echo -1); echo $done > $ST/$id
      rate=$SEC_PER_PART; [ "$done" -ge 3 ] && rate=$(( el / done ))
      left=$(( total > done ? (total - done) * rate : 0 ))
      eta=$(date -r $(( $(date +%s) + left )) '+%H:%M'); [ $left -gt 64800 ] && eta=$(date -r $(( $(date +%s) + left )) '+%a %H:%M')
      pct=0; [ "$total" -gt 0 ] && pct=$(( 100 * done / total ))
      line=":arrows_counterclockwise: *$label*: $pct% done, expected to finish around *$eta*."
      if [ "$prev" -ge 0 ] && [ "$done" -le "$prev" ] && [ "$age" -gt 900 ]; then
        line="$line"$'\n'":warning: *No progress for $((age/60)) min: it may be stuck.*"
      fi
      msg="$msg"$'\n'"$line" ;;
    PENDING)
      [ $hourly -eq 1 ] || [ ! -f $ST/announced-$id ] || continue
      touch $ST/announced-$id
      msg="$msg"$'\n'":hourglass: *$label*: not started yet. All the large GPUs are busy with other teams' jobs, so the start time is unknown; it starts automatically when one frees up." ;;
  esac
done < <(echo "$out" | grep '^JOB|')

if [ -z "$(echo "$out" | grep '^JOB|')" ]; then
  post "${msg#$'\n'}"$'\n'":checkered_flag: All AnomalyDINO experiments are done. Ask Claude to \"check AD2\" for the full report."
  launchctl bootout gui/$(id -u)/com.fabian.ad2-progress 2>/dev/null; exit 0
fi
[ -n "$msg" ] && post "${msg#$'\n'}"
exit 0
