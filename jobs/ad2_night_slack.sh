#!/bin/bash
# Plain progress reporter for the MVTec AD 2 work queue (jobs/ad2_worker.sbatch). No AI, takes no action.
# Runs on the Mac every 15 min (launchd label com.fabian.ad2-night) and posts to Slack #anomalydino:
# % of units done, expected end, how many GPUs work on it, a stuck warning (no unit finished for 30 min while
# workers run), and the running 4- vs 16-shot comparison under normal light. Stops itself when the queue is done.
set -u
source ~/.config/slack-alerts/env
ST=~/.cache/ad2-night; mkdir -p $ST
post() {
  local p r
  for ch in anomalydino ${SLACK_DEFAULT_CHANNEL:-agent-alerts}; do
    p=$(python3 -c 'import json,sys; print(json.dumps({"channel": sys.argv[1], "text": sys.argv[2]}))' "$ch" "$1")
    r=$(curl -sS -m 15 -X POST https://slack.com/api/chat.postMessage -H "Authorization: Bearer $SLACK_BOT_TOKEN" \
        -H 'Content-type: application/json; charset=utf-8' --data "$p")
    echo "$r" | grep -q '"error":"channel_not_found"' || break
  done
  echo "$(date '+%F %T') $r" | cut -c1-120 >> $ST/post.log
}
host=$(ssh -G hubia-dgx | awk '/^hostname /{print $2}')
nc -z -G 10 "$host" 22 2>/dev/null || { [ -f $ST/unreachable ] || post ":warning: AnomalyDINO: my Mac cannot reach the GPU server (VPN off?). The experiments keep running."; touch $ST/unreachable; exit 0; }
rm -f $ST/unreachable
out=$(ssh -o BatchMode=yes -o ConnectTimeout=20 hubia-dgx 'bash -s' <<'EOF' 2>/dev/null
O=~/anomalydino/results/ad2-night
echo "N|$(grep -c . $O/queue_all.txt)|$(ls $O/done | grep -v s1000 | wc -l)|$(squeue -h -u $USER -n ad2w -t R | wc -l)|$(squeue -h -u $USER -n ad2w -t PD | wc -l)|$(( $(date +%s) - $(stat -c %Y $(ls -t $O/done/* 2>/dev/null | head -1) 2>/dev/null || date +%s) ))|$(sort -u $O/failed.txt 2>/dev/null | wc -l)"
~/anomalydino/venv/bin/python - <<'PY'
import glob, json, os, numpy as np
r = [json.load(open(f)) for f in glob.glob(os.path.expanduser("~/anomalydino/results/ad2-night/done/*.json"))]
r = [x for x in r if x["object"].endswith("__regular")]
def m(s):
    by = {}
    for x in r:
        if x["shots"] == s and x["model"] == "dinov2_vits14": by.setdefault(x["seed"], []).append(x["classification_AUROC"])
    full = [100 * np.mean(v) for v in by.values() if len(v) == 8]
    return f"{np.mean(full):.0f}% ({len(full)} seed{'s' * (len(full) != 1)})" if full else "n/a"
print(f"R|{m(4)}|{m(16)}")
PY
EOF
)
[ -z "$out" ] && { post ":warning: AnomalyDINO: could not read the GPU server this time; retrying in 15 min."; exit 0; }
IFS='|' read _ total done run pend age failed <<< "$(echo "$out" | grep '^N|')"
IFS='|' read _ a4 a16 <<< "$(echo "$out" | grep '^R|')"
start=$(cat $ST/start 2>/dev/null || { date +%s > $ST/start; cat $ST/start; }); d0=$(cat $ST/d0 2>/dev/null || { echo $done > $ST/d0; echo $done; })
pct=$(( 100 * done / total )); el=$(( $(date +%s) - start )); left=$(( total - done - failed ))
eta="unknown"; [ $(( done - d0 )) -gt 0 ] && eta=$(date -r $(( $(date +%s) + left * el / (done - d0) )) '+%a %H:%M')
msg=":arrows_counterclockwise: *Night experiments (seeds x lighting x 4/16 reference images)*: $pct% done, expected to finish around *$eta*. $run GPU slice(s) working, $pend waiting."
msg="$msg"$'\n'"Normal light, image AUROC so far: 4 references *$a4*, 16 references *$a16*."
[ "$failed" -gt 0 ] && msg="$msg"$'\n'":warning: $failed small part(s) failed; Claude will look at them."
[ "$run" -gt 0 ] && [ "$age" -gt 1800 ] && msg="$msg"$'\n'":warning: *No part finished for $((age/60)) min: it may be stuck.*"
if [ $left -le 0 ] || [ $(( run + pend )) -eq 0 ]; then
  post "$msg"$'\n'":checkered_flag: Night queue finished (or no GPU job left). Ask Claude for the report."
  launchctl bootout gui/$(id -u)/com.fabian.ad2-night 2>/dev/null; exit 0
fi
post "$msg"
