#!/bin/bash
# Plain progress reporter for the MVTec AD 2 jobs (no AI, takes no action on the jobs). Runs on the Mac every 15 min
# (launchd), reads the DGX queue + job logs over ssh, posts to Slack: state, % done, ETA, and a warning when a running
# job made no progress since the previous check. Progress unit = one "=== Evaluate <object> ===" line in the job log;
# total = 47 objects x shots x seeds (job comment "total=N", else parsed from the log). Stops itself when no job is left.
# Usage: ad2_progress_slack.sh   (launchd: ~/Library/LaunchAgents/com.fabian.ad2-progress.plist)
set -u
source ~/.config/slack-alerts/env
ST=~/.cache/ad2-progress; mkdir -p $ST
CHANNEL=anomalydino

post() {
  local p r
  for ch in $CHANNEL ${SLACK_DEFAULT_CHANNEL:-agent-alerts}; do
    p=$(python3 -c 'import json,sys; print(json.dumps({"channel": sys.argv[1], "text": sys.argv[2]}))' "$ch" "$1")
    r=$(curl -sS -m 15 -X POST https://slack.com/api/chat.postMessage -H "Authorization: Bearer $SLACK_BOT_TOKEN" \
        -H 'Content-type: application/json; charset=utf-8' --data "$p")
    echo "$r" | grep -q '"error":"channel_not_found"' || break
  done
  echo "$(date '+%F %T') $r" | cut -c1-200 >> $ST/post.log
}

host=$(ssh -G hubia-dgx | awk '/^hostname /{print $2}')
if ! nc -z -G 10 "$host" 22 2>/dev/null; then
  [ -f $ST/unreachable ] || post ":warning: *AD 2 progress*: the Mac cannot reach the DGX (VPN off or network down). Jobs keep running; no update until it is reachable again."
  touch $ST/unreachable; exit 0
fi
rm -f $ST/unreachable

# remote: one line per job -> id name state elapsed_s reason done total log_age_s
rows=$(ssh -o BatchMode=yes -o ConnectTimeout=20 hubia-dgx bash -s <<'EOF' 2>/dev/null
now=$(date +%s)
squeue -u $USER -h -n ad2,ad2-summary -o "%i|%j|%T|%S|%r|%k" | while IFS='|' read id name state start reason comment; do
  el=0; [ "$state" = RUNNING ] && el=$(( now - $(date -d "$start" +%s) ))
  log=~/anomalydino/jobs/ad2-$id.out; done=0; total=0; age=0
  if [ -f $log ]; then
    done=$(tr '\r' '\n' < $log | grep -c '^=== Evaluate ')
    age=$(( now - $(stat -c %Y $log) ))
    total=${comment#total=}; [[ "$total" =~ ^[0-9]+$ ]] || total=$(tr '\r' '\n' < $log | awk '/Requested to run/{s=$4} /repeat the experiments/{k=$6} /^Found [0-9]+ objects/{o=$2} END{print s*k*o+0}')
  fi
  echo "$id $name $state $el $reason $done $total $age"
done
EOF
)
if [ $? -ne 0 ]; then post ":warning: *AD 2 progress*: ssh to the DGX failed; will retry in 15 min."; exit 0; fi

if [ -z "$rows" ]; then
  post ":white_check_mark: *AD 2 progress*: no AD 2 job left on the DGX, all finished. Reporter stops. Say \"check AD2\" to Claude for the results."
  launchctl bootout gui/$(id -u)/com.fabian.ad2-progress 2>/dev/null; exit 0
fi

msg=":bar_chart: *AD 2 progress* ($(date '+%H:%M'))"
while read id name state el reason done total age; do
  case $state in
    RUNNING)
      prev=$(cat $ST/$id 2>/dev/null || echo -1); echo $done > $ST/$id
      pct=0; eta="unknown"
      if [ "$total" -gt 0 ] && [ "$done" -gt 0 ]; then
        pct=$(( 100 * done / total ))
        eta=$(date -r $(( $(date +%s) + el * (total - done) / done )) '+%a %H:%M')
      fi
      line="• job $id ($name): RUNNING $((el/3600))h$(printf %02d $((el%3600/60))), $done/$total parts = *$pct%*, ETA *$eta*"
      if [ "$prev" -ge 0 ] && [ "$done" -le "$prev" ]; then
        if [ "$age" -gt 900 ]; then line="$line"$'\n'"  :warning: *NO PROGRESS for 15 min and log silent for $((age/60)) min: probably stuck*"
        else line="$line"$'\n'"  :hourglass: no new part finished in 15 min, but the log is still moving (inference phase)"; fi
      fi ;;
    PENDING) line="• job $id ($name): waiting ($reason)" ;;
    *) line="• job $id ($name): $state" ;;
  esac
  msg="$msg"$'\n'"$line"
done <<< "$rows"
post "$msg"
