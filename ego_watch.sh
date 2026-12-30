#!/bin/bash
W=/storage_server/$USER/atom; C=$W/code/atom; AU=$W/results/epic/au_ego; cd $C; last=""; idle=0
while true; do
  S="# Ego4D pipeline status ($(date -u '+%Y-%m-%d %H:%M UTC'))"$'\n\n```\n'"$(squeue -u $USER -h -o '%i %j %T %M %R' | grep -E 'ego_' || echo 'no ego jobs in queue')"$'\n```\n'
  for st in prep train tta; do f=$(ls -t $W/logs/ego_${st}_*.out 2>/dev/null | head -1); [ -n "$f" ] && S+=$'\n'"## $st"$'\n```\n'"$(grep -E 'classes|steps from|CACHED|PREP DONE|epoch .*\||TRAIN DONE|SMOKE|runs queued|ALL DONE|Error|Traceback|FAILED' $f | tail -25)"$'\n```\n'; done
  S+=$'\n'"TTA runs finished: $(ls $AU/E*.json 2>/dev/null | wc -l) / 26"$'\n'
  if [ "$S" != "$last" ]; then mkdir -p results_snapshot; echo "$S" > results_snapshot/EGO_STATUS.md
    git add results_snapshot/EGO_STATUS.md; git -c user.name="$USER" -c user.email="$USER@wsai" commit -qm "ego4d status" && { git pull -q --rebase origin main 2>/dev/null; git push -q origin main; }; last="$S"; fi
  if [ -f $AU/REPORT_AU.md ]; then cp $AU/REPORT_AU.md results_snapshot/REPORT_EGO.md; cp $AU/au_runs.csv results_snapshot/ego_runs.csv 2>/dev/null
    git add results_snapshot; git -c user.name="$USER" -c user.email="$USER@wsai" commit -qm "results: Ego4D action-unit TTA $(date)"; git pull -q --rebase origin main 2>/dev/null; git push origin main && echo "PUSHED REPORT $(date)"; exit 0; fi
  squeue -u $USER -h | grep -q ego_ && idle=0 || idle=$((idle+1)); [ $idle -ge 6 ] && { echo "no ego jobs and no report: stopping"; exit 1; }
  sleep 600
done
