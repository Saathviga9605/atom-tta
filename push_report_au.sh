#!/bin/bash
W=/storage_server/$USER/atom; cd $W/code/atom
until [ -f $W/results/epic/au/REPORT_AU.md ]; do sleep 300; done
mkdir -p results_snapshot; cp $W/results/epic/au/REPORT_AU.md $W/results/epic/au/au_runs.csv results_snapshot/
git add -A; git -c user.name="$USER" -c user.email="$USER@wsai" commit -qm "results: action-unit TTA on official ViTTA components $(date)"
git pull -q --rebase origin main 2>/dev/null; git push origin main && echo "PUSHED $(date)"
