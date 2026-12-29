#!/bin/bash
cd /storage_server/2026_saathviga/atom/code/atom
until [ -f /storage_server/2026_saathviga/atom/results/vlm/REPORT4.md ]; do sleep 300; done
mkdir -p results_snapshot; cp /storage_server/2026_saathviga/atom/results/vlm/REPORT4.md results_snapshot/; cat /storage_server/2026_saathviga/atom/results/vlm/vlm_tta4_s*.csv > results_snapshot/vlm_tta4_all.csv
git add -A; git -c user.name="2026_saathviga" -c user.email="2026_saathviga@wsai" commit -qm "results: sweep 4 (Step A boundary-utility landscape) $(date)"
git pull -q --rebase origin main 2>/dev/null; git push origin main && echo "PUSHED $(date)"
