#!/bin/bash
cd /storage_server/2026_saathviga/atom/code/atom
until [ -f /storage_server/2026_saathviga/atom/results/vlm/REPORT3.md ]; do sleep 300; done
mkdir -p results_snapshot
cp /storage_server/2026_saathviga/atom/results/vlm/REPORT3.md /storage_server/2026_saathviga/atom/results/vlm/vlm_tta3.csv results_snapshot/ 2>/dev/null
git add -A; git -c user.name="2026_saathviga" -c user.email="2026_saathviga@wsai" commit -qm "results: sweep 3 (online boundary detectors) $(date)"
git pull -q --rebase origin main 2>/dev/null; git push origin main && echo "PUSHED $(date)"
