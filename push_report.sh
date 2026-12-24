#!/bin/bash
cd /storage_server/2026_saathviga/atom/code/atom
until [ -f /storage_server/2026_saathviga/atom/results/vlm/REPORT2.md ]; do sleep 300; done
mkdir -p results_snapshot
cp /storage_server/2026_saathviga/atom/results/vlm/REPORT.md /storage_server/2026_saathviga/atom/results/vlm/REPORT2.md /storage_server/2026_saathviga/atom/results/vlm/vlm_tta.csv /storage_server/2026_saathviga/atom/results/vlm/vlm_tta2.csv /storage_server/2026_saathviga/atom/results/vlm/vlm_probe.csv results_snapshot/ 2>/dev/null
git add results_snapshot code 2>/dev/null; git add -A
git -c user.name="2026_saathviga" -c user.email="2026_saathviga@wsai" commit -qm "results: VLM sweep 2 report $(date)"
git push origin main && echo "PUSHED $(date)"
