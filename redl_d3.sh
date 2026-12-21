#!/bin/bash
cd /storage_server/2026_saathviga/atom/data/epic/epic-kitchens-download-scripts
PIDS=""
for v in P22_03 P22_11; do rm -f /storage_server/2026_saathviga/atom/data/epic/raw/EPIC-KITCHENS/P22/videos/$v.MP4; /storage_server/2026_saathviga/atom/envs/vitta/bin/python epic_downloader.py --videos --specific-videos $v --output-path /storage_server/2026_saathviga/atom/data/epic/raw > /storage_server/2026_saathviga/atom/logs/epic_vid/redl3_$v.out 2>&1 & PIDS="$PIDS $!"; done
wait $PIDS
for v in P22_03 P22_11; do /storage_server/2026_saathviga/atom/envs/vitta/bin/python -c "import decord; print('$v OK', len(decord.VideoReader('/storage_server/2026_saathviga/atom/data/epic/raw/EPIC-KITCHENS/P22/videos/$v.MP4')))" || { echo "$v STILL BROKEN"; exit 1; }; done
cd /storage_server/2026_saathviga/atom/code/atom
PD=$(sbatch --parsable --dependency=afterany:9852 prep_d3.sbatch); [ -n "$PD" ] || { echo "PREP_D3 SUBMIT FAILED"; exit 1; }
ED=$(sbatch --parsable --dependency=afterok:$PD eval_d3.sbatch); [ -n "$ED" ] || { echo "EVAL_D3 SUBMIT FAILED"; exit 1; }
echo "D3 fix submitted: prep=$PD eval=$ED $(date)"
