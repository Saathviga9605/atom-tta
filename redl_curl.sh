#!/bin/bash
BASE=https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d/videos
for v in P22_03 P22_11; do
  F=/storage_server/2026_saathviga/atom/data/epic/raw/EPIC-KITCHENS/P22/videos/$v.MP4; URL=""; SIZE=""
  for sp in test train; do
    S=$(curl -sIL $BASE/$sp/P22/$v.MP4 | grep -i '^content-length' | tail -1 | tr -dc '0-9')
    [ -n "$S" ] && [ "$S" -gt 1000000 ] && { URL=$BASE/$sp/P22/$v.MP4; SIZE=$S; break; }
  done
  [ -z "$URL" ] && { echo "$v: URL NOT FOUND"; continue; }
  echo "$v: $URL expected $SIZE bytes, have $(stat -c %s $F 2>/dev/null || echo 0)"
  for i in $(seq 1 30); do
    HAVE=$(stat -c %s $F 2>/dev/null || echo 0)
    [ "$HAVE" -eq "$SIZE" ] && break
    [ "$HAVE" -gt "$SIZE" ] && { rm -f $F; HAVE=0; }
    curl -sSL --retry 5 --retry-delay 10 -C - -o $F $URL || true
  done
  echo "$v: final $(stat -c %s $F) / $SIZE"
  /storage_server/2026_saathviga/atom/envs/vitta/bin/python -c "import decord; print('$v OK', len(decord.VideoReader('$F')))" || echo "$v STILL BROKEN"
done
/storage_server/2026_saathviga/atom/envs/vitta/bin/python -c "import decord; decord.VideoReader('/storage_server/2026_saathviga/atom/data/epic/raw/EPIC-KITCHENS/P22/videos/P22_03.MP4')" 2>/dev/null || { echo "P22_03 not usable - not submitting"; exit 1; }
cd /storage_server/2026_saathviga/atom/code/atom
PD=$(sbatch --parsable prep_d3.sbatch); [ -n "$PD" ] || { echo "PREP_D3 SUBMIT FAILED"; exit 1; }
ED=$(sbatch --parsable --dependency=afterok:$PD eval_d3.sbatch); [ -n "$ED" ] || { echo "EVAL_D3 SUBMIT FAILED"; exit 1; }
echo "D3 fix submitted: prep=$PD eval=$ED $(date)"
