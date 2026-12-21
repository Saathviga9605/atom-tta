#!/bin/bash
L=/storage_server/2026_saathviga/atom/logs/redl_curl.out
for i in $(seq 1 72); do
  if grep -q "D3 fix submitted" $L 2>/dev/null; then
    PD=$(grep "D3 fix submitted" $L | sed 's/.*prep=\([0-9]*\).*/\1/'); ED=$(grep "D3 fix submitted" $L | sed 's/.*eval=\([0-9]*\).*/\1/')
    scancel $ED 2>/dev/null
    S3=$(sbatch --parsable --dependency=afterok:$PD /storage_server/2026_saathviga/atom/code/atom/sweep_final.sbatch D3); echo "D3 final sweep $S3 after prep $PD (full data) $(date)"; exit 0
  fi
  if grep -qE "not usable|SUBMIT FAILED" $L 2>/dev/null; then
    S3=$(sbatch --parsable /storage_server/2026_saathviga/atom/code/atom/sweep_final.sbatch D3); echo "D3 final sweep $S3 on PARTIAL data (download failed) $(date)"; exit 0
  fi
  sleep 300
done
S3=$(sbatch --parsable /storage_server/2026_saathviga/atom/code/atom/sweep_final.sbatch D3); echo "D3 final sweep $S3 on PARTIAL data (timeout) $(date)"
