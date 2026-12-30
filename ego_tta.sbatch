#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH -J ego_tta
#SBATCH -o /storage_server/%u/atom/logs/ego_tta_%j.out
export W=/storage_server/$USER/atom; export P=$W/envs/vitta/bin; cd $W/code/atom; AU=$W/results/epic/au_ego; J=$AU/jobs.txt; : > $J
for c in source norm clip au shuffled fixed sup_clip sup_au; do $P/python au_check.py --ck src_E1ss.pth --outdir au_ego --tgt E2 --cond $c --lr 1e-4 --max_clips 25 --tag smoke_ < /dev/null || { echo "SMOKE FAILED at $c"; exit 1; }; done
echo "SMOKE ALL OK"; rm -f $AU/smoke_*.json
for t in E2 E3; do
  echo "--tgt $t --cond source --lr 0" >> $J
  for lr in 1e-05 0.0001; do for c in clip au fixed sup_au sup_clip; do echo "--tgt $t --cond $c --lr $lr" >> $J; done; echo "--tgt $t --cond shuffled --lr $lr --seed 0" >> $J; done
done
for t in E2 E3; do for lr in 1e-05 0.0001; do for s in 1 2; do echo "--tgt $t --cond shuffled --lr $lr --seed $s" >> $J; done; done; done
echo "runs queued: $(wc -l < $J)"
xargs -P 2 -L 1 bash -c '"$P"/python au_check.py --ck src_E1ss.pth --outdir au_ego "$@" < /dev/null >> "$W"/logs/ego_runs.log 2>&1 || echo "FAILED: $*" >> "$W"/logs/ego_runs.log' _ < $J
$P/python au_report.py $AU
echo "EGO TTA ALL DONE $(date)"
