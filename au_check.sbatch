#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH -J au_check
#SBATCH -o /storage_server/%u/atom/logs/au_check2_%j.out
export W=/storage_server/$USER/atom; export P=$W/envs/vitta/bin; cd $W/code/atom; J=$W/results/epic/au/jobs2.txt; : > $J
nvidia-smi --query-gpu=name --format=csv,noheader | head -1
for c in source norm clip au shuffled fixed sup_clip sup_au; do $P/python au_check.py --tgt D2 --cond $c --lr 1e-4 --max_clips 25 --tag smoke_ < /dev/null || { echo "SMOKE FAILED at $c"; exit 1; }; done
echo "SMOKE ALL OK"; rm -f $W/results/epic/au/smoke_*.json
for t in D2 D3; do
  echo "--tgt $t --cond source --lr 0" >> $J; echo "--tgt $t --cond norm --lr 0" >> $J
  for lr in 1e-05 0.0001; do for c in clip au sup_au sup_clip fixed; do echo "--tgt $t --cond $c --lr $lr" >> $J; done; echo "--tgt $t --cond shuffled --lr $lr --seed 0" >> $J; done
done
for t in D2 D3; do for lr in 1e-05 0.0001; do for s in 1 2; do echo "--tgt $t --cond shuffled --lr $lr --seed $s" >> $J; done; done; done
echo "runs queued: $(wc -l < $J)"
xargs -P 2 -L 1 bash -c '"$P"/python au_check.py "$@" < /dev/null >> "$W"/logs/au_runs2.log 2>&1 || echo "FAILED: $*" >> "$W"/logs/au_runs2.log' _ < $J
$P/python au_report.py
echo "AU CHECK ALL DONE $(date)"
