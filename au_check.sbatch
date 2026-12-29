#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=14:00:00
#SBATCH -J au_check
#SBATCH -o /storage_server/%u/atom/logs/au_check_%j.out
W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom; J=$W/results/epic/au/jobs.txt; : > $J
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
for c in source norm clip au shuffled fixed au_end sup_clip sup_au; do $P/python au_check.py --tgt D2 --cond $c --lr 1e-5 --max_clips 25 --tag smoke_ < /dev/null || { echo "SMOKE FAILED at $c"; exit 1; }; done
echo "SMOKE ALL OK"; rm -f $W/results/epic/au/smoke_*.json
for t in D2 D3; do
  echo "--tgt $t --cond source --lr 0" >> $J; echo "--tgt $t --cond norm --lr 0" >> $J
  for c in clip au sup_au sup_clip; do echo "--tgt $t --cond $c --lr 1e-05" >> $J; done
  echo "--tgt $t --cond shuffled --lr 1e-05 --seed 0" >> $J; echo "--tgt $t --cond fixed --lr 1e-05" >> $J; echo "--tgt $t --cond au_end --lr 1e-05" >> $J
done
for t in D2 D3; do
  for c in clip au sup_au sup_clip fixed au_end; do echo "--tgt $t --cond $c --lr 5e-05" >> $J; done
  echo "--tgt $t --cond shuffled --lr 5e-05 --seed 0" >> $J
done
for t in D2 D3; do for lr in 1e-05 5e-05; do for s in 1 2; do echo "--tgt $t --cond shuffled --lr $lr --seed $s" >> $J; done; done; done
echo "runs queued: $(wc -l < $J)"
while read -r a; do $P/python au_check.py $a < /dev/null >> $W/logs/au_runs.log 2>&1 || echo "FAILED: $a" >> $W/logs/au_runs.log; done < $J
$P/python au_report.py
echo "AU CHECK ALL DONE $(date)"
