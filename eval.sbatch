#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH -J epic_eval
#SBATCH -o /storage_server/%u/atom/logs/epic_eval_%j.out
W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom; export TORCH_HOME=$W/torch_cache
POL="source norm tent vitta window oracle_au oracle_au_mem faa"
for p in $POL; do echo "== smoke $p"; $P/python tta.py --policy $p --tgt D2 --max_clips 20 --smoke || { echo "SMOKE FAILED: $p"; exit 1; }; done
for t in D2 D3; do for p in $POL; do
  M=$W/results/epic/done_${p}_D1${t}; [ -f $M ] && { echo "skip $p $t"; continue; }
  echo "===== $p D1->$t $(date)"; $P/python tta.py --policy $p --tgt $t && touch $M || echo "FAILED $p $t"
done; done
echo "ALL DONE $(date)"
