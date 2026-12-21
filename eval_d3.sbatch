#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -J epic_evald3
#SBATCH -o /storage_server/%u/atom/logs/epic_evald3_%j.out
W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom; export TORCH_HOME=$W/torch_cache
for p in source norm tent vitta window oracle_au oracle_au_mem faa; do echo "===== $p D1->D3 full $(date)"; $P/python tta.py --policy $p --tgt D3 || echo "FAILED $p"; done
echo "D3 DONE $(date)"
