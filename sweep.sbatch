#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -J epic_sweep
#SBATCH -o /storage_server/%u/atom/logs/epic_sweep_%j.out
W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom; export TORCH_HOME=$W/torch_cache
$P/python tta.py --policy vitta --tgt D2 --max_clips 20 --smoke --bn_only || { echo "SMOKE FAILED"; exit 1; }
for cfg in "--lr 5e-6" "--lr 1e-6" "--lr 5e-6 --bn_only" "--lr 5e-5 --bn_only"; do
  for p in vitta window oracle_au faa; do
    echo "===== $p $cfg $(date)"; $P/python tta.py --policy $p --tgt D2 $cfg || echo "FAILED $p $cfg"
  done
done
echo "SWEEP DONE $(date)"
