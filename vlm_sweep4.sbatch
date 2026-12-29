#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH -J vlm_sweep4
#SBATCH -o /storage_server/%u/atom/logs/vlm_sweep4_%j.out
W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom
for s in 0 1 2 3 4 5; do $P/python sweep4_vlm.py --shard $s > $W/logs/sweep4_s$s.log 2>&1 & done; wait
$P/python summarize4_vlm.py
echo "SWEEP4 ALL DONE $(date)"
