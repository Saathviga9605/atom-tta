#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH -J vlm_sweep3
#SBATCH -o /storage_server/%u/atom/logs/vlm_sweep3_%j.out
W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom
$P/python sweep3_vlm.py
$P/python summarize3_vlm.py
echo "SWEEP3 ALL DONE $(date)"
