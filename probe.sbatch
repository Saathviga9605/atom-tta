#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH -J epic_probe
#SBATCH -o /storage_server/%u/atom/logs/epic_probe_%j.out
W=/storage_server/$USER/atom; cd $W/code/atom; export TORCH_HOME=$W/torch_cache
$W/envs/vitta/bin/python probe.py --src $1 --tgt $2
