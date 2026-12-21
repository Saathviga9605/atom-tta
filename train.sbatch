#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH -J epic_train
#SBATCH -o /storage_server/%u/atom/logs/epic_train_%j.out
W=/storage_server/$USER/atom; cd $W/code/atom; export TORCH_HOME=$W/torch_cache
nvidia-smi --query-gpu=name --format=csv,noheader
$W/envs/vitta/bin/python train_source.py --src D1 --init /storage_server/2026_saathviga/atom/pretrained/tsm_k400.pth --epochs 30 --lr 0.005
