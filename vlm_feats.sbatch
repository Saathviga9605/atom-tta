#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=1-12:00:00
#SBATCH -J vlm_feats
#SBATCH -o /storage_server/%u/atom/logs/vlm_feats_%j.out
W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom
export HF_HOME=$W/pretrained/hf HF_HUB_CACHE=$W/pretrained/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for M in clip_b16 clip_l14 xclip; do echo "===== $M $(date)"; $P/python vlm_feats.py --model $M || echo "FEATS FAILED $M"; done
echo "ALL FEATS DONE $(date)"
