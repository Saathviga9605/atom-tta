#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH -J epic_trainss
#SBATCH -o /storage_server/%u/atom/logs/epic_trainss_%j.out
W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom; export TORCH_HOME=$W/torch_cache
$P/python train_source.py --src D1 --tag ss --init $W/pretrained/tsm_ssv2.pth --epochs 30 --lr 0.005 || echo "TRAIN D1ss FAILED"
$P/python train_source.py --src D1,D3 --tag ss --init $W/pretrained/tsm_ssv2.pth --epochs 30 --lr 0.005 || echo "TRAIN D1D3ss FAILED"
echo "TRAIN SS DONE"
