#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH -J ego_train
#SBATCH -o /storage_server/%u/atom/logs/ego_train_%j.out
set -e; W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom
$P/python -c "import sys; sys.argv=['train_source.py','--src','E1','--init','$W/pretrained/tsm_ssv2.pth','--tag','ss']; import common; common.DOM={'E1':'iiith','E2':'bristol','E3':'kaust'}; exec(open('train_source.py').read())"
test -f $W/results/epic/src_E1ss.pth
