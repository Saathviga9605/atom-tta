#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -J epic_prep
#SBATCH -o /storage_server/%u/atom/logs/epic_prep_%j.out
W=/storage_server/$USER/atom; cd $W/code/atom
$W/envs/vitta/bin/python preprocess.py --workers 28
