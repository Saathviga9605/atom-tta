#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH -J ego_prep
#SBATCH -o /storage_server/%u/atom/logs/ego_prep_%j.out
set -e; W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom
$P/python build_ego.py
$P/python prep_ego.py --limit 2 --workers 2
$P/python prep_ego.py --workers 8
