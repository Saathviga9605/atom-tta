#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH -J epic_corr
#SBATCH -o /storage_server/%u/atom/logs/epic_corr_%j.out
T=$1; W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom; export TORCH_HOME=$W/torch_cache
CO="--corrupt cycle --sev 3 --period 150 --csv epic_corrupt.csv"
$P/python tta.py --policy oracle_au --tgt $T --lr 5e-6 --bn_only $CO --max_clips 20 --smoke || { echo "SMOKE FAILED"; exit 1; }
while IFS='|' read -r POL ARGS; do
  [ -z "$POL" ] && continue
  echo "===== $T $POL $ARGS $(date)"; $P/python tta.py --policy $POL --tgt $T $CO $ARGS || echo "FAILED $POL $ARGS"
done << 'CFG'
source|
norm_ema|--norm_mom 0.01
norm_ema|--norm_mom 0.001
tent|--lr 1e-5
vitta|--lr 5e-6 --bn_only
vitta|--lr 5e-5 --bn_only
window|--lr 5e-6 --bn_only
window|--lr 5e-5 --bn_only
faa|--lr 5e-6 --bn_only
faa|--lr 5e-5 --bn_only
oracle_au|--lr 5e-6 --bn_only
oracle_au|--lr 5e-5 --bn_only
oracle_au|--lr 5e-6 --bn_only --steps 2
oracle_au_mem|--lr 5e-6 --bn_only --mem_q 0.3
oracle_au_mem|--lr 5e-5 --bn_only --mem_q 0.3
oracle_au_mem|--lr 5e-6 --bn_only --mem_q 0.5
CFG
echo "CORRUPT SWEEP $T DONE $(date)"
$P/python summarize.py epic_corrupt.csv
