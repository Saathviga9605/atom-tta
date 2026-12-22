#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH -J epic_ms
#SBATCH -o /storage_server/%u/atom/logs/epic_ms_%j.out
W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom; export TORCH_HOME=$W/torch_cache
CO="--src D1D3 --tgt D2 --csv epic_multisrc.csv"
while IFS='|' read -r POL ARGS; do
  [ -z "$POL" ] && continue
  echo "===== $POL $ARGS $(date)"; $P/python tta.py --policy $POL $CO $ARGS || echo "FAILED $POL $ARGS"
done << 'CFG'
source|
vitta|--lr 5e-6 --bn_only
vitta|--lr 5e-5 --bn_only
window|--lr 5e-6 --bn_only
window|--lr 5e-5 --bn_only
faa|--lr 5e-6 --bn_only
oracle_au|--lr 5e-6 --bn_only
oracle_au|--lr 5e-5 --bn_only
oracle_au|--lr 5e-6 --bn_only --steps 2
oracle_au_mem|--lr 5e-6 --bn_only --mem_q 0.3
oracle_au_mem|--lr 5e-5 --bn_only --mem_q 0.3
CFG
$P/python probe.py --src D1D3 --tgt D2
echo "MULTISRC DONE $(date)"
$P/python summarize.py epic_multisrc.csv
