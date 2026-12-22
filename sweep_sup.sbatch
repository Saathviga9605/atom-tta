#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH -J epic_sup
#SBATCH -o /storage_server/%u/atom/logs/epic_sup_%j.out
W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom; export TORCH_HOME=$W/torch_cache
for p in vitta window oracle_au faa; do $P/python tta.py --policy $p --tgt D2 --loss sup --lr 5e-5 --bn_only --max_clips 20 --smoke || { echo "SMOKE FAILED $p"; exit 1; }; done
for ST in "D1 D2" "D1 D3" "D1D3 D2"; do
  set -- $ST; S=$1; T=$2
  while IFS='|' read -r POL ARGS; do
    [ -z "$POL" ] && continue
    echo "===== $S->$T $POL $ARGS $(date)"; $P/python tta.py --policy $POL --src $S --tgt $T --csv epic_sup2.csv $ARGS || echo "FAILED $POL $ARGS"
  done << 'CFG'
source|
vitta|--loss sup --lr 5e-5 --bn_only
window|--loss sup --lr 5e-5 --bn_only
oracle_au|--loss sup --lr 5e-5 --bn_only
oracle_au_mem|--loss sup --lr 5e-5 --bn_only --mem_q 0.3
faa|--loss sup --lr 5e-5 --bn_only
vitta|--loss sup --lr 5e-4 --bn_only
window|--loss sup --lr 5e-4 --bn_only
oracle_au|--loss sup --lr 5e-4 --bn_only
oracle_au_mem|--loss sup --lr 5e-4 --bn_only --mem_q 0.3
faa|--loss sup --lr 5e-4 --bn_only
CFG
done
echo "SUP SWEEP DONE $(date)"
$P/python summarize.py epic_sup2.csv
