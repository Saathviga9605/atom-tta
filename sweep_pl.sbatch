#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH -J epic_pl
#SBATCH -o /storage_server/%u/atom/logs/epic_pl_%j.out
W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom; export TORCH_HOME=$W/torch_cache
$P/python tta.py --policy oracle_au --tgt D2 --loss pl --lr 5e-4 --bn_only --max_clips 20 --smoke || { echo "SMOKE FAILED"; exit 1; }
$P/python probe.py --src D1 --tgt D2 --loss pl
for T in D2 D3; do
while IFS='|' read -r POL ARGS; do
  [ -z "$POL" ] && continue
  echo "===== $T $POL $ARGS $(date)"; $P/python tta.py --policy $POL --tgt $T --csv epic_pl.csv $ARGS || echo "FAILED $POL $ARGS"
done << 'CFG'
source|
vitta|--loss pl --lr 5e-5 --bn_only
vitta|--loss pl --lr 5e-4 --bn_only
window|--loss pl --lr 5e-5 --bn_only
window|--loss pl --lr 5e-4 --bn_only
faa|--loss pl --lr 5e-5 --bn_only
oracle_au|--loss pl --lr 5e-5 --bn_only
oracle_au|--loss pl --lr 5e-4 --bn_only
oracle_au|--loss pl --lr 5e-4 --bn_only --pl_thr 0.5
oracle_au_mem|--loss pl --lr 5e-4 --bn_only --mem_q 0.3
CFG
done
echo "PL SWEEP DONE $(date)"
$P/python summarize.py epic_pl.csv
