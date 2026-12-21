#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH -J epic_final
#SBATCH -o /storage_server/%u/atom/logs/epic_final_%j.out
T=$1; W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom; export TORCH_HOME=$W/torch_cache
for s in "norm_ema" "oracle_au --lr 5e-6 --bn_only --steps 2"; do $P/python tta.py --policy $s --tgt $T --max_clips 20 --smoke || { echo "SMOKE FAILED: $s"; exit 1; }; done
while IFS='|' read -r POL ARGS; do
  [ -z "$POL" ] && continue
  echo "===== $T $POL $ARGS $(date)"; $P/python tta.py --policy $POL --tgt $T --csv epic_final.csv $ARGS || echo "FAILED $POL $ARGS"
done << 'CFG'
source|
norm_ema|--norm_mom 0.01
norm_ema|--norm_mom 0.001
tent|--lr 1e-5
tent|--lr 1e-6
vitta|--lr 5e-6 --bn_only
window|--lr 5e-6 --bn_only
faa|--lr 5e-6 --bn_only
oracle_au|--lr 5e-6 --bn_only
oracle_au|--lr 5e-6 --bn_only --steps 2
oracle_au|--lr 5e-6 --bn_only --steps 3
window|--lr 5e-6 --bn_only --steps 2
oracle_au_mem|--lr 5e-6 --bn_only --mem_q 0.3
oracle_au_mem|--lr 5e-6 --bn_only --mem_q 0.5
oracle_au_mem|--lr 5e-6 --bn_only --mem_q 0.3 --steps 2
vitta|--lr 1e-6
window|--lr 1e-6
oracle_au|--lr 1e-6
oracle_au_mem|--lr 1e-6 --mem_q 0.3
CFG
echo "SWEEP $T DONE $(date)"
$P/python summarize.py
