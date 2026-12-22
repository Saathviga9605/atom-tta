#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH -J epic_dirs
#SBATCH -o /storage_server/%u/atom/logs/epic_dirs_%j.out
W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom; export TORCH_HOME=$W/torch_cache
for s in "--loss plau" "--loss align --anchor 0.5 --anchor_mode au" "--loss align --pmem_tau 0.9"; do
  $P/python tta.py --policy vitta --src D1 --tgt D2 --lr 5e-5 --bn_only $s --max_clips 30 --smoke || { echo "SMOKE FAILED: $s"; exit 1; }
done
for PAIR in $1; do
  S=${PAIR%%:*}; T=${PAIR##*:}
  [ -f $W/results/epic/src_$S.pth ] || { echo "skip $S (no source model)"; continue; }
  while IFS='|' read -r POL ARGS; do
    [ -z "$POL" ] && continue
    echo "===== $S->$T $POL $ARGS $(date)"; $P/python tta.py --policy $POL --src $S --tgt $T --csv epic_dirs.csv $ARGS || echo "FAILED $POL $ARGS"
  done << 'CFG'
source|
vitta|--loss align --lr 5e-6 --bn_only
window|--loss align --lr 5e-6 --bn_only
faa|--lr 5e-6 --bn_only
vitta|--loss pl --lr 5e-5 --bn_only
vitta|--loss plau --lr 5e-5 --bn_only
vitta|--loss plau --lr 5e-5 --bn_only --pl_thr 0.5
vitta|--loss align --lr 5e-5 --bn_only
vitta|--loss align --lr 5e-5 --bn_only --anchor 0.5 --anchor_mode au
vitta|--loss align --lr 5e-5 --bn_only --anchor 0.5 --anchor_mode fixed --anchor_k 3
vitta|--loss align --lr 5e-5 --bn_only --anchor 0.8 --anchor_mode au
vitta|--loss plau --lr 5e-5 --bn_only --anchor 0.5 --anchor_mode au
vitta|--loss pl --lr 5e-5 --bn_only --anchor 0.5 --anchor_mode fixed --anchor_k 3
vitta|--loss align --lr 5e-5 --bn_only --pmem_tau 0.9
vitta|--loss plau --lr 5e-5 --bn_only --anchor 0.5 --anchor_mode au --pmem_tau 0.9
CFG
done
echo "DIRS SWEEP DONE $(date)"
$P/python summarize_dirs.py
