#!/bin/bash
#SBATCH -p public
#SBATCH -w WSAI-04
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -J epic_2x2
#SBATCH -o /storage_server/%u/atom/logs/epic_2x2_%j.out
W=/storage_server/$USER/atom; P=$W/envs/vitta/bin; cd $W/code/atom; export TORCH_HOME=$W/torch_cache
for PAIR in D1:D2 D1:D3 D1D3ss:D2 D1ss:D2 D1ss:D3; do
  S=${PAIR%%:*}; T=${PAIR##*:}
  for ARGS in "--loss plau --anchor 0.5 --anchor_mode fixed --anchor_k 3" "--loss pl --anchor 0.5 --anchor_mode au"; do
    echo "===== $S->$T $ARGS $(date)"; $P/python tta.py --policy vitta --src $S --tgt $T --lr 5e-5 --bn_only --csv epic_dirs.csv $ARGS || echo "FAILED $ARGS"
  done
done
echo "2x2 DONE $(date)"
$P/python - << 'PY'
import os, pandas as pd
df = pd.read_csv(f"/storage_server/{os.environ['USER']}/atom/results/epic/epic_dirs.csv")
d = df[(df.policy == 'vitta') & (df.lr.astype(str) == '5e-05') & df.loss.isin(['pl', 'plau']) & (df.anchor == 0.5) & (df.pmem_tau == -1) & (df.pl_thr == 0)]
d = d.drop_duplicates(['src', 'tgt', 'loss', 'anchor_mode'], keep='last')
src = df[df.policy == 'source'].drop_duplicates(['src', 'tgt'], keep='last').set_index(['src', 'tgt']).clip_acc
t = d.pivot_table(index=['src', 'tgt'], columns=['loss', 'anchor_mode'], values='clip_acc')
t['source'] = [src.get(i, float('nan')) for i in t.index]
print('\n2x2: clip accuracy, loss {pl, plau} x anchor {au = action boundaries, fixed = every 3 clips}'); print(t.round(2).to_string())
print('\nmean effect of plau vs pl :', round(float((t[('plau', 'au')] + t[('plau', 'fixed')] - t[('pl', 'au')] - t[('pl', 'fixed')]).mean() / 2), 2))
print('mean effect of au vs fixed:', round(float((t[('plau', 'au')] + t[('pl', 'au')] - t[('plau', 'fixed')] - t[('pl', 'fixed')]).mean() / 2), 2))
print('interaction (plau x au)  :', round(float((t[('plau', 'au')] - t[('plau', 'fixed')] - t[('pl', 'au')] + t[('pl', 'fixed')]).mean()), 2))
PY
