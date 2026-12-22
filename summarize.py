import os, pandas as pd
W = f"/storage_server/{os.environ['USER']}/atom"; df = pd.read_csv(f"{W}/results/epic/{(__import__('sys').argv + ['epic_final.csv'])[1]}")
def cfg(r):
    s = r.policy
    if pd.notna(r.lr) and str(r.lr) != 'None': s += f" lr={r.lr}"
    if r.bn_only == 1: s += " bn"
    if r.steps > 1: s += f" x{int(r.steps)}"
    if r.policy == 'oracle_au_mem': s += f" q={r.mem_tau}"
    if 'pl_thr' in r.index and pd.notna(r.pl_thr) and float(r.pl_thr) > 0: s += f" thr={r.pl_thr}"
    if r.policy == 'norm_ema': s += f" m={r.norm_mom}"
    return s
df['config'] = df.apply(cfg, axis=1)
if 'first_acc' in df.columns:
    df['all_clip_acc'] = df['clip_acc']; df['clip_acc'] = df['first_acc']
    print('verdict metric: FIRST-CLIP accuracy (each new action, predicted before any update inside it)')
AU = {'oracle_au', 'oracle_au_mem'}; BASE = {'norm_ema', 'tent', 'vitta', 'window', 'faa'}
for (srcn, tgt), d in df.groupby(['src', 'tgt']):
    d = d[d.n_segs == d.n_segs.max()].drop_duplicates('config', keep='last')
    src = d[d.policy == 'source'].clip_acc.max()
    print(f"\n===== {srcn} -> {tgt}  ({int(d.n_segs.max())} test segments){'  [PARTIAL D3 DATA]' if tgt == 'D3' and d.n_segs.max() < 974 else ''}")
    print(d.sort_values('clip_acc', ascending=False)[[c for c in ['config', 'clip_acc', 'all_clip_acc', 'seg_acc', 'n_updates'] if c in d.columns]].to_string(index=False))
    b = d[d.policy.isin(BASE)].sort_values('clip_acc').iloc[-1]; a = d[d.policy.isin(AU)].sort_values('clip_acc').iloc[-1]
    print(f"\nsource {src:.2f} | best baseline: {b.config} {b.clip_acc:.2f} ({int(b.n_updates)} upd) | best action-unit: {a.config} {a.clip_acc:.2f} ({int(a.n_updates)} upd)")
    best_any = max(a.clip_acc, b.clip_acc)
    print(f"(A) some adaptation beats source by >=0.5:         {'YES' if best_any >= src + 0.5 else 'NO'}  ({best_any - src:+.2f})")
    print(f"(B) action-unit within 0.3 of best baseline, fewer updates: {'YES' if a.clip_acc >= b.clip_acc - 0.3 and a.n_updates < b.n_updates else 'NO'}")
    print(f"(C) action-unit beats best baseline by >=0.5:       {'YES' if a.clip_acc >= b.clip_acc + 0.5 else 'NO'}  ({a.clip_acc - b.clip_acc:+.2f})")
