import os, pandas as pd
W = f"/storage_server/{os.environ['USER']}/atom"; df = pd.read_csv(f"{W}/results/epic/epic_dirs.csv")
def lab(r):
    if r.policy == 'source': return 'source'
    s = f"{r.policy} {r.loss} lr={r.lr}"
    if float(r.pl_thr) > 0: s += f" thr={r.pl_thr}"
    if float(r.anchor) >= 0: s += f" anchor={r.anchor}/{r.anchor_mode}"
    if float(r.pmem_tau) > -1: s += f" pmem={r.pmem_tau}"
    return s
df['config'] = df.apply(lab, axis=1)
for (s, t), d in df.groupby(['src', 'tgt']):
    d = d.drop_duplicates('config', keep='last'); S = d[d.config == 'source']
    if not len(S): continue
    S = S.iloc[0]; d = d.assign(d_clip=(d.clip_acc - S.clip_acc).round(2), d_seg=(d.seg_acc - S.seg_acc).round(2))
    print(f"\n===== {s} -> {t}   source: clip {S.clip_acc}  seg {S.seg_acc}  first {S.first_acc}")
    print(d.sort_values('clip_acc', ascending=False)[['config', 'clip_acc', 'seg_acc', 'first_acc', 'd_clip', 'd_seg', 'n_updates', 'n_ret']].to_string(index=False))
    g = lambda c: d[d.config == c].clip_acc.max() if (d.config == c).any() else float('nan')
    print('\n  KEY CONTRASTS (clip acc):')
    print(f"  Dir1  action-pooled PL vs clip PL       : {g('vitta plau lr=5e-05'):.2f} vs {g('vitta pl lr=5e-05'):.2f}")
    print(f"  Dir2  anchor@action vs anchor@fixed vs none: {g('vitta align lr=5e-05 anchor=0.5/au'):.2f} vs {g('vitta align lr=5e-05 anchor=0.5/fixed'):.2f} vs {g('vitta align lr=5e-05'):.2f}")
    print(f"  Dir1+2 plau+anchor@action vs pl+anchor@fixed: {g('vitta plau lr=5e-05 anchor=0.5/au'):.2f} vs {g('vitta pl lr=5e-05 anchor=0.5/fixed'):.2f}")
    print(f"  Dir3  param memory vs none             : {g('vitta align lr=5e-05 pmem=0.9'):.2f} vs {g('vitta align lr=5e-05'):.2f}")
    b = d[d.config != 'source'].sort_values('clip_acc').iloc[-1]
    print(f"  BEST overall: {b.config}  ({b.d_clip:+.2f} clip, {b.d_seg:+.2f} seg vs source)")
