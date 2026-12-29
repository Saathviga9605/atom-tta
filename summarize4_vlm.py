"""REPORT4.md: boundary-utility landscape (Step A)."""
import os, sys, glob, numpy as np, pandas as pd
W = f"/storage_server/{os.environ['USER']}/atom"; OUT = f"{W}/results/vlm"
fs = sys.argv[1:] or sorted(glob.glob(f"{OUT}/vlm_tta4_s*.csv")); df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True); SET = ['model', 'src', 'stream']
def K(loss, mode='none', param=0, cache=0, reset='w'): return f"{loss}|c{int(cache)}|{reset}|{mode}|{float(param):g}"
df['key'] = [K(r.loss, r.mode, r.param, r.cache, r.reset) for r in df.itertuples()]
B = {m: df.groupby(SET + ['key', 'lr'])[m].mean().reset_index().groupby(SET + ['key'])[m].max().unstack() for m in ['clip_acc', 'seg_acc']}
def con(a, b, m='clip_acc'):
    t = B[m]; return (t[a] - t[b]).dropna() if a in t and b in t else None
def fmt(x):
    if x is None or not len(x): return 'n/a'
    r = np.random.RandomState(0); bs = [r.choice(x.values, len(x)).mean() for _ in range(2000)]
    return f"{x.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] ({int((x > 0).sum())}/{len(x)})"
def tab(rows, cols): return pd.DataFrame(rows, columns=cols).to_markdown(index=False) + '\n'
SRC, CACHE = K('none', reset='-'), K('none', cache=1, reset='-'); L2 = ['ent', 'pl']; out = []
out.append(f'# Sweep 4 (Step A): what makes a reset point useful?\n\n{df.groupby(SET).ngroups} settings. All resets are full classifier resets (alpha 0) unless stated. Cells: mean over settings [95% bootstrap CI] (positive count). "matched random" = same number of resets at random positions.\n')
out.append('## 0. Reference points\n')
out.append(tab([(l, fmt(con(K(l, reset='-'), SRC)), fmt(con(K(l, 'oracle'), SRC)), fmt(con(K(l, 'rand_oracle'), SRC)), fmt(con(K(l, 'oracle'), K(l, 'rand_oracle'))), fmt(con(K(l, 'oracle'), K(l, 'rand_oracle'), 'seg_acc'))) for l in L2],
               ['loss', 'no reset vs src', 'oracle reset vs src', 'random reset vs src', 'oracle vs random (clip)', 'oracle vs random (seg)']))
out.append('## 1. Timing: boundaries shifted by e clips (negative = early), vs matched random\n')
out.append(tab([(l, e, fmt(con(K(l, 'oracle' if e == 0 else 'shift', e), K(l, 'rand_oracle'))), fmt(con(K(l, 'oracle' if e == 0 else 'shift', e), K(l, 'rand_oracle'), 'seg_acc'))) for l in L2 for e in [-4, -2, -1, 0, 1, 2, 4]], ['loss', 'shift', 'd clip', 'd seg']))
out.append('## 2. Recall: fraction of true boundaries dropped, vs matched random\n')
out.append(tab([(l, p, fmt(con(K(l, 'drop', p), K(l, 'rand_drop', p))), fmt(con(K(l, 'drop', p), K(l, 'rand_drop', p), 'seg_acc')), fmt(con(K(l, 'drop', p), K(l, 'oracle')))) for l in L2 for p in [0.25, 0.5, 0.75]], ['loss', 'dropped', 'vs random (clip)', 'vs random (seg)', 'vs full oracle (clip)']))
out.append('## 3. Precision: false boundaries added (fraction of true count), vs matched random\n')
out.append(tab([(l, p, fmt(con(K(l, 'add', p), K(l, 'rand_add', p))), fmt(con(K(l, 'add', p), K(l, 'rand_add', p), 'seg_acc')), fmt(con(K(l, 'add', p), K(l, 'oracle')))) for l in L2 for p in [0.25, 0.5, 1.0]], ['loss', 'added', 'vs random (clip)', 'vs random (seg)', 'vs full oracle (clip)']))
out.append('## 4. Boundary type: verb changes vs verb stays the same (new instance), each vs its own matched random\n')
nr = df[df['mode'].isin(['oracle', 'vchg', 'vsame'])].groupby('mode').n_reset.mean()
out.append(f"mean resets per stream: oracle {nr.get('oracle', np.nan):.0f}, verb-change {nr.get('vchg', np.nan):.0f}, same-verb {nr.get('vsame', np.nan):.0f}\n")
out.append(tab([(l, t, fmt(con(K(l, t), K(l, 'rand_' + t))), fmt(con(K(l, t), K(l, 'rand_' + t), 'seg_acc'))) for l in L2 for t in ['vchg', 'vsame']], ['loss', 'type', 'd clip', 'd seg']))
out.append('## 5. Does boundary F1 predict reset utility? (each perturbed boundary set vs its matched random)\n')
PAIR = {'oracle': 'rand_oracle', 'shift': 'rand_oracle', 'drop': 'rand_drop', 'add': 'rand_add', 'vchg': 'rand_vchg', 'vsame': 'rand_vsame'}
q = df[(df.cache == 0) & (df.reset == 'w') & df['mode'].isin(list(PAIR))].groupby(SET + ['loss', 'mode', 'param'])[['b_prec', 'b_rec', 'b_rec1']].mean().reset_index(); rows = []
for r in q.itertuples():
    pm = r.param if PAIR[r.mode] in ('rand_drop', 'rand_add') else 0; a, b = K(r.loss, r.mode, r.param), K(r.loss, PAIR[r.mode], pm); t = B['clip_acc']; ix = (r.model, r.src, r.stream)
    if a in t and b in t and ix in t.index:
        rows.append((r.loss, r.mode, r.param, r.b_prec, r.b_rec, r.b_rec1, 2 * r.b_prec * r.b_rec / max(r.b_prec + r.b_rec, 1e-9), t.loc[ix, a] - t.loc[ix, b]))
R = pd.DataFrame(rows, columns=['loss', 'mode', 'param', 'prec', 'rec', 'rec_tol1', 'f1', 'gain'])
if len(R):
    sp = lambda a, b: np.corrcoef(a.rank(), b.rank())[0, 1] if len(a) > 2 else np.nan
    out.append(tab([(l, len(g), round(sp(g.f1, g.gain), 2), round(sp(g.prec, g.gain), 2), round(sp(g.rec, g.gain), 2), round(sp(g.rec_tol1, g.gain), 2)) for l, g in R.groupby('loss')], ['loss', 'n', 'spearman(F1, gain)', 'spearman(prec, gain)', 'spearman(rec, gain)', 'spearman(rec +-1, gain)']))
    out.append(R.groupby(['loss', 'mode', 'param'])[['prec', 'rec', 'f1', 'gain']].mean().round(2).to_markdown() + '\n')
out.append('## 6. What should be forgotten? (w = prototypes+bias, m = optimizer momentum, c = cache)\n')
rows = [(f'{l} no cache', rs, fmt(con(K(l, 'oracle', reset=rs), K(l, 'rand_oracle', reset=rs))), fmt(con(K(l, 'oracle', reset=rs), SRC)), fmt(con(K(l, 'oracle', reset=rs), K(l, 'oracle')))) for l in L2 for rs in ['w', 'wm']]
rows += [('pl + cache', rs, fmt(con(K('pl', 'oracle', 0, 1, rs), K('pl', 'rand_oracle', 0, 1, rs))), fmt(con(K('pl', 'oracle', 0, 1, rs), CACHE)), fmt(con(K('pl', 'oracle', 0, 1, rs), K('pl', 'oracle', 0, 1, 'w')))) for rs in ['w', 'wm', 'wc', 'wmc']]
rows += [('cache only', 'c', fmt(con(K('none', 'oracle', 0, 1, 'c'), K('none', 'rand_oracle', 0, 1, 'c'))), fmt(con(K('none', 'oracle', 0, 1, 'c'), CACHE)), 'n/a')]
out.append(tab(rows, ['method', 'reset', 'oracle vs random', 'oracle vs source (or cache)', 'vs reset w only']))
txt = '\n'.join(out); print(txt)
if not sys.argv[1:]: open(f"{OUT}/REPORT4.md", 'w').write(txt); print(f'\nwritten {OUT}/REPORT4.md')
