"""REPORT3.md: better online boundary detectors (pcls = semantic change, learn = trained on source kitchen) vs oracle / random."""
import os, sys, numpy as np, pandas as pd
W = f"/storage_server/{os.environ['USER']}/atom"; OUT = f"{W}/results/vlm"
RP = sys.argv[1] if len(sys.argv) > 1 else f"{OUT}/vlm_tta3.csv"; df = pd.read_csv(RP); SET = ['model', 'src', 'stream']; out = []
def K(loss='none', bmode='none', alpha=0.5, cache=0): return f"{loss}|{bmode}|a{float(alpha):g}|c{int(cache)}" if bmode != 'none' else f"{loss}|none|c{int(cache)}"
df['mkey'] = [K(r.loss, r.bmode, r.alpha, r.cache) for r in df.itertuples()]
B = {m: df.groupby(SET + ['mkey', 'lr'])[m].mean().reset_index().groupby(SET + ['mkey'])[m].max().unstack() for m in ['clip_acc', 'seg_acc']}
def con(a, b, m='clip_acc'):
    t = B[m]; return (t[a] - t[b]).dropna() if a in t and b in t else None
def fmt(x): return 'n/a' if x is None or not len(x) else f"{x.mean():+.2f} ({int((x > 0).sum())}/{len(x)})"
DETS = ['pred', 'pcls', 'learn']; SRC = K(); CACHE = K(cache=1)
out.append('# Sweep 3: online action-boundary detectors for drift control\n')
out.append('## 1. Anchoring with each boundary type vs source\n')
rows = [(f'{l} a{a:g} {bm}', fmt(con(K(l, bm, a), SRC)), fmt(con(K(l, bm, a), SRC, 'seg_acc'))) for l in ['pl', 'ent'] for a in [0.0, 0.5] for bm in ['oracle', 'random'] + DETS]
rows += [('cache only', fmt(con(CACHE, SRC)), fmt(con(CACHE, SRC, 'seg_acc')))]
rows += [(f'cache + pl a0 {bm}', fmt(con(K('pl', bm, 0.0, 1), SRC)), fmt(con(K('pl', bm, 0.0, 1), SRC, 'seg_acc'))) for bm in ['oracle', 'random', 'pcls', 'learn']]
out.append(pd.DataFrame(rows, columns=['method', 'd clip vs source', 'd seg vs source']).to_markdown(index=False) + '\n')
out.append('## 2. Detectors vs random and oracle (same boundary rate); recovery = (det - random) / (oracle - random)\n')
rows = []
for l in ['pl', 'ent']:
    for a in [0.0, 0.5]:
        o = con(K(l, 'oracle', a), K(l, 'random', a))
        for d in DETS:
            dr = con(K(l, d, a), K(l, 'random', a)); rec = (dr.mean() / o.mean()) if (o is not None and dr is not None and len(o) and o.mean() > 0) else np.nan
            rows.append((l, a, d, fmt(o), fmt(dr), fmt(con(K(l, d, a), K(l, 'random', a), 'seg_acc')), round(rec, 2) if rec == rec else 'n/a'))
out.append(pd.DataFrame(rows, columns=['loss', 'alpha', 'detector', 'oracle vs random', 'det vs random (clip)', 'det vs random (seg)', 'recovery']).to_markdown(index=False) + '\n')
out.append('## 3. With the training-free cache (alpha 0)\n')
out.append(pd.DataFrame([(f'cache + pl + {bm} vs cache', fmt(con(K('pl', bm, 0.0, 1), CACHE)), fmt(con(K('pl', bm, 0.0, 1), CACHE, 'seg_acc'))) for bm in ['oracle', 'random', 'pcls', 'learn']], columns=['contrast', 'd clip', 'd seg']).to_markdown(index=False) + '\n')
out.append('## 4. Boundary detection quality vs ground truth (precision / recall %)\n')
pb = df[df.bmode.isin(DETS)].copy(); pb['b_prec'] = pd.to_numeric(pb.b_prec, errors='coerce'); pb['b_rec'] = pd.to_numeric(pb.b_rec, errors='coerce')
out.append(pb.groupby(['bmode', 'model'])[['b_prec', 'b_rec']].mean().round(1).to_markdown() + '\n')
out.append('## 5. Decision rules\n')
def r1(a):
    for l in ['pl', 'ent']:
        c, s = con(K(l, 'oracle', a), K(l, 'random', a)), con(K(l, 'oracle', a), K(l, 'random', a), 'seg_acc')
        if c is not None and len(c) and c.mean() >= 1.0 and (c > 0).mean() >= 2 / 3 and s.mean() >= 0: return 'PASS'
    return 'FAIL'
def r2(a, d):
    for l in ['pl', 'ent']:
        o, p = con(K(l, 'oracle', a), K(l, 'random', a)), con(K(l, d, a), K(l, 'random', a))
        if o is not None and p is not None and len(o) and o.mean() > 0 and p.mean() / o.mean() >= 0.5: return 'PASS'
    return 'FAIL'
def r3(d):
    c, s = con(K('pl', d, 0.0, 1), CACHE), con(K('pl', d, 0.0, 1), CACHE, 'seg_acc')
    return 'PASS' if c is not None and len(c) and c.mean() >= 0.5 and (c > 0).mean() >= 2 / 3 and s.mean() >= 0 else 'FAIL'
rows = [(f'R1 oracle beats random, alpha {a:g}', r1(a)) for a in [0.0, 0.5]]
rows += [(f'R2 {d} recovers >=50% of oracle gain, alpha {a:g}', r2(a, d)) for a in [0.0, 0.5] for d in DETS]
rows += [(f'R3 cache + pl + {d} beats cache', r3(d)) for d in ['pcls', 'learn']]
out.append(pd.DataFrame(rows, columns=['rule', 'result']).to_markdown(index=False) + '\n')
txt = '\n'.join(out); print(txt)
if len(sys.argv) == 1: open(f"{OUT}/REPORT3.md", 'w').write(txt); print(f'\nwritten {OUT}/REPORT3.md')
