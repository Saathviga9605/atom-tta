"""REPORT2.md: does action-boundary anchoring control drift beyond anchoring rate? + pre-registered PASS/FAIL rules."""
import os, sys, numpy as np, pandas as pd
W = f"/storage_server/{os.environ['USER']}/atom"; OUT = f"{W}/results/vlm"
RP = sys.argv[1] if len(sys.argv) > 1 else f"{OUT}/vlm_tta2.csv"; df = pd.read_csv(RP); SET = ['model', 'src', 'stream']; out = []
def K(loss='none', bmode='none', alpha=0.5, cache=0): return f"{loss}|{bmode}|a{float(alpha):g}|c{int(cache)}" if bmode != 'none' else f"{loss}|none|c{int(cache)}"
df['mkey'] = [K(r.loss, r.bmode, r.alpha, r.cache) for r in df.itertuples()]
def best(metric):  # average random seeds, then each method at its best lr per setting
    return df.groupby(SET + ['mkey', 'lr'])[metric].mean().reset_index().groupby(SET + ['mkey'])[metric].max().unstack()
B = {m: best(m) for m in ['clip_acc', 'seg_acc']}
def con(a, b, m='clip_acc'):
    t = B[m]
    if a not in t or b not in t: return None
    return (t[a] - t[b]).dropna()
def fmt(x): return 'n/a' if x is None or not len(x) else f"{x.mean():+.2f} ({int((x > 0).sum())}/{len(x)})"
SRC = K(); CACHE = K(cache=1)
out.append('# Sweep 2: action-boundary anchoring vs anchoring rate (VLM features, EPIC streams)\n')
out.append('## 1. Methods vs source (mean difference over 18 settings, positive count)\n')
M = [('PL, no anchor', K('pl')), ('PL + anchor@oracle a0.5', K('pl', 'oracle', 0.5)), ('PL + anchor@random a0.5', K('pl', 'random', 0.5)),
     ('PL + anchor@fixed a0.5', K('pl', 'fixed', 0.5)), ('PL + anchor@pred a0.5', K('pl', 'pred', 0.5)), ('PL + reset@oracle (a0)', K('pl', 'oracle', 0.0)),
     ('ENT + anchor@oracle a0.5', K('ent', 'oracle', 0.5)), ('ENT + anchor@pred a0.5', K('ent', 'pred', 0.5)),
     ('cache only', CACHE), ('cache + PL', K('pl', cache=1)), ('cache + PL + anchor@oracle', K('pl', 'oracle', 0.5, 1)),
     ('cache + PL + anchor@random', K('pl', 'random', 0.5, 1)), ('cache + PL + anchor@pred', K('pl', 'pred', 0.5, 1))]
out.append(pd.DataFrame([(n, fmt(con(k, SRC)), fmt(con(k, SRC, 'seg_acc'))) for n, k in M], columns=['method', 'd clip vs source', 'd seg vs source']).to_markdown(index=False) + '\n')
out.append('## 2. Is it the BOUNDARIES or the RATE?\n')
Cs = []
for loss in ['pl', 'ent']:
    for a in [0.0, 0.5]:
        Cs += [(f'{loss} a{a:g}: oracle vs random', K(loss, 'oracle', a), K(loss, 'random', a)), (f'{loss} a{a:g}: oracle vs fixed', K(loss, 'oracle', a), K(loss, 'fixed', a)),
               (f'{loss} a{a:g}: pred vs random', K(loss, 'pred', a), K(loss, 'random', a)), (f'{loss} a{a:g}: oracle vs pred', K(loss, 'oracle', a), K(loss, 'pred', a))]
out.append(pd.DataFrame([(n, fmt(con(a, b)), fmt(con(a, b, 'seg_acc'))) for n, a, b in Cs], columns=['contrast', 'd clip', 'd seg']).to_markdown(index=False) + '\n')
out.append('## 3. Anchor strength (mean clip / seg accuracy, oracle and predicted boundaries)\n')
rows = []
for loss in ['pl', 'ent']:
    for bm in ['oracle', 'pred']:
        for a in [0.0, 0.25, 0.5, 0.75]:
            k = K(loss, bm, a)
            if k in B['clip_acc']: rows.append((loss, bm, a, round(B['clip_acc'][k].mean(), 2), round(B['seg_acc'][k].mean(), 2)))
out.append(pd.DataFrame(rows, columns=['loss', 'boundaries', 'alpha', 'clip', 'seg']).to_markdown(index=False) + '\n')
out.append('## 4. Combination with the training-free cache\n')
CC = [('cache + PL vs cache', K('pl', cache=1), CACHE), ('cache + PL + anchor@oracle vs cache', K('pl', 'oracle', 0.5, 1), CACHE),
      ('cache + PL + anchor@pred vs cache', K('pl', 'pred', 0.5, 1), CACHE), ('cache + PL + anchor@random vs cache', K('pl', 'random', 0.5, 1), CACHE),
      ('cache + PL: anchor@pred vs anchor@random', K('pl', 'pred', 0.5, 1), K('pl', 'random', 0.5, 1))]
out.append(pd.DataFrame([(n, fmt(con(a, b)), fmt(con(a, b, 'seg_acc'))) for n, a, b in CC], columns=['contrast', 'd clip', 'd seg']).to_markdown(index=False) + '\n')
out.append('## 5. Predicted boundary quality (precision / recall vs ground-truth action boundaries, %)\n')
pb = df[df.bmode == 'pred'].copy(); pb['b_prec'] = pd.to_numeric(pb.b_prec, errors='coerce'); pb['b_rec'] = pd.to_numeric(pb.b_rec, errors='coerce')
out.append(pb.groupby(['model', 'stream'])[['b_prec', 'b_rec']].mean().round(1).to_markdown() + '\n')
out.append('## 6. Pre-registered decision rules\n')
def rule1():
    res = []
    for loss in ['pl', 'ent']:
        c, s = con(K(loss, 'oracle', 0.5), K(loss, 'random', 0.5)), con(K(loss, 'oracle', 0.5), K(loss, 'random', 0.5), 'seg_acc')
        if c is not None: res.append(c.mean() >= 1.0 and (c > 0).mean() >= 2 / 3 and s.mean() >= 0)
    return any(res)
def rule2():
    res = []
    for loss in ['pl', 'ent']:
        o, p = con(K(loss, 'oracle', 0.5), K(loss, 'random', 0.5)), con(K(loss, 'pred', 0.5), K(loss, 'random', 0.5))
        if o is not None and p is not None and o.mean() > 0: res.append(p.mean() / o.mean() >= 0.5)
    return any(res)
def rule3():
    c, s = con(K('pl', 'pred', 0.5, 1), CACHE), con(K('pl', 'pred', 0.5, 1), CACHE, 'seg_acc')
    return c is not None and c.mean() >= 0.5 and (c > 0).mean() >= 2 / 3 and s.mean() >= 0
R = [('R1 boundaries matter: oracle beats random (same rate) by >=1.0 clip, >=2/3 settings, seg not worse', rule1()),
     ('R2 works without labels: predicted boundaries recover >=50% of oracle-vs-random gain', rule2()),
     ('R3 useful: cache + PL + anchor@pred beats cache by >=0.5 clip, >=2/3 settings, seg not worse', rule3())]
out.append(pd.DataFrame([(n, 'PASS' if v else 'FAIL') for n, v in R], columns=['rule', 'result']).to_markdown(index=False) + '\n')
out.append('## 7. Same rules at alpha = 0 (full reset at each boundary; not in the original rule code, reported separately)\n')
def _r(a, need_pred):
    res = []
    for loss in ['pl', 'ent']:
        o = con(K(loss, 'oracle', a), K(loss, 'random', a)); s = con(K(loss, 'oracle', a), K(loss, 'random', a), 'seg_acc')
        if o is None or not len(o): continue
        if not need_pred: res.append(o.mean() >= 1.0 and (o > 0).mean() >= 2 / 3 and s.mean() >= 0)
        else:
            p = con(K(loss, 'pred', a), K(loss, 'random', a))
            if p is not None and o.mean() > 0: res.append(p.mean() / o.mean() >= 0.5)
    return 'PASS' if any(res) else 'FAIL'
out.append(pd.DataFrame([('R1 at alpha=0: oracle reset beats random reset', _r(0.0, False)), ('R2 at alpha=0: predicted boundaries recover >=50%', _r(0.0, True))], columns=['rule', 'result']).to_markdown(index=False) + '\n')
txt = '\n'.join(out); print(txt)
if len(sys.argv) == 1: open(f"{OUT}/REPORT2.md", 'w').write(txt); print(f'\nwritten {OUT}/REPORT2.md')
