"""REPORT5.md: online verb-change detector vs boundary detector (same architecture, trained on source kitchen only)."""
import os, sys, glob, numpy as np, pandas as pd
W = os.environ.get('ATOM_W', f"/storage_server/{os.environ['USER']}/atom"); OUT = f"{W}/results/vlm"; arg = sys.argv[1:]
df = pd.concat([pd.read_csv(f) for f in (arg[:1] or sorted(glob.glob(f"{OUT}/vlm_tta5_s*.csv")))], ignore_index=True)
dq = pd.concat([pd.read_csv(f) for f in (arg[1:2] or sorted(glob.glob(f"{OUT}/vlm_det5_s*.csv")))], ignore_index=True); SET = ['model', 'src', 'stream']
def K(loss, mode='none', cache=0, reset='w'): return f"{loss}|c{int(cache)}|{reset}|{mode}"
df['key'] = [K(r.loss, r.mode, r.cache, r.reset) for r in df.itertuples()]
B = {m: df.groupby(SET + ['key', 'lr'])[m].mean().reset_index().groupby(SET + ['key'])[m].max().unstack() for m in ['clip_acc', 'seg_acc']}
def con(a, b, m='clip_acc'):
    t = B[m]; return (t[a] - t[b]).dropna() if a in t and b in t else None
def fmt(x):
    if x is None or not len(x): return 'n/a'
    r = np.random.RandomState(0); bs = [r.choice(x.values, len(x)).mean() for _ in range(2000)]
    return f"{x.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] ({int((x > 0).sum())}/{len(x)})"
def tab(rows, cols): return pd.DataFrame(rows, columns=cols).to_markdown(index=False) + '\n'
DET = ['pred', 'pcls', 'det_bnd', 'det_vchg', 'det_vchg_tol']; REF = ['oracle', 'vchg']; VS = [('ent', 0), ('pl', 0), ('pl', 1)]; out = []
def gain(l, m, c): return con(K(l, m, c), K(l, 'rand_' + m, c))
out.append(f'# Sweep 5: online verb-change detection for drift control\n\n{df.groupby(SET).ngroups} settings. Detectors trained on source kitchen D1 only, fire causally at a rate set from D1 labels. Cells: mean [95% bootstrap CI] (positive count).\n')
out.append('## 1. Each boundary source vs random resets at its own count; recovery = gain / verb-change-oracle gain\n')
rows = []
for l, c in VS:
    ref = gain(l, 'vchg', c)
    for m in REF + DET:
        g = gain(l, m, c); base = K('none', cache=1, reset='-') if c else K('none', reset='-')
        rec = (g.mean() / ref.mean()) if (g is not None and ref is not None and len(g) and ref.mean() > 0) else np.nan
        rows.append((f"{l}{' + cache' if c else ''}", m, fmt(g), fmt(gain(l, m, c) if False else con(K(l, m, c), K(l, 'rand_' + m, c), 'seg_acc')), fmt(con(K(l, m, c), base)), round(rec, 2) if rec == rec else 'n/a'))
out.append(tab(rows, ['method', 'boundaries', 'vs own random (clip)', 'vs own random (seg)', 'vs source / cache (clip)', 'recovery']))
out.append('## 2. Utility target vs segmentation target (same architecture, same data): det_vchg* gain minus det_bnd gain\n')
rows = []
for l, c in VS:
    gb = gain(l, 'det_bnd', c)
    for m in ['det_vchg', 'det_vchg_tol']:
        gm = gain(l, m, c); d = (gm - gb).dropna() if gm is not None and gb is not None else None
        rows.append((f"{l}{' + cache' if c else ''}", f'{m} - det_bnd', fmt(d), fmt(con(K(l, m, c), K(l, 'det_bnd', c)))))
out.append(tab(rows, ['method', 'contrast', 'difference in gain over own random', 'direct clip difference']))
out.append('## 3. Detection quality (target streams, mean over settings; prec1/rec1 = within +-1 clip)\n')
out.append(dq.groupby(['mode', 'ref'])[['n_fire', 'prec', 'rec', 'prec1', 'rec1']].mean().round(1).to_markdown() + '\n')
out.append('## 4. Decision rules\n')
def R1():
    for l, c in VS:
        ref = gain(l, 'vchg', c)
        for m in ['det_vchg', 'det_vchg_tol']:
            g = gain(l, m, c)
            if g is not None and ref is not None and len(g) and ref.mean() > 0 and g.mean() / ref.mean() >= 0.5 and (g > 0).mean() >= 2 / 3: return 'PASS'
    return 'FAIL'
def R2():
    for l, c in VS:
        gb = gain(l, 'det_bnd', c)
        for m in ['det_vchg', 'det_vchg_tol']:
            gm = gain(l, m, c)
            if gm is not None and gb is not None:
                d = (gm - gb).dropna()
                if len(d) and d.mean() > 0 and (d > 0).mean() >= 2 / 3: return 'PASS'
    return 'FAIL'
def R3():
    for l, c in VS:
        for m in ['det_vchg', 'det_vchg_tol']:
            g, s = gain(l, m, c), con(K(l, m, c), K(l, 'rand_' + m, c), 'seg_acc')
            if g is not None and len(g) and g.mean() > 0 and (g > 0).mean() >= 2 / 3 and s.mean() >= 0: return 'PASS'
    return 'FAIL'
out.append(tab([('R1 label-free verb-change detector recovers >=50% of the verb-change oracle gain (>=2/3 settings positive)', R1()),
                ('R2 verb-change target beats boundary target, same architecture (>=2/3 settings)', R2()),
                ('R3 verb-change detector beats random resets at its own rate, seg not worse', R3())], ['rule', 'result']))
txt = '\n'.join(out); print(txt)
if not arg: open(f"{OUT}/REPORT5.md", 'w').write(txt); print(f'\nwritten {OUT}/REPORT5.md')
