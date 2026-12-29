"""REPORT7.md: fixing detector false alarms (lower rate, persistence, drift gate)."""
import os, sys, glob, numpy as np, pandas as pd
W = os.environ.get('ATOM_W', f"/storage_server/{os.environ['USER']}/atom"); OUT = f"{W}/results/vlm"; arg = sys.argv[1:]
df = pd.concat([pd.read_csv(f) for f in (arg[:1] or sorted(glob.glob(f"{OUT}/vlm_tta7_s*.csv")))], ignore_index=True)
dq = pd.concat([pd.read_csv(f) for f in (arg[1:2] or sorted(glob.glob(f"{OUT}/vlm_det7_s*.csv")))], ignore_index=True); SET = ['model', 'src', 'stream']
def K(loss, mode='none', reset='w'): return f"{loss}|{reset}|{mode}"
df['key'] = [K(r.loss, r.mode, r.reset) for r in df.itertuples()]
B = {m: df.groupby(SET + ['key', 'lr'])[m].mean().reset_index().groupby(SET + ['key'])[m].max().unstack() for m in ['clip_acc', 'seg_acc']}
NR = df.groupby(['key']).n_reset.mean()
def con(a, b, m='clip_acc'):
    t = B[m]; return (t[a] - t[b]).dropna() if a in t and b in t else None
def fmt(x):
    if x is None or not len(x): return 'n/a'
    r = np.random.RandomState(0); bs = [r.choice(x.values, len(x)).mean() for _ in range(2000)]
    return f"{x.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] ({int((x > 0).sum())}/{len(x)})"
def lo(x):
    if x is None or not len(x): return -99
    r = np.random.RandomState(0); return np.percentile([r.choice(x.values, len(x)).mean() for _ in range(2000)], 2.5)
def tab(rows, cols): return pd.DataFrame(rows, columns=cols).to_markdown(index=False) + '\n'
L2 = ['ent', 'pl']; modes = [m for m in dq['mode'].unique()]; SRC = K('none', reset='-')
def g(l, m, rs='w', met='clip_acc'): return con(K(l, m, rs), K(l, 'rand_' + m, rs), met)
out = [f'# Sweep 7: fixing detector false alarms\n\n{df.groupby(SET).ngroups} settings, no cache, full classifier reset. Each variant vs random resets at its own count with the same gate. Recovery = gain / verb-change-oracle gain (no gate).\n']
out.append('## 1. Detection quality of each variant (target streams, mean over settings)\n')
out.append(dq.groupby('mode')[['n_fire', 'prec', 'prec1', 'rec1', 'fa_rate']].mean().round(1).to_markdown() + '\n')
for l in L2:
    ref = g(l, 'vchg'); rows = []
    for m in ['oracle', 'vchg'] + sorted(x for x in modes if x not in ('oracle', 'vchg')):
        for rs in ['w', 'wg']:
            x = g(l, m, rs)
            if x is None or not len(x): continue
            rec = x.mean() / ref.mean() if ref is not None and ref.mean() > 0 else np.nan
            rows.append((m, 'gate' if rs == 'wg' else '-', round(NR.get(K(l, m, rs), np.nan), 0), fmt(x), fmt(g(l, m, rs, 'seg_acc')), fmt(con(K(l, m, rs), SRC)), round(rec, 2)))
    out.append(f'## 2{"a" if l == "ent" else "b"}. {l}: each variant vs random resets at its own count\n')
    out.append(tab(rows, ['boundaries', 'gate', 'resets done', 'vs own random (clip)', 'vs own random (seg)', 'vs source (clip)', 'recovery']))
out.append('## 3. Best label-free variant per loss (by mean gain over own random)\n')
rows = []
for l in L2:
    ref = g(l, 'vchg'); cand = []
    for m in modes:
        if m in ('oracle', 'vchg'): continue
        for rs in ['w', 'wg']:
            x = g(l, m, rs)
            if x is not None and len(x): cand.append((x.mean(), m, rs, x))
    if cand:
        mu, m, rs, x = max(cand, key=lambda t: t[0]); rows.append((l, m, 'gate' if rs == 'wg' else '-', fmt(x), fmt(g(l, m, rs, 'seg_acc')), round(mu / ref.mean(), 2) if ref is not None and ref.mean() > 0 else 'n/a'))
out.append(tab(rows, ['loss', 'variant', 'gate', 'vs own random (clip)', 'vs own random (seg)', 'recovery']))
out.append('## 4. Decision rules (label-free variants only; any loss)\n')
def anyv(cond):
    for l in L2:
        ref = g(l, 'vchg')
        for m in modes:
            if m in ('oracle', 'vchg'): continue
            for rs in ['w', 'wg']:
                x = g(l, m, rs)
                if x is not None and len(x) and cond(x, g(l, m, rs, 'seg_acc'), ref): return f'PASS ({l}, {m}, {"gate" if rs == "wg" else "no gate"})'
    return 'FAIL'
out.append(tab([('R1 beats random at its own count, CI excludes 0, seg not worse', anyv(lambda x, s, r: lo(x) > 0 and s.mean() >= 0)),
                ('R2 recovers >=50% of the verb-change oracle gain, >=2/3 settings positive', anyv(lambda x, s, r: r is not None and r.mean() > 0 and x.mean() / r.mean() >= 0.5 and (x > 0).mean() >= 2 / 3)),
                ('R3 does not hurt: >=0 vs own random in >=2/3 settings and seg >= 0', anyv(lambda x, s, r: (x >= 0).mean() >= 2 / 3 and s.mean() >= 0))], ['rule', 'result']))
txt = '\n'.join(out); print(txt)
if not arg: open(f"{OUT}/REPORT7.md", 'w').write(txt); print(f'\nwritten {OUT}/REPORT7.md')
