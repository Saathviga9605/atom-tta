"""REPORT6.md: why do online detectors lose to random? decomposition into hits / false alarms / misses / caught."""
import os, sys, glob, numpy as np, pandas as pd
W = os.environ.get('ATOM_W', f"/storage_server/{os.environ['USER']}/atom"); OUT = f"{W}/results/vlm"; arg = sys.argv[1:]
df = pd.concat([pd.read_csv(f) for f in (arg[:1] or sorted(glob.glob(f"{OUT}/vlm_tta6_s*.csv")))], ignore_index=True)
dq = pd.concat([pd.read_csv(f) for f in (arg[1:2] or sorted(glob.glob(f"{OUT}/vlm_diag6_s*.csv")))], ignore_index=True); SET = ['model', 'src', 'stream']
def K(loss, mode='none', reset='w'): return f"{loss}|{reset}|{mode}"
df['key'] = [K(r.loss, r.mode, r.reset) for r in df.itertuples()]
B = {m: df.groupby(SET + ['key', 'lr'])[m].mean().reset_index().groupby(SET + ['key'])[m].max().unstack() for m in ['clip_acc', 'seg_acc']}
def con(a, b, m='clip_acc'):
    t = B[m]; return (t[a] - t[b]).dropna() if a in t and b in t else None
def fmt(x):
    if x is None or not len(x): return 'n/a'
    r = np.random.RandomState(0); bs = [r.choice(x.values, len(x)).mean() for _ in range(2000)]
    return f"{x.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] ({int((x > 0).sum())}/{len(x)})"
def tab(rows, cols): return pd.DataFrame(rows, columns=cols).to_markdown(index=False) + '\n'
DETS = ['pred', 'pcls', 'det_bnd', 'det_vchg']; PARTS = ['hit', 'fa', 'caught', 'miss']; L2 = ['ent', 'pl']
def g(l, m, met='clip_acc'): return con(K(l, m), K(l, 'rand_' + m), met)
out = [f'# Sweep 6: why do online detectors lose to random resets?\n\n{df.groupby(SET).ngroups} settings, no cache, full classifier reset. Each part vs random resets at its own count. hit/fa = detector resets near (+-1) / away from a true boundary; caught/miss = true boundaries the detector did / did not find (reset at the exact oracle time).\n']
out.append('## 1. Value of each part (clip | seg vs own random)\n')
out.append(tab([(l, d, *[f"{fmt(g(l, f'{d}:{p}'))} / seg {fmt(g(l, f'{d}:{p}', 'seg_acc')).split(' [')[0]}" for p in PARTS]) for l in L2 for d in ['oracle'] + DETS if d != 'oracle'] +
               [(l, 'oracle (all)', fmt(g(l, 'oracle')), '', '', '') for l in L2], ['loss', 'detector'] + PARTS))
out.append('## 2. Are the missed boundaries the valuable ones? (gain of miss minus gain of caught, both vs own random)\n')
rows = []
for l in L2:
    for d in DETS:
        a, b = g(l, f'{d}:miss'), g(l, f'{d}:caught'); rows.append((l, d, fmt((a - b).dropna() if a is not None and b is not None else None)))
out.append(tab(rows, ['loss', 'detector', 'miss gain - caught gain']))
out.append('## 3. What do caught / missed / false-alarm points look like? (dx = feature change from previous clip, 1 - cos)\n')
out.append(dq.groupby('det')[['n_fire', 'n_hit', 'n_fa', 'n_caught', 'n_miss', 'dx_caught', 'dx_miss', 'dx_fa', 'dx_nonboundary', 'vchg_share_caught', 'vchg_share_miss']].mean().round(3).to_markdown() + '\n')
out.append('## 4. Readout\n')
def frac(cond): v = [cond(l, d) for l in L2 for d in DETS]; v = [x for x in v if x is not None]; return f"{sum(v)}/{len(v)}"
def fa_harm(l, d): x = g(l, f'{d}:fa'); return None if x is None or not len(x) else bool(x.mean() < 0)
def miss_more(l, d):
    a, b = g(l, f'{d}:miss'), g(l, f'{d}:caught'); return None if a is None or b is None else bool((a - b).dropna().mean() > 0)
def hit_pos(l, d): x = g(l, f'{d}:hit'); return None if x is None or not len(x) else bool(x.mean() > 0)
out.append(tab([('E1 missed boundaries worth more than caught ones (detector x loss)', frac(miss_more)),
                ('E2 false alarms worse than random resets', frac(fa_harm)),
                ('E3 detector hits (+-1) better than random resets', frac(hit_pos))], ['explanation', 'holds in']))
txt = '\n'.join(out); print(txt)
if not arg: open(f"{OUT}/REPORT6.md", 'w').write(txt); print(f'\nwritten {OUT}/REPORT6.md')
