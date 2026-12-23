"""Build results/vlm/REPORT.md from vlm_tta.csv + vlm_probe.csv."""
import os, sys, numpy as np, pandas as pd
W = f"/storage_server/{os.environ['USER']}/atom"; OUT = f"{W}/results/vlm"
RP = sys.argv[1] if len(sys.argv) > 1 else f"{OUT}/vlm_tta.csv"; PP = f"{OUT}/vlm_probe.csv"
df = pd.read_csv(RP); out = []
def K(loss='none', sched='clip', anchor=-1.0, mode='', reset=0, cache=0, cu=0):
    return f"{loss}|{sched}|a{float(anchor):g}{mode if float(anchor) >= 0 else ''}|r{int(reset)}|c{int(cache)}{int(cu)}"
df['mkey'] = [K(r.loss, r.sched, r.anchor, r.anchor_mode, r.reset, r.cache, r.cache_unit) for r in df.itertuples()]
SET = ['model', 'src', 'stream']; ev = df[df.stream != 'D1']
out.append('# VLM test-time adaptation on EPIC streams\n')
out.append('## 1. Source accuracy (no adaptation): zero-shot (zs) and linear probe on D1 (lp)\n')
s = df[(df.mkey == K())].pivot_table(index=['model', 'src'], columns='stream', values=['clip_acc', 'seg_acc']).round(2)
out.append(s.to_markdown() + '\n')
out.append('## 2. Best label-free adaptation per setting vs source (clip accuracy)\n')
rows = []
for k, d in ev[ev.loss != 'sup'].groupby(SET):
    src = d[d.mkey == K()]
    if not len(src): continue
    b = d.sort_values('clip_acc').iloc[-1]; s0 = src.iloc[0]
    rows.append(list(k) + [s0.clip_acc, b.mkey + f' lr={b.lr:g}', b.clip_acc, round(b.clip_acc - s0.clip_acc, 2), round(b.seg_acc - s0.seg_acc, 2)])
t2 = pd.DataFrame(rows, columns=SET + ['source', 'best_config', 'best', 'd_clip', 'd_seg']); out.append(t2.to_markdown(index=False) + '\n')
out.append(f"Settings where best label-free TTA beats source by >=0.5 clip: **{int((t2.d_clip >= 0.5).sum())}/{len(t2)}**\n")
def contrast(a, b, metric='clip_acc', streams=None):
    d = ev if streams is None else ev[ev.stream.isin(streams)]
    t = d[d.mkey.isin([a, b])].groupby(SET + ['mkey'])[metric].max().unstack()
    if a not in t or b not in t: return 'n/a'
    x = (t[a] - t[b]).dropna(); return f"{x.mean():+.2f} (positive in {int((x > 0).sum())}/{len(x)})"
C = [('Per action unit vs per clip (entropy)', K('ent', 'au'), K('ent', 'clip')),
     ('Per action unit vs fixed window (entropy)', K('ent', 'au'), K('ent', 'window')),
     ('Per action unit vs per clip (pseudo-label)', K('pl', 'au'), K('pl', 'clip')),
     ('Per action unit vs fixed window (pseudo-label)', K('pl', 'au'), K('pl', 'window')),
     ('Action-pooled PL vs clip PL (per clip)', K('plau', 'clip'), K('pl', 'clip')),
     ('Action-pooled PL vs clip PL (per unit)', K('plau', 'au'), K('pl', 'au')),
     ('Anchor@action vs anchor@fixed (entropy)', K('ent', 'clip', 0.5, 'au'), K('ent', 'clip', 0.5, 'fixed')),
     ('Anchor@action vs anchor@fixed (PL)', K('pl', 'clip', 0.5, 'au'), K('pl', 'clip', 0.5, 'fixed')),
     ('Anchor@action vs no anchor (entropy)', K('ent', 'clip', 0.5, 'au'), K('ent', 'clip')),
     ('Reset every 500 vs no reset (entropy)', K('ent', 'clip', reset=500), K('ent', 'clip')),
     ('Unit cache vs clip cache (TDA-style, training-free)', K(cache=1, cu=1), K(cache=1)),
     ('Clip cache vs source', K(cache=1), K())]
out.append('## 3. Key contrasts (each method at its best lr per setting; mean difference over settings)\n')
out.append(pd.DataFrame([(n, contrast(a, b), contrast(a, b, streams=['rec'])) for n, a, b in C], columns=['contrast', 'all streams', 'long recurring stream']).to_markdown(index=False) + '\n')
out.append('## 4. Perfect-signal upper bound (true labels, causal); metric = first-clip accuracy of each new action\n')
out.append(pd.DataFrame([(n, contrast(a, b, 'first_acc')) for n, a, b in [('unit vs clip', K('sup', 'au'), K('sup', 'clip')), ('unit vs window', K('sup', 'au'), K('sup', 'window'))]], columns=['contrast', 'first-clip acc diff']).to_markdown(index=False) + '\n')
out.append('## 5. Drift on the long recurring stream (accuracy last quarter minus first quarter, best lr)\n')
r = ev[ev.stream == 'rec'].copy(); r['drift'] = r.q4 - r.q1
keys = {'source': K(), 'entropy, no protection': K('ent', 'clip'), 'entropy + anchor@action': K('ent', 'clip', 0.5, 'au'),
        'entropy + anchor@fixed': K('ent', 'clip', 0.5, 'fixed'), 'entropy + reset': K('ent', 'clip', reset=500), 'PL, no protection': K('pl', 'clip'),
        'PL + anchor@action': K('pl', 'clip', 0.5, 'au'), 'PL + reset': K('pl', 'clip', reset=500), 'clip cache': K(cache=1), 'unit cache': K(cache=1, cu=1)}
rows = []
for name, k in keys.items():
    d = r[r.mkey == k]
    if len(d): b = d.loc[d.groupby(['model', 'src']).clip_acc.idxmax()]; rows.append((name, round(b.clip_acc.mean(), 2), round(b.q1.mean(), 2), round(b.q4.mean(), 2), round(b.drift.mean(), 2)))
out.append(pd.DataFrame(rows, columns=['method', 'mean acc', 'first quarter', 'last quarter', 'drift']).to_markdown(index=False) + '\n')
if os.path.exists(PP):
    out.append('## 6. Gradient probe: cosine(label-free update, true supervised update of the NEXT action unit)\n')
    p = pd.read_csv(PP); out.append(p.pivot_table(index=['model', 'src', 'stream', 'loss'], columns='sample', values='mean_cos').round(4).to_markdown() + '\n')
txt = '\n'.join(out); print(txt)
if len(sys.argv) == 1: open(f"{OUT}/REPORT.md", 'w').write(txt); print(f'\nwritten {OUT}/REPORT.md')
