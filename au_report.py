"""REPORT_AU.md: action-unit TTA on official ViTTA components, with bug checks."""
import os, sys, glob, json, numpy as np, pandas as pd
W = f"/storage_server/{os.environ['USER']}/atom"; AU = sys.argv[1] if len(sys.argv) > 1 else f"{W}/results/epic/au"
R = [json.load(open(f)) for f in sorted(glob.glob(f"{AU}/[DE]*.json"))]
df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, list)} for r in R]); df.to_csv(f"{AU}/au_runs.csv", index=False)
def get(t, c, lr=None): return [r for r in R if r['tgt'] == t and r['cond'] == c and (lr is None or r['lr'] == lr)]
def best_lr(t, c):
    by = {}
    for r in get(t, c): by.setdefault(r['lr'], []).append(r['clip_acc'])
    return max(by, key=lambda l: np.mean(by[l])) if by else None
def perseg(t, c, key, lr):
    d = {}
    for r in get(t, c, lr):
        for s, v in zip(r['sids'], r[key]): d.setdefault(s, []).append(v)
    return {s: float(np.mean(v)) for s, v in d.items()}
def paired(t, a, b, key):
    la, lb = best_lr(t, a), best_lr(t, b)
    if la is None or lb is None: return None
    X, Y = perseg(t, a, key, la), perseg(t, b, key, lb); s = sorted(set(X) & set(Y))
    if not s: return None
    d = np.array([X[i] - Y[i] for i in s]) * 100; r = np.random.RandomState(0); bs = [d[r.randint(0, len(d), len(d))].mean() for _ in range(2000)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
def f(x): return 'n/a' if x is None else f"{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]"
TG = sorted(df.tgt.unique()) if len(df) else []; out = ['# Action-unit TTA on official ViTTA components (EPIC, TSM-SSv2 source D1)\n']
tr = df[df.cond == 'clip'].head(1)
out.append(f"Trained: BN affine only via official freeze_except_bn/collect_bn_params ({int(tr.n_param_tensors.iloc[0]) if len(tr) else '?'} tensors, {int(tr.n_trainable.iloc[0]) if len(tr) else '?'} params), Adam. "
           "Loss: official BNFeatureHook l1 alignment to source BN stats (EMA momentum 0.1) + 0.1 x official prediction consistency (2nd view = half frame rate). "
           "BN layers in EVAL mode (normalise with source stats; only gamma/beta adapt), except 'norm' = train-mode BN reference. Same for all conditions: predict before update; EMA starts at current stats after a restart; 2nd view does not move stats; source stats frozen copy.\n")
out.append('## 1. All runs (mean over seeds)\n')
out.append(df.groupby(['tgt', 'cond', 'lr'])[['clip_acc', 'seg_acc', 'first_acc', 'n_restart', 'n_updates']].mean().round(2).to_markdown() + '\n')
C = [('au', 'clip', 'MAIN: action unit vs official per-clip'), ('au', 'shuffled', 'BUG CHECK: true vs shuffled boundaries (same count)'), ('au', 'fixed', 'action unit vs fixed window'),
     ('au_end', 'clip', 'old design (update at unit end) vs per-clip'), ('clip', 'source', 'per-clip ViTTA vs source'), ('norm', 'source', 'BN train mode only vs source'),
     ('sup_clip', 'source', 'POSITIVE CONTROL: supervised per clip vs source'), ('sup_au', 'source', 'POSITIVE CONTROL: supervised per unit vs source')]
for t in TG:
    out.append(f'## 2. {t}: paired differences, each condition at its best lr (95% bootstrap CI over segments)\n')
    out.append(pd.DataFrame([(n, f(paired(t, a, b, 'segclip')), f(paired(t, a, b, 'seg_ok')), f(paired(t, a, b, 'first_ok'))) for a, b, n in C],
                            columns=['contrast', 'clip acc', 'segment acc', 'first-clip acc (no leakage)']).to_markdown(index=False) + '\n')
def lo(t, a, b, k): x = paired(t, a, b, k); return None if x is None else x[1]
def hi(t, a, b, k): x = paired(t, a, b, k); return None if x is None else x[2]
def allv(v): return len(v) > 0 and all(x is not None for x in v)
pc = [lo(t, 'sup_au', 'source', 'first_ok') for t in TG]; pc2 = [lo(t, 'sup_clip', 'source', 'first_ok') for t in TG]
h_lo = [lo(t, 'au', 'clip', 'segclip') for t in TG]; h_hi = [hi(t, 'au', 'clip', 'segclip') for t in TG]; b_lo = [lo(t, 'au', 'shuffled', 'segclip') for t in TG]
main = 'n/a'
if allv(h_lo): main = 'AU BETTER than per-clip (CI > 0 on all targets)' if all(x > 0 for x in h_lo) else ('AU WORSE than per-clip (CI < 0 on all targets): negative result confirmed on official code' if all(x < 0 for x in h_hi) else 'NO CLEAR DIFFERENCE between AU and per-clip')
out.append('## 3. Verdict\n')
out.append(pd.DataFrame([('P1 positive control: supervised per-UNIT updates beat source (first-clip, CI > 0, all targets)', 'PASS' if allv(pc) and all(x > 0 for x in pc) else 'FAIL'),
                         ('P2 positive control: supervised per-CLIP updates beat source (first-clip, CI > 0, all targets)', 'PASS' if allv(pc2) and all(x > 0 for x in pc2) else 'FAIL'),
                         ('B1 true boundaries differ from shuffled (CI > 0, all targets)', 'YES' if allv(b_lo) and all(x > 0 for x in b_lo) else 'NO'),
                         ('MAIN action unit vs official per-clip ViTTA', main)], columns=['check', 'result']).to_markdown(index=False) + '\n')
out.append('How to read: if P1 FAILS, the unit plumbing is broken and nothing else should be trusted. If P1 PASSES, the label-free comparisons are trustworthy.\n')
txt = '\n'.join(out); print(txt); open(f"{AU}/REPORT_AU.md", 'w').write(txt); print('written', f"{AU}/REPORT_AU.md")
