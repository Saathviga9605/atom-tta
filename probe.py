"""Gradient-alignment probe: is the label-free SSL update on a sample aligned with the true supervised update?
Compares action units vs fixed windows vs single clips. Labels used ONLY for measurement; the model is never updated."""
import os, argparse, numpy as np, torch, torch.nn.functional as F
from common import *
from dataset import stream
from model import TSM, bn_layers, StatHook
ap = argparse.ArgumentParser()
ap.add_argument('--src', default='D1'); ap.add_argument('--tgt', default='D2')
ap.add_argument('--k', type=int, default=4); ap.add_argument('--lam', type=float, default=0.1); ap.add_argument('--max_units', type=int, default=500); ap.add_argument('--loss', default='align', choices=['align', 'pl'])
A = ap.parse_args(); T = 8; torch.manual_seed(0)
ck = torch.load(f'{OUT}/src_{A.src}.pth', map_location='cpu')
model = TSM(ck['num_classes'], T, pretrained=False).cuda(); model.load_state_dict(ck['model']); model.eval()
BN = bn_layers(model)
for p in model.parameters(): p.requires_grad_(False)
params = [p for b in BN for p in (b.weight, b.bias)]
for p in params: p.requires_grad_(True)
hooks = [StatHook(b) for b in BN]; src = [(m.cuda(), v.cuda()) for m, v in torch.load(f'{OUT}/srcstats_{A.src}.pt')]
TIDX = [(i // 2) * 2 for i in range(T)]
def flat(loss): return torch.cat([g.flatten() for g in torch.autograd.grad(loss, params)])
def g_ssl(x):
    if A.loss == 'pl':
        l1 = model(x); lab = F.softmax(l1, 1).detach().mean(0).argmax().repeat(len(x)); return flat(F.cross_entropy(l1, lab))
    l2 = model(x[:, TIDX]); l1 = model(x)
    al = sum((h.mean - sm).abs().mean() + (h.var - sv).abs().mean() for h, (sm, sv) in zip(hooks, src))
    return flat(al + A.lam * (F.softmax(l1, 1) - F.softmax(l2, 1)).abs().sum(1).mean())
def g_sup(x, ys): return flat(F.cross_entropy(model(x), torch.tensor(ys).cuda()))
def cos(a, b): return float(F.cosine_similarity(a, b, dim=0))
def sub(xs, ys, k):
    if len(xs) <= k: return xs, ys
    i = np.linspace(0, len(xs) - 1, k).round().astype(int); return [xs[j] for j in i], [ys[j] for j in i]
R = {m: {'unit': [], 'window': [], 'single': []} for m in ['same', 'next']}
ACC = {'unit': [], 'window': [], 'single': []}
def pooled(x):
    with torch.no_grad(): return int(F.softmax(model(x), 1).mean(0).argmax())
recent, ux, uy, prev, nu = [], [], [], None, 0
for x, y, sid, vid, last in stream(A.tgt, 'test', T):
    x = x.unsqueeze(0).cuda(); recent = (recent + [(x, y)])[-A.k:]; ux.append(x); uy.append(y)
    if not last: continue
    xs, ys = sub(ux, uy, A.k); ux, uy = [], []
    U = torch.cat(xs); Wx = torch.cat([r[0] for r in recent]); Wy = [r[1] for r in recent]
    sup_u = g_sup(U, ys)
    pu = pooled(U); ACC['unit'] += [int(pu == yy) for yy in ys]
    pw = pooled(Wx); ACC['window'] += [int(pw == yy) for yy in Wy]
    ACC['single'] += [int(pooled(c) == yy) for c, yy in zip(xs, ys)]
    cur = {'unit': g_ssl(U), 'window': g_ssl(Wx), 'single': [g_ssl(c) for c in xs]}
    R['same']['unit'].append(cos(cur['unit'], sup_u))
    R['same']['window'].append(cos(cur['window'], g_sup(Wx, Wy)))
    R['same']['single'].append(np.mean([cos(g, g_sup(c, [yy])) for g, c, yy in zip(cur['single'], xs, ys)]))
    if prev is not None:   # does adapting on the previous sample help the NEXT action unit?
        R['next']['unit'].append(cos(prev['unit'], sup_u)); R['next']['window'].append(cos(prev['window'], sup_u))
        R['next']['single'].append(np.mean([cos(g, sup_u) for g in prev['single']]))
    prev = cur; nu += 1
    if nu % 100 == 0: print('units', nu, flush=True)
    if nu >= A.max_units: break
print(f'\n===== PSEUDO-LABEL ACCURACY  src={A.src} tgt={A.tgt}')
for s in ACC: print(f'{s:<6} | pseudo-label acc {100*np.mean(ACC[s]):.2f}%  (n={len(ACC[s])})')
print(f'\n===== GRADIENT ALIGNMENT  loss={A.loss}  src={A.src} tgt={A.tgt}  units={nu}  (cosine of SSL update with true supervised update)')
for m in ['same', 'next']:
    for s in ['unit', 'window', 'single']:
        v = np.array(R[m][s]); se = v.std() / np.sqrt(len(v))
        print(f'{m:>4} | {s:<6} | mean cos {v.mean():+.4f} +- {se:.4f} | frac positive {np.mean(v > 0):.2f}')
        append_csv(f'{OUT}/probe.csv', ['src', 'tgt', 'target', 'sample', 'mean_cos', 'sem', 'frac_pos', 'n'],
                   [A.src + ('_pl' if A.loss == 'pl' else ''), A.tgt, m, s, round(v.mean(), 5), round(se, 5), round(np.mean(v > 0), 3), len(v)])
print('PROBE DONE')
