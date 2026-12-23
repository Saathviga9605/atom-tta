"""Online TTA on frozen video-language features over EPIC streams. Adapts class prototypes + bias. Resumable."""
import os, sys, csv, time, argparse, traceback, numpy as np, torch, torch.nn.functional as F
W = f"/storage_server/{os.environ['USER']}/atom"; FD = f"{W}/results/vlm/feats"; OUT = f"{W}/results/vlm"
ap = argparse.ArgumentParser(); ap.add_argument('--selftest', action='store_true'); A = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; NC = 8
HDR = ['model', 'src', 'stream', 'loss', 'sched', 'lr', 'anchor', 'anchor_mode', 'reset', 'cache', 'cache_unit',
       'clip_acc', 'seg_acc', 'first_acc', 'q1', 'q4', 'n_updates', 'n_clips', 'seconds']
PHDR = ['model', 'src', 'stream', 'loss', 'sample', 'mean_cos', 'sem', 'n']
DEF = dict(loss='none', sched='clip', lr=0.0, anchor=-1.0, anchor_mode='au', reset=0, cache=0, cache_unit=0)
LRS = [1e-4, 1e-3, 1e-2]
def grid():
    yield dict(loss='none'); yield dict(loss='none', cache=1); yield dict(loss='none', cache=1, cache_unit=1)
    for lr in LRS:
        for loss in ['ent', 'pl']:
            for sched in ['clip', 'window', 'au']: yield dict(loss=loss, sched=sched, lr=lr)
            yield dict(loss=loss, sched='clip', lr=lr, anchor=0.5, anchor_mode='au')
            yield dict(loss=loss, sched='clip', lr=lr, anchor=0.5, anchor_mode='fixed')
            yield dict(loss=loss, sched='clip', lr=lr, reset=500)
        yield dict(loss='plau', sched='clip', lr=lr); yield dict(loss='plau', sched='au', lr=lr)
        yield dict(loss='plau', sched='clip', lr=lr, anchor=0.5, anchor_mode='au')
        for sched in ['clip', 'window', 'au']: yield dict(loss='sup', sched=sched, lr=lr)
def ent_of(p): return float(-(p * p.clamp_min(1e-8).log()).sum())
def run(X, y, S, L, W0, b0, loss='none', sched='clip', lr=0.0, anchor=-1.0, anchor_mode='au', reset=0, cache=0, cache_unit=0,
        k=4, anchor_k=3, K=3, beta=5.0, cache_w=2.0):
    Wt = W0.clone().requires_grad_(True); bt = b0.clone().requires_grad_(True)
    opt = torch.optim.SGD([Wt, bt], lr=lr, momentum=0.9) if loss != 'none' else None
    lgf = lambda xb: 100 * xb @ F.normalize(Wt, dim=-1).T + bt
    n = len(y); correct = np.zeros(n, bool); first = []; segp, segy = {}, {}
    buf, bufy, unit, unity = [], [], [], []; pool = None; ufeat = None; prev = None; upd = 0; Cf = [[] for _ in range(NC)]
    def step(xb, yb, plab=None):
        nonlocal upd
        lg = lgf(xb)
        if loss == 'ent': p = lg.softmax(1); l = -(p * lg.log_softmax(1)).sum(1).mean()
        elif loss == 'pl': l = F.cross_entropy(lg, lg.detach().argmax(1))
        elif loss == 'plau': l = F.cross_entropy(lg, torch.full((len(xb),), int(plab), device=dev, dtype=torch.long))
        else: l = F.cross_entropy(lg, torch.tensor(np.asarray(yb), device=dev, dtype=torch.long))
        opt.zero_grad(); l.backward(); opt.step(); upd += 1
    def ins(f, lab, e):
        c = Cf[lab]
        if len(c) < K: c.append((f, e))
        else:
            j = max(range(K), key=lambda t: c[t][1])
            if e < c[j][1]: c[j] = (f, e)
    t0 = time.time()
    for i in range(n):
        x = X[i:i + 1]; new = S[i] != prev
        if new: pool = None; unit, unity = [], []; ufeat = x[0].clone()
        else: ufeat = ufeat + x[0]
        with torch.no_grad():
            lg = lgf(x)
            if cache and any(len(c) for c in Cf):
                Cm = torch.stack([f for c in Cf for f, _ in c]); Lb = torch.tensor([j for j, c in enumerate(Cf) for _ in c], device=dev)
                lg = lg + cache_w * (torch.exp(-beta * (1 - x @ Cm.T)) @ F.one_hot(Lb, NC).float())
            pr = lg.softmax(1)[0]
        pred = int(lg.argmax(1)); correct[i] = pred == y[i]
        if new: first.append(pred == y[i])
        segp[S[i]] = segp.get(S[i], 0) + pr.cpu(); segy[S[i]] = y[i]
        pool = pr.detach() if pool is None else pool + pr.detach()
        if cache and not cache_unit: ins(x[0].detach(), pred, ent_of(pr))
        if cache and cache_unit and L[i]: pp = pool / pool.sum(); ins(F.normalize(ufeat, dim=0), int(pp.argmax()), ent_of(pp))
        if opt is not None:
            if sched == 'clip': step(x, [y[i]], pool.argmax() if loss == 'plau' else None)
            elif sched == 'window':
                buf.append(x); bufy.append(y[i])
                if len(buf) == k: step(torch.cat(buf), bufy); buf, bufy = [], []
            else:
                unit.append(x); unity.append(y[i])
                if L[i]: step(torch.cat(unit), unity, pool.argmax())
        if opt is not None and anchor >= 0 and ((anchor_mode == 'au' and L[i]) or (anchor_mode == 'fixed' and (i + 1) % anchor_k == 0)):
            with torch.no_grad(): Wt.mul_(anchor).add_(W0, alpha=1 - anchor); bt.mul_(anchor).add_(b0, alpha=1 - anchor)
        if opt is not None and reset and (i + 1) % reset == 0:
            with torch.no_grad(): Wt.copy_(W0); bt.copy_(b0)
        prev = S[i]
    q = max(n // 4, 1)
    seg = np.mean([int(int(segp[s].argmax()) == segy[s]) for s in segp])
    return dict(clip_acc=round(100 * correct.mean(), 2), seg_acc=round(100 * seg, 2), first_acc=round(100 * np.mean(first), 2),
                q1=round(100 * correct[:q].mean(), 2), q4=round(100 * correct[-q:].mean(), 2), n_updates=upd, n_clips=n, seconds=round(time.time() - t0, 1))
def probe(X, y, S, L, W0, b0, k=4, max_units=600):
    Wp = W0.clone().requires_grad_(True); bp = b0.clone().requires_grad_(True)
    lgf = lambda xb: 100 * xb @ F.normalize(Wp, dim=-1).T + bp
    def g(fn): gw, gb = torch.autograd.grad(fn(), [Wp, bp]); return torch.cat([gw.flatten(), gb])
    def L_ent(xb): lg = lgf(xb); p = lg.softmax(1); return -(p * lg.log_softmax(1)).sum(1).mean()
    def L_pl(xb): lg = lgf(xb); return F.cross_entropy(lg, lg.detach().argmax(1))
    def L_plau(xb): lg = lgf(xb); return F.cross_entropy(lg, lg.detach().softmax(1).mean(0).argmax().repeat(len(xb)))
    units, cur = [], []
    for i in range(len(y)):
        cur.append(i)
        if L[i]: units.append(cur); cur = []
    units = units[:max_units]; res = {(a, s): [] for a in ['ent', 'pl', 'plau'] for s in ['unit', 'window', 'single']}
    cs = lambda a, b: float(F.cosine_similarity(a, b, dim=0))
    for up, un in zip(units[:-1], units[1:]):
        sup = g(lambda: F.cross_entropy(lgf(X[un]), torch.tensor(np.asarray(y)[un], device=dev, dtype=torch.long)))
        win = list(range(max(0, up[-1] - k + 1), up[-1] + 1))
        for a, fn in [('ent', L_ent), ('pl', L_pl), ('plau', L_plau)]:
            res[(a, 'unit')].append(cs(g(lambda: fn(X[up])), sup)); res[(a, 'window')].append(cs(g(lambda: fn(X[win])), sup))
            res[(a, 'single')].append(float(np.mean([cs(g(lambda j=j: fn(X[[j]])), sup) for j in up])))
    return {kk: (float(np.mean(v)), float(np.std(v) / np.sqrt(max(len(v), 1))), len(v)) for kk, v in res.items()}
def load(model, dom, split): return np.load(f"{FD}/{model}_{dom}_{split}.npz", allow_pickle=True)
def text(model):
    T = torch.tensor(np.load(f"{FD}/text_{model}.npz", allow_pickle=True)['T']).float()
    return F.normalize(F.normalize(T, dim=-1).mean(0), dim=-1).to(dev)
def make_stream(model, name):
    parts = {'D1': ['D1'], 'D2': ['D2'], 'D3': ['D3'], 'rec': ['D2', 'D3'] * 3}[name]; Xs, ys, ss, ls = [], [], [], []
    for i, dom in enumerate(parts):
        d = load(model, dom, 'test'); Xs.append(d['X']); ys.append(d['y']); ss.append(d['sid'] + i * 100000); ls.append(d['last'])
    X = F.normalize(torch.tensor(np.concatenate(Xs)).float(), dim=-1).to(dev)
    return X, np.concatenate(ys), np.concatenate(ss), np.concatenate(ls)
def source(model, kind):
    W0 = text(model); b0 = torch.zeros(NC, device=dev)
    if kind == 'zs': return W0, b0
    d = load(model, 'D1', 'train'); X = F.normalize(torch.tensor(d['X']).float(), dim=-1).to(dev); yy = torch.tensor(d['y']).long().to(dev)
    Wp = W0.clone().requires_grad_(True); bp = b0.clone().requires_grad_(True); o = torch.optim.Adam([Wp, bp], lr=1e-3, weight_decay=1e-4)
    for _ in range(300): o.zero_grad(); F.cross_entropy(100 * X @ F.normalize(Wp, dim=-1).T + bp, yy).backward(); o.step()
    return Wp.detach(), bp.detach()
def keyof(model, src, stream, cfg): c = {**DEF, **cfg}; return '|'.join(str(x) for x in [model, src, stream] + [c[h] for h in HDR[3:11]])
def writer(path, hdr):
    new = not os.path.exists(path); f = open(path, 'a', newline=''); w = csv.writer(f)
    if new: w.writerow(hdr); f.flush()
    return f, w
if A.selftest:
    torch.manual_seed(0); n, D = 400, 64; X = F.normalize(torch.randn(n, D), dim=-1).to(dev); y = np.random.randint(0, NC, n)
    lens = np.random.randint(1, 6, n); S = np.repeat(np.arange(n), lens)[:n]; L = np.r_[S[1:] != S[:-1], True]
    W0 = F.normalize(torch.randn(NC, D), dim=-1).to(dev); b0 = torch.zeros(NC, device=dev)
    f, w = writer(f"{OUT}/selftest_tta.csv", HDR)
    for cfg in grid():
        c = {**DEF, **cfg}; r = run(X, y, S, L, W0, b0, **c); w.writerow(['selftest', 'zs', 'rec'] + [c[h] for h in HDR[3:11]] + [r[h] for h in HDR[11:]])
    f.close(); pr = probe(X, y, S, L, W0, b0, max_units=30); print('probe ok', len(pr))
    print('SELFTEST SWEEP OK', len(list(grid())), 'configs'); raise SystemExit(0)
done = set()
RP = f"{OUT}/vlm_tta.csv"
if os.path.exists(RP):
    import pandas as pd
    for _, r in pd.read_csv(RP).iterrows(): done.add('|'.join(str(r[h]) for h in HDR[:11]))
f, w = writer(RP, HDR); pf, pw = writer(f"{OUT}/vlm_probe.csv", PHDR)
MODELS = [m for m in ['clip_b16', 'clip_l14', 'xclip'] if os.path.exists(f"{FD}/text_{m}.npz")]
print('models with features:', MODELS, flush=True)
for model in MODELS:
    for src in ['zs', 'lp']:
        try: W0, b0 = source(model, src)
        except Exception: traceback.print_exc(); continue
        for st in ['D1', 'D2', 'D3', 'rec']:
            try: X, y, S, L = make_stream(model, st)
            except Exception: traceback.print_exc(); continue
            cfgs = [dict(loss='none')] if st == 'D1' else list(grid())
            for cfg in cfgs:
                c = {**DEF, **cfg}; key = keyof(model, src, st, cfg)
                if key in done: continue
                try:
                    r = run(X, y, S, L, W0, b0, **c)
                    w.writerow([model, src, st] + [c[h] for h in HDR[3:11]] + [r[h] for h in HDR[11:]]); f.flush()
                    print(model, src, st, cfg, '->', r['clip_acc'], r['seg_acc'], r['first_acc'], flush=True)
                except Exception: print('FAILED', model, src, st, cfg); traceback.print_exc()
            if st in ['D2', 'rec']:
                try:
                    for (a, s), (mu, se, nn) in probe(X, y, S, L, W0, b0).items(): pw.writerow([model, src, st, a, s, round(mu, 5), round(se, 5), nn])
                    pf.flush()
                except Exception: print('PROBE FAILED', model, src, st); traceback.print_exc()
f.close(); pf.close(); print('VLM SWEEP DONE')
