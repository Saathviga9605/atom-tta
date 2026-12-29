"""Sweep 4 (Step A): what makes a reset point useful? timing, recall, precision, boundary type, reset-state ablation. All resets alpha=0."""
import os, csv, time, argparse, traceback, numpy as np, torch, torch.nn.functional as F
W = f"/storage_server/{os.environ['USER']}/atom"; FD = f"{W}/results/vlm/feats"; OUT = f"{W}/results/vlm"
ap = argparse.ArgumentParser(); ap.add_argument('--selftest', action='store_true'); ap.add_argument('--shard', type=int, default=-1); A = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; NC = 8; torch.set_num_threads(1)
HDR = ['model', 'src', 'stream', 'loss', 'lr', 'cache', 'reset', 'mode', 'param', 'seed',
       'clip_acc', 'seg_acc', 'first_acc', 'n_reset', 'b_prec', 'b_rec', 'b_rec1', 'n_clips', 'seconds']
def ent_of(p): return float(-(p * p.clamp_min(1e-8).log()).sum())
def masks(L, y):
    n = len(L); T = np.zeros(n, bool); T[1:] = L[:-1].astype(bool)          # T[i]: true boundary right before clip i
    idx = np.where(T)[0]; nb = np.where(~T)[0]; nb = nb[nb >= 1]
    def mk(pos):
        m = np.zeros(n, bool); pos = np.asarray(pos, int); pos = pos[(pos >= 1) & (pos < n)]; m[pos] = True; return m
    def rnd(cnt, s):
        r = np.random.RandomState(1000 + s); return mk(r.choice(np.arange(1, n), size=min(int(cnt), n - 1), replace=False))
    out = [('oracle', 0.0, 0, T)] + [('rand_oracle', 0.0, s, rnd(len(idx), s)) for s in range(3)]
    out += [('shift', float(e), 0, mk(idx + e)) for e in [-4, -2, -1, 1, 2, 4]]
    for p in [0.25, 0.5, 0.75]:
        for s in range(3):
            m = mk(idx[np.random.RandomState(s).rand(len(idx)) >= p]); out += [('drop', p, s, m), ('rand_drop', p, s, rnd(m.sum(), s))]
    for p in [0.25, 0.5, 1.0]:
        for s in range(3):
            ex = np.random.RandomState(s).choice(nb, size=min(int(round(p * len(idx))), len(nb)), replace=False)
            m = mk(np.r_[idx, ex]); out += [('add', p, s, m), ('rand_add', p, s, rnd(m.sum(), s))]
    vc, vs = idx[y[idx] != y[idx - 1]], idx[y[idx] == y[idx - 1]]
    out += [('vchg', 0.0, 0, mk(vc)), ('vsame', 0.0, 0, mk(vs))]
    for s in range(3): out += [('rand_vchg', 0.0, s, rnd(len(vc), s)), ('rand_vsame', 0.0, s, rnd(len(vs), s))]
    return T, out
def prf(m, T):
    if m is None: return '', '', ''
    md = m.copy(); md[1:] |= m[:-1]; md[:-1] |= m[1:]; tp = (m & T).sum()
    return round(100 * tp / max(m.sum(), 1), 1), round(100 * tp / max(T.sum(), 1), 1), round(100 * (md & T).sum() / max(T.sum(), 1), 1)
def run(X, y, S, B, W0, b0, loss='none', lr=0.0, cache=0, reset='-', K=3, beta=5.0, cache_w=2.0):
    Wt = W0.clone().requires_grad_(True); bt = b0.clone().requires_grad_(True)
    opt = torch.optim.SGD([Wt, bt], lr=lr, momentum=0.9) if loss != 'none' else None
    lgf = lambda xb: 100 * xb @ F.normalize(Wt, dim=-1).T + bt
    n = len(y); correct = np.zeros(n, bool); first = []; segp, segy = {}, {}; Cf = [[] for _ in range(NC)]; prev = None; nres = 0; t0 = time.time()
    def ins(f, lab, e):
        c = Cf[lab]
        if len(c) < K: c.append((f, e))
        else:
            j = max(range(K), key=lambda t: c[t][1])
            if e < c[j][1]: c[j] = (f, e)
    for i in range(n):
        x = X[i:i + 1]; new = S[i] != prev
        if B is not None and B[i]:                       # reset decided BEFORE predicting clip i
            nres += 1
            if opt is not None and 'w' in reset:
                with torch.no_grad(): Wt.copy_(W0); bt.copy_(b0)
            if opt is not None and 'm' in reset: opt.state.clear()
            if 'c' in reset: Cf = [[] for _ in range(NC)]
        with torch.no_grad():
            lgt = lgf(x)
            if cache and any(len(c) for c in Cf):
                Cm = torch.stack([f for c in Cf for f, _ in c]); Lb = torch.tensor([j for j, c in enumerate(Cf) for _ in c], device=dev)
                lgt = lgt + cache_w * (torch.exp(-beta * (1 - x @ Cm.T)) @ F.one_hot(Lb, NC).float())
            pr = lgt.softmax(1)[0]
        pred = int(lgt.argmax(1)); correct[i] = pred == y[i]
        if new: first.append(pred == y[i])
        segp[S[i]] = segp.get(S[i], 0) + pr.cpu(); segy[S[i]] = y[i]
        if cache: ins(x[0].detach(), pred, ent_of(pr))
        if opt is not None:
            lg = lgf(x)
            if loss == 'ent': p = lg.softmax(1); l = -(p * lg.log_softmax(1)).sum(1).mean()
            else: l = F.cross_entropy(lg, torch.tensor([pred], device=dev))
            opt.zero_grad(); l.backward(); opt.step()
        prev = S[i]
    seg = np.mean([int(int(segp[s].argmax()) == segy[s]) for s in segp])
    return dict(clip_acc=round(100 * correct.mean(), 2), seg_acc=round(100 * seg, 2), first_acc=round(100 * np.mean(first), 2), n_reset=nres, n_clips=n, seconds=round(time.time() - t0, 1))
def grid(mk):
    core = [t for t in mk if t[0] in ('oracle', 'rand_oracle')]
    def D(loss, lr, cache, reset, t=None):
        return dict(loss=loss, lr=lr, cache=cache, reset=reset, mode=t[0] if t else 'none', param=t[1] if t else 0.0, seed=t[2] if t else 0, B=t[3] if t else None)
    yield D('none', 0.0, 0, '-'); yield D('none', 0.0, 1, '-')
    for loss in ['ent', 'pl']:
        for lr in [1e-4, 1e-3]:
            yield D(loss, lr, 0, '-')
            for t in mk: yield D(loss, lr, 0, 'w', t)                                   # boundary-utility landscape
            for t in core: yield D(loss, lr, 0, 'wm', t)                                # + momentum reset
    for lr in [1e-4, 1e-3]:
        yield D('pl', lr, 1, '-')
        for rs in ['w', 'wm', 'wc', 'wmc']:
            for t in core: yield D('pl', lr, 1, rs, t)                                  # reset-state ablation with cache
    for t in core: yield D('none', 0.0, 1, 'c', t)                                      # forget only the cache
def load(model, dom, split): return np.load(f"{FD}/{model}_{dom}_{split}.npz", allow_pickle=True)
def text(model):
    T = torch.tensor(np.load(f"{FD}/text_{model}.npz", allow_pickle=True)['T']).float()
    return F.normalize(F.normalize(T, dim=-1).mean(0), dim=-1).to(dev)
def make_stream(model, name):
    parts = {'D2': ['D2'], 'D3': ['D3'], 'rec': ['D2', 'D3'] * 3}[name]; Xs, ys, ss, ls = [], [], [], []
    for i, dom in enumerate(parts):
        d = load(model, dom, 'test'); Xs.append(d['X']); ys.append(d['y']); ss.append(d['sid'] + i * 100000); ls.append(d['last'])
    return F.normalize(torch.tensor(np.concatenate(Xs)).float(), dim=-1).to(dev), np.concatenate(ys), np.concatenate(ss), np.concatenate(ls)
def source(model, kind):
    W0 = text(model); b0 = torch.zeros(NC, device=dev)
    if kind == 'zs': return W0, b0
    d = load(model, 'D1', 'train'); X = F.normalize(torch.tensor(d['X']).float(), dim=-1).to(dev); yy = torch.tensor(d['y']).long().to(dev)
    Wp = W0.clone().requires_grad_(True); bp = b0.clone().requires_grad_(True); o = torch.optim.Adam([Wp, bp], lr=1e-3, weight_decay=1e-4)
    for _ in range(300): o.zero_grad(); F.cross_entropy(100 * X @ F.normalize(Wp, dim=-1).T + bp, yy).backward(); o.step()
    return Wp.detach(), bp.detach()
def writer(path):
    new = not os.path.exists(path); f = open(path, 'a', newline=''); w = csv.writer(f)
    if new: w.writerow(HDR); f.flush()
    return f, w
def row(model, src, st, c, r, T):
    return [model, src, st] + [c[h] for h in HDR[3:10]] + [r['clip_acc'], r['seg_acc'], r['first_acc'], r['n_reset'], *prf(c['B'], T), r['n_clips'], r['seconds']]
if A.selftest:
    torch.manual_seed(0); n, D = 400, 64; X = F.normalize(torch.randn(n, D), dim=-1).to(dev); y = np.random.randint(0, NC, n)
    S = np.repeat(np.arange(n), np.random.randint(1, 6, n))[:n]; L = np.r_[S[1:] != S[:-1], True]; y = y[S]
    W0 = F.normalize(torch.randn(NC, D), dim=-1).to(dev); b0 = torch.zeros(NC, device=dev); T, mk = masks(L, y)
    f, w = writer(f"{OUT}/selftest4.csv"); k = 0
    for c in grid(mk): r = run(X, y, S, c['B'], W0, b0, c['loss'], c['lr'], c['cache'], c['reset']); w.writerow(row('selftest', 'zs', 'rec', c, r, T)); k += 1
    f.close(); print('SELFTEST SWEEP4 OK', k, 'configs per setting'); raise SystemExit(0)
SETS = [(m, s) for m in ['clip_b16', 'clip_l14', 'xclip'] if os.path.exists(f"{FD}/text_{m}.npz") for s in ['zs', 'lp']]
if A.shard >= 0: SETS = SETS[A.shard:A.shard + 1]
if not SETS: print('no setting for shard', A.shard); raise SystemExit(0)
RP = f"{OUT}/vlm_tta4_s{A.shard}.csv"; done = set()
if os.path.exists(RP):
    import pandas as pd
    for _, r in pd.read_csv(RP).iterrows(): done.add('|'.join(str(r[h]) for h in HDR[:10]))
f, w = writer(RP)
for model, src in SETS:
    try: W0, b0 = source(model, src)
    except Exception: traceback.print_exc(); continue
    for st in ['D2', 'D3', 'rec']:
        try: X, y, S, L = make_stream(model, st); T, mk = masks(L, y)
        except Exception: traceback.print_exc(); continue
        for c in grid(mk):
            key = '|'.join(str(v) for v in [model, src, st] + [c[h] for h in HDR[3:10]])
            if key in done: continue
            try:
                r = run(X, y, S, c['B'], W0, b0, c['loss'], c['lr'], c['cache'], c['reset']); w.writerow(row(model, src, st, c, r, T)); f.flush()
                print(model, src, st, c['loss'], c['lr'], c['cache'], c['reset'], c['mode'], c['param'], c['seed'], '->', r['clip_acc'], r['seg_acc'], flush=True)
            except Exception: print('FAILED', key); traceback.print_exc()
f.close(); print('SWEEP4 SHARD DONE', A.shard)
