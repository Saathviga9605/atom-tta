"""Sweep 2: does anchoring at ACTION boundaries control drift beyond anchoring rate? oracle vs random vs fixed vs predicted boundaries."""
import os, csv, time, argparse, traceback, numpy as np, torch, torch.nn.functional as F
W = f"/storage_server/{os.environ['USER']}/atom"; FD = f"{W}/results/vlm/feats"; OUT = f"{W}/results/vlm"
ap = argparse.ArgumentParser(); ap.add_argument('--selftest', action='store_true'); A = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; NC = 8
HDR = ['model', 'src', 'stream', 'loss', 'lr', 'bmode', 'alpha', 'cache', 'seed',
       'clip_acc', 'seg_acc', 'first_acc', 'q1', 'q4', 'n_updates', 'n_anchor', 'b_prec', 'b_rec', 'n_clips', 'seconds']
DEF = dict(loss='none', lr=0.0, bmode='none', alpha=0.5, cache=0, seed=0)
def grid():
    yield dict(loss='none'); yield dict(loss='none', cache=1)
    for loss in ['ent', 'pl']:
        for lr in [1e-4, 1e-3]:
            for a in [0.0, 0.5]:
                for bm in ['oracle', 'pred', 'pcls', 'learn']: yield dict(loss=loss, lr=lr, bmode=bm, alpha=a)
                for sd in range(3): yield dict(loss=loss, lr=lr, bmode='random', alpha=a, seed=sd)
    for lr in [1e-4, 1e-3]:
        for bm in ['oracle', 'pcls', 'learn']: yield dict(loss='pl', lr=lr, cache=1, bmode=bm, alpha=0.0)
        for sd in range(3): yield dict(loss='pl', lr=lr, cache=1, bmode='random', alpha=0.0, seed=sd)
def ent_of(p): return float(-(p * p.clamp_min(1e-8).log()).sum())
def run(X, y, S, L, W0, b0, loss='none', lr=0.0, bmode='none', alpha=0.5, cache=0, seed=0, k=3, K=3, beta=5.0, cache_w=2.0):
    rng = np.random.RandomState(seed); rate = float(np.mean(L))   # boundary rate used to calibrate random / predicted boundaries
    Wt = W0.clone().requires_grad_(True); bt = b0.clone().requires_grad_(True)
    opt = torch.optim.SGD([Wt, bt], lr=lr, momentum=0.9) if loss != 'none' else None
    lgf = lambda xb: 100 * xb @ F.normalize(Wt, dim=-1).T + bt
    psrc = lambda v: (100 * v @ F.normalize(W0, dim=-1).T + b0).softmax(-1)
    n = len(y); correct = np.zeros(n, bool); first = []; segp, segy = {}, {}; Cf = [[] for _ in range(NC)]
    prev = None; prevx = None; dh = []; upd = 0; nanc = 0; tp = fp = fn = 0; t0 = time.time()
    def ins(f, lab, e):
        c = Cf[lab]
        if len(c) < K: c.append((f, e))
        else:
            j = max(range(K), key=lambda t: c[t][1])
            if e < c[j][1]: c[j] = (f, e)
    for i in range(n):
        x = X[i:i + 1]; new = S[i] != prev
        bnd = False                                   # boundary decided BEFORE predicting clip i (causal)
        if i > 0:
            if bmode == 'oracle': bnd = bool(L[i - 1])
            elif bmode == 'fixed': bnd = (i % k == 0)
            elif bmode == 'random': bnd = rng.rand() < rate
            elif bmode in ('pred', 'pcls', 'learn'):
                with torch.no_grad():
                    if bmode == 'pred': d = float(1 - (x[0] @ prevx).item())
                    elif bmode == 'pcls': d = float(1 - F.cosine_similarity(psrc(x[0]), psrc(prevx), dim=0))
                    else: d = float(DET(torch.cat([x[0], prevx, x[0] - prevx]).unsqueeze(0)).sigmoid())
                bnd = len(dh) >= 20 and d > float(np.quantile(dh, 1 - rate)); dh.append(d)
                tb = bool(L[i - 1]); tp += int(bnd and tb); fp += int(bnd and not tb); fn += int((not bnd) and tb)
        if bnd and opt is not None:
            with torch.no_grad(): Wt.mul_(alpha).add_(W0, alpha=1 - alpha); bt.mul_(alpha).add_(b0, alpha=1 - alpha)
            nanc += 1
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
            opt.zero_grad(); l.backward(); opt.step(); upd += 1
        prev = S[i]; prevx = x[0]
    q = max(n // 4, 1); seg = np.mean([int(int(segp[s].argmax()) == segy[s]) for s in segp])
    bp = round(100 * tp / max(tp + fp, 1), 1) if bmode in ('pred', 'pcls', 'learn') else ''; br = round(100 * tp / max(tp + fn, 1), 1) if bmode in ('pred', 'pcls', 'learn') else ''
    return dict(clip_acc=round(100 * correct.mean(), 2), seg_acc=round(100 * seg, 2), first_acc=round(100 * np.mean(first), 2),
                q1=round(100 * correct[:q].mean(), 2), q4=round(100 * correct[-q:].mean(), 2), n_updates=upd, n_anchor=nanc,
                b_prec=bp, b_rec=br, n_clips=n, seconds=round(time.time() - t0, 1))
def load(model, dom, split): return np.load(f"{FD}/{model}_{dom}_{split}.npz", allow_pickle=True)
def text(model):
    T = torch.tensor(np.load(f"{FD}/text_{model}.npz", allow_pickle=True)['T']).float()
    return F.normalize(F.normalize(T, dim=-1).mean(0), dim=-1).to(dev)
def make_stream(model, name):
    parts = {'D1': ['D1'], 'D2': ['D2'], 'D3': ['D3'], 'rec': ['D2', 'D3'] * 3}[name]; Xs, ys, ss, ls = [], [], [], []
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
def train_det(model):  # online boundary detector trained on the SOURCE kitchen (D1) only
    X, y, S, L = make_stream(model, 'D1')
    Xp = torch.cat([X[1:], X[:-1], X[1:] - X[:-1]], 1); t = torch.tensor(L[:-1].astype(np.float32), device=dev)
    net = torch.nn.Sequential(torch.nn.Linear(Xp.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 1)).to(dev)
    o = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); pw = ((1 - t.mean()) / t.mean()).reshape(1)
    for _ in range(500): o.zero_grad(); F.binary_cross_entropy_with_logits(net(Xp).squeeze(1), t, pos_weight=pw).backward(); o.step()
    print('detector trained on D1 for', model, flush=True); return net.eval()
def writer(path):
    new = not os.path.exists(path); f = open(path, 'a', newline=''); w = csv.writer(f)
    if new: w.writerow(HDR); f.flush()
    return f, w
if A.selftest:
    torch.manual_seed(0); n, D = 400, 64; X = F.normalize(torch.randn(n, D), dim=-1).to(dev); y = np.random.randint(0, NC, n)
    S = np.repeat(np.arange(n), np.random.randint(1, 6, n))[:n]; L = np.r_[S[1:] != S[:-1], True]
    W0 = F.normalize(torch.randn(NC, D), dim=-1).to(dev); b0 = torch.zeros(NC, device=dev); DET = torch.nn.Linear(3 * D, 1).to(dev); f, w = writer(f"{OUT}/selftest3.csv")
    for cfg in grid():
        c = {**DEF, **cfg}; r = run(X, y, S, L, W0, b0, **c); w.writerow(['selftest', 'zs', 'rec'] + [c[h] for h in HDR[3:9]] + [r[h] for h in HDR[9:]])
    f.close(); print('SELFTEST SWEEP3 OK', len(list(grid())), 'configs'); raise SystemExit(0)
RP = f"{OUT}/vlm_tta3.csv"; done = set()
if os.path.exists(RP):
    import pandas as pd
    for _, r in pd.read_csv(RP).iterrows(): done.add('|'.join(str(r[h]) for h in HDR[:9]))
f, w = writer(RP)
for model in [m for m in ['clip_b16', 'clip_l14', 'xclip'] if os.path.exists(f"{FD}/text_{m}.npz")]:
    DET = train_det(model)
    for src in ['zs', 'lp']:
        try: W0, b0 = source(model, src)
        except Exception: traceback.print_exc(); continue
        for st in ['D2', 'D3', 'rec']:
            try: X, y, S, L = make_stream(model, st)
            except Exception: traceback.print_exc(); continue
            for cfg in grid():
                c = {**DEF, **cfg}; key = '|'.join(str(v) for v in [model, src, st] + [c[h] for h in HDR[3:9]])
                if key in done: continue
                try:
                    r = run(X, y, S, L, W0, b0, **c); w.writerow([model, src, st] + [c[h] for h in HDR[3:9]] + [r[h] for h in HDR[9:]]); f.flush()
                    print(model, src, st, cfg, '->', r['clip_acc'], r['seg_acc'], flush=True)
                except Exception: print('FAILED', model, src, st, cfg); traceback.print_exc()
f.close(); print('SWEEP3 DONE')
