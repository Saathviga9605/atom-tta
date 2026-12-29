"""Sweep 4 (Step A): what makes a reset point useful? timing, recall, precision, boundary type, reset-state ablation. All resets alpha=0."""
import os, csv, time, argparse, traceback, numpy as np, torch, torch.nn.functional as F
W = os.environ['ATOM_W']; FD = f"{W}/results/vlm/feats"; OUT = f"{W}/results/vlm"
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
def writer(path):
    new = not os.path.exists(path); f = open(path, 'a', newline=''); w = csv.writer(f)
    if new: w.writerow(HDR); f.flush()
    return f, w
def row(model, src, st, c, r, T):
    return [model, src, st] + [c[h] for h in HDR[3:10]] + [r['clip_acc'], r['seg_acc'], r['first_acc'], r['n_reset'], *prf(c['B'], T), r['n_clips'], r['seconds']]
# ===== sweep 5: online verb-change detector vs boundary detector (same architecture), trained on source kitchen D1 only =====
import pandas as pd
def targets(L, y):
    n = len(L); T = np.zeros(n, bool); T[1:] = L[:-1].astype(bool); V = T.copy(); V[1:] &= (y[1:] != y[:-1]); V[0] = False; return T, V
def dil(m): d = m.copy(); d[1:] |= m[:-1]; d[:-1] |= m[1:]; return d
def psrc_of(X, W0, b0): return (100 * X @ F.normalize(W0, dim=-1).T + b0).softmax(-1)
def detfeat(X, P):
    Xp = torch.cat([X[:1], X[:-1]]); Xpp = torch.cat([X[:2], X[:-2]]); Pp = torch.cat([P[:1], P[:-1]])
    return torch.cat([X, Xp, X - Xp, X - Xpp, P, Pp, (P - Pp).abs()], 1)       # causal: clips i, i-1, i-2 only
def train_det(Z, t, seed=0):
    torch.manual_seed(seed); t = torch.tensor(t.astype(np.float32), device=dev)
    net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 1)).to(dev)
    o = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); pw = ((1 - t.mean()) / t.mean().clamp_min(1e-4)).reshape(1)
    for _ in range(400): o.zero_grad(); F.binary_cross_entropy_with_logits(net(Z).squeeze(1), t, pos_weight=pw).backward(); o.step()
    return net.eval()
def online_fire(s, rate, warm=20):   # fire if score beats running (1-rate) quantile of PAST scores: causal, label-free
    m = np.zeros(len(s), bool)
    for i in range(warm, len(s)): m[i] = s[i] > np.quantile(s[:i], 1 - rate)
    return m
def build_masks(Xs, ys, Ls, Xt, yt, Lt, W0, b0, seed=0):
    Ts, Vs = targets(Ls, ys); Tt, Vt = targets(Lt, yt); rb, rv = float(Ts.mean()), float(Vs.mean())   # rates from SOURCE labels
    with torch.no_grad(): Ps, Pt = psrc_of(Xs, W0, b0), psrc_of(Xt, W0, b0)
    Zs, Zt = detfeat(Xs, Ps), detfeat(Xt, Pt); sc = {}
    with torch.no_grad():
        sc['pred'] = (1 - (Xt * torch.cat([Xt[:1], Xt[:-1]])).sum(1)).cpu().numpy()
        sc['pcls'] = (1 - F.cosine_similarity(Pt, torch.cat([Pt[:1], Pt[:-1]]), dim=1)).cpu().numpy()
    for name, tgt in [('det_bnd', Ts), ('det_vchg', Vs), ('det_vchg_tol', dil(Vs))]:
        net = train_det(Zs, tgt, seed)
        with torch.no_grad(): sc[name] = net(Zt).squeeze(1).cpu().numpy()
    rate = {'pred': rb, 'pcls': rv, 'det_bnd': rb, 'det_vchg': rv, 'det_vchg_tol': rv}
    M = {'oracle': Tt, 'vchg': Vt}; M.update({k: online_fire(v, rate[k]) for k, v in sc.items()}); n = len(Lt); out, q = [], []
    def rnd(cnt, s):
        r = np.random.RandomState(1000 + s); m = np.zeros(n, bool); m[r.choice(np.arange(1, n), size=min(int(cnt), n - 1), replace=False)] = True; return m
    for k, m in M.items():
        out.append((k, 0.0, 0, m)); out += [('rand_' + k, 0.0, s, rnd(m.sum(), s)) for s in range(3)]
        for ref, Rf in [('bnd', Tt), ('vchg', Vt)]:
            tp = (m & Rf).sum(); q.append(dict(mode=k, ref=ref, n_fire=int(m.sum()), prec=100 * tp / max(m.sum(), 1), rec=100 * tp / max(Rf.sum(), 1),
                                               prec1=100 * (m & dil(Rf)).sum() / max(m.sum(), 1), rec1=100 * (dil(m) & Rf).sum() / max(Rf.sum(), 1)))
    return Tt, out, q
def grid5(mk):
    def D(loss, lr, cache, reset, t=None):
        return dict(loss=loss, lr=lr, cache=cache, reset=reset, mode=t[0] if t else 'none', param=0.0, seed=t[2] if t else 0, B=t[3] if t else None)
    yield D('none', 0.0, 0, '-'); yield D('none', 0.0, 1, '-')
    for loss in ['ent', 'pl']:
        for lr in [1e-4, 1e-3]:
            yield D(loss, lr, 0, '-')
            for t in mk: yield D(loss, lr, 0, 'w', t)
    for lr in [1e-4, 1e-3]:
        yield D('pl', lr, 1, '-')
        for t in mk: yield D('pl', lr, 1, 'w', t)
def synth(n, D, seed):
    g = np.random.RandomState(seed); S = np.repeat(np.arange(n), g.randint(1, 6, n))[:n]; L = np.r_[S[1:] != S[:-1], True]
    return F.normalize(torch.randn(n, D, generator=torch.Generator().manual_seed(seed)), dim=-1).to(dev), g.randint(0, NC, n)[S], S, L
# ===== sweep 7: fixing false alarms: lower rate, persistence check, drift gate =====
def run7(X, y, S, B, W0, b0, loss='none', lr=0.0, cache=0, reset='-', K=3, beta=5.0, cache_w=2.0):
    Wt = W0.clone().requires_grad_(True); bt = b0.clone().requires_grad_(True)
    opt = torch.optim.SGD([Wt, bt], lr=lr, momentum=0.9) if loss != 'none' else None
    lgf = lambda xb: 100 * xb @ F.normalize(Wt, dim=-1).T + bt; W0n = F.normalize(W0, dim=-1)
    n = len(y); correct = np.zeros(n, bool); first = []; segp, segy = {}, {}; prev = None; nres = 0; klh = []; gate = 'g' in reset; t0 = time.time()
    for i in range(n):
        x = X[i:i + 1]; new = S[i] != prev
        with torch.no_grad():
            lgt = lgf(x); pr = lgt.softmax(1)[0]
            if gate:
                ps = (100 * x @ W0n.T + b0).softmax(1)[0]; kl = float((pr * (pr.clamp_min(1e-8).log() - ps.clamp_min(1e-8).log())).sum())
        if B is not None and B[i] and opt is not None:
            do = (len(klh) >= 10 and kl > float(np.median(klh))) if gate else True     # gate: reset only if drift above its past median
            if do:
                nres += 1
                with torch.no_grad(): Wt.copy_(W0); bt.copy_(b0); lgt = lgf(x); pr = lgt.softmax(1)[0]
        if gate: klh.append(kl)
        pred = int(lgt.argmax(1)); correct[i] = pred == y[i]
        if new: first.append(pred == y[i])
        segp[S[i]] = segp.get(S[i], 0) + pr.cpu(); segy[S[i]] = y[i]
        if opt is not None:
            lg = lgf(x)
            if loss == 'ent': p = lg.softmax(1); l = -(p * lg.log_softmax(1)).sum(1).mean()
            else: l = F.cross_entropy(lg, torch.tensor([pred], device=dev))
            opt.zero_grad(); l.backward(); opt.step()
        prev = S[i]
    seg = np.mean([int(int(segp[s].argmax()) == segy[s]) for s in segp])
    return dict(clip_acc=round(100 * correct.mean(), 2), seg_acc=round(100 * seg, 2), first_acc=round(100 * np.mean(first), 2), n_reset=nres, n_clips=n, seconds=round(time.time() - t0, 1))
def cosr(P, k):
    Q = torch.cat([P[:k], P[:-k]]); return F.cosine_similarity(P, Q, dim=1).cpu().numpy()
def masks7(Xs, ys, Ls, Xt, yt, Lt, W0, b0, seed=0):
    Ts, Vs = targets(Ls, ys); Tt, Vt = targets(Lt, yt); rb, rv = float(Ts.mean()), float(Vs.mean())
    with torch.no_grad(): Ps, Pt = psrc_of(Xs, W0, b0), psrc_of(Xt, W0, b0)
    Zs, Zt = detfeat(Xs, Ps), detfeat(Xt, Pt); sc = {}
    with torch.no_grad(): sc['pcls'] = (1 - F.cosine_similarity(Pt, torch.cat([Pt[:1], Pt[:-1]]), dim=1)).cpu().numpy()
    for name, tgt in [('det_bnd', Ts), ('det_vchg', Vs)]:
        net = train_det(Zs, tgt, seed)
        with torch.no_grad(): sc[name] = net(Zt).squeeze(1).cpu().numpy()
    rate = {'pcls': rv, 'det_bnd': rb, 'det_vchg': rv}; c1, c2 = cosr(Pt, 1), cosr(Pt, 2)
    def persist(c):   # fire at i (one clip late) if candidate at i-1 and clip i stayed with the NEW state (closer to i-1 than to i-2)
        m = np.zeros(len(c), bool); m[2:] = c[1:-1] & (c1[2:] > c2[2:]); return m
    M = {'oracle': Tt, 'vchg': Vt}
    for d, s in sc.items():
        base = online_fire(s, rate[d]); M[f'{d}+base'] = base; M[f'{d}+r0.5'] = online_fire(s, rate[d] * 0.5); M[f'{d}+r0.25'] = online_fire(s, rate[d] * 0.25)
        M[f'{d}+p'] = persist(base); M[f'{d}+p+r0.5'] = persist(online_fire(s, rate[d] * 0.5))
    n = len(Lt); out = []; q = []
    def rnd(cnt, s):
        r = np.random.RandomState(1000 + s); m = np.zeros(n, bool); m[r.choice(np.arange(1, n), size=min(int(cnt), n - 1), replace=False)] = True; return m
    for k, m in M.items():
        out.append((k, 0.0, 0, m)); out += [('rand_' + k, 0.0, s, rnd(m.sum(), s)) for s in range(3)]
        tp = (m & Tt).sum(); q.append(dict(mode=k, n_fire=int(m.sum()), prec=100 * tp / max(m.sum(), 1), prec1=100 * (m & dil(Tt)).sum() / max(m.sum(), 1),
                                           rec1=100 * (dil(m) & Tt).sum() / max(Tt.sum(), 1), fa_rate=100 * (m & ~dil(Tt)).sum() / max(m.sum(), 1)))
    return Tt, out, q
GATED = lambda k: k in ('oracle', 'vchg') or k.endswith('+base') or k.endswith('+p') or k.endswith('+p+r0.5')
def grid7(mk):
    def D(loss, lr, reset, t=None):
        return dict(loss=loss, lr=lr, cache=0, reset=reset, mode=t[0] if t else 'none', param=0.0, seed=t[2] if t else 0, B=t[3] if t else None)
    yield D('none', 0.0, '-')
    for loss in ['ent', 'pl']:
        for lr in [1e-4, 1e-3]:
            yield D(loss, lr, '-')
            for t in mk:
                yield D(loss, lr, 'w', t)
                if GATED(t[0].replace('rand_', '')): yield D(loss, lr, 'wg', t)
if A.selftest:
    D = 64; Xs, ys, Ss, Ls = synth(400, D, 1); X, y, S, L = synth(400, D, 2); W0 = F.normalize(torch.randn(NC, D), dim=-1).to(dev); b0 = torch.zeros(NC, device=dev)
    T, mk, q = masks7(Xs, ys, Ls, X, y, L, W0, b0); f, w = writer(f"{OUT}/selftest7.csv"); k = 0
    for c in grid7(mk): r = run7(X, y, S, c['B'], W0, b0, c['loss'], c['lr'], c['cache'], c['reset']); w.writerow(row('selftest', 'zs', 'rec', c, r, T)); k += 1
    f.close(); pd.DataFrame([{**d, 'model': 'selftest', 'src': 'zs', 'stream': 'rec'} for d in q]).to_csv(f"{OUT}/selftest7_det.csv", index=False)
    print('SELFTEST SWEEP7 OK', k, 'configs per setting'); raise SystemExit(0)
SETS = [(m, s) for m in ['clip_b16', 'clip_l14', 'xclip'] if os.path.exists(f"{FD}/text_{m}.npz") for s in ['zs', 'lp']]
if A.shard >= 0: SETS = SETS[A.shard:A.shard + 1]
if not SETS: raise SystemExit(0)
RP, DQ = f"{OUT}/vlm_tta7_s{A.shard}.csv", f"{OUT}/vlm_det7_s{A.shard}.csv"; done = set(); dq = []
if os.path.exists(RP):
    for _, r in pd.read_csv(RP).iterrows(): done.add('|'.join(str(r[h]) for h in HDR[:10]))
f, w = writer(RP)
for model, src in SETS:
    W0, b0 = source(model, src); Xs, ys, Ss, Ls = make_stream(model, 'D1')
    for st in ['D2', 'D3', 'rec']:
        X, y, S, L = make_stream(model, st); T, mk, q = masks7(Xs, ys, Ls, X, y, L, W0, b0)
        dq += [{**d, 'model': model, 'src': src, 'stream': st} for d in q]; pd.DataFrame(dq).to_csv(DQ, index=False); print('masks built', model, src, st, flush=True)
        for c in grid7(mk):
            key = '|'.join(str(v) for v in [model, src, st] + [c[h] for h in HDR[3:10]])
            if key in done: continue
            try: r = run7(X, y, S, c['B'], W0, b0, c['loss'], c['lr'], c['cache'], c['reset']); w.writerow(row(model, src, st, c, r, T)); f.flush()
            except Exception: print('FAILED', key); traceback.print_exc()
f.close(); print('SWEEP7 SHARD DONE', A.shard)
