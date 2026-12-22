import os, time, argparse, random, numpy as np, torch, torch.nn.functional as F
from common import *
from dataset import stream
from model import TSM, bn_layers, StatHook
ap = argparse.ArgumentParser()
ap.add_argument('--policy', required=True, choices=['source', 'norm', 'tent', 'vitta', 'window', 'oracle_au', 'oracle_au_mem', 'faa', 'norm_ema'])
ap.add_argument('--src', default='D1'); ap.add_argument('--tgt', default='D2')
ap.add_argument('--lr', type=float, default=None); ap.add_argument('--k', type=int, default=4)
ap.add_argument('--mem_tau', type=float, default=0.1); ap.add_argument('--mem_q', type=float, default=0.3); ap.add_argument('--max_unit_clips', type=int, default=4)
ap.add_argument('--lam', type=float, default=0.1); ap.add_argument('--max_clips', type=int, default=0)
ap.add_argument('--smoke', action='store_true'); ap.add_argument('--bn_only', action='store_true'); ap.add_argument('--steps', type=int, default=1); ap.add_argument('--norm_mom', type=float, default=0.01); ap.add_argument('--csv', default='epic_tta.csv'); ap.add_argument('--loss', default='align', choices=['align', 'pl', 'sup', 'plau']); ap.add_argument('--pl_thr', type=float, default=0.0); ap.add_argument('--anchor', type=float, default=-1.0); ap.add_argument('--anchor_mode', default='au', choices=['au', 'fixed']); ap.add_argument('--anchor_k', type=int, default=3); ap.add_argument('--pmem_tau', type=float, default=-1.0); ap.add_argument('--corrupt', default=None); ap.add_argument('--sev', type=int, default=3); ap.add_argument('--period', type=int, default=150)
ap.add_argument('--W', type=int, default=50); ap.add_argument('--fk', type=int, default=8)
A = ap.parse_args(); T = 8; pol = A.policy
torch.manual_seed(0); random.seed(0); np.random.seed(0)
ck = torch.load(f'{OUT}/src_{A.src}.pth', map_location='cpu')
model = TSM(ck['num_classes'], T, pretrained=False).cuda(); model.load_state_dict(ck['model']); model.eval()
BN = bn_layers(model); TIDX = [(i // 2) * 2 for i in range(T)]  # second temporal view: half frame rate
opt = None; mem_tau = A.mem_q if pol == 'oracle_au_mem' else None

class AlignLoss:  # ViTTA-style: align EMA of test feature stats with source stats
    def __init__(self, src, mom=0.05):
        self.hooks = [StatHook(b) for b in BN]; self.src = [(m.cuda(), v.cuda()) for m, v in src]; self.ema = None; self.mom = mom
    def __call__(self):
        cur = [(h.mean, h.var) for h in self.hooks]
        if self.ema is None: self.ema = [(m.detach(), v.detach()) for m, v in cur]
        new = [((1 - self.mom) * em + self.mom * m, (1 - self.mom) * ev + self.mom * v) for (em, ev), (m, v) in zip(self.ema, cur)]
        self.ema = [(a.detach(), b.detach()) for a, b in new]
        return sum((nm - sm).abs().mean() + (nv - sv).abs().mean() for (nm, nv), (sm, sv) in zip(new, self.src))

if pol == 'norm':
    for b in BN: b.train()
elif pol == 'norm_ema':
    for b in BN: b.momentum = A.norm_mom
elif pol == 'tent':
    for p in model.parameters(): p.requires_grad_(False)
    ps = []
    for b in BN: b.train(); b.weight.requires_grad_(True); b.bias.requires_grad_(True); ps += [b.weight, b.bias]
    opt = torch.optim.Adam(ps, lr=A.lr or 1e-4)
elif pol in ('vitta', 'window', 'oracle_au', 'oracle_au_mem'):
    align = AlignLoss(torch.load(f'{OUT}/srcstats_{A.src}.pt'))
    _ps = [p for b in BN for p in (b.weight, b.bias)] if A.bn_only else list(model.parameters())
    opt = torch.optim.SGD(_ps, lr=A.lr or 5e-5, momentum=0.9)
elif pol == 'faa':  # FAA (reimpl.): surprise gate + memory restoration; head h frozen, backbone adapts
    align = AlignLoss(torch.load(f'{OUT}/srcstats_{A.src}.pt'))
    for p in model.fc.parameters(): p.requires_grad_(False)
    _ps = [p for b in BN for p in (b.weight, b.bias)] if A.bn_only else list(model.backbone.parameters())
    opt = torch.optim.Adam(_ps, lr=A.lr or 5e-6)
STDPIX = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).cuda() * 255.
faa_hist, faa_win, faa_prev, faa_last = [], [], None, None

def ssl_step(x):
    out = None
    for _ in range(A.steps):
        if A.loss == 'plau':   # DIRECTION 1: causal action-pooled pseudo-label (pool over the current action so far)
            l1 = model(x)
            if _ == 0: POOL[0] = POOL[0] + F.softmax(l1, 1).detach().sum(0)
            pr = POOL[0] / POOL[0].sum()
            if float(pr.max()) < A.pl_thr:
                if out is None: out = l1.detach()
                break
            loss = F.cross_entropy(l1, pr.argmax().repeat(len(x)))
        elif A.loss == 'sup':   # oracle signal: true labels, applied causally (after the prediction was made)
            l1 = model(x); loss = F.cross_entropy(l1, torch.tensor(CUR_Y).cuda())
        elif A.loss == 'pl':   # pseudo-label pooled over the whole sample (clip / window / action unit)
            l1 = model(x); pr = F.softmax(l1, 1).detach().mean(0)
            if float(pr.max()) < A.pl_thr:
                if out is None: out = l1.detach()
                break
            loss = F.cross_entropy(l1, pr.argmax().repeat(len(x)))
        else:
            l2 = model(x[:, TIDX]); l1 = model(x)  # view-1 forward last, so hooks hold its stats
            loss = align() + A.lam * (F.softmax(l1, 1) - F.softmax(l2, 1)).abs().sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if out is None: out = l1.detach()
    return out

SRCP = [(p, p.detach().clone()) for g in opt.param_groups for p in g['params']] if opt is not None else []
nc = ncorr = upd = 0; seg_p, seg_y = {}, {}; buf, unit, mem, dhist = [], [], [], []; bufy = []; CUR_Y = []; PREV_SID = None; nfirst = cfirst = 0; POOL = [0.0]; NEW_ACTION = False; PMEM = []; UF = [0.0]; NRET = 0; t0 = time.time()
for x, y, sid, vid, last in stream(A.tgt, 'test', T, corrupt=A.corrupt, sev=A.sev, period=A.period):
    x = x.unsqueeze(0).cuda(non_blocking=True)
    NEW_ACTION = sid != PREV_SID
    if NEW_ACTION: POOL[0] = 0.0
    if A.pmem_tau > -1 and SRCP:   # DIRECTION 3: action-level parameter memory (retrieve at the start of an action)
        with torch.no_grad(): fv = F.normalize(model.backbone(x.flatten(0, 1)).mean(0), dim=0)
        if NEW_ACTION:
            UF[0] = 0.0
            if PMEM:
                sims = [float(fv @ k) for k, _v in PMEM]; j = int(np.argmax(sims))
                if sims[j] > A.pmem_tau:
                    with torch.no_grad():
                        for (p, _p0), v in zip(SRCP, PMEM[j][1]): p.copy_(v)
                    NRET += 1
        UF[0] = UF[0] + fv
    if pol == 'vitta':
        CUR_Y = [y]; lg = ssl_step(x); upd += 1
    elif pol == 'tent':
        lg = model(x); loss = -(F.softmax(lg, 1) * F.log_softmax(lg, 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); lg = lg.detach(); upd += 1
    elif pol == 'norm_ema':
        with torch.no_grad():
            for b in BN: b.train()
            model(x)
            for b in BN: b.eval()
            lg = model(x)
    elif pol == 'faa':
        with torch.no_grad():
            lg = model(x); fo = model.backbone(x.flatten(0, 1)); fv = F.normalize(fo.mean(0), dim=0)
            if faa_prev is None: vv = 0.0
            else:  # persistence anticipation: x'_{t+1} = last seen frame; Eq.3 normalisation
                d = ((x[0, 0] - faa_prev) * STDPIX).pow(2).sum(0).sqrt(); H, Wd = d.shape
                vv = float(2.0 / (H * Wd) ** 0.5 * d.sum() / 255.)
            asim = 0.0 if faa_last is None else float(fv @ faa_last)
            S = float(np.log1p(vv)) * (1.0 - asim)
        faa_prev = x[0, -1].detach()
        hist = faa_hist[-A.W:]
        go = len(hist) < A.W or S >= float(np.mean(hist) + np.std(hist))   # cold start, then tau = mu + sigma
        faa_hist.append(S); faa_win.append((x, fo))
        if go:
            lf = 0.0
            if len(faa_win) > A.fk:  # forget: restore features of the clip leaving the window
                xo, fold = faa_win[0]; lf = (model.backbone(xo.flatten(0, 1)) - fold).pow(2).mean()
            l2 = model(x[:, TIDX]); l1 = model(x)
            loss = (F.cross_entropy(l1, torch.tensor([y]).cuda()) if A.loss == 'sup' else F.cross_entropy(l1, F.softmax(l1, 1).detach().argmax(1)) if A.loss == 'pl' else align() + A.lam * (F.softmax(l1, 1) - F.softmax(l2, 1)).abs().sum(1).mean()) + lf
            opt.zero_grad(); loss.backward(); opt.step(); upd += 1; faa_last = fv
        if len(faa_win) > A.fk: faa_win.pop(0)
    else:
        with torch.no_grad(): lg = model(x)          # predict first (causal), then maybe adapt
        if pol == 'window':
            buf.append(x); bufy.append(y)
            if len(buf) == A.k: CUR_Y = bufy; ssl_step(torch.cat(buf)); buf = []; bufy = []; upd += 1
        elif pol.startswith('oracle_au'):
            unit.append(x)
            if last:                                  # action unit complete -> one adaptation decision
                u = torch.cat(unit); unit = []
                if len(u) > A.max_unit_clips: u = u[torch.linspace(0, len(u) - 1, A.max_unit_clips).long()]
                go = True
                if mem_tau is not None:
                    with torch.no_grad(): f = F.normalize(model.backbone(u.flatten(0, 1)).mean(0), dim=0)
                    dmin = min(1 - float(f @ m) for m in mem) if mem else 1.0
                    thr = float(np.quantile(dhist, mem_tau)) if len(dhist) >= 20 else -1.0
                    dhist.append(dmin)
                    if dmin < thr: go = False
                    else: mem.append(f)
                if go: CUR_Y = [y] * len(u); ssl_step(u); upd += 1
    if sid != PREV_SID: nfirst += 1; cfirst += int(int(lg.argmax(1)) == y); PREV_SID = sid   # first clip of a new action, before any update inside it
    nc += 1; ncorr += int(int(lg.argmax(1)) == y)
    if A.pmem_tau > -1 and SRCP and last:   # store adapted parameters keyed by the finished action
        PMEM.append((F.normalize(UF[0], dim=0), [p.detach().clone() for p, _p0 in SRCP])); PMEM[:] = PMEM[-300:]
    if A.anchor >= 0 and SRCP and ((A.anchor_mode == 'au' and last) or (A.anchor_mode == 'fixed' and nc % A.anchor_k == 0)):
        with torch.no_grad():   # DIRECTION 2: anchor back toward source at action boundaries (or fixed interval = control)
            for p, p0 in SRCP: p.mul_(A.anchor).add_(p0, alpha=1 - A.anchor)
    seg_p[sid] = seg_p.get(sid, 0) + F.softmax(lg.float(), 1)[0].cpu(); seg_y[sid] = y
    if nc % 500 == 0: print(f'[{pol} {A.src}->{A.tgt}] clips {nc} clip_acc {100*ncorr/nc:.2f} updates {upd}', flush=True)
    if A.max_clips and nc >= A.max_clips: break
seg_acc = 100 * np.mean([int(int(seg_p[s].argmax()) == seg_y[s]) for s in seg_p]) if seg_p else float('nan')
row = [time.strftime('%Y-%m-%d %H:%M'), pol, A.src, A.tgt, round(100 * ncorr / max(nc, 1), 2), round(seg_acc, 2),
       nc, len(seg_p), upd, round(time.time() - t0), A.lr, A.k, mem_tau, int(A.bn_only), A.steps, (A.norm_mom if pol == 'norm_ema' else None), A.loss, A.pl_thr, round(100 * cfirst / max(nfirst, 1), 2), A.anchor, A.anchor_mode, A.pmem_tau, NRET]
print('RESULT', row, flush=True)
if not A.smoke:
    append_csv(f'{OUT}/{A.csv}', ['time', 'policy', 'src', 'tgt', 'clip_acc', 'seg_acc', 'n_clips', 'n_segs',
               'n_updates', 'seconds', 'lr', 'k', 'mem_tau', 'bn_only', 'steps', 'norm_mom', 'loss', 'pl_thr', 'first_acc', 'anchor', 'anchor_mode', 'pmem_tau', 'n_ret'], row)
