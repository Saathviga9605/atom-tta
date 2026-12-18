import os, time, argparse, random, numpy as np, torch, torch.nn.functional as F
from common import *
from dataset import stream
from model import TSM, bn_layers, StatHook
ap = argparse.ArgumentParser()
ap.add_argument('--policy', required=True, choices=['source', 'norm', 'tent', 'vitta', 'window', 'oracle_au', 'oracle_au_mem'])
ap.add_argument('--src', default='D1'); ap.add_argument('--tgt', default='D2')
ap.add_argument('--lr', type=float, default=None); ap.add_argument('--k', type=int, default=4)
ap.add_argument('--mem_tau', type=float, default=0.1); ap.add_argument('--max_unit_clips', type=int, default=4)
ap.add_argument('--lam', type=float, default=0.1); ap.add_argument('--max_clips', type=int, default=0)
ap.add_argument('--smoke', action='store_true')
A = ap.parse_args(); T = 8; pol = A.policy
torch.manual_seed(0); random.seed(0); np.random.seed(0)
ck = torch.load(f'{OUT}/src_{A.src}.pth', map_location='cpu')
model = TSM(ck['num_classes'], T, pretrained=False).cuda(); model.load_state_dict(ck['model']); model.eval()
BN = bn_layers(model); TIDX = [(i // 2) * 2 for i in range(T)]  # second temporal view: half frame rate
opt = None; mem_tau = A.mem_tau if pol == 'oracle_au_mem' else None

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
elif pol == 'tent':
    for p in model.parameters(): p.requires_grad_(False)
    ps = []
    for b in BN: b.train(); b.weight.requires_grad_(True); b.bias.requires_grad_(True); ps += [b.weight, b.bias]
    opt = torch.optim.Adam(ps, lr=A.lr or 1e-4)
elif pol in ('vitta', 'window', 'oracle_au', 'oracle_au_mem'):
    align = AlignLoss(torch.load(f'{OUT}/srcstats_{A.src}.pt'))
    opt = torch.optim.SGD(model.parameters(), lr=A.lr or 5e-5, momentum=0.9)

def ssl_step(x):
    l2 = model(x[:, TIDX]); l1 = model(x)  # view-1 forward last, so hooks hold its stats
    loss = align() + A.lam * (F.softmax(l1, 1) - F.softmax(l2, 1)).abs().sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step(); return l1.detach()

nc = ncorr = upd = 0; seg_p, seg_y = {}, {}; buf, unit, mem = [], [], []; t0 = time.time()
for x, y, sid, vid, last in stream(A.tgt, 'test', T):
    x = x.unsqueeze(0).cuda(non_blocking=True)
    if pol == 'vitta':
        lg = ssl_step(x); upd += 1
    elif pol == 'tent':
        lg = model(x); loss = -(F.softmax(lg, 1) * F.log_softmax(lg, 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); lg = lg.detach(); upd += 1
    else:
        with torch.no_grad(): lg = model(x)          # predict first (causal), then maybe adapt
        if pol == 'window':
            buf.append(x)
            if len(buf) == A.k: ssl_step(torch.cat(buf)); buf = []; upd += 1
        elif pol.startswith('oracle_au'):
            unit.append(x)
            if last:                                  # action unit complete -> one adaptation decision
                u = torch.cat(unit); unit = []
                if len(u) > A.max_unit_clips: u = u[torch.linspace(0, len(u) - 1, A.max_unit_clips).long()]
                go = True
                if mem_tau is not None:
                    with torch.no_grad(): f = F.normalize(model.backbone(u.flatten(0, 1)).mean(0), dim=0)
                    if mem and min(1 - float(f @ m) for m in mem) < mem_tau: go = False
                    else: mem.append(f)
                if go: ssl_step(u); upd += 1
    nc += 1; ncorr += int(int(lg.argmax(1)) == y)
    seg_p[sid] = seg_p.get(sid, 0) + F.softmax(lg.float(), 1)[0].cpu(); seg_y[sid] = y
    if nc % 500 == 0: print(f'[{pol} {A.src}->{A.tgt}] clips {nc} clip_acc {100*ncorr/nc:.2f} updates {upd}', flush=True)
    if A.max_clips and nc >= A.max_clips: break
seg_acc = 100 * np.mean([int(int(seg_p[s].argmax()) == seg_y[s]) for s in seg_p]) if seg_p else float('nan')
row = [time.strftime('%Y-%m-%d %H:%M'), pol, A.src, A.tgt, round(100 * ncorr / max(nc, 1), 2), round(seg_acc, 2),
       nc, len(seg_p), upd, round(time.time() - t0), A.lr, A.k, mem_tau]
print('RESULT', row, flush=True)
if not A.smoke:
    append_csv(f'{OUT}/epic_tta.csv', ['time', 'policy', 'src', 'tgt', 'clip_acc', 'seg_acc', 'n_clips', 'n_segs',
               'n_updates', 'seconds', 'lr', 'k', 'mem_tau'], row)
