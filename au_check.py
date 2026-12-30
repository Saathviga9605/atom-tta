"""ATOM bug check on OFFICIAL ViTTA pieces: does adapting per ACTION UNIT beat per-clip ViTTA on EPIC D1->D2/D3?
Official ViTTA, unchanged: BNFeatureHook (+ compute_regularization 'l1_loss'), compute_pred_consis, freeze_except_bn, collect_bn_params (BN affine, Adam).
Ours: EPIC stream, TSM-SSv2 source model, and WHEN the feature statistics restart. Predictions are always made BEFORE the update."""
import os, sys, time, json, pickle, argparse, random, inspect, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
W = f"/storage_server/{os.environ['USER']}/atom"
sys.path.insert(0, f"{W}/code/ViTTA"); sys.path.insert(1, f"{W}/code/atom")
from utils.BNS_utils import BNFeatureHook, freeze_except_bn, collect_bn_params
from utils.norm_stats_utils import compute_regularization
from utils.pred_consistency_utils import compute_pred_consis
from model import TSM, bn_layers
from dataset import stream
from common import load_split, seg_path
CONDS = ['source', 'norm', 'clip', 'fixed', 'au', 'shuffled', 'au_end', 'sup_clip', 'sup_au']
ap = argparse.ArgumentParser(); ap.add_argument('--tgt', default='D2'); ap.add_argument('--cond', required=True, choices=CONDS)
ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--lam', type=float, default=0.1)
ap.add_argument('--ck', default='src_D1ss.pth'); ap.add_argument('--outdir', default='au'); ap.add_argument('--bn_eval', type=int, default=1); ap.add_argument('--max_clips', type=int, default=0); ap.add_argument('--tag', default=''); A = ap.parse_args()
OUT = f"{W}/results/epic"; AU = f"{OUT}/{A.outdir}"; os.makedirs(AU, exist_ok=True)
name = f"{A.tag}{A.tgt}_{A.cond}_lr{A.lr:g}_s{A.seed}"; JP = f"{AU}/{name}.json"
if os.path.exists(JP): print('exists', JP); raise SystemExit(0)
torch.manual_seed(A.seed); random.seed(A.seed); np.random.seed(A.seed); dev = 'cuda'; T = 8; FIX = 3; BUFMAX = 2
ck = torch.load(f'{OUT}/{A.ck}', map_location='cpu')
model = TSM(ck['num_classes'], T, pretrained=False).to(dev); model.load_state_dict(ck['model'])
TIDX = [(i // 2) * 2 for i in range(T)]   # second view: half frame rate (temporal augmentation)
class Hook(BNFeatureHook):  # official hook; additions: on/off switch (2nd view must not move stats), restart that starts the EMA at current stats, frozen copy of source stats
    def __init__(s, m):
        BNFeatureHook.__init__(s, m, reg_type='l1_loss', running_manner=True, use_src_stat_in_reg=True, momentum=0.1)
        s.source_mean = s.source_mean.clone(); s.source_var = s.source_var.clone(); s.active = True; s.fresh = True
    def hook_fn(s, module, input, output):
        if not s.active: return
        if s.fresh:
            x = input[0]; nch = x.shape[1]
            s.mean = x.mean([0, 2, 3]).detach(); s.var = x.permute(1, 0, 2, 3).contiguous().view([nch, -1]).var(1, unbiased=False).detach(); s.fresh = False
        BNFeatureHook.hook_fn(s, module, input, output)
STAT = A.cond in ('clip', 'fixed', 'au', 'shuffled', 'au_end'); hooks = []; opt = None; names = []
if A.cond == 'source':
    model.eval(); model.requires_grad_(False)
else:
    freeze_except_bn(model, [nn.BatchNorm2d]); model.drop.eval()
    if A.bn_eval and A.cond != 'norm': model.eval()   # normalise with SOURCE stats; only BN affine adapts (train-mode BN collapses short clips)
    params, names = collect_bn_params(model, [nn.BatchNorm2d])
    if A.cond != 'norm': opt = torch.optim.Adam(params, lr=A.lr, betas=(0.9, 0.999), weight_decay=0.)
    if STAT: hooks = [Hook(b) for b in bn_layers(model)]
if A.tag == 'smoke_' and A.cond == 'clip':
    print('===== official compute_regularization =====\n' + inspect.getsource(compute_regularization)[:1200])
    print('trainable tensors:', len(names), names[:3], '...', names[-2:], '| trainable params:', sum(p.numel() for p in model.parameters() if p.requires_grad), '| hooked BN layers:', len(hooks))
def act(v):
    for h in hooks: h.active = v
def restart():
    for h in hooks: h.fresh = True
def stat_loss(l1, l2): return sum(h.r_feature for h in hooks) + A.lam * compute_pred_consis(torch.stack([l1, l2], 1))
def count(dom):
    nseg = nclip = 0
    for r in load_split(dom, 'test'):
        p = seg_path(dom, 'test', r['idx'])
        if not os.path.exists(p): continue
        with open(p, 'rb') as f: n = len(pickle.load(f)['frames'])
        c = (n + T - 1) // T
        if c > 1 and n - (c - 1) * T < T // 2: c -= 1
        nseg += 1; nclip += c
        if A.max_clips and nclip >= A.max_clips: break
    return nseg, (min(nclip, A.max_clips) if A.max_clips else nclip)
RS = set()
if A.cond == 'shuffled':
    ns, ncl = count(A.tgt); RS = set(np.random.RandomState(1000 + A.seed).choice(np.arange(1, ncl), size=max(0, min(ns - 1, ncl - 1)), replace=False).tolist())
nc = 0; seg_p, seg_y, seg_c, first = {}, {}, {}, {}; prev = None; buf, bufy = [], []; nres = upd = 0; t0 = time.time()
for x, y, sid, vid, last in stream(A.tgt, 'test', T):
    if A.max_clips and nc >= A.max_clips: break
    x = x.unsqueeze(0).to(dev); new = sid != prev
    if STAT and A.cond != 'au_end' and (nc == 0 or (A.cond == 'au' and new) or (A.cond == 'fixed' and nc % FIX == 0) or (A.cond == 'shuffled' and nc in RS)):
        restart(); nres += 1
    if A.cond in ('clip', 'fixed', 'au', 'shuffled'):
        act(True); l1 = model(x); act(False); l2 = model(x[:, TIDX])
        loss = stat_loss(l1, l2); opt.zero_grad(); loss.backward(); opt.step(); upd += 1; logit = l1.detach()
    else:
        act(False)
        with torch.no_grad(): logit = model(x)
        if A.cond == 'sup_clip':
            l = F.cross_entropy(model(x), torch.tensor([int(y)], device=dev)); opt.zero_grad(); l.backward(); opt.step(); upd += 1
        elif A.cond in ('au_end', 'sup_au'):
            buf.append(x[0]); bufy.append(int(y)); buf, bufy = buf[-BUFMAX:], bufy[-BUFMAX:]
            if last:
                xb = torch.stack(buf)
                if A.cond == 'sup_au': l = F.cross_entropy(model(xb), torch.tensor(bufy, device=dev))
                else:
                    restart(); nres += 1; act(True); l1b = model(xb); act(False); l2b = model(xb[:, TIDX]); l = stat_loss(l1b, l2b)
                opt.zero_grad(); l.backward(); opt.step(); upd += 1; buf, bufy = [], []
    pr = F.softmax(logit.float(), 1)[0].cpu(); ok = int(pr.argmax()) == int(y)
    seg_p[sid] = seg_p.get(sid, 0) + pr; seg_y[sid] = int(y); seg_c.setdefault(sid, []).append(ok)
    if new: first[sid] = ok
    prev = sid; nc += 1
sids = sorted(seg_p); segok = [int(int(seg_p[s].argmax()) == seg_y[s]) for s in sids]
res = dict(tgt=A.tgt, cond=A.cond, lr=A.lr, seed=A.seed, lam=A.lam, n_clips=nc, n_seg=len(sids), n_restart=nres, n_updates=upd,
           n_trainable=int(sum(p.numel() for p in model.parameters() if p.requires_grad)), n_param_tensors=len(names),
           clip_acc=100 * float(np.mean([c for s in sids for c in seg_c[s]])), seg_acc=100 * float(np.mean(segok)), first_acc=100 * float(np.mean([first[s] for s in sids])),
           seconds=round(time.time() - t0, 1), sids=[int(s) for s in sids], seg_ok=segok, first_ok=[int(first[s]) for s in sids], segclip=[float(np.mean(seg_c[s])) for s in sids])
json.dump(res, open(JP, 'w')); print(name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items() if not isinstance(v, list)}, flush=True)
