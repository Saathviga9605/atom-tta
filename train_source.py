import os, time, argparse, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from common import *
from dataset import SegDataset
from model import TSM, compute_src_stats
ap = argparse.ArgumentParser()
ap.add_argument('--src', default='D1'); ap.add_argument('--epochs', type=int, default=25); ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--lr', type=float, default=0.005); ap.add_argument('--init', default=''); ap.add_argument('--tag', default=''); ap.add_argument('--workers', type=int, default=8)
A = ap.parse_args(); T = 8; os.makedirs(OUT, exist_ok=True); torch.manual_seed(0)
SRCS = A.src.split(','); SN = ''.join(SRCS) + A.tag
from torch.utils.data import ConcatDataset
_parts = [SegDataset(s, 'train', T, True) for s in SRCS]; tr = ConcatDataset(_parts); assert len(tr) > 0, 'no cached training segments'
NC = max(r['label'] for p in _parts for r in p.rows) + 1; print('train segments', len(tr), 'classes', NC, flush=True)
dl = DataLoader(tr, A.bs, shuffle=True, num_workers=A.workers, drop_last=True, pin_memory=True, persistent_workers=True)
model = TSM(NC, T).cuda()
if A.init:
    from model import load_k400; load_k400(model, A.init)
opt = torch.optim.SGD(model.parameters(), lr=A.lr, momentum=0.9, weight_decay=5e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, A.epochs * len(dl)); scaler = torch.cuda.amp.GradScaler()

def evaluate(dom):
    ds = SegDataset(dom, 'test', T, False)
    if len(ds) == 0: return float('nan'), 0
    model.eval(); c = n = 0
    with torch.no_grad(), torch.cuda.amp.autocast():
        for x, y in DataLoader(ds, 16, num_workers=A.workers):
            c += (model(x.cuda()).argmax(1).cpu() == y).sum().item(); n += len(y)
    return round(100 * c / n, 2), n

for ep in range(A.epochs):
    model.train(); t0 = time.time(); L = C = N = 0
    for x, y in dl:
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        with torch.cuda.amp.autocast(): out = model(x); loss = F.cross_entropy(out, y)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        L += loss.item() * len(y); C += (out.argmax(1) == y).sum().item(); N += len(y)
    msg = f'epoch {ep} loss {L/N:.3f} train_acc {100*C/N:.1f} ({time.time()-t0:.0f}s)'
    if ep % 5 == 4 or ep == A.epochs - 1: msg += ' | ' + ' '.join(f'{d}:{evaluate(d)[0]}' for d in DOM)
    print(msg, flush=True)
    torch.save({'model': model.state_dict(), 'num_classes': NC, 'epoch': ep}, f'{OUT}/src_{SN}.pth')

stats = compute_src_stats(model, DataLoader(ConcatDataset([SegDataset(s, 'train', T, False) for s in SRCS]), 8, num_workers=A.workers))
torch.save(stats, f'{OUT}/srcstats_{SN}.pt')
for d in DOM:
    acc, n = evaluate(d)
    append_csv(f'{OUT}/epic_source.csv', ['src', 'tgt', 'seg_acc', 'n_segs'], [SN, d, acc, n])
print('TRAIN DONE')
