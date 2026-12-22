import os, pickle, random, cv2, numpy as np, torch
from torch.utils.data import Dataset
from common import *
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

def decode(b): return cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

def to_tensor(frames, train, size=224):
    h, w = frames[0].shape[:2]; m = min(h, w)
    if train:
        c = int(m * random.uniform(0.6, 1.0)); y = random.randint(0, h - c); x = random.randint(0, w - c); flip = random.random() < 0.5
    else:
        c = m; y = (h - c) // 2; x = (w - c) // 2; flip = False
    out = []
    for f in frames:
        f = cv2.resize(f[y:y + c, x:x + c], (size, size))
        out.append(f[:, ::-1] if flip else f)
    a = (np.stack(out).astype(np.float32) / 255. - MEAN) / STD
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous()

def sample_idx(n, T, train):
    if n >= T:
        s = n / T
        return [min(n - 1, int(s * i + (random.random() * s if train else s / 2))) for i in range(T)]
    return [int(i * n / T) for i in range(T)]

class SegDataset(Dataset):
    def __init__(self, dom, split, T=8, train=False):
        self.dom, self.split, self.T, self.train = dom, split, T, train
        self.rows = [r for r in load_split(dom, split) if os.path.exists(seg_path(dom, split, r['idx']))]
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        with open(seg_path(self.dom, self.split, r['idx']), 'rb') as f: fr = pickle.load(f)['frames']
        return to_tensor([decode(fr[j]) for j in sample_idx(len(fr), self.T, self.train)], self.train), r['label']

CORR = ['gauss', 'impulse', 'defocus', 'motion', 'contrast', 'jpeg']

def apply_corruption(f, kind, sev, rng):
    """ImageNet-C-style corruption of one RGB uint8 frame. sev in 1..5."""
    s = sev - 1; x = f.astype(np.float32) / 255.
    if kind == 'gauss':
        x = x + rng.normal(0, [.08, .12, .18, .26, .38][s], x.shape)
    elif kind == 'impulse':
        a = [.03, .06, .09, .17, .27][s]; m = rng.random(x.shape[:2]); x[m < a / 2] = 0; x[(m >= a / 2) & (m < a)] = 1
    elif kind == 'defocus':
        k = [3, 5, 9, 13, 17][s]; x = cv2.GaussianBlur(x, (k, k), 0)
    elif kind == 'motion':
        k = [5, 9, 13, 17, 23][s]; ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1.0 / k; x = cv2.filter2D(x, -1, ker)
    elif kind == 'contrast':
        c = [.4, .3, .2, .1, .05][s]; m = x.mean(); x = (x - m) * c + m
    elif kind == 'jpeg':
        q = [25, 18, 15, 10, 7][s]
        _, b = cv2.imencode('.jpg', (np.clip(x, 0, 1) * 255).astype(np.uint8)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
        x = cv2.imdecode(b, cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32) / 255.
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)

def stream(dom, split, T=8, corrupt=None, sev=3, period=150):
    """Clips in temporal order: (clip[T,3,224,224], label, segment_id, video_id, is_last_clip_of_segment).
    corrupt: None | one of CORR | 'cycle' (switch corruption every `period` clips -> continual shift)."""
    n = 0
    for r in load_split(dom, split):
        p = seg_path(dom, split, r['idx'])
        if not os.path.exists(p): continue
        with open(p, 'rb') as f: fr = pickle.load(f)['frames']
        ch = [list(range(i, min(i + T, len(fr)))) for i in range(0, len(fr), T)]
        if len(ch) > 1 and len(ch[-1]) < T // 2: ch[-2] = ch[-2] + ch[-1]; ch.pop()
        for k, c in enumerate(ch):
            idx = [c[int(j * len(c) / T)] for j in range(T)]
            frames = [decode(fr[j]) for j in idx]
            kind = CORR[(n // period) % len(CORR)] if corrupt == 'cycle' else corrupt
            if kind:
                rng = np.random.default_rng(n); frames = [apply_corruption(f, kind, sev, rng) for f in frames]
            yield to_tensor(frames, False), r['label'], r['idx'], r['video_id'], k == len(ch) - 1
            n += 1
