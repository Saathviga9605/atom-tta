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

def stream(dom, split, T=8):
    """Clips in temporal order: (clip[T,3,224,224], label, segment_id, video_id, is_last_clip_of_segment)."""
    for r in load_split(dom, split):
        p = seg_path(dom, split, r['idx'])
        if not os.path.exists(p): continue
        with open(p, 'rb') as f: fr = pickle.load(f)['frames']
        ch = [list(range(i, min(i + T, len(fr)))) for i in range(0, len(fr), T)]
        if len(ch) > 1 and len(ch[-1]) < T // 2: ch[-2] = ch[-2] + ch[-1]; ch.pop()
        for k, c in enumerate(ch):
            idx = [c[int(j * len(c) / T)] for j in range(T)]
            yield to_tensor([decode(fr[j]) for j in idx], False), r['label'], r['idx'], r['video_id'], k == len(ch) - 1
