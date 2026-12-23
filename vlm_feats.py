"""Extract frozen video-language features for EPIC streams + text prototypes. One model per call; resumable."""
import os, glob, argparse, numpy as np, torch, torch.nn.functional as F
W = f"/storage_server/{os.environ['USER']}/atom"; HF = f"{W}/pretrained/hf"
os.environ.setdefault('HF_HOME', HF); os.environ.setdefault('HF_HUB_CACHE', HF)
from torch.utils.data import DataLoader
from common import SPLITS, _read
from dataset import SegDataset, stream
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True, choices=['clip_b16', 'clip_l14', 'xclip'])
ap.add_argument('--selftest', action='store_true'); ap.add_argument('--device', default='cuda'); A = ap.parse_args(); dev = A.device
FD = f"{W}/results/vlm/feats"; os.makedirs(FD, exist_ok=True)
IM = (torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225]))
CL = (torch.tensor([0.48145466, 0.4578275, 0.40821073]), torch.tensor([0.26862954, 0.26130258, 0.27577711]))
def renorm(x):  # ImageNet-normalised -> CLIP-normalised
    v = lambda t: t.view(1, 3, 1, 1); sh = x.shape; x = x.reshape(-1, 3, sh[-2], sh[-1])
    return ((x * v(IM[1]) + v(IM[0]) - v(CL[0])) / v(CL[1])).reshape(sh)
def verb_names():
    p = sorted(glob.glob(f"{SPLITS}/**/D1_train*.pkl", recursive=True))[0]; df = _read(p); c = {k.lower(): k for k in df.columns}
    if 'verb' in c:
        g = df.groupby(c['verb_class'])[c['verb']].agg(lambda s: s.value_counts().index[0])
        return [str(g[i]).replace('-', ' ').split(':')[0] for i in range(8)]
    return ['take', 'put', 'wash', 'open', 'close', 'insert', 'cut', 'mix']
def ger1(v):
    irr = {'put': 'putting', 'cut': 'cutting', 'get': 'getting', 'set': 'setting', 'stir': 'stirring', 'pat': 'patting', 'shut': 'shutting'}
    if v in irr: return irr[v]
    if v.endswith('ie'): return v[:-2] + 'ying'
    if v.endswith('e') and not v.endswith('ee'): return v[:-1] + 'ing'
    return v + 'ing'
def ger(v): p = v.strip().lower().split(); return ' '.join([ger1(p[0])] + p[1:])
TEMPL = ['a first-person video of a person {g} something.', 'a photo of hands {g} an object.', 'someone is {g} something in a kitchen.', '{g}.']
AC = dict(device_type='cuda', dtype=torch.float16, enabled=(dev == 'cuda'))
if A.model.startswith('clip'):
    import open_clip
    name = {'clip_b16': 'ViT-B-16', 'clip_l14': 'ViT-L-14'}[A.model]
    m, _, _ = open_clip.create_model_and_transforms(name, pretrained='openai', cache_dir=HF); m = m.to(dev).eval(); tok = open_clip.get_tokenizer(name)
    def enc_clips(x):
        B, T = x.shape[:2]; f = F.normalize(m.encode_image(x.flatten(0, 1)).float(), dim=-1).view(B, T, -1).mean(1); return F.normalize(f, dim=-1)
    def enc_text(s): return F.normalize(m.encode_text(tok(s).to(dev)).float(), dim=-1)
else:
    from transformers import XCLIPModel, XCLIPProcessor
    mid = 'microsoft/xclip-base-patch32'; m = XCLIPModel.from_pretrained(mid, cache_dir=HF).to(dev).eval(); proc = XCLIPProcessor.from_pretrained(mid, cache_dir=HF)
    def enc_clips(x): return F.normalize(m.get_video_features(pixel_values=x).float(), dim=-1)
    def enc_text(s):
        t = proc.tokenizer(s, padding=True, return_tensors='pt'); return F.normalize(m.get_text_features(**{k: v.to(dev) for k, v in t.items()}).float(), dim=-1)
@torch.no_grad()
def enc(batch):
    with torch.autocast(**AC): return enc_clips(renorm(torch.stack(batch)).to(dev)).float().cpu().numpy()
names = verb_names(); print('verb classes:', names, flush=True)
with torch.no_grad(), torch.autocast(**AC):
    T = torch.stack([enc_text([t.format(g=ger(v)) for v in names]) for t in TEMPL]).float().cpu().numpy()
print('text prototypes', T.shape, '| example prompt:', TEMPL[0].format(g=ger(names[0])), flush=True)
if A.selftest:
    buf = []
    for i, (x, y, sid, vid, last) in enumerate(stream('D2', 'test', 8)):
        buf.append(x)
        if len(buf) == 4: break
    f = enc(buf); print('SELFTEST feats', f.shape, 'norms', np.linalg.norm(f, axis=1).round(3)); raise SystemExit(0)
np.savez(f"{FD}/text_{A.model}.npz", T=T, names=np.array(names))
for dom in ['D1', 'D2', 'D3']:
    out = f"{FD}/{A.model}_{dom}_test.npz"
    if os.path.exists(out): print('skip', out); continue
    X, Y, S, V, L, buf = [], [], [], [], [], []
    for x, y, sid, vid, last in stream(dom, 'test', 8):
        buf.append(x); Y.append(y); S.append(sid); V.append(vid); L.append(last)
        if len(buf) == 32: X.append(enc(buf)); buf = []
    if buf: X.append(enc(buf))
    np.savez(out, X=np.concatenate(X).astype(np.float16), y=np.array(Y), sid=np.array(S), vid=np.array(V), last=np.array(L)); print('saved', out, len(Y), flush=True)
for dom in ['D1', 'D3']:
    out = f"{FD}/{A.model}_{dom}_train.npz"
    if os.path.exists(out): print('skip', out); continue
    X, Y = [], []
    for x, y in DataLoader(SegDataset(dom, 'train', 8, False), 32, num_workers=8):
        X.append(enc(list(x))); Y.append(y.numpy())
    np.savez(out, X=np.concatenate(X).astype(np.float16), y=np.concatenate(Y)); print('saved', out, flush=True)
print('FEATS DONE', A.model)
