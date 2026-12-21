import torch, torch.nn as nn, torchvision

class TemporalShift(nn.Module):
    def __init__(self, net, T, fold_div=8):
        super().__init__(); self.net, self.T, self.fd = net, T, fold_div
    def forward(self, x):
        nt, c, h, w = x.shape; x = x.view(nt // self.T, self.T, c, h, w); f = c // self.fd
        out = torch.zeros_like(x)
        out[:, :-1, :f] = x[:, 1:, :f]; out[:, 1:, f:2 * f] = x[:, :-1, f:2 * f]; out[:, :, 2 * f:] = x[:, :, 2 * f:]
        return self.net(out.view(nt, c, h, w))

class TSM(nn.Module):
    def __init__(self, num_classes, T=8, pretrained=True, dropout=0.5):
        super().__init__()
        try: r = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        except AttributeError: r = torchvision.models.resnet50(pretrained=pretrained)
        for layer in [r.layer1, r.layer2, r.layer3, r.layer4]:
            for b in layer: b.conv1 = TemporalShift(b.conv1, T)
        r.fc = nn.Identity(); self.backbone, self.T = r, T
        self.drop = nn.Dropout(dropout); self.fc = nn.Linear(2048, num_classes)
    def forward(self, x):  # x: B,T,3,H,W
        b, t = x.shape[:2]
        return self.fc(self.drop(self.backbone(x.flatten(0, 1)))).view(b, t, -1).mean(1)

def bn_layers(m): return [x for x in m.modules() if isinstance(x, nn.BatchNorm2d)]

class StatHook:
    """Stores per-channel spatiotemporal mean/var of a BN layer's input from the last forward."""
    def __init__(self, bn): self.mean = self.var = None; self.h = bn.register_forward_hook(self)
    def __call__(self, mod, inp, out):
        x = inp[0]; self.mean = x.mean((0, 2, 3)); self.var = x.var((0, 2, 3), unbiased=False)
    def remove(self): self.h.remove()

@torch.no_grad()
def compute_src_stats(model, loader, max_batches=150):
    model.eval(); hooks = [StatHook(b) for b in bn_layers(model)]; acc = None; n = 0
    for i, (x, _) in enumerate(loader):
        if i >= max_batches: break
        model(x.cuda()); cur = [(h.mean.float(), h.var.float()) for h in hooks]
        acc = cur if acc is None else [(a + m, b + v) for (a, b), (m, v) in zip(acc, cur)]; n += 1
    for h in hooks: h.remove()
    return [(a.cpu() / n, b.cpu() / n) for a, b in acc]

def load_k400(model, path):
    """Map an MMAction2 TSM-R50 Kinetics-400 checkpoint onto our backbone by canonical name + shape."""
    import re, torch
    sd = torch.load(path, map_location='cpu'); sd = sd.get('state_dict', sd)
    def canon_ck(k):
        k = k[len('backbone.'):].replace('.net', '')
        k = re.sub(r'downsample\.conv\.', 'downsample.0.', k); k = re.sub(r'downsample\.bn\.', 'downsample.1.', k)
        k = re.sub(r'conv(\d)\.bn\.', r'bn\1.', k); k = re.sub(r'(conv\d)\.conv\.', r'\1.', k)
        return k
    ck = {canon_ck(k): v for k, v in sd.items() if k.startswith('backbone.') and 'num_batches_tracked' not in k}
    tgt = model.backbone.state_dict(); new, miss = {}, []
    for k, v in tgt.items():
        if 'num_batches_tracked' in k: continue
        c = k.replace('.net', '')
        if c in ck and ck[c].shape == v.shape: new[k] = ck[c]
        else: miss.append((k, c, tuple(v.shape), tuple(ck[c].shape) if c in ck else None))
    if miss:
        print('UNMATCHED (ours, canonical, our shape, ckpt shape):'); [print(' ', m) for m in miss[:10]]
        print('ckpt sample keys:', [k for k in sd if k.startswith('backbone.')][:12])
        raise SystemExit(f'{len(miss)} tensors unmatched - not loading')
    model.backbone.load_state_dict(new, strict=False)
    print(f'loaded K400 weights into {len(new)}/{len(new)} backbone tensors', flush=True)
