import torch

SM_SCALE = 0.0625
GROUPS = ('weight', 'act', 'softmax')


def fq(x, s, lo=-128, hi=127):
    return torch.clamp(torch.round(x / s), lo, hi) * s


def fq_weight(w):
    s = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
    return torch.clamp(torch.round(w / s), -127, 127) * s, s.squeeze(1)


class Observer:
    def __init__(self, samples=200000):
        self.samples = samples
        self.data = {}
        self.peak = {}
        self.clip = {}

    def add(self, key, x):
        a = x.detach().abs().flatten().float()
        self.peak[key] = max(self.peak.get(key, 0.0), a.max().item())
        if a.numel() > self.samples:
            a = a[torch.randint(0, a.numel(), (self.samples,), device=a.device)]
        self.data.setdefault(key, []).append(a.cpu())

    def add_logits(self, key, lg):
        self.add(key, lg)
        hi = 127 * SM_SCALE
        lo = -128 * SM_SCALE
        c = self.clip.setdefault(key, [0, 0, 0])
        c[0] += (lg > hi).sum().item()
        c[1] += (lg < lo).sum().item()
        c[2] += lg.numel()

    def ranges(self, pct):
        out = {}
        for k, v in self.data.items():
            if pct >= 100:
                out[k] = self.peak[k]
            else:
                a = torch.cat(v)
                if a.numel() > 16_000_000:
                    a = a[torch.randint(0, a.numel(), (16_000_000,))]
                out[k] = torch.quantile(a, pct / 100).item()
        return out
