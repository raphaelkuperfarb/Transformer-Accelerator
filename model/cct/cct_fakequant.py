import argparse
import json
import sys

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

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
                out[k] = torch.quantile(torch.cat(v), pct / 100).item()
        return out


class Runner:
    def __init__(self, model):
        self.m = model
        self.enable = set()
        self.scales = {}
        self.obs = None
        self.wq = {}
        for mod in model.modules():
            if isinstance(mod, torch.nn.Linear):
                self.wq[id(mod)] = fq_weight(mod.weight.detach())

    def act(self, key, x, observe=True):
        if self.obs is not None:
            if observe:
                self.obs.add(key, x)
            return x
        if 'act' not in self.enable:
            return x
        return fq(x, self.scales[key])

    def linear(self, mod, x, in_key):
        w, b = mod.weight, mod.bias
        if self.obs is None and 'weight' in self.enable:
            w, sw = self.wq[id(mod)]
            if b is not None and 'act' in self.enable:
                step = self.scales[in_key] * sw
                b = torch.round(b / step) * step
        return F.linear(x, w, b)

    def logits(self, key, lg):
        if self.obs is not None:
            self.obs.add_logits(key, lg)
            return lg
        if 'softmax' in self.enable:
            return fq(lg, SM_SCALE)
        return lg

    def probs(self, p):
        if self.obs is None and 'softmax' in self.enable:
            return torch.clamp(torch.round(p * 256), 0, 255) / 256
        return p

    def __call__(self, img):
        m = self.m
        c = m.classifier
        x = m.tokenizer(img)
        if c.positional_emb is not None:
            x = x + c.positional_emb
        x = self.act('in', x)
        for i, blk in enumerate(c.blocks):
            p = f'l{i}.'
            at = blk.self_attn
            h = self.act(p + 'ln1', blk.pre_norm(x))
            B, N, C = h.shape
            H = at.num_heads
            D = C // H
            q, k, v = self.linear(at.qkv, h, p + 'ln1').split(C, dim=-1)
            q = self.act(p + 'q', q).view(B, N, H, D).transpose(1, 2)
            k = self.act(p + 'k', k).view(B, N, H, D).transpose(1, 2)
            v = self.act(p + 'v', v).view(B, N, H, D).transpose(1, 2)
            lg = self.logits(p + 'logits', (q @ k.transpose(-2, -1)) * at.scale)
            pr = self.probs(lg.softmax(dim=-1))
            o = self.act(p + 'attn', (pr @ v).transpose(1, 2).reshape(B, N, C))
            y = self.act(p + 'proj', self.linear(at.proj, o, p + 'attn'))
            x = self.act(p + 'res1', x + y)
            x = self.act(p + 'ln2', blk.norm1(x))
            f = self.act(p + 'fc1', self.linear(blk.linear1, x, p + 'ln2'))
            f = self.act(p + 'fc1', F.gelu(f), observe=False)
            y = self.act(p + 'fc2', self.linear(blk.linear2, f, p + 'fc1'))
            x = self.act(p + 'res2', x + y)
        x = self.act('out', c.norm(x))
        g = c.attention_pool.weight
        if self.obs is None and 'weight' in self.enable:
            g = fq(g, g.abs().max() / 127, -127, 127)
        sc = self.logits('pool_logits', torch.matmul(x, g.t()).transpose(-1, -2))
        w = self.probs(F.softmax(sc, dim=-1))
        x = self.act('pooled', torch.matmul(w, x).squeeze(-2))
        return self.act('cls', self.linear(c.fc, x, 'pooled'))


def load_model(args):
    sys.path.insert(0, args.repo)
    import src
    model = getattr(src, args.model)(pretrained=False, progress=False)
    sd = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    if isinstance(sd, torch.nn.Module):
        sd = sd.state_dict()
    for key in ('state_dict_ema' if args.ema else 'state_dict', 'state_dict', 'model'):
        if isinstance(sd, dict) and key in sd:
            sd = sd[key]
            break
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    model.load_state_dict(sd)
    return model.eval()


@torch.no_grad()
def evaluate(fn, loader, dev):
    correct = total = 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        correct += (fn(x).argmax(-1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--repo', default='../Compact-Transformers')
    ap.add_argument('--model', default='cct_4_3x2_32')
    ap.add_argument('--ema', action='store_true')
    ap.add_argument('--data', default='data')
    ap.add_argument('--calib', type=int, default=512)
    ap.add_argument('--pct', type=float, default=99.99)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--mean', type=float, nargs=3, default=[0.4914, 0.4822, 0.4465])
    ap.add_argument('--std', type=float, nargs=3, default=[0.2470, 0.2435, 0.2616])
    ap.add_argument('--out', default='cct_scales.json')
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(args).to(dev)
    run = Runner(model)

    tf = T.Compose([T.ToTensor(), T.Normalize(args.mean, args.std)])
    train = torchvision.datasets.CIFAR10(args.data, train=True, download=True, transform=tf)
    test = torchvision.datasets.CIFAR10(args.data, train=False, download=True, transform=tf)
    idx = torch.randperm(len(train), generator=torch.Generator().manual_seed(0))[:args.calib]
    calib = DataLoader(Subset(train, idx.tolist()), batch_size=args.batch)
    if args.limit:
        test = Subset(test, range(args.limit))
    test = DataLoader(test, batch_size=args.batch)

    x0, _ = next(iter(test))
    x0 = x0.to(dev)
    diff = (run(x0) - model(x0)).abs().max().item()
    print(f'mirror vs model max |diff| = {diff:.2e}')
    if diff > 1e-3:
        print('mirror does not match the model, fix before trusting results')

    run.obs = Observer()
    for x, _ in calib:
        run(x.to(dev))
    obs = run.obs
    run.obs = None
    ranges = obs.ranges(args.pct)
    run.scales = {k: max(r, 1e-8) / 127 for k, r in ranges.items()}

    print(f'\n{"tensor":<14}{"max":>10}{"p" + str(args.pct):>12}{"scale":>12}')
    for k in ranges:
        print(f'{k:<14}{obs.peak[k]:>10.3f}{ranges[k]:>12.3f}{run.scales[k]:>12.5f}')

    print(f'\nsoftmax input range is [{-128 * SM_SCALE}, {127 * SM_SCALE}] (SCALE = {SM_SCALE})')
    for k, (hi, lo, n) in obs.clip.items():
        print(f'{k:<14}max |logit| {obs.peak[k]:7.2f}   clipped high {100 * hi / n:7.4f}%   low {100 * lo / n:7.4f}%')

    configs = [('float', ()), ('weights', ('weight',)), ('activations', ('act',)),
               ('softmax', ('softmax',)), ('all', GROUPS)]
    results = {'model': evaluate(model, test, dev)}
    print(f'\n{"config":<14}{"acc %":>8}')
    print(f'{"model":<14}{results["model"]:>8.2f}')
    for name, groups in configs:
        run.enable = set(groups)
        results[name] = evaluate(run, test, dev)
        print(f'{name:<14}{results[name]:>8.2f}')

    with open(args.out, 'w') as f:
        json.dump({'pct': args.pct, 'calib': args.calib, 'sm_scale': SM_SCALE,
                   'ranges': ranges, 'peaks': obs.peak, 'scales': run.scales,
                   'logit_clip': obs.clip, 'accuracy': results}, f, indent=2)
    print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()
