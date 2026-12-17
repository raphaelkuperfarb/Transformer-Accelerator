import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, BertForSequenceClassification

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fakequant_utils import SM_SCALE, GROUPS, fq, fq_weight, Observer


class BertRunner:
    def __init__(self, model):
        self.m = model
        self.heads = model.config.num_attention_heads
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

    def embed(self, ids):
        e = self.m.bert.embeddings
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = e.word_embeddings(ids) + e.position_embeddings(pos)[None] + e.token_type_embeddings(torch.zeros_like(ids))
        return e.LayerNorm(x)

    def encoder(self, x):
        x = self.act('in', x)
        prev = 'in'
        for i, lyr in enumerate(self.m.bert.encoder.layer):
            p = f'l{i}.'
            sa = lyr.attention.self
            B, T, C = x.shape
            H = self.heads
            D = C // H
            q = self.act(p + 'q', self.linear(sa.query, x, prev)).view(B, T, H, D).transpose(1, 2)
            k = self.act(p + 'k', self.linear(sa.key, x, prev)).view(B, T, H, D).transpose(1, 2)
            v = self.act(p + 'v', self.linear(sa.value, x, prev)).view(B, T, H, D).transpose(1, 2)
            lg = self.logits(p + 'logits', (q @ k.transpose(-2, -1)) * (D ** -0.5))
            pr = self.probs(lg.softmax(dim=-1))
            o = self.act(p + 'attn', (pr @ v).transpose(1, 2).reshape(B, T, C))
            y = self.act(p + 'proj', self.linear(lyr.attention.output.dense, o, p + 'attn'))
            x1 = self.act(p + 'res1', x + y)
            x1 = self.act(p + 'ln1', lyr.attention.output.LayerNorm(x1))
            h = self.act(p + 'fc1', self.linear(lyr.intermediate.dense, x1, p + 'ln1'))
            h = self.act(p + 'fc1', F.gelu(h), observe=False)
            y2 = self.act(p + 'fc2', self.linear(lyr.output.dense, h, p + 'fc1'))
            x2 = self.act(p + 'res2', x1 + y2)
            x = self.act(p + 'ln2', lyr.output.LayerNorm(x2))
            prev = p + 'ln2'
        return x

    def head(self, x):
        pooled = torch.tanh(self.m.bert.pooler.dense(x[:, 0]))
        return self.m.classifier(pooled)

    def __call__(self, ids):
        return self.head(self.encoder(self.embed(ids)))


def encode(tok, sentences, max_len, dev):
    return [torch.tensor([tok(s, truncation=True, max_length=max_len)["input_ids"]], device=dev) for s in sentences]


@torch.no_grad()
def evaluate(fn, samples):
    correct = 0
    for ids, label in samples:
        correct += int(fn(ids)[0].argmax().item() == label)
    return 100.0 * correct / len(samples)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='bert_tiny_sst2/final')
    ap.add_argument('--calib', type=int, default=512)
    ap.add_argument('--pct', type=float, default=99.99)
    ap.add_argument('--max-len', type=int, default=64)
    ap.add_argument('--out', default='bert_scales.json')
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model = BertForSequenceClassification.from_pretrained(args.ckpt).eval().to(dev)
    run = BertRunner(model)

    ds = load_dataset('nyu-mll/glue', 'sst2')
    train = ds['train']
    picks = random.Random(0).sample(range(len(train)), args.calib)
    calib = encode(tok, [train[i]['sentence'] for i in picks], args.max_len, dev)
    val = ds['validation']
    val_ids = encode(tok, val['sentence'], args.max_len, dev)
    samples = list(zip(val_ids, val['label']))
    lengths = [ids.shape[1] for ids, _ in samples]
    print(f'device {dev} | {len(samples)} validation sentences, length {min(lengths)}..{max(lengths)} tokens')

    diff = max((run(ids) - model(input_ids=ids).logits).abs().max().item() for ids, _ in samples[:20])
    print(f'mirror vs model max |diff| = {diff:.2e}')
    if diff > 1e-3:
        print('mirror does not match the model, fix before trusting results')

    t0 = time.time()
    run.obs = Observer(samples=4096)
    for ids in calib:
        run(ids)
    obs = run.obs
    run.obs = None
    ranges = obs.ranges(args.pct)
    run.scales = {k: max(r, 1e-8) / 127 for k, r in ranges.items()}
    print(f'calibrated on {len(calib)} training sentences in {time.time() - t0:.1f} s')

    print(f'\n{"tensor":<14}{"max":>10}{"p" + str(args.pct):>12}{"scale":>12}')
    for k in ranges:
        print(f'{k:<14}{obs.peak[k]:>10.3f}{ranges[k]:>12.3f}{run.scales[k]:>12.5f}')

    print(f'\nsoftmax input range is [{-128 * SM_SCALE}, {127 * SM_SCALE}] (SCALE = {SM_SCALE})')
    for k, (hi, lo, n) in obs.clip.items():
        print(f'{k:<14}max |logit| {obs.peak[k]:7.2f}   clipped high {100 * hi / n:7.4f}%   low {100 * lo / n:7.4f}%')

    configs = [('float', ()), ('weights', ('weight',)), ('activations', ('act',)),
               ('softmax', ('softmax',)), ('all', GROUPS)]
    results = {'model': evaluate(lambda ids: model(input_ids=ids).logits, samples)}
    print(f'\n{"config":<14}{"acc %":>8}')
    print(f'{"model":<14}{results["model"]:>8.2f}')
    for name, groups in configs:
        run.enable = set(groups)
        results[name] = evaluate(run, samples)
        print(f'{name:<14}{results[name]:>8.2f}')

    with open(args.out, 'w') as f:
        json.dump({'pct': args.pct, 'calib': args.calib, 'max_len': args.max_len, 'sm_scale': SM_SCALE,
                   'ranges': ranges, 'peaks': obs.peak, 'scales': run.scales,
                   'logit_clip': obs.clip, 'accuracy': results}, f, indent=2)
    print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()
