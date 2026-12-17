import argparse
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'project_coop.srcs', 'sources_1', 'new')

OP_HALT, OP_MATMUL, OP_LN, OP_SM, OP_SYNC = 0, 1, 2, 3, 4
MEM_INSTR, MEM_WBUF, MEM_UBUF, MEM_PARAM, MEM_QP, MEM_GTAB = 0, 1, 2, 3, 4, 5


def load_mem(name):
    with open(os.path.join(SRC, name)) as f:
        return [int(l.strip(), 16) for l in f if l.strip()]


def sat8(v):
    return max(-128, min(127, v))


def clog2(x):
    return (x - 1).bit_length()


def ceil_div(a, b):
    return (a + b - 1) // b


def gelu(x):
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


class Accel:
    def __init__(self, n, ubuf_depth, wbuf_depth, qp_depth, param_depth, instr_depth,
                 gelu_tables=4, max_row_tiles=32, seed=1):
        self.N = n
        self.rng = random.Random(seed)
        self.ubuf_depth, self.wbuf_depth = ubuf_depth, wbuf_depth
        self.qp_depth, self.param_depth, self.instr_depth = qp_depth, param_depth, instr_depth
        self.max_row_tiles = max_row_tiles
        self.ubuf = [[0] * n for _ in range(ubuf_depth)]
        self.wbuf = [[0] * n for _ in range(wbuf_depth)]
        self.qp = [[(0, 0, 0)] * n for _ in range(qp_depth)]
        self.param = [[(0, 0)] * n for _ in range(param_depth)]
        self.gtab = [0] * (gelu_tables * 256)
        self.exp_tbl = load_mem('exp_tables.mem')
        self.inv_tbl = load_mem('inverse_tables.mem')
        self.rsqrt_tbl = load_mem('rsqrt_tables.mem')
        self.instrs = []
        self.used = {'ubuf': 0, 'wbuf': 0, 'qp': 0, 'param': 0}
        self.labels = {}
        self.ubuf_init = None
        self.checkpoints = []

    def alloc(self, kind, rows, label=None):
        base = self.used[kind]
        self.used[kind] += rows
        limit = {'ubuf': self.ubuf_depth, 'wbuf': self.wbuf_depth,
                 'qp': self.qp_depth, 'param': self.param_depth}[kind]
        assert self.used[kind] <= limit, f'{kind} overflow: {self.used[kind]} > {limit}'
        if kind == 'ubuf' and label:
            for r in range(rows):
                self.labels[base + r] = f'{label}+{r}'
        return base

    def tile_rows(self, rows, cols, stride=None):
        return ceil_div(cols, self.N) * (stride or rows)

    def store(self, mem, base, mat, stride=None):
        rows, cols = len(mat), len(mat[0])
        stride = stride or rows
        for t in range(ceil_div(cols, self.N)):
            for i in range(stride):
                mem[base + t * stride + i] = [mat[i][t * self.N + l] if i < rows and t * self.N + l < cols else 0
                                              for l in range(self.N)]

    def load(self, mem, base, rows, cols, stride=None):
        stride = stride or rows
        return [[mem[base + (c // self.N) * stride + i][c % self.N] for c in range(cols)]
                for i in range(rows)]

    def rand_mat(self, rows, cols, lo=-128, hi=127):
        return [[self.rng.randint(lo, hi) for _ in range(cols)] for _ in range(rows)]

    def tensor(self, rows, cols, label, mat=None):
        base = self.alloc('ubuf', self.tile_rows(rows, cols), label)
        if mat is not None:
            self.store(self.ubuf, base, mat)
        return base

    def weights(self, rows, cols, mat=None, lo=-64, hi=63):
        if mat is None:
            mat = self.rand_mat(rows, cols, lo, hi)
        base = self.alloc('wbuf', self.tile_rows(rows, cols))
        self.store(self.wbuf, base, mat)
        return base

    def freeze_inputs(self):
        self.ubuf_init = [row[:] for row in self.ubuf[:self.used['ubuf']]]

    def set_gelu_tables(self, scales):
        for t, s in enumerate(scales):
            for x in range(256):
                xs = x - 256 if x >= 128 else x
                self.gtab[t * 256 + x] = sat8(round(gelu(xs * s) / s))

    def encode(self, op, m=0, k=0, p=0, acts=0, w=0, out=0, res=0, b_src=0, transpose=0,
               res_en=0, relu=0, gelu_en=0, causal=0, res_scale=0, y_scale=0, res_shift=0,
               qp=0, gelu_sel=0, uns=0):
        fields = [(op, 0, 4), (m, 4, 17), (k, 21, 17), (p, 38, 17), (acts, 55, 14), (w, 69, 14),
                  (out, 83, 14), (res, 97, 14), (b_src, 111, 1), (transpose, 112, 1),
                  (res_en, 113, 1), (relu, 114, 1), (gelu_en, 115, 1), (causal, 116, 1),
                  (res_scale, 117, 16), (y_scale, 133, 16), (res_shift, 149, 5), (qp, 154, 10),
                  (gelu_sel, 164, 2), (uns, 166, 1)]
        word = 0
        for v, lo, width in fields:
            assert 0 <= v < (1 << width), f'field at bit {lo} out of range: {v}'
            word |= v << lo
        self.instrs.append(word)
        assert len(self.instrs) <= self.instr_depth

    def requant(self, acc, scale, bias, shift, relu):
        v = (acc + bias) * scale + ((1 << (shift - 1)) if shift else 0)
        v >>= shift
        if v < 0 and relu:
            return 0
        return sat8(v)

    def matmul(self, a_base, m, k, p, w_base, out_base, b_src=False, transpose=False, relu=False,
               gelu_sel=None, res_base=None, res_scale=0, y_scale=0, res_shift=0, target=100, uns=False,
               qp_vals=None, qp_cols=None):
        n = self.N
        a = self.load(self.ubuf, a_base, m, k)
        if uns:
            a = [[v & 0xFF for v in row] for row in a]
        src = self.ubuf if b_src else self.wbuf
        if transpose:
            bt = self.load(src, w_base, p, k)
            b = [[bt[c][kk] for c in range(p)] for kk in range(k)]
        else:
            b = self.load(src, w_base, k, p)
        acc = [[sum(a[i][kk] * b[kk][c] for kk in range(k)) for c in range(p)] for i in range(m)]
        cols = max(p, qp_cols or p)
        qp_base = self.alloc('qp', ceil_div(cols, n))
        if qp_vals is not None:
            assert len(qp_vals) in (p, cols), f'qp_vals has {len(qp_vals)} entries, matmul has {p} columns'
        for c in range(p if qp_vals is None else len(qp_vals)):
            if qp_vals is not None:
                scale, bias, shift = (int(v) for v in qp_vals[c])
            else:
                col = [acc[i][c] for i in range(m)]
                spread = max(1, max(abs(v) for v in col))
                bias = self.rng.randint(-spread // 8, spread // 8)
                peak = max(1, max(abs(v + bias) for v in col))
                shift = self.rng.randint(12, 20)
                scale = max(1, round(target * (1 << shift) / peak))
            row = list(self.qp[qp_base + c // n])
            row[c % n] = (scale, bias, shift)
            self.qp[qp_base + c // n] = row
        x = self.load(self.ubuf, res_base, m, p) if res_base is not None else None
        out = [[0] * p for _ in range(m)]
        for i in range(m):
            for c in range(p):
                scale, bias, shift = self.qp[qp_base + c // n][c % n]
                v = self.requant(acc[i][c], scale, bias, shift, relu)
                if gelu_sel is not None:
                    v = self.gtab[gelu_sel * 256 + (v & 0xFF)]
                if x is not None:
                    t = x[i][c] * res_scale + v * y_scale
                    v = sat8((t + (1 << (res_shift - 1))) >> res_shift)
                out[i][c] = v
        self.store(self.ubuf, out_base, out)
        self.encode(OP_MATMUL, m=m, k=k, p=p, acts=a_base, w=w_base, out=out_base,
                    res=res_base or 0, b_src=int(b_src), transpose=int(transpose),
                    res_en=int(x is not None), relu=int(relu), gelu_en=int(gelu_sel is not None),
                    res_scale=res_scale, y_scale=y_scale, res_shift=res_shift, qp=qp_base,
                    gelu_sel=gelu_sel or 0, uns=int(uns))

    def layernorm(self, base, rows, cols, out_base, eps=1, gb_frac=8, z_frac=8, gamma=None, beta=None):
        n = self.N
        chunks = ceil_div(cols, n)
        assert chunks <= self.max_row_tiles
        param_base = self.alloc('param', chunks)
        if gamma is not None:
            assert len(gamma) == cols and len(beta) == cols, 'gamma/beta must have one entry per column'
            for ch in range(chunks):
                self.param[param_base + ch] = [(int(gamma[ch * n + l]), int(beta[ch * n + l]))
                                               if ch * n + l < cols else (0, 0) for l in range(n)]
        else:
            for ch in range(chunks):
                self.param[param_base + ch] = [(self.rng.randint(4000, 12000), self.rng.randint(-2000, 2000))
                                               for _ in range(n)]
        x = self.load(self.ubuf, base, rows, cols)
        out = [[0] * cols for _ in range(rows)]
        for r in range(rows):
            sx = sum(x[r])
            sx2 = sum(v * v for v in x[r])
            var = cols * sx2 - sx * sx + eps
            lead = var.bit_length() - 1
            half = lead >> 1
            if 2 * half >= 7:
                mant = (var >> (2 * half - 7)) & 0x1FF
            else:
                mant = (var << (7 - 2 * half)) & 0x1FF
            rsqrt = self.rsqrt_tbl[mant]
            rshift = half + 15
            for c in range(cols):
                gamma, beta = self.param[param_base + c // n][c % n]
                d = cols * x[r][c] - sx
                z = (d * rsqrt + (1 << (rshift - z_frac - 1))) >> (rshift - z_frac)
                y = z * gamma + (beta << z_frac)
                y = (y + (1 << (z_frac + gb_frac - 1))) >> (z_frac + gb_frac)
                out[r][c] = sat8(y)
        self.store(self.ubuf, out_base, out)
        self.encode(OP_LN, m=rows, k=cols, acts=base, out=out_base, qp=param_base)

    def softmax(self, base, rows, cols, causal):
        x = self.load(self.ubuf, base, rows, cols)
        out = [[0] * cols for _ in range(rows)]
        for r in range(rows):
            last = r if causal else cols - 1
            valid = [c for c in range(cols) if c <= last]
            mx = max([-128] + [x[r][c] for c in valid])
            total = sum(self.exp_tbl[(mx - x[r][c]) & 0xFF] for c in valid)
            lead = total.bit_length() - 1
            inv = self.inv_tbl[(total >> (lead - 8)) & 0xFF]
            for c in valid:
                e = self.exp_tbl[(mx - x[r][c]) & 0xFF]
                scaled = ((e * inv + (1 << (lead - 1))) & 0xFFFFFFFF) >> lead
                out[r][c] = min(255, scaled)
        self.store(self.ubuf, base, out)
        self.encode(OP_SM, m=rows, k=cols, acts=base, causal=int(causal))

    def sync(self, note):
        self.encode(OP_SYNC)
        self.checkpoints.append((note, [row[:] for row in self.ubuf[:self.used['ubuf']]]))

    def halt(self):
        self.encode(OP_HALT)
        self.checkpoints.append(('final', [row[:] for row in self.ubuf[:self.used['ubuf']]]))

    def pack(self, row, w):
        return sum((row[4 * w + b] & 0xFF) << (8 * b) for b in range(4))

    def write_script(self, path, start_pc=0):
        n = self.N
        lines = [f'# N={n} instrs={len(self.instrs)} ubuf_rows={self.used["ubuf"]} '
                 f'wbuf_rows={self.used["wbuf"]} qp_rows={self.used["qp"]} param_rows={self.used["param"]}']
        for i, ins in enumerate(self.instrs):
            for j in range(8):
                lines.append(f'w {MEM_INSTR} {(i * 8 + j) * 4:x} {(ins >> (32 * j)) & 0xFFFFFFFF:08x}')
        for r in range(self.used['wbuf']):
            for w in range(n // 4):
                lines.append(f'w {MEM_WBUF} {r * n + 4 * w:x} {self.pack(self.wbuf[r], w):08x}')
        for r in range(self.used['qp']):
            for l in range(n):
                scale, bias, shift = self.qp[r][l]
                word = (r * n + l) * 4
                lines.append(f'w {MEM_QP} {word * 4:x} {scale & 0xFFFFFFFF:08x}')
                lines.append(f'w {MEM_QP} {(word + 1) * 4:x} {bias & 0xFFFFFFFF:08x}')
                lines.append(f'w {MEM_QP} {(word + 2) * 4:x} {shift:08x}')
        for r in range(self.used['param']):
            for l in range(n):
                gamma, beta = self.param[r][l]
                lines.append(f'w {MEM_PARAM} {(r * n + l) * 4:x} {((gamma & 0xFFFF) << 16) | (beta & 0xFFFF):08x}')
        for e, v in enumerate(self.gtab):
            lines.append(f'w {MEM_GTAB} {e * 4:x} {v & 0xFF:08x}')
        for r, row in enumerate(self.ubuf_init):
            for w in range(n // 4):
                lines.append(f'w {MEM_UBUF} {r * n + 4 * w:x} {self.pack(row, w):08x}')
        lines.append(f's {start_pc:x}')
        for idx, (note, image) in enumerate(self.checkpoints):
            lines.append(f'd {note}')
            for r, row in enumerate(image):
                label = self.labels.get(r, f'row{r}')
                for w in range(n // 4):
                    lines.append(f'c {r * n + 4 * w:x} {self.pack(row, w):08x} {label}')
            if idx != len(self.checkpoints) - 1:
                lines.append('s 0')
        lines.append('e')
        with open(path, 'w') as f:
            f.write('\n'.join(lines) + '\n')


def new_accel(args, seed):
    acc = Accel(args.n, args.ubuf_depth, args.wbuf_depth, args.qp_depth, args.param_depth,
                args.instr_depth, seed=seed)
    acc.set_gelu_tables([1 / 16, 1 / 32, 1 / 8, 1 / 64])
    return acc


def test_matmul(acc):
    n = acc.N
    m, k, p = 13, 3 * n, 2 * n
    a = acc.tensor(m, k, 'A', acc.rand_mat(m, k))
    w = acc.weights(k, p)
    out = acc.tensor(m, p, 'OUT')
    acc.freeze_inputs()
    acc.matmul(a, m, k, p, w, out)
    acc.halt()


def test_matmul_ops(acc):
    n = acc.N
    m, k, p = 2 * n + 3, 2 * n, 3 * n
    a = acc.tensor(m, k, 'A', acc.rand_mat(m, k))
    x = acc.tensor(m, p, 'X', acc.rand_mat(m, p))
    wt = acc.weights(p, k)
    w = acc.weights(k, p)
    o1 = acc.tensor(m, p, 'OUT_TR_RES_GELU')
    o2 = acc.tensor(m, p, 'OUT_RELU')
    o3 = acc.tensor(m, p, 'OUT_GELU3_RES')
    acc.freeze_inputs()
    acc.matmul(a, m, k, p, wt, o1, transpose=True, gelu_sel=1, res_base=x,
               res_scale=30000, y_scale=36000, res_shift=16)
    acc.matmul(a, m, k, p, w, o2, relu=True)
    acc.matmul(a, m, k, p, w, o3, relu=True, gelu_sel=3, res_base=x,
               res_scale=40000, y_scale=25000, res_shift=15)
    acc.halt()


def test_matmul_pad(acc):
    n = acc.N
    m, k1, p1, p2, p3 = 7, n + 3, 2 * n + 5, n + 1, 2 * n - 3
    a = acc.tensor(m, k1, 'A', acc.rand_mat(m, k1))
    x = acc.tensor(m, p2, 'X', acc.rand_mat(m, p2))
    w1 = acc.weights(k1, p1)
    w2t = acc.weights(p2, p1)
    w3 = acc.weights(p2, p3)
    h = acc.tensor(m, p1, 'H')
    y = acc.tensor(m, p2, 'Y')
    z = acc.tensor(m, p2, 'Z')
    o = acc.tensor(m, p3, 'OUT')
    acc.freeze_inputs()
    acc.matmul(a, m, k1, p1, w1, h, relu=True, gelu_sel=0)
    acc.matmul(h, m, p1, p2, w2t, y, transpose=True, res_base=x,
               res_scale=30000, y_scale=36000, res_shift=16)
    acc.layernorm(y, m, p2, z)
    acc.matmul(z, m, p2, p3, w3, o, gelu_sel=2)
    acc.halt()


def test_layernorm(acc):
    n = acc.N
    rows, cols = 11, 2 * n + 3
    x = acc.tensor(rows, cols, 'X', acc.rand_mat(rows, cols))
    y = acc.tensor(rows, cols, 'Y')
    x2 = acc.tensor(5, n, 'X2', acc.rand_mat(5, n, -6, 6))
    y2 = acc.tensor(5, n, 'Y2')
    acc.freeze_inputs()
    acc.layernorm(x, rows, cols, y)
    acc.layernorm(x2, 5, n, y2)
    acc.halt()


def test_softmax(acc):
    n = acc.N
    s = 2 * n
    a = acc.tensor(s, s, 'CAUSAL', acc.rand_mat(s, s))
    b = acc.tensor(7, n + 5, 'FULL', acc.rand_mat(7, n + 5, -40, 40))
    acc.freeze_inputs()
    acc.softmax(a, s, s, True)
    acc.softmax(b, 7, n + 5, False)
    acc.halt()


def test_attention(acc, s=None):
    n = acc.N
    s, dh = s or 2 * n, n
    q = acc.tensor(s, dh, 'Q', acc.rand_mat(s, dh))
    k = acc.tensor(s, dh, 'K', acc.rand_mat(s, dh))
    v = acc.tensor(s, dh, 'V', acc.rand_mat(s, dh))
    sc = acc.tensor(s, s, 'SCORES')
    ctx = acc.tensor(s, dh, 'CTX')
    acc.freeze_inputs()
    acc.matmul(q, s, dh, s, k, sc, b_src=True, transpose=True, target=60)
    acc.softmax(sc, s, s, True)
    acc.matmul(sc, s, s, dh, v, ctx, b_src=True, uns=True)
    acc.halt()


def transformer_layer(acc, x, s, d, heads, f, li):
    n = acc.N
    dh = d // heads
    assert dh % n == 0, 'd_head must be a multiple of N'
    wq, wk, wv, wo = (acc.weights(d, d) for _ in range(4))
    w1 = acc.weights(d, f)
    w2 = acc.weights(f, d)
    h1 = acc.tensor(s, d, f'L{li}.LN1')
    q = acc.tensor(s, d, f'L{li}.Q')
    k = acc.tensor(s, d, f'L{li}.K')
    v = acc.tensor(s, d, f'L{li}.V')
    sc = [acc.tensor(s, s, f'L{li}.SCORES{h}') for h in range(heads)]
    ctx = acc.tensor(s, d, f'L{li}.CTX')
    x1 = acc.tensor(s, d, f'L{li}.X1')
    h2 = acc.tensor(s, d, f'L{li}.LN2')
    hid = acc.tensor(s, f, f'L{li}.FFN_H')
    x2 = acc.tensor(s, d, f'L{li}.X2')
    head_rows = (dh // n) * s
    ops = []
    ops.append(lambda: acc.layernorm(x, s, d, h1))
    ops.append(lambda: acc.matmul(h1, s, d, d, wq, q))
    ops.append(lambda: acc.matmul(h1, s, d, d, wk, k))
    ops.append(lambda: acc.matmul(h1, s, d, d, wv, v))
    for h in range(heads):
        ops.append(lambda h=h: acc.matmul(q + h * head_rows, s, dh, s, k + h * head_rows, sc[h],
                                          b_src=True, transpose=True, target=60))
        ops.append(lambda h=h: acc.softmax(sc[h], s, s, True))
        ops.append(lambda h=h: acc.matmul(sc[h], s, s, dh, v + h * head_rows, ctx + h * head_rows,
                                          b_src=True, uns=True))
    ops.append(lambda: acc.matmul(ctx, s, d, d, wo, x1, res_base=x,
                                  res_scale=32768, y_scale=32768, res_shift=16))
    ops.append(lambda: acc.layernorm(x1, s, d, h2))
    ops.append(lambda: acc.matmul(h2, s, d, f, w1, hid, gelu_sel=li % 4))
    ops.append(lambda: acc.matmul(hid, s, f, d, w2, x2, res_base=x1,
                                  res_scale=32768, y_scale=32768, res_shift=16))
    return ops, x2


def test_model(acc, s=None, f=None):
    n = acc.N
    s, d, heads, f = s or 2 * n, 2 * n, 2, f or 8 * n
    x0 = acc.tensor(s, d, 'X0', acc.rand_mat(s, d, -100, 100))
    ops0, x = transformer_layer(acc, x0, s, d, heads, f, 0)
    ops1, _ = transformer_layer(acc, x, s, d, heads, f, 1)
    acc.freeze_inputs()
    for op in ops0:
        op()
    acc.sync('layer0')
    for op in ops1:
        op()
    acc.halt()


TESTS = {
    'matmul': test_matmul,
    'matmul_ops': test_matmul_ops,
    'matmul_pad': test_matmul_pad,
    'layernorm': test_layernorm,
    'softmax': test_softmax,
    'attention': test_attention,
    'model': test_model,
    'attention_odd': lambda acc: test_attention(acc, s=acc.N + 5),
    'model_odd': lambda acc: test_model(acc, s=acc.N + 5, f=3 * acc.N + 4),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--ubuf-depth', type=int, default=2048)
    ap.add_argument('--wbuf-depth', type=int, default=2048)
    ap.add_argument('--qp-depth', type=int, default=64)
    ap.add_argument('--param-depth', type=int, default=64)
    ap.add_argument('--instr-depth', type=int, default=64)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(HERE, 'tests'))
    ap.add_argument('tests', nargs='*', default=list(TESTS))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for i, name in enumerate(args.tests):
        acc = new_accel(args, args.seed * 100 + i)
        TESTS[name](acc)
        path = os.path.join(args.out, f'{name}.txt')
        acc.write_script(path)
        print(f'{name}: {len(acc.instrs)} instrs, ubuf {acc.used["ubuf"]} rows, '
              f'wbuf {acc.used["wbuf"]} rows, qp {acc.used["qp"]} rows -> {path}')


if __name__ == '__main__':
    main()
