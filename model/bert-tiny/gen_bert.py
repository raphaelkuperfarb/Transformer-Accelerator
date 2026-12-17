import json
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\rkupt\project_coop\golden")
import golden

z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bert_int.npz"))
n = 32
ubuf_d = 16384
wbuf_d = 16384
qp_d = 512
param_d = 1024
instr_d = 512

def new_accel():
    acc = golden.Accel(n, ubuf_d, wbuf_d, qp_d, param_d, instr_d)
    acc.gtab = z["gelu_tables"].flatten().tolist()
    return acc

def load_weight(acc, i):
    w = {}
    for name in ["wq", "wk", "wv", "wo", "w1", "w2"]:
        a = z[f"l{i}_{name}"]
        w[name] = acc.weights(a.shape[0], a.shape[1], mat=a.tolist())
    return w

def bert_layer(acc, x, i, w, L):
    q = acc.tensor(L, 128, f"L{i}.Q")
    k = acc.tensor(L, 128, f"L{i}.K")
    v = acc.tensor(L, 128, f"L{i}.V")
    acc.matmul(x, L, 128, 128, w["wq"], q, qp_vals=z[f"l{i}_qp_q"])
    acc.matmul(x, L, 128, 128, w["wk"], k, qp_vals=z[f"l{i}_qp_k"])
    acc.matmul(x, L, 128, 128, w["wv"], v, qp_vals=z[f"l{i}_qp_v"])

    hr = 2 * L
    ctx = acc.tensor(L, 128, f"L{i}.CTX")
    sc = []
    for h in range(2):
        sc.append(acc.tensor(L, L, f"L{i}.SC{h}"))
        acc.matmul(q + h * hr, L, 64, L, k + h * hr, sc[h],
                   b_src=True, transpose=True, qp_vals=z[f"l{i}_qp_qk"],
                   qp_cols=int(z["max_len"]))
        acc.softmax(sc[h], L, L, False)
        acc.matmul(sc[h], L, L, 64, v + h * hr, ctx + h * hr,
                   b_src=True, uns=True, qp_vals=z[f"l{i}_qp_av"])

    res1 = z[f"l{i}_res1"]
    x1 = acc.tensor(L, 128, f"L{i}.X1")
    acc.matmul(ctx, L, 128, 128, w["wo"], x1, res_base=x,
               res_scale=int(res1[0]), y_scale=int(res1[1]), res_shift=int(res1[2]),
               qp_vals=z[f"l{i}_qp_proj"])
    ln1 = acc.tensor(L, 128, f"L{i}.LN1")
    acc.layernorm(x1, L, 128, ln1, gamma=z[f"l{i}_ln1_gamma"], beta=z[f"l{i}_ln1_beta"])

    hid = acc.tensor(L, 512, f"L{i}.HID")
    acc.matmul(ln1, L, 128, 512, w["w1"], hid, gelu_sel=i, qp_vals=z[f"l{i}_qp_fc1"])

    res2 = z[f"l{i}_res2"]
    x2 = acc.tensor(L, 128, f"L{i}.X2")
    acc.matmul(hid, L, 512, 128, w["w2"], x2, res_base=ln1,
               res_scale=int(res2[0]), y_scale=int(res2[1]), res_shift=int(res2[2]),
               qp_vals=z[f"l{i}_qp_fc2"])
    ln2 = acc.tensor(L, 128, f"L{i}.LN2")
    acc.layernorm(x2, L, 128, ln2, gamma=z[f"l{i}_ln2_gamma"], beta=z[f"l{i}_ln2_beta"])
    return ln2

def build(L, tokens=None):
    assert 1 <= L <= int(z["max_len"]), f"length {L} outside 1..{int(z['max_len'])}"
    acc = new_accel()
    if tokens is not None:
        tokens = np.asarray(tokens).astype(int).tolist()
        assert len(tokens) == L, f"tokens have {len(tokens)} rows, L is {L}"
    x0 = acc.tensor(L, 128, "X0", mat=tokens)
    acc.freeze_inputs()
    x = x0
    for i in range(int(z["n_layers"])):
        w = load_weight(acc, i)
        x = bert_layer(acc, x, i, w, L)
    acc.halt()
    return acc, x0, x


def save(acc, x0, out, L, prog="bert_prog.txt", meta="bert_prog.json"):
    acc.write_script(prog)
    info = {
        "in_base": x0,
        "out_base": out,
        "start_pc": 0,
        "tokens": L,
        "dim": 128,
        "n": n,
        "instrs": len(acc.instrs),
        "s_in": float(z["s_in"]),
        "s_out": float(z["s_out"]),
    }
    with open(meta, "w") as f:
        json.dump(info, f, indent=2)
    print(f"wrote {prog} ({len(acc.instrs)} instructions) and {meta}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--len", type=int, default=int(z["max_len"]))
    args = ap.parse_args()
    acc, x0, out = build(args.len)
    save(acc, x0, out, args.len)
