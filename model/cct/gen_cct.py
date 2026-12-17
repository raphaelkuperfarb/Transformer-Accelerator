import json
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\rkupt\project_coop\golden")
import golden

z = np.load("cct4_int.npz")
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
        w[name] = acc.weights(128, 128, mat=z[f"l{i}_{name}"].tolist()) 
    return w

def cct_layer(acc, x, i, w):
    ln1 = acc.tensor(64, 128, f"L{i}.LN1")
    acc.layernorm(x, 64, 128, ln1, gamma=z[f"l{i}_ln1_gamma"], beta=z[f"l{i}_ln1_beta"])
    q = acc.tensor(64, 128, f"L{i}.Q")
    k = acc.tensor(64, 128, f"L{i}.K")
    v = acc.tensor(64, 128, f"L{i}.V")
    acc.matmul(ln1, 64, 128, 128, w["wq"], q, qp_vals=z[f"l{i}_qp_q"])
    acc.matmul(ln1, 64, 128, 128, w["wk"], k, qp_vals=z[f"l{i}_qp_k"])
    acc.matmul(ln1, 64, 128, 128, w["wv"], v, qp_vals=z[f"l{i}_qp_v"])
    ctx = acc.tensor(64, 128, f"L{i}.CTX")
    sc = []
    for h in range(2):
        sc.append(acc.tensor(64, 64, f"L{i}.SC{h}"))
        acc.matmul(q + h * 128, 64, 64, 64, k + h * 128, sc[h],
           b_src=True, transpose=True, qp_vals=z[f"l{i}_qp_qk"])
        acc.softmax(sc[h], 64, 64, False)
        acc.matmul(sc[h], 64, 64, 64, v + h * 128, ctx + h * 128,
           b_src=True, uns=True, qp_vals=z[f"l{i}_qp_av"])

    res1 = z[f"l{i}_res1"]
    x1 = acc.tensor(64, 128, f"L{i}.X1")
    acc.matmul(ctx, 64, 128, 128, w["wo"], x1, res_base=x,
               res_scale=int(res1[0]), y_scale=int(res1[1]), res_shift=int(res1[2]),
               qp_vals=z[f"l{i}_qp_proj"])

    ln2 = acc.tensor(64, 128, f"L{i}.LN2")
    acc.layernorm(x1, 64, 128, ln2, gamma=z[f"l{i}_ln2_gamma"], beta=z[f"l{i}_ln2_beta"])

    hid = acc.tensor(64, 128, f"L{i}.HID")
    acc.matmul(ln2, 64, 128, 128, w["w1"], hid, gelu_sel=i, qp_vals=z[f"l{i}_qp_fc1"])

    res2 = z[f"l{i}_res2"]
    x2 = acc.tensor(64, 128, f"L{i}.X2")
    acc.matmul(hid, 64, 128, 128, w["w2"], x2, res_base=ln2,
               res_scale=int(res2[0]), y_scale=int(res2[1]), res_shift=int(res2[2]),
               qp_vals=z[f"l{i}_qp_fc2"])
    return x2

def build(tokens=None):
    acc = new_accel()
    if tokens is not None:
        tokens = np.asarray(tokens).astype(int).tolist()
    x0 = acc.tensor(64, 128, "X0", mat=tokens)
    pool = "pool_g" in z.files
    if pool:
        g = acc.tensor(1, 128, "POOL.G", mat=[z["pool_g"].astype(int).tolist()])
    x = x0
    acc.freeze_inputs()
    for i in range(4):
        w = load_weight(acc, i)
        x = cct_layer(acc, x, i, w)
    out = acc.tensor(64, 128, "OUT")
    acc.layernorm(x, 64, 128, out, gamma=z["lnf_gamma"], beta=z["lnf_beta"])
    logits = None
    if pool:
        sc = acc.tensor(1, 64, "POOL.SC")
        acc.matmul(g, 1, 128, 64, out, sc, b_src=True, transpose=True, qp_vals=z["qp_pool"])
        acc.softmax(sc, 1, 64, False)
        pooled = acc.tensor(1, 128, "POOL.X")
        acc.matmul(sc, 1, 64, 128, out, pooled, b_src=True, uns=True, qp_vals=z["qp_pooled"])
        wfc = acc.weights(128, 32, mat=z["w_fc"].tolist())
        logits = acc.tensor(1, 32, "LOGITS")
        acc.matmul(pooled, 1, 128, 32, wfc, logits, qp_vals=z["qp_fc"])
    acc.halt()
    return acc, x0, out, logits

def save(acc, x0, out, logits=None, prog="cct4_prog.txt", meta="cct4_prog.json"):
    acc.write_script(prog)
    info = {
        "in_base": x0,
        "out_base": out,
        "start_pc": 0,
        "tokens": 64,
        "dim": 128,
        "n": n,
        "instrs": len(acc.instrs),
        "s_in": float(z["s_in"]),
        "s_out": float(z["s_out"]),
    }
    if logits is not None:
        info["logits_base"] = logits
        info["n_cls"] = int(z["n_cls"])
        info["s_cls"] = float(z["s_cls"])
    with open(meta, "w") as f:
        json.dump(info, f, indent=2)
    print(f"wrote {prog} ({len(acc.instrs)} instructions) and {meta}")


if __name__ == "__main__":
    acc, x0, out, logits = build()
    save(acc, x0, out, logits)


    
    