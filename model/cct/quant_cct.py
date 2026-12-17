import json
import numpy as np
import math
from types import SimpleNamespace
from cct_fakequant import load_model

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from quant_utils import quant_weight, requant_scale_shift, quant_bias, res_shift_scale, gamma_beta_frac, gelu_table, qp
with open("cct_scales.json") as f:
    cal = json.load(f)

scales = cal["scales"]
s_in = scales["in"]
s_q0 = scales["l0.q"]
sm_scale = cal["sm_scale"]
s_out = scales["out"]



args = SimpleNamespace(repo="../Compact-Transformers", model="cct_4_3x2_32", ckpt="cct4.pth", ema=False)
model = load_model(args)

blk = model.classifier.blocks[0]
w_qkv = blk.self_attn.qkv.weight.detach().numpy()
b_fc1 = blk.linear1.bias.detach().numpy()
g_ln1 = blk.pre_norm.weight.detach().numpy()


tables = []
out = {}
for i, blk in enumerate(model.classifier.blocks):
    blk = model.classifier.blocks[i]

    w_qkv = blk.self_attn.qkv.weight.detach().numpy()
    wq, s_wq = quant_weight(w_qkv[0:128])
    wk, s_wk = quant_weight(w_qkv[128:256])
    wv, s_wv = quant_weight(w_qkv[256:384])

    wo, s_wo = quant_weight(blk.self_attn.proj.weight.detach().numpy())
    w1, s_w1 = quant_weight(blk.linear1.weight.detach().numpy())
    w2, s_w2 = quant_weight(blk.linear2.weight.detach().numpy())

    s_x = scales["in"] if i == 0 else scales[f"l{i-1}.res2"]
    s_ln1 = scales[f"l{i}.ln1"]
    s_q = scales[f"l{i}.q"]
    s_k = scales[f"l{i}.k"]
    s_v = scales[f"l{i}.v"]
    s_attn = scales[f"l{i}.attn"]
    s_proj = scales[f"l{i}.proj"]
    s_res1 = scales[f"l{i}.res1"]
    s_ln2 = scales[f"l{i}.ln2"]
    s_fc1 = scales[f"l{i}.fc1"]
    s_fc2 = scales[f"l{i}.fc2"]
    s_res2 = scales[f"l{i}.res2"]

    shift_q, scale_q = requant_scale_shift(s_ln1, s_wq, s_q)
    shift_k, scale_k = requant_scale_shift(s_ln1, s_wk, s_k)
    shift_v, scale_v = requant_scale_shift(s_ln1, s_wv, s_v)

    shift_qk, scale_qk = requant_scale_shift(s_q, s_k/8, 0.0625) #8 is sqrt(dk) from softmax
    shift_av, scale_av = requant_scale_shift(1 / 256, s_v, s_attn)

    shift_o, scale_o = requant_scale_shift(s_attn, s_wo, s_proj)
    shift_1, scale_1 = requant_scale_shift(s_ln2, s_w1, s_fc1)
    shift_2, scale_2 = requant_scale_shift(s_fc1, s_w2, s_fc2)

    b_proj = blk.self_attn.proj.bias.detach().numpy()
    b_fc1 = blk.linear1.bias.detach().numpy()
    b_fc2 = blk.linear2.bias.detach().numpy()

    bq_proj = quant_bias(b_proj, s_attn, s_wo)
    bq_fc1 = quant_bias(b_fc1, s_ln2, s_w1)
    bq_fc2 = quant_bias(b_fc2, s_fc1, s_w2)
    bq_q = np.zeros(128, dtype=np.int64)
    bq_k = np.zeros(128, dtype=np.int64)
    bq_v = np.zeros(128, dtype=np.int64)
    bq_qk = np.zeros(64, dtype=np.int64)
    bq_av = np.zeros(64, dtype=np.int64)

    res_shift_1, res_scale_1, y_scale_1 = res_shift_scale(s_x, s_proj, s_res1)
    res_shift_2, res_scale_2, y_scale_2 = res_shift_scale(s_ln2, s_fc2, s_res2)

    gamma_q_ln1, beta_q_ln1 = gamma_beta_frac(blk.pre_norm.weight.detach().numpy(), blk.pre_norm.bias.detach().numpy(), s_ln1)
    gamma_q_ln2, beta_q_ln2 = gamma_beta_frac(blk.norm1.weight.detach().numpy(), blk.norm1.bias.detach().numpy(), s_ln2)

    tables.append(gelu_table(s_fc1))

    p = f"l{i}_"
    out[p + "wq"] = wq
    out[p + "wk"] = wk
    out[p + "wv"] = wv
    out[p + "wo"] = wo
    out[p + "w1"] = w1
    out[p + "w2"] = w2

    out[p + "qp_q"] = qp(scale_q, bq_q, shift_q, 128).astype(np.int32)
    out[p + "qp_k"] = qp(scale_k, bq_k, shift_k, 128).astype(np.int32)
    out[p + "qp_v"] = qp(scale_v, bq_v, shift_v, 128).astype(np.int32)
    out[p + "qp_qk"] = qp(scale_qk, bq_qk, shift_qk, 64).astype(np.int32)
    out[p + "qp_av"] = qp(scale_av, bq_av, shift_av, 64).astype(np.int32)
    out[p + "qp_proj"] = qp(scale_o, bq_proj, shift_o, 128).astype(np.int32)
    out[p + "qp_fc1"] = qp(scale_1, bq_fc1, shift_1, 128).astype(np.int32)
    out[p + "qp_fc2"] = qp(scale_2, bq_fc2, shift_2, 128).astype(np.int32)

    out[p + "res1"] = np.array([res_scale_1, y_scale_1, res_shift_1], dtype=np.int32)
    out[p + "res2"] = np.array([res_scale_2, y_scale_2, res_shift_2], dtype=np.int32)

    out[p + "ln1_gamma"] = gamma_q_ln1.astype(np.int16)
    out[p + "ln1_beta"] = beta_q_ln1.astype(np.int16)
    out[p + "ln2_gamma"] = gamma_q_ln2.astype(np.int16)
    out[p + "ln2_beta"] = beta_q_ln2.astype(np.int16)



gelu_tables = np.stack(tables)

gamma_q_lnf, beta_q_lnf = gamma_beta_frac(model.classifier.norm.weight.detach().numpy(), model.classifier.norm.bias.detach().numpy(), s_out)

out["gelu_tables"] = gelu_tables
out["lnf_gamma"] = gamma_q_lnf.astype(np.int16)
out["lnf_beta"] = beta_q_lnf.astype(np.int16)
out["s_in"] = np.float64(s_in)
out["s_out"] = np.float64(s_out)

s_pooled = scales["pooled"]
s_cls = scales["cls"]

g = model.classifier.attention_pool.weight.detach().numpy().astype(np.float64).reshape(-1)
s_g = np.abs(g).max() / 127.0
g_q = np.clip(np.round(g / s_g), -127, 127).astype(np.int8)
shift_pool, scale_pool = requant_scale_shift(s_g, s_out, sm_scale)
shift_pooled, scale_pooled = requant_scale_shift(1 / 256, s_out, s_pooled)

w_fc, s_wfc = quant_weight(model.classifier.fc.weight.detach().numpy())
n_cls = w_fc.shape[1]
shift_fc, scale_fc = requant_scale_shift(s_pooled, s_wfc, s_cls)
bq_fc = quant_bias(model.classifier.fc.bias.detach().numpy(), s_pooled, s_wfc)
w_fc_pad = np.zeros((128, 32), dtype=np.int8)
w_fc_pad[:, :n_cls] = w_fc
qp_fc = np.zeros((32, 3), dtype=np.int32)
qp_fc[:n_cls] = qp(scale_fc, bq_fc, shift_fc, n_cls)
qp_fc[n_cls:] = [scale_fc[0], 0, shift_fc[0]]

out["pool_g"] = g_q
out["qp_pool"] = qp(scale_pool, 0, shift_pool, 64).astype(np.int32)
out["qp_pooled"] = qp(scale_pooled, 0, shift_pooled, 128).astype(np.int32)
out["w_fc"] = w_fc_pad
out["qp_fc"] = qp_fc
out["s_cls"] = np.float64(s_cls)
out["n_cls"] = np.int32(n_cls)

np.savez("cct4_int.npz", **out)

z = np.load("cct4_int.npz")
for k in z.files:
    print(f"{k:16s} {str(z[k].dtype):8s} {z[k].shape}  min {z[k].min()}  max {z[k].max()}")













