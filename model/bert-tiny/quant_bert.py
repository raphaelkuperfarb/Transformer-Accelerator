import json
import os
import sys

import numpy as np
from transformers import BertForSequenceClassification

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from quant_utils import quant_weight, requant_scale_shift, quant_bias, res_shift_scale, gamma_beta_frac, gelu_table, qp

with open("bert_scales.json") as f:
    cal = json.load(f)

scales = cal["scales"]
sm_scale = cal["sm_scale"]
max_len = cal["max_len"]

model = BertForSequenceClassification.from_pretrained("bert_tiny_sst2/final").eval()
heads = model.config.num_attention_heads
d = model.config.hidden_size
dh = d // heads
ffn = model.config.intermediate_size


def np_(t):
    return t.detach().cpu().numpy().astype(np.float64)


out = {}
tables = []
n_layers = len(model.bert.encoder.layer)

for i, lyr in enumerate(model.bert.encoder.layer):
    p = f"l{i}."
    s_x = scales["in"] if i == 0 else scales[f"l{i-1}.ln2"]
    s_q = scales[p + "q"]
    s_k = scales[p + "k"]
    s_v = scales[p + "v"]
    s_attn = scales[p + "attn"]
    s_proj = scales[p + "proj"]
    s_res1 = scales[p + "res1"]
    s_ln1 = scales[p + "ln1"]
    s_fc1 = scales[p + "fc1"]
    s_fc2 = scales[p + "fc2"]
    s_res2 = scales[p + "res2"]
    s_ln2 = scales[p + "ln2"]

    sa = lyr.attention.self
    wq, s_wq = quant_weight(np_(sa.query.weight))
    wk, s_wk = quant_weight(np_(sa.key.weight))
    wv, s_wv = quant_weight(np_(sa.value.weight))
    wo, s_wo = quant_weight(np_(lyr.attention.output.dense.weight))
    w1, s_w1 = quant_weight(np_(lyr.intermediate.dense.weight))
    w2, s_w2 = quant_weight(np_(lyr.output.dense.weight))

    shift_q, scale_q = requant_scale_shift(s_x, s_wq, s_q)
    shift_k, scale_k = requant_scale_shift(s_x, s_wk, s_k)
    shift_v, scale_v = requant_scale_shift(s_x, s_wv, s_v)
    shift_qk, scale_qk = requant_scale_shift(s_q, s_k / np.sqrt(dh), sm_scale)
    shift_av, scale_av = requant_scale_shift(1 / 256, s_v, s_attn)
    shift_o, scale_o = requant_scale_shift(s_attn, s_wo, s_proj)
    shift_1, scale_1 = requant_scale_shift(s_ln1, s_w1, s_fc1)
    shift_2, scale_2 = requant_scale_shift(s_fc1, s_w2, s_fc2)

    bq_q = quant_bias(np_(sa.query.bias), s_x, s_wq)
    bq_k = quant_bias(np_(sa.key.bias), s_x, s_wk)
    bq_v = quant_bias(np_(sa.value.bias), s_x, s_wv)
    bq_proj = quant_bias(np_(lyr.attention.output.dense.bias), s_attn, s_wo)
    bq_fc1 = quant_bias(np_(lyr.intermediate.dense.bias), s_ln1, s_w1)
    bq_fc2 = quant_bias(np_(lyr.output.dense.bias), s_fc1, s_w2)

    res_shift_1, res_scale_1, y_scale_1 = res_shift_scale(s_x, s_proj, s_res1)
    res_shift_2, res_scale_2, y_scale_2 = res_shift_scale(s_ln1, s_fc2, s_res2)

    ln_a = lyr.attention.output.LayerNorm
    ln_b = lyr.output.LayerNorm
    gamma_q_ln1, beta_q_ln1 = gamma_beta_frac(np_(ln_a.weight), np_(ln_a.bias), s_ln1)
    gamma_q_ln2, beta_q_ln2 = gamma_beta_frac(np_(ln_b.weight), np_(ln_b.bias), s_ln2)

    tables.append(gelu_table(s_fc1))

    p = f"l{i}_"
    out[p + "wq"] = wq
    out[p + "wk"] = wk
    out[p + "wv"] = wv
    out[p + "wo"] = wo
    out[p + "w1"] = w1
    out[p + "w2"] = w2

    out[p + "qp_q"] = qp(scale_q, bq_q, shift_q, d).astype(np.int32)
    out[p + "qp_k"] = qp(scale_k, bq_k, shift_k, d).astype(np.int32)
    out[p + "qp_v"] = qp(scale_v, bq_v, shift_v, d).astype(np.int32)
    out[p + "qp_qk"] = qp(scale_qk, 0, shift_qk, max_len).astype(np.int32)
    out[p + "qp_av"] = qp(scale_av, 0, shift_av, dh).astype(np.int32)
    out[p + "qp_proj"] = qp(scale_o, bq_proj, shift_o, d).astype(np.int32)
    out[p + "qp_fc1"] = qp(scale_1, bq_fc1, shift_1, ffn).astype(np.int32)
    out[p + "qp_fc2"] = qp(scale_2, bq_fc2, shift_2, d).astype(np.int32)

    out[p + "res1"] = np.array([res_scale_1, y_scale_1, res_shift_1], dtype=np.int32)
    out[p + "res2"] = np.array([res_scale_2, y_scale_2, res_shift_2], dtype=np.int32)

    out[p + "ln1_gamma"] = gamma_q_ln1.astype(np.int16)
    out[p + "ln1_beta"] = beta_q_ln1.astype(np.int16)
    out[p + "ln2_gamma"] = gamma_q_ln2.astype(np.int16)
    out[p + "ln2_beta"] = beta_q_ln2.astype(np.int16)

out["gelu_tables"] = np.stack(tables)
out["s_in"] = np.float64(scales["in"])
out["s_out"] = np.float64(scales[f"l{n_layers - 1}.ln2"])
out["max_len"] = np.int32(max_len)
out["n_layers"] = np.int32(n_layers)
out["d"] = np.int32(d)
out["heads"] = np.int32(heads)
out["ffn"] = np.int32(ffn)

np.savez("bert_int.npz", **out)

z = np.load("bert_int.npz")
for k in z.files:
    print(f"{k:16s} {str(z[k].dtype):8s} {z[k].shape}  min {z[k].min()}  max {z[k].max()}")
