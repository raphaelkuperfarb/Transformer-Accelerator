import numpy as np
import math

def gelu(x):
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))

def quant_weight(w):
    w = np.asarray(w, dtype=np.float64)
    s_w = np.abs(w).max(axis=1) / 127.0
    s_w = np.maximum(s_w, 1e-12)
    w_q = np.clip(np.round(w / s_w[:, None]), -127, 127).astype(np.int8)
    return w_q.T.copy(), s_w

def requant_scale_shift(s_in, s_w, s_out):
    s_in = np.asarray(s_in, dtype=np.float64)
    s_w = np.asarray(s_w, dtype=np.float64)
    m = s_w * s_in / s_out
    assert np.all(m > 0), "multiplier must be positive"
    shift = np.floor(24 - np.log2(m)).astype(np.int64)
    scale = np.round(np.ldexp(m, shift)).astype(np.int64)
    assert np.all((shift >= 0) & (shift <= 63)), f"shift out of range: {shift.min()}..{shift.max()}"
    assert np.all((scale > 0) & (scale <= 2**24)), f"scale out of range: {scale.min()}..{scale.max()}"
    return shift, scale

def quant_bias(b, s_in, s_w):
    b = np.asarray(b, dtype=np.float64)
    s_w = np.asarray(s_w, dtype=np.float64)
    bq = np.round(b/(s_in*s_w)).astype(np.int64)
    assert np.all(np.abs(bq) < 2**30), f"bias out of range: {bq.min()}..{bq.max()}"
    return bq

def res_shift_scale(s_x, s_y, s_out):
    r_x = float(s_x) / s_out
    r_y = float(s_y) / s_out
    r_max = max(r_x, r_y)
    res_shift = None
    for r in range(32):
        if np.round(r_max * (2**r)) <= 65535:
            res_shift = r
    assert res_shift is not None, f"residual ratio too large: {r_max}"
    res_scale = int(np.round(r_x * (2**res_shift)))
    y_scale = int(np.round(r_y * (2**res_shift)))
    return res_shift, res_scale, y_scale

def gamma_beta_frac(gamma, beta, s_out):
    gamma = np.asarray(gamma, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    gamma_q = np.round(gamma * 256 / s_out).astype(np.int64)
    beta_q = np.round(beta * 256 / s_out).astype(np.int64)
    assert np.all(np.abs(gamma_q) <= 32767), f"gamma out of int16: {gamma_q.min()}..{gamma_q.max()}"
    assert np.all(np.abs(beta_q) <= 32767), f"beta out of int16: {beta_q.min()}..{beta_q.max()}"
    return gamma_q, beta_q

def gelu_table(s):
    s = float(s)
    table = np.zeros(256, dtype=np.int8)
    for x in range(-128, 128):
        entry = np.clip(np.round(gelu(x * s) / s), -128, 127)
        table[x & 0xFF] = entry
    return table

def qp(scale, bias, shift, n):
    scale = np.broadcast_to(scale, n)
    bias = np.broadcast_to(bias, n)
    shift = np.broadcast_to(shift, n)
    return np.stack([scale, bias, shift], axis=1).astype(np.int64)