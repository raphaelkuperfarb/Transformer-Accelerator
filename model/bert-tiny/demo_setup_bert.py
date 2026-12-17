import argparse
import os
import sys
import tempfile
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, BertForSequenceClassification

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BERT_DIR = os.path.join(MODEL_DIR, "bert-tiny")
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, BERT_DIR)
from host import Board, UBUF_BASE, MEM_BASE, flush_writes
import gen_bert

CLASSES = ["negative", "positive"]
MAX_LEN = int(gen_bert.z["max_len"])


def load_everything(ckpt=os.path.join(BERT_DIR, "bert_tiny_sst2", "final")):
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = BertForSequenceClassification.from_pretrained(ckpt).eval()
    val = load_dataset("nyu-mll/glue", "sst2")["validation"]
    z = gen_bert.z
    return tok, model, val, z


def embed(model, tok, sentence, s_in):
    ids = tok(sentence, truncation=True, max_length=MAX_LEN)["input_ids"]
    t = torch.tensor([ids])
    with torch.no_grad():
        e = model.bert.embeddings
        x = (e.word_embeddings(t) + e.position_embeddings(torch.arange(len(ids)))[None]
             + e.token_type_embeddings(torch.zeros_like(t)))
        x = e.LayerNorm(x)[0].numpy()
    q = np.clip(np.round(x / s_in), -128, 127).astype(np.int8)
    return ids, q


def pack(q):
    L = q.shape[0]
    return q.reshape(L, 4, 32).transpose(1, 0, 2).tobytes()


def static_words(acc, mems=(1, 3, 4, 5)):
    fd, path = tempfile.mkstemp(suffix=".txt")
    os.close(fd)
    pending = {}
    try:
        acc.write_script(path)
        with open(path) as f:
            for line in f:
                p = line.split()
                if p and p[0] == "w" and int(p[1]) in mems:
                    pending.setdefault(int(p[1]), {})[int(p[2], 16)] = int(p[3], 16)
    finally:
        os.remove(path)
    return pending


def load_weights(board):
    acc, _, _ = gen_bert.build(MAX_LEN)
    pending = static_words(acc)
    words = sum(len(v) for v in pending.values())
    print(f"loading {words} words of weights, requant values, LN parameters and GeLU tables ...")
    t0 = time.time()
    flush_writes(board, pending)
    print(f"loaded in {time.time() - t0:.1f} s")


class Programs:
    def __init__(self):
        self.cache = {}

    def get(self, L):
        if L not in self.cache:
            acc, in_base, out_base = gen_bert.build(L)
            words = [(ins >> (32 * j)) & 0xFFFFFFFF for ins in acc.instrs for j in range(8)]
            self.cache[L] = (words, in_base, out_base)
        return self.cache[L]


def read_cls(board, out_base, L):
    raw = b"".join(board.read(UBUF_BASE + (out_base + t * L) * 32, 32) for t in range(4))
    return np.frombuffer(raw, dtype=np.int8)


def head(model, cls, s_out):
    x = torch.tensor(cls.astype(np.float32) * s_out)[None]
    with torch.no_grad():
        logits = model.classifier(torch.tanh(model.bert.pooler.dense(x)))[0]
    p = torch.softmax(logits, -1)
    pred = int(p.argmax())
    return pred, float(p[pred])


def run_sentence(board, progs, state, model, tok, z, sentence):
    ids, q = embed(model, tok, sentence, float(z["s_in"]))
    L = len(ids)
    words, in_base, out_base = progs.get(L)
    if state.get("L") != L:
        board.write_words(MEM_BASE[0], words)
        state["L"] = L
    board.write(UBUF_BASE + in_base * 32, pack(q))
    status, ticks, seconds = board.run(0)
    cls = read_cls(board, out_base, L)
    pred, conf = head(model, cls, float(z["s_out"]))
    return {"ids": ids, "L": L, "q": q, "status": status, "seconds": seconds,
            "cls": cls, "pred": pred, "conf": conf}


def float_predict(model, tok, sentence):
    enc = tok(sentence, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    with torch.no_grad():
        p = torch.softmax(model(**enc).logits[0], -1)
    pred = int(p.argmax())
    return pred, float(p[pred])


def golden_cls(q):
    acc, in_base, out_base = gen_bert.build(q.shape[0], q)
    return np.array(acc.load(acc.ubuf, out_base, q.shape[0], 128)[0], dtype=np.int8)


def show(tok, model, sentence, r, label=None, golden=False):
    fp, fc = float_predict(model, tok, sentence)
    print(f"\n{sentence}")
    print(f"  tokens ({r['L']}): {' '.join(tok.convert_ids_to_tokens(r['ids']))}")
    if label is not None:
        print(f"  label : {CLASSES[label]}")
    print(f"  board : {CLASSES[r['pred']]:8s} {100 * r['conf']:5.1f}%   status {r['status']}, "
          f"accelerator {r['seconds'] * 1e6:.1f} us")
    print(f"  float : {CLASSES[fp]:8s} {100 * fc:5.1f}%")
    if golden:
        same = np.array_equal(golden_cls(r["q"]), r["cls"])
        print(f"  golden: CLS row {'MATCH' if same else 'MISMATCH'}")


def many_sentences(board, progs, state, model, tok, z, val, start, count, every, golden):
    end = min(start + count, len(val))
    order = sorted(range(start, end), key=lambda i: len(tok(val[i]["sentence"], truncation=True,
                                                            max_length=MAX_LEN)["input_ids"]))
    n = board_ok = float_ok = agree = bad_status = golden_bad = 0
    us_total = 0.0
    t0 = time.time()
    try:
        for idx in order:
            s, label = val[idx]["sentence"], val[idx]["label"]
            r = run_sentence(board, progs, state, model, tok, z, s)
            fp, _ = float_predict(model, tok, s)
            n += 1
            board_ok += r["pred"] == label
            float_ok += fp == label
            agree += r["pred"] == fp
            bad_status += r["status"] != "D"
            us_total += r["seconds"] * 1e6
            if golden and not np.array_equal(golden_cls(r["q"]), r["cls"]):
                golden_bad += 1
                print(f"  sentence {idx}: board CLS row differs from golden")
            if n % every == 0:
                done = time.time() - t0
                print(f"progress: {n}/{end - start} | board {100 * board_ok / n:.2f}% | float {100 * float_ok / n:.2f}% "
                      f"| agree {100 * agree / n:.2f}% | {done / 60:.1f} min, about {done / n * (end - start - n) / 60:.1f} min left")
    except KeyboardInterrupt:
        print("stopped early")
    if n:
        print(f"RESULT: {n} sentences in {(time.time() - t0) / 60:.1f} min | board {100 * board_ok / n:.2f}% "
              f"| float {100 * float_ok / n:.2f}% | agree {100 * agree / n:.2f}% "
              f"| accelerator {us_total / n:.1f} us avg"
              + (f" | {bad_status} runs not 'D'" if bad_status else "")
              + (f" | golden mismatches {golden_bad}" if golden else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("--text", default=None)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--no-ready", action="store_true")
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--prebuild", action="store_true")
    ap.add_argument("--golden", action="store_true")
    args = ap.parse_args()

    tok, model, val, z = load_everything()
    board = Board(args.port, wait_ready=not args.no_ready, cps=33333328)
    progs = Programs()
    state = {}
    try:
        if args.load:
            load_weights(board)
        if args.prebuild:
            t0 = time.time()
            for L in range(1, MAX_LEN + 1):
                progs.get(L)
            print(f"built programs for lengths 1..{MAX_LEN} in {time.time() - t0:.0f} s")

        if args.text is not None:
            r = run_sentence(board, progs, state, model, tok, z, args.text)
            show(tok, model, args.text, r, golden=args.golden)
        elif args.interactive:
            print("type a sentence (empty line to quit)")
            while True:
                try:
                    s = input("> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not s:
                    break
                r = run_sentence(board, progs, state, model, tok, z, s)
                show(tok, model, s, r, golden=args.golden)
        elif args.count == 1:
            s, label = val[args.index]["sentence"], val[args.index]["label"]
            r = run_sentence(board, progs, state, model, tok, z, s)
            show(tok, model, s, r, label=label, golden=args.golden)
        else:
            many_sentences(board, progs, state, model, tok, z, val, args.index, args.count, args.every, args.golden)
    finally:
        board.close()


if __name__ == "__main__":
    main()
