import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
import torch
from torchvision import datasets, transforms

from cct_fakequant import load_model
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from host import Board, UBUF_BASE, flush_writes, verify_writes

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN = [0.4914, 0.4822, 0.4465]
STD = [0.2470, 0.2435, 0.2616]


def load_everything(meta_path="cct4_prog.json"):
    model = load_model(SimpleNamespace(repo="../Compact-Transformers", model="cct_4_3x2_32", ckpt="cct4.pth", ema=False))
    with open(meta_path) as f:
        meta = json.load(f)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    test = datasets.CIFAR10("data", train=False, download=True, transform=tf)
    return model, meta, test


def load_program(board, path, verify=False):
    pending = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if parts and parts[0] == "w":
                pending.setdefault(int(parts[1]), {})[int(parts[2], 16)] = int(parts[3], 16)
    words = sum(len(v) for v in pending.values())
    print(f"loading {words} words from {path} ...")
    t0 = time.time()
    copy = {m: dict(v) for m, v in pending.items()}
    flush_writes(board, pending)
    print(f"loaded in {time.time() - t0:.1f} s")
    if verify:
        print("reading back what the hardware allows (only the ubuf) ...")
        verify_writes(board, copy)


def tokenize(model, img, s_in):
    with torch.no_grad():
        t = model.tokenizer(img.unsqueeze(0))
        pe = model.classifier.positional_emb
        if pe is not None:
            t = t + pe
    t = t[0].numpy()
    return np.clip(np.round(t / s_in), -128, 127).astype(np.int8)


def pack(q):
    return q.reshape(64, 4, 32).transpose(1, 0, 2).tobytes()


def run_on_board(board, meta, q):
    board.write(UBUF_BASE + meta["in_base"] * 32, pack(q))
    status, ticks, seconds = board.run(meta["start_pc"])
    raw = board.read(UBUF_BASE + meta["logits_base"] * 32, 32)
    logits = np.frombuffer(raw, dtype=np.int8)[:meta["n_cls"]]
    return status, seconds, logits


def float_predict(model, img):
    with torch.no_grad():
        return model(img.unsqueeze(0))[0].argmax().item()


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff")


def load_own_image(path, preview_dir=None):
    from PIL import Image
    pic = Image.open(path).convert("RGB")
    small = transforms.Compose([transforms.Resize(32), transforms.CenterCrop(32)])(pic)
    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)
        name = os.path.splitext(os.path.basename(path))[0] + "_32x32.png"
        small.resize((256, 256), Image.NEAREST).save(os.path.join(preview_dir, name))
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return tf(small)


def image_files(paths, folder):
    files = list(paths or [])
    if folder:
        files += sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS))
    return files


def own_images(model, meta, board, files, golden, preview_dir):
    for path in files:
        img = load_own_image(path, preview_dir)
        q = tokenize(model, img, meta["s_in"])
        status, seconds, logits = run_on_board(board, meta, q)
        p = torch.softmax(torch.tensor(logits.astype(np.float32) * meta["s_cls"]), -1)
        top = torch.argsort(p, descending=True)[:3].tolist()
        float_pred = float_predict(model, img)
        print(f"\n{os.path.basename(path)}")
        print(f"  board : " + ", ".join(f"{CLASSES[c]} {100 * p[c]:.1f}%" for c in top)
              + f"   status {status}, accelerator {seconds * 1e6:.1f} us")
        print(f"  float : {CLASSES[float_pred]}")
        if golden:
            g = golden_logits(q, meta["n_cls"])
            print(f"  golden: {'MATCH' if np.array_equal(g, logits) else 'MISMATCH'}")


def golden_logits(q, n_cls):
    import gen_cct
    acc, x0, out, logits = gen_cct.build(q)
    return np.array(acc.load(acc.ubuf, logits, 1, 32)[0][:n_cls])


def one_image(model, meta, test, board, idx, golden):
    img, label = test[idx]
    q = tokenize(model, img, meta["s_in"])
    status, seconds, logits = run_on_board(board, meta, q)
    board_pred = int(np.argmax(logits))
    float_pred = float_predict(model, img)

    print(f"image {idx}: label {CLASSES[label]}")
    print(f"  board : {CLASSES[board_pred]:10s} status {status}, accelerator {seconds * 1e6:.1f} us")
    print(f"  float : {CLASSES[float_pred]}")
    print(f"  board logits: {logits.tolist()}")

    if golden:
        g = golden_logits(q, meta["n_cls"])
        same = np.array_equal(g, logits)
        print(f"  golden logits: {g.tolist()}  ->  {'MATCH' if same else 'MISMATCH'}")


def summary(n, board_ok, float_ok, agree, bad_status, us_total, elapsed, final):
    if n == 0:
        print("no images evaluated")
        return
    head = "RESULT" if final else "progress"
    print(f"{head}: {n} images in {elapsed / 60:.1f} min | "
          f"board {100 * board_ok / n:.2f}% | float {100 * float_ok / n:.2f}% | "
          f"agree {100 * agree / n:.2f}% | accelerator {us_total / n:.1f} us avg"
          + (f" | {bad_status} runs not 'D'" if bad_status else ""))


def many_images(model, meta, test, board, start, count, every, golden=False):
    end = min(start + count, len(test))
    n = board_ok = float_ok = agree = bad_status = golden_ok = golden_bad = 0
    mismatched = []
    us_total = 0.0
    t0 = time.time()
    try:
        for idx in range(start, end):
            img, label = test[idx]
            q = tokenize(model, img, meta["s_in"])
            status, seconds, logits = run_on_board(board, meta, q)
            board_pred = int(np.argmax(logits))
            float_pred = float_predict(model, img)
            n += 1
            board_ok += board_pred == label
            float_ok += float_pred == label
            agree += board_pred == float_pred
            bad_status += status != "D"
            us_total += seconds * 1e6
            if golden:
                g = golden_logits(q, meta["n_cls"])
                if np.array_equal(g, logits):
                    golden_ok += 1
                else:
                    golden_bad += 1
                    mismatched.append(idx)
                    print(f"  image {idx}: board {logits.tolist()} != golden {g.tolist()}")
            if n % every == 0:
                done = time.time() - t0
                left = done / n * (end - start - n)
                summary(n, board_ok, float_ok, agree, bad_status, us_total, done, False)
                if golden:
                    print(f"  golden: {golden_ok} match, {golden_bad} mismatch")
                print(f"  about {left / 60:.1f} min left")
    except KeyboardInterrupt:
        print("stopped early")
    summary(n, board_ok, float_ok, agree, bad_status, us_total, time.time() - t0, True)
    if golden:
        print(f"GOLDEN: {golden_ok}/{golden_ok + golden_bad} images bit-exact"
              + (f", mismatches at {mismatched[:20]}" if mismatched else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--no-ready", action="store_true")
    ap.add_argument("--load", metavar="PROG", default=None)
    ap.add_argument("--golden", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--meta", default="cct4_prog.json")
    ap.add_argument("--image", nargs="+", default=None)
    ap.add_argument("--folder", default=None)
    ap.add_argument("--preview", metavar="DIR", default=None)
    args = ap.parse_args()

    model, meta, test = load_everything(args.meta)
    if "logits_base" not in meta:
        raise SystemExit(f"{args.meta} has no logits_base: regenerate it with gen_cct.py")

    board = Board(args.port, wait_ready=not args.no_ready, cps=33333328)
    try:
        if args.load:
            load_program(board, args.load, args.verify)
        files = image_files(args.image, args.folder)
        if files:
            own_images(model, meta, board, files, args.golden, args.preview)
        elif args.count == 1:
            one_image(model, meta, test, board, args.index, args.golden)
        else:
            many_images(model, meta, test, board, args.index, args.count, args.every, args.golden)
    finally:
        board.close()


if __name__ == "__main__":
    main()
