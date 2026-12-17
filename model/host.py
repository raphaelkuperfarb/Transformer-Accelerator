import argparse
import struct
import sys
import time
import zlib

MEM_BASE = {
    0: 0xA0160000,
    1: 0xA0000000,
    2: 0xA0080000,
    3: 0xA0140000,
    4: 0xA0100000,
    5: 0xA0164000,
}
UBUF_BASE = MEM_BASE[2]
CHUNK = 4096


class BoardError(Exception):
    pass


class Board:
    def __init__(self, port, baud=115200, timeout=2.0, wait_ready=True, ready_timeout=60.0, cps=None, show=False):
        if isinstance(port, str):
            import serial
            self.ser = serial.Serial(port, baud, timeout=timeout)
        else:
            self.ser = port
        self.cps = cps
        self.show = show
        self.retries = 0
        if wait_ready:
            self.wait_ready(ready_timeout)

    def close(self):
        self.ser.close()

    def wait_ready(self, timeout):
        start = time.time()
        end = start + timeout
        seen = bytearray()
        if self.show:
            print(f"waiting up to {timeout:.0f} s for READY on {getattr(self.ser, 'port', '?')}")
        while time.time() < end:
            line = self.ser.readline()
            seen += line
            if self.show and line:
                print(f"  [{time.time() - start:5.1f} s] {line!r}")
            pos = line.find(b"READY")
            if pos >= 0:
                fields = line[pos:].split()
                if len(fields) > 1 and fields[1].isdigit():
                    self.cps = int(fields[1])
                self.ser.reset_input_buffer()
                return self.cps
        raise BoardError(f"no READY line within {timeout:.0f} s; received {bytes(seen[-200:])!r}")

    def read_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            part = self.ser.read(n - len(buf))
            if not part:
                raise BoardError(f"timeout: got {len(buf)} of {n} bytes")
            buf += part
        return bytes(buf)

    def expect(self, want):
        got = self.read_exact(len(want))
        if got != want:
            raise BoardError(f"expected {want!r}, got {got!r}")

    def write(self, addr, data, retries=3):
        data = bytes(data)
        if len(data) % 4:
            raise ValueError("write length must be a multiple of 4")
        for off in range(0, len(data), CHUNK):
            part = data[off:off + CHUNK]
            want = zlib.crc32(part)
            for attempt in range(retries + 1):
                self.ser.write(b"W" + struct.pack("<II", addr + off, len(part)) + part)
                got = struct.unpack("<I", self.read_exact(4))[0]
                if got == want:
                    break
                self.retries += 1
                print(f"  CRC mismatch writing 0x{addr + off:08x} ({len(part)} bytes): "
                      f"board {got:08x}, expected {want:08x} (attempt {attempt + 1} of {retries + 1})")
            else:
                raise BoardError(f"write to 0x{addr + off:08x} failed CRC {retries + 1} times")

    def read(self, addr, n):
        if n % 4:
            raise ValueError("read length must be a multiple of 4")
        out = bytearray()
        for off in range(0, n, CHUNK):
            k = min(CHUNK, n - off)
            self.ser.write(b"R" + struct.pack("<II", addr + off, k))
            out += self.read_exact(k)
        return bytes(out)

    def write_words(self, addr, words):
        self.write(addr, struct.pack(f"<{len(words)}I", *words))

    def read_words(self, addr, n):
        return list(struct.unpack(f"<{n}I", self.read(addr, 4 * n)))

    def run(self, pc=0):
        self.ser.write(b"X" + struct.pack("<I", pc))
        status = self.read_exact(1).decode()
        lo, hi = struct.unpack("<II", self.read_exact(8))
        ticks = lo | (hi << 32)
        seconds = ticks / self.cps if self.cps else None
        return status, ticks, seconds


def contiguous_runs(items):
    runs = []
    for off, word in sorted(items):
        if runs and off == runs[-1][0] + 4 * len(runs[-1][1]):
            runs[-1][1].append(word)
        else:
            runs.append((off, [word]))
    return runs


def flush_writes(board, pending):
    for mem in sorted(pending):
        for off, words in contiguous_runs(pending[mem].items()):
            board.write_words(MEM_BASE[mem] + off, words)
    pending.clear()


MEM_NAME = {0: "instr", 1: "wbuf", 2: "ubuf", 3: "param", 4: "qp", 5: "gtab"}


READABLE = (2,)


def verify_writes(board, pending, readable=READABLE, max_report=5):
    result = {}
    for mem in sorted(pending):
        if mem not in readable:
            print(f"  verify {MEM_NAME[mem]:5s}: skipped (no AXI read-back in the RTL, CRC-checked on write)")
            continue
        bad = total = 0
        for off, words in contiguous_runs(pending[mem].items()):
            got = board.read_words(MEM_BASE[mem] + off, len(words))
            for i, (g, w) in enumerate(zip(got, words)):
                total += 1
                if g != w:
                    if bad < max_report:
                        print(f"    {MEM_NAME[mem]} +0x{off + 4 * i:x}: read {g:08x}, wrote {w:08x}")
                    bad += 1
        result[MEM_NAME[mem]] = (bad, total)
        print(f"  verify {MEM_NAME[mem]:5s}: {total - bad}/{total} words correct")
    return result


def check_compares(board, note, compares, max_report):
    if not compares:
        return 0
    lo = min(off for off, _, _ in compares)
    hi = max(off for off, _, _ in compares) + 4
    got = board.read_words(UBUF_BASE + lo, (hi - lo) // 4)
    bad = 0
    for off, want, label in compares:
        g = got[(off - lo) // 4]
        if g != want:
            if bad < max_report:
                print(f"    {label} @ ubuf+0x{off:x}: got {g:08x} expected {want:08x}")
            bad += 1
    print(f"  [{note}] {len(compares) - bad}/{len(compares)} words match")
    return bad


def replay(board, path, max_report=10):
    pending = {}
    compares = []
    note = "?"
    errors = 0
    checks = 0
    t_start = time.time()
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            kind = parts[0]
            if kind in ("s", "d", "e") and compares:
                errors += check_compares(board, note, compares, max_report)
                checks += len(compares)
                compares = []
            if kind == "w":
                pending.setdefault(int(parts[1]), {})[int(parts[2], 16)] = int(parts[3], 16)
            elif kind == "s":
                flush_writes(board, pending)
                status, ticks, seconds = board.run(int(parts[1], 16))
                us = f"{seconds * 1e6:.1f} us" if seconds is not None else "? us"
                print(f"  run pc={parts[1]}: status {status}, {ticks} ticks ({us})")
                if status == "T":
                    print("  accelerator timed out")
                    return errors + 1
            elif kind == "d":
                note = " ".join(parts[1:])
            elif kind == "c":
                label = " ".join(parts[3:])
                compares.append((int(parts[1], 16), int(parts[2], 16), label))
            elif kind == "e":
                break
    result = "PASSED" if errors == 0 else f"FAILED ({errors} mismatches)"
    print(f"{path}: {result}, {checks} words checked in {time.time() - t_start:.1f} s")
    return errors


def smoke_test(board):
    board.write_words(UBUF_BASE, [0xDEADBEEF])
    one = board.read_words(UBUF_BASE, 1)[0]
    print(f"single word: wrote deadbeef, read {one:08x}")
    pattern = [(i * 0x01010101) ^ 0xA5A5A5A5 for i in range(256)]
    board.write_words(UBUF_BASE, pattern)
    back = board.read_words(UBUF_BASE, 256)
    bad = sum(a != b for a, b in zip(pattern, back))
    print(f"256-word pattern: {256 - bad}/256 match")
    return int(one != 0xDEADBEEF) + bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("tests", nargs="*")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--no-ready", action="store_true")
    ap.add_argument("--cps", type=int, default=33333328)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    board = Board(args.port, args.baud, wait_ready=not args.no_ready, cps=args.cps, show=args.show)
    print(f"connected to {args.port}, {board.cps} ticks/s")
    errors = 0
    try:
        if not args.tests:
            errors += smoke_test(board)
        for t in args.tests:
            errors += replay(board, t)
    finally:
        board.close()
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
