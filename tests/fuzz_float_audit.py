"""Deterministic sanitizer fuzzing of `--float-audit` and `modelreceipt probe`.

    python3 -B tests/fuzz_float_audit.py [--binary PATH] [--cases N] [--quick] [--seed S] [--log FILE]

Runs a binary built with AddressSanitizer + UBSan (default: build/modelreceipt_asan, built by `make`; or --binary) on mutated
safetensors files. The mutator is seeded: the same --seed always writes the same files. Case families, cycled in this order:

  head      cut or lying header length: 0, 1, 7, 8 bytes, N > file, N = 2^64 - 1, N > 100 MiB, N = file size
  json      damaged header JSON, invalid UTF-8, nesting depth 65 (and 64), duplicate tensor names, wrong key types
  offsets   swapped, overlapping, odd, negative, huge, gapped and out-of-range data_offsets
  shape     product overflow, shape != bytes, zero and huge dimensions, many dimensions
  dtype     unknown dtypes, 16-bit names in other cases, __metadata__ with foreign types
  pair      gate_proj / down_proj pairs of every shape, dtype and flagged-row layout
  fs        symbolic links (valid, dangling, loops), FIFOs, directories, empty directories
  random    random bytes, random bytes behind a valid-looking prefix
  probe     `modelreceipt probe` with a missing, hostile, huge-output, garbage and oversized helper output (MR_METALPROBE)

Every case must exit with a code in {0, 2, 3, 5} (5 = health FAIL for NaN / Inf data that parsed fine; probe: 0 only; an empty
directory is the documented usage error 1), print no
sanitizer report, not die from a signal and not run longer than 10 s. Exit code of this script: 0 only when every case passed.
"""
import argparse
import json
import os
import random
import signal
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MARKERS = ("ERROR: AddressSanitizer", "runtime error:", "ERROR: LeakSanitizer", "SUMMARY: UndefinedBehaviorSanitizer",
           "SUMMARY: AddressSanitizer")
OK_AUDIT = (0, 2, 3, 5)
OK_PROBE = (0,)
TIMEOUT = 10
FAMILIES = ("head", "json", "offsets", "shape", "dtype", "pair", "fs", "random", "probe")
DTYPES = ("BF16", "F16", "F32", "U32", "I8", "U8", "F64", "I64", "BOOL")
WIDTH = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4, "I8": 1, "U8": 1, "F64": 8, "I64": 8, "BOOL": 1}


def st_bytes(header, data=b"", n=None):
    hb = header if isinstance(header, bytes) else json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hb) if n is None else n) + hb + data


def good_tensor(rng, name=None, dtype=None, shape=None):
    dtype = dtype or rng.choice(DTYPES)
    shape = shape or ([rng.randint(0, 40)] if rng.random() < 0.5 else [rng.randint(1, 9), rng.randint(1, 60)])
    n = 1
    for d in shape:
        n *= d
    return name or "t%d" % rng.randint(0, 9), dtype, shape, rng.randbytes(n * WIDTH[dtype])


def assemble(tensors, rng, meta=None, pad=0):
    hdr = {}
    if meta is not None:
        hdr["__metadata__"] = meta
    data = b""
    for name, dt, shape, raw in tensors:
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    return hdr, data


def valid_file(rng, n=None):
    ts, seen = [], set()
    for _ in range(n or rng.randint(1, 4)):
        t = good_tensor(rng)
        if t[0] not in seen:
            seen.add(t[0])
            ts.append(t)
    hdr, data = assemble(ts, rng)
    return hdr, data


def mut_bytes(rng, b, k=None):
    b = bytearray(b)
    for _ in range(k or rng.randint(1, 6)):
        if not b:
            break
        op = rng.randrange(4)
        i = rng.randrange(len(b))
        if op == 0:
            b[i] ^= 1 << rng.randrange(8)
        elif op == 1:
            b[i] = rng.randrange(256)
        elif op == 2:
            del b[i:i + rng.randint(1, 8)]
        else:
            b[i:i] = rng.randbytes(rng.randint(1, 8))
    return bytes(b)


# ------------------------------------------------------------------ case builders: each returns (description, files, argv-kind)
# files: dict relative name -> bytes | ("link", target) | ("fifo",) | ("dir",)
def case_head(rng):
    hdr, data = valid_file(rng)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    full = struct.pack("<Q", len(hb)) + hb + data
    k = rng.randrange(9)
    if k == 0: return "empty file", full[:0]
    if k == 1: return "1 byte", full[:1]
    if k == 2: return "7 bytes", full[:7]
    if k == 3: return "exactly 8 bytes (N=%d)" % len(hb), full[:8]
    if k == 4: return "N > file", struct.pack("<Q", len(full) + rng.randint(1, 1 << 20)) + hb + data
    if k == 5: return "N = 2^64-1", struct.pack("<Q", 2 ** 64 - 1) + hb + data
    if k == 6: return "N > 100 MiB", struct.pack("<Q", (100 << 20) + rng.randint(1, 1 << 30)) + hb + data
    if k == 7: return "N = 0", struct.pack("<Q", 0) + hb + data
    return "cut inside header", full[:8 + rng.randint(0, len(hb))]


def case_json(rng):
    hdr, data = valid_file(rng)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    k = rng.randrange(8)
    if k == 0: return "byte damage", st_bytes(mut_bytes(rng, hb), data)
    if k == 1: return "invalid utf-8 in name", st_bytes(b'{"t\xff\xfe":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}', b"\0\0")
    if k == 2:
        d = rng.choice((63, 64, 65, 66, 200))
        return "depth %d" % d, st_bytes(b'{"__metadata__":' + b"[" * d + b"]" * d + b"}", b"")
    if k == 3:
        d = 65
        inner = b'{"a":' * d + b"1" + b"}" * d
        return "object depth 65", st_bytes(b'{"__metadata__":' + inner + b"}", b"")
    if k == 4:
        one = b'{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}'
        return "duplicate name", st_bytes(b'{"x":' + one + b',"x":' + one + b"}", b"\0\0")
    if k == 5: return "not an object", st_bytes(rng.choice((b"[]", b"null", b"1", b'"s"', b"", b"{", b"{}")), data)
    if k == 6:
        bad = rng.choice(('"dtype":1', '"shape":"x"', '"data_offsets":"x"', '"shape":[-1]', '"shape":[1.5]', '"data_offsets":[0]',
                          '"data_offsets":[0,1,2]', '"shape":[null]', '"extra":{}'))
        return "wrong key type", st_bytes(('{"t":{"dtype":"BF16","shape":[1],"data_offsets":[0,2],' + bad + '}}').encode(), b"\0\0")
    return "trailing garbage after json", st_bytes(hb + rng.randbytes(rng.randint(1, 20)), data, n=len(hb) + 0)


def case_offsets(rng):
    n = rng.choice((2, 4, 6, 8, 20))
    data = rng.randbytes(n)
    pick = rng.randrange(8)
    if pick == 0: a, b = n, 0
    elif pick == 1: a, b = 0, n + rng.randint(1, 1 << 16)
    elif pick == 2: a, b = 1, n if n % 2 else n - 1
    elif pick == 3: a, b = -2, n
    elif pick == 4: a, b = 0, 2 ** 64 - 1
    elif pick == 5: a, b = 2 ** 63, 2 ** 63 + 2
    elif pick == 6: a, b = 0, 1
    else: a, b = 2, n
    hdr = {"t": {"dtype": rng.choice(("BF16", "F16")), "shape": [max(1, (b - a) // 2) if 0 < b - a < 100 else 1], "data_offsets": [a, b]}}
    if rng.random() < 0.5:   # two tensors, overlapping or swapped
        hdr["u"] = {"dtype": "BF16", "shape": [1], "data_offsets": [rng.choice((0, 2, 4)) % max(2, n), rng.choice((2, 4, 6)) % (n + 1)]}
    return "offsets %d..%d" % (a, b), st_bytes(hdr, data)


def case_shape(rng):
    dt = rng.choice(("BF16", "F16", "F32", "U32"))
    w = WIDTH[dt]
    pick = rng.randrange(8)
    if pick == 0: shape = [2 ** 32, 2 ** 32]
    elif pick == 1: shape = [2 ** 63, 4]
    elif pick == 2: shape = [2 ** 64 - 1]
    elif pick == 3: shape = [3, 5]
    elif pick == 4: shape = [0, 5]
    elif pick == 5: shape = [4, 0]
    elif pick == 6: shape = [1] * rng.choice((1, 8, 33, 64, 300))
    else: shape = [rng.randint(0, 50), rng.randint(0, 50)]
    nbytes = rng.choice((0, 2, 8, 30, 100))
    hdr = {"t": {"dtype": dt, "shape": shape, "data_offsets": [0, nbytes - nbytes % w]}}
    return "shape %s dtype %s" % (shape[:3], dt), st_bytes(hdr, rng.randbytes(nbytes - nbytes % w))


def case_dtype(rng):
    pick = rng.randrange(5)
    if pick == 0: dt = rng.choice(("bf16", "BFLOAT16", "F8_E5M2", "F8_E4M3", "I4", "C64", "", "\u00e9", "F16 ", "BF16\x00"))
    elif pick == 1: dt = rng.choice(("BF16", "F16", "F32"))
    elif pick == 2: dt = "Q" * rng.randint(1, 300)
    else: dt = rng.choice(DTYPES)
    n = 2 * rng.randint(0, 20)
    meta = rng.choice((None, {"format": "pt"}, {"a": 1}, {"a": [1, 2]}, {"a": None}, {"a": {"b": {"c": "d"}}}, "str", 5, [],
                       {"k" * 300: "v" * 3000}, {"\u00e9": "\u4e2d"}))
    hdr = {"t": {"dtype": dt, "shape": [n // 2], "data_offsets": [0, n]}}
    if meta is not None:
        hdr["__metadata__"] = meta
    return "dtype %r metadata %r" % (dt[:12], str(meta)[:12]), st_bytes(hdr, rng.randbytes(n))


def case_pair(rng):
    rows, cols = rng.choice(((2, 4), (3, 8), (1, 16), (5, 5), (4, 128)))
    gdt = rng.choice(("BF16", "F16", "BF16"))
    ddt = rng.choice(("BF16", "F16", "U32", "F32", "BF16"))
    shape_d = rng.choice(([cols, rows], [cols, rows], [rows, cols], [cols, rows + 1], [cols], [cols, rows, 1]))
    gate_vals = []
    for r in range(rows):
        row = [0] * cols
        for _ in range(rng.randint(0, 3)):
            row[rng.randrange(cols)] = rng.choice((1, 0x8001, 5))
        if rng.random() < 0.2:
            row[rng.randrange(cols)] = 0x3F80
        gate_vals += row
    gate = struct.pack("<%dH" % len(gate_vals), *gate_vals)
    nd = 1
    for d in shape_d:
        nd *= d
    down = bytes(rng.choice((0, 0xFE, 0x7F, 0x7E, 0x61)) for _ in range(nd * WIDTH[ddt]))
    stem = rng.choice(("model.layers.0.mlp", "a.gate_proj.b", "x"))
    names = rng.choice((("%s.gate_proj.weight" % stem, "%s.down_proj.weight" % stem),
                        ("%s.gate_proj.scales" % stem, "%s.down_proj.scales" % stem),
                        ("gate_proj.gate_proj", "down_proj.gate_proj"),
                        ("m.gate_proj.weight", "m.down_proj.weight")))
    ts = [(names[0], gdt, [rows, cols], gate), (names[1], ddt, shape_d, down)]
    if rng.random() < 0.3:
        ts.reverse()
    hdr, data = assemble(ts, rng)
    return "pair %s/%s %sx%s -> %s" % (gdt, ddt, rows, cols, shape_d), st_bytes(hdr, data)


def case_random(rng):
    if rng.random() < 0.5:
        return "random bytes", rng.randbytes(rng.randint(0, 4096))
    hdr, data = valid_file(rng)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    return "random behind prefix", struct.pack("<Q", len(hb)) + rng.randbytes(len(hb)) + data


def case_fs(rng, root):
    """Returns (description, argv path) after creating the objects below root."""
    hdr, data = valid_file(rng)
    good = st_bytes(hdr, data)
    k = rng.randrange(7)
    d = os.path.join(root, "m")
    os.makedirs(d, exist_ok=True)
    gp = os.path.join(root, "good.safetensors")
    with open(gp, "wb") as f:
        f.write(good)
    if k == 0:
        os.symlink(gp, os.path.join(d, "a.safetensors"))
        return "valid symlink shard", d
    if k == 1:
        os.symlink(os.path.join(root, "missing"), os.path.join(d, "a.safetensors"))
        return "dangling symlink shard", d
    if k == 2:
        os.symlink("a.safetensors", os.path.join(d, "a.safetensors"))
        return "symlink loop", d
    if k == 3:
        os.mkfifo(os.path.join(d, "a.safetensors"))
        return "FIFO shard", d
    if k == 4:
        os.mkdir(os.path.join(d, "a.safetensors"))
        return "directory named like a shard", d
    if k == 5:
        return "empty directory", d
    with open(os.path.join(d, "a.safetensors"), "wb") as f:
        f.write(good)
    os.mkfifo(os.path.join(d, "config.json"))
    return "shard + FIFO config (--include-configs)", d


HELPERS = {
    "missing": "/nonexistent/helper",
    "directory": "/tmp",
    "not-exec": None,       # created below
    "false": "/usr/bin/false",
    "echo": "/bin/echo",
    "garbage": None,
    "huge": None,
    "binary": None,
    "noeol": None,
}


def make_helpers(root):
    def script(name, body):
        p = os.path.join(root, name)
        with open(p, "w") as f:
            f.write("#!/bin/sh\n" + body + "\n")
        os.chmod(p, 0o755)
        return p
    HELPERS["not-exec"] = os.path.join(root, "plain.txt")
    with open(HELPERS["not-exec"], "w") as f:
        f.write("hello\n")
    HELPERS["garbage"] = script("garbage.sh", 'echo \'{"status":"measured","exact":"x","zero_pos":-1}\'')
    HELPERS["huge"] = script("huge.sh", "head -c 5000000 /dev/zero | tr '\\0' 'a'")
    HELPERS["binary"] = script("binary.sh", "head -c 20000 /dev/urandom")
    HELPERS["noeol"] = script("noeol.sh", 'printf \'{"status":"measured"\'')


def run_case(binary, argv, env, log):
    t0 = time.time()
    try:
        p = subprocess.run(argv, capture_output=True, env=env, timeout=TIMEOUT, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return "HANG", None, time.time() - t0
    dt = time.time() - t0
    err = p.stderr.decode("utf-8", "replace")
    if p.returncode < 0:
        return "SIGNAL %s" % signal.Signals(-p.returncode).name, p.returncode, dt
    for m in MARKERS:
        if m in err:
            return "SANITIZER %s" % err.strip().splitlines()[0][:200], p.returncode, dt
    return None, p.returncode, dt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--binary", default=os.path.join(ROOT, "build", "modelreceipt_asan"))
    ap.add_argument("--cases", type=int, default=1500)
    ap.add_argument("--quick", action="store_true", help="200 cases (release gate)")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--log", default=None)
    args = ap.parse_args(argv)
    if args.quick:
        args.cases = 200
    if not os.path.isfile(args.binary):
        print("binary not found: %s (run `make` first)" % args.binary)
        return 2
    lines, bad = [], 0
    counts = {}
    slowest = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        make_helpers(tmp)
        env0 = dict(os.environ, ASAN_OPTIONS="detect_leaks=0:abort_on_error=0", UBSAN_OPTIONS="print_stacktrace=1")
        for i in range(args.cases):
            rng = random.Random(args.seed * 1000003 + i)
            fam = FAMILIES[i % len(FAMILIES)]
            work = os.path.join(tmp, "c%d" % i)
            os.mkdir(work)
            env = dict(env0, MR_METALPROBE="/nonexistent")
            ok_codes = OK_AUDIT
            if fam == "probe":
                key = rng.choice(sorted(HELPERS))
                env["MR_METALPROBE"] = HELPERS[key]
                desc, cmd, ok_codes = "helper %s" % key, [args.binary, "probe"], OK_PROBE
            elif fam == "fs":
                desc, target = case_fs(rng, work)
                flags = ["--float-audit"] + (["--parity"] if rng.random() < 0.5 else [])
                if "config" in desc:
                    flags.append("--include-configs")
                cmd = [args.binary, *flags, target]
                if desc == "empty directory":
                    ok_codes = (1,)   # documented usage error: no .safetensors files found
            else:
                builder = {"head": case_head, "json": case_json, "offsets": case_offsets, "shape": case_shape, "dtype": case_dtype,
                           "pair": case_pair, "random": case_random}[fam]
                desc, blob = builder(rng)
                path = os.path.join(work, "f.safetensors")
                with open(path, "wb") as f:
                    f.write(blob)
                target = path
                if rng.random() < 0.25:   # as a one-shard model directory
                    os.mkdir(os.path.join(work, "d"))
                    os.rename(path, os.path.join(work, "d", "model.safetensors"))
                    target = os.path.join(work, "d")
                flags = ["--float-audit"]
                r = rng.random()
                if r < 0.4: flags.append("--parity")
                elif r < 0.55: flags.append("--scalar")
                flags += ["--threads", str(rng.choice((1, 2, 4, 16)))]
                if rng.random() < 0.3: flags.append("--merkle")
                cmd = [args.binary, *flags, target]
            problem, rc, secs = run_case(args.binary, cmd, env, lines)
            slowest = max(slowest, secs)
            if problem is None and rc not in ok_codes:
                problem = "UNEXPECTED EXIT %s" % rc
            counts[fam] = counts.get(fam, 0) + 1
            lines.append("%05d %-8s rc=%-4s %5.0f ms  %s%s" % (i, fam, rc, secs * 1000, desc, "" if problem is None else "  <-- " + problem))
            if problem:
                bad += 1
    summary = ["", "cases: %d   failures: %d   slowest call: %.2f s   seed: %d" % (args.cases, bad, slowest, args.seed),
               "families: " + ", ".join("%s=%d" % (k, counts[k]) for k in FAMILIES if k in counts),
               "sanitizers: AddressSanitizer + UBSan (-fno-sanitize-recover=all); allowed exit codes: audit %s, probe %s"
               % (OK_AUDIT, OK_PROBE),
               "RESULT: " + ("PASS" if bad == 0 else "FAIL")]
    out = "\n".join(lines + summary) + "\n"
    if args.log:
        with open(args.log, "w", encoding="utf-8") as f:
            f.write(out)
        print("\n".join(summary))
    else:
        print(out if bad else "\n".join(summary))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
