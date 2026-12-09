"""Head-to-head timing: modelreceipt vs. naive Python, optimised Python, NumPy + hashlib and plain hashlib.

    python3 -B benchmarks/bench_vs_python.py --binary build/modelreceipt [--mib 64] [--runs 3] [--shard FILE]

Without --shard a synthetic shard of about --mib MiB is written to a temporary directory (random quantised weights plus BF16
scales and biases, the same layout as a 4-bit MLX checkpoint). With --shard the given safetensors file is used instead
(read-only). Every implementation does the same work: SHA-256 of every tensor and of the file, plus the health statistics of
every tensor (NaN / Inf / subnormal / zero counts, longest zero run, min / max, bit statistics). `hashlib` alone does only the
hashes, so it is reported but not a like-for-like competitor. The naive pure-Python reference is slow: keep --mib small.

The published numbers in the README (a 267.5 MiB excerpt of a real 4-bit 32B model, median of 3 runs) came from the same
comparison; this script reproduces the method on data you can generate yourself. Results depend on the machine and on the
page cache (all files are read once before timing, so the numbers are warm-cache numbers).
"""
import argparse
import hashlib
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tests"))
import mr_ref as L  # noqa: E402


def make_shard(path, mib):
    """About `mib` MiB: 3/4 quantised U32 weights, 1/4 BF16 scales and biases (random values, invented)."""
    rng = random.Random(77)
    total = mib << 20
    n_u32 = (total * 3 // 4) // 4
    n_bf = (total // 4) // 2
    rows = 4096
    tensors = []
    left = n_u32
    i = 0
    while left > 0:
        n = min(left, rows * 1024)
        tensors.append(("layers.%d.weight" % i, "U32", [n], rng.randbytes(n * 4)))
        left -= n
        i += 1
    left = n_bf
    i = 0
    while left > 0:
        n = min(left, 1 << 20)
        vals = [0x3C00 + rng.randrange(256) for _ in range(min(n, 1 << 16))]
        raw = (struct.pack("<%dH" % len(vals), *vals) * (n // len(vals) + 1))[: 2 * n]
        tensors.append(("layers.%d.%s" % (i, "scales" if i % 2 == 0 else "biases"), "BF16", [n], raw))
        left -= n
        i += 1
    L.write_safetensors(path, tensors, pad=0, metadata={"format": "mlx"})
    return path


def timed(fn, runs):
    best = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        best.append(time.perf_counter() - t0)
    best.sort()
    return best[len(best) // 2]


def python_variant(path, stats_fn):
    """Same work as the C binary with a Python statistics function."""
    return lambda: L.ref_shard(path, stats_fn)


def hashlib_only(path):
    def run():
        with open(path, "rb") as f:
            blob = f.read()
        hl = struct.unpack("<Q", blob[:8])[0]
        hdr = json.loads(blob[8:8 + hl].decode("utf-8"))
        hashlib.sha256(blob).hexdigest()
        for name, ent in hdr.items():
            if name != "__metadata__":
                b, e = ent["data_offsets"]
                hashlib.sha256(blob[8 + hl + b: 8 + hl + e]).hexdigest()
    return run


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--binary", required=True, help="path to the modelreceipt binary")
    ap.add_argument("--mib", type=int, default=32, help="size of the synthetic shard (default 32)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--shard", help="use this safetensors file instead of a synthetic one")
    ap.add_argument("--skip-naive", action="store_true", help="skip the slow naive pure-Python reference")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="mr_bench_") as tmp:
        path = args.shard or make_shard(os.path.join(tmp, "bench.safetensors"), args.mib)
        size = os.path.getsize(path)
        with open(path, "rb") as f:          # warm the page cache once
            while f.read(8 << 20):
                pass
        results = []

        def add(name, fn):
            sec = timed(fn, args.runs)
            results.append({"name": name, "seconds": round(sec, 4), "mib_per_s": round(size / (1 << 20) / sec, 1)})

        add("modelreceipt (C99 + NEON)", lambda: subprocess.run([args.binary, "-j", "1", "--no-tensors", path], capture_output=True, check=False))
        try:
            import numpy  # noqa: F401
            add("NumPy + hashlib", lambda: L.numpy_shard(path))
        except ImportError:
            results.append({"name": "NumPy + hashlib", "seconds": None, "mib_per_s": None, "note": "numpy not installed"})
        add("optimised Python (Counter)", python_variant(path, L.stats_counter))
        if not args.skip_naive:
            add("naive pure Python", python_variant(path, L.stats_naive))
        add("hashlib only (no statistics)", hashlib_only(path))
    base = results[0]["seconds"]
    for r in results:
        r["modelreceipt_is_faster_by"] = round(r["seconds"] / base, 2) if r["seconds"] else None
    print(json.dumps({"bytes": size, "runs": args.runs, "median_seconds": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
