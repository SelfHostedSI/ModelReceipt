"""Test helpers: an independent pure-Python reference (naive), an optimised pure-Python variant (Counter), a NumPy variant
(optional), a synthetic safetensors generator, a real-excerpt builder and the tamper injections.
The reference is written ONLY from the receipt specification in src/modelreceipt.h, not from the C code."""
import hashlib
import json
import os
import random
import struct
import subprocess
import time
from collections import Counter

DT_SIZE = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
           "I32": 4, "U32": 4, "F32": 4, "F64": 8, "I64": 8, "U64": 8}
FLOATS = {"F16": (5, 10, 16, "<e"), "BF16": (8, 7, 16, None), "F32": (8, 23, 32, "<f"), "F64": (11, 52, 64, "<d")}
POP = [bin(i).count("1") for i in range(256)]


# ------------------------------------------------------------------ reference (naive, straight from the specification)
def _decode_float(dtype, key):
    """Signed magnitude key -> Python float (exact, through struct)."""
    eb, mb, w, fmt = FLOATS[dtype]
    neg = key < 0
    mag = -key if neg else key
    bits = mag | ((1 << (w - 1)) if neg else 0)
    if dtype == "BF16":
        return struct.unpack("<f", struct.pack("<I", bits << 16))[0]
    return struct.unpack(fmt, struct.pack({16: "<H", 32: "<I", 64: "<Q"}[w], bits))[0]


def _fmt_minmax(dtype, key):
    if key is None:
        return None
    v = _decode_float(dtype, key)
    if v == 0:
        v = 0.0
    return float(("%.17g" if dtype == "F64" else "%.9g") % v)


def stats_naive(dtype, data):
    es = DT_SIZE[dtype]
    elems = len(data) // es
    if dtype in FLOATS:
        eb, mb, w, _ = FLOATS[dtype]
        emask, mmask = (1 << eb) - 1, (1 << mb) - 1
        mv = memoryview(data).cast({16: "H", 32: "I", 64: "Q"}[w])
        nan = inf = sub = zer = run = runmax = 0
        kmin = kmax = None
        mag_mask = (1 << (w - 1)) - 1
        for bits in mv:
            e = (bits >> mb) & emask
            m = bits & mmask
            if e == emask:
                if m:
                    nan += 1
                else:
                    inf += 1
                run = 0
                continue
            mag = bits & mag_mask
            key = -mag if bits >> (w - 1) else mag
            if kmin is None or key < kmin:
                kmin = key
            if kmax is None or key > kmax:
                kmax = key
            if e == 0 and m == 0:
                zer += 1
                run += 1
                if run > runmax:
                    runmax = run
            else:
                if e == 0:
                    sub += 1
                run = 0
        return {"elems": elems, "nan": nan, "inf": inf, "subnormal": sub, "zero": zer, "zero_run_max": runmax,
                "min": _fmt_minmax(dtype, kmin), "max": _fmt_minmax(dtype, kmax)}
    zb = ob = pc = 0
    nib = [0] * 16
    is_u32 = dtype == "U32"
    for b in data:
        if b == 0:
            zb += 1
        elif b == 255:
            ob += 1
        pc += POP[b]
        if is_u32:
            nib[b & 15] += 1
            nib[b >> 4] += 1
    out = {"elems": elems, "popcount": pc, "zero_bytes": zb, "ones_bytes": ob}
    if is_u32:
        out["nibble"] = nib
    return out


def stats_counter(dtype, data):
    """Optimised pure Python (Counter over bytes / words): a stronger Python baseline with the same output."""
    es = DT_SIZE[dtype]
    elems = len(data) // es
    if dtype in FLOATS:
        eb, mb, w, _ = FLOATS[dtype]
        emask, mmask = (1 << eb) - 1, (1 << mb) - 1
        mv = memoryview(data).cast({16: "H", 32: "I", 64: "Q"}[w])
        cnt = Counter(mv)
        nan = inf = sub = zer = 0
        kmin = kmax = None
        mag_mask = (1 << (w - 1)) - 1
        for bits, c in cnt.items():
            e = (bits >> mb) & emask
            m = bits & mmask
            if e == emask:
                if m:
                    nan += c
                else:
                    inf += c
                continue
            mag = bits & mag_mask
            key = -mag if bits >> (w - 1) else mag
            if kmin is None or key < kmin:
                kmin = key
            if kmax is None or key > kmax:
                kmax = key
            if e == 0 and m == 0:
                zer += c
            elif e == 0:
                sub += c
        runmax = 0
        if zer:  # scan for zero runs only when zeros exist (an honest shortcut)
            run = 0
            for bits in mv:
                if (bits & mag_mask) == 0:
                    run += 1
                    if run > runmax:
                        runmax = run
                else:
                    run = 0
        return {"elems": elems, "nan": nan, "inf": inf, "subnormal": sub, "zero": zer, "zero_run_max": runmax,
                "min": _fmt_minmax(dtype, kmin), "max": _fmt_minmax(dtype, kmax)}
    cnt = Counter(data)
    nib = [0] * 16
    pc = 0
    for v, c in cnt.items():
        pc += POP[v] * c
        nib[v & 15] += c
        nib[v >> 4] += c
    out = {"elems": elems, "popcount": pc, "zero_bytes": cnt.get(0, 0), "ones_bytes": cnt.get(255, 0)}
    if dtype == "U32":
        out["nibble"] = nib
    return out


def merkle_root(leaves):
    if not leaves:
        return hashlib.sha256(b"").digest()
    level = [hashlib.sha256(b"\x00" + ln).digest() for ln in leaves]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(hashlib.sha256(b"\x01" + level[i] + level[i + 1]).digest())
            else:
                nxt.append(level[i])
        level = nxt
    return level[0]


def _no_dups(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError("duplicate key " + k)
        d[k] = v
    return d


def commit(kind, salt, digest):
    """Salted commitment of one 32-byte digest: SHA256("ModelReceipt-salt-v1" 00 kind be64(len(salt)) salt digest)."""
    return hashlib.sha256(b"ModelReceipt-salt-v1\x00" + kind + struct.pack(">Q", len(salt)) + salt + digest).digest()


def ref_shard(path, stats_fn=stats_naive, salt=None):
    """Reference receipt of one shard: a dict with the same fields as the C JSON output."""
    with open(path, "rb") as f:
        blob = f.read()
    hl = struct.unpack("<Q", blob[:8])[0]
    head = blob[8:8 + hl]
    hdr = json.loads(head.decode("utf-8"), object_pairs_hook=_no_dups)
    data = blob[8 + hl:]
    tensors = []
    for name, ent in hdr.items():
        if name == "__metadata__":
            continue
        b, e = ent["data_offsets"]
        n = 1
        for d in ent["shape"]:
            n *= d
        if n * DT_SIZE[ent["dtype"]] != e - b:
            raise ValueError("shape mismatch " + name)
        tensors.append((name.encode("utf-8"), ent["dtype"], ent["shape"], b, e))
    tensors.sort(key=lambda t: t[0])
    pos = 0
    for t in sorted(tensors, key=lambda t: (t[3], t[4])):
        if t[3] != pos:
            raise ValueError("gap/overlap")
        pos = t[4]
    if pos != len(data):
        raise ValueError("size mismatch")
    out_t, leaves = [], []
    for nm, dt, shape, b, e in tensors:
        raw = data[b:e]
        digest = hashlib.sha256(raw).digest()
        sh = (commit(b"T", salt, digest) if salt else digest).hex()
        line = (b"%d:" % len(nm)) + nm + b"\t" + dt.encode() + b"\t" + ",".join(map(str, shape)).encode() + \
            b"\t" + str(b).encode() + b"\t" + str(e).encode() + b"\t" + sh.encode()
        leaves.append(line)
        out_t.append({"name": nm.decode("utf-8"), "dtype": dt, "shape": shape, "begin": b, "end": e, "sha256": sh,
                      "stats": stats_fn(dt, raw)})
    return {"file": os.path.basename(path), "bytes": len(blob), "header_bytes": hl,
            "file_sha256": (commit(b"F", salt, hashlib.sha256(blob).digest()) if salt else hashlib.sha256(blob).digest()).hex(),
            "header_sha256": (commit(b"H", salt, hashlib.sha256(blob[:8 + hl]).digest()) if salt
                              else hashlib.sha256(blob[:8 + hl]).digest()).hex(),
            "merkle_root": merkle_root(leaves).hex(), "tensor_count": len(out_t), "tensors": out_t}


def ref_model(dirpath, stats_fn=stats_naive, salt=None):
    names = sorted(n for n in os.listdir(dirpath) if n.endswith(".safetensors"))
    shards = [ref_shard(os.path.join(dirpath, n), stats_fn, salt) for n in names]
    h = hashlib.sha256(b"ModelReceipt-v1-salted\n" if salt else b"ModelReceipt-v1\n")
    for s in shards:
        h.update(("shard\t%s\t%d\t%s\t%s\t%s\t%d\n" % (s["file"], s["bytes"], s["file_sha256"], s["header_sha256"],
                                                        s["merkle_root"], s["tensor_count"])).encode())
    return {"model_receipt_sha256": h.hexdigest(), "shards": shards}


# ------------------------------------------------------------------ NumPy variant
def stats_numpy(dtype, data):
    import numpy as np
    es = DT_SIZE[dtype]
    elems = len(data) // es
    if dtype in FLOATS:
        eb, mb, w, _ = FLOATS[dtype]
        emask, mmask = (1 << eb) - 1, (1 << mb) - 1
        x = np.frombuffer(data, dtype={16: "<u2", 32: "<u4", 64: "<u8"}[w])
        e = (x >> mb) & emask
        m = x & mmask
        ae = e == emask
        mz = m == 0
        ez = e == 0
        nan = int(np.count_nonzero(ae & ~mz))
        inf = int(np.count_nonzero(ae & mz))
        zmask = ez & mz
        zer = int(np.count_nonzero(zmask))
        sub = int(np.count_nonzero(ez & ~mz))
        runmax = 0
        if zer:
            d = np.diff(np.concatenate(([0], zmask.astype(np.int8), [0])))
            runmax = int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())
        fin = ~ae
        kmin = kmax = None
        if fin.any():
            mag = (x & ((1 << (w - 1)) - 1)).astype(np.int64)
            key = np.where((x >> (w - 1)) != 0, -mag, mag)
            kmin = int(np.where(fin, key, np.iinfo(np.int64).max).min())
            kmax = int(np.where(fin, key, np.iinfo(np.int64).min).max())
        return {"elems": elems, "nan": nan, "inf": inf, "subnormal": sub, "zero": zer, "zero_run_max": runmax,
                "min": _fmt_minmax(dtype, kmin), "max": _fmt_minmax(dtype, kmax)}
    # strong NumPy variant: a 16-bit histogram (half as many elements as a byte histogram), then derive the byte histogram
    n2 = len(data) // 2
    h16 = np.zeros(65536, dtype=np.int64)
    if n2:
        x16 = np.frombuffer(data, dtype="<u2", count=n2)
        step = 4 << 20
        for i in range(0, n2, step):
            h16 += np.bincount(x16[i:i + step], minlength=65536)
    idx16 = np.arange(65536)
    hist = (np.bincount(idx16 & 255, weights=h16, minlength=256) + np.bincount(idx16 >> 8, weights=h16, minlength=256)).astype(np.int64)
    if len(data) % 2:
        hist[data[-1]] += 1
    pc = int((hist * np.array(POP, dtype=np.int64)).sum())
    out = {"elems": elems, "popcount": pc, "zero_bytes": int(hist[0]), "ones_bytes": int(hist[255])}
    if dtype == "U32":
        idx = np.arange(256)
        out["nibble"] = [int(hist[(idx & 15) == k].sum() + hist[(idx >> 4) == k].sum()) for k in range(16)]
    return out


def numpy_shard(path):
    """NumPy + hashlib counterpart: file hash plus hash and statistics per tensor."""
    import mmap
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            hl = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8:8 + hl].decode("utf-8"))
            base = 8 + hl
            fsha = hashlib.sha256(mm).hexdigest()
            res = {}
            for name, ent in hdr.items():
                if name == "__metadata__":
                    continue
                b, e = ent["data_offsets"]
                raw = mm[base + b:base + e]
                res[name] = {"sha256": hashlib.sha256(raw).hexdigest(), "stats": stats_numpy(ent["dtype"], raw)}
            return {"file_sha256": fsha, "tensors": res}
        finally:
            mm.close()


# ------------------------------------------------------------------ writing / reading safetensors
def write_safetensors(path, tensors, pad=0, metadata=None):
    """tensors: list of (name, dtype, shape, bytes). Data in list order, header padded with `pad` spaces."""
    hdr = {}
    if metadata is not None:
        hdr["__metadata__"] = metadata
    pos = 0
    for name, dt, shape, raw in tensors:
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [pos, pos + len(raw)]}
        pos += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8") + b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, _, _, raw in tensors:
            f.write(raw)
    return path


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def read_header(path):
    with open(path, "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        return hl, json.loads(f.read(hl).decode("utf-8"))


def build_excerpt(src, dst, names, pad=0):
    """Copies the named tensors (in file order) from a real shard into a new valid file (the original is only read)."""
    hl, hdr = read_header(src)
    base = 8 + hl
    sel = sorted((hdr[n]["data_offsets"][0], n) for n in names)
    tensors = []
    with open(src, "rb") as f:
        for _, n in sel:
            b, e = hdr[n]["data_offsets"]
            f.seek(base + b)
            tensors.append((n, hdr[n]["dtype"], hdr[n]["shape"], f.read(e - b)))
    return write_safetensors(dst, tensors, pad=pad, metadata={"format": "mlx"})


# ------------------------------------------------------------------ synthetic data
def _bf16(rng, scale=1.0):
    return struct.unpack("<I", struct.pack("<f", rng.gauss(0, scale)))[0] >> 16


def _f16(rng, scale=1.0):
    v = max(-60000, min(60000, rng.gauss(0, scale)))
    return struct.unpack("<H", struct.pack("<e", v))[0]


def _f32(rng, scale=1.0):
    return struct.unpack("<I", struct.pack("<f", rng.gauss(0, scale)))[0]


def _sprinkle(rng, vals, specials, zero_runs):
    n = len(vals)
    for _ in range(max(3, n // 4000)):
        vals[rng.randrange(n)] = rng.choice(specials)
    for ln in zero_runs:
        s = rng.randrange(0, max(1, n - ln))
        for i in range(s, min(n, s + ln)):
            vals[i] = 0


def synth_tensors(seed=7):
    rng = random.Random(seed)
    t = []
    n = 70000
    v = [_bf16(rng, 0.02) for _ in range(n)]
    _sprinkle(rng, v, [0x7FC0, 0x7F80, 0xFF80, 0x0001, 0x8001, 0x0000, 0x8000, 0x007F], [1, 2, 17, 40])
    t.append(("blk.0.scales", "BF16", [700, 100], struct.pack("<%dH" % n, *v)))
    n = 45000
    v = [_bf16(rng, 0.5) for _ in range(n)]
    _sprinkle(rng, v, [0x0000, 0x8000, 0x7F81], [64])
    t.append(("blk.0.biases", "BF16", [n], struct.pack("<%dH" % n, *v)))
    n = 50001
    v = [_f16(rng, 3.0) for _ in range(n)]
    _sprinkle(rng, v, [0x7E00, 0x7C00, 0xFC00, 0x0001, 0x03FF, 0x8000, 0x0000], [5, 33])
    t.append(("h.f16", "F16", [n], struct.pack("<%dH" % n, *v)))
    n = 40003
    v = [_f32(rng, 1.0) for _ in range(n)]
    _sprinkle(rng, v, [0x7FC00000, 0x7F800000, 0xFF800000, 0x00000001, 0x80000000, 0x00000000], [3, 20])
    t.append(("h.f32", "F32", [n], struct.pack("<%dI" % n, *v)))
    n = 6001
    v = [struct.unpack("<Q", struct.pack("<d", rng.gauss(0, 1e3)))[0] for _ in range(n)]
    v[5] = 0x7FF8000000000000
    v[9] = 0x7FF0000000000000
    v[11] = 0x0000000000000001
    for i in range(20, 40):
        v[i] = 0
    t.append(("h.f64", "F64", [n], struct.pack("<%dQ" % n, *v)))
    w = bytearray(rng.randbytes(262144))
    w[1000:1256] = b"\x00" * 256
    w[5000:5128] = b"\xff" * 128
    t.append(("q.weight", "U32", [256, 256], bytes(w)))
    t.append(("q2.weight", "U32", [11, 7], rng.randbytes(11 * 7 * 4)))
    t.append(("q3.weight", "U32", [512, 640], rng.randbytes(512 * 640 * 4)))
    t.append(("m.i8", "I8", [1001], rng.randbytes(1001)))
    t.append(("m.u8", "U8", [33], bytes(33)))
    t.append(("m.bool", "BOOL", [7, 3], bytes(rng.randrange(2) for _ in range(21))))
    t.append(("m.i64", "I64", [333], rng.randbytes(333 * 8)))
    t.append(("m.f8", "F8_E4M3", [777], rng.randbytes(777)))
    t.append(("m.i16", "I16", [101], rng.randbytes(202)))
    t.append(("e.empty", "U32", [0], b""))
    t.append(("e.scalar", "F32", [], struct.pack("<f", 3.5)))
    t.append(("e.one_bf16", "BF16", [1], struct.pack("<H", 0x3F80)))
    t.append(("n" + chr(0xE4) + "me \"q\"\\z", "U8", [4], b"\x01\x02\x03\x04"))
    return t


def make_synth_dir(dirpath, seed=7, pad=3):
    """Two shards + index.json. Returns the list of shard paths."""
    tens = synth_tensors(seed)
    a = [x for x in tens if x[0] < "m" or x[0].startswith("h.")]
    b = [x for x in tens if x not in a]
    pa = write_safetensors(os.path.join(dirpath, "model-00001-of-00002.safetensors"), a, pad=pad, metadata={"format": "mlx"})
    pb = write_safetensors(os.path.join(dirpath, "model-00002-of-00002.safetensors"), b, pad=pad + 4)
    wm = {n: "model-00001-of-00002.safetensors" for n, *_ in a}
    wm.update({n: "model-00002-of-00002.safetensors" for n, *_ in b})
    total = sum(len(r) for *_, r in tens)
    with open(os.path.join(dirpath, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": wm}, f)
    return [pa, pb]


# ------------------------------------------------------------------ calling the C binary
def run_c(binary, target, extra=(), timeout=900):
    t0 = time.perf_counter()
    p = subprocess.Popen([binary, "--timing", *extra, target], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate(timeout=timeout)
    wall = time.perf_counter() - t0
    try:
        doc = json.loads(out.decode("utf-8")) if out else None
    except ValueError:
        doc = None
    timing = None
    for ln in err.decode("utf-8", "replace").splitlines():
        if ln.startswith('{"wall_s"'):
            timing = json.loads(ln)
    return {"rc": p.returncode, "doc": doc, "timing": timing, "wall": wall, "stderr": err.decode("utf-8", "replace")}


def compare_shard(c_shard, ref):
    """List of differences (empty = identical) between a C JSON shard and the reference shard."""
    diffs = []
    for k in ("file", "bytes", "header_bytes", "file_sha256", "header_sha256", "merkle_root", "tensor_count"):
        if c_shard.get(k) != ref.get(k):
            diffs.append((k, c_shard.get(k), ref.get(k)))
    ct, rt = c_shard.get("tensors", []), ref["tensors"]
    if len(ct) != len(rt):
        diffs.append(("tensor_len", len(ct), len(rt)))
        return diffs
    for a, b in zip(ct, rt):
        for k in ("name", "dtype", "shape", "begin", "end", "sha256"):
            if a[k] != b[k]:
                diffs.append((a["name"] + ":" + k, a[k], b[k]))
        sa, sb = a["stats"], b["stats"]
        for k in sb:
            if sa.get(k) != sb[k]:
                diffs.append((a["name"] + ":stats." + k, sa.get(k), sb[k]))
        if set(sa) != set(sb):
            diffs.append((a["name"] + ":stats.keys", sorted(sa), sorted(sb)))
    return diffs


# ------------------------------------------------------------------ tamper injections
TAMPERS = ["weight_bitflip", "scale_bitflip", "scale_nan", "bias_inf", "scale_zero_block", "truncate_1byte",
                  "header_edit", "tensor_swap"]


def manipulate(kind, src, dst, names):
    """Writes a tampered copy of src to dst. names: weight, scale, bias, swap=(a, b). The original is never touched."""
    with open(src, "rb") as f:
        blob = bytearray(f.read())
    hl, hdr = read_header(src)
    base = 8 + hl

    def span(n):
        b, e = hdr[n]["data_offsets"]
        return base + b, base + e

    if kind == "weight_bitflip":
        s, e = span(names["weight"])
        blob[s + (e - s) // 3 + 1] ^= 0x10
    elif kind == "scale_bitflip":
        s, e = span(names["scale"])
        blob[s + 2 * ((e - s) // 4)] ^= 0x01  # lowest mantissa bit: the value stays finite
    elif kind == "scale_nan":
        s, e = span(names["scale"])
        k = s + 2 * ((e - s) // 6)
        blob[k:k + 2] = struct.pack("<H", 0x7FC0)
    elif kind == "bias_inf":
        s, e = span(names["bias"])
        k = s + 2 * ((e - s) // 6)
        blob[k:k + 2] = struct.pack("<H", 0x7F80)
    elif kind == "scale_zero_block":
        s, e = span(names["scale"])
        k = s + 2 * ((e - s) // 4 - 64)
        blob[k:k + 128] = b"\x00" * 128
    elif kind == "truncate_1byte":
        blob = blob[:-1]
    elif kind == "header_edit":
        i = blob.find(b'"format":"mlx"', 8, base)
        if i >= 0:
            blob[i + 10:i + 13] = b"mly"
        else:  # no metadata block: change the first name character (same length)
            j = blob.find(b'"', 9, base) + 1
            blob[j] = blob[j] ^ 0x01
    elif kind == "tensor_swap":
        a, b = names["swap"]
        (sa, ea), (sb, eb) = span(a), span(b)
        if ea - sa != eb - sb:
            raise ValueError("swap partners differ in size")
        ta, tb = bytes(blob[sa:ea]), bytes(blob[sb:eb])
        blob[sa:ea], blob[sb:eb] = tb, ta
    else:
        raise ValueError(kind)
    with open(dst, "wb") as f:
        f.write(blob)
    return dst


def finding_set(doc):
    return sorted((f["severity"], f["shard"], f["tensor"], f["what"], f["count"]) for f in (doc or {}).get("findings", []))


def detect(baseline, result):
    """Compares a run with the baseline receipt. Returns dict(detected, via=[hash|structure|health])."""
    via = []
    if result["rc"] == 2 or result["doc"] is None or result["doc"].get("model_receipt_sha256") is None:
        via.append("structure")
    if result["doc"] and result["doc"].get("model_receipt_sha256") != baseline["doc"]["model_receipt_sha256"]:
        via.append("hash")
    if result["doc"] and finding_set(result["doc"]) != finding_set(baseline["doc"]):
        via.append("health")
    return {"detected": bool(via), "via": via, "rc": result["rc"]}
