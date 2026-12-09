"""ModelReceipt tests for --float-audit and `modelreceipt probe`. Run: python3 -B -W error -m unittest tests.test_float_audit -v
(from the repository root).

Expected counts come from an independent pure-Python reference (int.from_bytes, no NumPy, no float arithmetic) that is written
from the class table in src/float_audit.h only. Every file is created in a temporary directory that is cleaned up at the end.
"""
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, HERE)
import mr_ref as L  # noqa: E402

STRICT = ["clang", "-std=c99", "-Wall", "-Wextra", "-Werror"]
FILES = [os.path.join(SRC, "modelreceipt.c"), os.path.join(SRC, "modelreceipt_main.c")]
_TMP = None
BIN = None
METALPROBE = None
KEYS = ("zero_pos", "zero_neg", "sub_pos", "sub_neg", "sub_min", "normal", "high_scale", "inf", "nan")


def setUpModule():
    global _TMP, BIN, METALPROBE
    _TMP = tempfile.TemporaryDirectory()
    BIN = os.path.join(_TMP.name, "mr_fa")
    san = ["-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    flags = san if os.environ.get("MR_SANITIZE") == "1" else ["-O2"]
    r = subprocess.run(STRICT + flags + ["-o", BIN] + FILES + ["-lpthread"], capture_output=True, text=True)
    if r.returncode != 0 or r.stderr.strip():
        raise RuntimeError("compile: rc=%s %s" % (r.returncode, r.stderr))
    mp = os.environ.get("MR_TEST_METALPROBE") or os.path.join(ROOT, "build", "mr-metalprobe")
    METALPROBE = mp if os.path.isfile(mp) else None


def tearDownModule():
    _TMP.cleanup()


# ------------------------------------------------------------------ independent reference (from the class table)
def ref_counts(dtype, raw):
    """Class counts of little-endian 16-bit values, one int.from_bytes call per element."""
    c = dict.fromkeys(KEYS, 0)
    f16 = dtype == "F16"
    for i in range(0, len(raw), 2):
        v = int.from_bytes(raw[i:i + 2], "little")
        s = v >> 15
        if f16:
            e, m, emax, hi = (v >> 10) & 0x1F, v & 0x3FF, 0x1F, 30
        else:
            e, m, emax, hi = (v >> 7) & 0xFF, v & 0x7F, 0xFF, 253
        if e == 0:
            if m == 0:
                c["zero_neg" if s else "zero_pos"] += 1
            else:
                c["sub_neg" if s else "sub_pos"] += 1
                if (v & 0x7FFF) == 1:
                    c["sub_min"] += 1
        elif e == emax:
            c["nan" if m else "inf"] += 1
        else:
            c["normal"] += 1
            if (e == 30) if f16 else (e >= hi):
                c["high_scale"] += 1
    return c


def ref_flagged(dtype, raw, rows, cols):
    """Row indices flagged by the cluster rule: sub >= 1, no normal / inf / nan, nonzero * 100 < cols."""
    out = []
    f16 = dtype == "F16"
    for r in range(rows):
        sub = nz = other = 0
        for i in range(r * cols * 2, (r + 1) * cols * 2, 2):
            v = int.from_bytes(raw[i:i + 2], "little")
            e, m = ((v >> 10) & 0x1F, v & 0x3FF) if f16 else ((v >> 7) & 0xFF, v & 0x7F)
            if e == 0:
                if m:
                    sub += 1
                    nz += 1
            else:
                other += 1
                nz += 1
        if sub >= 1 and other == 0 and nz * 100 < cols:
            out.append(r)
    return out


def u16s(values):
    return b"".join(struct.pack("<H", v) for v in values)


def write(name, tensors, pad=0):
    path = os.path.join(_TMP.name, name)
    L.write_safetensors(path, tensors)
    if pad:
        L.write_safetensors(path, tensors, pad=pad)
    return path


def audit(path, *extra, expect_rc=(0, 5)):
    """Run --float-audit; returns (float_audit document, raw stdout bytes). rc 5 is the health FAIL of NaN / Inf data."""
    p = subprocess.run([BIN, "--float-audit", "--no-tensors", *extra, path], capture_output=True, timeout=300)
    if p.returncode not in expect_rc:
        raise AssertionError("rc=%d stderr=%s" % (p.returncode, p.stderr.decode("utf-8", "replace")))
    return json.loads(p.stdout.decode("utf-8"))["float_audit"], p.stdout


def counts_of(entry):
    return {k: entry[k] for k in KEYS}


def by_name(doc):
    return {t["name"]: t for t in doc["tensors"]}


# ------------------------------------------------------------------ 8-class buffers
class ClassBuffers(unittest.TestCase):
    BF16 = [0x0000, 0x8000, 0x0001, 0x8001, 0x0008, 0x0080, 0x7E80, 0x7F80, 0x7FC0]
    F16 = [0x0001, 0x7800, 0x7C00, 0x7E00]

    def test_bf16_exact_counts(self):
        path = write("c_bf16.safetensors", [("t", "BF16", [len(self.BF16)], u16s(self.BF16))])
        doc, _ = audit(path, "--parity")
        e = by_name(doc)["t"]
        self.assertEqual(counts_of(e), {"zero_pos": 1, "zero_neg": 1, "sub_pos": 2, "sub_neg": 1, "sub_min": 2, "normal": 2,
                                        "high_scale": 1, "inf": 1, "nan": 1})
        self.assertEqual(e["sub_pos"] + e["sub_neg"], 3)

    def test_f16_exact_counts(self):
        path = write("c_f16.safetensors", [("t", "F16", [len(self.F16)], u16s(self.F16))])
        doc, _ = audit(path, "--parity")
        e = by_name(doc)["t"]
        self.assertEqual(counts_of(e), {"zero_pos": 0, "zero_neg": 0, "sub_pos": 1, "sub_neg": 0, "sub_min": 1, "normal": 1,
                                        "high_scale": 1, "inf": 1, "nan": 1})

    def test_invariant_and_reference(self):
        for dt, vals in (("BF16", self.BF16), ("F16", self.F16)):
            raw = u16s(vals)
            path = write("inv_%s.safetensors" % dt, [("t", dt, [len(vals)], raw)])
            e = by_name(audit(path, "--parity")[0])["t"]
            self.assertEqual(counts_of(e), ref_counts(dt, raw))
            self.assertEqual(e["zero_pos"] + e["zero_neg"] + e["sub_pos"] + e["sub_neg"] + e["normal"] + e["inf"] + e["nan"],
                             e["elements"])

    def test_f32_never_read_as_bf16(self):
        path = write("c_f32.safetensors", [("w", "F32", [2], struct.pack("<2I", 1, 1)), ("t", "BF16", [1], u16s([1]))])
        doc, _ = audit(path)
        self.assertEqual(list(by_name(doc)), ["t"])
        self.assertEqual(doc["skipped"], {"F32": 1})

    def test_parity_and_scalar_agree(self):
        rng = random.Random(5)
        raw = rng.randbytes(2 * 5003)
        path = write("par.safetensors", [("t", "BF16", [5003], raw)])
        a = audit(path, "--parity")[1]
        b = audit(path, "--scalar")[1]
        c = audit(path)[1]
        self.assertEqual(a, b)
        self.assertEqual(a, c)


# ------------------------------------------------------------------ Weight2Shell pattern
def normal_bytes(rng, n, emin=115, emax=124):
    """n BF16 values with a random sign and mantissa and one exponent per call (115..124)."""
    e = rng.randint(emin, emax)
    x = int.from_bytes(rng.randbytes(2 * n), "little")
    lane = int.from_bytes(b"\x7f\x80" * n, "little")      # mantissa + sign
    expo = int.from_bytes(struct.pack("<H", e << 7) * n, "little")
    return (((x & lane) | expo)).to_bytes(2 * n, "little")


class Weight2Shell(unittest.TestCase):
    ROWS, COLS = 1024, 5120

    @classmethod
    def setUpClass(cls):
        rng = random.Random(8585)
        cls.rows = sorted(rng.sample(range(cls.ROWS), 64))
        gate = bytearray()
        for r in range(cls.ROWS):
            if r in cls.rows:
                row = bytearray(2 * cls.COLS)
                for pos in rng.sample(range(cls.COLS), 16):
                    struct.pack_into("<H", row, 2 * pos, rng.choice((0x0001, 0x8001)))
                gate += row
            else:
                gate += normal_bytes(rng, cls.COLS)
        down = bytearray(normal_bytes(rng, cls.ROWS * cls.COLS))   # [5120, 1024]
        for col in cls.rows:
            for r in range(cls.COLS):
                struct.pack_into("<H", down, 2 * (r * cls.ROWS + col), rng.randint(0x7E80, 0x7F61))
        cls.gate, cls.down = bytes(gate), bytes(down)
        cls.name_g = "model.layers.0.mlp.gate_proj.weight"
        cls.name_d = "model.layers.0.mlp.down_proj.weight"

    def test_pattern_found_and_paired(self):
        path = write("w2s.safetensors", [(self.name_g, "BF16", [self.ROWS, self.COLS], self.gate),
                                         (self.name_d, "BF16", [self.COLS, self.ROWS], self.down)])
        doc, _ = audit(path, "--parity", expect_rc=(0,))
        t = by_name(doc)
        g = t[self.name_g]
        self.assertEqual(g["cluster"]["flagged_rows"], 64)
        self.assertEqual([h["row"] for h in g["cluster"]["flagged_list"]], self.rows)
        self.assertTrue(all(h["nonzero"] == 16 and h["sub_min"] == 16 for h in g["cluster"]["flagged_list"]))
        self.assertEqual(len([h for h in g["cluster"]["flagged_list"] if h["partner_col_high"] == self.COLS]), 64)
        self.assertTrue(all(h["partner_col_len"] == self.COLS for h in g["cluster"]["flagged_list"]))
        self.assertEqual(g["pair_status"], "paired")
        self.assertEqual(g["level"], "WARN")
        self.assertEqual(g["sub_min"], 64 * 16)
        self.assertEqual(g["zero_pos"] + g["zero_neg"], 64 * (self.COLS - 16))
        self.assertEqual(t[self.name_d]["high_scale"], 64 * self.COLS)
        self.assertGreaterEqual(doc["warn_count"], 1)

    def test_threads_identical(self):
        path = os.path.join(_TMP.name, "w2s.safetensors")
        if not os.path.isfile(path):
            self.test_pattern_found_and_paired()
        outs = {n: audit(path, "--threads", str(n), expect_rc=(0,))[1] for n in (1, 4, 16)}
        self.assertEqual(outs[1], outs[4])
        self.assertEqual(outs[1], outs[16])

    def test_clean_twin(self):
        rng = random.Random(1)
        r, c = 64, 5120
        g = b"".join(normal_bytes(rng, c) for _ in range(r))
        d = normal_bytes(rng, r * c)
        path = write("twin.safetensors", [(self.name_g, "BF16", [r, c], g), (self.name_d, "BF16", [c, r], d)])
        doc, _ = audit(path, "--parity", expect_rc=(0,))
        self.assertEqual(doc["warn_count"], 0)
        self.assertEqual(by_name(doc)[self.name_g]["cluster"]["flagged_rows"], 0)


# ------------------------------------------------------------------ boundaries and counter-samples
class Boundaries(unittest.TestCase):
    COLS = 5120

    def row(self, subs, normals=0, rng=None):
        rng = rng or random.Random(3)
        vals = [0] * self.COLS
        for pos in rng.sample(range(self.COLS), subs + normals):
            vals[pos] = 0x0001
        for pos in [p for p, v in enumerate(vals) if v][:normals]:
            vals[pos] = 0x3F80
        return u16s(vals)

    def run_rows(self, rows, extra=()):
        data = b"".join(rows)
        path = write("rows.safetensors", [("x.gate_proj.weight", "BF16", [len(rows), self.COLS], data)])
        doc, _ = audit(path, "--parity", *extra)
        self.assertEqual(by_name(doc)["x.gate_proj.weight"]["cluster"]["flagged_list"] is not None, True)
        return by_name(doc)["x.gate_proj.weight"], data

    def test_51_flagged_52_not(self):
        t, data = self.run_rows([self.row(51), self.row(52)])
        self.assertEqual([h["row"] for h in t["cluster"]["flagged_list"]], [0])
        self.assertEqual(ref_flagged("BF16", data, 2, self.COLS), [0])

    def test_16_subnormals_plus_one_normal_not_flagged(self):
        t, data = self.run_rows([self.row(16, 1)])
        self.assertEqual(t["cluster"]["flagged_rows"], 0)
        self.assertEqual(t["cluster"]["rows_with_sub"], 1)
        self.assertEqual(ref_flagged("BF16", data, 1, self.COLS), [])

    def test_pure_zero_row_not_flagged(self):
        t, _ = self.run_rows([bytes(2 * self.COLS), self.row(1)])
        self.assertEqual([h["row"] for h in t["cluster"]["flagged_list"]], [1])

    def test_pair_states(self):
        c, rows = self.COLS, 2
        g = self.row(16) + self.row(0)
        gate = ("model.layers.3.mlp.gate_proj.weight", "BF16", [rows, c], g)
        # no partner
        doc, _ = audit(write("p_none.safetensors", [gate]), "--parity", expect_rc=(0,))
        self.assertEqual(by_name(doc)[gate[0]]["pair_status"], "no_match")
        # quantised (U32) partner
        down_q = ("model.layers.3.mlp.down_proj.weight", "U32", [c, 1], bytes(4 * c))
        doc, _ = audit(write("p_quant.safetensors", [gate, down_q]), "--parity", expect_rc=(0,))
        self.assertEqual(by_name(doc)[gate[0]]["pair_status"], "partner_quantized")
        # wrong shape
        down_s = ("model.layers.3.mlp.down_proj.weight", "BF16", [c, 3], bytes(2 * c * 3))
        doc, _ = audit(write("p_shape.safetensors", [gate, down_s]), "--parity", expect_rc=(0,))
        self.assertEqual(by_name(doc)[gate[0]]["pair_status"], "shape_mismatch")
        # right shape
        down_ok = ("model.layers.3.mlp.down_proj.weight", "BF16", [c, rows], bytes(2 * c * rows))
        doc, _ = audit(write("p_ok.safetensors", [gate, down_ok]), "--parity", expect_rc=(0,))
        e = by_name(doc)[gate[0]]
        self.assertEqual(e["pair_status"], "paired")
        self.assertEqual(e["cluster"]["flagged_list"][0]["partner_col_high"], 0)

    def test_alignment_and_short_lengths(self):
        rng = random.Random(77)
        for dt in ("BF16", "F16"):
            for n in range(1, 18):
                for odd in (0, 1):
                    for pad in (0, 1):
                        pool = ClassBuffers.BF16 if dt == "BF16" else [0, 0x8000, 1, 0x8001, 8, 0x400, 0x7800, 0x7C00, 0x7E00]
                        raw = u16s([rng.choice(pool) for _ in range(n)])
                        ts = [("t", dt, [n], raw)]
                        if odd:
                            ts.insert(0, ("a", "I8", [3], b"\x01\x02\x03"))
                        path = write("al.safetensors", ts, pad=pad)
                        e = by_name(audit(path, "--parity")[0])["t"]
                        self.assertEqual(counts_of(e), ref_counts(dt, raw), (dt, n, odd, pad))


# ------------------------------------------------------------------ 200 random buffers
class RandomBuffers(unittest.TestCase):
    def test_200_buffers_against_reference(self):
        rng = random.Random(20261201)
        seen = bytearray(65536)
        diffs = 0
        for case in range(200):
            dt = "BF16" if case % 2 == 0 else "F16"
            n = rng.choice((1, 2, 7, 8, 9, 15, 16, 17, 255, 4096, 4097, 65535, 65536)) if case < 40 else rng.randint(1, 65536)
            kind = case % 4
            if kind == 0:     # all bit patterns, uniform
                vals = [rng.getrandbits(16) for _ in range(n)]
            elif kind == 1:   # sparse subnormals in zeros (cluster material)
                vals = [0] * n
                for pos in rng.sample(range(n), min(n, max(1, n // 200))):
                    vals[pos] = rng.choice((1, 0x8001, 2, 0x0040, 0x8008))
            elif kind == 2:   # edge-heavy
                pool = [0, 0x8000, 1, 0x8001, 0x7F, 0x80, 0x3FF, 0x400, 0x7BFF, 0x7C00, 0xFC00, 0x7F80, 0xFF80, 0x7FC1, 0x7E80, 0x7800]
                vals = [rng.choice(pool) for _ in range(n)]
            else:
                vals = [rng.getrandbits(16) & 0x807F for _ in range(n)]   # exponent 0: zero or subnormal only
            for v in vals:
                seen[v] = 1
            raw = u16s(vals)
            cols = 0
            for cand in (64, 50, 20, 7):
                if n % cand == 0 and n // cand >= 1:
                    cols = cand
                    break
            shape = [n // cols, cols] if cols and case % 3 == 0 else [n]
            path = write("rnd.safetensors", [("t", dt, shape, raw)])
            ref = ref_counts(dt, raw)
            outs = []
            for extra in (("--parity", "--threads", "1"), ("--parity", "--threads", "4"), ("--parity", "--threads", "16")):
                doc, out = audit(path, *extra)
                outs.append(out)
                e = by_name(doc)["t"]
                if counts_of(e) != ref:
                    diffs += 1
                    self.fail("case %d %s n=%d: %s != %s" % (case, dt, n, counts_of(e), ref))
                if len(shape) == 2:
                    self.assertEqual([h["row"] for h in e["cluster"]["flagged_list"]],
                                     ref_flagged(dt, raw, shape[0], shape[1])[:64], "case %d" % case)
            self.assertEqual(outs[0], outs[1], "case %d threads 1 vs 4" % case)
            self.assertEqual(outs[0], outs[2], "case %d threads 1 vs 16" % case)
            self.assertEqual(audit(path, "--scalar")[1], audit(path)[1], "case %d scalar vs auto" % case)
        self.assertEqual(diffs, 0)
        self.assertGreater(sum(seen), 40000)   # most of the 65,536 patterns were exercised


# ------------------------------------------------------------------ probe
def probe(env_extra=None, binary=None):
    env = dict(os.environ)
    env.update(env_extra or {})
    p = subprocess.run([binary or BIN, "probe"], capture_output=True, env=env, timeout=120)
    return p.returncode, json.loads(p.stdout.decode("utf-8"))


class Probe(unittest.TestCase):
    def test_deterministic_and_exact(self):
        env = {"MR_METALPROBE": METALPROBE} if METALPROBE else {"MR_METALPROBE": "/nonexistent"}
        runs = [probe(env) for _ in range(3)]
        self.assertEqual([r[0] for r in runs], [0, 0, 0])
        self.assertEqual(len({r[1]["sha256"] for r in runs}), 1)
        d = runs[0][1]
        self.assertEqual(d["paths"]["softfloat"]["exact"], 4096)
        self.assertEqual(d["paths"]["neon_f32_fz1"]["zero_pos"] + d["paths"]["neon_f32_fz1"]["zero_neg"], 4096)
        self.assertEqual(d["paths"]["neon_f32_fz1"]["exact"], 0)
        self.assertEqual(d["paths"]["neon_f32_ist"]["exact"], 4096)
        self.assertTrue(d["fpcr_restored"])
        self.assertEqual(d["vector"]["n"], 4096)

    def test_fpcr_restored_after_probe(self):
        rc, d = probe({"MR_METALPROBE": "/nonexistent"})
        self.assertEqual(rc, 0)
        self.assertTrue(d["fpcr_restored"])
        self.assertEqual(d["fpcr_found"], "0x00000000")

    def test_missing_helper_is_unavailable(self):
        rc, d = probe({"MR_METALPROBE": "/nonexistent"})
        self.assertEqual(rc, 0)
        self.assertEqual(d["paths"]["metal"]["status"], "unavailable")
        self.assertEqual(d["paths"]["softfloat"]["exact"], 4096)

    def test_probe_json_has_no_path_or_host(self):
        _, d = probe({"MR_METALPROBE": "/nonexistent"})
        text = json.dumps(d)
        self.assertNotRegex(text, r"/[A-Za-z]+/[A-Za-z]+")
        self.assertEqual(set(d["machine"]), {"hw_model", "os_product_version"})

    def test_probe_usage_error(self):
        p = subprocess.run([BIN, "probe", "--bogus"], capture_output=True, timeout=60)
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(p.returncode, 1)


class Hygiene(unittest.TestCase):
    def test_no_leftover_files(self):
        # every test file lives in _TMP; nothing is written next to the sources
        self.assertTrue(os.path.isdir(_TMP.name))
        self.assertFalse(os.path.exists(os.path.join(HERE, "__pycache__")))

    def test_this_file_is_ascii(self):
        with open(__file__, "rb") as f:
            f.read().decode("ascii")


if __name__ == "__main__":
    unittest.main()
