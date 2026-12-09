"""ModelReceipt tests. Run: python3 -B -W error -m unittest discover -s tests -v   (from the repository root).

Everything lives in temporary directories; the repository stays free of build output and bytecode. The tests build three
flavours of the binary (fast = NEON + SHA-2 crypto, portable = plain C99, asan = AddressSanitizer + UBSan) with
`clang -std=c99 -Wall -Wextra -Werror`, compare them with an independent Python reference that is written from the receipt
specification only, and cover: differential equality, broken headers, SHA-256 block edges, 8/8 tamper detection,
the `diff` command, salted receipts (`--salt`) and the declared determinism class (`--determinism-class`).
"""
import hashlib
import json
import os
import random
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
BIN = {}
SALT_A = "00112233445566778899aabbccddeeff"
SALT_B = "ffeeddccbbaa99887766554433221100"


def setUpModule():
    global _TMP
    _TMP = tempfile.TemporaryDirectory()
    san = ["-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    sanitize_all = os.environ.get("MR_SANITIZE") == "1"  # MR_SANITIZE=1: every flavour runs under ASan + UBSan
    variants = {
        "fast": san if sanitize_all else ["-O3"],
        "asan": san,
        "portable": (san if sanitize_all else ["-O3"]) + ["-DMR_PORTABLE"],
    }
    for name, flags in variants.items():
        out = os.path.join(_TMP.name, "mr_" + name)
        r = subprocess.run(STRICT + flags + ["-o", out] + FILES + ["-lpthread"], capture_output=True, text=True)
        if r.returncode != 0 or r.stderr.strip():
            raise RuntimeError("compile %s: rc=%s %s" % (name, r.returncode, r.stderr))
        BIN[name] = out


def tearDownModule():
    _TMP.cleanup()


def raw_file(path, header, data=b"", hl=None):
    hb = header if isinstance(header, bytes) else header.encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb) if hl is None else hl))
        f.write(hb)
        f.write(data)
    return path


def run_diff(binary, a, b, extra=()):
    p = subprocess.run([binary, "diff", *extra, a, b], capture_output=True)
    try:
        doc = json.loads(p.stdout.decode("utf-8")) if p.stdout else None
    except ValueError:
        doc = None
    return {"rc": p.returncode, "doc": doc, "stderr": p.stderr.decode("utf-8", "replace"), "stdout": p.stdout}


def save_receipt(binary, target, path, extra=()):
    """Run the checker and store its JSON in `path`; returns the run dict."""
    r = L.run_c(binary, target, extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(r["doc"], f)
    return r


def small_model(dirpath, seed=1, extra=()):
    """One shard with BF16 scales/biases and quantised weights; returns the tensor list."""
    rng = random.Random(seed)
    tens = [("blk.0.scales", "BF16", [4096], struct.pack("<4096H", *[0x3C00 + rng.randrange(64) for _ in range(4096)])),
            ("blk.0.biases", "BF16", [4096], struct.pack("<4096H", *[0x3C00 + rng.randrange(64) for _ in range(4096)])),
            ("q.weight", "U32", [64, 64], rng.randbytes(16384)),
            ("q3.weight", "U32", [64, 64], rng.randbytes(16384)),
            ("q3b.weight", "U32", [64, 64], rng.randbytes(16384))] + list(extra)
    os.makedirs(dirpath, exist_ok=True)
    L.write_safetensors(os.path.join(dirpath, "m.safetensors"), tens, pad=1, metadata={"format": "mlx"})
    return tens


class Build(unittest.TestCase):
    def test_warning_free_and_flavours(self):
        r = subprocess.run([BIN["fast"], "--version"], capture_output=True, text=True)
        self.assertRegex(r.stdout, r"modelreceipt 1\.2 sha256_hw=1 neon=1")
        r = subprocess.run([BIN["portable"], "--version"], capture_output=True, text=True)
        self.assertRegex(r.stdout, r"modelreceipt 1\.2 sha256_hw=0 neon=0")


class Differential(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        L.make_synth_dir(cls.tmp.name)
        cls.ref = L.ref_model(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _check(self, binary, extra=()):
        r = L.run_c(BIN[binary], self.tmp.name, extra)
        self.assertNotIn("ERROR", r["stderr"])
        self.assertEqual(r["rc"], 5)  # injected NaN / Inf on purpose -> health FAIL
        self.assertEqual(r["doc"]["model_receipt_sha256"], self.ref["model_receipt_sha256"])
        for cs, rs in zip(r["doc"]["shards"], self.ref["shards"]):
            self.assertEqual(L.compare_shard(cs, rs), [])
        return r

    def test_fast_default_chunk(self):
        self._check("fast")

    def test_small_and_odd_chunks(self):
        for kib in ("4", "5", "7", "64"):  # chunk borders cut elements -> carry path
            self._check("fast", ["--chunk-kib", kib])

    def test_one_thread(self):
        self._check("fast", ["-j", "1"])

    def test_portable_flavour_equals_neon_flavour_and_reference(self):
        a = L.run_c(BIN["fast"], self.tmp.name)["doc"]
        b = L.run_c(BIN["portable"], self.tmp.name)["doc"]
        self.assertEqual(a, b)
        self._check("portable", ["--chunk-kib", "5"])

    def test_asan_ubsan_clean(self):
        for extra in ([], ["--chunk-kib", "5"]):
            r = L.run_c(BIN["asan"], self.tmp.name, extra)
            self.assertNotIn("Sanitizer", r["stderr"])
            self.assertNotIn("runtime error", r["stderr"])
            self.assertEqual(r["doc"]["model_receipt_sha256"], self.ref["model_receipt_sha256"])

    def test_index_check(self):
        r = L.run_c(BIN["fast"], self.tmp.name)
        ic = r["doc"]["index_check"]
        self.assertTrue(ic["ok"] and ic["total_size_match"])
        with tempfile.TemporaryDirectory() as d2:
            for n in os.listdir(self.tmp.name):
                with open(os.path.join(d2, n), "wb") as g:
                    g.write(L.read_bytes(os.path.join(self.tmp.name, n)))
            ip = os.path.join(d2, "model.safetensors.index.json")
            with open(ip, encoding="utf-8") as fh:
                idx = json.load(fh)
            k = sorted(idx["weight_map"])[0]
            idx["weight_map"][k] = "model-00002-of-00002.safetensors"  # wrong shard
            del idx["weight_map"][sorted(idx["weight_map"])[3]]  # missing entry
            with open(ip, "w", encoding="utf-8") as fh:
                json.dump(idx, fh)
            ic = L.run_c(BIN["fast"], d2)["doc"]["index_check"]
            self.assertFalse(ic["ok"])
            self.assertEqual(ic["tensors_in_wrong_shard"], 1)
            self.assertEqual(ic["tensors_missing_in_index"], 1)


class Sha256Edges(unittest.TestCase):
    def test_all_file_sizes_mod_64(self):
        rng = random.Random(3)
        with tempfile.TemporaryDirectory() as d:
            for n in list(range(0, 140)) + [191, 192, 193, 4095, 4096, 4097]:
                raw = rng.randbytes(n)
                p = L.write_safetensors(os.path.join(d, "s%d.safetensors" % n), [("t", "U8", [n], raw)], pad=n % 5)
                for b in ("fast", "portable"):
                    r = L.run_c(BIN[b], p, ["--chunk-kib", "4"])
                    s = r["doc"]["shards"][0]
                    self.assertEqual(s["file_sha256"], L.file_sha256(p), (b, n))
                    self.assertEqual(s["tensors"][0]["sha256"], hashlib.sha256(raw).hexdigest(), (b, n))


class BrokenHeaders(unittest.TestCase):
    CASES = [
        ("empty", b"", None, b"", "HEADER_LEN"),
        ("seven_bytes", None, None, b"", "HEADER_LEN"),
        ("length_larger_than_file", b"{}", 1000, b"", "HEADER_LEN"),
        ("length_huge", b"{}", 1 << 40, b"", "HEADER_LEN"),
        ("json_open", b"{", None, b"", "JSON"),
        ("json_garbage_at_end", b"{} x", None, b"", "JSON"),
        ("json_nul", b'{"a":\x00}', None, b"", "JSON"),
        ("root_is_list", b"[]", None, b"", "SCHEMA"),
        ("dtype_unknown", b'{"t":{"dtype":"F4","shape":[1],"data_offsets":[0,1]}}', None, b"\x00", "DTYPE"),
        ("shape_mismatch", b'{"t":{"dtype":"U32","shape":[3],"data_offsets":[0,8]}}', None, b"\x00" * 8, "SHAPE"),
        ("shape_negative", b'{"t":{"dtype":"U8","shape":[-1],"data_offsets":[0,1]}}', None, b"\x00", "SHAPE"),
        ("shape_float", b'{"t":{"dtype":"U8","shape":[1.0],"data_offsets":[0,1]}}', None, b"\x00", "SHAPE"),
        ("nine_dims", b'{"t":{"dtype":"U8","shape":[1,1,1,1,1,1,1,1,1],"data_offsets":[0,1]}}', None, b"\x00", "SHAPE"),
        ("gap", b'{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[8,12]}}', None, b"\x00" * 12, "OFFSETS"),
        ("overlap", b'{"a":{"dtype":"U8","shape":[8],"data_offsets":[0,8]},"b":{"dtype":"U8","shape":[8],"data_offsets":[4,12]}}', None, b"\x00" * 12, "OFFSETS"),
        ("begin_after_end", b'{"a":{"dtype":"U8","shape":[0],"data_offsets":[4,0]}}', None, b"\x00" * 4, "OFFSETS"),
        ("unknown_key", b'{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"x":1}}', None, b"\x00", "SCHEMA"),
        ("duplicate_key_in_entry", b'{"a":{"dtype":"U8","dtype":"U8","shape":[1],"data_offsets":[0,1]}}', None, b"\x00", "SCHEMA"),
        ("duplicate_tensor_name", b'{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}', None, b"\x00\x00", "DUP"),
        ("data_too_long", b'{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}', None, b"\x00\x00", "SIZE"),
        ("data_too_short", b'{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}', None, b"\x00\x00", "SIZE"),
        ("utf8_broken", b'{"a\xff":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}', None, b"\x00", "UTF8"),
        ("lone_surrogate", b'{"a\\ud800":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}', None, b"\x00", "UTF8"),
        ("metadata_not_string", b'{"__metadata__":{"k":1},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}', None, b"\x00", "SCHEMA"),
        ("empty_name", b'{"":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}', None, b"\x00", "SCHEMA"),
    ]

    def test_all_rejected_also_under_asan(self):
        with tempfile.TemporaryDirectory() as d:
            for name, header, hl, data, err in self.CASES:
                p = os.path.join(d, name + ".safetensors")
                if name in ("empty", "seven_bytes"):
                    with open(p, "wb") as fh:
                        fh.write(b"" if name == "empty" else b"1234567")
                else:
                    raw_file(p, header, data, hl)
                for b in ("fast", "asan"):
                    r = L.run_c(BIN[b], p)
                    self.assertNotIn("Sanitizer", r["stderr"], name)
                    self.assertNotIn("runtime error", r["stderr"], name)
                    self.assertEqual(r["rc"], 2, (name, b, r["stderr"]))
                    self.assertEqual(r["doc"]["shards"][0]["error"], err, (name, b, r["doc"]["shards"][0]))
                    self.assertIsNone(r["doc"]["model_receipt_sha256"])

    def test_valid_special_cases(self):
        with tempfile.TemporaryDirectory() as d:
            nm = "a" + chr(0xE4) + chr(0x1F600) + "\t\"x\"\\"
            hdr = json.dumps({nm: {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}) + "      "
            p = raw_file(os.path.join(d, "ok.safetensors"), hdr, b"\x01\x02")
            r = L.run_c(BIN["fast"], p)
            self.assertEqual(r["rc"], 0)
            self.assertEqual(r["doc"]["shards"][0]["tensors"][0]["name"], nm)
            self.assertEqual(L.compare_shard(r["doc"]["shards"][0], L.ref_shard(p)), [])
            hdr2 = json.dumps({nm: {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}, ensure_ascii=True)  # ASCII escapes
            p2 = raw_file(os.path.join(d, "ok2.safetensors"), hdr2, b"\x01\x02")
            r2 = L.run_c(BIN["asan"], p2)
            self.assertEqual(r2["doc"]["shards"][0]["tensors"][0]["name"], nm)
            self.assertEqual(r2["doc"]["shards"][0]["tensors"][0]["sha256"], r["doc"]["shards"][0]["tensors"][0]["sha256"])

    def test_randomly_damaged_headers_never_crash(self):
        rng = random.Random(11)
        with tempfile.TemporaryDirectory() as d:
            base = L.write_safetensors(os.path.join(d, "b.safetensors"), [
                ("a.scales", "BF16", [64], bytes(128)), ("a.weight", "U32", [8, 4], bytes(128)), ("c", "F32", [3], bytes(12))],
                pad=2, metadata={"format": "mlx"})
            blob = L.read_bytes(base)
            hl = struct.unpack("<Q", blob[:8])[0]
            for i in range(60):
                m = bytearray(blob)
                for _ in range(rng.randint(1, 4)):
                    m[rng.randrange(0, 8 + hl)] = rng.randrange(256)
                if i % 5 == 0:
                    m = m[:rng.randrange(1, len(m))]
                p = os.path.join(d, "m%d.safetensors" % i)
                with open(p, "wb") as fh:
                    fh.write(bytes(m))
                r = L.run_c(BIN["asan"], p)
                self.assertNotIn("Sanitizer", r["stderr"], i)
                self.assertNotIn("runtime error", r["stderr"], i)
                self.assertIn(r["rc"], (0, 2, 5), (i, r["rc"]))


class Tamper(unittest.TestCase):
    NAMES = {"weight": "q.weight", "scale": "blk.0.scales", "bias": "blk.0.biases", "swap": ("q3.weight", "q3b.weight")}

    def test_eight_of_eight_and_positive_control(self):
        with tempfile.TemporaryDirectory() as d:
            base_dir = os.path.join(d, "base")
            small_model(base_dir)
            base = L.run_c(BIN["fast"], base_dir)
            self.assertEqual(base["rc"], 0)
            self.assertEqual(base["doc"]["status"], "OK")
            ctl = os.path.join(d, "control")  # positive control: an unchanged copy must NOT alarm
            os.mkdir(ctl)
            with open(os.path.join(ctl, "m.safetensors"), "wb") as fh:
                fh.write(L.read_bytes(os.path.join(base_dir, "m.safetensors")))
            self.assertFalse(L.detect(base, L.run_c(BIN["fast"], ctl))["detected"])
            self.assertEqual(len(L.TAMPERS), 8)
            for kind in L.TAMPERS:
                dd = os.path.join(d, kind)
                os.mkdir(dd)
                L.manipulate(kind, os.path.join(base_dir, "m.safetensors"), os.path.join(dd, "m.safetensors"), self.NAMES)
                res = L.run_c(BIN["fast"], dd)
                det = L.detect(base, res)
                self.assertTrue(det["detected"], (kind, det))
                if kind in ("scale_nan", "bias_inf"):
                    self.assertIn("health", det["via"])
                    self.assertEqual(res["rc"], 5)
                if kind == "scale_zero_block":
                    self.assertIn("health", det["via"])
                if kind == "truncate_1byte":
                    self.assertEqual(res["rc"], 2)
                if kind in ("weight_bitflip", "scale_bitflip", "tensor_swap", "header_edit"):
                    self.assertEqual(det["via"], ["hash"], (kind, det))


class ExitCodes(unittest.TestCase):
    def test_expect(self):
        with tempfile.TemporaryDirectory() as d:
            p = L.write_safetensors(os.path.join(d, "m.safetensors"), [("a", "BF16", [4], struct.pack("<4H", 0x3F80, 0, 0, 0))])
            r = L.run_c(BIN["fast"], p)
            self.assertEqual(r["rc"], 0)
            h = r["doc"]["model_receipt_sha256"]
            self.assertEqual(L.run_c(BIN["fast"], p, ["--expect", h])["rc"], 0)
            self.assertEqual(L.run_c(BIN["fast"], p, ["--expect", "0" * 64])["rc"], 3)
            self.assertEqual(subprocess.run([BIN["fast"]], capture_output=True).returncode, 1)
            self.assertEqual(subprocess.run([BIN["fast"], os.path.join(d, "missing")], capture_output=True).returncode, 1)

    def test_the_original_file_is_never_modified(self):
        with tempfile.TemporaryDirectory() as d:
            p = L.write_safetensors(os.path.join(d, "m.safetensors"), [("a", "U32", [4], bytes(16))])
            os.chmod(p, 0o444)
            before = (L.file_sha256(p), os.stat(p).st_mtime_ns)
            self.assertEqual(L.run_c(BIN["fast"], p)["rc"], 0)
            self.assertEqual((L.file_sha256(p), os.stat(p).st_mtime_ns), before)


class DeterminismClass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        small_model(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_default_is_unspecified_and_not_part_of_any_hash(self):
        base = L.run_c(BIN["fast"], self.tmp.name)["doc"]
        self.assertEqual(base["determinism_class"], "UNSPECIFIED")
        for short, full in (("D0", "D0_BIT_EXACT"), ("D1", "D1_LOGIT_BOUNDED"), ("D2", "D2_TOPK"), ("D3", "D3_BEST_EFFORT")):
            for arg in (short, full):
                doc = L.run_c(BIN["fast"], self.tmp.name, ["--determinism-class", arg])["doc"]
                self.assertEqual(doc["determinism_class"], full)
                self.assertEqual(doc["model_receipt_sha256"], base["model_receipt_sha256"])
                self.assertEqual(doc["shards"], base["shards"])

    def test_invalid_class_is_a_usage_error(self):
        for bad in ("D4", "d0", "BIT_EXACT", "", "D0_BIT_EXACT "):
            r = subprocess.run([BIN["fast"], "--determinism-class", bad, self.tmp.name], capture_output=True)
            self.assertEqual(r.returncode, 1, bad)
            self.assertEqual(r.stdout, b"", bad)
        r = subprocess.run([BIN["fast"], self.tmp.name, "--determinism-class"], capture_output=True)
        self.assertEqual(r.returncode, 1)

    def test_class_works_with_salt_and_all_flavours(self):
        for b in ("fast", "portable", "asan"):
            doc = L.run_c(BIN[b], self.tmp.name, ["--salt", SALT_A, "--determinism-class", "D1"])["doc"]
            self.assertEqual(doc["determinism_class"], "D1_LOGIT_BOUNDED")
            self.assertTrue(doc["salted"])

    def test_diff_reports_a_changed_declaration(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.json"), os.path.join(d, "b.json")
            save_receipt(BIN["fast"], self.tmp.name, a, ["--determinism-class", "D0"])
            save_receipt(BIN["fast"], self.tmp.name, b, ["--determinism-class", "D2"])
            r = run_diff(BIN["fast"], a, b)
            self.assertEqual(r["rc"], 3)
            ch = r["doc"]["metadata_changes"]
            self.assertEqual([(c["field"], c["a"], c["b"]) for c in ch], [("determinism_class", "D0_BIT_EXACT", "D2_TOPK")])
            self.assertEqual(r["doc"]["summary"]["tensors_changed"], 0)
            self.assertEqual(run_diff(BIN["fast"], a, a)["rc"], 0)


class Salt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        L.make_synth_dir(cls.tmp.name)
        cls.salt = bytes.fromhex(SALT_A)
        cls.ref = L.ref_model(cls.tmp.name, salt=cls.salt)
        cls.plain = L.ref_model(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_salted_receipt_equals_the_independent_reference_in_every_flavour(self):
        for b in ("fast", "portable", "asan"):
            r = L.run_c(BIN[b], self.tmp.name, ["--salt", SALT_A])
            self.assertNotIn("Sanitizer", r["stderr"])
            self.assertEqual(r["doc"]["model_receipt_sha256"], self.ref["model_receipt_sha256"], b)
            for cs, rs in zip(r["doc"]["shards"], self.ref["shards"]):
                self.assertEqual(L.compare_shard(cs, rs), [], b)

    def test_receipt_documents_the_salt_without_leaking_it(self):
        r = L.run_c(BIN["fast"], self.tmp.name, ["--salt", SALT_A])
        doc = r["doc"]
        self.assertIs(doc["salted"], True)
        self.assertEqual(doc["salt_sha256"], hashlib.sha256(self.salt).hexdigest())
        self.assertEqual(doc["salt_scope"], ["tensor_sha256", "header_sha256", "file_sha256"])
        text = (json.dumps(doc) + r["stderr"]).lower()
        self.assertNotIn(SALT_A, text)
        self.assertNotIn(SALT_A[:16], text)
        self.assertNotIn(SALT_A[16:], text)
        # no unsalted content hash survives in the salted receipt
        for shard in self.plain["shards"]:
            for key in ("file_sha256", "header_sha256", "merkle_root"):
                self.assertNotIn(shard[key], text, key)
            for t in shard["tensors"]:
                self.assertNotIn(t["sha256"], text, t["name"])
        self.assertNotEqual(doc["model_receipt_sha256"], self.plain["model_receipt_sha256"])

    def test_unsalted_receipt_is_unchanged_and_says_so(self):
        doc = L.run_c(BIN["fast"], self.tmp.name)["doc"]
        self.assertIs(doc["salted"], False)
        self.assertNotIn("salt_sha256", doc)
        self.assertNotIn("salt_scope", doc)
        self.assertEqual(doc["model_receipt_sha256"], self.plain["model_receipt_sha256"])   # same hash as receipt format 1.0

    def test_another_salt_gives_another_commitment_for_every_hash(self):
        a = L.run_c(BIN["fast"], self.tmp.name, ["--salt", SALT_A])["doc"]
        b = L.run_c(BIN["fast"], self.tmp.name, ["--salt", SALT_B])["doc"]
        again = L.run_c(BIN["portable"], self.tmp.name, ["--salt", SALT_A])["doc"]
        self.assertEqual(a, again)                                   # deterministic, also across flavours
        self.assertNotEqual(a["model_receipt_sha256"], b["model_receipt_sha256"])
        self.assertNotEqual(a["salt_sha256"], b["salt_sha256"])
        for sa, sb in zip(a["shards"], b["shards"]):
            for key in ("file_sha256", "header_sha256", "merkle_root"):
                self.assertNotEqual(sa[key], sb[key], key)
            for ta, tb in zip(sa["tensors"], sb["tensors"]):
                self.assertEqual((ta["name"], ta["dtype"], ta["shape"], ta["stats"]), (tb["name"], tb["dtype"], tb["shape"], tb["stats"]))
                self.assertNotEqual(ta["sha256"], tb["sha256"], ta["name"])

    def test_the_commitment_is_domain_separated(self):
        digest = hashlib.sha256(b"x").digest()
        self.assertNotEqual(L.commit(b"T", self.salt, digest), hashlib.sha256(self.salt + digest).digest())
        self.assertNotEqual(L.commit(b"T", self.salt, digest), L.commit(b"F", self.salt, digest))
        self.assertNotEqual(L.commit(b"T", self.salt, digest), L.commit(b"H", self.salt, digest))
        self.assertNotEqual(L.commit(b"T", self.salt, digest), L.commit(b"T", self.salt + b"\x00", digest))

    def test_salt_file_equals_salt_and_trailing_newline_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            sf = os.path.join(d, "salt.txt")
            with open(sf, "w", encoding="ascii") as f:
                f.write(SALT_A + "\r\n")
            a = L.run_c(BIN["fast"], self.tmp.name, ["--salt", SALT_A])["doc"]
            b = L.run_c(BIN["fast"], self.tmp.name, ["--salt-file", sf])["doc"]
            self.assertEqual(a, b)
            self.assertEqual(subprocess.run([BIN["fast"], "--salt-file", os.path.join(d, "nope"), self.tmp.name],
                                            capture_output=True).returncode, 1)

    def test_bad_salts_are_usage_errors_and_print_no_receipt(self):
        long_ok = "ab" * 128
        for bad in ("", "00", SALT_A[:-2], SALT_A + "0", "zz" + SALT_A[2:], "ab" * 129, SALT_A.replace("0", "g", 1)):
            r = subprocess.run([BIN["fast"], "--salt", bad, self.tmp.name], capture_output=True)
            self.assertEqual(r.returncode, 1, bad)
            self.assertEqual(r.stdout, b"", bad)
        self.assertEqual(L.run_c(BIN["fast"], self.tmp.name, ["--salt", long_ok])["doc"]["salted"], True)      # 128 bytes is allowed
        self.assertEqual(L.run_c(BIN["fast"], self.tmp.name, ["--salt", SALT_A.upper()])["doc"]["model_receipt_sha256"],
                         self.ref["model_receipt_sha256"])                                                       # hex is case-insensitive
        r = subprocess.run([BIN["fast"], "--salt", SALT_A, "--salt-file", "x", self.tmp.name], capture_output=True)
        self.assertEqual(r.returncode, 1)

    def test_expect_works_with_the_salted_hash(self):
        h = self.ref["model_receipt_sha256"]
        self.assertEqual(L.run_c(BIN["fast"], self.tmp.name, ["--salt", SALT_A, "--expect", h])["rc"], 5)   # health FAIL stays 5, not 3
        self.assertEqual(L.run_c(BIN["fast"], self.tmp.name, ["--salt", SALT_A, "--expect", "0" * 64])["rc"], 3)
        self.assertEqual(L.run_c(BIN["fast"], self.tmp.name, ["--salt", SALT_B, "--expect", h])["rc"], 3)

    def test_a_failed_shard_stays_a_failed_shard_when_salted(self):
        with tempfile.TemporaryDirectory() as d:
            p = raw_file(os.path.join(d, "bad.safetensors"), b"{", b"")
            r = L.run_c(BIN["asan"], p, ["--salt", SALT_A])
            self.assertEqual(r["rc"], 2)
            self.assertIsNone(r["doc"]["model_receipt_sha256"])
            self.assertIs(r["doc"]["salted"], True)


class Diff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = cls.tmp.name
        cls.base_dir = os.path.join(cls.d, "base")
        small_model(cls.base_dir)
        cls.a = os.path.join(cls.d, "a.json")
        save_receipt(BIN["fast"], cls.base_dir, cls.a)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tampered(self, kind, tag=None):
        dd = os.path.join(self.d, "t_" + (tag or kind))
        os.makedirs(dd, exist_ok=True)
        L.manipulate(kind, os.path.join(self.base_dir, "m.safetensors"), os.path.join(dd, "m.safetensors"), Tamper.NAMES)
        out = os.path.join(self.d, "t_" + (tag or kind) + ".json")
        save_receipt(BIN["fast"], dd, out)
        return out

    def test_identical_receipts_exit_zero_in_every_flavour(self):
        copy = os.path.join(self.d, "copy.json")
        save_receipt(BIN["portable"], self.base_dir, copy)       # another flavour must give the same receipt
        for b in ("fast", "portable", "asan"):
            r = run_diff(BIN[b], self.a, copy)
            self.assertEqual(r["rc"], 0, b)
            self.assertNotIn("Sanitizer", r["stderr"])
            doc = r["doc"]
            self.assertTrue(doc["identical"] and doc["comparable"])
            self.assertEqual(sum(v for k, v in doc["summary"].items() if isinstance(v, int) and not isinstance(v, bool)), 0)
            self.assertEqual(doc["a"]["tensors"], 5)
            self.assertEqual(doc["a"]["model_receipt_sha256"], doc["b"]["model_receipt_sha256"])
        self.assertEqual(run_diff(BIN["fast"], self.a, self.a)["rc"], 0)

    def test_every_tamper_is_found_with_exit_three(self):
        found = {}
        for kind in L.TAMPERS:
            b = self.tampered(kind)
            r = run_diff(BIN["fast"], self.a, b)
            self.assertEqual(r["rc"], 3, kind)
            self.assertFalse(r["doc"]["identical"], kind)
            found[kind] = r["doc"]
        self.assertEqual(len(found), 8)
        names = lambda doc, key: [t["name"] for t in doc[key]]  # noqa: E731
        # a flipped weight bit changes the hash of that tensor, the shard hashes and the bit statistics of that tensor only
        w = found["weight_bitflip"]
        self.assertEqual(names(w, "tensors_changed"), ["q.weight"])
        self.assertEqual([f["field"] for f in w["tensors_changed"][0]["fields"]], ["sha256"])
        self.assertEqual(names(w, "health_changed"), ["q.weight"])
        self.assertFalse(w["health_changed"][0]["scale_or_bias"])
        self.assertEqual([f["field"] for f in w["health_changed"][0]["fields"]], ["popcount", "nibble"])
        self.assertIn("file_sha256", [f["field"] for f in w["shards_changed"][0]["fields"]])
        self.assertEqual([c["field"] for c in w["metadata_changes"]], ["model_receipt_sha256"])
        self.assertEqual(w["summary"]["metadata_changed"], 1)
        # scale / bias health changes are reported as health changes of a scale or bias tensor
        for kind, tensor in (("scale_nan", "blk.0.scales"), ("bias_inf", "blk.0.biases"), ("scale_zero_block", "blk.0.scales")):
            doc = found[kind]
            self.assertEqual(names(doc, "health_changed"), [tensor], kind)
            self.assertTrue(doc["health_changed"][0]["scale_or_bias"], kind)
            self.assertEqual(names(doc, "tensors_changed"), [tensor], kind)
        nan = {f["field"]: (f["a"], f["b"]) for f in found["scale_nan"]["health_changed"][0]["fields"]}
        self.assertEqual(nan["nan"], (0, 1))
        inf = {f["field"]: (f["a"], f["b"]) for f in found["bias_inf"]["health_changed"][0]["fields"]}
        self.assertEqual(inf["inf"], (0, 1))
        self.assertEqual(found["scale_nan"]["b"]["status"], "FAIL")
        self.assertEqual([c["field"] for c in found["scale_nan"]["metadata_changes"]], ["status", "model_receipt_sha256"])
        # a swap changes two tensors, a header edit changes the header hash only
        self.assertEqual(names(found["tensor_swap"], "tensors_changed"), ["q3.weight", "q3b.weight"])
        self.assertEqual(found["header_edit"]["summary"]["tensors_changed"], 0)
        self.assertIn("header_sha256", [f["field"] for f in found["header_edit"]["shards_changed"][0]["fields"]])
        # a truncated file is a failed shard: the second receipt has no model hash
        self.assertIsNone(found["truncate_1byte"]["b"]["model_receipt_sha256"])

    def test_added_removed_and_moved_tensors(self):
        d2 = os.path.join(self.d, "variant")
        extra = [("extra.weight", "U32", [8, 8], bytes(range(256)))]
        tens = small_model(d2, extra=extra)
        self.assertEqual(len(tens), 6)
        b = os.path.join(self.d, "variant.json")
        save_receipt(BIN["fast"], d2, b)
        r = run_diff(BIN["fast"], self.a, b)
        self.assertEqual(r["rc"], 3)
        doc = r["doc"]
        self.assertEqual([(t["name"], t["shard"], t["dtype"]) for t in doc["tensors_added"]], [("extra.weight", "m.safetensors", "U32")])
        self.assertEqual(doc["tensors_removed"], [])
        self.assertEqual(doc["summary"]["tensors_added"], 1)
        rev = run_diff(BIN["asan"], b, self.a)           # reversed: the same tensor is "removed", under ASan
        self.assertEqual(rev["rc"], 3)
        self.assertEqual([t["name"] for t in rev["doc"]["tensors_removed"]], ["extra.weight"])
        self.assertNotIn("Sanitizer", rev["stderr"])
        # a tensor that moves to another shard file is one change, not one removal plus one addition
        d3 = os.path.join(self.d, "moved")
        os.makedirs(d3)
        tens = small_model(os.path.join(self.d, "unused"))
        L.write_safetensors(os.path.join(d3, "n.safetensors"), tens, pad=1, metadata={"format": "mlx"})
        c = os.path.join(self.d, "moved.json")
        save_receipt(BIN["fast"], d3, c)
        mv = run_diff(BIN["fast"], self.a, c)["doc"]
        self.assertEqual(mv["summary"]["tensors_moved"], 5)
        self.assertEqual((mv["summary"]["tensors_added"], mv["summary"]["tensors_removed"]), (0, 0))
        self.assertEqual((mv["shards_added"], mv["shards_removed"]), (["n.safetensors"], ["m.safetensors"]))

    def test_different_salts_are_not_comparable_and_the_same_salt_is(self):
        sa, sb, sc = (os.path.join(self.d, n) for n in ("sa.json", "sb.json", "sc.json"))
        save_receipt(BIN["fast"], self.base_dir, sa, ["--salt", SALT_A])
        save_receipt(BIN["fast"], self.base_dir, sb, ["--salt", SALT_B])
        save_receipt(BIN["portable"], self.base_dir, sc, ["--salt", SALT_A])
        same = run_diff(BIN["fast"], sa, sc)
        self.assertEqual(same["rc"], 0)
        self.assertTrue(same["doc"]["comparable"] and same["doc"]["identical"])
        other = run_diff(BIN["fast"], sa, sb)
        self.assertEqual(other["rc"], 3)
        doc = other["doc"]
        self.assertFalse(doc["comparable"])
        self.assertIn("different salts", doc["summary"]["hash_comparison"])
        self.assertEqual(doc["summary"]["tensors_changed"], 0)        # structure is still compared, hashes are not
        self.assertEqual([c["field"] for c in doc["metadata_changes"]], ["salt_sha256"])
        mixed = run_diff(BIN["fast"], self.a, sa)
        self.assertEqual(mixed["rc"], 3)
        self.assertFalse(mixed["doc"]["comparable"])
        self.assertEqual(mixed["doc"]["metadata_changes"][0]["field"], "salted")
        # tamper under a salt is still found (same salt)
        dd = os.path.join(self.d, "salted_tamper")
        os.makedirs(dd)
        L.manipulate("weight_bitflip", os.path.join(self.base_dir, "m.safetensors"), os.path.join(dd, "m.safetensors"), Tamper.NAMES)
        st = os.path.join(self.d, "st.json")
        save_receipt(BIN["fast"], dd, st, ["--salt", SALT_A])
        hit = run_diff(BIN["fast"], sa, st)
        self.assertEqual(hit["rc"], 3)
        self.assertTrue(hit["doc"]["comparable"])
        self.assertEqual([t["name"] for t in hit["doc"]["tensors_changed"]], ["q.weight"])

    def test_version_1_0_receipts_without_the_new_fields_still_compare(self):
        with open(self.a, encoding="utf-8") as f:
            doc = json.load(f)
        old = {k: v for k, v in doc.items() if k not in ("salted", "determinism_class")}
        old["modelreceipt"] = "1.0"
        p = os.path.join(self.d, "v10.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(old, f)
        r = run_diff(BIN["fast"], p, self.a)
        self.assertEqual(r["rc"], 0)
        self.assertEqual((r["doc"]["a"]["modelreceipt"], r["doc"]["b"]["modelreceipt"]), ("1.0", "1.2"))

    def test_no_tensor_receipts_compare_at_shard_level(self):
        na, nb = os.path.join(self.d, "na.json"), os.path.join(self.d, "nb.json")
        save_receipt(BIN["fast"], self.base_dir, na, ["--no-tensors"])
        self.assertEqual(run_diff(BIN["fast"], na, na)["rc"], 0)
        dd = os.path.join(self.d, "nt")
        os.makedirs(dd)
        L.manipulate("weight_bitflip", os.path.join(self.base_dir, "m.safetensors"), os.path.join(dd, "m.safetensors"), Tamper.NAMES)
        save_receipt(BIN["fast"], dd, nb, ["--no-tensors"])
        r = run_diff(BIN["fast"], na, nb)
        self.assertEqual(r["rc"], 3)
        self.assertFalse(r["doc"]["summary"]["tensor_level"])
        self.assertEqual(r["doc"]["summary"]["shards_changed"], 1)
        mixed = run_diff(BIN["fast"], na, self.a)                  # one side has tensors, the other not: shard level only
        self.assertEqual(mixed["rc"], 0)

    def test_limit_caps_the_lists_but_not_the_counts(self):
        b = self.tampered("tensor_swap", "limit")
        r = run_diff(BIN["fast"], self.a, b, ["--limit", "1"])
        self.assertEqual(r["rc"], 3)
        self.assertEqual(r["doc"]["summary"]["tensors_changed"], 2)
        self.assertEqual(len(r["doc"]["tensors_changed"]), 1)
        self.assertTrue(r["doc"]["truncated"])
        full = run_diff(BIN["fast"], self.a, b, ["--limit", "0"])
        self.assertEqual(len(full["doc"]["tensors_changed"]), 2)
        self.assertFalse(full["doc"]["truncated"])

    def test_bad_input_and_usage(self):
        junk, wrong = os.path.join(self.d, "junk.json"), os.path.join(self.d, "wrong.json")
        with open(junk, "w", encoding="utf-8") as f:
            f.write("{not json")
        with open(wrong, "w", encoding="utf-8") as f:
            f.write('{"hello": 1}')
        for b in ("fast", "asan"):
            for bad in (junk, wrong, os.path.join(self.d, "missing.json")):
                for pair in ((self.a, bad), (bad, self.a)):
                    r = run_diff(BIN[b], *pair)
                    self.assertEqual(r["rc"], 2, (b, pair))
                    self.assertIn("error", r["doc"])
                    self.assertNotIn("Sanitizer", r["stderr"])
        for argv in (["diff"], ["diff", self.a], ["diff", self.a, self.a, self.a], ["diff", "--bogus", self.a, self.a]):
            self.assertEqual(subprocess.run([BIN["fast"], *argv], capture_output=True).returncode, 1, argv)

    def test_a_truncated_receipt_never_crashes_the_parser(self):
        with open(self.a, "rb") as f:
            blob = f.read()
        rng = random.Random(21)
        for i in range(25):
            p = os.path.join(self.d, "cut%d.json" % i)
            cut = rng.randrange(1, len(blob))
            with open(p, "wb") as f:
                f.write(blob[:cut])
            r = run_diff(BIN["asan"], p, self.a)
            self.assertIn(r["rc"], (2, 3), i)
            self.assertNotIn("Sanitizer", r["stderr"], i)
            self.assertNotIn("runtime error", r["stderr"], i)


if __name__ == "__main__":
    unittest.main()
