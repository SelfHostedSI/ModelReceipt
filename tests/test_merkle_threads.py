"""ModelReceipt tests for the model-wide tensor Merkle tree (--merkle), the parallel scheduler (--threads) and the NEON
statistics kernels. Run: python3 -B -W error -m unittest discover -s tests -v   (from the repository root).

The Merkle tree and the inclusion proofs are recomputed by an independent Python implementation that is written from the
format description in src/modelreceipt.h only. Set MR_SANITIZE=1 to build every flavour with AddressSanitizer + UBSan.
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
SAN = ["-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
THREADS = (1, 2, 4, 8, 16)
_TMP = None
BIN = {}


def setUpModule():
    global _TMP
    _TMP = tempfile.TemporaryDirectory()
    san = os.environ.get("MR_SANITIZE") == "1"
    variants = {"fast": SAN if san else ["-O3"], "portable": (SAN if san else ["-O3"]) + ["-DMR_PORTABLE"], "asan": SAN}
    for name, flags in variants.items():
        out = os.path.join(_TMP.name, "mr_" + name)
        r = subprocess.run(STRICT + flags + ["-o", out] + FILES + ["-lpthread"], capture_output=True, text=True)
        if r.returncode != 0 or r.stderr.strip():
            raise RuntimeError("compile %s: rc=%s %s" % (name, r.returncode, r.stderr))
        BIN[name] = out


def tearDownModule():
    _TMP.cleanup()


# ------------------------------------------------------------------ independent Merkle reference (from the header text)
def ref_leaf(shard, name, dtype, shape, digest_hex):
    csv = ",".join(str(int(d)) for d in shape)
    msg = b"mr-leaf-v1\0" + shard.encode() + b"\0" + name.encode() + b"\0" + dtype.encode() + b"\0" + csv.encode() + b"\0"
    return hashlib.sha256(msg + bytes.fromhex(digest_hex)).digest()


def ref_levels(leaves):
    if not leaves:
        return []
    levels = [list(leaves)]
    while len(levels[-1]) > 1:
        cur = levels[-1]
        nxt = []
        for i in range(0, len(cur), 2):
            right = cur[i + 1] if i + 1 < len(cur) else cur[i]
            nxt.append(hashlib.sha256(b"mr-node-v1\0" + cur[i] + right).digest())
        levels.append(nxt)
    return levels


def ref_root(leaves):
    lv = ref_levels(leaves)
    return lv[-1][0] if lv else hashlib.sha256(b"mr-empty-v1").digest()


def ref_tree_from_receipt(doc):
    """(root hex, [(shard, tensor, leaf)]) rebuilt from the tensor lists of a receipt."""
    ents = []
    for sh in doc["shards"]:
        for t in sh["tensors"]:
            ents.append((sh["file"].encode(), t["name"].encode(), ref_leaf(sh["file"], t["name"], t["dtype"], t["shape"], t["sha256"])))
    ents.sort(key=lambda e: (e[0], e[1]))
    leaves = [e[2] for e in ents]
    return ref_root(leaves).hex(), [(a.decode(), b.decode(), c) for a, b, c in ents]


def ref_verify(leaf, index, count, siblings, root):
    """Independent inclusion-proof check: siblings bottom-up; the last node of an odd level is paired with itself and takes no sibling."""
    if not 0 <= index < count:
        return False
    node, idx, n = leaf, index, count
    sib = list(siblings)
    while n > 1:
        if idx % 2 == 0 and idx + 1 == n:  # last node of an odd level: paired with itself, no sibling in the proof
            node = hashlib.sha256(b"mr-node-v1\0" + node + node).digest()
            idx //= 2
            n = (n + 1) // 2
            continue
        if not sib:
            return False
        s = sib.pop(0)
        if idx % 2 == 0:
            node = hashlib.sha256(b"mr-node-v1\0" + node + s).digest()
        else:
            node = hashlib.sha256(b"mr-node-v1\0" + s + node).digest()
        idx //= 2
        n = (n + 1) // 2
    return not sib and node == root


def run(binary, target, extra=()):
    r = L.run_c(binary, target, extra)
    if r["stderr"] and ("ERROR: AddressSanitizer" in r["stderr"] or "runtime error" in r["stderr"]):
        raise AssertionError("sanitizer report:\n" + r["stderr"])
    return r


def cli(binary, *args):
    p = subprocess.run([binary, *args], capture_output=True)
    err = p.stderr.decode("utf-8", "replace")
    if "ERROR: AddressSanitizer" in err or "runtime error" in err:
        raise AssertionError("sanitizer report:\n" + err)
    try:
        doc = json.loads(p.stdout.decode("utf-8")) if p.stdout else None
    except ValueError:
        doc = None
    return p.returncode, doc


def bf16_block(rng, n):
    return struct.pack("<%dH" % n, *[(0x3C00 + rng.randrange(512)) ^ (0x8000 if rng.random() < 0.5 else 0) for _ in range(n)])


def n_tensor_shard(path, n, seed=3):
    """One shard with n tensors of mixed dtypes (no NaN / Inf)."""
    rng = random.Random(seed)
    tens = []
    for i in range(n):
        kind = i % 3
        if kind == 0:
            tens.append(("t.%02d.scales" % i, "BF16", [8, 16], bf16_block(rng, 128)))
        elif kind == 1:
            tens.append(("t.%02d.weight" % i, "U32", [4, 8], rng.randbytes(128)))
        else:
            tens.append(("t.%02d.f32" % i, "F32", [16], struct.pack("<16f", *[rng.uniform(-2, 2) for _ in range(16)])))
    return L.write_safetensors(path, tens, pad=2, metadata={"format": "mlx"})


def two_shard_model(dirpath, seed=11):
    """17 tensors in two shards (9 + 8), BF16 scales / biases, U32 weights; healthy (status OK)."""
    rng = random.Random(seed)
    os.makedirs(dirpath, exist_ok=True)
    a, b = [], []
    for i in range(3):
        a += [("layers.%d.mlp.scales" % i, "BF16", [64, 32], bf16_block(rng, 2048)),
              ("layers.%d.mlp.biases" % i, "BF16", [64, 32], bf16_block(rng, 2048)),
              ("layers.%d.mlp.weight" % i, "U32", [64, 16], rng.randbytes(4096))]
    for i in range(3, 5):
        b += [("layers.%d.attn.scales" % i, "BF16", [64, 32], bf16_block(rng, 2048)),
              ("layers.%d.attn.biases" % i, "BF16", [64, 32], bf16_block(rng, 2048)),
              ("layers.%d.attn.weight" % i, "U32", [64, 16], rng.randbytes(4096))]
    b += [("norm.weight", "BF16", [64, 32], bf16_block(rng, 2048)), ("lm_head.weight", "U32", [64, 16], rng.randbytes(4096))]
    pa = L.write_safetensors(os.path.join(dirpath, "model-00001-of-00002.safetensors"), a, pad=4, metadata={"format": "mlx"})
    pb = L.write_safetensors(os.path.join(dirpath, "model-00002-of-00002.safetensors"), b, pad=4, metadata={"format": "mlx"})
    return pa, pb


def copy_dir(src, dst):
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        with open(os.path.join(src, f), "rb") as fi, open(os.path.join(dst, f), "wb") as fo:
            fo.write(fi.read())


def rewrite_header(path, fn):
    """Applies fn(header dict) and writes the file back with the same header length and data (padding absorbs changes)."""
    blob = L.read_bytes(path)
    hl = struct.unpack("<Q", blob[:8])[0]
    hdr = json.loads(blob[8:8 + hl].decode("utf-8"))
    fn(hdr)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    if len(hb) > hl:
        raise ValueError("header grew")
    with open(path, "wb") as f:
        f.write(blob[:8] + hb + b" " * (hl - len(hb)) + blob[8 + hl:])


def patch_bytes(path, tensor, rel, new):
    blob = bytearray(L.read_bytes(path))
    hl, hdr = L.read_header(path)
    s = 8 + hl + hdr[tensor]["data_offsets"][0] + rel
    blob[s:s + len(new)] = new
    with open(path, "wb") as f:
        f.write(blob)


# The eight manipulations: name -> (function(dir), expected tampered tensors {name: change list}, expected health finding)
SA, SB = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"


def _bitflip(d):
    blob = bytearray(L.read_bytes(os.path.join(d, SA)))
    hl, hdr = L.read_header(os.path.join(d, SA))
    blob[8 + hl + hdr["layers.1.mlp.weight"]["data_offsets"][0] + 1234] ^= 0x04
    with open(os.path.join(d, SA), "wb") as f:
        f.write(blob)


def _rename(d):
    def fn(h):
        h["layers.4.attn.biasez"] = h.pop("layers.4.attn.biases")
    rewrite_header(os.path.join(d, SB), fn)


def _shape(d):
    def fn(h):
        h["layers.2.mlp.scales"]["shape"] = [32, 64]
    rewrite_header(os.path.join(d, SA), fn)


def _dtype(d):
    def fn(h):
        h["norm.weight"]["dtype"] = "F16"
    rewrite_header(os.path.join(d, SB), fn)


def _shard_swap(d):
    a, b = L.read_bytes(os.path.join(d, SA)), L.read_bytes(os.path.join(d, SB))
    with open(os.path.join(d, SA), "wb") as f:
        f.write(b)
    with open(os.path.join(d, SB), "wb") as f:
        f.write(a)


def _padding(d):
    blob = bytearray(L.read_bytes(os.path.join(d, SB)))
    hl = struct.unpack("<Q", blob[:8])[0]
    assert blob[8 + hl - 1:8 + hl] == b" "
    blob[8 + hl - 1] = 0x09  # trailing padding space -> tab: still valid JSON white space, tensors untouched
    with open(os.path.join(d, SB), "wb") as f:
        f.write(blob)


def _shard_tensors(d, shard):
    _, hdr = L.read_header(os.path.join(d, shard))
    return sorted(n for n in hdr if n != "__metadata__")


MANIPULATIONS = {
    "data_bitflip": (_bitflip, lambda d: {"layers.1.mlp.weight": ["content"]}, None),
    "nan_injection": (lambda d: patch_bytes(os.path.join(d, SA), "layers.0.mlp.scales", 200, struct.pack("<H", 0x7FC1)),
                      lambda d: {"layers.0.mlp.scales": ["content"]}, ("layers.0.mlp.scales", "nan")),
    "inf_injection": (lambda d: patch_bytes(os.path.join(d, SB), "layers.3.attn.biases", 64, struct.pack("<H", 0xFF80)),
                      lambda d: {"layers.3.attn.biases": ["content"]}, ("layers.3.attn.biases", "inf")),
    "tensor_rename": (_rename, lambda d: {"layers.4.attn.biases": ["removed"], "layers.4.attn.biasez": ["added"]}, None),
    "shape_change": (_shape, lambda d: {"layers.2.mlp.scales": ["shape"]}, None),
    "dtype_change": (_dtype, lambda d: {"norm.weight": ["dtype"]}, None),
    "shard_swap": (_shard_swap, lambda d: {n: ["moved"] for n in _shard_tensors(d, SA) + _shard_tensors(d, SB)}, None),
    "header_padding_flip": (_padding, lambda d: {}, None),
}


class MerkleReference(unittest.TestCase):
    """--merkle equals the independent Python tree for every flavour, thread count, read buffer and stripe size."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        L.make_synth_dir(cls.tmp.name)
        base = run(BIN["fast"], cls.tmp.name, ["--merkle-leaves", "--threads", "1"])["doc"]
        cls.root, cls.ents = ref_tree_from_receipt(base)
        cls.base = base

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_root_count_and_leaves_equal_the_reference(self):
        self.assertEqual(self.base["merkle_scheme"], "mr-leaf-v1")
        self.assertEqual(self.base["merkle_root_sha256"], self.root)
        self.assertEqual(self.base["merkle_leaf_count"], len(self.ents))
        got = [(e["shard"], e["tensor"], e["leaf"]) for e in self.base["merkle_leaves"]]
        self.assertEqual(got, [(s, t, lf.hex()) for s, t, lf in self.ents])

    def test_threads_flavours_chunks_and_stripes_never_change_the_receipt(self):
        want = dict(self.base)
        want.pop("merkle_leaves")
        configs = []
        for t in THREADS:
            configs += [("fast", ["--threads", str(t)]), ("fast", ["--threads", str(t), "--no-neon"]),
                        ("portable", ["--threads", str(t)]),
                        ("fast", ["--threads", str(t), "--chunk-kib", "4", "--stripe-kib", "8"])]
        configs += [("fast", ["--stripe-kib", "0"]), ("fast", ["--chunk-kib", "7"]), ("asan", ["--threads", "4", "--stripe-kib", "4"])]
        for flavour, extra in configs:
            with self.subTest(flavour=flavour, extra=extra):
                doc = run(BIN[flavour], self.tmp.name, ["--merkle"] + extra)["doc"]
                self.assertEqual(doc, want)

    def test_merkle_flag_changes_no_version_1_0_field(self):
        plain = run(BIN["fast"], self.tmp.name)["doc"]
        merk = dict(self.base)
        for k in ("merkle_scheme", "merkle_root_sha256", "merkle_leaf_count", "merkle_leaves"):
            merk.pop(k)
        self.assertEqual(plain, merk)
        ref = L.ref_model(self.tmp.name)
        self.assertEqual(plain["model_receipt_sha256"], ref["model_receipt_sha256"])


class MerkleEdges(unittest.TestCase):
    def test_0_1_2_3_17_tensors_roots_and_every_proof(self):
        for n in (0, 1, 2, 3, 17):
            with self.subTest(tensors=n), tempfile.TemporaryDirectory() as d:
                n_tensor_shard(os.path.join(d, "m.safetensors"), n)
                docs = [run(BIN[f], d, ["--merkle", "--threads", str(t)])["doc"] for f in ("fast", "portable", "asan") for t in (1, 4)]
                for doc in docs[1:]:
                    self.assertEqual(doc, docs[0])
                doc = docs[0]
                root, ents = ref_tree_from_receipt(doc)
                self.assertEqual(doc["merkle_leaf_count"], n)
                self.assertEqual(doc["merkle_root_sha256"], root)
                if n == 0:
                    self.assertEqual(root, hashlib.sha256(b"mr-empty-v1").hexdigest())
                if n == 1:
                    self.assertEqual(root, ents[0][2].hex())
                rp = os.path.join(d, "r.json")
                with open(rp, "w", encoding="utf-8") as f:
                    json.dump(doc, f)
                for i, (_, name, leaf) in enumerate(ents):
                    for b in (BIN["fast"], BIN["asan"]):
                        rc, pf = cli(b, "proof", rp, name)
                        self.assertEqual(rc, 0)
                        self.assertEqual((pf["leaf_index"], pf["leaf_count"], pf["leaf_sha256"]), (i, n, leaf.hex()))
                        sib = [bytes.fromhex(s) for s in pf["siblings"]]
                        self.assertTrue(ref_verify(leaf, i, n, sib, bytes.fromhex(root)))
                        pp = os.path.join(d, "p.json")
                        with open(pp, "w", encoding="utf-8") as f:
                            json.dump(pf, f)
                        rc, v = cli(b, "verify-proof", "--root", root, "--leaf-count", str(n), pp)
                        self.assertEqual((rc, v["valid"]), (0, True))
                        if sib:  # one flipped bit in a sibling must fail, in C and in the reference
                            bad = dict(pf)
                            bad["siblings"] = list(pf["siblings"])
                            bad["siblings"][0] = ("%064x" % (int(bad["siblings"][0], 16) ^ 1))
                            with open(pp, "w", encoding="utf-8") as f:
                                json.dump(bad, f)
                            self.assertEqual(cli(b, "verify-proof", "--root", root, pp)[0], 3)
                            self.assertFalse(ref_verify(leaf, i, n, [bytes.fromhex(s) for s in bad["siblings"]], bytes.fromhex(root)))
                        if n > 1:  # the right proof under a wrong index must fail
                            moved = dict(pf)
                            moved["leaf_index"] = (i + 1) % n
                            with open(pp, "w", encoding="utf-8") as f:
                                json.dump(moved, f)
                            self.assertEqual(cli(b, "verify-proof", "--root", root, pp)[0], 3)


class AllBf16Patterns(unittest.TestCase):
    """Every one of the 65,536 BF16 (and F16) bit patterns: NEON = scalar = portable = Python reference."""

    def test_all_patterns_neon_scalar_portable_reference(self):
        rng = random.Random(5)
        allp = struct.pack("<65536H", *range(65536))
        shuffled = list(range(65536))
        rng.shuffle(shuffled)
        mixed = struct.pack("<65536H", *shuffled)
        zeros = struct.pack("<4099H", *([0] * 2000 + [0x8000] + [0] * 1500 + [0x3F80] + [0] * 597))
        tens = [("all.bf16", "BF16", [256, 256], allp), ("all.f16", "F16", [65536], allp),
                ("shuffled.bf16", "BF16", [65536], mixed), ("odd.bf16", "BF16", [4099], zeros),
                ("tail.bf16", "BF16", [7], allp[2 * 0x7F7C:2 * 0x7F83])]
        with tempfile.TemporaryDirectory() as d:
            L.write_safetensors(os.path.join(d, "p.safetensors"), tens, pad=1)
            ref = L.ref_model(d)
            want = None
            for flavour, extra in (("fast", []), ("fast", ["--no-neon"]), ("portable", []), ("fast", ["--stripe-kib", "4", "--threads", "8"]),
                                   ("fast", ["--stripe-kib", "4", "--chunk-kib", "4", "--threads", "16", "--no-neon"]), ("asan", ["--stripe-kib", "4"])):
                with self.subTest(flavour=flavour, extra=extra):
                    r = run(BIN[flavour], d, ["--merkle"] + extra)
                    self.assertEqual(r["rc"], 5)  # NaN / Inf present: health FAIL
                    sh = r["doc"]["shards"][0]
                    self.assertEqual(L.compare_shard(sh, ref["shards"][0]), [])
                    st = {t["name"]: t["stats"] for t in sh["tensors"]}["all.bf16"]
                    self.assertEqual((st["nan"], st["inf"], st["zero"], st["subnormal"]), (254, 2, 2, 254))
                    if want is None:
                        want = r["doc"]
                    self.assertEqual(r["doc"], want)


class EightManipulations(unittest.TestCase):
    """8/8 manipulations are detected; `diff` names exactly the affected tensors and every Merkle proof it prints verifies."""

    def test_eight_of_eight_localised_with_valid_proofs(self):
        self.assertEqual(len(MANIPULATIONS), 8)
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "base")
            two_shard_model(base)
            ra = os.path.join(d, "a.json")
            ba = run(BIN["fast"], base, ["--merkle"])
            self.assertEqual((ba["rc"], ba["doc"]["status"], ba["doc"]["merkle_leaf_count"]), (0, "OK", 17))
            with open(ra, "w", encoding="utf-8") as f:
                json.dump(ba["doc"], f)
            ctl = os.path.join(d, "control")  # positive control: an unchanged copy is identical
            copy_dir(base, ctl)
            rc_ = os.path.join(d, "c.json")
            with open(rc_, "w", encoding="utf-8") as f:
                json.dump(run(BIN["fast"], ctl, ["--merkle"])["doc"], f)
            self.assertEqual(cli(BIN["fast"], "diff", ra, rc_)[0], 0)
            for kind, (fn, expected, health) in MANIPULATIONS.items():
                with self.subTest(kind=kind):
                    md = os.path.join(d, kind)
                    copy_dir(base, md)
                    fn(md)
                    want = expected(base)
                    res = run(BIN["fast"], md, ["--merkle", "--threads", "4"])
                    self.assertIsNotNone(res["doc"]["model_receipt_sha256"])
                    self.assertNotEqual(res["doc"]["model_receipt_sha256"], ba["doc"]["model_receipt_sha256"])
                    root_b, _ = ref_tree_from_receipt(res["doc"])
                    self.assertEqual(res["doc"]["merkle_root_sha256"], root_b)
                    if health:
                        self.assertEqual(res["rc"], 5)
                        self.assertIn(health, [(f["tensor"], f["what"]) for f in res["doc"]["findings"]])
                    rb = os.path.join(d, kind + ".json")
                    with open(rb, "w", encoding="utf-8") as f:
                        json.dump(res["doc"], f)
                    for b in (BIN["fast"], BIN["asan"]):
                        rc, doc = cli(b, "diff", "--limit", "0", ra, rb)
                        self.assertEqual(rc, 3)
                        got = {t["name"]: t["change"] for t in doc["tampered_tensors"]}
                        self.assertEqual(got, want)
                        self.assertEqual(doc["merkle"]["roots_equal"], not want)
                        self.assertEqual(doc["summary"]["merkle_proofs_failed"], 0)
                        for t in doc["tampered_tensors"]:
                            self.assertTrue(t["verify_merkle_proof"])
                            for side, rdoc in (("a", ba["doc"]), ("b", res["doc"])):
                                pf = t["merkle_proof"][side]
                                if pf is None:
                                    continue
                                self.assertEqual(pf["merkle_root_sha256"], rdoc["merkle_root_sha256"])
                                leaf = bytes.fromhex(pf["leaf_sha256"])
                                self.assertEqual(leaf, ref_leaf(pf["shard"], pf["tensor"], pf["dtype"], pf["shape"], pf["tensor_sha256"]))
                                self.assertTrue(ref_verify(leaf, pf["leaf_index"], pf["leaf_count"], [bytes.fromhex(s) for s in pf["siblings"]],
                                                           bytes.fromhex(rdoc["merkle_root_sha256"])))
                                pp = os.path.join(d, "proof.json")
                                with open(pp, "w", encoding="utf-8") as f:
                                    json.dump(pf, f)
                                rc, v = cli(b, "verify-proof", "--root", rdoc["merkle_root_sha256"], "--leaf-count", str(rdoc["merkle_leaf_count"]), pp)
                                self.assertEqual((rc, v["valid"]), (0, True))
                    if kind == "header_padding_flip":  # no tensor changed: the shard header is named instead, the tree is unchanged
                        rc, doc = cli(BIN["fast"], "diff", ra, rb)
                        self.assertEqual([s["file"] for s in doc["shards_changed"]], [SB])
                        self.assertIn("header_sha256", [f["field"] for f in doc["shards_changed"][0]["fields"]])
                        self.assertEqual(res["doc"]["merkle_root_sha256"], ba["doc"]["merkle_root_sha256"])


class ThreadArguments(unittest.TestCase):
    def test_bad_thread_counts_are_usage_errors(self):
        with tempfile.TemporaryDirectory() as d:
            n_tensor_shard(os.path.join(d, "m.safetensors"), 3)
            for bad in ("0", "65", "-1", "x", ""):
                self.assertEqual(subprocess.run([BIN["fast"], "--threads", bad, d], capture_output=True).returncode, 1, bad)
            self.assertEqual(subprocess.run([BIN["fast"], "--threads", "64", d], capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
