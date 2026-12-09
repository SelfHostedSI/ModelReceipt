"""ModelReceipt 1.2 tests: companion files (--include-configs), the bundle Merkle tree and the unsupported-format guard.

Run: python3 -B -W error -m unittest discover -s tests -v   (from the repository root)

Covered here, against an independent Python reference written from the header text of src/modelreceipt.h:
  * --include-configs hashes the standard companion files that are present (sorted by name) and adds config_files plus
    bundle_merkle_root_sha256 / bundle_merkle_leaf_count; every other field of the receipt stays exactly as without the flag
  * the bundle tree is byte-identical for 1/2/4/8/16 threads, odd read buffers, --no-neon, the portable and the asan build
  * 10/10 manipulations: the 8 tensor manipulations of test_merkle_threads plus a 1-byte flip in chat_template.jinja and a
    1-byte injection into tokenizer_config.json (shards untouched); diff exits 3 and names the file with a verified proof
  * fail-closed: symbolic links, directories and FIFOs under a companion-file name; 4/4 GGUF / pickle / ZIP rejections
"""
import hashlib
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mr_ref as L  # noqa: E402
import test_merkle_threads as M  # noqa: E402

STRICT = ["clang", "-std=c99", "-Wall", "-Wextra", "-Werror"]
FILES = [os.path.join(os.path.dirname(HERE), "src", n) for n in ("modelreceipt.c", "modelreceipt_main.c")]
SAN = ["-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
SALT = "00112233445566778899aabbccddeeff"
_TMP = None
BIN = {}

CONFIG_NAMES = sorted(["added_tokens.json", "chat_template.jinja", "config.json", "generation_config.json", "merges.txt",
                       "model.safetensors.index.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
                       "vocab.json"], key=lambda s: s.encode())
NEW_KEYS = ("config_files", "unsupported_files", "bundle_merkle_scheme", "bundle_merkle_root_sha256", "bundle_merkle_leaf_count")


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
    M.BIN.update(BIN)


def tearDownModule():
    _TMP.cleanup()


# ------------------------------------------------------------------ independent reference
def ref_config_leaf(name, digest_hex):
    return hashlib.sha256(b"mr-config-v1\0" + name.encode() + b"\0" + bytes.fromhex(digest_hex)).digest()


def ref_configs(dirpath):
    """[(name, bytes, sha256 hex)] of the standard companion files that are regular files in dirpath."""
    out = []
    for n in CONFIG_NAMES:
        p = os.path.join(dirpath, n)
        if os.path.isfile(p) and not os.path.islink(p):
            with open(p, "rb") as f:
                data = f.read()
            out.append((n, len(data), hashlib.sha256(data).hexdigest()))
    return out


def ref_bundle(doc, configs):
    """(root hex, leaf count) of the bundle tree: tensor leaves in (shard, name) order, then config leaves by name."""
    _, ents = M.ref_tree_from_receipt(doc)
    leaves = [e[2] for e in ents] + [ref_config_leaf(n, h) for n, _, h in configs]
    return M.ref_root(leaves).hex(), len(leaves)


def write(path, data):
    with open(path, "wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode("utf-8"))


def bundle_model(d):
    """two_shard_model plus every standard companion file and one unrelated file (README.md) that must be ignored."""
    M.two_shard_model(d)
    write(os.path.join(d, "config.json"), json.dumps({"model_type": "demo", "hidden_size": 64, "num_hidden_layers": 5}))
    write(os.path.join(d, "generation_config.json"), json.dumps({"temperature": 0.6, "top_p": 0.95}))
    write(os.path.join(d, "tokenizer_config.json"), json.dumps({"add_bos_token": False, "model_max_length": 4096}))
    write(os.path.join(d, "tokenizer.json"), json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}}))
    write(os.path.join(d, "chat_template.jinja"), "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}")
    write(os.path.join(d, "special_tokens_map.json"), json.dumps({"eos_token": "<|end|>"}))
    write(os.path.join(d, "added_tokens.json"), json.dumps({"<|end|>": 2}))
    write(os.path.join(d, "vocab.json"), json.dumps({"a": 0, "b": 1, "<|end|>": 2}))
    write(os.path.join(d, "merges.txt"), "#version: 0.2\na b\n")
    wm = {n: s for s in (M.SA, M.SB) for n in M._shard_tensors(d, s)}
    write(os.path.join(d, "model.safetensors.index.json"), json.dumps({"metadata": {}, "weight_map": wm}))
    write(os.path.join(d, "README.md"), "not a companion file\n")


def run(binary, target, extra=()):
    return M.run(binary, target, extra)


def save(doc, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f)
    return path


def strip_new(doc):
    return {k: v for k, v in doc.items() if k not in NEW_KEYS}


def flip_byte(path, offset, mask=0x01):
    blob = bytearray(L.read_bytes(path))
    blob[offset] ^= mask
    write(path, bytes(blob))


def inject_byte(path, offset, byte):
    blob = L.read_bytes(path)
    write(path, blob[:offset] + byte + blob[offset:])


# ------------------------------------------------------------------ tests
class BundleReceipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = os.path.join(cls.tmp.name, "m")
        bundle_model(cls.d)
        cls.plain = run(BIN["fast"], cls.d, ["--merkle"])
        cls.full = run(BIN["fast"], cls.d, ["--merkle", "--include-configs"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_configs_and_bundle_root_equal_the_reference(self):
        doc = self.full["doc"]
        self.assertEqual((self.full["rc"], doc["status"], doc["index_check"]["ok"]), (0, "OK", True))
        self.assertNotIn("unsupported_format", self.full["stderr"])
        want = ref_configs(self.d)
        self.assertEqual(len(want), 10)
        self.assertEqual([(c["name"], c["bytes"], c["sha256"]) for c in doc["config_files"]], want)
        self.assertEqual(doc["unsupported_files"], [])
        root, count = ref_bundle(doc, want)
        self.assertEqual((doc["bundle_merkle_root_sha256"], doc["bundle_merkle_leaf_count"]), (root, count))
        self.assertEqual(count, 17 + 10)
        self.assertEqual(doc["bundle_merkle_scheme"], "mr-leaf-v1+mr-config-v1")

    def test_the_flag_changes_no_other_field(self):
        self.assertEqual(strip_new(self.full["doc"]), self.plain["doc"])
        for k in NEW_KEYS:
            self.assertNotIn(k, self.plain["doc"])
        bare = run(BIN["fast"], self.d)["doc"]
        cfg_only = run(BIN["fast"], self.d, ["--include-configs"])["doc"]
        self.assertNotIn("bundle_merkle_root_sha256", cfg_only)
        self.assertEqual(strip_new(cfg_only), bare)
        self.assertEqual(bare["model_receipt_sha256"], L.ref_model(self.d)["model_receipt_sha256"])

    def test_only_present_files_and_an_empty_bundle_equals_the_tensor_tree(self):
        with tempfile.TemporaryDirectory() as t:
            M.two_shard_model(t)
            doc = run(BIN["fast"], t, ["--merkle", "--include-configs"])["doc"]
            self.assertEqual(doc["config_files"], [])
            self.assertEqual(doc["bundle_merkle_root_sha256"], doc["merkle_root_sha256"])
            write(os.path.join(t, "chat_template.jinja"), "")   # an empty file is a companion file too
            doc = run(BIN["fast"], t, ["--merkle", "--include-configs"])["doc"]
            self.assertEqual([(c["name"], c["bytes"]) for c in doc["config_files"]], [("chat_template.jinja", 0)])
            self.assertEqual(doc["config_files"][0]["sha256"], hashlib.sha256(b"").hexdigest())
            self.assertEqual(doc["bundle_merkle_root_sha256"], ref_bundle(doc, ref_configs(t))[0])

    def test_threads_buffers_neon_portable_asan_parity(self):
        base = json.dumps(self.full["doc"], sort_keys=True)
        runs = [(b, ["--threads", str(k)]) for b in ("fast", "portable") for k in M.THREADS]
        runs += [("fast", ["--no-neon", "--threads", "3"]), ("fast", ["--chunk-kib", "4", "--threads", "16"]),
                 ("portable", ["--chunk-kib", "5"]), ("asan", ["--threads", "4"])]
        for b, extra in runs:
            with self.subTest(binary=b, extra=extra):
                r = run(BIN[b], self.d, ["--merkle", "--include-configs"] + extra)
                self.assertEqual(json.dumps(r["doc"], sort_keys=True), base)

    def test_salted_config_commitments(self):
        r = run(BIN["fast"], self.d, ["--merkle", "--include-configs", "--salt", SALT])
        doc = r["doc"]
        salt = bytes.fromhex(SALT)
        self.assertIn("config_sha256", doc["salt_scope"])
        raw = ref_configs(self.d)
        for c, (n, size, h) in zip(doc["config_files"], raw):
            self.assertEqual((c["name"], c["bytes"]), (n, size))
            self.assertEqual(c["sha256"], L.commit(b"C", salt, bytes.fromhex(h)).hex())
            self.assertNotIn(h, json.dumps(doc))
        salted = [(c["name"], c["bytes"], c["sha256"]) for c in doc["config_files"]]
        self.assertEqual(doc["bundle_merkle_root_sha256"], ref_bundle(doc, salted)[0])
        plain_salt = run(BIN["fast"], self.d, ["--merkle", "--salt", SALT])["doc"]
        self.assertEqual(plain_salt["salt_scope"], ["tensor_sha256", "header_sha256", "file_sha256"])
        self.assertEqual(strip_new(doc)["model_receipt_sha256"], plain_salt["model_receipt_sha256"])

    def test_single_file_with_include_configs_is_a_usage_error(self):
        shard = os.path.join(self.d, M.SA)
        self.assertEqual(subprocess.run([BIN["fast"], "--include-configs", shard], capture_output=True).returncode, 1)


class FailClosed(unittest.TestCase):
    def check_fail(self, d, name, error):
        for b in ("fast", "asan"):
            r = run(BIN[b], d, ["--merkle", "--include-configs"])
            doc = r["doc"]
            self.assertEqual((r["rc"], doc["status"]), (2, "FAIL"))
            self.assertIsNone(doc["model_receipt_sha256"])
            self.assertIsNone(doc["bundle_merkle_root_sha256"])
            bad = [c for c in doc["config_files"] if "error" in c]
            self.assertEqual([(c["name"], c["error"]) for c in bad], [(name, error)])
            self.assertIn(name, r["stderr"])
            plain = run(BIN[b], d, ["--merkle"])  # without the flag the shards alone are checked, as in version 1.1
            self.assertEqual(plain["rc"], 0)

    def test_symlink_to_a_file_is_never_followed(self):
        with tempfile.TemporaryDirectory() as t:
            d = os.path.join(t, "m")
            bundle_model(d)
            other = os.path.join(t, "evil.jinja")
            write(other, "{{ system_override }}")
            os.unlink(os.path.join(d, "chat_template.jinja"))
            os.symlink(other, os.path.join(d, "chat_template.jinja"))
            self.check_fail(d, "chat_template.jinja", "SYMLINK")

    def test_dangling_symlink_directory_and_fifo(self):
        for kind in ("dangling", "dir", "fifo"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as t:
                d = os.path.join(t, "m")
                bundle_model(d)
                p = os.path.join(d, "tokenizer_config.json")
                os.unlink(p)
                if kind == "dangling":
                    os.symlink(os.path.join(t, "missing.json"), p)
                    self.check_fail(d, "tokenizer_config.json", "SYMLINK")
                elif kind == "dir":
                    os.mkdir(p)
                    self.check_fail(d, "tokenizer_config.json", "IO")
                else:
                    os.mkfifo(p)
                    self.check_fail(d, "tokenizer_config.json", "IO")

    def test_fifo_as_index_or_shard_fails_without_blocking(self):
        # regression: open() on a FIFO blocks until a writer appears; the index cross-check and the shard reader
        # used a blocking open and hung forever (fuzz case c117)
        for b in ("fast", "asan"):
            with self.subTest(binary=b), tempfile.TemporaryDirectory() as t:
                d = os.path.join(t, "m")
                bundle_model(d)
                ip = os.path.join(d, "model.safetensors.index.json")
                os.unlink(ip)
                os.mkfifo(ip)
                r = L.run_c(BIN[b], d, ["--merkle"], timeout=60)
                self.assertEqual((r["rc"], r["doc"]["status"]), (0, "WARN"))
                self.assertEqual(r["doc"]["index_check"]["error"], "unreadable or invalid index json")
                r = L.run_c(BIN[b], d, ["--merkle", "--include-configs", "--threads", "16", "--chunk-kib", "4", "--salt", SALT], timeout=60)
                self.assertEqual((r["rc"], r["doc"]["status"]), (2, "FAIL"))
                self.assertIsNone(r["doc"]["bundle_merkle_root_sha256"])
                self.assertEqual([(c["name"], c["error"]) for c in r["doc"]["config_files"] if "error" in c],
                                 [("model.safetensors.index.json", "IO")])
                os.mkfifo(os.path.join(d, "zz.safetensors"))
                r = L.run_c(BIN[b], d, ["--merkle"], timeout=60)
                self.assertEqual((r["rc"], r["doc"]["status"]), (2, "FAIL"))
                self.assertEqual([s["file"] for s in r["doc"]["shards"] if s.get("error") == "IO"], ["zz.safetensors"])

    def test_unsupported_weight_file_next_to_the_shards(self):
        with tempfile.TemporaryDirectory() as t:
            d = os.path.join(t, "m")
            bundle_model(d)
            write(os.path.join(d, "pytorch_model.bin"), pickle.dumps({"w": [1, 2, 3]}, protocol=2))
            write(os.path.join(d, "notes.bin"), b"plain bytes, no pickle")   # not a pickle / GGUF / ZIP magic: ignored
            r = run(BIN["fast"], d, ["--merkle", "--include-configs"])
            self.assertEqual((r["rc"], r["doc"]["status"]), (2, "FAIL"))
            self.assertEqual(r["doc"]["unsupported_files"],
                             [{"name": "pytorch_model.bin", "error": "FORMAT", "message": "unsupported_format: pickle is not safetensors"}])
            self.assertIn("unsupported_format: pickle is not safetensors", r["stderr"])
            self.assertEqual(run(BIN["fast"], d, ["--merkle"])["rc"], 0)   # version 1.1 behaviour without the flag


def gguf_blob():
    return b"GGUF" + struct.pack("<IQQ", 3, 0, 0)


def torch_zip_blob():
    import io
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w") as z:
        z.writestr("archive/data.pkl", pickle.dumps({"w": 1}, protocol=2))
        z.writestr("archive/version", "3\n")
    return bio.getvalue()


FORMATS = {   # file name -> (bytes, label)
    "model.gguf": (gguf_blob(), "gguf"),
    "legacy.pt": (pickle.dumps({"magic": 0x1950A86A20F9469CFC6C}, protocol=2), "pickle"),
    "model.pkl": (pickle.dumps(list(range(50)), protocol=5), "pickle"),
    "pytorch_model.pth": (torch_zip_blob(), "pytorch-zip"),
}


class UnsupportedFormats(unittest.TestCase):
    def test_four_of_four_rejected_with_a_clear_diagnosis(self):
        self.assertEqual(len(FORMATS), 4)
        with tempfile.TemporaryDirectory() as t:
            for name, (blob, label) in FORMATS.items():
                p = os.path.join(t, name)
                write(p, blob)
                for b in ("fast", "portable", "asan"):
                    with self.subTest(file=name, binary=b):
                        r = run(BIN[b], p, ["--merkle"])
                        self.assertEqual(r["rc"], 2)
                        self.assertEqual(r["doc"]["status"], "FAIL")
                        self.assertIsNone(r["doc"]["model_receipt_sha256"])
                        sh = r["doc"]["shards"][0]
                        self.assertEqual((sh["error"], sh["message"]), ("FORMAT", "unsupported_format: %s is not safetensors" % label))
                        self.assertIn("unsupported_format: %s is not safetensors" % label, r["stderr"])

    def test_disguised_shard_and_short_files(self):
        with tempfile.TemporaryDirectory() as t:
            d = os.path.join(t, "m")
            M.two_shard_model(d)
            write(os.path.join(d, M.SB), gguf_blob())   # a GGUF file renamed to .safetensors
            r = run(BIN["fast"], d)
            self.assertEqual(r["rc"], 2)
            self.assertEqual([s.get("error") for s in r["doc"]["shards"]], [None, "FORMAT"])
            for blob, label in ((b"GGUF", "gguf"), (b"\x80\x04", "pickle"), (b"PK\x03\x04", "zip")):
                p = os.path.join(t, "short.safetensors")
                write(p, blob)
                r = run(BIN["fast"], p)
                self.assertEqual((r["rc"], r["doc"]["shards"][0]["error"]), (2, "FORMAT"), label)
                self.assertIn(label, r["doc"]["shards"][0]["message"])

    def test_no_false_alarm_on_a_safetensors_header_length_of_0x0280(self):
        # 640-byte header: the length prefix starts 80 02, like a pickle; a valid safetensors file must still pass
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "m.safetensors")
            hdr = json.dumps({"t": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}).encode()
            hdr += b" " * (0x280 - len(hdr))
            write(p, struct.pack("<Q", len(hdr)) + hdr + b"\x01\x02\x03\x04")
            self.assertEqual(L.read_bytes(p)[:2], b"\x80\x02")
            r = run(BIN["fast"], p)
            self.assertEqual((r["rc"], r["doc"]["status"]), (0, "OK"))
            self.assertEqual(r["doc"]["model_receipt_sha256"], L.ref_model(t)["model_receipt_sha256"])


class TenManipulations(unittest.TestCase):
    """8 tensor + 2 companion-file manipulations: all detected, localised, every printed proof verifies."""

    def test_ten_of_ten_localised_with_valid_proofs(self):
        cfg = {
            "chat_template_byte_flip": (lambda d: flip_byte(os.path.join(d, "chat_template.jinja"), 7, 0x20), "chat_template.jinja"),
            "tokenizer_config_byte_injection": (lambda d: inject_byte(os.path.join(d, "tokenizer_config.json"), 1, b" "),
                                                "tokenizer_config.json"),
        }
        self.assertEqual(len(M.MANIPULATIONS) + len(cfg), 10)
        detected = 0
        with tempfile.TemporaryDirectory() as t:
            base = os.path.join(t, "base")
            bundle_model(base)
            ba = run(BIN["fast"], base, ["--merkle", "--include-configs"])["doc"]
            ra = save(ba, os.path.join(t, "a.json"))
            ctl = os.path.join(t, "ctl")
            M.copy_dir(base, ctl)
            rc_ = save(run(BIN["fast"], ctl, ["--merkle", "--include-configs"])["doc"], os.path.join(t, "c.json"))
            rc, doc = M.cli(BIN["fast"], "diff", ra, rc_)
            self.assertEqual((rc, doc["identical"], doc["modelreceipt_diff"]), (0, True, "1.2"))
            cases = {k: (v[0], None) for k, v in M.MANIPULATIONS.items()}
            cases.update(cfg)
            for kind, (fn, cfg_name) in cases.items():
                with self.subTest(kind=kind):
                    md = os.path.join(t, kind)
                    M.copy_dir(base, md)
                    fn(md)
                    res = run(BIN["fast"], md, ["--merkle", "--include-configs", "--threads", "4"])["doc"]
                    self.assertEqual(res["bundle_merkle_root_sha256"], ref_bundle(res, ref_configs(md))[0])
                    rb = save(res, os.path.join(t, kind + ".json"))
                    for b in ("fast", "asan"):
                        rc, doc = M.cli(BIN[b], "diff", "--limit", "0", ra, rb)
                        self.assertEqual(rc, 3)
                        tc = {c["name"]: c for c in doc["tampered_configs"]}
                        if cfg_name is None:
                            self.assertEqual(tc, {})
                            continue
                        # shards untouched: same model hash, same tensor root; only the bundle root and the file move
                        self.assertEqual(res["model_receipt_sha256"], ba["model_receipt_sha256"])
                        self.assertEqual(res["merkle_root_sha256"], ba["merkle_root_sha256"])
                        self.assertNotEqual(res["bundle_merkle_root_sha256"], ba["bundle_merkle_root_sha256"])
                        self.assertEqual(doc["tampered_tensors"], [])
                        self.assertEqual(list(tc), [cfg_name])
                        entry = tc[cfg_name]
                        self.assertIn("content", entry["change"])
                        self.assertTrue(entry["verify_merkle_proof"])
                        s = doc["summary"]
                        self.assertEqual((s["configs_changed"], s["tampered_configs"], s["config_proofs_verified"], s["config_proofs_failed"]),
                                         (1, 1, 2, 0))
                        self.assertEqual([m["field"] for m in doc["metadata_changes"]], ["bundle_merkle_root_sha256"])
                        for side, rdoc in (("a", ba), ("b", res)):
                            pf = entry["merkle_proof"][side]
                            leaf = bytes.fromhex(pf["leaf_sha256"])
                            self.assertEqual(leaf, ref_config_leaf(pf["config"], pf["config_sha256"]))
                            self.assertTrue(M.ref_verify(leaf, pf["leaf_index"], pf["leaf_count"], [bytes.fromhex(x) for x in pf["siblings"]],
                                                         bytes.fromhex(rdoc["bundle_merkle_root_sha256"])))
                    detected += 1 if rc == 3 else 0
                    if cfg_name:
                        self.check_proof_cli(t, ra, rb, ba, res, cfg_name)
            self.assertEqual(detected, 10)

    def check_proof_cli(self, t, ra, rb, ba, res, name):
        for b in ("fast", "portable", "asan"):
            pa = os.path.join(t, "pa.json")
            p = subprocess.run([BIN[b], "proof", ra, "config:" + name], capture_output=True)
            self.assertEqual(p.returncode, 0)
            write(pa, p.stdout)
            rc, v = M.cli(BIN[b], "verify-proof", "--root", ba["bundle_merkle_root_sha256"], "--leaf-count", str(ba["bundle_merkle_leaf_count"]), pa)
            self.assertEqual((rc, v["valid"], v["config"]), (0, True, name))
            rc, v = M.cli(BIN[b], "verify-proof", "--root", res["bundle_merkle_root_sha256"], pa)
            self.assertEqual((rc, v["valid"]), (3, False))   # the old proof does not fit the tampered bundle
            pb = os.path.join(t, "pb.json")
            p = subprocess.run([BIN[b], "proof", rb, "config:" + name], capture_output=True)
            self.assertEqual(p.returncode, 0)
            write(pb, p.stdout)
            rc, v = M.cli(BIN[b], "verify-proof", "--root", ba["bundle_merkle_root_sha256"], pb)
            self.assertEqual((rc, v["valid"]), (3, False))   # the tampered file is not in the trusted bundle


class ProofAndDiffEdges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = os.path.join(cls.tmp.name, "m")
        bundle_model(cls.d)
        cls.doc = run(BIN["fast"], cls.d, ["--merkle", "--include-configs"])["doc"]
        cls.r = save(cls.doc, os.path.join(cls.tmp.name, "r.json"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def proof(self, name):
        p = subprocess.run([BIN["asan"], "proof", self.r, "config:" + name], capture_output=True)
        return p.returncode, json.loads(p.stdout)

    def test_every_config_proof_verifies_and_matches_the_reference(self):
        for i, c in enumerate(self.doc["config_files"]):
            rc, pf = self.proof(c["name"])
            self.assertEqual(rc, 0)
            self.assertEqual((pf["modelreceipt_proof"], pf["leaf_index"], pf["leaf_count"]), ("1.1", 17 + i, 27))
            self.assertEqual(pf["merkle_root_sha256"], self.doc["bundle_merkle_root_sha256"])
            self.assertTrue(M.ref_verify(bytes.fromhex(pf["leaf_sha256"]), pf["leaf_index"], pf["leaf_count"],
                                         [bytes.fromhex(x) for x in pf["siblings"]], bytes.fromhex(pf["merkle_root_sha256"])))

    def test_unknown_config_falls_back_to_tensor_names(self):
        rc, doc = self.proof("missing.json")
        self.assertEqual((rc, doc["error"]), (2, "tensor not found in the receipt"))

    def test_edited_receipt_contradicts_its_bundle_root(self):
        bad = json.loads(json.dumps(self.doc))
        bad["config_files"][1]["sha256"] = "0" * 64
        p = save(bad, os.path.join(self.tmp.name, "bad.json"))
        r = subprocess.run([BIN["asan"], "proof", p, "config:" + bad["config_files"][1]["name"]], capture_output=True)
        self.assertEqual(r.returncode, 3)
        rc, doc = M.cli(BIN["asan"], "diff", self.r, p)
        self.assertEqual(rc, 3)
        self.assertEqual(doc["bundle"]["b"]["published_root_matches"], False)

    def test_hostile_proof_documents(self):
        rc, pf = self.proof("config.json")
        cases = [
            ({"tensor": "x", "shard": "s", "tensor_sha256": "0" * 64}, 2),   # tensor and config fields together
            ({"config_sha256": "zz"}, 2),
            ({"config": ""}, 2),
            ({"config": "a\u0000b"}, 2),
            ({"config": "tokenizer.json"}, 3),   # renamed: leaf_sha256 no longer matches the config fields
            ({"leaf_index": pf["leaf_index"] ^ 1}, 3),
            ({"siblings": pf["siblings"][:-1]}, 3),
        ]
        for patch, want in cases:
            with self.subTest(patch=patch):
                doc = dict(pf)
                doc.update(patch)
                p = save(doc, os.path.join(self.tmp.name, "h.json"))
                rc, _ = M.cli(BIN["asan"], "verify-proof", p)
                self.assertEqual(rc, want)

    def test_diff_against_a_receipt_without_configs(self):
        old = save(strip_new(self.doc), os.path.join(self.tmp.name, "old.json"))
        rc, doc = M.cli(BIN["asan"], "diff", old, self.r)
        self.assertEqual(rc, 3)
        self.assertEqual(doc["summary"]["configs_added"], 10)
        self.assertTrue(all(c["change"] == ["added"] and c["verify_merkle_proof"] for c in doc["tampered_configs"]))
        rc, doc = M.cli(BIN["asan"], "diff", old, old)   # no config_files anywhere: the version 1.1 diff document
        self.assertEqual((rc, doc["modelreceipt_diff"]), (0, "1.1"))
        self.assertNotIn("tampered_configs", doc)
        self.assertNotIn("configs_added", doc["summary"])

    def test_removed_and_resized_configs(self):
        with tempfile.TemporaryDirectory() as t:
            d = os.path.join(t, "m")
            M.copy_dir(self.d, d)
            os.unlink(os.path.join(d, "merges.txt"))
            write(os.path.join(d, "vocab.json"), L.read_bytes(os.path.join(d, "vocab.json")) + b"\n")
            p = save(run(BIN["fast"], d, ["--merkle", "--include-configs"])["doc"], os.path.join(t, "b.json"))
            rc, doc = M.cli(BIN["asan"], "diff", self.r, p)
            self.assertEqual(rc, 3)
            got = {c["name"]: c["change"] for c in doc["tampered_configs"]}
            self.assertEqual(got, {"merges.txt": ["removed"], "vocab.json": ["bytes", "content"]})
            self.assertEqual(doc["summary"]["config_proofs_failed"], 0)


if __name__ == "__main__":
    unittest.main()
