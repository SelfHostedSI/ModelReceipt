"""ModelReceipt tests for --quant-audit and --quant-bits.
Run: python3 -B -W error -m unittest tests.test_quant_audit_c -v (from repository root).
"""
import json
import math
import os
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
BIN_ASAN = None
BIN_PORTABLE = None


def setUpModule():
    global _TMP, BIN, BIN_ASAN, BIN_PORTABLE
    _TMP = tempfile.TemporaryDirectory()
    BIN = os.path.join(_TMP.name, "mr_qa")
    BIN_ASAN = os.path.join(_TMP.name, "mr_qa_asan")
    BIN_PORTABLE = os.path.join(_TMP.name, "mr_qa_portable")
    san = ["-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    for out, extra in ((BIN, ["-O2"]), (BIN_ASAN, san), (BIN_PORTABLE, ["-O3", "-DMR_PORTABLE"])):
        r = subprocess.run(STRICT + extra + ["-o", out] + FILES + ["-lpthread"], capture_output=True, text=True)
        if r.returncode != 0 or r.stderr.strip():
            raise RuntimeError("compile %s: rc=%s %s" % (out, r.returncode, r.stderr))


def tearDownModule():
    _TMP.cleanup()


def pack_f32(vals):
    return b"".join(struct.pack("<f", float(v)) for v in vals)


def pack_f16(vals):
    return b"".join(struct.pack("<e", float(v)) for v in vals)


def f32_to_bf16_bits(v):
    raw = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    if math.isnan(v):
        return 0x7FC0
    # round to nearest even
    lsb = (raw >> 16) & 1
    rounded = raw + 0x7FFF + lsb
    return (rounded >> 16) & 0xFFFF


def pack_bf16(vals):
    return b"".join(struct.pack("<H", f32_to_bf16_bits(v)) for v in vals)


def pack_dtype(dtype, vals):
    if dtype == "F32":
        return pack_f32(vals)
    if dtype == "F16":
        return pack_f16(vals)
    if dtype == "BF16":
        return pack_bf16(vals)
    raise ValueError(dtype)


def write_shard(relpath, tensors):
    path = os.path.join(_TMP.name, relpath)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    L.write_safetensors(path, tensors)
    return path


def run_qa(path, *extra, expect_rc=(0, 5), check_all_flavours=True):
    bins = (BIN, BIN_ASAN, BIN_PORTABLE) if check_all_flavours else (BIN_ASAN,)
    outs = []
    for b in bins:
        p = subprocess.run([b, "--quant-audit", "--no-tensors", *extra, path], capture_output=True, timeout=120)
        if p.returncode not in expect_rc:
            raise AssertionError("%s rc=%d stderr=%s" % (b, p.returncode, p.stderr.decode("utf-8", "replace")))
        if p.stderr:
            raise AssertionError("%s unexpected stderr=%s" % (b, p.stderr.decode("utf-8", "replace")))
        outs.append(p.stdout)
    for o in outs[1:]:
        if o != outs[0]:
            raise AssertionError("flavour mismatch:\n%s\nvs\n%s" % (outs[0], o))
    doc = json.loads(outs[0].decode("utf-8"))
    return doc["quant_audit"], doc, outs[0]


def pair_map(qa_doc):
    return {p["prefix"]: p for p in qa_doc["pairs"]}


class ZeroAnchoredAndOffsets(unittest.TestCase):
    def test_bf16_f16_f32_zero_anchored_and_boundaries(self):
        for dt in ("BF16", "F16", "F32"):
            # bits=4 -> max_q=15; z in [0, 7, 15, 8] -> 2/4 boundary
            scales = [0.5, 0.25, 0.5, 0.25]
            zs = [0.0, 7.0, 15.0, 8.0]
            biases = [-s * z for s, z in zip(scales, zs)]
            path = write_shard(
                "za_%s.safetensors" % dt,
                [
                    ("layer.0.proj.scales", dt, [2, 2], pack_dtype(dt, scales)),
                    ("layer.0.proj.biases", dt, [2, 2], pack_dtype(dt, biases)),
                ],
            )
            qa, doc, _ = run_qa(path, expect_rc=(0,))
            self.assertEqual(doc["modelreceipt"], "1.4")
            self.assertEqual(qa["bits"], 4)
            self.assertEqual(qa["bits_source"], "default_assumed")
            self.assertEqual(qa["pair_count"], 1)
            self.assertEqual(qa["n_groups"], 4)
            self.assertAlmostEqual(qa["zero_anchor_frac"], 1.0, places=9)
            self.assertAlmostEqual(qa["boundary_z_frac"], 0.5, places=9)
            self.assertAlmostEqual(qa["neg_scale_frac"], 0.0, places=9)
            self.assertTrue(qa["neg_scale_informational_lossless_relabeling"])
            self.assertFalse(qa["leverage_warning"])
            p = pair_map(qa)["layer.0.proj"]
            self.assertEqual(p["status"], "ok")
            self.assertAlmostEqual(p["zero_anchor_frac"], 1.0, places=9)
            self.assertAlmostEqual(p["boundary_z_frac"], 0.5, places=9)

    def test_unsigned_half_step_offset(self):
        for dt in ("BF16", "F16", "F32"):
            scales = [0.5, 0.25, 0.5, 0.25]
            zs = [0.5, 7.5, 14.5, 3.5]
            biases = [-s * z for s, z in zip(scales, zs)]
            path = write_shard(
                "half_%s.safetensors" % dt,
                [
                    ("layer.0.proj.scales", dt, [4], pack_dtype(dt, scales)),
                    ("layer.0.proj.biases", dt, [4], pack_dtype(dt, biases)),
                ],
            )
            qa, _, _ = run_qa(path, expect_rc=(0,))
            self.assertEqual(qa["zero_anchor_frac"], 0.0)
            self.assertEqual(qa["boundary_z_frac"], 0.0)
            self.assertFalse(qa["leverage_warning"])

    def test_lossless_negative_scales_and_boundary_z(self):
        for dt in ("BF16", "F16", "F32"):
            # s < 0 with z = 15 (max_q for 4-bit), z = 0, and z = 7
            # b = -s * z -> when s = -0.25, z=15 => b = +3.75; z=0 => b = 0.0; z=7 => b = +1.75
            scales = [-0.25, -0.5, -0.25, -0.5]
            zs = [15.0, 0.0, 7.0, 15.0]
            biases = [-s * z for s, z in zip(scales, zs)]
            path = write_shard(
                "neg_%s.safetensors" % dt,
                [
                    ("layer.0.mlp.scales", dt, [2, 2], pack_dtype(dt, scales)),
                    ("layer.0.mlp.biases", dt, [2, 2], pack_dtype(dt, biases)),
                ],
            )
            qa, _, _ = run_qa(path, expect_rc=(0,))
            self.assertAlmostEqual(qa["neg_scale_frac"], 1.0, places=9)
            self.assertTrue(qa["neg_scale_informational_lossless_relabeling"])
            self.assertAlmostEqual(qa["zero_anchor_frac"], 1.0, places=9)
            self.assertAlmostEqual(qa["boundary_z_frac"], 0.75, places=9)
            self.assertFalse(qa["leverage_warning"])
            self.assertAlmostEqual(qa["max_abs_scale"], 0.5, places=6)


class LeverageAndNonFinite(unittest.TestCase):
    def test_leverage_blowup_2144_among_2000_groups(self):
        for dt in ("BF16", "F16", "F32"):
            scales = [0.01] * 2000
            scales[1337] = 2144.0
            biases = [0.0] * 2000
            tname = "model.layers.0.self_attn.k_proj.scales"
            bname = "model.layers.0.self_attn.k_proj.biases"
            path = write_shard(
                "lev_%s.safetensors" % dt,
                [(tname, dt, [2000], pack_dtype(dt, scales)), (bname, dt, [2000], pack_dtype(dt, biases))],
            )
            qa, _, _ = run_qa(path, expect_rc=(0,))
            self.assertEqual(qa["n_groups"], 2000)
            self.assertAlmostEqual(qa["max_abs_scale"], 2144.0, places=2)
            self.assertEqual(qa["max_abs_scale_tensor"], tname)
            self.assertEqual(qa["max_abs_scale_index"], 1337)
            self.assertLess(qa["p999_abs_scale"], 0.02)
            self.assertGreater(qa["scale_p999_ratio"], 50.0)
            self.assertTrue(qa["leverage_warning"])

    def test_large_tensor_histogram_path_over_exact_cap(self):
        scales = [0.01] * 5000
        scales[4321] = 2144.0
        biases = [0.0] * 5000
        path = write_shard(
            "lev_large.safetensors",
            [("big.scales", "F32", [5000], pack_f32(scales)), ("big.biases", "F32", [5000], pack_f32(biases))],
        )
        qa, _, _ = run_qa(path, expect_rc=(0,))
        self.assertEqual(qa["n_groups"], 5000)
        self.assertAlmostEqual(qa["max_abs_scale"], 2144.0, places=4)
        self.assertEqual(qa["max_abs_scale_index"], 4321)
        self.assertAlmostEqual(qa["p999_abs_scale"], 0.01, places=4)
        self.assertGreater(qa["scale_p999_ratio"], 50.0)
        self.assertTrue(qa["leverage_warning"])

    def test_small_n_groups_safe(self):
        for n in (0, 1, 2, 10, 500):
            scales = [0.01] * n
            if n >= 500:
                scales[42] = 2144.0
            biases = [0.0] * n
            path = write_shard(
                "small_%d.safetensors" % n,
                [("s.scales", "F32", [n], pack_f32(scales)), ("s.biases", "F32", [n], pack_f32(biases))],
            )
            qa, _, _ = run_qa(path, expect_rc=(0,))
            self.assertEqual(qa["n_groups"], n)
            if n == 500:
                self.assertTrue(qa["leverage_warning"])
                self.assertAlmostEqual(qa["p999_abs_scale"], 0.01, places=5)
            else:
                self.assertFalse(qa["leverage_warning"])

    def test_nan_inf_and_zero_scales(self):
        # Mix NaN, +Inf, -Inf, +0.0, -0.0, and valid finite scales
        scales_raw = struct.pack("<6f", float("nan"), float("inf"), float("-inf"), 0.0, -0.0, 0.5)
        biases_raw = struct.pack("<6f", 0.0, float("nan"), 1.0, 0.0, float("-inf"), -2.0)
        path = write_shard(
            "nonfinite.safetensors",
            [("nf.scales", "F32", [6], scales_raw), ("nf.biases", "F32", [6], biases_raw)],
        )
        qa, _, _ = run_qa(path, expect_rc=(5,))
        self.assertEqual(qa["n_groups"], 6)
        self.assertEqual(qa["n_nonfinite_scales"], 3)
        self.assertEqual(qa["n_nonfinite_biases"], 2)
        self.assertEqual(qa["n_zero_scales"], 2)
        self.assertAlmostEqual(qa["max_abs_scale"], 0.5, places=6)
        self.assertEqual(qa["max_abs_scale_index"], 5)
        self.assertTrue(qa["leverage_warning"])

    def test_all_nonfinite_scales_safe_json(self):
        scales_raw = struct.pack("<2f", float("nan"), float("inf"))
        biases_raw = struct.pack("<2f", 0.0, 0.0)
        path = write_shard(
            "all_nf.safetensors",
            [("anf.scales", "F32", [2], scales_raw), ("anf.biases", "F32", [2], biases_raw)],
        )
        qa, _, _ = run_qa(path, expect_rc=(5,))
        self.assertEqual(qa["n_nonfinite_scales"], 2)
        self.assertIsNone(qa["max_abs_scale_tensor"])
        self.assertIsNone(qa["max_abs_scale_index"])
        self.assertEqual(qa["max_abs_scale"], 0.0)
        self.assertTrue(qa["leverage_warning"])


class PairingAndConfigs(unittest.TestCase):
    def test_mismatched_unpaired_and_unsupported_dtypes(self):
        path = write_shard(
            "edge_pairs.safetensors",
            [
                ("only_s.scales", "F16", [2], pack_f16([0.5, 0.5])),
                ("only_b.biases", "F16", [2], pack_f16([0.0, 0.0])),
                ("bad_shape.scales", "F16", [2, 2], pack_f16([0.5] * 4)),
                ("bad_shape.biases", "F16", [4], pack_f16([0.0] * 4)),
                ("bad_dt_mix.scales", "F16", [2], pack_f16([0.5, 0.5])),
                ("bad_dt_mix.biases", "F32", [2], pack_f32([0.0, 0.0])),
                ("unsup.scales", "I16", [2], struct.pack("<2h", 1, 2)),
                ("unsup.biases", "I16", [2], struct.pack("<2h", 0, 0)),
                ("good.scales", "BF16", [2], pack_bf16([0.5, 0.5])),
                ("good.biases", "BF16", [2], pack_bf16([0.0, -7.5])),
            ],
        )
        qa, _, _ = run_qa(path, expect_rc=(0,))
        self.assertEqual(qa["pair_count"], 1)
        self.assertEqual(qa["unpaired_count"], 2)
        self.assertEqual(qa["mismatched_count"], 2)
        self.assertEqual(qa["unsupported_dtype_count"], 1)
        pm = pair_map(qa)
        self.assertEqual(pm["only_s"]["status"], "unpaired_scales")
        self.assertEqual(pm["only_b"]["status"], "unpaired_biases")
        self.assertEqual(pm["bad_shape"]["status"], "shape_mismatch")
        self.assertEqual(pm["bad_dt_mix"]["status"], "dtype_mismatch")
        self.assertEqual(pm["unsup"]["status"], "unsupported_dtype")
        self.assertEqual(pm["good"]["status"], "ok")
        self.assertAlmostEqual(pm["good"]["boundary_z_frac"], 1.0, places=9)

    def test_cross_shard_pairing_in_directory(self):
        d = os.path.join(_TMP.name, "cross_shard")
        os.makedirs(d, exist_ok=True)
        L.write_safetensors(os.path.join(d, "model-00001-of-00002.safetensors"), [("w.scales", "F32", [2], pack_f32([0.5, 0.25]))])
        L.write_safetensors(os.path.join(d, "model-00002-of-00002.safetensors"), [("w.biases", "F32", [2], pack_f32([0.0, -63.75]))])
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"quantization": {"bits": 8, "group_size": 64}}, f)

        qa, _, _ = run_qa(d, expect_rc=(0,))
        self.assertEqual(qa["bits"], 8)
        self.assertEqual(qa["bits_source"], "config_json")
        self.assertEqual(qa["pair_count"], 1)
        p = pair_map(qa)["w"]
        self.assertEqual(p["scales_shard"], "model-00001-of-00002.safetensors")
        self.assertEqual(p["biases_shard"], "model-00002-of-00002.safetensors")
        # z=0 and z=255 -> both boundaries for 8-bit
        self.assertAlmostEqual(p["boundary_z_frac"], 1.0, places=9)

        # CLI --quant-bits overrides config.json
        qa_cli, _, _ = run_qa(d, "--quant-bits", "4", expect_rc=(0,))
        self.assertEqual(qa_cli["bits"], 4)
        self.assertEqual(qa_cli["bits_source"], "cli")
        # z=255 is not 15 for 4-bit -> only z=0 is boundary (1/2 = 0.5)
        self.assertAlmostEqual(qa_cli["boundary_z_frac"], 0.5, places=9)

    def test_bits_usage_errors_and_symlink_safety(self):
        d = os.path.join(_TMP.name, "cfg_symlink")
        os.makedirs(d, exist_ok=True)
        L.write_safetensors(os.path.join(d, "m.safetensors"), [("x.scales", "F16", [1], pack_f16([0.5])), ("x.biases", "F16", [1], pack_f16([0.0]))])
        target = os.path.join(_TMP.name, "real_cfg.json")
        with open(target, "w") as f:
            json.dump({"quantization": {"bits": 8}}, f)
        os.symlink(target, os.path.join(d, "config.json"))
        qa, _, _ = run_qa(d, expect_rc=(0,))
        self.assertEqual(qa["bits"], 4)
        self.assertEqual(qa["bits_source"], "default_assumed")

        for args in (["--quant-bits", "4", d], ["--quant-audit", "--quant-bits", "0", d], ["--quant-audit", "--quant-bits", "-4", d],
                     ["--quant-audit", "--quant-bits", "33", d], ["--quant-audit", "--quant-bits", "abc", d]):
            p = subprocess.run([BIN_ASAN, *args], capture_output=True)
            self.assertEqual(p.returncode, 1, args)

    def test_malformed_config_bits_fall_back_safely(self):
        cases = [
            '{"quantization": {"bits": 0}}',
            '{"quantization": {"bits": -4}}',
            '{"quantization": {"bits": 33}}',
            '{"quantization": {"bits": 999999999999999999999999999}}',
            '{"quantization": {"bits": 4.5}}',
            '{"quantization": {"bits": "4"}}',
            '{"quantization_config": {"bits": -1}}',
            '{not valid json',
            '',
        ]
        for idx, body in enumerate(cases):
            d = os.path.join(_TMP.name, "bad_cfg_%d" % idx)
            os.makedirs(d, exist_ok=True)
            L.write_safetensors(
                os.path.join(d, "m.safetensors"),
                [("w.scales", "F16", [2], pack_f16([0.5, 0.25])), ("w.biases", "F16", [2], pack_f16([0.0, -3.75]))],
            )
            with open(os.path.join(d, "config.json"), "w") as f:
                f.write(body)
            qa, _, _ = run_qa(d, expect_rc=(0,))
            self.assertEqual(qa["bits"], 4, body)
            self.assertEqual(qa["bits_source"], "default_assumed", body)
            self.assertAlmostEqual(qa["boundary_z_frac"], 1.0, places=9)


class MetadataDtypeAdvisory(unittest.TestCase):
    def test_bf16_metadata_advisory_informational(self):
        scales = [0.5, 0.25, 0.5, 0.25]
        zs = [0.0, 7.0, 15.0, 8.0]
        biases = [-s * z for s, z in zip(scales, zs)]
        path = write_shard(
            "adv_bf16.safetensors",
            [
                ("layer.0.proj.scales", "BF16", [2, 2], pack_bf16(scales)),
                ("layer.0.proj.biases", "BF16", [2, 2], pack_bf16(biases)),
            ],
        )
        qa, _, _ = run_qa(path, expect_rc=(0,))
        self.assertEqual(qa["scales_dtype_pairs"], {"bf16": 1, "f16": 0, "f32": 0})
        self.assertEqual(qa["biases_dtype_pairs"], {"bf16": 1, "f16": 0, "f32": 0})
        self.assertEqual(qa["bf16_metadata_bytes"], 16)
        self.assertTrue(qa["bf16_metadata_advisory"])
        self.assertIn("bf16_metadata_note", qa)
        self.assertIn("64x coarser", qa["bf16_metadata_note"])
        self.assertFalse(qa["leverage_warning"])

    def test_f16_metadata_no_advisory(self):
        scales = [0.5, 0.25, 0.5, 0.25]
        zs = [0.0, 7.0, 15.0, 8.0]
        biases = [-s * z for s, z in zip(scales, zs)]
        path = write_shard(
            "adv_f16.safetensors",
            [
                ("layer.0.proj.scales", "F16", [2, 2], pack_f16(scales)),
                ("layer.0.proj.biases", "F16", [2, 2], pack_f16(biases)),
            ],
        )
        qa, _, _ = run_qa(path, expect_rc=(0,))
        self.assertEqual(qa["scales_dtype_pairs"], {"bf16": 0, "f16": 1, "f32": 0})
        self.assertEqual(qa["biases_dtype_pairs"], {"bf16": 0, "f16": 1, "f32": 0})
        self.assertEqual(qa["bf16_metadata_bytes"], 0)
        self.assertFalse(qa["bf16_metadata_advisory"])
        self.assertNotIn("bf16_metadata_note", qa)
        self.assertFalse(qa["leverage_warning"])


class BackwardsCompatibility(unittest.TestCase):
    def test_byte_identical_when_quant_audit_omitted(self):
        d = os.path.join(_TMP.name, "compat_dir")
        os.makedirs(d, exist_ok=True)
        L.make_synth_dir(d)
        for extra in ([], ["--float-audit"], ["--merkle", "--include-configs"]):
            outs = []
            rcs = []
            for b in (BIN, BIN_ASAN, BIN_PORTABLE):
                p = subprocess.run([b, *extra, d], capture_output=True, timeout=120)
                outs.append(p.stdout)
                rcs.append(p.returncode)
                self.assertEqual(p.stderr, b"")
            self.assertEqual(rcs, [5, 5, 5])
            self.assertEqual(outs[0], outs[1])
            self.assertEqual(outs[0], outs[2])
            doc = json.loads(outs[0].decode("utf-8"))
            self.assertNotIn("quant_audit", doc)
            self.assertEqual(doc["modelreceipt"], "1.3" if "--float-audit" in extra else "1.2")


class Hygiene(unittest.TestCase):
    def test_no_leftover_files(self):
        self.assertTrue(os.path.isdir(_TMP.name))
        self.assertFalse(os.path.exists(os.path.join(HERE, "__pycache__")))

    def test_this_file_is_ascii(self):
        with open(__file__, "rb") as f:
            f.read().decode("ascii")


if __name__ == "__main__":
    unittest.main()
