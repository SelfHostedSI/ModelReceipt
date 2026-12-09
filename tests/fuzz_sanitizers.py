"""Sanitizer fuzzing for ModelReceipt: random inputs against a binary built with AddressSanitizer + UBSan.

    python3 -B tests/fuzz_sanitizers.py [--binary PATH] [--cases N] [--seed S] [--log FILE]

Without --binary the script builds its own sanitizer binary in a temporary directory. Each case runs the binary on one input
and fails when the sanitizer prints a report, the process dies from a signal, the exit code is not an allowed one,
or a single call runs longer than CALL_TIMEOUT seconds (a hang is reported as a failed case, the run goes on). Case
families (in this order, cycling until --cases is reached):

  header   a valid shard with random damage: byte flips in the header, wrong header length, truncation, appended bytes,
           JSON fragments, huge / negative numbers, odd unicode escapes
  merkle   valid shards with 0, 1, 2, 3, 17 or a random number of tensors, random thread count (1, 2, 4, 8), read buffer and
           stripe; the Merkle root must equal an independent Python recomputation
  diff     random damage to a valid receipt, then `diff` against the original
  proof    random damage to a valid inclusion proof, then `verify-proof`; and `proof` on damaged receipts
  bf16     random BF16 / F16 tensors (including all 65,536 bit patterns once) under random threads and stripes
  config   --include-configs on a model whose companion files are random (empty, binary, up to 3 MiB), symbolic links,
           dangling links, directories or FIFOs; config hashes and the bundle root must equal the Python reference
  cdoc     random damage to the config_files of a bundle receipt and to a config inclusion proof, then `diff`, `proof
           config:<file>` and `verify-proof`
  format   GGUF / ZIP / pickle magics (and near misses) with random tails, as a single file, as a disguised shard and as a
           weight file next to the shards under --include-configs; a GGUF / ZIP / pickle reading must fail with FORMAT

The repository stays untouched: everything is written to a temporary directory. Exit code 0 only when every case passed.
"""
import argparse
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import mr_ref as L  # noqa: E402
import test_merkle_threads as M  # noqa: E402
import test_configs as C  # noqa: E402

SAN_FLAGS = ["-std=c99", "-Wall", "-Wextra", "-Werror", "-O1", "-g", "-fno-omit-frame-pointer",
             "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
REPORT_MARKERS = ("ERROR: AddressSanitizer", "runtime error:", "ERROR: LeakSanitizer", "SUMMARY: UndefinedBehaviorSanitizer")
FAMILIES = ("header", "merkle", "diff", "proof", "bf16", "config", "cdoc", "format")
EXITS = []  # exit codes of every call of the current case
SLOWEST = [0.0]  # longest single call in seconds


def build(tmp):
    out = os.path.join(tmp, "modelreceipt_asan")
    src = [os.path.join(ROOT, "src", "modelreceipt.c"), os.path.join(ROOT, "src", "modelreceipt_main.c")]
    r = subprocess.run(["clang", *SAN_FLAGS, "-o", out, *src, "-lpthread"], capture_output=True, text=True)
    if r.returncode != 0 or r.stderr.strip():
        raise SystemExit("cannot build the sanitizer binary:\n" + r.stderr)
    return out


CALL_TIMEOUT = 20  # seconds per call; the slowest healthy call takes well under 1 s, so a hang shows up at once


def call(binary, args, allowed):
    t = time.monotonic()
    try:
        p = subprocess.run([binary, *args], capture_output=True, timeout=CALL_TIMEOUT)
    except subprocess.TimeoutExpired:  # a hang is a finding of its own, not an aborted run
        EXITS.append("timeout")
        SLOWEST[0] = max(SLOWEST[0], time.monotonic() - t)
        return None, ["timeout after %d s: %s" % (CALL_TIMEOUT, " ".join(args[:-1]))], ""
    SLOWEST[0] = max(SLOWEST[0], time.monotonic() - t)
    EXITS.append(p.returncode)
    err = p.stderr.decode("utf-8", "replace")
    problems = [m for m in REPORT_MARKERS if m in err]
    if p.returncode < 0:
        problems.append("signal %d" % -p.returncode)
    elif p.returncode not in allowed:
        problems.append("exit code %d not in %s" % (p.returncode, sorted(allowed)))
    return p, problems, err


def base_shard(path, rng):
    n = rng.randrange(1, 9)
    tens = []
    for i in range(n):
        dt = rng.choice(["BF16", "F16", "F32", "U32", "U8", "I64"])
        es = L.DT_SIZE[dt]
        elems = rng.randrange(0, 300)
        tens.append(("w.%d.%s" % (i, dt.lower()), dt, [elems], rng.randbytes(elems * es)))
    return L.write_safetensors(path, tens, pad=rng.randrange(0, 9), metadata={"format": "mlx"} if rng.random() < 0.7 else None)


def damage_header(blob, rng):
    hl = struct.unpack("<Q", blob[:8])[0]
    b = bytearray(blob)
    op = rng.randrange(8)
    if op == 0 and hl:  # byte flips inside the header
        for _ in range(rng.randrange(1, 6)):
            b[8 + rng.randrange(hl)] ^= 1 << rng.randrange(8)
    elif op == 1:  # wrong header length
        b[:8] = struct.pack("<Q", rng.choice([0, 1, hl - 1, hl + 1, len(b), len(b) + 9, 2 ** 31, 2 ** 63 + 5, 2 ** 64 - 1]) % 2 ** 64)
    elif op == 2:  # truncation
        b = b[:rng.randrange(0, len(b) + 1)]
    elif op == 3:  # appended bytes
        b += rng.randbytes(rng.randrange(1, 64))
    elif op == 4 and hl:  # JSON fragments
        for _ in range(rng.randrange(1, 4)):
            k = 8 + rng.randrange(hl)
            b[k] = ord(rng.choice('{}[]",:\\0-e.+ \t\n'))
    elif op == 5:  # huge / negative numbers in shape or offsets (same header length via padding)
        hdr = json.loads(blob[8:8 + hl].decode("utf-8"))
        names = [n for n in hdr if n != "__metadata__"]
        if names:
            t = hdr[rng.choice(names)]
            key = rng.choice(["shape", "data_offsets"])
            if t.get(key):
                t[key][rng.randrange(len(t[key]))] = rng.choice([-1, 2 ** 64, 2 ** 63, 2 ** 70, 10 ** 30, 1.5, "7", None])
            if rng.random() < 0.3:
                t["shape"] = [rng.randrange(1, 5) for _ in range(rng.randrange(0, 12))]
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        b = bytearray(struct.pack("<Q", len(hb)) + hb + blob[8 + hl:])
    elif op == 6 and hl > 4:  # odd unicode escapes and control characters in a name
        k = blob.find(b'"w.', 8, 8 + hl)
        if k > 0:
            frag = rng.choice([b"\\ud800", b"\\udc00x", b"\\u0000", b"\\uZZZZ", b"\x01", b"\xff\xfe", b"\\"])
            b[k + 1:k + 1 + len(frag)] = frag
    else:  # random bytes over the whole file
        for _ in range(rng.randrange(1, 10) if b else 0):
            b[rng.randrange(len(b))] = rng.randrange(256)
    return bytes(b)


def damage_json(text, rng):
    b = bytearray(text.encode("utf-8"))
    op = rng.randrange(5)
    if op == 0:
        b = b[:rng.randrange(0, len(b) + 1)]
    elif op == 1:
        for _ in range(rng.randrange(1, 8)):
            b[rng.randrange(len(b))] = ord(rng.choice('{}[]",:0123456789abcdef-e.\\ nul'))
    elif op == 2:
        for _ in range(rng.randrange(1, 8)):
            b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
    elif op == 3:
        doc = json.loads(text)
        keys = list(doc)
        if keys:
            k = rng.choice(keys)
            doc[k] = rng.choice([None, 0, -1, 2 ** 64, "", [], {}, "x" * 70, [1, 2, 3], {"a": 1}, 1e308, True])
        b = bytearray(json.dumps(doc).encode("utf-8"))
    else:
        k = rng.randrange(len(b) + 1)
        b[k:k] = rng.choice([b"[" * 300, b"{\"a\":" * 200, b"\"\\u", b"1e99999", b"-", b"\x00"])
    return bytes(b)


def random_config(path, rng, kind):
    """A companion file of the given kind ('file' gets random content)."""
    if kind == "file":
        size = rng.choice([0, 1, 63, 64, 65, 4095, 4096, 4097, rng.randrange(1, 70000), rng.randrange(1 << 20, 3 << 20)])
        C.write(path, rng.randbytes(size))
    elif kind == "symlink":
        C.write(path + ".target", rng.randbytes(rng.randrange(0, 300)))
        os.symlink(path + ".target", path)
    elif kind == "dangling":
        os.symlink(path + ".missing", path)
    elif kind == "dir":
        os.mkdir(path)
    else:
        os.mkfifo(path)
    return kind


def damage_cfg(doc, rng):
    """Random damage to the companion-file part of a bundle receipt (as text)."""
    doc = json.loads(json.dumps(doc))
    cf = doc["config_files"]
    op = rng.randrange(9)
    e = cf[rng.randrange(len(cf))]
    if op == 0:
        e["name"] = rng.choice(["", "a\u0000b", "x" * 5000, "../config.json", 7, None, "\ud800"])
    elif op == 1:
        e["sha256"] = rng.choice(["", "zz" * 32, "0" * 63, "0" * 65, None, 5, "A" * 64])
    elif op == 2:
        e["bytes"] = rng.choice([-1, 2 ** 64, 1.5, "7", None])
    elif op == 3:
        cf.append(dict(e))  # the same file twice
    elif op == 4:
        e["error"] = "IO"
    elif op == 5:
        doc["config_files"] = rng.choice([None, {}, "x", [1, 2], [[]]])
    elif op == 6:
        doc["unsupported_files"] = rng.choice([[{"name": "a.bin"}], {}, 3])
    elif op == 7:
        doc["bundle_merkle_root_sha256"] = rng.choice([None, "0" * 64, "x", 1])
    else:
        e["sha256"] = "%064x" % rng.getrandbits(256)
    return json.dumps(doc)


MAGICS = [(b"GGUF", "gguf"), (b"PK\x03\x04", "zip"), (b"\x80\x02", "pickle"), (b"\x80\x03", "pickle"), (b"\x80\x04", "pickle"),
          (b"\x80\x05", "pickle"), (b"\x80\x01", None), (b"\x80\x06", None), (b"GGU", None), (b"PK\x03", None)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--binary", help="sanitizer binary (default: build one)")
    ap.add_argument("--cases", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--log", help="also write the per-case log here")
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)
    lines = []
    counts = {f: 0 for f in FAMILIES}
    failures = []
    exits = {}
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="mr_fuzz_") as tmp:
        binary = args.binary or build(tmp)
        good = os.path.join(tmp, "good")
        os.mkdir(good)
        M.two_shard_model(good)
        p, problems, _ = call(binary, ["--merkle", good], {0})
        if problems:
            raise SystemExit("the healthy model does not pass: %s" % problems)
        receipt = p.stdout.decode("utf-8")
        rdoc = json.loads(receipt)
        good_receipt = os.path.join(tmp, "good.json")
        with open(good_receipt, "w", encoding="utf-8") as f:
            f.write(receipt)
        p, problems, _ = call(binary, ["proof", good_receipt, "layers.1.mlp.weight"], {0})
        if problems:
            raise SystemExit("cannot create a proof: %s" % problems)
        good_proof = p.stdout.decode("utf-8")
        cfg_dir = os.path.join(tmp, "cfg")
        C.bundle_model(cfg_dir)
        p, problems, _ = call(binary, ["--merkle", "--include-configs", cfg_dir], {0})
        if problems:
            raise SystemExit("the healthy bundle does not pass: %s" % problems)
        cdoc = json.loads(p.stdout.decode("utf-8"))
        cfg_receipt = os.path.join(tmp, "cfg.json")
        with open(cfg_receipt, "w", encoding="utf-8") as f:
            json.dump(cdoc, f)
        p, problems, _ = call(binary, ["proof", cfg_receipt, "config:chat_template.jinja"], {0})
        if problems:
            raise SystemExit("cannot create a config proof: %s" % problems)
        cfg_proof = p.stdout.decode("utf-8")
        did_all_patterns = False
        for case in range(args.cases):
            fam = FAMILIES[case % len(FAMILIES)]
            counts[fam] += 1
            d = os.path.join(tmp, "c%d" % case)
            os.mkdir(d)
            detail = ""
            probs = []
            EXITS.clear()
            if fam == "header":
                src = base_shard(os.path.join(d, "src.bin"), rng)
                blob = damage_header(L.read_bytes(src), rng)
                target = os.path.join(d, "m.safetensors")
                with open(target, "wb") as f:
                    f.write(blob)
                extra = ["--merkle", "--threads", str(rng.choice([1, 2, 4, 8]))]
                _, probs, _ = call(binary, extra + [target], {0, 2, 5})
                detail = "damaged shard, %d bytes" % len(blob)
            elif fam == "merkle":
                n = rng.choice([0, 1, 2, 3, 17, rng.randrange(4, 40)])
                M.n_tensor_shard(os.path.join(d, "m.safetensors"), n, seed=rng.randrange(10 ** 6))
                extra = ["--merkle", "--threads", str(rng.choice([1, 2, 4, 8])), "--chunk-kib", str(rng.choice([4, 5, 64, 1024])),
                         "--stripe-kib", str(rng.choice([0, 1, 4, 64]))]
                p, probs, _ = call(binary, extra + [d], {0})
                if not probs:
                    doc = json.loads(p.stdout.decode("utf-8"))
                    root, _ = M.ref_tree_from_receipt(doc)
                    if doc["merkle_root_sha256"] != root or doc["merkle_leaf_count"] != n:
                        probs.append("Merkle root differs from the reference")
                detail = "%d tensors %s" % (n, " ".join(extra[1:]))
            elif fam == "diff":
                bad = os.path.join(d, "r.json")
                with open(bad, "wb") as f:
                    f.write(damage_json(receipt, rng))
                order = [good_receipt, bad] if rng.random() < 0.5 else [bad, good_receipt]
                _, probs, _ = call(binary, ["diff", "--limit", str(rng.choice([0, 1, 5])), *order], {0, 2, 3})
                if not probs:
                    _, probs, _ = call(binary, ["proof", bad, rng.choice(["layers.0.mlp.scales", "norm.weight", "missing"])], {0, 2, 3})
                detail = "damaged receipt"
            elif fam == "proof":
                bad = os.path.join(d, "p.json")
                with open(bad, "wb") as f:
                    f.write(damage_json(good_proof, rng))
                extra = []
                if rng.random() < 0.5:
                    extra += ["--root", rdoc["merkle_root_sha256"]]
                if rng.random() < 0.5:
                    extra += ["--leaf-count", str(rng.choice([0, 1, 17, 18, 2 ** 40]))]
                _, probs, _ = call(binary, ["verify-proof", *extra, bad], {0, 2, 3})
                detail = "damaged proof " + " ".join(extra)
            elif fam == "config":
                M.two_shard_model(d)
                names = rng.sample(C.CONFIG_NAMES, rng.randrange(0, len(C.CONFIG_NAMES) + 1))
                bad_one = rng.choice(names) if names and rng.random() < 0.4 else None
                kinds = {n: random_config(os.path.join(d, n), rng, rng.choice(["symlink", "dangling", "dir", "fifo"]) if n == bad_one else "file")
                         for n in names}
                extra = ["--merkle", "--include-configs", "--threads", str(rng.choice([1, 2, 4, 8, 16])),
                         "--chunk-kib", str(rng.choice([4, 5, 64, 1024]))]
                if rng.random() < 0.3:
                    extra += ["--salt", C.SALT]
                bad = sorted(n for n, k in kinds.items() if k != "file")
                p, probs, _ = call(binary, extra + [d], {0, 2})
                if not probs:
                    doc = json.loads(p.stdout.decode("utf-8"))
                    if bad:
                        got = sorted(c["name"] for c in doc["config_files"] if "error" in c)
                        if p.returncode != 2 or got != bad or doc["bundle_merkle_root_sha256"] is not None:
                            probs.append("fail-closed violated: %s vs %s" % (got, bad))
                    elif "--salt" not in extra:
                        want = C.ref_configs(d)
                        if [(c["name"], c["bytes"], c["sha256"]) for c in doc["config_files"]] != want:
                            probs.append("config hashes differ from the reference")
                        elif doc["bundle_merkle_root_sha256"] != C.ref_bundle(doc, want)[0]:
                            probs.append("bundle root differs from the reference")
                detail = "%d configs (%s) %s" % (len(names), ",".join(sorted(set(kinds.values()))), " ".join(extra[2:]))
            elif fam == "cdoc":
                bad = os.path.join(d, "r.json")
                text = damage_cfg(cdoc, rng) if rng.random() < 0.6 else damage_json(json.dumps(cdoc), rng).decode("utf-8", "replace")
                with open(bad, "w", encoding="utf-8") as f:
                    f.write(text)
                order = [cfg_receipt, bad] if rng.random() < 0.5 else [bad, cfg_receipt]
                _, probs, _ = call(binary, ["diff", "--limit", str(rng.choice([0, 1, 5])), *order], {0, 2, 3})
                if not probs:
                    target = "config:" + rng.choice(C.CONFIG_NAMES + ["missing.json", ""])
                    _, probs, _ = call(binary, ["proof", bad, target], {0, 2, 3})
                if not probs:
                    pf = os.path.join(d, "p.json")
                    with open(pf, "wb") as f:
                        f.write(damage_json(cfg_proof, rng))
                    extra = ["--root", cdoc["bundle_merkle_root_sha256"]] if rng.random() < 0.5 else []
                    _, probs, _ = call(binary, ["verify-proof", *extra, pf], {0, 2, 3})
                detail = "damaged bundle receipt / config proof"
            elif fam == "format":
                magic, label = rng.choice(MAGICS)
                blob = magic + rng.randbytes(rng.randrange(0, 64))
                if label == "pickle" and rng.random() < 0.3:   # a pickle magic whose length prefix is a valid small header
                    blob = magic + b"\x00" * 6 + rng.randbytes(rng.randrange(0, 700))
                where = rng.choice(["single", "shard", "sidecar"])
                if where == "sidecar":
                    M.two_shard_model(d)
                    C.write(os.path.join(d, rng.choice(["pytorch_model.bin", "model.pt", "w.pth", "x.ckpt", "y.pkl", "m.gguf"])), blob)
                    p, probs, _ = call(binary, ["--include-configs", d], {0, 2})
                    if not probs and (p.returncode == 2) != bool(json.loads(p.stdout.decode("utf-8"))["unsupported_files"]):
                        probs.append("unsupported_files and the exit code disagree")
                    if not probs and label in ("gguf", "zip") and p.returncode != 2:
                        probs.append("a %s weight file passed silently" % label)
                    detail = "sidecar %s %d bytes exit %s" % (label, len(blob), p.returncode if p else "timeout")
                else:
                    target = os.path.join(d, "model.safetensors" if where == "shard" else rng.choice(["m.gguf", "m.pt", "m.bin", "m.safetensors"]))
                    C.write(target, blob)
                    p, probs, _ = call(binary, ["--merkle", target], {2})
                    if not probs and label in ("gguf", "zip") and json.loads(p.stdout.decode("utf-8"))["shards"][0].get("error") != "FORMAT":
                        probs.append("a %s file is not named as an unsupported format" % label)
                    detail = "%s %s %d bytes" % (where, label, len(blob))
            else:
                if not did_all_patterns:
                    raw = struct.pack("<65536H", *range(65536))
                    did_all_patterns = True
                    detail = "all 65,536 patterns"
                else:
                    k = rng.randrange(1, 70000)
                    raw = struct.pack("<%dH" % k, *[rng.randrange(65536) for _ in range(k)])
                    detail = "%d random values" % k
                dt = rng.choice(["BF16", "F16"])
                L.write_safetensors(os.path.join(d, "m.safetensors"), [("x", dt, [len(raw) // 2], raw)])
                extra = ["--merkle", "--threads", str(rng.choice([1, 2, 4, 8])), "--stripe-kib", str(rng.choice([1, 4, 16])),
                         "--chunk-kib", str(rng.choice([4, 8, 1024]))]
                extra += ["--no-neon"] if rng.random() < 0.5 else []
                p, probs, _ = call(binary, extra + [d], {0, 5})
                if not probs:
                    want = L.ref_model(d)["shards"][0]
                    diffs = L.compare_shard(json.loads(p.stdout.decode("utf-8"))["shards"][0], want)
                    if diffs:
                        probs.append("statistics differ from the reference: %s" % diffs[:3])
                detail += " %s %s" % (dt, " ".join(extra[1:]))
            lines.append("case %4d %-6s %-4s exit=%s %s" % (case, fam, "ok" if not probs else "FAIL", ",".join(map(str, EXITS)), detail))
            for rc in EXITS:
                exits[fam + ":" + str(rc)] = exits.get(fam + ":" + str(rc), 0) + 1
            if probs:
                failures.append({"case": case, "family": fam, "detail": detail, "problems": probs})
    summary = {"cases": args.cases, "seed": args.seed, "families": counts, "exit_codes": dict(sorted(exits.items())), "failures": len(failures),
               "sanitizer_reports": sum(1 for f in failures if any(m in " ".join(f["problems"]) for m in ("AddressSanitizer", "runtime error", "UndefinedBehavior"))),
               "timeouts": sum(1 for f in failures if any(x.startswith("timeout") for x in f["problems"])),
               "slowest_call_seconds": round(SLOWEST[0], 2),
               "seconds": round(time.monotonic() - t0, 2), "first_failures": failures[:10]}
    text = "\n".join(lines) + "\n" + json.dumps(summary, indent=1) + "\n"
    if args.log:
        with open(args.log, "w", encoding="utf-8") as f:
            f.write(text)
    print(json.dumps(summary))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
