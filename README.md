# ModelReceipt

**Check a whole 17 GiB local LLM in under 2 seconds, with a binary of about 140 KB: a streaming `safetensors` integrity and quantisation-health checker in pure C99 with ARM64 NEON and POSIX threads. No dependencies.**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![C99](https://img.shields.io/badge/C-C99-informational.svg)](src/modelreceipt.c)
[![Warnings](https://img.shields.io/badge/warnings-0-brightgreen.svg)](RELEASE_GATE.sh)

You download a 4-bit model, copy it between Macs, or get it from a colleague. Is it the same model? Is a scale tensor
quietly full of NaN? Did one bit flip on the way, and if so, in which tensor? `modelreceipt` reads every shard once, hashes
every tensor, checks the numbers, and prints one small JSON receipt. Two receipts can then be compared with
`modelreceipt diff`, which names every changed tensor and backs each name with a Merkle inclusion proof.

Build `./build/modelreceipt` in one command (`clang -std=c99 -Wall -Wextra -Werror`, zero external dependencies):

```text
$ make
$ ./build/modelreceipt --version
modelreceipt 1.2 sha256_hw=1 neon=1 float_audit=1.3.0
```

Then hash a model directory, diff two receipts, or verify a tensor Merkle proof (add `./build` to `PATH` or invoke `./build/modelreceipt`):

```text
$ ./build/modelreceipt --merkle ~/models/qwen3-32b-mlx-4bit > receipt.json
$ ./build/modelreceipt diff receipt.json receipt_from_my_other_mac.json     # exit 0: identical, exit 3: they differ
$ ./build/modelreceipt proof receipt.json model.layers.0.mlp.down_proj.scales > proof.json
$ ./build/modelreceipt verify-proof --root <merkle_root_sha256> proof.json   # exit 0: the tensor is part of that model
```

**Version 1.2** adds `--include-configs`: the tokenizer, the chat template and the other standard companion files become
leaves of the same Merkle tree (`bundle_merkle_root_sha256`), so a one-byte change in `chat_template.jinja` is detected and
named even when every `.safetensors` byte is unchanged. GGUF, pickle and ZIP weight files are rejected fail-closed with exit
`2` and `unsupported_format`. Receipts made without the new flag are byte-for-byte what version 1.1 prints, apart from the
version field.

```text
$ modelreceipt --merkle --include-configs ~/models/qwen3-32b-mlx-4bit > receipt.json
$ modelreceipt proof receipt.json config:tokenizer_config.json > proof.json
$ modelreceipt verify-proof --root <bundle_merkle_root_sha256> proof.json   # exit 0: this file is part of that bundle
```

![ModelReceipt turbo](visuals/visual_11_v11_modelreceipt_turbo.png)

## The numbers for 1.2 (Apple M5 Ultra, 36 cores, Apple clang 21.0.0, `-std=c99 -Wall -Wextra -Werror -O3`)

Real model `qwen3-32b-mlx-4bit` with `--merkle --include-configs --threads 16`: **17.18 GiB** in total (the 4 shards of
**18,429,850,874** bytes plus **16,021,148** bytes of companion files, 8 of the 10 standard names exist in this model).
Median of 5 runs after 2 warm-ups, whole process time:

| What | Result |
| :--- | :--- |
| Time (5 runs: 1.985, 1.973, 1.992, 1.980, 1.978 s) | median **1.98 s**, min 1.97 s, max 1.99 s |
| Throughput | **8.67 GiB/s** (all bytes read, divided by the median) |
| Peak memory (`/usr/bin/time -l`, maximum of 5) | **22.4 MiB** (median 21.4 MiB) |
| One thread / portable build, 16 threads (single runs) | 17.27 s / 12.66 s |
| Parity with 1.1 on the real model | `model_receipt_sha256` `e2d9fc5f...a8509` and `merkle_root_sha256` `c7a0a0da...ef7d4b8` identical to the 1.1 binary, and the whole receipt equals it except the version field |
| Bundle tree | `bundle_merkle_root_sha256` `4f535ac0...43438` over 1,615 leaves (1,607 tensors + 8 files); identical for 1 and 16 threads, `--no-neon` and the portable build; an independent Python rebuild of the config hashes and the tree agrees |
| Manipulations | **10/10** detected (exit 3), named exactly, every proof verifies (8 tensor + 2 companion files with unchanged shards) |
| Unsupported formats | **4/4** GGUF / pickle / PyTorch-ZIP files rejected with exit 2 and `unsupported_format`, also when a GGUF is renamed `.safetensors` |
| Binary | **123,504 bytes**, only the system C library |

`--include-configs` costs no measurable time on this model: the companion files are 0.09 % of the bytes. The 1.1 figures
below stay as measured for that release.

## The numbers for 1.1 (same machine and flags)

| What | Result |
| :--- | :--- |
| Whole real model: `qwen3-32b-mlx-4bit`, **17.16 GiB** (**18,429,850,874** bytes, 4 shards, **1,607** tensors, 900 BF16 scale / bias tensors) | **1.97 s** = **8.73 GiB/s** (16 threads, median of 5 runs after 2 warm-ups, whole process time), peak memory **21.9 MiB** |
| The same with the tensor Merkle tree (`--merkle`) | **1.96 s** = **8.74 GiB/s**, peak memory **22.1 MiB**: the tree costs no measurable time |
| Against the previous release, same machine, same session, same protocol | **5.02 s** (4 threads) -> **1.97 s**: **2.55x** faster |
| Backward compatibility | without `--merkle` the receipt is **byte-for-byte identical** to the previous release (model hash `e2d9fc5f...a8509`) |
| Thread independence | `--merkle` receipts byte-identical for **1, 2, 4, 8 and 16** threads, NEON, `--no-neon` and the portable build |
| BF16 health audit alone, 256 MiB, one thread, median of 5 | NEON **0.0294 s** (8.51 GiB/s) against scalar C 0.425 s (**14.5x**), optimised pure Python (`Counter`) **8.02 s** (**273x**) and naive pure Python 12.18 s (one run, 415x); 0 differences in the results |
| All **65,536** BF16 bit patterns | NEON == scalar == independent Python reference, at every start alignment and length tested (1,713 comparisons) |
| Silent manipulations | **8/8** detected and named down to the tensor, every printed Merkle proof verifies (details below) |
| Robustness | AddressSanitizer + UBSan: **0** reports over all **43** unit tests and **520** fuzz cases |
| Binary | **106,096 bytes** (about 104 KiB), zero dependencies (only the system C library) |

Warm page cache, NVMe, one machine. On a cold disk the SSD read rate is the limit, not the checker. Earlier figures of the
first release (correctness against references, Python comparison on a real excerpt) are kept in
[`benchmarks/REPORT.md`](benchmarks/REPORT.md).

### Why it is fast, and where it stops scaling

One pool of POSIX threads takes jobs from one queue: the headers, one whole-file SHA-256 job per shard, and one job per
tensor (hash plus statistics). Large tensors are cut into stripes whose statistics run on other threads. Every job reads
with `pread()` into its own 1 MiB buffer, so memory stays near threads x 1 MiB, whatever the model size.

| Threads (single runs, `--merkle`) | 1 | 2 | 4 | 8 | 16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Seconds for 17.16 GiB | 17.16 | 8.67 | 4.47 | 2.29 | 1.97 |
| Peak memory (MiB) | 4.9 | 7.6 | 9.0 | 13.3 | 21.8 |

The file hash of one shard is a single SHA-256 stream and cannot be split. The largest shard (5.37 GB) therefore sets a floor
of about 1.95 s on this machine, which is why the default stops at 16 threads. A model cut into more, smaller shards
scales further. On one thread there is no gain over the previous release.

## What a receipt contains

* **SHA-256 of every tensor** and of every shard file (equal to `shasum -a 256`), a **Merkle root per shard**, and one
  **model hash** over all shards. Format and exact byte layout: [`src/modelreceipt.h`](src/modelreceipt.h).
* With `--merkle`: one **model-wide, structure-aware tensor Merkle tree** (below).
* **Structure checks:** header length, JSON, offsets without gaps or overlaps, shape x dtype size == data span, file size
  == header + data, duplicate names, and a cross-check against `model.safetensors.index.json` when present.
* **Numeric health per tensor:** for `F16` / `BF16` / `F32` / `F64` the counts of NaN, Inf, subnormal and zero values, the
  longest zero run and the finite min / max; for packed 4-bit weights a 16-bin nibble histogram, popcount, zero and `0xFF`
  bytes. NaN or Inf anywhere is a health **FAIL**, subnormals or long zero runs a **WARN**.
* Exit codes: `0` OK or WARN, `1` usage, `2` structural or I/O error, `3` `--expect` mismatch, `5` health FAIL (NaN / Inf).

```bash
make                                        # build/modelreceipt (ARM64 NEON + SHA-256 crypto) and build/modelreceipt_asan
make portable                               # build/modelreceipt_portable: plain C99, any CPU with POSIX file I/O
modelreceipt [--threads N] [--merkle | --merkle-leaves] [--no-neon] [--no-tensors] [--expect HEX] DIR_OR_SHARD > receipt.json
modelreceipt --timing DIR                   # prints wall time, GiB/s and peak memory as JSON on stderr
```

`--threads N` (1 to 64, default: one per CPU, at most 16), `--chunk-kib` / `--chunk-mib` (read buffer per thread) and
`--stripe-kib` / `--stripe-mib` (statistics stripe, `0` = never split a tensor) change speed and memory, never the receipt.
`--no-neon` uses the scalar statistics kernels in a NEON build.

## `--merkle`: one tree over every tensor of the model

```text
leaf = SHA256( "mr-leaf-v1" 00 shard 00 tensor_name 00 dtype 00 shape_csv 00 tensor_sha256_raw32 )
node = SHA256( "mr-node-v1" 00 left32 right32 )      leaves sorted by (shard, tensor_name), byte-wise
```

The last node of an odd level is paired with itself; one tensor gives its leaf as root, no tensor gives
`SHA256("mr-empty-v1")`. Because every leaf binds the shard name, tensor name, dtype and shape to the tensor hash, a renamed,
reshaped, retyped or moved tensor changes its leaf even when its bytes are unchanged. The receipt gains `merkle_scheme`,
`merkle_root_sha256` and `merkle_leaf_count` (`--merkle-leaves` also lists every leaf); every field of the previous format,
including `model_receipt_sha256`, stays exactly as it was.

* `modelreceipt proof RECEIPT TENSOR` prints the inclusion proof of one tensor (sibling hashes bottom-up; the self-paired
  node of an odd level adds no sibling).
* `modelreceipt verify-proof [--root HEX] [--leaf-count N] PROOF` checks it: exit `0` valid, `3` invalid, `2` malformed.
  Pass the root you trust (for example from the publisher's receipt), not the one inside the proof.
* `modelreceipt diff` rebuilds both trees from the tensor lists, checks them against the published roots, and lists every
  tensor whose leaf differs in `tampered_tensors` with the kind of change (`content`, `shape`, `dtype`, `moved`, `added`,
  `removed`), its inclusion proof in each receipt and `verify_merkle_proof`.

## `--include-configs`: the tokenizer and the chat template are part of the model

Unchanged weights are not enough: a poisoned `chat_template.jinja` or `tokenizer_config.json` changes what the model sees
while every `.safetensors` byte stays the same. With `--include-configs` (directory mode) the standard companion files that
are present (`added_tokens.json`, `chat_template.jinja`, `config.json`, `generation_config.json`, `merges.txt`,
`model.safetensors.index.json`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`) are
hashed whole by the same thread pool and listed in `config_files` (`name`, `bytes`, `sha256`). With `--merkle` as well:

```text
config leaf = SHA256( "mr-config-v1" 00 file_name 00 config_sha256_raw32 )
bundle tree = all tensor leaves in mr-leaf-v1 order, then the config leaves sorted by file name, same mr-node-v1 rule
```

The receipt gains `bundle_merkle_root_sha256` and `bundle_merkle_leaf_count`; `model_receipt_sha256`, `merkle_root_sha256`
and every other field stay exactly as without the flag. Without `--include-configs` a receipt is the previous receipt.

* Fail-closed: a companion file that is a symbolic link (never followed, `O_NOFOLLOW`), a directory, a FIFO or unreadable
  fails the receipt with exit `2`, and so does a pickle, GGUF or ZIP weight file next to the shards (`*.bin`, `*.pt`, `*.pth`,
  `*.ckpt`, `*.pkl`, `*.pickle`, `*.gguf`), listed in `unsupported_files`. A download cache whose files are symbolic links
  must be resolved into a real directory first.
* `modelreceipt diff` lists every changed companion file in `tampered_configs` (`content`, `bytes`, `added`, `removed`) with
  its inclusion proof in both bundle trees and `verify_merkle_proof`.
* `modelreceipt proof RECEIPT config:chat_template.jinja` prints the proof of one companion file; `verify-proof` checks it
  against the bundle root you trust.
* With `--salt` the config hashes are salted commitments too (kind `C`).

Any GGUF, PyTorch ZIP or pickle file given to ModelReceipt (also renamed to `.safetensors`) is rejected with exit `2` and
`unsupported_format: gguf is not safetensors` (or `pickle`, `pytorch-zip`, `zip`); a valid safetensors file is never
misread as one of them.

## `modelreceipt diff`: what changed between two receipts?

```text
$ modelreceipt diff receipt_a.json receipt_b.json
{"modelreceipt_diff":"1.2","identical":false,"comparable":true,"a":{...},"b":{...},
 "summary":{"metadata_changed":2,"shards_added":0,"shards_removed":0,"shards_changed":1,"tensors_added":0,
            "tensors_removed":0,"tensors_changed":1,"tensors_moved":0,"health_changed":1,"tampered_tensors":1,
            "merkle_proofs_verified":2,"merkle_proofs_failed":0,...},
 "tensors_changed":[{"name":"blk.0.scales","fields":[{"field":"sha256","a":"7d26...","b":"91c0..."}]}],
 "tampered_tensors":[{"name":"blk.0.scales","change":["content"],"merkle_proof":{"a":{...},"b":{...}},
                      "verify_merkle_proof":true}], ...}
```

It compares the two documents tensor by tensor (by name, across shards) and reports changed, added and removed tensors,
changed shard hashes, and changed health numbers, with `scale_or_bias: true` for `*.scales` and `*.biases` tensors.
A tensor that moves to another shard file counts as one change, not as one removal plus one addition. Exit codes: **`0`
identical, `3` different, `2` unreadable or not a receipt, `1` usage**. `--limit N` caps every listed array at N items
(the counts in `summary` stay exact; default 1000, `0` = unlimited). Receipts written without tensors (`--no-tensors`)
are compared at shard level. Receipts of format 1.0 (without the newer fields) still compare correctly.

## `--salt`: receipts that cannot be used to fingerprint a model

A normal receipt of a public model is a fingerprint: anyone can look up its tensor hashes. With `--salt HEX` (16 to 128
bytes, 32 to 256 hex digits) or `--salt-file PATH` every content hash is replaced by a **domain-separated salted
commitment**:

```text
commitment = SHA256( "ModelReceipt-salt-v1" 00 kind be64(len(salt)) salt hash32 )     kind: T tensor, H header, F file
```

The Merkle trees and the model hash are built over the commitments (the model hash uses its own prefix, so a salted receipt
can never equal an unsalted one). The receipt says `"salted": true`, `"salt_sha256"` (the SHA-256 of the salt, so the
holder of the salt can check they have the right one) and `"salt_scope"`; the raw salt is **never** printed. Same salt and same
bytes give the same receipt on every machine and flavour; another salt changes every hash. `modelreceipt diff` compares
salted receipts when both use the same salt and reports a different salt as `"comparable": false`.

Be clear about what this does and does not hide. Hidden: the raw tensor, header and file hashes. **Not hidden:** tensor
names, shapes, dtypes, byte offsets and the numeric statistics, which identify an architecture and often a specific
model on their own. The salt must stay secret and should be random (16 bytes is the minimum we accept, because `salt_sha256`
is public); on the command line `--salt` is visible in the process list, so use `--salt-file` on shared machines.

## `--determinism-class`: say how reproducible the model's outputs are

`--determinism-class D0|D1|D2|D3` copies a declaration into the receipt: `D0_BIT_EXACT`, `D1_LOGIT_BOUNDED`, `D2_TOPK`,
`D3_BEST_EFFORT`; the default is `UNSPECIFIED`. It is meant to be paired with a verifier such as
[ZeroULP](https://github.com/SelfHostedSI/ZeroULP) (same text and logits across batch sizes and runs). It is a
**declaration by whoever creates the receipt**: not verified, not part of any hash, and `modelreceipt diff` reports a change
of it as a metadata change.

## Tamper tests: 8/8, named down to the tensor

On a synthetic two-shard model (17 tensors), each manipulation is detected by the model hash and `diff`; the table shows
what `diff` names. Every inclusion proof it prints verifies with `verify-proof` and with an independent Python verifier,
also under AddressSanitizer + UBSan. An unchanged copy gives `diff` exit 0.

| Manipulation | `diff` names |
| :--- | :--- |
| one flipped data bit in a weight | that tensor, `content` |
| a NaN planted in a scale | that tensor, `content`, plus a health FAIL (works without a reference receipt) |
| an Inf planted in a bias | that tensor, `content`, plus a health FAIL (works without a reference receipt) |
| a tensor renamed in the header | the old name `removed`, the new name `added` |
| a shape changed (same byte count) | that tensor, `shape` |
| a dtype changed (BF16 -> F16, same byte count) | that tensor, `dtype` |
| two shard files swapped | all 17 tensors, `moved` |
| one header padding byte changed (space -> tab) | no tensor: the shard and its `header_sha256`; the Merkle root is correctly unchanged |

The first release's table (flipped mantissa bit, zeroed scale block, file truncated by one byte, swapped same-size tensors)
is still part of the test suite. `make test` and `RELEASE_GATE.sh` run both tables.

With `--include-configs` the suite runs 10/10: the eight rows above plus a one-byte change in `chat_template.jinja` and a
one-byte injection into `tokenizer_config.json` with every shard unchanged. `diff` exits 3 and names exactly that file in
`tampered_configs`; `model_receipt_sha256` and `merkle_root_sha256` are unchanged, `bundle_merkle_root_sha256` changes, and
both inclusion proofs verify.

## Version 1.3: `--float-audit` and `modelreceipt probe`

`--float-audit` reads the same bytes the receipt hashes and classifies every stored 16-bit float of every `BF16` and
`F16` tensor in integer arithmetic only (the object file `build/float_audit.o` holds 0 floating-point instructions,
checked with `otool -tv`): zero, subnormal, normal, `inf`, `nan`, and a "high scale" class (biased exponent 253 or more).
It then looks for the row pattern published for the Weight2Shell attack: rows made almost entirely of the smallest
subnormal values, paired with a partner tensor that holds very large values. It reports counts only; it never changes
the receipt. Without `--float-audit` the receipt is byte-for-byte what version 1.2 prints. `U32` tensors (the packed 4-bit
weights of an MLX checkpoint) are skipped and counted.

```text
$ modelreceipt --merkle --include-configs --float-audit ~/models/qwen3-32b-mlx-4bit > receipt.json
$ modelreceipt --float-audit --parity shard.safetensors      # NEON and scalar scanner must agree byte for byte
$ modelreceipt probe                                          # which float paths of THIS machine flush subnormals?
```

![ModelReceipt 1.3 integer-only subnormal scan and M5 Ultra CPU vs Metal 4.1 probe](visuals/visual_18_modelreceipt_v13_weight2shell.png)

### Measured on the real 17.16 GiB model (Apple M5 Ultra, 16 threads, warm page cache)

`qwen3-32b-mlx-4bit`: 4 shards, 18,429,850,874 bytes, 1,607 tensors, `--merkle --include-configs`. One warm-up run, then 5
alternating pairs; the receipt is read from page cache, so this is a CPU-bound figure.

| | median of 5 | throughput | peak RSS |
|---|---|---|---|
| version 1.2 (archived binary) | 1.936 s | 8.87 GiB/s | 22.2 MiB |
| version 1.3 with `--float-audit` | 1.944 s | 8.83 GiB/s | 27.0 MiB |

Overhead of `--float-audit`: **+0.43 %** (limit 10 %). Without the flag, the 64-hex `model_receipt_sha256` is identical to
version 1.2 (`e2d9fc5f...`), and identical with the flag too: the audit is a separate section of the output.
The stripped binary is 139,456 bytes (limit 153,600) and links only `libSystem`.

What the audit found in that model: 1,157 `BF16` tensors classified (450 `scales`, 450 `biases`, 257 norms), 450 `U32`
tensors skipped, 1,024,472,064 stored values, of which 1,024,472,064 normal and **0** zero, **0** subnormal (`sub_pos` 0,
`sub_neg` 0, `sub_min` 0), **0** `inf`, **0** `nan`, **0** high-scale, 0 flagged rows, `warn_count` 0.

### `modelreceipt probe`: does this machine flush subnormals?

The probe multiplies a fixed vector of 4,096 BF16 subnormal pairs on each float path and counts exact results versus
flushed zeros. Three runs on the same machine gave the same `sha256`; `softfloat` was exact 4,096/4,096; the NEON path was
exact with `FPCR.FZ = 0` and returned 4,096 zeros with `FZ = 1`, after which `FPCR` was restored. The Metal part runs in the
separate helper `mr-metalprobe` (so the main binary stays free of frameworks):

| path (Apple M5 Ultra, Metal language version 4.1) | exact | flushed to zero |
|---|---|---|
| `softfloat` | 4,096 | 0 |
| `neon_f32_ist` (FZ off) | 4,096 | 0 |
| `neon_f32_fz1` (FZ on) | 0 | 4,096 |
| `neon_bf16` | 4,096 | 0 |
| `metal4_safe_bf16` | 0 | 4,096 |
| `metal4_safe_f32` | 0 | 4,096 |
| `metal4_fast_bf16` | 0 | 4,096 |
| `metal4_fast_f32` | 0 | 4,096 |

On this machine the Metal 4 kernels flush subnormal inputs to zero in every variant we built, including the one compiled
without fast math. The CPU NEON path does not, unless `FZ` is set. That is a property of this machine and this kernel, not
a finding about any model.

### Honest limits of version 1.3

* `--float-audit` sees stored bits only. It does not run the model and cannot say how a given inference stack treats
  those bits.
* A flagged row or a warning is a hint, not proof of a backdoor, and a clean result is not proof of safety. A behaviour
  test on the serving stack stays necessary.
* There is no public base rate or false-positive rate for these statistics. The 1 % row density, the exponent 253
  threshold and the `sub_min` rule are our proposals. The one measurement above is a single model (0 flagged rows) and
  is not a calibrated value.
* In a 4-bit checkpoint the weights are packed `U32` and are skipped. Only `scales`, `biases`, norms and other unquantised
  tensors are classified, so the numbers above say nothing about dequantised weights.
* `modelreceipt probe` measures this machine and this build only. Results from other hardware or software versions can
  differ; bit-equality across vendors is not an acceptance test of any kind.
* The overhead figure is for a warm page cache on one machine; a cold SSD read is limited by the disk, not the scan.

## What a receipt does not prove

* A receipt proves that these bytes are the bytes you expected (compare with a receipt from the publisher, or use
  `--expect`) and that the numbers are not obviously broken. It does **not** prove a model is safe, aligned or free of
  backdoors: a hostile model with valid weights has a valid receipt. For behaviour you need a behavioural check.
* Without a trusted reference receipt, only the structure and health findings are meaningful. A Merkle proof is only as
  good as the root you check it against.
* The speed-up comes from using many cores. On one thread V1.1 is not faster than the previous release, and the file hash
  of the largest shard limits how far more threads help (see above).
* Measured on Apple M5 Ultra only. The **portable** flavour (plain C99: scalar kernels, software SHA-256, POSIX I/O) is
  built and tested on ARM64 and produces byte-identical receipts there, but it is **not measured on x86**; on the whole model
  it needs 12.64 s with 16 threads (single run) against 1.97 s for the NEON flavour.
* Little-endian hosts only (all supported targets are).
* Version 1.2 limits: the throughput figures are for a warm page cache; reading from a cold SSD is slower and then the disk
  is the limit. `--include-configs` covers exactly the ten standard companion names listed above, not arbitrary files such as
  custom Python code (`modeling_*.py`) a loader might execute; extend the list or hash those files yourself. `tokenizer.model` (the SentencePiece binary format used by Llama, Gemma and Mistral) is not covered either; hash it yourself. A symbolic link under a weight-like name (`.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`, `.pickle`, `.gguf`, `.npz`, `.h5`, `.onnx`) is not followed and fails the bundle as `unsupported_format: symlink`. GGUF, pickle and
  ZIP files are only rejected, never parsed. One machine (Apple M5 Ultra) and one real model were measured; the 10/10 and
  4/4 results use the synthetic test models of the suite. Report a vulnerability as described in [`SECURITY.md`](SECURITY.md). How AI tooling was used is stated in [`AI_USE.md`](AI_USE.md).

## Build, test, release gate

```bash
make && make portable          # clang -std=c99 -Wall -Wextra -Werror -O3, 0 warnings
make test                      # python3 -B -W error -m unittest discover -s tests -v   (standard library only)
MR_SANITIZE=1 make test        # the same tests with every binary built under AddressSanitizer + UBSan
python3 -B tests/fuzz_sanitizers.py --cases 800                                  # sanitizer fuzzing
bash RELEASE_GATE.sh           # builds three binaries (NEON, portable, ASan+UBSan), runs every test, scans the repository
python3 -B benchmarks/bench_vs_python.py --binary build/modelreceipt --mib 32    # the Python comparison on data you generate
```

The gate runs the unit and differential tests, the 8/8 tamper tests, the `diff` tests, the `--salt` and
`--determinism-class` tests, the `--merkle` and `--threads` tests (independent Python Merkle tree, 0/1/2/3/17 tensors, every
proof, all 65,536 BF16 patterns, 8/8 named manipulations), the `--include-configs` tests (10/10 manipulations, symbolic
links, 4/4 GGUF / pickle / ZIP rejections), a byte-for-byte comparison of the three binaries, the
AddressSanitizer + UBSan run 800 sanitizer fuzz cases, the float-audit and probe tests, then checks hygiene (no private paths, no personal data, plain
ASCII, 0 `__pycache__`), the binary size (at most 153,600 bytes) and prints `RELEASE GATE: ALL GREEN` or fails. The tests
need Python 3.9+ and, optionally, NumPy for the benchmark script only.

Project files: [`src/`](src/) (C99 sources), [`tests/`](tests/), [`benchmarks/`](benchmarks/REPORT.md) (full measurement
report), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md), [`LICENSE`](LICENSE) (Apache-2.0), [`NOTICE`](NOTICE).

Author: Steven Kramp ([@SelfHostedSI](https://x.com/SelfHostedSI)).
