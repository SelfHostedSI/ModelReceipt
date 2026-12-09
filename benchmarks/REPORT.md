# Measurement report (reference run)

Machine: Apple M5 Ultra, 36 cores. Compiler: Apple clang 21.0.0, `clang -std=c99 -Wall -Wextra -Werror -O3`, 0 warnings.
Python 3.13 with NumPy 2.5 for the baselines. The model files were only read, never modified (all four shard hashes were
re-checked after the run). All hashes and timings below come from the raw results of that run; the model is a local 4-bit
MLX copy of Qwen3-32B and is not part of this repository.

## 1. Whole model

| | |
| :--- | :--- |
| Size | 18,429,850,874 bytes = 17.16 GiB in 4 shards, 1,607 tensors (1,157 BF16, 450 U32), 900 scale / bias tensors |
| 4 threads | 5.06 s, 3.39 GiB/s, peak memory 22.0 MiB (3 runs, bit-identical receipt and output) |
| 1 thread | 16.48 s, 1.04 GiB/s, peak memory 8.77 MiB, same receipt |
| Model receipt SHA-256 | `e2d9fc5fec56df53914d69e770e9254f8091b619df6abafa856da079564a8509` (format 1.0) |
| Shard hashes | all 4 equal `hashlib.sha256` over the whole file |
| Index check | 1,607 of 1,607 tensors in `model.safetensors.index.json`, in the right shard, `total_size` matches |
| Health of the 900 scales and biases | 0 NaN, 0 Inf, 0 subnormal, 0 zero values, longest zero run 0 |
| Status | `OK`, 0 findings |

## 2. Correctness against independent references

The references are written from the receipt specification, not from the C code: a naive pure-Python implementation and a
NumPy implementation. 12 synthetic models (invented values, with planted NaN / Inf / subnormals / zero runs, odd chunk
borders, multi-byte names) and a real 53,106,945-byte excerpt (16 tensors): **0 differences in 2,724 compared fields**, with
the NEON flavour, with the software-SHA flavour, with 1 and 4 threads, with chunk sizes from 4 KiB, and under ASan + UBSan.
The AddressSanitizer binary also ran the whole 17.16 GiB model (6.59 s, receipt identical, 0 reports) and 400 fuzzed
headers (399 rejected cleanly with exit code 2, 1 valid, 0 sanitizer reports).

## 3. Speed against Python

Same work in every row: SHA-256 of every tensor and of the file plus all health statistics. A real 267.5 MiB excerpt
(25 tensors), one block, median of 3 runs, warm cache.

| Implementation | median | MiB/s | modelreceipt is |
| :--- | ---: | ---: | ---: |
| modelreceipt (C99 + NEON, 1 block) | 0.254 s (0.250 s on the naive scope) | 1,051 | 1.00x |
| NumPy + `hashlib` | 0.381 s | 702 | **1.50x** faster |
| optimised pure Python (`Counter`) | 4.32 s | 62 | **17.0x** faster |
| naive pure Python (written from the specification) | 16.67 s | 16 | **66.6x** faster |
| `hashlib.sha256` only (no statistics) | 0.178 s | 1,503 | 0.70x (hash only, not like for like) |

All implementations return the same values as the C binary. The naive baseline is deliberately straightforward Python;
NumPy and the `Counter` variant are the stronger ones. `benchmarks/bench_vs_python.py` runs the same comparison on
synthetic data of any size.

## 4. Tamper detection

Eight silent manipulations, injected into a copy of a real excerpt and into synthetic shards, plus an unchanged copy as
the positive control: 8 of 8 detected in both, 0 false alarms, 0.003 to 0.053 s each. NaN, Inf and a zeroed scale block are
found twice (hash and health check) and need no reference receipt; a truncated file fails the structure check.

## 5. Version 1.1: parallel scheduling, NEON BF16 audit, tensor Merkle tree

Same machine, warm page cache, nothing else under load. Every whole-model number is the median of 5 runs after 2 warm-up
runs, timed with `CLOCK_MONOTONIC` around the whole process (start, read, JSON output); peak memory from `/usr/bin/time -l`,
maximum over the 5 runs. The previous release was rebuilt from its sources and measured in the same session.

| Whole model, 17.16 GiB | median | GiB/s | peak memory | 5 runs (s) |
| :--- | ---: | ---: | ---: | :--- |
| previous release, 4 threads | 5.020 s | 3.42 | 22.2 MiB | 5.016, 5.023, 5.038, 5.016, 5.020 |
| version 1.1, 16 threads | **1.966 s** | **8.73** | 21.9 MiB | 1.965, 1.957, 1.971, 1.970, 1.966 |
| version 1.1, 16 threads, `--merkle` | **1.965 s** | **8.74** | 22.1 MiB | 1.981, 1.960, 1.961, 1.970, 1.965 |

* Receipt without `--merkle`: byte-for-byte identical to the previous release; model hash
  `e2d9fc5fec56df53914d69e770e9254f8091b619df6abafa856da079564a8509` as in section 1.
* `--merkle`: root `c7a0a0da43afea1e18515419d6bb65905c1ac6148c7f5579a53d8f0a1ef7d4b8` over 1,607 leaves, equal to an
  independent Python recomputation; the whole receipt is byte-identical for 1, 2, 4, 8 and 16 threads, `--no-neon`, and
  the portable build on 4 and 16 threads (single runs: 1 / 2 / 4 / 8 / 16 threads 17.16 / 8.67 / 4.47 / 2.29 / 1.97 s;
  portable 22.95 s on 4 and 12.64 s on 16 threads).
* BF16 health audit alone (`mr_audit`, one thread, no hashing), 256 MiB of synthetic BF16 values with planted NaN, Inf,
  subnormals and zero runs, median of 5 after one warm-up: NEON 0.0294 s, scalar C 0.425 s, optimised pure Python
  (`Counter`) 8.02 s, naive pure Python 12.18 s (one run). Identical counts and min / max in all four.
* All 65,536 BF16 bit patterns at start offsets 0 to 15 and 22 lengths, plus sliding windows: 1,713 comparisons, 0
  differences between the NEON and the scalar kernels.
* 43 unit tests pass, and pass again with every binary built under AddressSanitizer + UBSan; 520 fuzz cases
  (`tests/fuzz_sanitizers.py`, seed 20261201): 0 sanitizer reports, 0 unexpected exit codes.
* Binary 106,096 bytes, linked only against the system C library; 0 compiler warnings for all three flavours.

## 6. Version 1.1 additions before the parallel scheduler

Added after the reference run: `modelreceipt diff`, `--salt` / `--salt-file`, `--determinism-class`, a plain-C99 portable
flavour (`-DMR_PORTABLE`), receipt format 1.1 (additive). Binary size grew from 53 KB to 71 KB. Throughput did not change
(64 MiB synthetic shard, one thread: 0.063 s before and after); the portable flavour needs 0.35 s for the same shard. The
36 tests of the repository and the release gate cover the additions; the whole-model measurement is repeated for version 1.1 in section 5.
