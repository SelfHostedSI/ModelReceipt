# Quantization Metadata Audit (`--quant-audit`)

`modelreceipt --quant-audit` adds a single-pass static scale and bias contract audit for affine-quantized `.safetensors` checkpoints. It is implemented in pure C99 (`src/quant_audit.c`) inside the zero-dependency `modelreceipt` binary (`139,680` bytes on macOS arm64, linking only `/usr/lib/libSystem.B.dylib`, well under the `153,600`-byte release-gate limit).

## CLI Usage

```text
modelreceipt --quant-audit [--quant-bits N] [--no-tensors] [--merkle] [--include-configs] <dir | shard.safetensors>
```

- `--quant-audit`: Pair every `<prefix>.scales` tensor with its `<prefix>.biases` tensor across all shards and emit a top-level `"quant_audit"` JSON object. The receipt `"modelreceipt"` version field becomes `"1.4"`. All cryptographic commitments (`model_receipt_sha256`, `merkle_root_sha256`, `bundle_merkle_root_sha256`) are unchanged.
- `--quant-bits N`: Optional integer bitwidth override in `[1, 32]` (requires `--quant-audit`).

### Bitwidth Resolution (`bits_source`)

1. `--quant-bits N` on the command line -> `"bits_source": "cli"`.
2. Companion `config.json` in the checkpoint directory (opened with `O_NOFOLLOW`, max 16 MiB), reading `quantization.bits` or `quantization_config.bits` in `[1, 32]` -> `"bits_source": "config_json"`.
3. Fallback when neither is available -> `bits = 4`, `"bits_source": "default_assumed"`.

## Supported Dtypes and Pairing Rules

`--quant-audit` supports `BF16`, `F16`, and `F32` scale and bias tensors (little-endian decoded via strict-aliasing-safe `memcpy` / IEEE bit decoding). Pairs are sorted byte-wise by `<prefix>` and assigned one of the following per-pair `status` strings:

- `"ok"`: Exactly one `.scales` and one `.biases` tensor with matching supported dtype and identical shape.
- `"unpaired_scales"` / `"unpaired_biases"`: Missing partner tensor for `<prefix>`.
- `"duplicate_tensor"`: More than one `.scales` or `.biases` tensor for `<prefix>`.
- `"unsupported_dtype"`: Either tensor uses a dtype outside `{BF16, F16, F32}`.
- `"dtype_mismatch"` / `"shape_mismatch"`: Partner tensors disagree on dtype or dimensions.

## JSON Output Fields

### Top-Level `"quant_audit"` Fields

| Field | Type | Description |
|---|---|---|
| `version` | string | Quant-audit schema version (`"1.0.0"`). |
| `scheme` | string | Audit scheme identifier (`"mr-quant-audit-v1"`). |
| `bits` | integer | Bitwidth used for boundary zero-point checks (`1..32`). |
| `bits_source` | string | `"cli"`, `"config_json"`, or `"default_assumed"`. |
| `pair_count` | uint64 | Count of valid `"ok"` `<prefix>.scales` / `<prefix>.biases` pairs. |
| `unpaired_count` | uint64 | Count of unpaired `.scales` or `.biases` tensors. |
| `mismatched_count` | uint64 | Count of duplicate, dtype-mismatched, or shape-mismatched pairs. |
| `unsupported_dtype_count` | uint64 | Count of pairs with unsupported dtype. |
| `scales_dtype_pairs` | object | Counts of `.scales` tensors by dtype: `{"bf16": N, "f16": N, "f32": N}`. |
| `biases_dtype_pairs` | object | Counts of `.biases` tensors by dtype: `{"bf16": N, "f16": N, "f32": N}`. |
| `bf16_metadata_bytes` | uint64 | Total raw byte size of all `BF16` `.scales` and `.biases` tensors. |
| `bf16_metadata_advisory` | bool | `true` when any `.scales` or `.biases` tensor uses `BF16`, else `false`. |
| `bf16_metadata_note` | string | Emitted only when `bf16_metadata_advisory` is `true`; explains that `BF16` affine metadata uses a 7-bit mantissa vs `FP16` 10-bit (64x coarser squared grid step at identical byte size). |
| `pairs` | array | Per-pair breakdown (`prefix`, `status`, `scales_tensor`, `biases_tensor`, `scales_shard`, `biases_shard`, `scales_dtype`, `biases_dtype`, plus all metric fields below). |

### Aggregate and Per-Pair Metric Fields

| Field | Type | Description |
|---|---|---|
| `n_groups` | uint64 | Total quantization groups across valid `"ok"` pairs. |
| `n_nonfinite_scales` | uint64 | Count of `NaN` or `Inf` scale elements. |
| `n_nonfinite_biases` | uint64 | Count of `NaN` or `Inf` bias elements. |
| `n_zero_scales` | uint64 | Count of finite scale elements equal to `0.0`. |
| `n_finite_nonzero_scales` | uint64 | Count of finite nonzero scale elements. |
| `n_zero_anchored` | uint64 | Finite nonzero elements where `|-bias / scale - round(-bias / scale)| < 1e-2`. |
| `n_boundary_z` | uint64 | Zero-anchored elements whose rounded integer zero-point `z` equals `0` or `(1 << bits) - 1`. |
| `n_neg_scales` | uint64 | Count of finite scale elements `< 0.0`. |
| `zero_anchor_frac` | number | `n_zero_anchored / n_finite_nonzero_scales` (`0` if denominator is `0`). |
| `boundary_z_frac` | number | `n_boundary_z / n_zero_anchored` (`0` if denominator is `0`). |
| `neg_scale_frac` | number | `n_neg_scales / n_finite_scales` (`0` if denominator is `0`). |
| `neg_scale_informational_lossless_relabeling` | bool | Always `true`. Documents that negative affine scales represent an exact lossless gauge relabeling `(-s, -b)` and are strictly informational (never a warning or failure). |
| `max_abs_scale` | number | Maximum `|scale|` across finite scale elements (`0` if none). |
| `max_abs_scale_tensor` | string / null | Name of the `.scales` tensor attaining `max_abs_scale`. |
| `max_abs_scale_index` | uint64 / null | Flat element index of `max_abs_scale` within `max_abs_scale_tensor`. |
| `p999_abs_scale` | number | 99.9th-percentile `|scale|` (exact sorted quantile up to `4096` samples, bounded log-octave histogram above). |
| `scale_p999_ratio` | number / null | `max_abs_scale / p999_abs_scale` (`null` when `p999_abs_scale == 0` and `max_abs_scale > 0`; `0` when `max_abs_scale == 0`). |
| `leverage_warning` | bool | `true` if `n_nonfinite_scales > 0`, `n_nonfinite_biases > 0`, or (`max_abs_scale > 1.0` and either `p999_abs_scale <= 0.0` or `max_abs_scale / p999_abs_scale > 50.0`). Aggregate `leverage_warning` is `true` if the aggregate or any single pair triggers. |

## Exit Codes (`modelreceipt`)

`--quant-audit` preserves the standard `modelreceipt` exit-code contract:

- `0`: `OK` or `WARN` (all read shards valid and finite; includes checkpoints where `leverage_warning` or `bf16_metadata_advisory` is `true` on finite scales).
- `1`: CLI usage error (for example `--quant-bits` without `--quant-audit`, out-of-range bitwidth, or missing path).
- `2`: Structural, I/O, or memory error (corrupt `.safetensors` header/offsets, unsupported GGUF/pickle/ZIP format, or symlinked companion file).
- `3`: `--expect` hash mismatch.
- `5`: Health `FAIL` (`NaN` or `Inf` detected anywhere in shard tensors, including non-finite scales or biases).

Because finite scale explosions (`leverage_warning: true`) are structurally valid floats, `modelreceipt` exits `0` and records `leverage_warning: true` in JSON so downstream release gates can fail closed.

## Connection to Live `+/-BOS` Probing in `ZeroULP`

Static weight/scale auditing (Tier A) and live `+/-BOS` double-dissociation probing (`zeroulp.quant_audit`, Tier B) cover complementary failure modes:

- **Tier A (`modelreceipt --quant-audit`)** inspects every `.scales` and `.biases` group on disk for `NaN`/`Inf`, extreme scale-leverage outliers (`leverage_warning`), `BF16` metadata precision (`bf16_metadata_advisory`), and cryptographic checkpoint identity (`merkle_root_sha256` / `bundle_merkle_root_sha256`), without running inference.
- **Tier B (`python3 -m zeroulp.quant_audit`)** probes a running local `/v1/completions` server with paired `+BOS` and `no-BOS` prompts to catch calibration seesaw collapse (`FAIL_BOS_SEESAW`), MCQ flips, greedy repetition loops, and `chat_template.jinja` / `tokenizer_config.json` BOS mismatches.
- **Unified Release Certificate (`python3 -m zeroulp.release_cert`)** invokes or ingests both tiers, cross-binds them via `bundle_merkle_root_sha256` / `merkle_root_sha256`, exits `3` (`FAIL`) whenever `leverage_warning: true` (even if Tier B passes), and passes (`0`) when both tiers are clean while treating `bf16_metadata_advisory` and `neg_scale_frac` (`neg_scale_informational_lossless_relabeling: true`) as non-warning telemetry.
