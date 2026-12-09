# Security Policy

## Scope

ModelReceipt reads files you point it at and writes JSON to standard output. It never opens a network connection, never
writes to the files it reads (they are opened read-only) and never executes model code (only the `probe` subcommand spawns
the optional `mr-metalprobe` helper binary when present). The parts worth attacking are:

* the safetensors header parser and the receipt JSON parser used by `modelreceipt diff`, which must reject hostile input
  without crashing (the test suite runs them under AddressSanitizer + UBSan);
* the salted commitments (`--salt`), see the README for exactly what a salt does and does not hide.

* `--float-audit`, which classifies the 16-bit values of BF16 / F16 tensors with integer operations only (no
  floating-point instruction) and reads the partner tensor of a `gate_proj` through a second read-only `mmap`. It must
  survive truncated or lying headers, overflowing shapes and offsets, and hostile tensor data without crashing; the fuzz
  suite `tests/fuzz_float_audit.py` runs it under AddressSanitizer + UBSan. A `WARN` is a static bit finding, never a
  verdict, and never changes the exit code;
* `modelreceipt probe`, which runs a fixed 4,096-value test on this machine and, when the helper `mr-metalprobe` is found
  (next to the binary or via `MR_METALPROBE`), starts it as a child process and parses its single JSON line. The helper
  links Metal and Foundation, the main binary links only libSystem. Its output is treated as untrusted data, and a missing,
  failing or garbled helper only turns the Metal part into `"status":"unavailable"`.

Treat the contents of a model directory and of a receipt file as untrusted data.

Symlink policy, on purpose: shard files (`*.safetensors`) follow symbolic links, because Hugging Face cache layouts store
every shard as a link into a blob directory. Companion configs (`--include-configs`) are opened with
`O_NOFOLLOW | O_NONBLOCK` and strictly reject symlinks and FIFOs, and a link under a weight-like name fails closed as
`unsupported_format: symlink`.

## Reporting a vulnerability

Please do **not** open a public issue for a security problem. Report it privately through a GitHub Security Advisory
on this repository ("Security" tab, then "Report a vulnerability").

Include what you found, how to reproduce it and the affected version. We aim to acknowledge reports within 7 days.

## Supported versions

Only the latest release on the default branch receives fixes.

## Not a vulnerability

* A receipt does not prove that a model is safe or free of backdoors; it proves that the bytes are the bytes you
  expected, and it reports numeric health problems. See "What a receipt does not prove" in the README.
* `--salt` on the command line is visible to other local users in the process list; use `--salt-file` if that matters.
