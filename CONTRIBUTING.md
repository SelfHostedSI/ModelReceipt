# Contributing to ModelReceipt

Thank you for helping improve ModelReceipt. Every claim, benchmark, and bug fix in this repository rests on reproducible measurements and strict C99 hygiene.

## Build and test

```bash
make && make portable          # builds with clang -std=c99 -Wall -Wextra -Werror (0 warnings)
make test                      # stdlib Python unit and differential tests
MR_SANITIZE=1 make test        # full test suite under AddressSanitizer + UBSan
bash RELEASE_GATE.sh           # full release gate (builds, sanitizers, fuzzing, hygiene, binary size)
```

Requirements: a C99 compiler (`clang` or `gcc`), POSIX threads, and Python 3.9+ (standard library only). Keep the `modelreceipt` binary free of external runtime dependencies beyond the system C library (`libSystem` on macOS, `libc` / `libpthread` on Linux).

## Pull request checklist

1. English only and plain ASCII in source, comments, documentation, and commit messages.
2. Zero warnings under `clang -std=c99 -Wall -Wextra -Werror` across both NEON and `-DMR_PORTABLE` builds.
3. No private paths, personal data, host names, or internal project codes. Run `bash RELEASE_GATE.sh` before submitting.
4. New behavior requires unit/differential tests (including negative or hostile-input cases where applicable) that pass under `MR_SANITIZE=1 make test`.
5. Keep stated limits honest: if a measurement covers one chip, warm page cache, or synthetic shards, state that scope clearly.
6. If you used AI-assisted tooling when preparing your contribution, open disclosure is encouraged (see [AI_USE.md](AI_USE.md)); all submitted code and claims remain your responsibility and must be backed by deterministic tests.

## Security issues

Do **not** open a public issue for a vulnerability. Follow the private reporting process in [SECURITY.md](SECURITY.md).

## License

By contributing, you agree that your contributions are licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE)).
