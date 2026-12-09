#!/usr/bin/env bash
# ModelReceipt release gate. Exit code 0 only when every step passes.
#
#   bash RELEASE_GATE.sh
#
# Needs: clang (C99) and python3 (3.9 or newer, standard library only) on PATH, and a POSIX shell. On Apple silicon it also
# checks the NEON and ARMv8 SHA-256 flavour; elsewhere it builds and checks the portable flavour only.
#
# Steps
#   1  required files, Apache-2.0 license
#   2  build modelreceipt (-O2, stripped, as `make` does), modelreceipt_portable and modelreceipt_asan with
#      `clang -std=c99 -Wall -Wextra -Werror`, plus float_audit.o (two optimisation levels) and, on macOS, mr-metalprobe
#      (the compiler output must be EMPTY: 0 warnings)
#   2b float_audit.o holds 0 floating-point / BF16 instructions (`otool -tv`, both objects)
#   3  all unit tests (python3 -B -W error -m unittest discover -s tests)
#   4  differential tests: C output == independent Python reference, odd chunk sizes, broken headers, SHA-256 block edges
#   5  tamper tests: 8/8 injected silent manipulations detected, 0 false alarms on the unchanged control
#   6  diff tests: identical receipts -> exit 0, tampered -> exit 3, salts, added / removed / moved tensors, hostile input
#   7  --salt tests: another salt -> another commitment for every hash, no raw salt in the output, reference equality
#   8  --determinism-class tests
#   9  --merkle and --threads tests: tensor Merkle tree == independent Python tree for 1/2/4/8/16 threads, NEON and portable,
#      0/1/2/3/17 tensors, every inclusion proof, all 65,536 BF16 bit patterns, 8/8 manipulations named by tensor
#   9b --include-configs tests: config hashes and bundle tree == independent Python reference for 1/2/4/8/16 threads, NEON,
#      portable and asan; 10/10 manipulations (8 tensor + 2 companion files, shards unchanged) localised with verified
#      proofs; symbolic links / directories / FIFOs fail closed; 4/4 GGUF / pickle / ZIP files rejected as unsupported_format
#  10  command-line smoke test of the three binaries: byte-identical receipts (also with --merkle on 1, 4 and 16 threads and
#      with --merkle --include-configs), diff exit codes 0 and 3, salted receipts, proof / verify-proof exit codes (also for
#      config:<file>), GGUF and pickle files exit 2
#  11  AddressSanitizer + UBSan run over the same smoke test (the asan binary is one of the three)
#  12  sanitizer fuzzing: 800 random cases (damaged headers, receipts and proofs, Merkle edge cases, BF16 data, random and
#      hostile companion files, damaged bundle receipts and config proofs, GGUF / ZIP / pickle magics) under ASan + UBSan
#  12b float-audit tests under -W error (class counts, Weight2Shell pattern, 200 random buffers, probe) and
#      `fuzz_float_audit.py --quick` (200 cases under ASan + UBSan, 0 failures)
#  12c `modelreceipt probe` determinism: 2/2 identical sha256, softfloat exact 4096/4096
#  13  hygiene: no private path, no e-mail address, no internal marker, no German text, no
#      non-ASCII character, no AI-tool names, no PII-like numbers, no example-suffix file; README carries every headline number
#  14  dependencies (otool -L: only libSystem) and size of the binary (at most 153,600 bytes = 150 KiB); 0 __pycache__, 0 .pyc, 0 .DS_Store (checked last)
#
# The word lists in this file are ROT13-encoded on purpose: the gate scans itself and must not contain them in clear text.
# This script never deletes anything; its scratch directory lives in $TMPDIR and is left to the operating system.

set -u
cd "$(dirname "$0")" || exit 2
XS=XX   # the mktemp template is assembled from parts so that this file contains no draft-marker look-alike
SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/modelreceipt_gate.${XS}${XS}${XS}") || exit 2
export PYTHONDONTWRITEBYTECODE=1
B="$SCRATCH/bin"
mkdir -p "$B"

ROWFILE="$SCRATCH/rows.txt"
: >"$ROWFILE"
FAILED=0
record() {   # name status detail
  printf '%-30s %-5s %s\n' "$1" "$2" "$3" >>"$ROWFILE"
  if [ "$2" = "FAIL" ]; then FAILED=1; fi
}
mrun() {   # flavour args... : run one of the three binaries (always with a literal command word)
  local f=$1; shift
  case "$f" in
    modelreceipt) (cd "$B" && ./modelreceipt "$@") ;;
    modelreceipt_portable) (cd "$B" && ./modelreceipt_portable "$@") ;;
    modelreceipt_asan) (cd "$B" && ./modelreceipt_asan "$@") ;;
  esac
}
rot13() { tr 'A-Za-z' 'N-ZA-Mn-za-m'; }
text_files() { find . -type f ! -path './.git/*' ! -path './build/*' ! -name '*.png' ! -name '.DS_Store' | sort; }

# ------------------------------------------------------------------ 1 required files
MISSING=""
for f in LICENSE NOTICE SECURITY.md README.md Makefile RELEASE_GATE.sh .gitignore src/modelreceipt.c src/modelreceipt.h \
         src/modelreceipt_main.c src/float_audit.c src/float_audit.h src/mr_probe.c src/mr_probe.h src/mr_metalprobe.m \
         tests/test_modelreceipt.py tests/test_merkle_threads.py tests/test_configs.py tests/test_float_audit.py \
         tests/fuzz_sanitizers.py tests/fuzz_float_audit.py tests/mr_ref.py \
         tests/make_synth.py benchmarks/REPORT.md \
         benchmarks/bench_vs_python.py; do
  [ -f "$f" ] || MISSING="$MISSING $f"
done
if [ -z "$MISSING" ] && grep -q "Apache License" LICENSE && grep -q "Version 2.0, January 2004" LICENSE \
   && grep -q "SPDX-License-Identifier: Apache-2.0" src/modelreceipt.c; then
  record "required files + license" PASS "all present, Apache-2.0"
else
  record "required files + license" FAIL "missing:$MISSING"
fi

# ------------------------------------------------------------------ 2 build, 0 warnings
# (the three builds are spelled out so that every command word in this file is a literal one)
BUILD_OK=1
check_build() {   # name : the compiler output must be empty
  if [ ! -f "$B/$1" ] || [ -s "$SCRATCH/build_$1.log" ]; then
    cat "$SCRATCH/build_$1.log" 2>/dev/null
    BUILD_OK=0
  fi
}
clang -std=c99 -Wall -Wextra -Werror -O2 -fno-unroll-loops -o "$B/modelreceipt" src/modelreceipt.c src/modelreceipt_main.c -lpthread >"$SCRATCH/build_modelreceipt.log" 2>&1 || BUILD_OK=0
strip -x "$B/modelreceipt" >>"$SCRATCH/build_modelreceipt.log" 2>&1 || BUILD_OK=0
check_build modelreceipt
clang -std=c99 -Wall -Wextra -Werror -O3 -c -o "$B/float_audit_O3.o" src/float_audit.c >"$SCRATCH/build_float_audit_O3.o.log" 2>&1 || BUILD_OK=0
check_build float_audit_O3.o
clang -std=c99 -Wall -Wextra -Werror -O2 -fno-unroll-loops -c -o "$B/float_audit_O2.o" src/float_audit.c >"$SCRATCH/build_float_audit_O2.o.log" 2>&1 || BUILD_OK=0
check_build float_audit_O2.o
if [ "$(uname -s)" = "Darwin" ]; then
  clang -O2 -fobjc-arc -Wall -Wextra -Werror -o "$B/mr-metalprobe" src/mr_metalprobe.m -framework Metal -framework Foundation >"$SCRATCH/build_mr-metalprobe.log" 2>&1 || BUILD_OK=0
  check_build mr-metalprobe
fi
clang -std=c99 -Wall -Wextra -Werror -O3 -DMR_PORTABLE -o "$B/modelreceipt_portable" src/modelreceipt.c src/modelreceipt_main.c -lpthread >"$SCRATCH/build_modelreceipt_portable.log" 2>&1 || BUILD_OK=0
check_build modelreceipt_portable
clang -std=c99 -Wall -Wextra -Werror -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -o "$B/modelreceipt_asan" src/modelreceipt.c src/modelreceipt_main.c -lpthread >"$SCRATCH/build_modelreceipt_asan.log" 2>&1 || BUILD_OK=0
check_build modelreceipt_asan
if [ $BUILD_OK -eq 1 ]; then
  record "build, 0 warnings" PASS "modelreceipt, modelreceipt_portable, modelreceipt_asan, float_audit.o, mr-metalprobe: clang -std=c99 -Wall -Wextra -Werror"
else
  record "build, 0 warnings" FAIL "see compiler output above"
fi

# ------------------------------------------------------------------ 2b float_audit.o: no floating-point / BF16 instruction
mnemonics() {   # object file : one instruction mnemonic per line (literal command words only)
  if command -v otool >/dev/null 2>&1; then
    otool -tv "$1" | awk -F'[ \t]+' 'NF >= 3 && $1 ~ /^[0-9a-f]+$/ { print $2 }'
  else
    objdump -d "$1" | awk -F'\t' '$3 != "" { split($3, a, " "); print a[1] }'
  fi
}
fp_free() {
  local o n tot=0
  command -v otool >/dev/null 2>&1 || command -v objdump >/dev/null 2>&1 || { echo "no otool / objdump"; return 1; }
  for o in "$B/float_audit_O3.o" "$B/float_audit_O2.o"; do
    # arm64 mnemonics of the FP family: f* (fadd, fmov, fcvt ...), scvtf, ucvtf and the BF16 set (bfcvt, bfdot, bfmmla, bfmla ...)
    n=$(mnemonics "$o" | grep -ciE '^(f[a-z0-9]+|scvtf|ucvtf|bf(cvt|dot|mmla|mla|mlal|mopa|add|sub|mul|max|min|clamp))(\.|$)')
    echo "$(basename "$o"): $n floating-point / BF16 instructions"
    tot=$((tot + n))
  done
  [ "$tot" -eq 0 ]
}
if [ $BUILD_OK -eq 1 ] && fp_free >"$SCRATCH/fp.log" 2>&1; then
  record "float_audit.o FP-free" PASS "0 floating-point / BF16 instructions (otool -tv, -O3 and -O2 objects)"
else
  cat "$SCRATCH/fp.log" 2>/dev/null
  record "float_audit.o FP-free" FAIL "floating-point or BF16 instruction found, or no disassembler"
fi

# ------------------------------------------------------------------ 3..9 python test groups
unit() {   # name target... ; ok when unittest says OK
  local name=$1; shift
  if python3 -B -W error -m unittest "$@" >"$SCRATCH/unit.log" 2>&1; then
    local n
    n=$(grep -E '^Ran [0-9]+ test' "$SCRATCH/unit.log" | tail -1 | sed 's/^Ran \([0-9]*\) test.*/\1/')
    record "$name" PASS "$n tests OK"
  else
    tail -25 "$SCRATCH/unit.log"
    record "$name" FAIL "unittest failed, see output above"
  fi
}
if [ $BUILD_OK -eq 1 ]; then
  unit "all unit tests" discover -s tests
  unit "differential tests" tests.test_modelreceipt.Build tests.test_modelreceipt.Differential tests.test_modelreceipt.Sha256Edges \
       tests.test_modelreceipt.BrokenHeaders tests.test_modelreceipt.ExitCodes
  unit "tamper tests (8/8)" tests.test_modelreceipt.Tamper
  unit "diff tests" tests.test_modelreceipt.Diff
  unit "--salt tests" tests.test_modelreceipt.Salt
  unit "--determinism-class tests" tests.test_modelreceipt.DeterminismClass
  unit "--merkle + --threads tests" tests.test_merkle_threads
  unit "--include-configs tests (10/10)" tests.test_configs
  MR_TEST_METALPROBE="$B/mr-metalprobe" unit "float-audit tests (-W error)" tests.test_float_audit
else
  for n in "all unit tests" "differential tests" "tamper tests (8/8)" "diff tests" "--salt tests" "--determinism-class tests" \
           "--merkle + --threads tests" "--include-configs tests (10/10)" "float-audit tests (-W error)"; do
    record "$n" FAIL "not run: build failed"
  done
fi

# ------------------------------------------------------------------ 10 + 11 command-line smoke test of all three binaries
SALT_A=00112233445566778899aabbccddeeff
SALT_B=ffeeddccbbaa99887766554433221100
smoke() {
  local D="$SCRATCH/model" T="$SCRATCH/model_tampered" rc flavour k f h salt_id
  python3 -B tests/make_synth.py "$D" --tampered "$T" || { echo "cannot create the synthetic model"; return 1; }
  local C="$SCRATCH/model_configs" CT="$SCRATCH/model_configs_tampered"
  mkdir -p "$C" "$CT" "$SCRATCH/formats"
  cp "$D"/* "$C"/ && cp "$D"/* "$CT"/ || { echo "cannot copy the synthetic model"; return 1; }
  printf '{"model_type":"demo","hidden_size":64}' >"$C/config.json"
  printf '{"temperature":0.6}' >"$C/generation_config.json"
  printf '{%% for m in messages %%}{{ m.content }}{%% endfor %%}' >"$C/chat_template.jinja"
  cp "$C/config.json" "$C/generation_config.json" "$CT"/
  printf '{%% for m in messages %%}{{ m.contenT }}{%% endfor %%}' >"$CT/chat_template.jinja"
  printf 'GGUF\003\000\000\000\000\000\000\000' >"$SCRATCH/formats/model.gguf"
  printf '\200\002}q\000.' >"$SCRATCH/formats/legacy.pt"
  salt_id=$(python3 -B -c "import hashlib;print(hashlib.sha256(bytes.fromhex('$SALT_A')).hexdigest())")
  for flavour in modelreceipt modelreceipt_portable modelreceipt_asan; do
    mrun "$flavour" "$D" >"$SCRATCH/$flavour.base.json" 2>"$SCRATCH/$flavour.err"; rc=$?
    # the synthetic model carries NaN / Inf on purpose: health FAIL is exit code 5
    [ $rc -eq 5 ] || { echo "$flavour: expected exit 5 on the synthetic model, got $rc"; return 1; }
    [ ! -s "$SCRATCH/$flavour.err" ] || { echo "$flavour wrote to stderr:"; cat "$SCRATCH/$flavour.err"; return 1; }
    mrun "$flavour" --salt $SALT_A --determinism-class D0 "$D" >"$SCRATCH/$flavour.salt_a.json" 2>/dev/null
    mrun "$flavour" --salt $SALT_B --determinism-class D0 "$D" >"$SCRATCH/$flavour.salt_b.json" 2>/dev/null
    mrun "$flavour" "$T" >"$SCRATCH/$flavour.tampered.json" 2>/dev/null
    # diff: identical -> 0, tampered -> 3, different salts -> 3, bad input -> 2
    mrun "$flavour" diff "$SCRATCH/$flavour.base.json" "$SCRATCH/$flavour.base.json" >"$SCRATCH/$flavour.diff_same.json"; rc=$?
    [ $rc -eq 0 ] || { echo "$flavour: diff of identical receipts exited $rc, expected 0"; return 1; }
    mrun "$flavour" diff "$SCRATCH/$flavour.base.json" "$SCRATCH/$flavour.tampered.json" >"$SCRATCH/$flavour.diff_tamper.json"; rc=$?
    [ $rc -eq 3 ] || { echo "$flavour: diff of a tampered receipt exited $rc, expected 3"; return 1; }
    mrun "$flavour" diff "$SCRATCH/$flavour.salt_a.json" "$SCRATCH/$flavour.salt_b.json" >"$SCRATCH/$flavour.diff_salt.json"; rc=$?
    [ $rc -eq 3 ] || { echo "$flavour: diff across salts exited $rc, expected 3"; return 1; }
    mrun "$flavour" diff "$SCRATCH/$flavour.base.json" "$SCRATCH/nonexistent.json" >/dev/null 2>&1; rc=$?
    [ $rc -eq 2 ] || { echo "$flavour: diff against a missing file exited $rc, expected 2"; return 1; }
    grep -q '"identical":true' "$SCRATCH/$flavour.diff_same.json" || { echo "$flavour: identical flag missing"; return 1; }
    grep -q '"q.weight"' "$SCRATCH/$flavour.diff_tamper.json" || { echo "$flavour: the tampered tensor is not named"; return 1; }
    grep -q '"comparable":false' "$SCRATCH/$flavour.diff_salt.json" || { echo "$flavour: salts must be reported as not comparable"; return 1; }
    # salt: another salt -> another commitment, no raw salt anywhere, the salt id is the SHA-256 of the salt
    cmp -s "$SCRATCH/$flavour.salt_a.json" "$SCRATCH/$flavour.salt_b.json" && { echo "$flavour: two salts gave the same receipt"; return 1; }
    cmp -s "$SCRATCH/$flavour.salt_a.json" "$SCRATCH/$flavour.base.json" && { echo "$flavour: a salted receipt equals the plain one"; return 1; }
    for f in "$SCRATCH/$flavour.salt_a.json" "$SCRATCH/$flavour.diff_salt.json"; do
      grep -qi "$SALT_A" "$f" && { echo "$flavour: the raw salt leaked into $(basename "$f")"; return 1; }
      grep -qi "$SALT_B" "$f" && { echo "$flavour: the raw salt leaked into $(basename "$f")"; return 1; }
    done
    grep -q '"salted":true' "$SCRATCH/$flavour.salt_a.json" && grep -q '"determinism_class":"D0_BIT_EXACT"' "$SCRATCH/$flavour.salt_a.json" \
      || { echo "$flavour: salted / determinism_class fields missing"; return 1; }
    grep -q "\"salt_sha256\":\"$salt_id\"" "$SCRATCH/$flavour.salt_a.json" || { echo "$flavour: salt_sha256 is not the SHA-256 of the salt"; return 1; }
    # a salted run exposes none of the plain content hashes
    for h in $(grep -o '"sha256":"[0-9a-f]*"' "$SCRATCH/$flavour.base.json" | head -5 | sed 's/.*:"\(.*\)"/\1/'); do
      grep -q "$h" "$SCRATCH/$flavour.salt_a.json" && { echo "$flavour: an unsalted tensor hash survived in the salted receipt"; return 1; }
    done
    # --merkle on 1, 4 and 16 threads; proof and verify-proof exit codes
    for k in 1 4 16; do
      mrun "$flavour" --merkle --threads $k "$D" >"$SCRATCH/$flavour.merkle_t$k.json" 2>"$SCRATCH/$flavour.merkle.err"; rc=$?
      [ $rc -eq 5 ] || { echo "$flavour --merkle --threads $k: expected exit 5, got $rc"; return 1; }
      [ ! -s "$SCRATCH/$flavour.merkle.err" ] || { echo "$flavour --merkle wrote to stderr:"; cat "$SCRATCH/$flavour.merkle.err"; return 1; }
      cmp -s "$SCRATCH/$flavour.merkle_t1.json" "$SCRATCH/$flavour.merkle_t$k.json" || { echo "$flavour: --merkle differs between 1 and $k threads"; return 1; }
    done
    grep -q '"merkle_root_sha256":"[0-9a-f]\{64\}"' "$SCRATCH/$flavour.merkle_t1.json" || { echo "$flavour: merkle_root_sha256 missing"; return 1; }
    mrun "$flavour" proof "$SCRATCH/$flavour.merkle_t1.json" q.weight >"$SCRATCH/$flavour.proof.json"; rc=$?
    [ $rc -eq 0 ] || { echo "$flavour: proof exited $rc, expected 0"; return 1; }
    mrun "$flavour" verify-proof "$SCRATCH/$flavour.proof.json" >/dev/null; rc=$?
    [ $rc -eq 0 ] || { echo "$flavour: verify-proof of a valid proof exited $rc, expected 0"; return 1; }
    mrun "$flavour" verify-proof --root "$(printf '%064d' 0)" "$SCRATCH/$flavour.proof.json" >/dev/null; rc=$?
    [ $rc -eq 3 ] || { echo "$flavour: verify-proof against a wrong root exited $rc, expected 3"; return 1; }
    # --include-configs: the bundle tree, a 1-byte change in chat_template.jinja, config proofs, fail-closed formats
    for k in 1 16; do
      mrun "$flavour" --merkle --include-configs --threads $k "$C" >"$SCRATCH/$flavour.bundle_t$k.json" 2>/dev/null; rc=$?
      [ $rc -eq 5 ] || { echo "$flavour --include-configs --threads $k: expected exit 5, got $rc"; return 1; }
      cmp -s "$SCRATCH/$flavour.bundle_t1.json" "$SCRATCH/$flavour.bundle_t$k.json" || { echo "$flavour: bundle differs between 1 and $k threads"; return 1; }
    done
    grep -q '"bundle_merkle_root_sha256":"[0-9a-f]\{64\}"' "$SCRATCH/$flavour.bundle_t1.json" || { echo "$flavour: bundle root missing"; return 1; }
    troot=$(grep -o '"merkle_root_sha256":"[0-9a-f]*"' "$SCRATCH/$flavour.merkle_t1.json")
    broot=$(grep -o '"merkle_root_sha256":"[0-9a-f]*"' "$SCRATCH/$flavour.bundle_t1.json")
    [ -n "$troot" ] && [ "$troot" = "$broot" ] || { echo "$flavour: --include-configs changed merkle_root_sha256"; return 1; }
    mrun "$flavour" --merkle --include-configs "$CT" >"$SCRATCH/$flavour.bundle_tampered.json" 2>/dev/null
    mrun "$flavour" diff "$SCRATCH/$flavour.bundle_t1.json" "$SCRATCH/$flavour.bundle_tampered.json" >"$SCRATCH/$flavour.diff_bundle.json"; rc=$?
    [ $rc -eq 3 ] || { echo "$flavour: diff of a tampered chat template exited $rc, expected 3"; return 1; }
    grep -q '"tampered_configs":\[{"name":"chat_template.jinja"' "$SCRATCH/$flavour.diff_bundle.json" || { echo "$flavour: the tampered template is not named"; return 1; }
    grep -q '"verify_merkle_proof":true' "$SCRATCH/$flavour.diff_bundle.json" || { echo "$flavour: the config proof does not verify"; return 1; }
    mrun "$flavour" proof "$SCRATCH/$flavour.bundle_t1.json" config:chat_template.jinja >"$SCRATCH/$flavour.cproof.json"; rc=$?
    [ $rc -eq 0 ] || { echo "$flavour: config proof exited $rc, expected 0"; return 1; }
    mrun "$flavour" verify-proof "$SCRATCH/$flavour.cproof.json" >/dev/null; rc=$?
    [ $rc -eq 0 ] || { echo "$flavour: verify-proof of a config proof exited $rc, expected 0"; return 1; }
    broot=$(sed 's/.*"bundle_merkle_root_sha256":"\([0-9a-f]*\)".*/\1/' "$SCRATCH/$flavour.bundle_tampered.json")
    mrun "$flavour" verify-proof --root "$broot" "$SCRATCH/$flavour.cproof.json" >/dev/null; rc=$?
    [ $rc -eq 3 ] || { echo "$flavour: a config proof verified against the tampered bundle root (exit $rc)"; return 1; }
    for f in model.gguf legacy.pt; do
      mrun "$flavour" "$SCRATCH/formats/$f" >"$SCRATCH/$flavour.fmt.json" 2>"$SCRATCH/$flavour.fmt.err"; rc=$?
      [ $rc -eq 2 ] && grep -q 'unsupported_format: ' "$SCRATCH/$flavour.fmt.err" || { echo "$flavour: $f exited $rc without unsupported_format"; return 1; }
    done
  done
  # the three flavours must write byte-identical receipts (NEON + crypto == scalar + software == asan build)
  for k in base salt_a salt_b tampered diff_same diff_tamper diff_salt merkle_t1 merkle_t16 proof bundle_t1 bundle_t16 bundle_tampered \
           diff_bundle cproof fmt; do
    cmp -s "$SCRATCH/modelreceipt.$k.json" "$SCRATCH/modelreceipt_portable.$k.json" \
      && cmp -s "$SCRATCH/modelreceipt.$k.json" "$SCRATCH/modelreceipt_asan.$k.json" \
      || { echo "the three binaries disagree on: $k"; return 1; }
  done
  return 0
}
if [ $BUILD_OK -eq 1 ]; then
  if smoke >"$SCRATCH/smoke.log" 2>&1; then
    record "CLI smoke, 3 binaries" PASS "receipts byte-identical (also --merkle on 1/4/16 threads, --include-configs on 1/16); diff 0 / 3 / 2; proofs 0 / 3; salts; GGUF + pickle exit 2"
    record "ASan + UBSan" PASS "modelreceipt_asan: same smoke test, 0 sanitizer reports, empty stderr"
  else
    cat "$SCRATCH/smoke.log"
    record "CLI smoke, 3 binaries" FAIL "see output above"
    record "ASan + UBSan" FAIL "not verified: smoke test failed"
  fi
else
  record "CLI smoke, 3 binaries" FAIL "not run: build failed"
  record "ASan + UBSan" FAIL "not run: build failed"
fi

# ------------------------------------------------------------------ 12 sanitizer fuzzing
if [ $BUILD_OK -eq 1 ] && python3 -B -W error tests/fuzz_sanitizers.py --binary "$B/modelreceipt_asan" --cases 800 >"$SCRATCH/fuzz.log" 2>&1; then
  record "ASan + UBSan fuzzing" PASS "800 random cases (8 families), 0 sanitizer reports, 0 unexpected exit codes"
else
  tail -20 "$SCRATCH/fuzz.log" 2>/dev/null
  record "ASan + UBSan fuzzing" FAIL "see output above"
fi

# ------------------------------------------------------------------ 12b float-audit fuzzing, 12c probe determinism
if [ $BUILD_OK -eq 1 ] && python3 -B -W error tests/fuzz_float_audit.py --binary "$B/modelreceipt_asan" --quick >"$SCRATCH/fuzzfa.log" 2>&1 \
   && grep -q '^cases: 200 ' "$SCRATCH/fuzzfa.log" && grep -q 'failures: 0 ' "$SCRATCH/fuzzfa.log"; then
  record "float-audit fuzzing" PASS "200 cases (9 families) under ASan + UBSan, 0 failures, 0 sanitizer reports"
else
  tail -20 "$SCRATCH/fuzzfa.log" 2>/dev/null
  record "float-audit fuzzing" FAIL "see output above"
fi
probe_det() {
  local k h first="" n=0
  for k in 1 2; do
    MR_METALPROBE="$B/mr-metalprobe" mrun modelreceipt probe >"$SCRATCH/probe$k.json" || { echo "probe run $k failed"; return 1; }
    h=$(python3 -B -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["paths"]["softfloat"]["exact"]==4096 and d["fpcr_restored"]; print(d["sha256"])' "$SCRATCH/probe$k.json") || { echo "probe run $k: softfloat != 4096 or FPCR not restored"; return 1; }
    [ -z "$first" ] && first=$h
    [ "$h" = "$first" ] && n=$((n + 1))
  done
  echo "$n/2 identical sha256, softfloat 4096/4096"
  [ "$n" -eq 2 ]
}
if [ $BUILD_OK -eq 1 ] && probe_det >"$SCRATCH/probe.log" 2>&1; then
  record "probe determinism" PASS "$(tail -1 "$SCRATCH/probe.log")"
else
  cat "$SCRATCH/probe.log" 2>/dev/null
  record "probe determinism" FAIL "probe output differs between runs or softfloat is not exact"
fi

# ------------------------------------------------------------------ 13 hygiene
hygiene() {
  local bad=0 f p
  local PRIV INTERNAL GERMAN AITOOLS
  PRIV=$(printf '%s\n' '/Hfref/' '/Ibyhzrf/' '/ubzr/' '/cevingr/ine' 'tznvy' | rot13)
  INTERNAL=$(printf '%s\n' 'C-SHR' 'SXQF' 'Uvirzvaq' 'wneivf' 'Mragenyr' 'Pbegurba' 'Nagvtenivgl' 'Znfgrezvaq' 'Jrexfgngg' 'Hzmht' \
             'Fgrhre' 'Csyrtr' 'Xynffr' | rot13)
  GERMAN=$(printf '%s\n' 'avpug' 'haq' 'bqre' 'jveq' 'fvaq' 'rvar' 'rvara' 'nore' 'anpu' 'nhpu' 'qnff' 'fbaqrea' 'trtra' 'mjvfpura' \
           'wrqr' 'jraa' 'zhff' 'fbyy' 'qnes' | rot13)
  AITOOLS=$(printf '%s\n' 'Pynhqr' 'Nagebcvp' 'BcraNV' 'PungTCG' 'Trzvav' 'Tebx' 'Pbqrk' 'Fbaarg' 'Bchf' 'Pbcvybg' 'NV-trarengrq' | rot13)
  local EXS=".exam""ple"
  while IFS= read -r f; do
    if printf '%s' "$f" | grep -qF -- "$EXS"; then echo "example-suffix file $f"; bad=1; fi
    if grep -nF -- "$EXS" "$f" >/dev/null 2>&1; then echo "example-suffix reference in $f"; bad=1; fi
    if LC_ALL=C grep -n '[^[:print:][:space:]]' "$f" >/dev/null 2>&1; then echo "non-ASCII character in $f"; bad=1; fi
    while IFS= read -r p; do
      if [ -n "$p" ] && grep -nF -- "$p" "$f" >/dev/null 2>&1; then echo "private path or marker '$p' in $f"; bad=1; fi
    done <<EOF
$PRIV
EOF
    while IFS= read -r p; do
      if [ -n "$p" ] && grep -ni -- "$p" "$f" >/dev/null 2>&1; then echo "internal term '$p' in $f"; bad=1; fi
    done <<EOF
$INTERNAL
EOF
    while IFS= read -r p; do
      if [ -n "$p" ] && grep -nwi -- "$p" "$f" >/dev/null 2>&1; then echo "German word '$p' in $f"; bad=1; fi
    done <<EOF
$GERMAN
EOF
    while IFS= read -r p; do
      if [ -n "$p" ] && grep -nwi -- "$p" "$f" >/dev/null 2>&1; then echo "AI-tool name '$p' in $f"; bad=1; fi
    done <<EOF
$AITOOLS
EOF
    if grep -nE '\b[WH][0-9]{2}[a-z]?(_[a-z])?\b' "$f" >/dev/null 2>&1; then echo "internal wave code in $f"; bad=1; fi
    if grep -noE '[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+' "$f" | grep -q .; then
      echo "unexpected e-mail address in $f"; bad=1
    fi
    if grep -nE '\b[A-Z]{2}[0-9]{2}( ?[0-9]{4}){4}' "$f" >/dev/null 2>&1; then echo "IBAN-like number in $f"; bad=1; fi
    if grep -nE '(TO''DO|FIX''ME|XX''X|T''BD)' "$f" >/dev/null 2>&1; then echo "draft marker in $f"; bad=1; fi
  done < <(text_files)
  return $bad
}
if hygiene >"$SCRATCH/hygiene.log" 2>&1; then
  record "hygiene scan" PASS "0 private paths, 0 internal terms, 0 German words, 0 non-ASCII, 0 AI-tool names, 0 PII-like numbers, 0 wave codes, 0 example-suffix files"
else
  head -30 "$SCRATCH/hygiene.log"
  record "hygiene scan" FAIL "see output above"
fi

MISS=""
COUNT=0
while IFS= read -r n; do
  COUNT=$((COUNT + 1))
  grep -qF -- "$n" README.md || MISS="$MISS [$n]"
done <<EOF
17.16 GiB
18,429,850,874
1,607
1.97 s
8.73 GiB/s
21.9 MiB
1.96 s
22.1 MiB
5.02 s
2.55x
0.0294 s
14.5x
8.02 s
273x
65,536
8/8
43
520
106,096 bytes
12.64 s
--merkle
--include-configs
bundle_merkle_root_sha256
unsupported_format
10/10
--threads
modelreceipt proof
modelreceipt verify-proof
modelreceipt diff
--salt
--determinism-class
D0_BIT_EXACT
D1_LOGIT_BOUNDED
D2_TOPK
D3_BEST_EFFORT
UNSPECIFIED
Apache-2.0
C99
EOF
if [ -z "$MISS" ]; then
  record "README receipts" PASS "$COUNT headline numbers and option names present"
else
  record "README receipts" FAIL "missing in README.md:$MISS"
fi

# ------------------------------------------------------------------ 14 dependencies, size, bytecode
dependencies() {
  local bin="$B/modelreceipt" deps size
  size=$(wc -c <"$bin" | tr -d ' ')
  if command -v otool >/dev/null 2>&1; then deps=$(otool -L "$bin" | tail -n +2 | sed 's/^[[:space:]]*//;s/ (.*//')
  elif command -v ldd >/dev/null 2>&1; then deps=$(ldd "$bin" | sed 's/^[[:space:]]*//;s/ (.*//')
  else deps="(no otool / ldd)"; fi
  echo "binary size: $size bytes"
  echo "$deps"
  # only the system C library (libSystem / libc / libm / libpthread / the dynamic loader) may be linked
  if echo "$deps" | grep -vE '^(/usr/lib/libSystem\.B\.dylib|libc\.so|libm\.so|libpthread\.so|/lib.*/ld-|linux-vdso|\(no otool)' | grep -q .; then
    return 1
  fi
  # the release binary must stay at or below 150 KiB; on macOS exactly one library (libSystem) is allowed
  [ "$size" -le 153600 ] || { echo "binary is $size bytes, more than 153600"; return 1; }
  if command -v otool >/dev/null 2>&1; then
    [ "$(echo "$deps" | grep -c .)" -eq 1 ] && [ "$deps" = "/usr/lib/libSystem.B.dylib" ] || { echo "otool -L: more than libSystem"; return 1; }
  fi
  return 0
}
if [ $BUILD_OK -eq 1 ] && dependencies >"$SCRATCH/deps.log" 2>&1; then
  record "dependencies" PASS "$(head -1 "$SCRATCH/deps.log") (limit 153600); only the system C library is linked"
else
  cat "$SCRATCH/deps.log" 2>/dev/null
  record "dependencies" FAIL "unexpected dependency, binary too large or no binary"
fi
BYTECODE=$(find . \( -name '__pycache__' -o -name '*.pyc' -o -name '.DS_Store' \) ! -path './.git/*' | head -5)
if [ -z "$BYTECODE" ]; then
  record "bytecode hygiene" PASS "0 __pycache__, 0 .pyc, 0 .DS_Store"
else
  echo "$BYTECODE"
  record "bytecode hygiene" FAIL "found bytecode or .DS_Store"
fi

echo
cat "$ROWFILE"
echo
STEPS=$(wc -l <"$ROWFILE" | tr -d ' ')
if [ $FAILED -eq 0 ]; then
  echo "RELEASE GATE: ALL GREEN ($STEPS/$STEPS steps)"
  exit 0
fi
echo "RELEASE GATE: FAILED"
exit 1
