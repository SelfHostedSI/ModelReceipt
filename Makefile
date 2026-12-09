# ModelReceipt build. Strict C99, every warning is an error.
#
#   make              build modelreceipt (ARM64 NEON + SHA-256 crypto), modelreceipt_asan, mr-metalprobe (macOS) and
#                     float_audit.o (compiled on its own only to check that it holds no floating-point instruction) into ./build
#   make portable     build modelreceipt_portable (plain C99: scalar kernels, software SHA-256; any CPU, POSIX I/O)
#   make test         unit and differential tests (builds its own binaries in a temporary directory)
#   make gate         the complete release gate (RELEASE_GATE.sh)
#
# Override the output directory with BUILD=/some/dir.
CC ?= clang
BUILD ?= build
STRICT = -std=c99 -Wall -Wextra -Werror
SRC = src/modelreceipt.c src/modelreceipt_main.c
HDR = src/modelreceipt.h src/float_audit.h src/float_audit.c src/quant_audit.h src/quant_audit.c src/mr_probe.h src/mr_probe.c
PYTHON ?= python3
UNAME_S := $(shell uname -s)

.PHONY: all portable test gate

ifeq ($(UNAME_S),Darwin)
METALPROBE = $(BUILD)/mr-metalprobe
endif

all: $(BUILD)/float_audit.o $(BUILD)/modelreceipt $(BUILD)/modelreceipt_asan $(METALPROBE)

# not linked: the tool includes float_audit.c in modelreceipt.c; this object exists for `otool -tv` / `objdump -d`
$(BUILD)/float_audit.o: src/float_audit.c src/float_audit.h src/modelreceipt.h
	@mkdir -p $(BUILD)
	$(CC) $(STRICT) -O3 -c -o $@ src/float_audit.c

# the Metal part of `modelreceipt probe`; a separate program so modelreceipt links only libSystem
$(BUILD)/mr-metalprobe: src/mr_metalprobe.m
	@mkdir -p $(BUILD)
	$(CC) -O2 -fobjc-arc -Wall -Wextra -Werror -o $@ src/mr_metalprobe.m -framework Metal -framework Foundation

portable: $(BUILD)/modelreceipt_portable

# -O2 without loop unrolling: same throughput as -O3 on this code (1 GiB BF16 shard, --float-audit), but the stripped binary
# stays below 150 KiB
$(BUILD)/modelreceipt: $(SRC) $(HDR)
	@mkdir -p $(BUILD)
	$(CC) $(STRICT) -O2 -fno-unroll-loops -o $@ $(SRC) -lpthread
	strip -x $@

$(BUILD)/modelreceipt_portable: $(SRC) $(HDR)
	@mkdir -p $(BUILD)
	$(CC) $(STRICT) -O3 -DMR_PORTABLE -o $@ $(SRC) -lpthread

$(BUILD)/modelreceipt_asan: $(SRC) $(HDR)
	@mkdir -p $(BUILD)
	$(CC) $(STRICT) -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -o $@ $(SRC) -lpthread

test:
	$(PYTHON) -B -W error -m unittest discover -s tests -v

gate:
	bash RELEASE_GATE.sh
