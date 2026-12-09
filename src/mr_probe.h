/* ModelReceipt 1.3 hardware probe (`modelreceipt probe`). SPDX-License-Identifier: Apache-2.0
 *
 * Vector: n = 4096, x[i] = (i & 1) ? 0x8008 : 0x0008 (bf16 +-2^-130, subnormal), y = 0x4000 (2.0), expected x * y = +-0x0010
 * (+-2^-129, exact in bf16). A deviation can only come from flushing subnormal inputs or results. Inputs are built at run time
 * in memory, never folded as constants. Paths:
 *   softfloat      integer-only bf16 x bf16 (subnormals, round to nearest even, inf / NaN): the reference, must be 4096/4096
 *   neon_f32_ist   vshll_n_u16(.., 16) -> vmulq_f32 -> upper 16 bits, with FPCR as found
 *   neon_f32_fz1   the same with FPCR.FZ = 1; the original FPCR is restored and read back
 *   neon_bf16      BFMLALB / BFMLALT (vbfmlalbq_f32 / vbfmlaltq_f32) when the CPU has FEAT_BF16
 *   metal          the separate helper mr-metalprobe (next to modelreceipt, or $MR_METALPROBE), started with posix_spawn
 * Output: one canonical JSON document; "sha256" is the SHA-256 of the same document without the "sha256" member, i.e. of the
 * bytes printed before ',"sha256"' followed by '}'. Only hw.model and kern.osproductversion identify the machine: never a
 * host name, serial number, hardware UUID or user name. */
#ifndef MR_PROBE_H
#define MR_PROBE_H

#include <stddef.h>
#include <stdint.h>

#define MR_PROBE_SCHEMA "modelreceipt.probe/1"
#define MR_PROBE_N 4096u
#define MR_PROBE_LIMIT                                                                                                            \
    "Measures this machine and this build only. A flushing path is a property of the serving stack, not a model finding; the " \
    "metal paths run their own kernel, not the operation of any inference framework."

/* bf16 x bf16 -> bf16, integer only (round to nearest even, subnormals kept, NaN -> 0x7FC0 with the sign of the NaN input) */
uint16_t mr_softfloat_bf16_mul(uint16_t a, uint16_t b);
int mr_probe_main(int argc, char **argv);

#endif
