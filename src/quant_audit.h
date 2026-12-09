/* ModelReceipt quant audit (--quant-audit): static scale/bias contract auditing for quantized safetensors.
 * SPDX-License-Identifier: Apache-2.0 */
#ifndef MR_QUANT_AUDIT_H
#define MR_QUANT_AUDIT_H

#include "modelreceipt.h"

#define MR_QA_VERSION "1.0.0"

/* Read quantization.bits (or quantization_config.bits) from companion config.json without following symlinks.
 * Returns 1 and writes *bits when an integer in [1, 32] is present, else 0. */
int mr_qa_bits_from_config(const char *root, int is_dir, int *bits);

/* Pair <prefix>.scales with <prefix>.biases across sh[0..n-1] and write the "quant_audit" JSON object into b.
 * bits_source is "cli", "config_json", or "default_assumed".
 * Returns 0 on success, or MR_E_ALLOC / MR_E_IO on allocation or shard read failure. */
int mr_qa_run(mr_buf *b, mr_shard *const *sh, size_t n, int bits, const char *bits_source);

#endif
