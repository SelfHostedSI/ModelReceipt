/* ModelReceipt -- streaming safetensors integrity + quantisation health checker.
 * Pure C99 + ARM64 NEON (+ ARMv8 SHA-256 crypto instructions when the compiler enables them) + POSIX threads.
 * 0 external dependencies. SPDX-License-Identifier: Apache-2.0
 *
 * Receipt format v1 (all hashes SHA-256, lower-case hex in JSON):
 *   tensor_sha256   = SHA256(raw tensor data bytes)
 *   leaf line       = <len(name)>:<name> TAB <dtype> TAB <d0,d1,..> TAB <begin> TAB <end> TAB <tensor_sha256 hex>
 *   merkle leaf     = SHA256(0x00 || leaf line)      (leaves sorted by name, byte-wise)
 *   merkle node     = SHA256(0x01 || left || right)  (odd last node is promoted unchanged)
 *   merkle_root     = root, or SHA256("") for a shard without tensors
 *   header_sha256   = SHA256(8-byte length prefix || JSON header bytes)
 *   file_sha256     = SHA256(whole shard file) == `shasum -a 256`
 *   model_receipt   = SHA256("ModelReceipt-v1\n" || for each shard sorted by file name:
 *                      "shard" TAB file TAB size TAB file_sha TAB header_sha TAB merkle_root TAB tensor_count LF)
 *
 * Version 1.1 only ADDS top-level fields; without --salt every hash is identical to version 1.0:
 *   "salted": false | true, and when true "salt_sha256" (SHA-256 of the salt bytes) and "salt_scope"; see mr_salted_commit below.
 *   "determinism_class": "UNSPECIFIED" | "D0_BIT_EXACT" | "D1_LOGIT_BOUNDED" | "D2_TOPK" | "D3_BEST_EFFORT". It is a declaration of
 *   the publisher, copied into the receipt, NOT verified and NOT part of any hash.
 *   With --merkle: "merkle_scheme", "merkle_root_sha256", "merkle_leaf_count" (and with --merkle-leaves "merkle_leaves"),
 *   a model-wide, structure-aware tensor Merkle tree (all shards together, one leaf per tensor):
 *     leaf  = SHA256("mr-leaf-v1" 00 shard 00 tensor_name 00 dtype 00 shape_csv 00 digest32)
 *             shard = file name of the shard as printed in "file"; shape_csv = "d0,d1,.." ("" for a scalar);
 *             digest32 = the 32 raw bytes of tensor_sha256 (with --salt: of the salted tensor commitment)
 *     order = leaves sorted by (shard, tensor_name), byte-wise
 *     node  = SHA256("mr-node-v1" 00 left32 right32); the last node of an odd level is paired with itself
 *     root  = the single node of the top level; one tensor: its leaf; no tensor: SHA256("mr-empty-v1")
 *   The per-shard "merkle_root" of format v1 and model_receipt_sha256 are not changed by --merkle.
 *
 * Version 1.2 only ADDS fields; without --include-configs every receipt is the version 1.1 receipt (only the version string
 * "modelreceipt" reads "1.2"), and a GGUF / pickle / ZIP file is named as an unsupported format (error "FORMAT") instead of a
 * broken header. With --include-configs (directory mode) the standard companion files of the model (MR_CONFIG_NAMES) that are
 * present are hashed as whole files and listed in "config_files" (sorted by name, byte-wise); a companion file that is a
 * symbolic link, not a regular file or unreadable fails the receipt (fail-closed, exit 2), and so does a pickle / GGUF / ZIP
 * weight file (*.bin, *.pt, *.pth, *.ckpt, *.pkl, *.pickle, *.gguf) next to the shards. With --merkle as well:
 *     config leaf  = SHA256("mr-config-v1" 00 file_name 00 config_sha256_raw32)
 *     bundle tree  = the tensor leaves in their mr-leaf-v1 order, then the config leaves in file-name order, folded with the
 *                    same mr-node-v1 rule into "bundle_merkle_root_sha256" ("bundle_merkle_leaf_count" leaves)
 *   model_receipt_sha256, the per-shard merkle_root and merkle_root_sha256 do not change. With --salt a config hash is
 *   replaced by its commitment of kind 'C'.
 *
 * Version 1.3 only ADDS the top-level object "float_audit" when --float-audit is given (and then reads "1.3" in the field
 * "modelreceipt"); without the flag every receipt is byte-identical to version 1.2. The audit classifies the raw bits of every
 * BF16 / F16 tensor with integer instructions only (float_audit.h), in the same read of the data as the statistics, and
 * never changes a hash. `modelreceipt probe` measures how this machine multiplies +-2^-130 by 2 (mr_probe.h).
 *
 * Threads never change a receipt: every hash and statistic is bit-identical for 1..64 threads, every read-buffer and stripe
 * size, and for the NEON and the scalar statistics kernels.
 */
#ifndef MODELRECEIPT_H
#define MODELRECEIPT_H

#include <stddef.h>
#include <stdint.h>

#include "float_audit.h"

#define MR_VERSION "1.2"
#define MR_VERSION_FA "1.3" /* the "modelreceipt" field of a receipt made with --float-audit */
#define MR_VERSION_QA "1.4" /* the "modelreceipt" field of a receipt made with --quant-audit */
#define MR_CHUNK_DEFAULT (1u * 1024u * 1024u)   /* read buffer per thread */
#define MR_STRIPE_DEFAULT (64u * 1024u * 1024u) /* statistics stripe of a large tensor */
#define MR_THREADS_AUTO_MAX 16u                 /* default: one thread per CPU, at most this many */
#define MR_THREADS_MAX 64u
#define MR_MAX_HEADER (32u * 1024u * 1024u)

/* ---------- SHA-256 ---------- */
typedef struct {
    uint32_t h[8];
    uint64_t total;
    uint8_t buf[64];
    uint32_t buflen;
} mr_sha256;

void mr_sha256_init(mr_sha256 *c);
void mr_sha256_update(mr_sha256 *c, const void *data, size_t n);
void mr_sha256_final(mr_sha256 *c, uint8_t out[32]);
int mr_sha256_hw(void); /* 1 = ARMv8 SHA2 instructions compiled in, 0 = portable C99 */
int mr_neon(void);      /* 1 = NEON statistics kernels compiled in, 0 = portable scalar kernels (-DMR_PORTABLE or non-ARM64) */
void mr_sha256_oneshot(const void *data, size_t n, uint8_t out[32]);
void mr_hex32(const uint8_t d[32], char out[65]);
int mr_unhex32(const char *s, size_t n, uint8_t out[32]); /* 0 ok: exactly 64 hex digits */

/* ---------- errors ---------- */
typedef enum {
    MR_OK = 0,
    MR_E_IO = 1,       /* open/read/stat failed or file changed while reading */
    MR_E_ALLOC = 2,
    MR_E_HEADER_LEN = 3, /* header length missing / larger than file or limit */
    MR_E_JSON = 4,
    MR_E_SCHEMA = 5,   /* header JSON valid but not a safetensors header */
    MR_E_DTYPE = 6,
    MR_E_SHAPE = 7,    /* shape * dtype size != data_offsets span */
    MR_E_OFFSETS = 8,  /* gaps, overlaps, begin > end */
    MR_E_SIZE = 9,     /* file size != 8 + header + data_end (truncated or padded) */
    MR_E_DUP = 10,     /* duplicate tensor name */
    MR_E_UTF8 = 11,
    MR_E_FORMAT = 12,  /* GGUF, pickle or ZIP file: not safetensors ("unsupported_format: ...") */
    MR_E_SYMLINK = 13  /* a companion file is a symbolic link (never followed) */
} mr_err;

const char *mr_err_name(int e);

/* ---------- dtype ---------- */
typedef enum {
    MR_BOOL, MR_U8, MR_I8, MR_F8_E5M2, MR_F8_E4M3, MR_I16, MR_U16, MR_F16, MR_BF16,
    MR_I32, MR_U32, MR_F32, MR_F64, MR_I64, MR_U64, MR_DTYPE_COUNT
} mr_dtype;

const char *mr_dtype_name(int d);
size_t mr_dtype_size(int d);
int mr_dtype_parse(const char *s, size_t n); /* -1 when unknown */

/* ---------- per-tensor statistics ---------- */
typedef struct {
    int is_float;      /* F16/BF16/F32/F64: float fields valid */
    uint64_t elems;
    uint64_t nan, inf, subnormal, zero, zero_run_max;
    double fmin, fmax; /* over finite elements; has_finite==0 -> none */
    int has_finite;
    /* all non-float dtypes */
    uint64_t popcount, zero_bytes, ones_bytes;
    /* U32 only (packed 4-bit weights) */
    int has_nibbles;
    uint64_t nibble[16];
} mr_stats;

typedef struct mr_tstate mr_tstate; /* opaque streaming state of one tensor */

/* Statistics of one buffer of `bytes` bytes of one dtype (no hash). scalar != 0 forces the scalar kernels in a NEON build.
 * The tests use it to compare the NEON and the scalar kernels; the benchmark uses it to time the numeric audit alone. */
void mr_audit(int dtype, const void *p, size_t bytes, int scalar, mr_stats *out);

/* ---------- tensor + shard ---------- */
#define MR_MAX_DIMS 8
typedef struct {
    char *name;
    size_t name_len;
    int dtype;
    uint32_t ndim;
    uint64_t shape[MR_MAX_DIMS];
    uint64_t begin, end; /* relative to data region */
    uint8_t sha[32];
    mr_stats st;
    mr_fa_tensor *fa;    /* --float-audit: BF16 / F16 tensors only, else NULL */
} mr_tensor;

typedef struct {
    char *path;
    char *name; /* base name (points into path) */
    uint64_t file_size, header_len, data_len;
    uint8_t file_sha[32], header_sha[32], merkle[32];
    size_t n; /* tensors, sorted by name */
    mr_tensor *t;
    char *name_pool;
    int err; /* mr_err */
    char errmsg[160];
    double seconds;
} mr_shard;

/* ---------- parallel run ----------
 * One shared pool of `threads` POSIX threads takes jobs from one dynamic queue: first the headers of all shards, then per shard
 * one sequential whole-file SHA-256 job (needed for file_sha256), and per tensor one job for its hash and statistics. The
 * statistics of a tensor larger than 2 stripes are split into stripes that run on other threads while one job hashes the tensor.
 * Every job reads with pread() into its own buffer of `chunk` bytes, so memory stays near threads * chunk. A shard whose size,
 * modification time or change time differs at the end of the run from the start fails with IO "file changed while reading". */
typedef struct {
    unsigned threads;  /* 1 .. MR_THREADS_MAX */
    size_t chunk;      /* read buffer per thread in bytes, multiple of 1024, 4 KiB .. 256 MiB */
    uint64_t stripe;   /* statistics stripe in bytes, multiple of 1024; 0 = never split a tensor */
    int scalar;        /* 1 = scalar statistics kernels even when NEON is compiled in (--no-neon) */
    int float_audit;   /* 0 off, else 1 + MR_FA_AUTO / MR_FA_SCALAR / MR_FA_PARITY */
} mr_opts;

void mr_opts_default(mr_opts *o);       /* threads = mr_threads_auto(), chunk and stripe defaults, NEON on */
unsigned mr_threads_auto(void);         /* online CPUs, at most MR_THREADS_AUTO_MAX */
int mr_run(char *const *paths, size_t n, const mr_opts *o, mr_shard *out); /* out[i] for paths[i]; returns failed shards */

/* ---------- companion files (--include-configs) ---------- */
#define MR_CONFIG_SCHEME "mr-config-v1"
#define MR_CONFIG_COUNT 10
extern const char *const MR_CONFIG_NAMES[MR_CONFIG_COUNT]; /* sorted byte-wise */
typedef struct {
    char *path;          /* caller-owned */
    const char *name;    /* base name (points into path) */
    uint64_t size;
    uint8_t sha[32];     /* SHA-256 of the whole file (with --salt: the 'C' commitment) */
    int err;             /* mr_err */
    char errmsg[160];
} mr_config;
/* mr_run plus companion files: every file is opened with O_NOFOLLOW and hashed with pread() by the same thread pool and
 * read buffers; the file must be regular and unchanged at the end. Returns failed shards + failed companion files. */
int mr_run_ex(char *const *paths, size_t n, mr_config *cfg, size_t ncfg, const mr_opts *o, mr_shard *out);
void mr_config_leaf(const char *name, size_t name_len, const uint8_t digest[32], uint8_t out[32]);

/* First bytes of a file -> "gguf", "pickle", "pytorch-zip", "zip" or NULL (maybe safetensors). `name` selects the
 * pytorch-zip label (.pt/.pth/.bin/.ckpt). GGUF and ZIP magics can never start a safetensors file whose header is at most
 * MR_MAX_HEADER bytes; a pickle magic (80 02..05) only counts when the safetensors reading is impossible (file_size). */
const char *mr_sniff_format(const uint8_t *p, size_t n, uint64_t file_size, const char *name);
/* 1 + *label when `path` (opened with O_NOFOLLOW) is a GGUF / pickle / ZIP file, 0 otherwise */
int mr_sniff_path(const char *path, const char **label);
/* One shard on one thread (kept from version 1.0). Returns mr_err. */
int mr_shard_run(const char *path, size_t chunk, mr_shard *out);
void mr_shard_free(mr_shard *s);

/* ---------- model-level ---------- */
void mr_model_hash(mr_shard *const *shards, size_t n, uint8_t out[32]); /* shards pre-sorted by name */
void mr_model_hash_ex(mr_shard *const *shards, size_t n, int salted, uint8_t out[32]); /* salted != 0: prefix "ModelReceipt-v1-salted\n" */

/* ---------- structure-aware tensor Merkle tree (--merkle), see the format above ---------- */
#define MR_MERKLE_SCHEME "mr-leaf-v1"
typedef struct {
    uint8_t *h;           /* all levels, leaves first, 32 bytes per node */
    size_t n;             /* leaves */
    size_t nlev;          /* levels (0 for an empty tree) */
    size_t off[66], cnt[66];
    uint8_t root[32];
} mr_tree;

void mr_tree_leaf(const char *shard, size_t shard_len, const char *name, size_t name_len, const char *dtype, size_t dtype_len,
                  const char *shape_csv, size_t csv_len, const uint8_t digest[32], uint8_t out[32]);
int mr_tree_build(mr_tree *t, const uint8_t *leaves, size_t n);   /* 0 ok, -1 alloc */
void mr_tree_free(mr_tree *t);
/* Bottom-up siblings (room for 64 * 32 bytes). The last node of an odd level is paired with itself and contributes no sibling;
 * the verifier knows those levels from index and leaf count. */
size_t mr_tree_proof(const mr_tree *t, size_t index, uint8_t *siblings);
/* 1 when the leaf at `index` of a tree with `count` leaves and these siblings hashes up to `root`. A proof whose sibling equals
 * the node it is paired with is rejected (that only happens for duplicated leaves, which a valid tree never has). */
int mr_tree_verify(const uint8_t leaf[32], uint64_t index, uint64_t count, const uint8_t *siblings, size_t nsib, const uint8_t root[32]);
int mr_model_tree(mr_shard *const *shards, size_t n, mr_tree *t); /* all tensors of the sorted shards; 0 ok, -1 alloc */
/* tensor leaves (mr_model_tree order) followed by the config leaves (cfg sorted by name); 0 ok, -1 alloc */
int mr_bundle_tree(mr_shard *const *shards, size_t n, const mr_config *cfg, size_t ncfg, mr_tree *t);

/* ---------- salted commitments (--salt) ----------
 * A salted receipt replaces every content hash by SHA256("ModelReceipt-salt-v1" 00 kind be64(salt_len) salt hash32), with kind
 * 'T' (tensor_sha256), 'H' (header_sha256), 'F' (file_sha256). The Merkle tree and the model hash are then built over the
 * commitments, so two receipts of the same weights under different salts share no hash, and the raw hashes of a public
 * model cannot be looked up in a receipt. Names, shapes, dtypes, offsets and statistics are NOT hidden. */
#define MR_SALT_MIN 16u  /* bytes: below this the published salt_sha256 could be brute-forced */
#define MR_SALT_MAX 128u
int mr_salt_parse(const char *hex, uint8_t *out, size_t *n);  /* 0 ok, -1 bad hex or length outside 16..128 bytes */
void mr_salted_commit(int kind, const uint8_t *salt, size_t salt_len, const uint8_t in[32], uint8_t out[32]);
int mr_shard_apply_salt(mr_shard *s, const uint8_t *salt, size_t salt_len); /* 0 ok, -1 alloc; no-op for a failed shard */

/* Append the JSON of one shard / the full receipt to a malloc'd buffer. */
typedef struct { char *p; size_t len, cap; int oom; } mr_buf;
void mr_buf_free(mr_buf *b);
void mr_buf_printf(mr_buf *b, const char *fmt, ...);
void mr_buf_json_str(mr_buf *b, const char *s, size_t n);
void mr_shard_json(mr_buf *b, const mr_shard *s, int with_tensors);
/* ,"merkle_leaves":[{"shard":..,"tensor":..,"leaf":..},..] for the leaves of mr_model_tree (same shards, same order) */
void mr_merkle_leaves_json(mr_buf *b, mr_shard *const *shards, size_t n, const mr_tree *t);

/* --float-audit: the "float_audit" object for the sorted shards; *warn_count = WARN tensors. Returns 1 when a tensor broke an
 * invariant or the NEON and scalar counts differed (exit 70), else 0. */
int mr_fa_json(mr_buf *b, mr_shard *const *sh, size_t n, uint64_t *warn_count);
/* --float-audit: gate_proj <-> down_proj pairing and the partner columns of flagged rows (read with mmap from the shard).
 * Returns 0, or mr_err (MR_E_IO) when a partner shard cannot be mapped. */
int mr_fa_pair(mr_shard *const *sh, size_t n);

/* 1 when p[0..n) is one valid JSON object (same strict parser as the safetensors header) */
int mr_json_object_valid(const char *p, size_t n);

/* Health findings of one shard as JSON array items. severity: 2 = FAIL (NaN/Inf), 1 = WARN (zero runs, subnormals).
 * *first must be 1 before the first item (comma handling); *worst gets max severity. */
#define MR_ZERO_RUN_WARN 16u
void mr_findings_json(mr_buf *b, const mr_shard *s, int *first, int *worst);

/* index.json cross-check; returns 0 ok, 1 mismatch, -1 unreadable/invalid. Writes JSON object text into b. */
int mr_index_check(const char *index_path, mr_shard *const *shards, size_t n, mr_buf *b);

/* ---------- receipt diff (modelreceipt diff A.json B.json) ----------
 * Compares two receipts field by field and writes one JSON document to b. Returns 0 identical, 3 different,
 * 2 unreadable / not a receipt. max_items caps each listed array (counts stay exact; 0 = unlimited).
 * Version 1.1 adds the Merkle view: the tensor leaves of both receipts are rebuilt from their tensor lists (or taken from
 * "merkle_leaves"), checked against a published merkle_root_sha256, and every tensor whose leaf differs is listed in
 * "tampered_tensors" with its Merkle inclusion proof in each receipt and the result of verifying that proof. */
#define MR_DIFF_VERSION "1.1"
#define MR_DIFF_VERSION_CONFIGS "1.2" /* when a receipt carries config_files: adds configs_* and "tampered_configs" */
int mr_diff_files(const char *path_a, const char *path_b, size_t max_items, mr_buf *b);

/* ---------- Merkle inclusion proofs ----------
 * mr_proof_file: the proof of one tensor of a receipt (shard may be NULL when the name is unique). 0 ok, 2 error.
 * mr_verify_proof_file: checks a proof document; root_hex / leaf_count (< 0: not given) are the trusted values when given.
 * Returns 0 valid, 3 invalid, 2 unreadable or malformed. Both write one JSON document to b. */
#define MR_PROOF_VERSION "1.0"
#define MR_PROOF_VERSION_CONFIG "1.1" /* proof of a companion file in the bundle tree: TENSOR = "config:<file name>" */
int mr_proof_file(const char *receipt_path, const char *tensor, const char *shard, mr_buf *b);
int mr_verify_proof_file(const char *proof_path, const char *root_hex, long long leaf_count, mr_buf *b);

#endif
