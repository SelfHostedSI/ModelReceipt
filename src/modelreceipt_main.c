/* modelreceipt CLI:
 *   modelreceipt [--threads N] [--chunk-mib N | --chunk-kib N] [--stripe-mib N | --stripe-kib N] [--no-neon] [--no-tensors]
 *                [--merkle] [--merkle-leaves] [--include-configs] [--expect HEX] [--timing] [--salt HEX | --salt-file PATH]
 *                [--determinism-class D0|D1|D2|D3] [--float-audit [--scalar | --parity]] <dir | shard.safetensors>
 *   modelreceipt probe
 *   modelreceipt diff [--limit N] A.json B.json
 *   modelreceipt proof [--shard FILE] RECEIPT.json TENSOR | config:FILE
 *   modelreceipt verify-proof [--root HEX] [--leaf-count N] PROOF.json
 * Exit (receipt):      0 OK/WARN, 1 usage, 2 structural/IO error, unsupported format (GGUF, pickle, ZIP) or a companion file
 *                      that is a symbolic link / unreadable, 3 --expect mismatch, 5 health FAIL (NaN/Inf),
 *                      70 --float-audit internal error (invariant broken or NEON and scalar counts differ). A float-audit WARN
 *                      never changes the exit code: read "float_audit"."warn_count".
 * Exit (probe):        0 measured (also when a path flushes), 70 softfloat reference wrong or FPCR not restored.
 * Exit (diff):         0 identical, 1 usage, 2 unreadable / not a receipt, 3 different.
 * Exit (proof):        0 proof written, 1 usage, 2 unreadable / tensor not found, 3 receipt contradicts its published root.
 * Exit (verify-proof): 0 valid, 1 usage, 2 unreadable / malformed, 3 invalid.  SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE 1
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>

#include "modelreceipt.h"
#include "mr_probe.h"
#include "quant_audit.h"

static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

/* weight files a loader could take instead of the shards; with --include-configs a pickle / GGUF / ZIP one fails the bundle */
static int weight_like(const char *n) {
    static const char *const ext[] = {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".gguf", ".npz", ".h5", ".onnx"};
    size_t l = strlen(n);
    for (size_t i = 0; i < sizeof ext / sizeof ext[0]; i++) {
        size_t e = strlen(ext[i]);
        if (l > e && !strcmp(n + l - e, ext[i])) return 1;
    }
    return 0;
}

typedef struct { char *name; const char *label; } unsup;
static int cmp_unsup(const void *a, const void *b) { return strcmp(((const unsup *)a)->name, ((const unsup *)b)->name); }
static const char *base_of(const char *p) { const char *s = strrchr(p, '/'); return s ? s + 1 : p; }

static int cmp_shard_ptr(const void *a, const void *b) {
    const mr_shard *x = *(mr_shard *const *)a, *y = *(mr_shard *const *)b;
    return strcmp(x->name, y->name);
}

/* a whole decimal number in [lo, hi]; -1 when it is not one */
static long long num_arg(const char *s, long long lo, long long hi) {
    char *end = NULL;
    if (!s || !*s || *s == '-' || *s == '+') return -1;
    unsigned long long v = strtoull(s, &end, 10);
    if (*end || v > (unsigned long long)hi || (long long)v < lo) return -1;
    return (long long)v;
}

static int emit(mr_buf *out, int rc) {
    if (out->oom) { fprintf(stderr, "out of memory\n"); mr_buf_free(out); return 2; }
    if (out->len) fwrite(out->p, 1, out->len, stdout);
    mr_buf_free(out);
    return rc;
}

static int diff_main(int argc, char **argv) {
    size_t limit = 1000;
    const char *paths[2] = {NULL, NULL};
    int np = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--limit") && i + 1 < argc) limit = (size_t)strtoull(argv[++i], NULL, 10);
        else if (argv[i][0] == '-' && argv[i][1]) { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
        else if (np < 2) paths[np++] = argv[i];
        else np = 3;
    }
    if (np != 2) {
        fprintf(stderr, "usage: modelreceipt diff [--limit N] <receipt_a.json> <receipt_b.json>\n");
        return 1;
    }
    mr_buf out = {0};
    int rc = mr_diff_files(paths[0], paths[1], limit, &out);
    return emit(&out, rc);
}

static int proof_main(int argc, char **argv) {
    const char *shard = NULL, *pos[2] = {NULL, NULL};
    int np = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--shard") && i + 1 < argc) shard = argv[++i];
        else if (argv[i][0] == '-' && argv[i][1]) { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
        else if (np < 2) pos[np++] = argv[i];
        else np = 3;
    }
    if (np != 2) {
        fprintf(stderr, "usage: modelreceipt proof [--shard FILE] <receipt.json> <tensor_name | config:file_name>\n");
        return 1;
    }
    mr_buf out = {0};
    int rc = mr_proof_file(pos[0], pos[1], shard, &out);
    return emit(&out, rc);
}

static int verify_main(int argc, char **argv) {
    const char *root = NULL, *path = NULL;
    long long count = -1;
    int np = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--root") && i + 1 < argc) {
            root = argv[++i];
            uint8_t tmp[32];
            if (mr_unhex32(root, strlen(root), tmp) != 0) { fprintf(stderr, "--root must be 64 hex digits\n"); return 1; }
        } else if (!strcmp(argv[i], "--leaf-count") && i + 1 < argc) {
            count = num_arg(argv[++i], 0, (long long)(~0ull >> 1));
            if (count < 0) { fprintf(stderr, "--leaf-count must be a whole number\n"); return 1; }
        } else if (argv[i][0] == '-' && argv[i][1]) { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
        else if (!np++) path = argv[i];
    }
    if (np != 1) {
        fprintf(stderr, "usage: modelreceipt verify-proof [--root HEX] [--leaf-count N] <proof.json>\n");
        return 1;
    }
    mr_buf out = {0};
    int rc = mr_verify_proof_file(path, root, count, &out);
    return emit(&out, rc);
}

static const char *determinism_name(const char *arg) {
    static const char *const table[][2] = {{"D0", "D0_BIT_EXACT"}, {"D1", "D1_LOGIT_BOUNDED"}, {"D2", "D2_TOPK"}, {"D3", "D3_BEST_EFFORT"}};
    for (size_t i = 0; i < sizeof table / sizeof table[0]; i++)
        if (!strcmp(arg, table[i][0]) || !strcmp(arg, table[i][1])) return table[i][1];
    return NULL;
}

/* first line of a file, trailing white space removed; NULL on failure */
static char *read_first_line(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *line = (char *)calloc(2 * MR_SALT_MAX + 8, 1);
    if (line && !fgets(line, (int)(2 * MR_SALT_MAX + 6), f)) { free(line); line = NULL; }
    fclose(f);
    if (line) {
        size_t l = strlen(line);
        while (l && (line[l - 1] == '\n' || line[l - 1] == '\r' || line[l - 1] == ' ' || line[l - 1] == '\t')) line[--l] = 0;
    }
    return line;
}

static const char USAGE[] =
    "usage: modelreceipt [--threads N] [--chunk-mib N | --chunk-kib N] [--stripe-mib N | --stripe-kib N] [--no-neon]\n"
    "                    [--no-tensors] [--merkle] [--merkle-leaves] [--include-configs] [--expect HEX] [--timing]\n"
    "                    [--salt HEX | --salt-file PATH] [--determinism-class D0|D1|D2|D3]\n"
    "                    [--float-audit [--scalar | --parity]] [--quant-audit [--quant-bits N]] <dir | shard.safetensors>\n"
    "       modelreceipt probe\n"
    "       modelreceipt diff [--limit N] <receipt_a.json> <receipt_b.json>\n"
    "       modelreceipt proof [--shard FILE] <receipt.json> <tensor_name | config:file_name>\n"
    "       modelreceipt verify-proof [--root HEX] [--leaf-count N] <proof.json>\n";

int main(int argc, char **argv) {
    if (argc >= 2 && !strcmp(argv[1], "diff")) return diff_main(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "proof")) return proof_main(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "verify-proof")) return verify_main(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "probe")) return mr_probe_main(argc, argv);
    mr_opts opts;
    mr_opts_default(&opts);
    int with_tensors = 1, timing = 0, merkle = 0, leaves = 0, configs = 0, fa = 0, fa_scalar = 0, fa_parity = 0;
    int qa = 0, qa_bits = 4, qa_bits_cli = 0;
    long long threads = (long long)opts.threads;
    size_t chunk = MR_CHUNK_DEFAULT;
    const char *expect = NULL;
    const char *salt_hex = NULL, *salt_file = NULL, *det_class = "UNSPECIFIED";
    uint8_t salt[MR_SALT_MAX];
    size_t salt_len = 0;
    char **inputs = (char **)calloc((size_t)argc + 1, sizeof(char *));
    size_t nin = 0;
    if (!inputs) { fprintf(stderr, "out of memory\n"); return 2; }
    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "--threads") || !strcmp(argv[i], "-j")) && i + 1 < argc) threads = num_arg(argv[++i], 1, MR_THREADS_MAX);
        else if (!strcmp(argv[i], "--chunk-mib") && i + 1 < argc) chunk = (size_t)atoi(argv[++i]) << 20;
        else if (!strcmp(argv[i], "--chunk-kib") && i + 1 < argc) chunk = (size_t)atoi(argv[++i]) << 10;
        else if ((!strcmp(argv[i], "--stripe-mib") || !strcmp(argv[i], "--stripe-kib")) && i + 1 < argc) {
            int mib = !strcmp(argv[i], "--stripe-mib");
            long long v = num_arg(argv[++i], 0, mib ? 65536 : 67108864);
            if (v < 0) { fprintf(stderr, "%s must be a whole number (0 = never split a tensor)\n", argv[i - 1]); free(inputs); return 1; }
            opts.stripe = (uint64_t)v << (mib ? 20 : 10);
        }
        else if (!strcmp(argv[i], "--no-neon")) opts.scalar = 1;
        else if (!strcmp(argv[i], "--no-tensors")) with_tensors = 0;
        else if (!strcmp(argv[i], "--merkle")) merkle = 1;
        else if (!strcmp(argv[i], "--merkle-leaves")) merkle = leaves = 1;
        else if (!strcmp(argv[i], "--include-configs")) configs = 1;
        else if (!strcmp(argv[i], "--float-audit")) fa = 1;
        else if (!strcmp(argv[i], "--quant-audit")) qa = 1;
        else if (!strcmp(argv[i], "--quant-bits") && i + 1 < argc) {
            long long v = num_arg(argv[++i], 1, 32);
            if (v < 0) { fprintf(stderr, "--quant-bits must be an integer between 1 and 32\n"); free(inputs); return 1; }
            qa_bits = (int)v;
            qa_bits_cli = 1;
        }
        else if (!strcmp(argv[i], "--scalar")) fa_scalar = 1;
        else if (!strcmp(argv[i], "--parity") || !strcmp(argv[i], "--paritaet")) fa_parity = 1;
        else if (!strcmp(argv[i], "--timing")) timing = 1;
        else if (!strcmp(argv[i], "--expect") && i + 1 < argc) expect = argv[++i];
        else if (!strcmp(argv[i], "--salt") && i + 1 < argc) salt_hex = argv[++i];
        else if (!strcmp(argv[i], "--salt-file") && i + 1 < argc) salt_file = argv[++i];
        else if (!strcmp(argv[i], "--determinism-class") && i + 1 < argc) {
            det_class = determinism_name(argv[++i]);
            if (!det_class) { fprintf(stderr, "--determinism-class must be D0, D1, D2 or D3 (or D0_BIT_EXACT, D1_LOGIT_BOUNDED, D2_TOPK, D3_BEST_EFFORT)\n"); free(inputs); return 1; }
        }
        else if (!strcmp(argv[i], "--version")) {
            printf("modelreceipt %s sha256_hw=%d neon=%d float_audit=%s\n", MR_VERSION, mr_sha256_hw(), mr_neon(), MR_FA_VERSION);
            free(inputs);
            return 0;
        }
        else if (argv[i][0] == '-' && argv[i][1]) { fprintf(stderr, "unknown option %s\n", argv[i]); free(inputs); return 1; }
        else inputs[nin++] = argv[i];
    }
    if (nin != 1 || threads < 1) {
        fputs(USAGE, stderr);
        free(inputs);
        return 1;
    }
    opts.threads = (unsigned)threads;
    if ((fa_scalar || fa_parity) && !fa) { fprintf(stderr, "--scalar and --parity need --float-audit\n"); free(inputs); return 1; }
    if (qa_bits_cli && !qa) { fprintf(stderr, "--quant-bits needs --quant-audit\n"); free(inputs); return 1; }
    if (fa_scalar && fa_parity) { fprintf(stderr, "use either --scalar or --parity, not both\n"); free(inputs); return 1; }
    if (fa) opts.float_audit = 1 + (fa_parity ? MR_FA_PARITY : (fa_scalar || opts.scalar) ? MR_FA_SCALAR : MR_FA_AUTO);
    if (salt_hex && salt_file) { fprintf(stderr, "use either --salt or --salt-file, not both\n"); free(inputs); return 1; }
    int salted = 0;
    if (salt_hex || salt_file) {
        char *line = salt_file ? read_first_line(salt_file) : NULL;
        if (salt_file && !line) { fprintf(stderr, "cannot read --salt-file\n"); free(inputs); return 1; }
        int bad = mr_salt_parse(line ? line : salt_hex, salt, &salt_len);
        free(line);
        if (bad) { fprintf(stderr, "salt must be 32 to 256 hex digits (16 to 128 bytes)\n"); free(inputs); return 1; }
        salted = 1;
    }
    if (chunk < 4096 || chunk > (256u << 20)) chunk = MR_CHUNK_DEFAULT;
    opts.chunk = chunk;

    const char *root = inputs[0];
    struct stat sb;
    if (stat(root, &sb) != 0) { fprintf(stderr, "cannot stat %s\n", root); free(inputs); return 1; }
    char **paths = NULL;
    size_t np = 0, nun = 0, ncfg = 0;
    char *dir = NULL;
    unsup *un = NULL;
    mr_config cfg[MR_CONFIG_COUNT];
    memset(cfg, 0, sizeof cfg);
    if (configs && !S_ISDIR(sb.st_mode)) { fprintf(stderr, "--include-configs needs a model directory\n"); free(inputs); return 1; }
    if (S_ISDIR(sb.st_mode)) {
        dir = strdup(root);
        DIR *d = opendir(root);
        if (!d) { fprintf(stderr, "cannot open dir\n"); free(dir); free(inputs); return 1; }
        struct dirent *e;
        size_t cap = 16;
        paths = (char **)malloc(cap * sizeof(char *));
        while (paths && (e = readdir(d)) != NULL) {
            size_t l = strlen(e->d_name);
            if (l > 12 && !strcmp(e->d_name + l - 12, ".safetensors")) {
                if (np == cap) {
                    char **grown = (char **)realloc(paths, 2 * cap * sizeof(char *));
                    if (!grown) break;
                    paths = grown;
                    cap *= 2;
                }
                size_t pl = strlen(root) + l + 2;
                paths[np] = (char *)malloc(pl);
                if (!paths[np]) break;
                snprintf(paths[np], pl, "%s/%s", root, e->d_name);
                np++;
            } else if (configs && weight_like(e->d_name)) {
                char wp[4096];
                const char *label = NULL;
                snprintf(wp, sizeof wp, "%s/%s", root, e->d_name);
                if (mr_sniff_path(wp, &label)) {
                    unsup *g = (unsup *)realloc(un, (nun + 1) * sizeof(unsup));
                    if (!g) break;
                    un = g;
                    if (!(un[nun].name = strdup(e->d_name))) break;
                    un[nun++].label = label;
                }
            }
        }
        closedir(d);
        if (paths) qsort(paths, np, sizeof(char *), cmp_str);
        if (un) qsort(un, nun, sizeof(unsup), cmp_unsup);
        for (size_t k = 0; configs && k < MR_CONFIG_COUNT; k++) {   /* MR_CONFIG_NAMES is sorted: so is cfg */
            struct stat ls;
            size_t pl = strlen(root) + strlen(MR_CONFIG_NAMES[k]) + 2;
            char *cp = (char *)malloc(pl);
            if (!cp) { fprintf(stderr, "out of memory\n"); return 2; }
            snprintf(cp, pl, "%s/%s", root, MR_CONFIG_NAMES[k]);
            if (lstat(cp, &ls) != 0 && errno == ENOENT) { free(cp); continue; }
            cfg[ncfg].path = cp;
            cfg[ncfg++].name = cp + strlen(root) + 1;
        }
    } else {
        paths = (char **)malloc(sizeof(char *));
        if (paths && (paths[0] = strdup(root)) != NULL) np = 1;
    }
    if (np == 0) { fprintf(stderr, "no .safetensors files found\n"); free(paths); free(dir); free(inputs); return 1; }

    mr_shard *res = (mr_shard *)calloc(np, sizeof(mr_shard));
    mr_shard **sorted = (mr_shard **)malloc(np * sizeof(mr_shard *));
    if (!res || !sorted) { fprintf(stderr, "out of memory\n"); return 2; }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    mr_run_ex(paths, np, cfg, ncfg, &opts, res);
    if (salted) {
        for (size_t i = 0; i < np; i++)
            if (!res[i].err && mr_shard_apply_salt(&res[i], salt, salt_len) != 0) { res[i].err = MR_E_ALLOC; snprintf(res[i].errmsg, sizeof res[i].errmsg, "alloc"); }
        for (size_t i = 0; i < ncfg; i++)
            if (!cfg[i].err) mr_salted_commit('C', salt, salt_len, cfg[i].sha, cfg[i].sha);
    }

    /* canonical order: by file name */
    for (size_t i = 0; i < np; i++) { sorted[i] = &res[i]; if (!res[i].name) res[i].name = (char *)base_of(paths[i]); }
    qsort(sorted, np, sizeof(mr_shard *), cmp_shard_ptr);

    int any_err = nun != 0;
    uint64_t total_bytes = 0, total_tensors = 0;
    for (size_t i = 0; i < np; i++) {
        if (sorted[i]->err) any_err = 1;
        else { total_bytes += sorted[i]->file_size; total_tensors += sorted[i]->n; }
        if (sorted[i]->err == MR_E_FORMAT) fprintf(stderr, "%s: %s\n", sorted[i]->name, sorted[i]->errmsg);
    }
    for (size_t i = 0; i < ncfg; i++)
        if (cfg[i].err) { any_err = 1; fprintf(stderr, "%s: %s %s\n", cfg[i].name, mr_err_name(cfg[i].err), cfg[i].errmsg); }
    for (size_t i = 0; i < nun; i++) fprintf(stderr, "%s: unsupported_format: %s is not safetensors\n", un[i].name, un[i].label);
    mr_buf fab = {0};
    uint64_t fa_warn = 0;
    if (fa) {
        int pe = mr_fa_pair(sorted, np);
        if (pe) { fprintf(stderr, "float audit: %s while reading a partner column\n", mr_err_name(pe)); return 2; }
        if (mr_fa_json(&fab, sorted, np, &fa_warn) || fab.oom) {
            fprintf(stderr, fab.oom ? "out of memory\n" : "float audit: internal error (invariant broken or NEON != scalar)\n");
            return fab.oom ? 2 : 70;
        }
    }
    mr_buf qab = {0};
    if (qa) {
        int qbits = qa_bits;
        const char *qsrc = "cli";
        if (!qa_bits_cli) {
            if (mr_qa_bits_from_config(root, dir != NULL, &qbits)) qsrc = "config_json";
            else { qbits = 4; qsrc = "default_assumed"; }
        }
        int qe = mr_qa_run(&qab, sorted, np, qbits, qsrc);
        if (qe || qab.oom) {
            fprintf(stderr, qe == MR_E_ALLOC || qab.oom ? "out of memory\n" : "quant audit: %s while reading scales/biases\n",
                    mr_err_name(qe ? qe : MR_E_ALLOC));
            return 2;
        }
    }
    uint8_t mh[32];
    char mhx[65] = "", trx[65] = "", brx[65] = "";
    mr_tree tree, btree;
    memset(&tree, 0, sizeof tree);
    memset(&btree, 0, sizeof btree);
    if (!any_err) { mr_model_hash_ex(sorted, np, salted, mh); mr_hex32(mh, mhx); }
    if (merkle && !any_err) {
        if (mr_model_tree(sorted, np, &tree) != 0) { fprintf(stderr, "out of memory\n"); return 2; }
        mr_hex32(tree.root, trx);
        if (configs) {
            if (mr_bundle_tree(sorted, np, cfg, ncfg, &btree) != 0) { fprintf(stderr, "out of memory\n"); return 2; }
            mr_hex32(btree.root, brx);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double wall = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;

    mr_buf out = {0}, fnd = {0}, idx = {0};
    int first = 1, worst = 0, idx_state = -2;
    for (size_t i = 0; i < np; i++) if (!sorted[i]->err) mr_findings_json(&fnd, sorted[i], &first, &worst);
    if (dir) {
        char ip[4096];
        snprintf(ip, sizeof ip, "%s/model.safetensors.index.json", dir);
        if (stat(ip, &sb) == 0) {
            idx_state = mr_index_check(ip, sorted, np, &idx);
            if (idx_state < 0) { mr_buf_printf(&idx, "{\"present\":true,\"ok\":false,\"error\":\"unreadable or invalid index json\"}"); }
            if (idx_state != 0 && worst < 1) worst = 1;
        }
    }
    const char *status = any_err ? "FAIL" : worst == 2 ? "FAIL" : worst == 1 ? "WARN" : "OK";
    const char *rver = qa ? MR_VERSION_QA : fa ? MR_VERSION_FA : MR_VERSION;
    mr_buf_printf(&out, "{\"modelreceipt\":\"%s\",\"status\":\"%s\",\"model_receipt_sha256\":", rver, status);
    if (any_err) mr_buf_printf(&out, "null"); else mr_buf_printf(&out, "\"%s\"", mhx);
    mr_buf_printf(&out, ",\"salted\":%s", salted ? "true" : "false");
    if (salted) {
        uint8_t sid[32];
        char sidx[65];
        mr_sha256_oneshot(salt, salt_len, sid);
        mr_hex32(sid, sidx);
        mr_buf_printf(&out, ",\"salt_sha256\":\"%s\",\"salt_scope\":[\"tensor_sha256\",\"header_sha256\",\"file_sha256\"%s]", sidx,
                      configs ? ",\"config_sha256\"" : "");
    }
    mr_buf_printf(&out, ",\"determinism_class\":\"%s\"", det_class);
    if (merkle) {
        mr_buf_printf(&out, ",\"merkle_scheme\":\"%s\"", MR_MERKLE_SCHEME);
        if (any_err) mr_buf_printf(&out, ",\"merkle_root_sha256\":null,\"merkle_leaf_count\":null");
        else mr_buf_printf(&out, ",\"merkle_root_sha256\":\"%s\",\"merkle_leaf_count\":%zu", trx, tree.n);
        if (configs) {
            mr_buf_printf(&out, ",\"bundle_merkle_scheme\":\"%s+%s\"", MR_MERKLE_SCHEME, MR_CONFIG_SCHEME);
            if (any_err) mr_buf_printf(&out, ",\"bundle_merkle_root_sha256\":null,\"bundle_merkle_leaf_count\":null");
            else mr_buf_printf(&out, ",\"bundle_merkle_root_sha256\":\"%s\",\"bundle_merkle_leaf_count\":%zu", brx, btree.n);
        }
    }
    mr_buf_printf(&out, ",\"shard_count\":%zu,\"total_bytes\":%llu,\"tensor_count\":%llu,\"shards\":[", np, (unsigned long long)total_bytes, (unsigned long long)total_tensors);
    for (size_t i = 0; i < np; i++) {
        if (i) mr_buf_printf(&out, ",");
        mr_shard_json(&out, sorted[i], with_tensors);
    }
    mr_buf_printf(&out, "]");
    if (configs) {
        mr_buf_printf(&out, ",\"config_files\":[");
        for (size_t i = 0; i < ncfg; i++) {
            mr_buf_printf(&out, i ? ",{\"name\":" : "{\"name\":");
            mr_buf_json_str(&out, cfg[i].name, strlen(cfg[i].name));
            if (cfg[i].err) {
                mr_buf_printf(&out, ",\"error\":\"%s\",\"message\":", mr_err_name(cfg[i].err));
                mr_buf_json_str(&out, cfg[i].errmsg, strlen(cfg[i].errmsg));
                mr_buf_printf(&out, "}");
            } else {
                char hx[65];
                mr_hex32(cfg[i].sha, hx);
                mr_buf_printf(&out, ",\"bytes\":%llu,\"sha256\":\"%s\"}", (unsigned long long)cfg[i].size, hx);
            }
        }
        mr_buf_printf(&out, "],\"unsupported_files\":[");
        for (size_t i = 0; i < nun; i++) {
            mr_buf_printf(&out, i ? ",{\"name\":" : "{\"name\":");
            mr_buf_json_str(&out, un[i].name, strlen(un[i].name));
            mr_buf_printf(&out, ",\"error\":\"FORMAT\",\"message\":\"unsupported_format: %s is not safetensors\"}", un[i].label);
        }
        mr_buf_printf(&out, "]");
    }
    mr_buf_printf(&out, ",\"index_check\":%s,\"findings\":[%s]", idx.len ? idx.p : "null", fnd.len ? fnd.p : "");
    if (leaves && !any_err) mr_merkle_leaves_json(&out, sorted, np, &tree);
    if (fa) mr_buf_printf(&out, ",\"float_audit\":%s", fab.p);
    mr_buf_free(&fab);
    if (qa) mr_buf_printf(&out, ",\"quant_audit\":%s", qab.p);
    mr_buf_free(&qab);
    mr_buf_printf(&out, "}\n");
    if (out.oom) { fprintf(stderr, "out of memory\n"); return 2; }
    fwrite(out.p, 1, out.len, stdout);

    if (timing) {
        struct rusage ru;
        getrusage(RUSAGE_SELF, &ru);
#if defined(__APPLE__)
        double rss_mib = (double)ru.ru_maxrss / (1024.0 * 1024.0); /* bytes */
#else
        double rss_mib = (double)ru.ru_maxrss / 1024.0;            /* KiB */
#endif
        double gib = (double)total_bytes / (1024.0 * 1024.0 * 1024.0);
        fprintf(stderr, "{\"wall_s\":%.4f,\"bytes\":%llu,\"gib_per_s\":%.4f,\"peak_rss_mib\":%.2f,\"threads\":%u,\"sha256_hw\":%d,\"neon\":%d,"
                        "\"chunk_kib\":%zu,\"stripe_kib\":%llu,\"merkle\":%d}\n",
                wall, (unsigned long long)total_bytes, wall > 0 ? gib / wall : 0.0, rss_mib, opts.threads, mr_sha256_hw(),
                mr_neon() && !opts.scalar, opts.chunk >> 10, (unsigned long long)(opts.stripe >> 10), merkle);
    }
    int rc = 0;
    if (any_err) rc = 2;
    else if (expect && strcmp(expect, mhx) != 0) rc = 3;
    else if (worst == 2) rc = 5;
    for (size_t i = 0; i < np; i++) { mr_shard_free(&res[i]); free(paths[i]); }
    mr_tree_free(&tree);
    mr_tree_free(&btree);
    for (size_t i = 0; i < ncfg; i++) free(cfg[i].path);
    for (size_t i = 0; i < nun; i++) free(un[i].name);
    free(un);
    mr_buf_free(&out); mr_buf_free(&fnd); mr_buf_free(&idx);
    free(res); free(paths); free(sorted); free(inputs); free(dir);
    return rc;
}

/* the hardware probe is part of this translation unit, so the two-file build line of version 1.2 keeps building the tool */
#include "mr_probe.c"
