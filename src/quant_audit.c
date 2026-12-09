/* ModelReceipt quant audit (--quant-audit): static scale/bias contract auditing.
 * Included by modelreceipt.c (not float_audit.c, which stays integer-only). SPDX-License-Identifier: Apache-2.0 */
#include "quant_audit.h"

#define QA_EXACT_CAP 4096u
#define QA_EXP_LO (-40)
#define QA_EXP_HI 40
#define QA_OCTAVES (QA_EXP_HI - QA_EXP_LO + 1)
#define QA_SUB_BITS 4
#define QA_SUBS (1u << QA_SUB_BITS)
#define QA_NBINS (1u + 1u + (unsigned)QA_OCTAVES * QA_SUBS + 1u)
#define QA_CHUNK_ELEMS 65536u
#define QA_CFG_MAX (16u * 1024u * 1024u)

typedef struct {
    uint64_t cnt[QA_NBINS];
    double lo[QA_NBINS], hi[QA_NBINS];
} qa_hist;

typedef struct {
    uint64_t n;
    double *exact;
    size_t cap;
    qa_hist *hist;
} qa_qtrack;

typedef struct {
    const char *prefix;
    size_t prefix_len;
    size_t shard;
    size_t tensor;
    int is_bias;
} qa_entry;

typedef struct {
    uint64_t n_groups, n_nonfinite_s, n_nonfinite_b, n_zero_s;
    uint64_t n_finite_nz_s, n_finite_s, n_zero_anchor, n_boundary_z, n_neg_s;
    double max_abs_s;
    int has_max;
    const char *max_tensor;
    size_t max_tensor_len;
    uint64_t max_idx;
} qa_accum;

static int qa_dtype_ok(int d) { return d == MR_BF16 || d == MR_F16 || d == MR_F32; }

static void qa_count_dtype(const qa_entry *e, mr_shard *const *sh, uint64_t cnt[3], uint64_t *bf16_bytes) {
    if (!e) return;
    const mr_tensor *t = &sh[e->shard]->t[e->tensor];
    if (t->dtype == MR_BF16) {
        cnt[0]++;
        *bf16_bytes += t->end - t->begin;
    } else if (t->dtype == MR_F16) {
        cnt[1]++;
    } else if (t->dtype == MR_F32) {
        cnt[2]++;
    }
}

/* Decode little-endian BF16, F16, or F32 element using memcpy (strict-aliasing safe, zero UB). */
static MR_NOINLINE double qa_load_f(int dtype, const uint8_t *p) {
    if (dtype == MR_F32) {
        uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        float f = 0.0f;
        memcpy(&f, &u, sizeof f);
        return (double)f;
    }
    uint16_t raw = (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
    if (dtype == MR_BF16) {
        uint32_t u = (uint32_t)raw << 16;
        float f = 0.0f;
        memcpy(&f, &u, sizeof f);
        return (double)f;
    }
    /* F16: 1 sign, 5 exp (bias 15), 10 mantissa */
    unsigned sign = (raw >> 15) & 1u, e = (raw >> 10) & 0x1Fu, m = raw & 0x3FFu;
    if (e == 0x1Fu) return m ? (double)NAN : (sign ? -(double)INFINITY : (double)INFINITY);
    double v = (e == 0u) ? ldexp((double)m, -24) : ldexp((double)(m | 0x400u), (int)e - 25);
    return sign ? -v : v;
}

static unsigned qa_hist_bin(double a) {
    if (a == 0.0) return 0u;
    int exp = 0;
    double m = frexp(a, &exp);
    int oct = exp - 1;
    if (oct < QA_EXP_LO) return 1u;
    if (oct > QA_EXP_HI) return QA_NBINS - 1u;
    unsigned sub = (unsigned)((m - 0.5) * 2.0 * (double)QA_SUBS);
    if (sub >= QA_SUBS) sub = QA_SUBS - 1u;
    return 2u + (unsigned)(oct - QA_EXP_LO) * QA_SUBS + sub;
}

static void qa_hist_add(qa_hist *h, double a) {
    unsigned b = qa_hist_bin(a);
    if (h->cnt[b] == 0u) {
        h->lo[b] = h->hi[b] = a;
    } else {
        if (a < h->lo[b]) h->lo[b] = a;
        if (a > h->hi[b]) h->hi[b] = a;
    }
    h->cnt[b]++;
}

static void qa_qtrack_free(qa_qtrack *qt) {
    free(qt->exact);
    free(qt->hist);
    memset(qt, 0, sizeof *qt);
}

static void qa_qtrack_reset(qa_qtrack *qt) {
    qt->n = 0;
    if (qt->hist) memset(qt->hist, 0, sizeof *qt->hist);
}

static MR_NOINLINE int qa_qtrack_add(qa_qtrack *qt, double a) {
    if (!qt->hist && qt->n < QA_EXACT_CAP) {
        if (qt->n == qt->cap) {
            size_t nc = qt->cap ? qt->cap * 2u : 64u;
            if (nc > QA_EXACT_CAP) nc = QA_EXACT_CAP;
            double *np = (double *)realloc(qt->exact, nc * sizeof(double));
            if (!np) return -1;
            qt->exact = np;
            qt->cap = nc;
        }
        qt->exact[qt->n++] = a;
        return 0;
    }
    if (!qt->hist) {
        qt->hist = (qa_hist *)calloc(1, sizeof(qa_hist));
        if (!qt->hist) return -1;
        for (uint64_t i = 0; i < qt->n; i++) qa_hist_add(qt->hist, qt->exact[i]);
        free(qt->exact);
        qt->exact = NULL;
        qt->cap = 0;
    }
    qa_hist_add(qt->hist, a);
    qt->n++;
    return 0;
}

static int qa_cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static MR_NOINLINE double qa_qtrack_p999(qa_qtrack *qt) {
    if (qt->n == 0u) return 0.0;
    uint64_t r = ((qt->n - 1u) / 1000u) * 999u + (((qt->n - 1u) % 1000u) * 999u) / 1000u;
    if (!qt->hist) {
        qsort(qt->exact, (size_t)qt->n, sizeof(double), qa_cmp_double);
        return qt->exact[r];
    }
    uint64_t cum = 0;
    for (unsigned b = 0; b < QA_NBINS; b++) {
        uint64_t c = qt->hist->cnt[b];
        if (!c) continue;
        if (cum + c > r) {
            double lo = qt->hist->lo[b], hi = qt->hist->hi[b];
            if (lo == hi || c <= 1u) return lo;
            double frac = (double)(r - cum) / (double)(c - 1u);
            return lo + frac * (hi - lo);
        }
        cum += c;
    }
    return 0.0;
}

static int qa_cmp_entry(const void *a, const void *b) {
    const qa_entry *x = (const qa_entry *)a, *y = (const qa_entry *)b;
    size_t l = x->prefix_len < y->prefix_len ? x->prefix_len : y->prefix_len;
    int c = l ? memcmp(x->prefix, y->prefix, l) : 0;
    if (c) return c;
    if (x->prefix_len != y->prefix_len) return (x->prefix_len > y->prefix_len) - (x->prefix_len < y->prefix_len);
    if (x->is_bias != y->is_bias) return x->is_bias - y->is_bias;
    if (x->shard != y->shard) return (x->shard > y->shard) - (x->shard < y->shard);
    return (x->tensor > y->tensor) - (x->tensor < y->tensor);
}

static void qa_buf_num(mr_buf *b, double v) {
    if (!isfinite(v)) { mr_buf_printf(b, "null"); return; }
    if (v == 0.0) v = 0.0;
    mr_buf_printf(b, "%.12g", v);
}

static void qa_buf_str_null(mr_buf *b, const char *s, size_t len) {
    if (s) buf_json_str(b, s, len);
    else mr_buf_printf(b, "null");
}

static int qa_has_bits_field(const jparser *P, size_t obj, int *bits) {
    size_t bv = jget(P, obj, "bits");
    if (!bv || P->n[bv].t != J_NUM || !P->n[bv].isuint) return 0;
    if (P->n[bv].u < 1u || P->n[bv].u > 32u) return 0;
    *bits = (int)P->n[bv].u;
    return 1;
}

MR_NOINLINE int mr_qa_bits_from_config(const char *root, int is_dir, int *bits) {
    char path[4096];
    if (is_dir) {
        if (snprintf(path, sizeof path, "%s/config.json", root) >= (int)sizeof path) return 0;
    } else {
        const char *sl = strrchr(root, '/');
        if (!sl) {
            snprintf(path, sizeof path, "config.json");
        } else {
            size_t dl = (size_t)(sl - root);
            if (dl == 0) { if (snprintf(path, sizeof path, "/config.json") >= (int)sizeof path) return 0; }
            else if (dl + 13 >= sizeof path) return 0;
            else snprintf(path, sizeof path, "%.*s/config.json", (int)dl, root);
        }
    }
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || (uint64_t)st.st_size > QA_CFG_MAX) {
        close(fd);
        return 0;
    }
    size_t sz = (size_t)st.st_size;
    char *buf = (char *)malloc(sz + 1u);
    if (!buf) { close(fd); return 0; }
    int ok = 0;
    if (read_full_at(fd, buf, sz, 0) == 0) {
        buf[sz] = 0;
        jparser P;
        if (j_parse(&P, buf, sz) == 0 && P.n[0].t == J_OBJ) {
            size_t q = jget(&P, 0, "quantization");
            if (q && P.n[q].t == J_OBJ && qa_has_bits_field(&P, q, bits)) ok = 1;
            if (!ok) {
                q = jget(&P, 0, "quantization_config");
                if (q && P.n[q].t == J_OBJ && qa_has_bits_field(&P, q, bits)) ok = 1;
            }
        }
        j_free(&P);
    }
    free(buf);
    close(fd);
    return ok;
}

static MR_NOINLINE void qa_emit_metrics(mr_buf *b, const qa_accum *ac, double p999, int lev_warn) {
    double zfrac = ac->n_finite_nz_s ? (double)ac->n_zero_anchor / (double)ac->n_finite_nz_s : 0.0;
    double bzfrac = ac->n_zero_anchor ? (double)ac->n_boundary_z / (double)ac->n_zero_anchor : 0.0;
    double nfrac = ac->n_finite_s ? (double)ac->n_neg_s / (double)ac->n_finite_s : 0.0;
    double max_s = ac->has_max ? ac->max_abs_s : 0.0;
    int ratio_null = ac->has_max && p999 == 0.0 && max_s > 0.0;
    double ratio = (!ac->has_max || max_s == 0.0) ? 0.0 : (p999 > 0.0 ? max_s / p999 : 0.0);

    mr_buf_printf(b, "\"n_groups\":%llu,\"n_nonfinite_scales\":%llu,\"n_nonfinite_biases\":%llu,\"n_zero_scales\":%llu,"
                     "\"n_finite_nonzero_scales\":%llu,\"n_zero_anchored\":%llu,\"n_boundary_z\":%llu,\"n_neg_scales\":%llu,"
                     "\"zero_anchor_frac\":",
                  (unsigned long long)ac->n_groups, (unsigned long long)ac->n_nonfinite_s,
                  (unsigned long long)ac->n_nonfinite_b, (unsigned long long)ac->n_zero_s,
                  (unsigned long long)ac->n_finite_nz_s, (unsigned long long)ac->n_zero_anchor,
                  (unsigned long long)ac->n_boundary_z, (unsigned long long)ac->n_neg_s);
    qa_buf_num(b, zfrac);
    mr_buf_printf(b, ",\"boundary_z_frac\":");
    qa_buf_num(b, bzfrac);
    mr_buf_printf(b, ",\"neg_scale_frac\":");
    qa_buf_num(b, nfrac);
    mr_buf_printf(b, ",\"neg_scale_informational_lossless_relabeling\":true,\"max_abs_scale\":");
    qa_buf_num(b, max_s);
    mr_buf_printf(b, ",\"max_abs_scale_tensor\":");
    qa_buf_str_null(b, ac->has_max ? ac->max_tensor : NULL, ac->max_tensor_len);
    if (ac->has_max) mr_buf_printf(b, ",\"max_abs_scale_index\":%llu", (unsigned long long)ac->max_idx);
    else mr_buf_printf(b, ",\"max_abs_scale_index\":null");
    mr_buf_printf(b, ",\"p999_abs_scale\":");
    qa_buf_num(b, ac->has_max ? p999 : 0.0);
    mr_buf_printf(b, ",\"scale_p999_ratio\":");
    if (ratio_null) mr_buf_printf(b, "null");
    else qa_buf_num(b, ratio);
    mr_buf_printf(b, ",\"leverage_warning\":%s", lev_warn ? "true" : "false");
}

static int qa_lev_warn(const qa_accum *ac, double p999) {
    if (ac->n_nonfinite_s > 0u || ac->n_nonfinite_b > 0u) return 1;
    if (!ac->has_max || ac->max_abs_s <= 1.0) return 0;
    if (p999 <= 0.0) return 1;
    return (ac->max_abs_s / p999) > 50.0;
}

static void qa_merge_accum(qa_accum *dst, const qa_accum *src) {
    dst->n_groups += src->n_groups;
    dst->n_nonfinite_s += src->n_nonfinite_s;
    dst->n_nonfinite_b += src->n_nonfinite_b;
    dst->n_zero_s += src->n_zero_s;
    dst->n_finite_nz_s += src->n_finite_nz_s;
    dst->n_finite_s += src->n_finite_s;
    dst->n_zero_anchor += src->n_zero_anchor;
    dst->n_boundary_z += src->n_boundary_z;
    dst->n_neg_s += src->n_neg_s;
    if (src->has_max && (!dst->has_max || src->max_abs_s > dst->max_abs_s)) {
        dst->has_max = 1;
        dst->max_abs_s = src->max_abs_s;
        dst->max_tensor = src->max_tensor;
        dst->max_tensor_len = src->max_tensor_len;
        dst->max_idx = src->max_idx;
    }
}

MR_NOINLINE int mr_qa_run(mr_buf *b, mr_shard *const *sh, size_t n, int bits, const char *bits_source) {
    if (bits < 1) bits = 1;
    if (bits > 32) bits = 32;
    size_t cap = 64u, nent_qa = 0;
    qa_entry *ents = (qa_entry *)malloc(cap * sizeof(qa_entry));
    int *fds = (int *)malloc((n ? n : 1u) * sizeof(int));
    uint8_t *sbuf = (uint8_t *)malloc(QA_CHUNK_ELEMS * 4u);
    uint8_t *bbuf = (uint8_t *)malloc(QA_CHUNK_ELEMS * 4u);
    if (!ents || !fds || !sbuf || !bbuf) {
        free(ents); free(fds); free(sbuf); free(bbuf);
        return MR_E_ALLOC;
    }
    for (size_t i = 0; i < n; i++) fds[i] = -1;

    int rc = 0;
    for (size_t i = 0; i < n; i++) {
        if (sh[i]->err) continue;
        for (size_t j = 0; j < sh[i]->n; j++) {
            const mr_tensor *t = &sh[i]->t[j];
            int is_b = -1;
            if (t->name_len >= 7u && memcmp(t->name + t->name_len - 7u, ".scales", 7u) == 0) is_b = 0;
            else if (t->name_len >= 7u && memcmp(t->name + t->name_len - 7u, ".biases", 7u) == 0) is_b = 1;
            if (is_b < 0) continue;
            if (nent_qa == cap) {
                if (cap > SIZE_MAX / (2u * sizeof(qa_entry))) { rc = MR_E_ALLOC; goto cleanup; }
                size_t nc = cap * 2u;
                qa_entry *np = (qa_entry *)realloc(ents, nc * sizeof(qa_entry));
                if (!np) { rc = MR_E_ALLOC; goto cleanup; }
                ents = np;
                cap = nc;
            }
            ents[nent_qa].prefix = t->name;
            ents[nent_qa].prefix_len = t->name_len - 7u;
            ents[nent_qa].shard = i;
            ents[nent_qa].tensor = j;
            ents[nent_qa].is_bias = is_b;
            nent_qa++;
        }
    }
    if (nent_qa > 1u) qsort(ents, nent_qa, sizeof(qa_entry), qa_cmp_entry);

    const uint64_t max_q = (1ULL << bits) - 1ULL;
    const double max_q_d = (double)max_q;

    qa_accum total;
    memset(&total, 0, sizeof total);
    qa_qtrack total_qt, pair_qt;
    memset(&total_qt, 0, sizeof total_qt);
    memset(&pair_qt, 0, sizeof pair_qt);

    uint64_t pair_cnt = 0, unp_cnt = 0, mis_cnt = 0, unsup_cnt = 0;
    uint64_t s_dt[3] = {0}, b_dt[3] = {0}, bf16_bytes = 0;
    int any_pair_lev = 0;
    mr_buf pairs_buf = {0};
    int first_pair = 1;

    for (size_t k = 0; k < nent_qa;) {
        size_t end = k + 1u;
        while (end < nent_qa && ents[end].prefix_len == ents[k].prefix_len &&
               (ents[k].prefix_len == 0 || memcmp(ents[end].prefix, ents[k].prefix, ents[k].prefix_len) == 0)) {
            end++;
        }
        size_t ns = 0, nb = 0;
        const qa_entry *se = NULL, *be = NULL;
        for (size_t p = k; p < end; p++) {
            if (!ents[p].is_bias) { ns++; if (!se) se = &ents[p]; }
            else { nb++; if (!be) be = &ents[p]; }
        }
        qa_count_dtype(se, sh, s_dt, &bf16_bytes);
        qa_count_dtype(be, sh, b_dt, &bf16_bytes);
        const char *status = "ok";
        if (ns == 1u && nb == 0u) { status = "unpaired_scales"; unp_cnt++; }
        else if (ns == 0u && nb == 1u) { status = "unpaired_biases"; unp_cnt++; }
        else if (ns != 1u || nb != 1u) { status = "duplicate_tensor"; mis_cnt++; }
        else {
            const mr_tensor *ts = &sh[se->shard]->t[se->tensor], *tb = &sh[be->shard]->t[be->tensor];
            if (!qa_dtype_ok(ts->dtype) || !qa_dtype_ok(tb->dtype)) {
                status = "unsupported_dtype";
                unsup_cnt++;
            } else if (ts->dtype != tb->dtype) {
                status = "dtype_mismatch";
                mis_cnt++;
            } else if (ts->ndim != tb->ndim) {
                status = "shape_mismatch";
                mis_cnt++;
            } else {
                for (uint32_t d = 0; d < ts->ndim; d++) {
                    if (ts->shape[d] != tb->shape[d]) { status = "shape_mismatch"; mis_cnt++; break; }
                }
            }
            if (strcmp(status, "ok") == 0) pair_cnt++;
        }

        qa_accum pac;
        memset(&pac, 0, sizeof pac);
        qa_qtrack_reset(&pair_qt);

        if (strcmp(status, "ok") == 0) {
            const mr_shard *ss = sh[se->shard], *sb = sh[be->shard];
            const mr_tensor *ts = &ss->t[se->tensor], *tb = &sb->t[be->tensor];
            size_t es = mr_dtype_size(ts->dtype);
            uint64_t ng = (ts->end - ts->begin) / es;
            pac.n_groups = ng;
            if (ng > 0u) {
                size_t si[2] = {se->shard, be->shard};
                for (int u = 0; u < 2; u++) {
                    if (fds[si[u]] < 0) {
                        const mr_shard *shd = sh[si[u]];
                        int fd = open(shd->path, O_RDONLY);
                        struct stat st;
                        if (fd < 0 || fstat(fd, &st) != 0 || (uint64_t)st.st_size != shd->file_size || !shd->file_size) {
                            if (fd >= 0) close(fd);
                            rc = MR_E_IO;
                            goto loop_err;
                        }
                        fds[si[u]] = fd;
                    }
                }
                int fds_s = fds[se->shard], fds_b = fds[be->shard];
                uint64_t soff = 8u + ss->header_len + ts->begin;
                uint64_t boff = 8u + sb->header_len + tb->begin;
                for (uint64_t done = 0; done < ng;) {
                    uint64_t chunk_e = ng - done;
                    if (chunk_e > QA_CHUNK_ELEMS) chunk_e = QA_CHUNK_ELEMS;
                    size_t nbytes = (size_t)chunk_e * es;
                    if (read_full_at(fds_s, sbuf, nbytes, soff + done * es) != 0 ||
                        read_full_at(fds_b, bbuf, nbytes, boff + done * es) != 0) {
                        rc = MR_E_IO;
                        goto loop_err;
                    }
                    for (uint64_t e = 0; e < chunk_e; e++) {
                        double s = qa_load_f(ts->dtype, sbuf + e * es);
                        double bv = qa_load_f(tb->dtype, bbuf + e * es);
                        int sf = isfinite(s), bf = isfinite(bv);
                        if (!sf) pac.n_nonfinite_s++;
                        if (!bf) pac.n_nonfinite_b++;
                        if (!sf) continue;
                        pac.n_finite_s++;
                        double abs_s = fabs(s);
                        if (!pac.has_max || abs_s > pac.max_abs_s) {
                            pac.has_max = 1;
                            pac.max_abs_s = abs_s;
                            pac.max_tensor = ts->name;
                            pac.max_tensor_len = ts->name_len;
                            pac.max_idx = done + e;
                        }
                        if (qa_qtrack_add(&pair_qt, abs_s) != 0 || qa_qtrack_add(&total_qt, abs_s) != 0) {
                            rc = MR_E_ALLOC;
                            goto loop_err;
                        }
                        if (s < 0.0) pac.n_neg_s++;
                        if (s == 0.0) {
                            pac.n_zero_s++;
                            continue;
                        }
                        pac.n_finite_nz_s++;
                        if (!bf) continue;
                        double ratio = -bv / s;
                        if (!isfinite(ratio)) continue;
                        if (fabs(ratio - round(ratio)) < 1e-2) {
                            pac.n_zero_anchor++;
                            if (ratio >= -1.0 && ratio <= max_q_d + 1.0) {
                                long long z = llround(ratio);
                                if (z == 0 || (z > 0 && (uint64_t)z == max_q)) pac.n_boundary_z++;
                            }
                        }
                    }
                    done += chunk_e;
                }
            }
        }

        double pp999 = qa_qtrack_p999(&pair_qt);
        int plev = (strcmp(status, "ok") == 0) ? qa_lev_warn(&pac, pp999) : 0;
        if (plev) any_pair_lev = 1;
        qa_merge_accum(&total, &pac);

        mr_buf_printf(&pairs_buf, "%s{\"prefix\":", first_pair ? "" : ",");
        first_pair = 0;
        buf_json_str(&pairs_buf, ents[k].prefix, ents[k].prefix_len);
        mr_buf_printf(&pairs_buf, ",\"status\":\"%s\",\"scales_tensor\":", status);
        qa_buf_str_null(&pairs_buf, se ? sh[se->shard]->t[se->tensor].name : NULL, se ? sh[se->shard]->t[se->tensor].name_len : 0);
        mr_buf_printf(&pairs_buf, ",\"biases_tensor\":");
        qa_buf_str_null(&pairs_buf, be ? sh[be->shard]->t[be->tensor].name : NULL, be ? sh[be->shard]->t[be->tensor].name_len : 0);
        mr_buf_printf(&pairs_buf, ",\"scales_shard\":");
        qa_buf_str_null(&pairs_buf, se ? sh[se->shard]->name : NULL, se ? strlen(sh[se->shard]->name) : 0);
        mr_buf_printf(&pairs_buf, ",\"biases_shard\":");
        qa_buf_str_null(&pairs_buf, be ? sh[be->shard]->name : NULL, be ? strlen(sh[be->shard]->name) : 0);
        mr_buf_printf(&pairs_buf, ",\"scales_dtype\":");
        qa_buf_str_null(&pairs_buf, se ? mr_dtype_name(sh[se->shard]->t[se->tensor].dtype) : NULL,
                        se ? strlen(mr_dtype_name(sh[se->shard]->t[se->tensor].dtype)) : 0);
        mr_buf_printf(&pairs_buf, ",\"biases_dtype\":");
        qa_buf_str_null(&pairs_buf, be ? mr_dtype_name(sh[be->shard]->t[be->tensor].dtype) : NULL,
                        be ? strlen(mr_dtype_name(sh[be->shard]->t[be->tensor].dtype)) : 0);
        mr_buf_printf(&pairs_buf, ",");
        qa_emit_metrics(&pairs_buf, &pac, pp999, plev);
        mr_buf_printf(&pairs_buf, "}");
        if (pairs_buf.oom) { rc = MR_E_ALLOC; goto loop_err; }
        k = end;
    }

    double tp999 = qa_qtrack_p999(&total_qt);
    int tlev = qa_lev_warn(&total, tp999) || any_pair_lev;
    int bf16_adv = (s_dt[0] > 0u || b_dt[0] > 0u);
    mr_buf_printf(b, "{\"version\":\"%s\",\"scheme\":\"mr-quant-audit-v1\",\"bits\":%d,\"bits_source\":\"%s\","
                     "\"pair_count\":%llu,\"unpaired_count\":%llu,\"mismatched_count\":%llu,\"unsupported_dtype_count\":%llu,"
                     "\"scales_dtype_pairs\":{\"bf16\":%llu,\"f16\":%llu,\"f32\":%llu},"
                     "\"biases_dtype_pairs\":{\"bf16\":%llu,\"f16\":%llu,\"f32\":%llu},"
                     "\"bf16_metadata_bytes\":%llu,\"bf16_metadata_advisory\":%s,",
                  MR_QA_VERSION, bits, bits_source, (unsigned long long)pair_cnt, (unsigned long long)unp_cnt,
                  (unsigned long long)mis_cnt, (unsigned long long)unsup_cnt,
                  (unsigned long long)s_dt[0], (unsigned long long)s_dt[1], (unsigned long long)s_dt[2],
                  (unsigned long long)b_dt[0], (unsigned long long)b_dt[1], (unsigned long long)b_dt[2],
                  (unsigned long long)bf16_bytes, bf16_adv ? "true" : "false");
    if (bf16_adv) {
        mr_buf_printf(b, "\"bf16_metadata_note\":\"BF16 affine metadata uses 7-bit mantissa vs FP16 10-bit "
                         "(64x coarser squared grid step at identical size)\",");
    }
    qa_emit_metrics(b, &total, tp999, tlev);
    mr_buf_printf(b, ",\"pairs\":[%s]}", pairs_buf.len ? pairs_buf.p : "");

loop_err:
    mr_buf_free(&pairs_buf);
    qa_qtrack_free(&pair_qt);
    qa_qtrack_free(&total_qt);
cleanup:
    for (size_t i = 0; i < n; i++) if (fds[i] >= 0) close(fds[i]);
    free(fds);
    free(ents);
    free(sbuf);
    free(bbuf);
    return rc;
}
