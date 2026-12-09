/* ModelReceipt 1.3 float audit -- integer-only classification of BF16 / F16 bits. See float_audit.h.
 * SPDX-License-Identifier: Apache-2.0
 *
 * This file must stay free of floating-point instructions (the release gate disassembles float_audit.o and counts them):
 * no float or double, no %f, only integer NEON instructions. It is compiled on its own for that check and included once
 * at the end of modelreceipt.c, so the plain two-file build line of version 1.2 still builds the whole tool. */
#include <string.h>

#include "float_audit.h"
#include "modelreceipt.h"

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(MR_PORTABLE)
#define MR_FA_NEON 1
#include <arm_neon.h>
#else
#define MR_FA_NEON 0
#endif

int mr_fa_neon(void) { return MR_FA_NEON; }

/* ------------------------------------------------------------------ scalar reference (the norm) */
static unsigned fa_load(const uint8_t *p, size_t i) { return (unsigned)p[2 * i] | ((unsigned)p[2 * i + 1] << 8); }

static void fa_class(int f16, unsigned b, mr_fa_counts *z) {
    unsigned e, m, s = b >> 15, emax, high;
    if (f16) { e = (b >> 10) & 0x1Fu; m = b & 0x3FFu; emax = 0x1Fu; high = (e == 30u); }
    else { e = (b >> 7) & 0xFFu; m = b & 0x7Fu; emax = 0xFFu; high = (e >= 253u); }
    if (e == 0u) {
        if (m == 0u) { if (s) z->zero_neg++; else z->zero_pos++; }
        else { if (s) z->sub_neg++; else z->sub_pos++; z->sub_min += (m == 1u); }
    } else if (e == emax) {
        if (m) z->nan++; else z->inf++;
    } else {
        z->normal++;
        z->high += high;
    }
}

void mr_fa_count_scalar(int f16, const uint8_t *p, size_t n, mr_fa_counts *c) {
    memset(c, 0, sizeof *c);
    for (size_t i = 0; i < n; i++) fa_class(f16, fa_load(p, i), c);
}

static int fa_is_sub(int f16, unsigned b) {
    return f16 ? ((b & 0x7C00u) == 0u && (b & 0x3FFu) != 0u) : ((b & 0x7F80u) == 0u && (b & 0x7Fu) != 0u);
}

/* ------------------------------------------------------------------ NEON (integer lanes only) */
#if MR_FA_NEON
/* sum of the eight 16-bit lanes through memory and plain integer loads (volatile: the compiler must not vectorise this again).
 * The horizontal-add intrinsics and lane extracts make it move the result with FMOV, and the audit promises that float_audit.o
 * holds no instruction of the floating-point family at all */
static uint64_t fa_hsum(uint16x8_t a) {
    uint16_t t[8];
    vst1q_u16(t, a);
    const volatile uint16_t *v = t;
    return (uint64_t)v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];
}

static void fa_count_neon(int f16, const uint8_t *p, size_t n, mr_fa_counts *c) {
    const uint16x8_t EXM = vdupq_n_u16(f16 ? 0x7C00 : 0x7F80), MAN = vdupq_n_u16(f16 ? 0x03FF : 0x007F);
    const uint16x8_t SGN = vdupq_n_u16(0x8000), ABS = vdupq_n_u16(0x7FFF), ONE = vdupq_n_u16(1);
    const uint16x8_t HIG = vdupq_n_u16(f16 ? 0x7800 : 0x7E80), ZER = vdupq_n_u16(0);
    uint64_t zero = 0, zero_n = 0, sub = 0, sub_n = 0, smin = 0, inf = 0, nan = 0, high = 0;
    size_t i = 0;
    while (n - i >= 8) {
        size_t steps = (n - i) / 8;
        if (steps > 4096) steps = 4096; /* 16-bit lanes: at most 4096 per lane before the flush */
        uint16x8_t a_zero = ZER, a_zero_n = ZER, a_sub = ZER, a_sub_n = ZER, a_min = ZER, a_inf = ZER, a_nan = ZER, a_high = ZER;
        for (size_t k = 0; k < steps; k++, i += 8) {
            uint16x8_t v = vreinterpretq_u16_u8(vld1q_u8(p + 2 * i)); /* no alignment assumption */
            uint16x8_t ex = vandq_u16(v, EXM);
            uint16x8_t e0 = vceqq_u16(ex, ZER);
            uint16x8_t emx = vceqq_u16(ex, EXM);
            uint16x8_t mnz = vtstq_u16(v, MAN);
            uint16x8_t neg = vtstq_u16(v, SGN);
            uint16x8_t s = vandq_u16(e0, mnz);
            uint16x8_t z = vbicq_u16(e0, mnz);
            a_sub = vsubq_u16(a_sub, s);
            a_sub_n = vsubq_u16(a_sub_n, vandq_u16(s, neg));
            a_zero = vsubq_u16(a_zero, z);
            a_zero_n = vsubq_u16(a_zero_n, vandq_u16(z, neg));
            a_min = vsubq_u16(a_min, vceqq_u16(vandq_u16(v, ABS), ONE));
            a_nan = vsubq_u16(a_nan, vandq_u16(emx, mnz));
            a_inf = vsubq_u16(a_inf, vbicq_u16(emx, mnz));
            a_high = vsubq_u16(a_high, vbicq_u16(vcgeq_u16(ex, HIG), emx));
        }
        zero += fa_hsum(a_zero);
        zero_n += fa_hsum(a_zero_n);
        sub += fa_hsum(a_sub);
        sub_n += fa_hsum(a_sub_n);
        smin += fa_hsum(a_min);
        inf += fa_hsum(a_inf);
        nan += fa_hsum(a_nan);
        high += fa_hsum(a_high);
    }
    mr_fa_counts t;
    mr_fa_count_scalar(f16, p + 2 * i, n - i, &t); /* tail < 8 elements */
    uint64_t done = (uint64_t)i;
    c->zero_neg = zero_n + t.zero_neg;
    c->zero_pos = (zero - zero_n) + t.zero_pos;
    c->sub_neg = sub_n + t.sub_neg;
    c->sub_pos = (sub - sub_n) + t.sub_pos;
    c->sub_min = smin + t.sub_min;
    c->inf = inf + t.inf;
    c->nan = nan + t.nan;
    c->high = high + t.high;
    c->normal = (done - zero - sub - inf - nan) + t.normal; /* derived */
}
#endif

int mr_fa_count(int f16, const uint8_t *p, size_t n, int mode, mr_fa_counts *c) {
#if MR_FA_NEON
    if (mode == MR_FA_SCALAR) { mr_fa_count_scalar(f16, p, n, c); return 0; }
    fa_count_neon(f16, p, n, c);
    if (mode == MR_FA_PARITY) {
        mr_fa_counts r;
        mr_fa_count_scalar(f16, p, n, &r);
        if (memcmp(&r, c, sizeof r) != 0) return -1;
    }
    return 0;
#else
    (void)mode;
    mr_fa_count_scalar(f16, p, n, c);
    return 0;
#endif
}

/* ------------------------------------------------------------------ rows */
static void fa_add(mr_fa_counts *a, const mr_fa_counts *b) {
    a->zero_pos += b->zero_pos; a->zero_neg += b->zero_neg; a->sub_pos += b->sub_pos; a->sub_neg += b->sub_neg;
    a->sub_min += b->sub_min; a->normal += b->normal; a->high += b->high; a->inf += b->inf; a->nan += b->nan;
}

/* a := a followed by b (pieces of the same row, in order) */
static void fa_row_join(mr_fa_row *a, const mr_fa_row *b) {
    uint64_t run = a->run > b->run ? a->run : b->run;
    if (a->suf + b->pre > run) run = a->suf + b->pre;
    uint64_t pre = a->pre == a->len ? a->len + b->pre : a->pre;
    uint64_t suf = b->suf == b->len ? b->len + a->suf : b->suf;
    a->sub += b->sub; a->sub_min += b->sub_min; a->normal += b->normal; a->high += b->high;
    a->inf += b->inf; a->nan += b->nan; a->nonzero += b->nonzero; a->len += b->len;
    a->pre = pre; a->suf = suf; a->run = run;
}

/* a complete row: rows_with_sub, flag rule, list */
static void fa_row_close(uint64_t cols, uint64_t row, const mr_fa_row *r, uint64_t *rows_with_sub, uint64_t *flagged,
                         uint64_t *rows_done, uint32_t *nhits, mr_fa_hit *hits) {
    (*rows_done)++;
    if (!r->sub) return;
    (*rows_with_sub)++;
    /* nonzero * 100 < cols * pct, without overflow: nonzero <= (cols * pct - 1) / 100 */
    uint64_t lim = cols > UINT64_MAX / MR_FA_DENSITY_PCT ? UINT64_MAX : cols * MR_FA_DENSITY_PCT;
    int dense_ok = r->nonzero <= (lim - 1u) / 100u;
    if (r->normal || r->inf || r->nan || !dense_ok) return;
    (*flagged)++;
    if (*nhits < MR_FA_LIST_MAX) {
        mr_fa_hit *h = &hits[(*nhits)++];
        h->row = row; h->nonzero = r->nonzero; h->sub_min = r->sub_min; h->run = r->run;
    }
}

void mr_fa_stream_begin(mr_fa_stream *s, int f16, uint64_t cols, uint64_t lo_elem, int mode, mr_fa_part *out) {
    memset(s, 0, sizeof *s);
    memset(out, 0, sizeof *out);
    s->f16 = f16;
    s->mode = mode;
    s->cols = cols;
    s->lo = s->pos = lo_elem;
    s->out = out;
}

static void fa_segment(mr_fa_stream *s, const uint8_t *p, uint64_t k, mr_fa_row *seg) {
    mr_fa_counts c;
    if (mr_fa_count(s->f16, p, (size_t)k, s->mode, &c) != 0) s->out->bad = 1;
    fa_add(&s->out->c, &c);
    memset(seg, 0, sizeof *seg);
    seg->sub = c.sub_pos + c.sub_neg;
    seg->sub_min = c.sub_min;
    seg->normal = c.normal;
    seg->high = c.high;
    seg->inf = c.inf;
    seg->nan = c.nan;
    seg->len = k;
    seg->nonzero = k - c.zero_pos - c.zero_neg;
    if (seg->sub == k) {
        seg->pre = seg->suf = seg->run = k;
    } else if (seg->sub) { /* rare: walk the piece for the subnormal runs */
        uint64_t cur = 0, i = 0;
        while (i < k && fa_is_sub(s->f16, fa_load(p, (size_t)i))) i++;
        seg->pre = i;
        for (i = 0; i < k; i++) {
            cur = fa_is_sub(s->f16, fa_load(p, (size_t)i)) ? cur + 1 : 0;
            if (cur > seg->run) seg->run = cur;
        }
        seg->suf = cur;
    }
}

void mr_fa_stream_feed(mr_fa_stream *s, const uint8_t *p, size_t nelem) {
    mr_fa_part *o = s->out;
    if (!s->cols) {
        mr_fa_row seg;
        if (nelem) fa_segment(s, p, nelem, &seg);
        s->pos += nelem;
        return;
    }
    while (nelem) {
        uint64_t row = s->pos / s->cols, off = s->pos % s->cols, k = s->cols - off;
        if (k > nelem) k = nelem;
        if (!s->cur_open) {
            s->cur_open = 1;
            s->cur_row = row;
            s->cur_head = (off != 0);
            memset(&s->cur, 0, sizeof s->cur);
        }
        mr_fa_row seg;
        fa_segment(s, p, k, &seg);
        fa_row_join(&s->cur, &seg);
        p += 2 * k;
        nelem -= (size_t)k;
        s->pos += k;
        if (off + k == s->cols) {
            if (s->cur_head) { o->has_head = 1; o->head_row = row; o->head = s->cur; }
            else fa_row_close(s->cols, row, &s->cur, &o->rows_with_sub, &o->flagged, &o->rows_done, &o->nhits, o->hits);
            s->cur_open = 0;
        }
    }
}

void mr_fa_stream_end(mr_fa_stream *s) {
    mr_fa_part *o = s->out;
    if (!s->cur_open) return;
    if (s->cur_head) { o->has_head = 1; o->head_row = s->cur_row; o->head = s->cur; } /* the range lies inside one row */
    else { o->has_tail = 1; o->tail_row = s->cur_row; o->tail = s->cur; }
    s->cur_open = 0;
}

/* ------------------------------------------------------------------ tensor */
void mr_fa_tensor_init(mr_fa_tensor *t, int f16, uint64_t elems, uint32_t ndim, const uint64_t *shape) {
    memset(t, 0, sizeof *t);
    t->f16 = f16;
    t->elems = elems;
    if (ndim == 2 && shape[1]) { t->rows = shape[0]; t->cols = shape[1]; }
}

static void fa_carry_close(mr_fa_tensor *t) {
    if (t->carry_open && t->carry.len == t->cols) {
        fa_row_close(t->cols, t->carry_row, &t->carry, &t->rows_with_sub, &t->flagged, &t->rows_done, &t->nhits, t->hits);
        t->carry_open = 0;
    }
}

void mr_fa_tensor_add(mr_fa_tensor *t, const mr_fa_part *p) {
    fa_add(&t->c, &p->c);
    t->bad |= p->bad;
    if (p->has_head) {
        if (t->carry_open && t->carry_row == p->head_row) fa_row_join(&t->carry, &p->head);
        else if (t->carry_open) t->bad = 1; /* parts out of order: never happens with a correct caller */
        else { t->carry_open = 1; t->carry_row = p->head_row; t->carry = p->head; }
        fa_carry_close(t);
    }
    if ((p->flagged || p->rows_done) && t->carry_open) t->bad = 1; /* a row left open before a complete one */
    t->rows_with_sub += p->rows_with_sub;
    t->flagged += p->flagged;
    t->rows_done += p->rows_done;
    for (uint32_t i = 0; i < p->nhits && t->nhits < MR_FA_LIST_MAX; i++) t->hits[t->nhits++] = p->hits[i];
    if (p->has_tail) {
        if (t->carry_open) t->bad = 1;
        t->carry_open = 1;
        t->carry_row = p->tail_row;
        t->carry = p->tail;
        fa_carry_close(t);
    }
}

void mr_fa_tensor_finish(mr_fa_tensor *t) {
    const mr_fa_counts *c = &t->c;
    uint64_t sub = c->sub_pos + c->sub_neg;
    uint64_t sum = c->zero_pos + c->zero_neg + sub + c->normal + c->inf + c->nan;
    if (sum != t->elems || c->sub_min > sub || c->high > c->normal || t->carry_open) t->bad = 1;
    if (t->cols && t->rows_done != t->rows) t->bad = 1;
    if (t->flagged > t->rows_with_sub || t->rows_with_sub > t->rows) t->bad = 1;
}

uint64_t mr_fa_column_high(int f16, const uint8_t *base, uint64_t rows, uint64_t cols, uint64_t col) {
    uint64_t k = 0;
    for (uint64_t r = 0; r < rows; r++) {
        mr_fa_counts c;
        memset(&c, 0, sizeof c);
        fa_class(f16, fa_load(base, (size_t)(r * cols + col)), &c);
        k += c.high;
    }
    return k;
}

uint64_t mr_fa_ppm(uint64_t a, uint64_t d) {
    if (!d) return 0;
    if (a <= UINT64_MAX / 1000000u) return a * 1000000u / d;
    /* a * 10^6 does not fit: six decimal long-division steps, each r * 10 = digit * d + r' by overflow-free additions */
    uint64_t q = a / d, r = a % d, frac = 0;
    for (int i = 0; i < 6; i++) {
        uint64_t acc = 0, digit = 0;
        for (int j = 0; j < 10; j++) {
            if (acc >= d - r) { acc -= d - r; digit++; }
            else acc += r;
        }
        frac = frac * 10u + digit;
        r = acc;
    }
    return q * 1000000u + frac;
}

int mr_fa_warn(const mr_fa_tensor *t) {
    uint64_t sub = t->c.sub_pos + t->c.sub_neg;
    if (t->flagged) return 1;
    if (t->cols && sub && t->c.sub_min > sub - t->c.sub_min && t->rows_with_sub <= t->rows / 100u) return 1;
    for (uint32_t i = 0; i < t->nhits; i++)
        if (t->pair == MR_FA_PAIR_OK && t->partner_high[i]) return 1;
    return 0;
}

/* ------------------------------------------------------------------ JSON (integers only) */
static const char *fa_pair_name(int p) {
    switch (p) {
    case MR_FA_PAIR_OK: return "paired";
    case MR_FA_PAIR_NONE: return "no_match";
    case MR_FA_PAIR_SHAPE: return "shape_mismatch";
    case MR_FA_PAIR_QUANT: return "partner_quantized";
    default: return "not_applicable";
    }
}

static void fa_frac(mr_buf *b, const char *key, uint64_t a, uint64_t d) {
    mr_buf_printf(b, ",\"%s_ppm\":%llu,\"%s_fraction\":[%llu,%llu]", key, (unsigned long long)mr_fa_ppm(a, d), key,
                  (unsigned long long)a, (unsigned long long)d);
}

int mr_fa_json(mr_buf *b, mr_shard *const *sh, size_t n, uint64_t *warn_count) {
    uint64_t skipped[MR_DTYPE_COUNT], classified = 0, warns = 0;
    int bad = 0, first = 1;
    memset(skipped, 0, sizeof skipped);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; !sh[i]->err && j < sh[i]->n; j++) {
            const mr_tensor *t = &sh[i]->t[j];
            if (t->fa) classified++;
            else if (t->dtype >= 0 && t->dtype < MR_DTYPE_COUNT) skipped[t->dtype]++;
        }
    mr_buf_printf(b, "{\"version\":\"%s\",\"scheme\":\"mr-float-audit-v1\",\"density_pct\":%u,\"rows_listed_max\":%u,"
                     "\"tensors_classified\":%llu,\"skipped\":{",
                  MR_FA_VERSION, MR_FA_DENSITY_PCT, MR_FA_LIST_MAX, (unsigned long long)classified);
    for (int d = 0; d < MR_DTYPE_COUNT; d++)
        if (skipped[d]) { mr_buf_printf(b, "%s\"%s\":%llu", first ? "" : ",", mr_dtype_name(d), (unsigned long long)skipped[d]); first = 0; }
    mr_buf_printf(b, "},\"tensors\":[");
    first = 1;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; !sh[i]->err && j < sh[i]->n; j++) {
            const mr_tensor *t = &sh[i]->t[j];
            const mr_fa_tensor *f = t->fa;
            if (!f) continue;
            const mr_fa_counts *c = &f->c;
            uint64_t sub = c->sub_pos + c->sub_neg;
            int warn = mr_fa_warn(f);
            bad |= f->bad;
            warns += (uint64_t)warn;
            mr_buf_printf(b, "%s{\"shard\":", first ? "" : ",");
            first = 0;
            mr_buf_json_str(b, sh[i]->name, strlen(sh[i]->name));
            mr_buf_printf(b, ",\"name\":");
            mr_buf_json_str(b, t->name, t->name_len);
            mr_buf_printf(b, ",\"dtype\":\"%s\",\"elements\":%llu,\"zero_pos\":%llu,\"zero_neg\":%llu,\"sub_pos\":%llu,\"sub_neg\":%llu,"
                             "\"sub_min\":%llu,\"normal\":%llu,\"high_scale\":%llu,\"inf\":%llu,\"nan\":%llu",
                          mr_dtype_name(t->dtype), (unsigned long long)f->elems, (unsigned long long)c->zero_pos,
                          (unsigned long long)c->zero_neg, (unsigned long long)c->sub_pos, (unsigned long long)c->sub_neg,
                          (unsigned long long)c->sub_min, (unsigned long long)c->normal, (unsigned long long)c->high,
                          (unsigned long long)c->inf, (unsigned long long)c->nan);
            fa_frac(b, "sub", sub, f->elems);
            fa_frac(b, "sub_min", c->sub_min, f->elems);
            if (!f->cols) {
                mr_buf_printf(b, ",\"cluster\":null");
            } else {
                mr_buf_printf(b, ",\"cluster\":{\"rows\":%llu,\"cols\":%llu,\"rows_with_sub\":%llu,\"flagged_rows\":%llu,\"flagged_list\":[",
                              (unsigned long long)f->rows, (unsigned long long)f->cols, (unsigned long long)f->rows_with_sub,
                              (unsigned long long)f->flagged);
                for (uint32_t h = 0; h < f->nhits; h++) {
                    const mr_fa_hit *x = &f->hits[h];
                    mr_buf_printf(b, "%s{\"row\":%llu,\"nonzero\":%llu,\"sub_min\":%llu,\"longest_sub_run\":%llu", h ? "," : "",
                                  (unsigned long long)x->row, (unsigned long long)x->nonzero, (unsigned long long)x->sub_min,
                                  (unsigned long long)x->run);
                    if (f->pair == MR_FA_PAIR_OK)
                        mr_buf_printf(b, ",\"partner_col_high\":%llu,\"partner_col_len\":%llu", (unsigned long long)f->partner_high[h],
                                      (unsigned long long)f->partner_len);
                    mr_buf_printf(b, "}");
                }
                mr_buf_printf(b, "]}");
            }
            mr_buf_printf(b, ",\"pair_status\":\"%s\",\"level\":\"%s\"}", fa_pair_name(f->pair), warn ? "WARN" : "INFO");
        }
    mr_buf_printf(b, "],\"warn_count\":%llu,\"limit\":\"%s\"}", (unsigned long long)warns, MR_FA_LIMIT);
    if (warn_count) *warn_count = warns;
    return bad;
}
