/* ModelReceipt 1.3 float audit (--float-audit): integer-only bit classification of BF16 and F16 tensors.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Every value is classified from its 16 raw bits; no floating-point instruction is used anywhere in float_audit.c, so the result
 * does not depend on FPCR.FZ / FZ16 / DN, the rounding mode or -ffast-math. Shares are integer ppm (rounded down) plus an exact
 * [numerator, denominator] pair.
 *
 *   BF16 (1/8/7, bias 127): e = (b >> 7) & 0xFF, m = b & 0x7F      F16 (1/5/10, bias 15): e = (h >> 10) & 0x1F, m = h & 0x3FF
 *   zero_pos / zero_neg   e == 0 && m == 0, by sign
 *   sub_pos / sub_neg     e == 0 && m != 0, by sign
 *   sub_min               (bits & 0x7FFF) == 0x0001 (subset of sub)
 *   normal                0 < e < emax
 *   high_scale            BF16: e >= 253, F16: e == 30 (subset of normal: the top finite binades)
 *   inf / nan             e == emax, m == 0 / m != 0
 *   invariant             zero + sub + normal + inf + nan == elements (checked for every tensor; violation = exit 70)
 *
 * Row cluster (2-D tensors [rows, cols], row-major): a row is flagged when sub >= 1, normal == inf == nan == 0 and
 * nonzero * 100 < cols * MR_FA_DENSITY_PCT. The result never depends on threads, read buffer or stripe size: a stripe that
 * starts or ends inside a row hands that partial row to the merge, which joins the parts in tensor order. */
#ifndef MR_FLOAT_AUDIT_H
#define MR_FLOAT_AUDIT_H

#include <stddef.h>
#include <stdint.h>

#define MR_FA_VERSION "1.3.0"
#define MR_FA_LIST_MAX 64u      /* flagged rows listed per tensor (all are counted) */
#define MR_FA_DENSITY_PCT 1u    /* row cluster: nonzero share below this many percent */
#define MR_FA_LIMIT                                                                                                              \
    "Static bit finding only. Not proof of a backdoor; no public base rate or false-positive rate exists; a behaviour test on " \
    "the serving stack remains mandatory."

enum { MR_FA_AUTO = 0, MR_FA_SCALAR = 1, MR_FA_PARITY = 2 };

typedef struct {
    uint64_t zero_pos, zero_neg, sub_pos, sub_neg, sub_min, normal, high, inf, nan;
} mr_fa_counts;

/* one row (or a piece of one row, in tensor order) */
typedef struct {
    uint64_t sub, sub_min, normal, high, inf, nan, nonzero, len;
    uint64_t pre, suf, run; /* subnormal run at the start, at the end, longest */
} mr_fa_row;

typedef struct { uint64_t row, nonzero, sub_min, run; } mr_fa_hit;

/* result of one contiguous element range of a tensor */
typedef struct {
    mr_fa_counts c;
    uint64_t rows_with_sub, flagged, rows_done;
    uint32_t nhits;
    int bad;                   /* parity or invariant violation inside this range */
    int has_head, has_tail;    /* pieces of rows that started before / end after this range */
    uint64_t head_row, tail_row;
    mr_fa_row head, tail;
    mr_fa_hit hits[MR_FA_LIST_MAX];
} mr_fa_part;

typedef struct {
    int f16, mode;
    uint64_t cols;             /* 0: not a 2-D tensor (no row cluster) */
    uint64_t lo, pos;          /* first element of the range, next element */
    uint64_t cur_row;
    int cur_open, cur_head;    /* a row is being collected; it started before lo */
    mr_fa_row cur;
    mr_fa_part *out;
} mr_fa_stream;

/* per audited tensor (mr_tensor.fa) */
enum { MR_FA_PAIR_NA = 0, MR_FA_PAIR_OK, MR_FA_PAIR_NONE, MR_FA_PAIR_SHAPE, MR_FA_PAIR_QUANT };
typedef struct {
    int f16;
    uint64_t elems, rows, cols;
    mr_fa_counts c;
    uint64_t rows_with_sub, flagged, rows_done;
    uint32_t nhits;
    int bad;
    int pair;                          /* MR_FA_PAIR_* (gate_proj tensors only) */
    uint64_t partner_len;              /* rows of the partner = length of one partner column */
    uint64_t partner_high[MR_FA_LIST_MAX];
    mr_fa_hit hits[MR_FA_LIST_MAX];
    /* merge carry */
    int carry_open;
    uint64_t carry_row;
    mr_fa_row carry;
} mr_fa_tensor;

int mr_fa_neon(void); /* 1 = NEON classification compiled in */

/* class counts of n 16-bit little-endian values (any alignment). mode MR_FA_PARITY runs both paths: returns -1 on any
 * difference, else 0 */
int mr_fa_count(int f16, const uint8_t *p, size_t n, int mode, mr_fa_counts *c);
void mr_fa_count_scalar(int f16, const uint8_t *p, size_t n, mr_fa_counts *c);

void mr_fa_stream_begin(mr_fa_stream *s, int f16, uint64_t cols, uint64_t lo_elem, int mode, mr_fa_part *out);
void mr_fa_stream_feed(mr_fa_stream *s, const uint8_t *p, size_t nelem);
void mr_fa_stream_end(mr_fa_stream *s);

void mr_fa_tensor_init(mr_fa_tensor *t, int f16, uint64_t elems, uint32_t ndim, const uint64_t *shape);
void mr_fa_tensor_add(mr_fa_tensor *t, const mr_fa_part *p); /* parts strictly in tensor order */
void mr_fa_tensor_finish(mr_fa_tensor *t);                    /* invariants; sets bad */

/* high_scale count of column `col` of a row-major [rows, cols] 16-bit tensor */
uint64_t mr_fa_column_high(int f16, const uint8_t *base, uint64_t rows, uint64_t cols, uint64_t col);

/* floor(a * 1000000 / d), 0 when d == 0 */
uint64_t mr_fa_ppm(uint64_t a, uint64_t d);
/* "INFO" or "WARN" (rules of the float audit, see README) */
int mr_fa_warn(const mr_fa_tensor *t);

#endif
