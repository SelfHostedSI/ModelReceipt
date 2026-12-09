/* ModelReceipt core -- see modelreceipt.h for the receipt format. SPDX-License-Identifier: Apache-2.0
 * Build flavours (same source, same receipts, bit for bit):
 *   clang -std=c99 -O3 -Wall -Wextra -Werror -c modelreceipt.c                  ARM64: NEON kernels + ARMv8 SHA-256 crypto
 *   clang -std=c99 -O3 -Wall -Wextra -Werror -DMR_PORTABLE -c modelreceipt.c    any CPU: plain C99, scalar kernels, software SHA-256
 * Both flavours use POSIX threads (link with -lpthread). */
#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1 /* sysconf(_SC_NPROCESSORS_ONLN) */
#endif
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "modelreceipt.h"

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(MR_PORTABLE)
#define MR_NEON 1
#include <arm_neon.h>
#else
#define MR_NEON 0
#endif

/* keep cold or widely called helpers out of line: -O3 would copy them into every caller (binary size) */
#if defined(__GNUC__) || defined(__clang__)
#define MR_NOINLINE __attribute__((noinline))
#else
#define MR_NOINLINE
#endif

/* nanoseconds of the modification and change time (POSIX.1-2008 names, Apple names) */
#if defined(__APPLE__)
#define MR_MTIME_NS(s) ((long)(s).st_mtimespec.tv_nsec)
#define MR_CTIME_NS(s) ((long)(s).st_ctimespec.tv_nsec)
#else
#define MR_MTIME_NS(s) ((long)(s).st_mtim.tv_nsec)
#define MR_CTIME_NS(s) ((long)(s).st_ctim.tv_nsec)
#endif

/* population count of a small value (no compiler builtin, so the portable flavour stays plain C99) */
static unsigned mr_popcnt(unsigned v) {
    unsigned c = 0;
    while (v) { c += v & 1u; v >>= 1; }
    return c;
}

/* ======================================================================== SHA-256 */
static const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#if MR_NEON && defined(__ARM_FEATURE_SHA2)
static void sha256_blocks(uint32_t st[8], const uint8_t *p, size_t nblk) {
    uint32x4_t s0 = vld1q_u32(st), s1 = vld1q_u32(st + 4);
    while (nblk--) {
        uint32x4_t abcd = s0, efgh = s1, m[4];
        for (int i = 0; i < 4; i++) m[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16 * i)));
        for (int i = 0; i < 16; i++) {
            uint32x4_t w = m[i & 3];
            uint32x4_t tmp = vaddq_u32(w, vld1q_u32(K256 + 4 * i));
            if (i < 12) m[i & 3] = vsha256su0q_u32(w, m[(i + 1) & 3]);
            uint32x4_t t2 = abcd;
            abcd = vsha256hq_u32(abcd, efgh, tmp);
            efgh = vsha256h2q_u32(efgh, t2, tmp);
            if (i < 12) m[i & 3] = vsha256su1q_u32(m[i & 3], m[(i + 2) & 3], m[(i + 3) & 3]);
        }
        s0 = vaddq_u32(s0, abcd);
        s1 = vaddq_u32(s1, efgh);
        p += 64;
    }
    vst1q_u32(st, s0);
    vst1q_u32(st + 4, s1);
}
int mr_sha256_hw(void) { return 1; }
#else
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha256_blocks(uint32_t st[8], const uint8_t *p, size_t nblk) {
    while (nblk--) {
        uint32_t w[64], a, b, c, d, e, f, g, h;
        for (int i = 0; i < 16; i++)
            w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) | ((uint32_t)p[4 * i + 2] << 8) | p[4 * i + 3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        a = st[0]; b = st[1]; c = st[2]; d = st[3]; e = st[4]; f = st[5]; g = st[6]; h = st[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = ROR(e, 6) ^ ROR(e, 11) ^ ROR(e, 25), ch = (e & f) ^ (~e & g);
            uint32_t t1 = h + S1 + ch + K256[i] + w[i];
            uint32_t S0 = ROR(a, 2) ^ ROR(a, 13) ^ ROR(a, 22), mj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + mj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        st[0] += a; st[1] += b; st[2] += c; st[3] += d; st[4] += e; st[5] += f; st[6] += g; st[7] += h;
        p += 64;
    }
}
int mr_sha256_hw(void) { return 0; }
#endif

int mr_neon(void) { return MR_NEON; }

void mr_sha256_init(mr_sha256 *c) {
    static const uint32_t iv[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(c->h, iv, sizeof iv);
    c->total = 0;
    c->buflen = 0;
}

MR_NOINLINE void mr_sha256_update(mr_sha256 *c, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    c->total += n;
    if (c->buflen) {
        size_t need = 64 - c->buflen, take = n < need ? n : need;
        memcpy(c->buf + c->buflen, p, take);
        c->buflen += (uint32_t)take;
        p += take;
        n -= take;
        if (c->buflen == 64) {
            sha256_blocks(c->h, c->buf, 1);
            c->buflen = 0;
        }
    }
    if (n >= 64) {
        size_t nb = n / 64;
        sha256_blocks(c->h, p, nb);
        p += nb * 64;
        n -= nb * 64;
    }
    if (n) {
        memcpy(c->buf, p, n);
        c->buflen = (uint32_t)n;
    }
}

MR_NOINLINE void mr_sha256_final(mr_sha256 *c, uint8_t out[32]) {
    uint64_t bits = c->total * 8u;
    uint8_t pad[72];
    size_t padn = (c->buflen < 56) ? (56 - c->buflen) : (120 - c->buflen);
    memset(pad, 0, sizeof pad);
    pad[0] = 0x80;
    for (int i = 0; i < 8; i++) pad[padn + (size_t)i] = (uint8_t)(bits >> (56 - 8 * i));
    mr_sha256_update(c, pad, padn + 8);
    for (int i = 0; i < 8; i++) {
        out[4 * i] = (uint8_t)(c->h[i] >> 24);
        out[4 * i + 1] = (uint8_t)(c->h[i] >> 16);
        out[4 * i + 2] = (uint8_t)(c->h[i] >> 8);
        out[4 * i + 3] = (uint8_t)c->h[i];
    }
}

void mr_sha256_oneshot(const void *data, size_t n, uint8_t out[32]) {
    mr_sha256 c;
    mr_sha256_init(&c);
    mr_sha256_update(&c, data, n);
    mr_sha256_final(&c, out);
}

void mr_hex32(const uint8_t d[32], char out[65]) {
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[2 * i] = hx[d[i] >> 4];
        out[2 * i + 1] = hx[d[i] & 15];
    }
    out[64] = 0;
}

static int hexv(unsigned c);

int mr_unhex32(const char *s, size_t n, uint8_t out[32]) {
    if (n != 64) return -1;
    for (size_t i = 0; i < 32; i++) {
        int hi = hexv((unsigned char)s[2 * i]), lo = hexv((unsigned char)s[2 * i + 1]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)(hi * 16 + lo);
    }
    return 0;
}

static int read_full_at(int fd, void *buf, size_t n, uint64_t off);
#define read_full_at_pub(fd, buf, n) read_full_at((fd), (buf), (n), 0)

/* ======================================================================== names */
static const char *const ERRN[] = {"OK", "IO", "ALLOC", "HEADER_LEN", "JSON", "SCHEMA", "DTYPE", "SHAPE", "OFFSETS", "SIZE", "DUP", "UTF8",
                                   "FORMAT", "SYMLINK"};
const char *mr_err_name(int e) { return (e >= 0 && e <= MR_E_SYMLINK) ? ERRN[e] : "UNKNOWN"; }

const char *const MR_CONFIG_NAMES[MR_CONFIG_COUNT] = {
    "added_tokens.json", "chat_template.jinja", "config.json", "generation_config.json", "merges.txt",
    "model.safetensors.index.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"};

static int ends_with(const char *s, const char *suf) {
    size_t a = strlen(s), b = strlen(suf);
    return a >= b && memcmp(s + a - b, suf, b) == 0;
}

const char *mr_sniff_format(const uint8_t *p, size_t n, uint64_t file_size, const char *name) {
    if (n >= 4 && memcmp(p, "GGUF", 4) == 0) return "gguf";
    if (n >= 4 && memcmp(p, "PK\003\004", 4) == 0) {
        static const char *const pt[] = {".pt", ".pth", ".bin", ".ckpt"};
        for (size_t i = 0; name && i < sizeof pt / sizeof pt[0]; i++)
            if (ends_with(name, pt[i])) return "pytorch-zip";
        return "zip";
    }
    if (n >= 2 && p[0] == 0x80 && p[1] >= 2 && p[1] <= 5) {
        uint64_t hl = 0;
        if (n < 8 || file_size < 8) return "pickle";
        for (int i = 7; i >= 0; i--) hl = (hl << 8) | p[i];
        if (hl > MR_MAX_HEADER || hl > file_size - 8) return "pickle"; /* no safetensors reading of these bytes exists */
    }
    return NULL;
}

int mr_sniff_path(const char *path, const char **label) {
    uint8_t m[8];
    struct stat st;
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK), hit = 0;
    *label = NULL;
    if (fd < 0) {
        if (errno == ELOOP) { *label = "symlink"; return 1; }   /* a link under a weight-like name is not followed: fail closed */
        return 0;
    }
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
        size_t n = st.st_size < 8 ? (size_t)st.st_size : 8;
        if (n && read_full_at_pub(fd, m, n) == 0 && (*label = mr_sniff_format(m, n, (uint64_t)st.st_size, path)) != NULL) hit = 1;
    }
    close(fd);
    return hit;
}

static const char *const DTN[MR_DTYPE_COUNT] = {"BOOL", "U8", "I8", "F8_E5M2", "F8_E4M3", "I16", "U16", "F16", "BF16", "I32", "U32", "F32", "F64", "I64", "U64"};
static const unsigned char DTS[MR_DTYPE_COUNT] = {1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 8, 8, 8};
const char *mr_dtype_name(int d) { return (d >= 0 && d < MR_DTYPE_COUNT) ? DTN[d] : "?"; }
size_t mr_dtype_size(int d) { return (d >= 0 && d < MR_DTYPE_COUNT) ? DTS[d] : 0; }

/* ======================================================================== growing text buffer */
void mr_buf_free(mr_buf *b) {
    free(b->p);
    b->p = NULL;
    b->len = b->cap = 0;
}

static void buf_reserve(mr_buf *b, size_t extra) {
    if (b->oom) return;
    if (b->len + extra + 1 > b->cap) {
        size_t nc = b->cap ? b->cap : 4096;
        while (nc < b->len + extra + 1) nc *= 2;
        char *np = (char *)realloc(b->p, nc);
        if (!np) {
            b->oom = 1;
            return;
        }
        b->p = np;
        b->cap = nc;
    }
}

void mr_buf_printf(mr_buf *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n > 0) {
        buf_reserve(b, (size_t)n);
        if (!b->oom) {
            vsnprintf(b->p + b->len, (size_t)n + 1, fmt, ap2);
            b->len += (size_t)n;
        }
    }
    va_end(ap2);
}

static void buf_json_str(mr_buf *b, const char *s, size_t n) {
    buf_reserve(b, n * 6 + 2);
    if (b->oom) return;
    b->p[b->len++] = '"';
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            b->p[b->len++] = '\\';
            b->p[b->len++] = (char)c;
        } else if (c < 0x20) {
            b->len += (size_t)snprintf(b->p + b->len, 7, "\\u%04x", c);
        } else {
            b->p[b->len++] = (char)c;
        }
    }
    b->p[b->len++] = '"';
    b->p[b->len] = 0;
}
void mr_buf_json_str(mr_buf *b, const char *s, size_t n) { buf_json_str(b, s, n); }

/* ======================================================================== JSON (strict, DOM in index arrays) */
typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;
typedef struct {
    jtype t;
    int isuint;
    uint64_t u;
    const char *s;
    size_t slen;
    size_t child, next, count; /* child==0: none (index 0 is the root and never a child) */
} jnode;

typedef struct {
    jnode *n;
    size_t cnt, cap;
    char *pool;
    size_t pool_n;
    const unsigned char *cur, *end;
    int err;
} jparser;

static size_t j_new(jparser *P, jtype t) {
    if (P->cnt == P->cap) {
        size_t nc = P->cap ? P->cap * 2 : 256;
        jnode *nn = (jnode *)realloc(P->n, nc * sizeof(jnode));
        if (!nn) {
            P->err = MR_E_ALLOC;
            return 0;
        }
        P->n = nn;
        P->cap = nc;
    }
    jnode *x = &P->n[P->cnt];
    memset(x, 0, sizeof *x);
    x->t = t;
    return P->cnt++;
}

static void j_ws(jparser *P) {
    while (P->cur < P->end && (*P->cur == ' ' || *P->cur == '\t' || *P->cur == '\n' || *P->cur == '\r')) P->cur++;
}

static int hexv(unsigned c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

static int put_utf8(char *o, uint32_t cp) {
    if (cp < 0x80) { o[0] = (char)cp; return 1; }
    if (cp < 0x800) { o[0] = (char)(0xC0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) { o[0] = (char)(0xE0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[2] = (char)(0x80 | (cp & 0x3F)); return 3; }
    o[0] = (char)(0xF0 | (cp >> 18)); o[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    o[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

/* validate one UTF-8 sequence at p (c >= 0x80); returns its length or 0 */
static int utf8_len(const unsigned char *p, const unsigned char *end) {
    unsigned c = *p;
    size_t avail = (size_t)(end - p);
    if (c >= 0xC2 && c <= 0xDF) return (avail >= 2 && (p[1] & 0xC0) == 0x80) ? 2 : 0;
    if (c >= 0xE0 && c <= 0xEF) {
        if (avail < 3 || (p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80) return 0;
        if (c == 0xE0 && p[1] < 0xA0) return 0;
        if (c == 0xED && p[1] >= 0xA0) return 0; /* surrogates */
        return 3;
    }
    if (c >= 0xF0 && c <= 0xF4) {
        if (avail < 4 || (p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80 || (p[3] & 0xC0) != 0x80) return 0;
        if (c == 0xF0 && p[1] < 0x90) return 0;
        if (c == 0xF4 && p[1] >= 0x90) return 0;
        return 4;
    }
    return 0;
}

static size_t j_string(jparser *P) { /* P->cur at opening quote */
    size_t id = j_new(P, J_STR);
    if (P->err) return 0;
    char *out = P->pool + P->pool_n;
    size_t o = 0;
    P->cur++;
    for (;;) {
        if (P->cur >= P->end) { P->err = MR_E_JSON; return 0; }
        unsigned c = *P->cur;
        if (c == '"') { P->cur++; break; }
        if (c < 0x20) { P->err = MR_E_JSON; return 0; }
        if (c >= 0x80) {
            int l = utf8_len(P->cur, P->end);
            if (!l) { P->err = MR_E_UTF8; return 0; }
            memcpy(out + o, P->cur, (size_t)l);
            o += (size_t)l;
            P->cur += l;
            continue;
        }
        if (c != '\\') { out[o++] = (char)c; P->cur++; continue; }
        P->cur++;
        if (P->cur >= P->end) { P->err = MR_E_JSON; return 0; }
        c = *P->cur++;
        switch (c) {
        case '"': out[o++] = '"'; break;
        case '\\': out[o++] = '\\'; break;
        case '/': out[o++] = '/'; break;
        case 'b': out[o++] = '\b'; break;
        case 'f': out[o++] = '\f'; break;
        case 'n': out[o++] = '\n'; break;
        case 'r': out[o++] = '\r'; break;
        case 't': out[o++] = '\t'; break;
        case 'u': {
            uint32_t cp = 0;
            for (int k = 0; k < 2; k++) {
                if (P->end - P->cur < 4) { P->err = MR_E_JSON; return 0; }
                uint32_t v = 0;
                for (int q = 0; q < 4; q++) {
                    int h = hexv(P->cur[q]);
                    if (h < 0) { P->err = MR_E_JSON; return 0; }
                    v = v * 16u + (uint32_t)h;
                }
                P->cur += 4;
                if (k == 0) {
                    if (v >= 0xDC00 && v <= 0xDFFF) { P->err = MR_E_UTF8; return 0; }
                    if (v >= 0xD800 && v <= 0xDBFF) {
                        if (P->end - P->cur < 2 || P->cur[0] != '\\' || P->cur[1] != 'u') { P->err = MR_E_UTF8; return 0; }
                        P->cur += 2;
                        cp = v;
                        continue;
                    }
                    cp = v;
                    break;
                }
                if (v < 0xDC00 || v > 0xDFFF) { P->err = MR_E_UTF8; return 0; }
                cp = 0x10000u + ((cp - 0xD800u) << 10) + (v - 0xDC00u);
            }
            o += (size_t)put_utf8(out + o, cp);
            break;
        }
        default: P->err = MR_E_JSON; return 0;
        }
    }
    out[o] = 0;
    P->n[id].s = out;
    P->n[id].slen = o;
    P->pool_n += o + 1;
    return id;
}

static size_t j_value(jparser *P, int depth);

static size_t j_number(jparser *P) {
    size_t id = j_new(P, J_NUM);
    if (P->err) return 0;
    const unsigned char *s = P->cur;
    int neg = 0, simple = 1;
    if (*P->cur == '-') { neg = 1; simple = 0; P->cur++; }
    if (P->cur >= P->end) { P->err = MR_E_JSON; return 0; }
    uint64_t v = 0;
    int ovf = 0;
    if (*P->cur == '0') {
        P->cur++;
    } else if (*P->cur >= '1' && *P->cur <= '9') {
        while (P->cur < P->end && *P->cur >= '0' && *P->cur <= '9') {
            unsigned d = (unsigned)(*P->cur - '0');
            if (v > (UINT64_MAX - d) / 10u) ovf = 1;
            else v = v * 10u + d;
            P->cur++;
        }
    } else { P->err = MR_E_JSON; return 0; }
    if (P->cur < P->end && *P->cur == '.') {
        simple = 0;
        P->cur++;
        if (P->cur >= P->end || *P->cur < '0' || *P->cur > '9') { P->err = MR_E_JSON; return 0; }
        while (P->cur < P->end && *P->cur >= '0' && *P->cur <= '9') P->cur++;
    }
    if (P->cur < P->end && (*P->cur == 'e' || *P->cur == 'E')) {
        simple = 0;
        P->cur++;
        if (P->cur < P->end && (*P->cur == '+' || *P->cur == '-')) P->cur++;
        if (P->cur >= P->end || *P->cur < '0' || *P->cur > '9') { P->err = MR_E_JSON; return 0; }
        while (P->cur < P->end && *P->cur >= '0' && *P->cur <= '9') P->cur++;
    }
    (void)neg;
    P->n[id].s = (const char *)s;          /* number token text, points into the input buffer (valid while it is alive) */
    P->n[id].slen = (size_t)(P->cur - s);
    P->n[id].isuint = (simple && !ovf);
    P->n[id].u = v;
    return id;
}

static size_t j_value(jparser *P, int depth) {
    if (depth > 24) { P->err = MR_E_JSON; return 0; }
    j_ws(P);
    if (P->cur >= P->end) { P->err = MR_E_JSON; return 0; }
    unsigned c = *P->cur;
    size_t id;
    if (c == '"') return j_string(P);
    if (c == '-' || (c >= '0' && c <= '9')) return j_number(P);
    if (c == 't' || c == 'f' || c == 'n') {
        static const char *const lit[3] = {"true", "false", "null"};
        int k = (c == 't') ? 0 : (c == 'f') ? 1 : 2;
        size_t l = strlen(lit[k]);
        if ((size_t)(P->end - P->cur) < l || memcmp(P->cur, lit[k], l) != 0) { P->err = MR_E_JSON; return 0; }
        P->cur += l;
        id = j_new(P, k == 2 ? J_NULL : J_BOOL);
        if (P->err) return 0;
        P->n[id].u = (k == 0);
        return id;
    }
    if (c == '[' || c == '{') {
        int isobj = (c == '{');
        id = j_new(P, isobj ? J_OBJ : J_ARR);
        if (P->err) return 0;
        P->cur++;
        size_t last = 0;
        j_ws(P);
        if (P->cur < P->end && *P->cur == (isobj ? '}' : ']')) { P->cur++; return id; }
        for (;;) {
            size_t item;
            j_ws(P);
            if (isobj) {
                if (P->cur >= P->end || *P->cur != '"') { P->err = MR_E_JSON; return 0; }
                item = j_string(P);
                if (P->err) return 0;
                j_ws(P);
                if (P->cur >= P->end || *P->cur != ':') { P->err = MR_E_JSON; return 0; }
                P->cur++;
                size_t v = j_value(P, depth + 1);
                if (P->err) return 0;
                P->n[item].child = v;
            } else {
                item = j_value(P, depth + 1);
                if (P->err) return 0;
            }
            if (last) P->n[last].next = item; else P->n[id].child = item;
            last = item;
            P->n[id].count++;
            j_ws(P);
            if (P->cur >= P->end) { P->err = MR_E_JSON; return 0; }
            if (*P->cur == ',') { P->cur++; continue; }
            if (*P->cur == (isobj ? '}' : ']')) { P->cur++; return id; }
            P->err = MR_E_JSON;
            return 0;
        }
    }
    P->err = MR_E_JSON;
    return 0;
}

/* parse a whole document; returns 0 and fills P on success */
static int j_parse(jparser *P, const char *buf, size_t len) {
    memset(P, 0, sizeof *P);
    for (size_t i = 0; i < len; i++)
        if (buf[i] == 0) return MR_E_JSON;
    P->pool = (char *)malloc(len + 2);
    if (!P->pool) return MR_E_ALLOC;
    P->cur = (const unsigned char *)buf;
    P->end = P->cur + len;
    j_value(P, 0);
    if (!P->err) {
        j_ws(P);
        if (P->cur != P->end) P->err = MR_E_JSON;
    }
    return P->err;
}

static void j_free(jparser *P) {
    free(P->n);
    free(P->pool);
    memset(P, 0, sizeof *P);
}

int mr_json_object_valid(const char *p, size_t n) {
    jparser P;
    int ok = j_parse(&P, p, n) == 0 && P.n[0].t == J_OBJ;
    j_free(&P);
    return ok;
}

static int j_keyeq(const jnode *k, const char *lit) { return k->slen == strlen(lit) && memcmp(k->s, lit, k->slen) == 0; }

/* ======================================================================== per-tensor streaming state + kernels */
struct mr_tstate {
    mr_sha256 sha;
    int kind;   /* 0 raw, 1 F16, 2 BF16, 3 F32, 4 F64 */
    int nib;    /* U32: nibble histogram */
    int scalar; /* 1: scalar kernels even when NEON is compiled in */
    int hash;   /* 0: statistics only (stripes of a large tensor, mr_audit) */
    size_t es;
    uint8_t carry[8];
    size_t carry_n;
    uint64_t nan, inf, sub, zer, run, run_max;
    double fmin, fmax;
    uint64_t pc, zb, ob, nibh[16];
};

static void ts_begin(mr_tstate *ts, int dtype, int scalar, int hash) {
    memset(ts, 0, sizeof *ts);
    if (hash) mr_sha256_init(&ts->sha);
    ts->kind = dtype == MR_F16 ? 1 : dtype == MR_BF16 ? 2 : dtype == MR_F32 ? 3 : dtype == MR_F64 ? 4 : 0;
    ts->nib = (dtype == MR_U32);
    ts->scalar = scalar;
    ts->hash = hash;
    ts->es = mr_dtype_size(dtype);
    ts->fmin = INFINITY;
    ts->fmax = -INFINITY;
}

/* exponent bits, mantissa bits and width of a float kind */
static void float_fmt(int kind, int *eb, int *mb, int *w) {
    switch (kind) {
    case 1: *eb = 5; *mb = 10; *w = 16; break;
    case 2: *eb = 8; *mb = 7; *w = 16; break;
    case 3: *eb = 8; *mb = 23; *w = 32; break;
    default: *eb = 11; *mb = 52; *w = 64; break;
    }
}

/* the value of a finite float from its sign and magnitude bits (exact in double for every supported format) */
static double float_value(int kind, uint64_t mag, int neg) {
    int eb, mb, w;
    float_fmt(kind, &eb, &mb, &w);
    uint64_t e = mag >> mb, m = mag & ((1ull << mb) - 1u);
    int bias = (1 << (eb - 1)) - 1;
    double v = (e == 0) ? ldexp((double)m, 1 - bias - mb) : ldexp((double)(m | (1ull << mb)), (int)e - bias - mb);
    return neg ? -v : v;
}

#if MR_NEON
/* one element (the tails of the NEON kernels) */
static void ts_scalar_float(mr_tstate *ts, uint64_t bits) {
    int eb, mb, w;
    float_fmt(ts->kind, &eb, &mb, &w);
    uint64_t e = (bits >> mb) & ((1ull << eb) - 1u), m = bits & ((1ull << mb) - 1u);
    uint64_t emax = (1ull << eb) - 1u;
    if (e == emax) {
        if (m) ts->nan++; else ts->inf++;
        ts->run = 0;
        return;
    }
    double v = float_value(ts->kind, bits & ((1ull << (w - 1)) - 1u), (int)((bits >> (w - 1)) & 1u));
    if (v < ts->fmin) ts->fmin = v;
    if (v > ts->fmax) ts->fmax = v;
    if (e == 0 && m == 0) {
        ts->zer++;
        if (++ts->run > ts->run_max) ts->run_max = ts->run;
    } else {
        if (e == 0) ts->sub++;
        ts->run = 0;
    }
}
#endif

/* Scalar float kernel (portable flavour and --no-neon). Min / max are tracked on sign-magnitude integer keys, which order
 * finite floats exactly like their values, and only the two extremes are converted to double. */
static void k_float_scalar_es(mr_tstate *ts, const uint8_t *p, size_t ne, size_t es) {
    int eb, mb, w;
    float_fmt(ts->kind, &eb, &mb, &w);
    const uint64_t emax = (1ull << eb) - 1u, mmask = (1ull << mb) - 1u, sbit = 1ull << (w - 1), magm = sbit - 1u;
    uint64_t nan = 0, inf = 0, sub = 0, zer = 0, run = ts->run, runmax = ts->run_max;
    int64_t kmin = INT64_MAX, kmax = INT64_MIN;
    for (size_t i = 0; i < ne; i++) {
        uint64_t v = 0;
        memcpy(&v, p + es * i, es); /* little-endian host assumed, as for the NEON flavour (aarch64 + x86-64) */
        uint64_t e = (v >> mb) & emax, mag = v & magm;
        if (e == emax) {
            if (v & mmask) nan++; else inf++;
            run = 0;
            continue;
        }
        int64_t key = (v & sbit) ? -(int64_t)mag : (int64_t)mag;
        if (key < kmin) kmin = key;
        if (key > kmax) kmax = key;
        if (mag == 0) {
            zer++;
            if (++run > runmax) runmax = run;
        } else {
            if (e == 0) sub++;
            run = 0;
        }
    }
    ts->nan += nan; ts->inf += inf; ts->sub += sub; ts->zer += zer;
    ts->run = run; ts->run_max = runmax;
    if (kmin <= kmax) {
        double a = float_value(ts->kind, kmin < 0 ? (uint64_t)(-kmin) : (uint64_t)kmin, kmin < 0);
        double b = float_value(ts->kind, kmax < 0 ? (uint64_t)(-kmax) : (uint64_t)kmax, kmax < 0);
        if (a < ts->fmin) ts->fmin = a;
        if (b > ts->fmax) ts->fmax = b;
    }
}

static void k_float_scalar(mr_tstate *ts, const uint8_t *p, size_t ne) {
    switch (ts->es) {
    case 2: k_float_scalar_es(ts, p, ne, 2); break;
    case 4: k_float_scalar_es(ts, p, ne, 4); break;
    default: k_float_scalar_es(ts, p, ne, 8); break;
    }
}

/* Scalar raw kernel: one byte histogram (4 interleaved copies), from which popcount, zero / 0xFF bytes and nibbles follow. */
static void k_raw_scalar(mr_tstate *ts, const uint8_t *p, size_t n) {
    uint32_t h[4][256];
    while (n) {
        size_t m = n > (1u << 30) ? (1u << 30) : n, i = 0;
        memset(h, 0, sizeof h);
        for (; i + 4 <= m; i += 4) {
            h[0][p[i]]++;
            h[1][p[i + 1]]++;
            h[2][p[i + 2]]++;
            h[3][p[i + 3]]++;
        }
        for (; i < m; i++) h[0][p[i]]++;
        for (unsigned v = 0; v < 256; v++) {
            uint64_t c = (uint64_t)h[0][v] + h[1][v] + h[2][v] + h[3][v];
            if (!c) continue;
            ts->pc += c * mr_popcnt(v);
            if (v == 0) ts->zb += c;
            if (v == 255) ts->ob += c;
            if (ts->nib) {
                ts->nibh[v & 15] += c;
                ts->nibh[v >> 4] += c;
            }
        }
        p += m;
        n -= m;
    }
}

#if MR_NEON
static inline void fold_minmax(mr_tstate *ts, float32x4_t mn, float32x4_t mx) {
    float a = vminvq_f32(mn), b = vmaxvq_f32(mx);
    if (a <= FLT_MAX && (double)a < ts->fmin) ts->fmin = (double)a;
    if (b >= -FLT_MAX && (double)b > ts->fmax) ts->fmax = (double)b;
}

/* 16-bit floats (F16 / BF16): 8 elements per vector. NaN / Inf: (x & exp_mask) == exp_mask (vceqq_u16) with the mantissa
 * deciding between the two; subnormal / zero: exponent 0. */
static inline __attribute__((always_inline)) void k16(mr_tstate *ts, const uint8_t *p, size_t ne, int bf) {
    const uint16x8_t vexp = vdupq_n_u16(bf ? 0x7F80u : 0x7C00u), vman = vdupq_n_u16(bf ? 0x007Fu : 0x03FFu), vz = vdupq_n_u16(0);
    const float32x4_t pinf = vdupq_n_f32(INFINITY), ninf = vdupq_n_f32(-INFINITY);
    float32x4_t mn = pinf, mx = ninf;
    uint64_t nan = 0, inf = 0, sub = 0, zer = 0, run = ts->run, runmax = ts->run_max;
    size_t i = 0;
    while (ne - i >= 8) {
        size_t blk = (ne - i) / 8;
        if (blk > 16384) blk = 16384;
        uint16x8_t anan = vz, ainf = vz, asub = vz, azer = vz;
        for (size_t j = 0; j < blk; j++, i += 8) {
            uint16x8_t x = vreinterpretq_u16_u8(vld1q_u8(p + 2 * i));
            uint16x8_t e = vandq_u16(x, vexp), m = vandq_u16(x, vman);
            uint16x8_t ae = vceqq_u16(e, vexp), mz = vceqq_u16(m, vz), ez = vceqq_u16(e, vz);
            uint16x8_t nm = vbicq_u16(ae, mz);           /* exp all ones & mant != 0 */
            uint16x8_t im = vandq_u16(ae, mz);
            uint16x8_t sm = vbicq_u16(ez, mz);           /* exp 0 & mant != 0 */
            uint16x8_t zm = vandq_u16(ez, mz);
            anan = vsubq_u16(anan, nm);
            ainf = vsubq_u16(ainf, im);
            asub = vsubq_u16(asub, sm);
            azer = vsubq_u16(azer, zm);
            /* zero runs */
            if (vminvq_u16(zm) != 0) {
                run += 8;
                if (run > runmax) runmax = run;
            } else if (vmaxvq_u16(zm) == 0) {
                run = 0;
            } else {
                uint16_t lanes[8];
                vst1q_u16(lanes, zm);
                for (int q = 0; q < 8; q++) {
                    if (lanes[q]) { if (++run > runmax) runmax = run; }
                    else run = 0;
                }
            }
            /* finite min / max in float32 (exact for both 16-bit formats) */
            float32x4_t lo, hi;
            if (bf) {
                lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(x), 16));
                hi = vreinterpretq_f32_u32(vshll_high_n_u16(x, 16));
            } else {
                lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(x)));
                hi = vcvt_high_f32_f16(vreinterpretq_f16_u16(x));
            }
            uint32x4_t flo = vcltq_f32(vabsq_f32(lo), pinf), fhi = vcltq_f32(vabsq_f32(hi), pinf);
            mn = vminq_f32(mn, vminq_f32(vbslq_f32(flo, lo, pinf), vbslq_f32(fhi, hi, pinf)));
            mx = vmaxq_f32(mx, vmaxq_f32(vbslq_f32(flo, lo, ninf), vbslq_f32(fhi, hi, ninf)));
        }
        nan += vaddlvq_u16(anan);
        inf += vaddlvq_u16(ainf);
        sub += vaddlvq_u16(asub);
        zer += vaddlvq_u16(azer);
    }
    ts->nan += nan; ts->inf += inf; ts->sub += sub; ts->zer += zer;
    ts->run = run; ts->run_max = runmax;
    fold_minmax(ts, mn, mx);
    for (; i < ne; i++) {
        uint16_t v;
        memcpy(&v, p + 2 * i, 2);
        ts_scalar_float(ts, v);
    }
}

/* float32: 4 elements per vector */
static void k_f32(mr_tstate *ts, const uint8_t *p, size_t ne) {
    const uint32x4_t vexp = vdupq_n_u32(0x7F800000u), vman = vdupq_n_u32(0x007FFFFFu), vz = vdupq_n_u32(0);
    const float32x4_t pinf = vdupq_n_f32(INFINITY), ninf = vdupq_n_f32(-INFINITY);
    float32x4_t mn = pinf, mx = ninf;
    uint64_t nan = 0, inf = 0, sub = 0, zer = 0, run = ts->run, runmax = ts->run_max;
    size_t i = 0;
    while (ne - i >= 4) {
        size_t blk = (ne - i) / 4;
        if (blk > 65536) blk = 65536;
        uint32x4_t anan = vz, ainf = vz, asub = vz, azer = vz;
        for (size_t j = 0; j < blk; j++, i += 4) {
            uint32x4_t x = vreinterpretq_u32_u8(vld1q_u8(p + 4 * i));
            uint32x4_t e = vandq_u32(x, vexp), m = vandq_u32(x, vman);
            uint32x4_t ae = vceqq_u32(e, vexp), mz = vceqq_u32(m, vz), ez = vceqq_u32(e, vz);
            uint32x4_t nm = vbicq_u32(ae, mz), im = vandq_u32(ae, mz), sm = vbicq_u32(ez, mz), zm = vandq_u32(ez, mz);
            anan = vsubq_u32(anan, nm);
            ainf = vsubq_u32(ainf, im);
            asub = vsubq_u32(asub, sm);
            azer = vsubq_u32(azer, zm);
            if (vminvq_u32(zm) != 0) {
                run += 4;
                if (run > runmax) runmax = run;
            } else if (vmaxvq_u32(zm) == 0) {
                run = 0;
            } else {
                uint32_t lanes[4];
                vst1q_u32(lanes, zm);
                for (int q = 0; q < 4; q++) {
                    if (lanes[q]) { if (++run > runmax) runmax = run; }
                    else run = 0;
                }
            }
            float32x4_t f = vreinterpretq_f32_u32(x);
            uint32x4_t fin = vcltq_f32(vabsq_f32(f), pinf);
            mn = vminq_f32(mn, vbslq_f32(fin, f, pinf));
            mx = vmaxq_f32(mx, vbslq_f32(fin, f, ninf));
        }
        nan += vaddvq_u32(anan);
        inf += vaddvq_u32(ainf);
        sub += vaddvq_u32(asub);
        zer += vaddvq_u32(azer);
    }
    ts->nan += nan; ts->inf += inf; ts->sub += sub; ts->zer += zer;
    ts->run = run; ts->run_max = runmax;
    fold_minmax(ts, mn, mx);
    for (; i < ne; i++) {
        uint32_t v;
        memcpy(&v, p + 4 * i, 4);
        ts_scalar_float(ts, v);
    }
}

/* non-float: popcount, zero bytes, 0xFF bytes; U32 additionally the 16-bin nibble histogram */
static void k_raw_neon(mr_tstate *ts, const uint8_t *p, size_t n) {
    const uint8x16_t z = vdupq_n_u8(0), ff = vdupq_n_u8(0xFF);
    size_t i = 0;
    uint64_t pc = 0, zb = 0, ob = 0;
    if (ts->nib) {
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        while (n - i >= 16) {
            size_t blk = (n - i) / 16;
            if (blk > 127) blk = 127;
            uint8x16_t c[16], azb = z, aob = z;
            for (int k = 0; k < 16; k++) c[k] = z;
            for (size_t j = 0; j < blk; j++, i += 16) {
                uint8x16_t v = vld1q_u8(p + i);
                azb = vsubq_u8(azb, vceqq_u8(v, z));
                aob = vsubq_u8(aob, vceqq_u8(v, ff));
                uint8x16_t lo = vandq_u8(v, m0f), hi = vshrq_n_u8(v, 4);
                for (int k = 0; k < 16; k++) {
                    uint8x16_t vk = vdupq_n_u8((uint8_t)k);
                    c[k] = vsubq_u8(vsubq_u8(c[k], vceqq_u8(lo, vk)), vceqq_u8(hi, vk));
                }
            }
            zb += vaddlvq_u8(azb);
            ob += vaddlvq_u8(aob);
            for (int k = 0; k < 16; k++) ts->nibh[k] += vaddlvq_u8(c[k]);
        }
        for (; i < n; i++) {
            uint8_t b = p[i];
            zb += (b == 0);
            ob += (b == 0xFF);
            ts->nibh[b & 15]++;
            ts->nibh[b >> 4]++;
        }
        ts->zb += zb;
        ts->ob += ob;
        return;
    }
    while (n - i >= 16) {
        size_t blk = (n - i) / 16;
        if (blk > 255) blk = 255;
        uint8x16_t azb = z, aob = z;
        uint16x8_t apc = vdupq_n_u16(0);
        for (size_t j = 0; j < blk; j++, i += 16) {
            uint8x16_t v = vld1q_u8(p + i);
            azb = vsubq_u8(azb, vceqq_u8(v, z));
            aob = vsubq_u8(aob, vceqq_u8(v, ff));
            apc = vpadalq_u8(apc, vcntq_u8(v));
        }
        zb += vaddlvq_u8(azb);
        ob += vaddlvq_u8(aob);
        pc += vaddlvq_u16(apc);
    }
    for (; i < n; i++) {
        uint8_t b = p[i];
        zb += (b == 0);
        ob += (b == 0xFF);
        pc += mr_popcnt(b);
    }
    ts->pc += pc;
    ts->zb += zb;
    ts->ob += ob;
}
#endif /* MR_NEON */

static void ts_kernel(mr_tstate *ts, const uint8_t *p, size_t ne) {
#if MR_NEON
    if (!ts->scalar) {
        switch (ts->kind) {
        case 1: k16(ts, p, ne, 0); return;
        case 2: k16(ts, p, ne, 1); return;
        case 3: k_f32(ts, p, ne); return;
        default: break; /* F64 has no vector kernel */
        }
    }
#endif
    k_float_scalar(ts, p, ne);
}

static void ts_raw(mr_tstate *ts, const uint8_t *p, size_t n) {
#if MR_NEON
    if (!ts->scalar) {
        k_raw_neon(ts, p, n);
        return;
    }
#endif
    k_raw_scalar(ts, p, n);
}

static void ts_feed(mr_tstate *ts, const uint8_t *p, size_t n) {
    if (ts->hash) mr_sha256_update(&ts->sha, p, n);
    if (ts->kind == 0) {
        ts_raw(ts, p, n);
        return;
    }
    size_t es = ts->es;
    if (ts->carry_n) {
        size_t need = es - ts->carry_n;
        if (n < need) {
            memcpy(ts->carry + ts->carry_n, p, n);
            ts->carry_n += n;
            return;
        }
        memcpy(ts->carry + ts->carry_n, p, need);
        ts_kernel(ts, ts->carry, 1);
        ts->carry_n = 0;
        p += need;
        n -= need;
    }
    size_t ne = n / es;
    if (ne) ts_kernel(ts, p, ne);
    size_t rem = n - ne * es;
    if (rem) {
        memcpy(ts->carry, p + ne * es, rem);
        ts->carry_n = rem;
    }
}

static void ts_stats(const mr_tstate *ts, uint64_t elems, mr_stats *st) {
    memset(st, 0, sizeof *st);
    st->elems = elems;
    if (ts->kind) {
        st->is_float = 1;
        st->nan = ts->nan; st->inf = ts->inf; st->subnormal = ts->sub; st->zero = ts->zer; st->zero_run_max = ts->run_max;
        st->has_finite = ts->fmin <= DBL_MAX && ts->fmax >= -DBL_MAX;
        st->fmin = ts->fmin == 0 ? 0.0 : ts->fmin; /* normalise -0 */
        st->fmax = ts->fmax == 0 ? 0.0 : ts->fmax;
    } else {
        st->zero_bytes = ts->zb;
        st->ones_bytes = ts->ob;
        if (ts->nib) {
            st->has_nibbles = 1;
            uint64_t pc = 0;
            for (int k = 0; k < 16; k++) {
                st->nibble[k] = ts->nibh[k];
                pc += ts->nibh[k] * (uint64_t)mr_popcnt((unsigned)k);
            }
            st->popcount = pc;
        } else {
            st->popcount = ts->pc;
        }
    }
}

static void ts_end(mr_tstate *ts, mr_tensor *t) {
    mr_sha256_final(&ts->sha, t->sha);
    ts_stats(ts, (t->end - t->begin) / mr_dtype_size(t->dtype), &t->st);
}

void mr_audit(int dtype, const void *p, size_t bytes, int scalar, mr_stats *out) {
    mr_tstate ts;
    size_t es = mr_dtype_size(dtype);
    memset(out, 0, sizeof *out);
    if (!es) return;
    ts_begin(&ts, dtype, scalar, 0);
    if (bytes >= es) ts_feed(&ts, (const uint8_t *)p, bytes - bytes % es);
    ts_stats(&ts, bytes / es, out);
}

/* ======================================================================== header validation */
typedef struct { uint64_t begin, end; size_t idx; } ord_t;

static int cmp_tensor_name(const void *a, const void *b) {
    const mr_tensor *x = (const mr_tensor *)a, *y = (const mr_tensor *)b;
    size_t l = x->name_len < y->name_len ? x->name_len : y->name_len;
    int c = memcmp(x->name, y->name, l);
    if (c) return c;
    return (x->name_len > y->name_len) - (x->name_len < y->name_len);
}

static int cmp_ord(const void *a, const void *b) {
    const ord_t *x = (const ord_t *)a, *y = (const ord_t *)b;
    if (x->begin != y->begin) return x->begin < y->begin ? -1 : 1;
    if (x->end != y->end) return x->end < y->end ? -1 : 1;
    return (x->idx > y->idx) - (x->idx < y->idx);
}

static void seterr(mr_shard *s, int e, const char *fmt, ...) {
    va_list ap;
    s->err = e;
    va_start(ap, fmt);
    vsnprintf(s->errmsg, sizeof s->errmsg, fmt, ap);
    va_end(ap);
}

/* Parse header JSON into s->t (sorted by name), s->name_pool. Returns mr_err. */
static int parse_header(const char *json, size_t len, uint64_t data_len, mr_shard *s) {
    jparser P;
    int e = j_parse(&P, json, len);
    if (e) {
        seterr(s, e, "header JSON invalid");
        j_free(&P);
        return e;
    }
    if (P.n[0].t != J_OBJ) {
        seterr(s, MR_E_SCHEMA, "header root is not an object");
        j_free(&P);
        return MR_E_SCHEMA;
    }
    size_t cnt = 0, meta = 0;
    for (size_t k = P.n[0].child; k; k = P.n[k].next) {
        if (j_keyeq(&P.n[k], "__metadata__")) meta++; else cnt++;
    }
    s->t = (mr_tensor *)calloc(cnt ? cnt : 1, sizeof(mr_tensor));
    s->name_pool = (char *)malloc(len + cnt + 1);
    if (!s->t || !s->name_pool) {
        seterr(s, MR_E_ALLOC, "alloc");
        j_free(&P);
        return MR_E_ALLOC;
    }
    if (meta > 1) {
        seterr(s, MR_E_DUP, "duplicate __metadata__");
        j_free(&P);
        return MR_E_DUP;
    }
    size_t ni = 0, pool = 0;
    for (size_t k = P.n[0].child; k; k = P.n[k].next) {
        const jnode *key = &P.n[k];
        const jnode *val = &P.n[key->child];
        if (j_keyeq(key, "__metadata__")) {
            if (val->t != J_OBJ) { seterr(s, MR_E_SCHEMA, "__metadata__ not an object"); j_free(&P); return MR_E_SCHEMA; }
            for (size_t m = val->child; m; m = P.n[m].next)
                if (P.n[P.n[m].child].t != J_STR) { seterr(s, MR_E_SCHEMA, "__metadata__ values must be strings"); j_free(&P); return MR_E_SCHEMA; }
            continue;
        }
        if (val->t != J_OBJ || val->count != 3) { seterr(s, MR_E_SCHEMA, "tensor entry malformed"); j_free(&P); return MR_E_SCHEMA; }
        const jnode *jd = NULL, *js = NULL, *jo = NULL;
        for (size_t m = val->child; m; m = P.n[m].next) {
            const jnode *mk = &P.n[m], *mv = &P.n[mk->child];
            if (j_keyeq(mk, "dtype") && !jd) jd = mv;
            else if (j_keyeq(mk, "shape") && !js) js = mv;
            else if (j_keyeq(mk, "data_offsets") && !jo) jo = mv;
            else { seterr(s, MR_E_SCHEMA, "unknown or duplicate tensor key"); j_free(&P); return MR_E_SCHEMA; }
        }
        if (!jd || !js || !jo || jd->t != J_STR || js->t != J_ARR || jo->t != J_ARR || jo->count != 2) {
            seterr(s, MR_E_SCHEMA, "tensor entry fields missing or wrong type");
            j_free(&P);
            return MR_E_SCHEMA;
        }
        mr_tensor *t = &s->t[ni++];
        t->dtype = -1;
        for (int d = 0; d < MR_DTYPE_COUNT; d++)
            if (j_keyeq(jd, DTN[d])) t->dtype = d;
        if (t->dtype < 0) { seterr(s, MR_E_DTYPE, "unsupported dtype"); j_free(&P); return MR_E_DTYPE; }
        if (js->count > MR_MAX_DIMS) { seterr(s, MR_E_SHAPE, "too many dims"); j_free(&P); return MR_E_SHAPE; }
        uint64_t elems = 1;
        int ovf = 0;
        for (size_t m = js->child; m; m = P.n[m].next) {
            if (!P.n[m].isuint) { seterr(s, MR_E_SHAPE, "shape entry not a non-negative integer"); j_free(&P); return MR_E_SHAPE; }
            uint64_t d = P.n[m].u;
            t->shape[t->ndim++] = d;
            if (d && elems > UINT64_MAX / d) ovf = 1;
            else elems *= d;
        }
        size_t o0 = jo->child, o1 = P.n[o0].next;
        if (!P.n[o0].isuint || !P.n[o1].isuint) { seterr(s, MR_E_OFFSETS, "data_offsets not integers"); j_free(&P); return MR_E_OFFSETS; }
        t->begin = P.n[o0].u;
        t->end = P.n[o1].u;
        if (t->begin > t->end) { seterr(s, MR_E_OFFSETS, "begin > end"); j_free(&P); return MR_E_OFFSETS; }
        size_t es = mr_dtype_size(t->dtype);
        if (ovf || elems > UINT64_MAX / es || elems * es != t->end - t->begin) {
            seterr(s, MR_E_SHAPE, "shape*dtype size does not match data_offsets");
            j_free(&P);
            return MR_E_SHAPE;
        }
        if (key->slen == 0 || memchr(key->s, 0, key->slen)) { seterr(s, MR_E_SCHEMA, "empty tensor name"); j_free(&P); return MR_E_SCHEMA; }
        t->name = s->name_pool + pool;
        t->name_len = key->slen;
        memcpy(t->name, key->s, key->slen);
        t->name[key->slen] = 0;
        pool += key->slen + 1;
    }
    s->n = ni;
    j_free(&P);
    qsort(s->t, s->n, sizeof(mr_tensor), cmp_tensor_name);
    for (size_t i = 1; i < s->n; i++)
        if (cmp_tensor_name(&s->t[i - 1], &s->t[i]) == 0) { seterr(s, MR_E_DUP, "duplicate tensor name"); return MR_E_DUP; }
    /* offsets must tile [0, data_len) without gaps or overlaps */
    ord_t *o = (ord_t *)malloc((s->n ? s->n : 1) * sizeof(ord_t));
    if (!o) { seterr(s, MR_E_ALLOC, "alloc"); return MR_E_ALLOC; }
    for (size_t i = 0; i < s->n; i++) { o[i].begin = s->t[i].begin; o[i].end = s->t[i].end; o[i].idx = i; }
    qsort(o, s->n, sizeof(ord_t), cmp_ord);
    uint64_t pos = 0;
    for (size_t i = 0; i < s->n; i++) {
        if (o[i].begin != pos) {
            seterr(s, MR_E_OFFSETS, "tensor offsets %s at byte %llu", o[i].begin > pos ? "leave a gap" : "overlap", (unsigned long long)pos);
            free(o);
            return MR_E_OFFSETS;
        }
        pos = o[i].end;
    }
    free(o);
    if (pos != data_len) {
        seterr(s, MR_E_SIZE, "tensors cover %llu bytes but data region has %llu (truncated or trailing bytes)", (unsigned long long)pos, (unsigned long long)data_len);
        return MR_E_SIZE;
    }
    return MR_OK;
}

/* ======================================================================== Merkle */
static int leaf_hash(const mr_tensor *t, uint8_t out[32]) {
    mr_buf b = {0};
    char hex[65];
    mr_sha256 c;
    mr_buf_printf(&b, "%zu:", t->name_len);
    buf_reserve(&b, t->name_len);
    if (!b.oom) {
        memcpy(b.p + b.len, t->name, t->name_len);
        b.len += t->name_len;
        b.p[b.len] = 0;
    }
    mr_hex32(t->sha, hex);
    mr_buf_printf(&b, "\t%s\t", mr_dtype_name(t->dtype));
    for (uint32_t i = 0; i < t->ndim; i++) mr_buf_printf(&b, i ? ",%llu" : "%llu", (unsigned long long)t->shape[i]);
    mr_buf_printf(&b, "\t%llu\t%llu\t%s", (unsigned long long)t->begin, (unsigned long long)t->end, hex);
    if (b.oom || !b.p) { mr_buf_free(&b); return -1; }   /* never hash a truncated leaf */
    uint8_t zero = 0;
    mr_sha256_init(&c);
    mr_sha256_update(&c, &zero, 1);
    mr_sha256_update(&c, b.p, b.len);
    mr_sha256_final(&c, out);
    mr_buf_free(&b);
    return 0;
}

static int merkle_root(const mr_shard *s, uint8_t out[32]) {
    if (s->n == 0) {
        mr_sha256_oneshot("", 0, out);
        return 0;
    }
    uint8_t *h = (uint8_t *)malloc(s->n * 32);
    if (!h) return -1;
    for (size_t i = 0; i < s->n; i++)
        if (leaf_hash(&s->t[i], h + 32 * i) != 0) { free(h); return -1; }
    size_t cnt = s->n;
    while (cnt > 1) {
        size_t nc = 0;
        for (size_t i = 0; i < cnt; i += 2) {
            if (i + 1 < cnt) {
                mr_sha256 c;
                uint8_t one = 1;
                mr_sha256_init(&c);
                mr_sha256_update(&c, &one, 1);
                mr_sha256_update(&c, h + 32 * i, 64);
                mr_sha256_final(&c, h + 32 * nc);
            } else if (nc != i) {
                memmove(h + 32 * nc, h + 32 * i, 32);
            }
            nc++;
        }
        cnt = nc;
    }
    memcpy(out, h, 32);
    free(h);
    return 0;
}

/* ======================================================================== parallel engine */
void mr_shard_free(mr_shard *s) {
    for (size_t i = 0; s->t && i < s->n; i++) free(s->t[i].fa);
    free(s->t);
    free(s->name_pool);
    free(s->path);
    s->t = NULL;
    s->name_pool = NULL;
    s->path = NULL;
    s->n = 0;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* 0 ok, -1 read error (errno), -2 end of file before n bytes */
static int read_full_at(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    while (n) {
        ssize_t r = pread(fd, p, n, (off_t)off);
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) return -1;
        if (r == 0) return -2;
        p += r;
        off += (uint64_t)r;
        n -= (size_t)r;
    }
    return 0;
}

static void err_text(int e, char *out, size_t n) {
    if (strerror_r(e, out, n) != 0) snprintf(out, n, "error %d", e);
}

unsigned mr_threads_auto(void) {
    long c = sysconf(_SC_NPROCESSORS_ONLN);
    if (c < 1) c = 1;
    if (c > (long)MR_THREADS_AUTO_MAX) c = (long)MR_THREADS_AUTO_MAX;
    return (unsigned)c;
}

void mr_opts_default(mr_opts *o) {
    memset(o, 0, sizeof *o);
    o->threads = mr_threads_auto();
    o->chunk = MR_CHUNK_DEFAULT;
    o->stripe = MR_STRIPE_DEFAULT;
}

typedef struct {
    int fd;
    uint8_t *hdr;      /* 8-byte length prefix + header JSON, as read when the shard was opened */
    struct stat st0;   /* size, inode, modification and change time when opened */
} shard_rt;

enum { JOB_HEADER, JOB_FILE, JOB_TENSOR, JOB_HASH, JOB_STRIPE, JOB_CONFIG };

typedef struct {
    int kind;
    int err, sys_errno;     /* job result: mr_err, errno of a failed read */
    const char *msg;        /* static message of err */
    size_t shard, tensor, slot;
    uint64_t lo, hi;        /* JOB_STRIPE: byte range inside the tensor */
    uint64_t cost;          /* bytes, for the order of the queue */
} mr_job;

typedef struct {
    mr_tstate ts;
    uint64_t lead, elems;   /* zero elements at the start of the stripe, elements of the stripe */
} stripe_res;

typedef struct {
    mr_job *jobs;
    size_t njobs, next;
    pthread_mutex_t mu;
    char *const *paths;
    mr_shard *sh;
    shard_rt *rt;
    stripe_res *res;
    mr_config *cfg;
    size_t chunk;
    int scalar;
    int fa_mode;            /* --float-audit: MR_FA_AUTO / MR_FA_SCALAR / MR_FA_PARITY */
    mr_fa_part *fparts;     /* --float-audit: one part per statistics stripe (slot) */
} mr_pool;

static const char MSG_SHORT[] = "short read: file changed or truncated while reading";
static const char MSG_CHANGED[] = "file changed while reading";

static void job_fail(mr_job *J, int err, const char *msg, int sys_errno) {
    J->err = err;
    J->msg = msg;
    J->sys_errno = sys_errno;
}

static int job_read(mr_job *J, int fd, void *buf, size_t n, uint64_t off) {
    int r = read_full_at(fd, buf, n, off);
    if (r == -1) job_fail(J, MR_E_IO, "read failed", errno);
    else if (r == -2) job_fail(J, MR_E_IO, MSG_SHORT, 0);
    return r;
}

/* open + header (phase 1); on success the shard keeps its descriptor and header bytes for phase 2 */
static void job_header(mr_pool *P, mr_job *J) {
    mr_shard *s = &P->sh[J->shard];
    shard_rt *rt = &P->rt[J->shard];
    const char *path = P->paths[J->shard];
    char et[96];
    size_t pl = strlen(path);
    s->path = (char *)malloc(pl + 1);
    if (!s->path) { seterr(s, MR_E_ALLOC, "alloc"); return; }
    memcpy(s->path, path, pl + 1);
    s->name = strrchr(s->path, '/');
    s->name = s->name ? s->name + 1 : s->path;
    /* O_NONBLOCK: open() on a FIFO named *.safetensors must not block; regular files ignore the flag */
    int fd = open(path, O_RDONLY | O_NONBLOCK);
    if (fd < 0) { err_text(errno, et, sizeof et); seterr(s, MR_E_IO, "open failed: %s", et); return; }
    if (fstat(fd, &rt->st0) != 0 || !S_ISREG(rt->st0.st_mode)) { seterr(s, MR_E_IO, "not a regular file"); close(fd); return; }
    s->file_size = (uint64_t)rt->st0.st_size;
    uint8_t lenb[8], *hdr = NULL;
    size_t got = s->file_size < 8 ? (size_t)s->file_size : 8;
    const char *fmt = got && read_full_at(fd, lenb, got, 0) == 0 ? mr_sniff_format(lenb, got, s->file_size, path) : NULL;
    if (fmt) { seterr(s, MR_E_FORMAT, "unsupported_format: %s is not safetensors", fmt); close(fd); return; }
    if (s->file_size < 8 || read_full_at(fd, lenb, 8, 0) != 0) { seterr(s, MR_E_HEADER_LEN, "file shorter than 8 bytes"); close(fd); return; }
    for (int i = 7; i >= 0; i--) s->header_len = (s->header_len << 8) | lenb[i];
    if (s->header_len > MR_MAX_HEADER || s->header_len > s->file_size - 8) {
        seterr(s, MR_E_HEADER_LEN, "header length %llu invalid for file of %llu bytes", (unsigned long long)s->header_len, (unsigned long long)s->file_size);
        close(fd);
        return;
    }
    s->data_len = s->file_size - 8 - s->header_len;
    size_t hl = (size_t)s->header_len;
    hdr = (uint8_t *)malloc(8 + hl + 1);
    if (!hdr) { seterr(s, MR_E_ALLOC, "alloc"); close(fd); return; }
    memcpy(hdr, lenb, 8);
    if (read_full_at(fd, hdr + 8, hl, 8) != 0) { seterr(s, MR_E_IO, "header read failed"); free(hdr); close(fd); return; }
    mr_sha256_oneshot(hdr, 8 + hl, s->header_sha);
    if (parse_header((const char *)hdr + 8, hl, s->data_len, s) != MR_OK) { free(hdr); close(fd); return; }
    rt->fd = fd;
    rt->hdr = hdr;
}

/* the whole file in order: file_sha256 (the only strictly sequential job of a shard) */
static void job_file(mr_pool *P, mr_job *J, uint8_t *buf) {
    mr_shard *s = &P->sh[J->shard];
    shard_rt *rt = &P->rt[J->shard];
    uint64_t off = 0, hl8 = 8 + s->header_len;
    mr_sha256 c;
    mr_sha256_init(&c);
    while (off < s->file_size) {
        size_t n = (s->file_size - off) < (uint64_t)P->chunk ? (size_t)(s->file_size - off) : P->chunk;
        if (job_read(J, rt->fd, buf, n, off) != 0) return;
        if (off < hl8) { /* the header part must be the header we parsed */
            size_t hn = (size_t)(hl8 - off) < n ? (size_t)(hl8 - off) : n;
            if (memcmp(buf, rt->hdr + off, hn) != 0) { job_fail(J, MR_E_IO, MSG_CHANGED, 0); return; }
        }
        mr_sha256_update(&c, buf, n);
        off += n;
    }
    uint8_t extra;
    ssize_t r;
    do r = pread(rt->fd, &extra, 1, (off_t)off); while (r < 0 && errno == EINTR);
    if (r != 0) { job_fail(J, MR_E_IO, MSG_CHANGED, 0); return; } /* the file grew (or cannot be read) */
    mr_sha256_final(&c, s->file_sha);
}

/* zero elements at the start of a buffer of floats; stops at the first element that is not +-0 */
static uint64_t lead_zeros(const mr_tstate *ts, const uint8_t *p, size_t ne, int *stopped) {
    int eb, mb, w;
    float_fmt(ts->kind, &eb, &mb, &w);
    const uint64_t magm = (1ull << (w - 1)) - 1u;
    size_t i = 0;
    for (; i < ne; i++) {
        uint64_t v = 0;
        memcpy(&v, p + ts->es * i, ts->es);
        if (v & magm) { *stopped = 1; break; }
    }
    return i;
}

/* JOB_TENSOR: hash + statistics, JOB_HASH: hash only (the statistics run as stripes), JOB_STRIPE: statistics of [lo, hi) */
static void job_tensor(mr_pool *P, mr_job *J, uint8_t *buf) {
    mr_shard *s = &P->sh[J->shard];
    shard_rt *rt = &P->rt[J->shard];
    mr_tensor *t = &s->t[J->tensor];
    uint64_t base = 8 + s->header_len + t->begin, lo = 0, hi = t->end - t->begin;
    if (J->kind == JOB_STRIPE) { lo = J->lo; hi = J->hi; }
    if (J->kind == JOB_HASH) {
        mr_sha256 c;
        mr_sha256_init(&c);
        for (uint64_t off = lo; off < hi;) {
            size_t n = (hi - off) < (uint64_t)P->chunk ? (size_t)(hi - off) : P->chunk;
            if (job_read(J, rt->fd, buf, n, base + off) != 0) return;
            mr_sha256_update(&c, buf, n);
            off += n;
        }
        mr_sha256_final(&c, t->sha);
        return;
    }
    mr_tstate ts;
    ts_begin(&ts, t->dtype, P->scalar, J->kind == JOB_TENSOR);
    uint64_t lead = 0;
    int stopped = (ts.kind == 0); /* leading zeros matter for float stripes only */
    /* --float-audit rides on this read: every buffer is classified right after hash and statistics, still in cache.
     * Stripe borders and read buffers are multiples of 1024 bytes, so no 16-bit element is ever split. */
    mr_fa_stream fs;
    mr_fa_part fpart, *fo = NULL;
    if (t->fa) {
        fo = J->kind == JOB_STRIPE ? &P->fparts[J->slot] : &fpart;
        mr_fa_stream_begin(&fs, t->dtype == MR_F16, t->fa->cols, lo / 2, P->fa_mode, fo);
    }
    for (uint64_t off = lo; off < hi;) {
        size_t n = (hi - off) < (uint64_t)P->chunk ? (size_t)(hi - off) : P->chunk;
        if (job_read(J, rt->fd, buf, n, base + off) != 0) return;
        if (J->kind == JOB_STRIPE && !stopped) lead += lead_zeros(&ts, buf, n / ts.es, &stopped);
        ts_feed(&ts, buf, n);
        if (fo) mr_fa_stream_feed(&fs, buf, n / 2);
        off += n;
    }
    if (fo) {
        mr_fa_stream_end(&fs);
        if (J->kind == JOB_TENSOR) mr_fa_tensor_add(t->fa, &fpart);
    }
    if (J->kind == JOB_TENSOR) {
        ts_end(&ts, t);
    } else {
        stripe_res *r = &P->res[J->slot];
        r->ts = ts;
        r->lead = lead;
        r->elems = (hi - lo) / ts.es;
    }
}

static int same_file(const struct stat *a, const struct stat *b);

MR_NOINLINE static void cfg_err(mr_config *c, int e, const char *fmt, const char *arg) {
    c->err = e;
    snprintf(c->errmsg, sizeof c->errmsg, fmt, arg);
}

/* JOB_CONFIG: one companion file, never through a symbolic link, regular, hashed whole and unchanged at the end */
static void job_config(mr_pool *P, mr_job *J, uint8_t *buf) {
    mr_config *c = &P->cfg[J->shard];
    char et[96];
    struct stat a, b;
    int fd = open(c->path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        if (errno == ELOOP) { cfg_err(c, MR_E_SYMLINK, "%s", "symbolic link: not followed (fail-closed)"); return; }
        err_text(errno, et, sizeof et);
        cfg_err(c, MR_E_IO, "open failed: %s", et);
        return;
    }
    if (fstat(fd, &a) != 0 || !S_ISREG(a.st_mode)) { cfg_err(c, MR_E_IO, "%s", "not a regular file"); close(fd); return; }
    mr_sha256 h;
    mr_sha256_init(&h);
    uint64_t off = 0, size = (uint64_t)a.st_size;
    while (off < size) {
        size_t n = (size - off) < (uint64_t)P->chunk ? (size_t)(size - off) : P->chunk;
        if (job_read(J, fd, buf, n, off) != 0) { cfg_err(c, MR_E_IO, "%s", J->msg); close(fd); return; }
        mr_sha256_update(&h, buf, n);
        off += n;
    }
    uint8_t extra;
    ssize_t r;
    do r = pread(fd, &extra, 1, (off_t)off); while (r < 0 && errno == EINTR);
    if (r != 0 || fstat(fd, &b) != 0 || !same_file(&a, &b)) { cfg_err(c, MR_E_IO, "%s", MSG_CHANGED); close(fd); return; }
    close(fd);
    c->size = size;
    mr_sha256_final(&h, c->sha);
}

static void run_job(mr_pool *P, mr_job *J, uint8_t *buf) {
    switch (J->kind) {
    case JOB_HEADER: job_header(P, J); break;
    case JOB_FILE: job_file(P, J, buf); break;
    case JOB_CONFIG: job_config(P, J, buf); break;
    default: job_tensor(P, J, buf); break;
    }
}

typedef struct { mr_pool *P; uint8_t *buf; } mr_worker;

static void *pool_worker(void *arg) {
    mr_worker *W = (mr_worker *)arg;
    mr_pool *P = W->P;
    for (;;) {
        pthread_mutex_lock(&P->mu);
        size_t k = P->next < P->njobs ? P->next++ : (size_t)-1;
        pthread_mutex_unlock(&P->mu);
        if (k == (size_t)-1) break;
        run_job(P, &P->jobs[k], W->buf);
    }
    return NULL;
}

/* runs every job of P on nth threads; the calling thread is one of them */
static void pool_run(mr_pool *P, unsigned nth, uint8_t **bufs) {
    pthread_t th[MR_THREADS_MAX];
    mr_worker W[MR_THREADS_MAX];
    int up[MR_THREADS_MAX];
    if ((size_t)nth > P->njobs) nth = P->njobs ? (unsigned)P->njobs : 1u;
    P->next = 0;
    for (unsigned i = 0; i < nth; i++) {
        W[i].P = P;
        W[i].buf = bufs[i];
        up[i] = i > 0 && pthread_create(&th[i], NULL, pool_worker, &W[i]) == 0;
    }
    pool_worker(&W[0]);
    for (unsigned i = 1; i < nth; i++)
        if (up[i]) pthread_join(th[i], NULL);
}

static int job_rank(const mr_job *J) { return J->kind == JOB_FILE || J->kind == JOB_CONFIG ? 0 : 1; }

/* queue order: whole-file jobs first (longest first), then the rest longest first; ties in a fixed order */
static int cmp_job(const void *a, const void *b) {
    const mr_job *x = (const mr_job *)a, *y = (const mr_job *)b;
    if (job_rank(x) != job_rank(y)) return job_rank(x) - job_rank(y);
    if (x->cost != y->cost) return x->cost > y->cost ? -1 : 1;
    if (x->shard != y->shard) return x->shard < y->shard ? -1 : 1;
    if (x->tensor != y->tensor) return x->tensor < y->tensor ? -1 : 1;
    if (x->kind != y->kind) return x->kind - y->kind;
    return (x->lo > y->lo) - (x->lo < y->lo);
}

/* the error a shard reports: the whole-file job first, then tensors in name order (fixed, whatever the thread count) */
static int err_before(const mr_job *x, const mr_job *y) {
    if (job_rank(x) != job_rank(y)) return job_rank(x) < job_rank(y);
    if (x->tensor != y->tensor) return x->tensor < y->tensor;
    if (x->kind != y->kind) return x->kind < y->kind;
    return x->lo < y->lo;
}

/* statistics of a split tensor from its stripes, in order (zero runs may cross stripe borders) */
static void merge_stripes(const stripe_res *r, size_t n, int dtype, int scalar, mr_tensor *t) {
    mr_tstate m;
    ts_begin(&m, dtype, scalar, 0);
    uint64_t cur = 0, best = 0;
    for (size_t k = 0; k < n; k++) {
        const mr_tstate *s = &r[k].ts;
        m.nan += s->nan; m.inf += s->inf; m.sub += s->sub; m.zer += s->zer;
        m.pc += s->pc; m.zb += s->zb; m.ob += s->ob;
        for (int q = 0; q < 16; q++) m.nibh[q] += s->nibh[q];
        if (s->fmin < m.fmin) m.fmin = s->fmin;
        if (s->fmax > m.fmax) m.fmax = s->fmax;
        if (r[k].lead == r[k].elems) {
            cur += r[k].elems;
            if (cur > best) best = cur;
        } else {
            if (cur + r[k].lead > best) best = cur + r[k].lead;
            if (s->run_max > best) best = s->run_max;
            cur = s->run;
        }
    }
    m.run = cur;
    m.run_max = best;
    ts_stats(&m, (t->end - t->begin) / mr_dtype_size(dtype), &t->st);
}

static int same_file(const struct stat *a, const struct stat *b) {
    return a->st_size == b->st_size && a->st_ino == b->st_ino && a->st_dev == b->st_dev && a->st_mtime == b->st_mtime &&
           a->st_ctime == b->st_ctime && MR_MTIME_NS(*a) == MR_MTIME_NS(*b) && MR_CTIME_NS(*a) == MR_CTIME_NS(*b);
}

int mr_run(char *const *paths, size_t n, const mr_opts *o, mr_shard *out) { return mr_run_ex(paths, n, NULL, 0, o, out); }

int mr_run_ex(char *const *paths, size_t n, mr_config *cfg, size_t ncfg, const mr_opts *o, mr_shard *out) {
    mr_opts d;
    if (!o) { mr_opts_default(&d); o = &d; }
    unsigned nth = o->threads < 1 ? 1u : o->threads > MR_THREADS_MAX ? MR_THREADS_MAX : o->threads;
    size_t chunk = o->chunk;
    if (chunk < 4096 || chunk > (256u << 20) || chunk % 1024) chunk = MR_CHUNK_DEFAULT;
    uint64_t stripe = o->stripe;
    if (stripe && (stripe < 1024 || stripe % 1024)) stripe = MR_STRIPE_DEFAULT;
    memset(out, 0, n * sizeof *out);
    for (size_t i = 0; i < ncfg; i++) { cfg[i].err = 0; cfg[i].errmsg[0] = 0; cfg[i].size = 0; memset(cfg[i].sha, 0, 32); }
    if (n == 0 && ncfg == 0) return 0;
    mr_pool P;
    memset(&P, 0, sizeof P);
    P.paths = paths;
    P.sh = out;
    P.chunk = chunk;
    P.scalar = o->scalar;
    P.fa_mode = o->float_audit > 0 ? o->float_audit - 1 : MR_FA_AUTO;
    P.cfg = cfg;
    pthread_mutex_init(&P.mu, NULL);
    uint8_t *bufs[MR_THREADS_MAX];
    unsigned nb = 0;
    while (nb < nth && (bufs[nb] = (uint8_t *)malloc(chunk)) != NULL) nb++;
    P.rt = (shard_rt *)calloc(n ? n : 1, sizeof(shard_rt));
    P.jobs = (mr_job *)calloc(n ? n : 1, sizeof(mr_job));
    size_t failed = 0;
    if (nb == 0 || !P.rt || !P.jobs) {
        for (size_t i = 0; i < n; i++) { seterr(&out[i], MR_E_ALLOC, "alloc"); out[i].name = NULL; }
        for (size_t i = 0; i < ncfg; i++) cfg_err(&cfg[i], MR_E_ALLOC, "%s", "alloc");
        while (nb) free(bufs[--nb]);
        free(P.rt);
        free(P.jobs);
        pthread_mutex_destroy(&P.mu);
        return (int)(n + ncfg);
    }
    double t0 = now_s();
    /* phase 1: open and validate every header */
    for (size_t i = 0; i < n; i++) {
        P.rt[i].fd = -1;
        P.jobs[i].kind = JOB_HEADER;
        P.jobs[i].shard = i;
    }
    P.njobs = n;
    pool_run(&P, nb, bufs);
    free(P.jobs);
    P.jobs = NULL;
    /* --float-audit: one result per BF16 / F16 tensor (before the jobs are counted: an alloc failure drops the shard) */
    for (size_t i = 0; o->float_audit && i < n; i++)
        for (size_t j = 0; !out[i].err && j < out[i].n; j++) {
            mr_tensor *ft = &out[i].t[j];
            if (ft->dtype != MR_BF16 && ft->dtype != MR_F16) continue;
            ft->fa = (mr_fa_tensor *)malloc(sizeof(mr_fa_tensor));
            if (!ft->fa) { seterr(&out[i], MR_E_ALLOC, "alloc"); free(P.rt[i].hdr); P.rt[i].hdr = NULL; } /* phase 3 skips it */
            else mr_fa_tensor_init(ft->fa, ft->dtype == MR_F16, (ft->end - ft->begin) / 2, ft->ndim, ft->shape);
        }
    /* phase 2: one queue of whole-file, tensor, hash and stripe jobs */
    size_t nj = ncfg, nslots = 0, ntens = 0;
    for (size_t i = 0; i < n; i++) {
        if (out[i].err) continue;
        nj++;
        for (size_t j = 0; j < out[i].n; j++) {
            uint64_t len = out[i].t[j].end - out[i].t[j].begin;
            ntens++;
            if (!len) continue;
            if (stripe && len > 2 * stripe) {
                size_t k = (size_t)((len + stripe - 1) / stripe);
                nj += 1 + k;
                nslots += k;
            } else {
                nj++;
            }
        }
    }
    size_t *first = (size_t *)malloc((ntens ? ntens : 1) * sizeof(size_t));
    size_t *cnt = (size_t *)calloc(ntens ? ntens : 1, sizeof(size_t));
    P.jobs = (mr_job *)calloc(nj ? nj : 1, sizeof(mr_job));
    P.res = (stripe_res *)calloc(nslots ? nslots : 1, sizeof(stripe_res));
    if (o->float_audit) P.fparts = (mr_fa_part *)calloc(nslots ? nslots : 1, sizeof(mr_fa_part));
    if (!first || !cnt || !P.jobs || !P.res || (o->float_audit && !P.fparts)) {
        for (size_t i = 0; i < n; i++)
            if (!out[i].err) seterr(&out[i], MR_E_ALLOC, "alloc");
        for (size_t i = 0; i < ncfg; i++) cfg_err(&cfg[i], MR_E_ALLOC, "%s", "alloc");
        nj = 0;
    } else {
        size_t k = 0, slot = 0, g = 0;
        for (size_t i = 0; i < ncfg; i++) {
            struct stat cs;
            mr_job *J = &P.jobs[k++];
            J->kind = JOB_CONFIG;
            J->shard = i;
            J->cost = lstat(cfg[i].path, &cs) == 0 && cs.st_size > 0 ? (uint64_t)cs.st_size : 0;
        }
        for (size_t i = 0; i < n; i++) {
            if (out[i].err) continue;
            mr_job *J = &P.jobs[k++];
            J->kind = JOB_FILE;
            J->shard = i;
            J->cost = out[i].file_size;
            for (size_t j = 0; j < out[i].n; j++, g++) {
                uint64_t len = out[i].t[j].end - out[i].t[j].begin;
                first[g] = (size_t)-1;
                if (!len) continue;
                if (stripe && len > 2 * stripe) {
                    J = &P.jobs[k++];
                    J->kind = JOB_HASH;
                    J->shard = i;
                    J->tensor = j;
                    J->cost = len;
                    first[g] = slot;
                    for (uint64_t lo = 0; lo < len; lo += stripe) {
                        J = &P.jobs[k++];
                        J->kind = JOB_STRIPE;
                        J->shard = i;
                        J->tensor = j;
                        J->slot = slot++;
                        J->lo = lo;
                        J->hi = len - lo < stripe ? len : lo + stripe;
                        J->cost = J->hi - J->lo;
                        cnt[g]++;
                    }
                } else {
                    J = &P.jobs[k++];
                    J->kind = JOB_TENSOR;
                    J->shard = i;
                    J->tensor = j;
                    J->cost = len;
                }
            }
        }
        qsort(P.jobs, nj, sizeof(mr_job), cmp_job);
        P.njobs = nj;
        pool_run(&P, nb, bufs);
    }
    /* phase 3: per shard, in a fixed order: first error, file identity, empty and split tensors, the format-1 Merkle root */
    const mr_job **ferr = (const mr_job **)calloc(n, sizeof(mr_job *));
    for (size_t k = 0; k < nj && ferr; k++) {
        const mr_job *J = &P.jobs[k];
        if (J->kind != JOB_CONFIG && J->err && (!ferr[J->shard] || err_before(J, ferr[J->shard]))) ferr[J->shard] = J;
    }
    size_t g = 0;
    for (size_t i = 0; i < n; i++) {
        mr_shard *s = &out[i];
        shard_rt *rt = &P.rt[i];
        if (!s->err && !ferr) seterr(s, MR_E_ALLOC, "alloc");
        if (!s->err && ferr[i]) {
            if (ferr[i]->sys_errno) {
                char et[96];
                err_text(ferr[i]->sys_errno, et, sizeof et);
                seterr(s, ferr[i]->err, "%s: %s", ferr[i]->msg, et);
            } else {
                seterr(s, ferr[i]->err, "%s", ferr[i]->msg);
            }
        }
        struct stat st1;
        if (!s->err && (fstat(rt->fd, &st1) != 0 || !same_file(&rt->st0, &st1))) seterr(s, MR_E_IO, "%s", MSG_CHANGED);
        for (size_t j = 0; j < s->n && !s->err && first && cnt; j++) {
            mr_tensor *t = &s->t[j];
            if (t->end == t->begin) {
                mr_tstate ts;
                ts_begin(&ts, t->dtype, o->scalar, 1);
                ts_end(&ts, t);
            } else if (first[g + j] != (size_t)-1) {
                merge_stripes(P.res + first[g + j], cnt[g + j], t->dtype, o->scalar, t);
                for (size_t q = 0; t->fa && q < cnt[g + j]; q++) mr_fa_tensor_add(t->fa, &P.fparts[first[g + j] + q]);
            }
            if (t->fa) mr_fa_tensor_finish(t->fa); /* stripes merged strictly in tensor order */
        }
        if (s->n && rt->hdr) g += s->n;
        if (!s->err && merkle_root(s, s->merkle) != 0) seterr(s, MR_E_ALLOC, "alloc");
        if (rt->fd >= 0) close(rt->fd);
        free(rt->hdr);
        if (s->err) failed++;
    }
    for (size_t i = 0; i < ncfg; i++) failed += cfg[i].err != 0;
    double wall = now_s() - t0;
    for (size_t i = 0; i < n; i++) out[i].seconds = wall;
    free((void *)ferr);
    free(first);
    free(cnt);
    free(P.jobs);
    free(P.res);
    free(P.fparts);
    free(P.rt);
    while (nb) free(bufs[--nb]);
    pthread_mutex_destroy(&P.mu);
    return (int)failed;
}

int mr_shard_run(const char *path, size_t chunk, mr_shard *out) {
    mr_opts o;
    mr_opts_default(&o);
    o.threads = 1;
    o.chunk = chunk;
    char *p = (char *)path;
    mr_run(&p, 1, &o, out);
    return out->err;
}

/* ======================================================================== model hash + JSON */
void mr_model_hash(mr_shard *const *sh, size_t n, uint8_t out[32]) { mr_model_hash_ex(sh, n, 0, out); }

void mr_model_hash_ex(mr_shard *const *sh, size_t n, int salted, uint8_t out[32]) {
    mr_sha256 c;
    mr_sha256_init(&c);
    static const char pre[] = "ModelReceipt-v1\n";
    static const char pre_salted[] = "ModelReceipt-v1-salted\n";   /* a salted receipt can never equal an unsalted one */
    if (salted) mr_sha256_update(&c, pre_salted, sizeof pre_salted - 1);
    else mr_sha256_update(&c, pre, sizeof pre - 1);
    for (size_t i = 0; i < n; i++) {
        mr_buf b = {0};
        char f[65], h[65], m[65];
        mr_hex32(sh[i]->file_sha, f);
        mr_hex32(sh[i]->header_sha, h);
        mr_hex32(sh[i]->merkle, m);
        mr_buf_printf(&b, "shard\t%s\t%llu\t%s\t%s\t%s\t%zu\n", sh[i]->name, (unsigned long long)sh[i]->file_size, f, h, m, sh[i]->n);
        mr_sha256_update(&c, b.p, b.len);
        mr_buf_free(&b);
    }
    mr_sha256_final(&c, out);
}

/* ======================================================================== salted commitments */
int mr_salt_parse(const char *hex, uint8_t *out, size_t *n) {
    size_t l = hex ? strlen(hex) : 0;
    if (l < 2 * MR_SALT_MIN || l > 2 * MR_SALT_MAX || (l & 1u)) return -1;
    for (size_t i = 0; i < l; i += 2) {
        int hi = hexv((unsigned char)hex[i]), lo = hexv((unsigned char)hex[i + 1]);
        if (hi < 0 || lo < 0) return -1;
        out[i / 2] = (uint8_t)(hi * 16 + lo);
    }
    *n = l / 2;
    return 0;
}

/* commitment = SHA256("ModelReceipt-salt-v1" 00 kind be64(salt_len) salt hash32), kind = 'T' tensor, 'H' header, 'F' file */
void mr_salted_commit(int kind, const uint8_t *salt, size_t salt_len, const uint8_t in[32], uint8_t out[32]) {
    static const char dom[] = "ModelReceipt-salt-v1";
    mr_sha256 c;
    uint8_t head[2 + 8];
    head[0] = 0;
    head[1] = (uint8_t)kind;
    for (int i = 0; i < 8; i++) head[2 + i] = (uint8_t)(((uint64_t)salt_len >> (56 - 8 * i)) & 0xFFu);
    mr_sha256_init(&c);
    mr_sha256_update(&c, dom, sizeof dom - 1);
    mr_sha256_update(&c, head, sizeof head);
    mr_sha256_update(&c, salt, salt_len);
    mr_sha256_update(&c, in, 32);
    mr_sha256_final(&c, out);
}

int mr_shard_apply_salt(mr_shard *s, const uint8_t *salt, size_t salt_len) {
    uint8_t tmp[32];
    if (s->err) return 0;
    for (size_t i = 0; i < s->n; i++) {
        mr_salted_commit('T', salt, salt_len, s->t[i].sha, tmp);
        memcpy(s->t[i].sha, tmp, 32);
    }
    mr_salted_commit('H', salt, salt_len, s->header_sha, tmp);
    memcpy(s->header_sha, tmp, 32);
    mr_salted_commit('F', salt, salt_len, s->file_sha, tmp);
    memcpy(s->file_sha, tmp, 32);
    return merkle_root(s, s->merkle);   /* leaves now carry the salted tensor hashes */
}

static void json_num_f(mr_buf *b, int has, double v, int dtype) {
    if (!has) { mr_buf_printf(b, "null"); return; }
    mr_buf_printf(b, dtype == MR_F64 ? "%.17g" : "%.9g", v);
}

static void stats_json(mr_buf *b, const mr_tensor *t) {
    const mr_stats *s = &t->st;
    mr_buf_printf(b, "{\"elems\":%llu", (unsigned long long)s->elems);
    if (s->is_float) {
        mr_buf_printf(b, ",\"nan\":%llu,\"inf\":%llu,\"subnormal\":%llu,\"zero\":%llu,\"zero_run_max\":%llu,\"min\":",
                      (unsigned long long)s->nan, (unsigned long long)s->inf, (unsigned long long)s->subnormal, (unsigned long long)s->zero,
                      (unsigned long long)s->zero_run_max);
        json_num_f(b, s->has_finite, s->fmin, t->dtype);
        mr_buf_printf(b, ",\"max\":");
        json_num_f(b, s->has_finite, s->fmax, t->dtype);
    } else {
        mr_buf_printf(b, ",\"popcount\":%llu,\"zero_bytes\":%llu,\"ones_bytes\":%llu", (unsigned long long)s->popcount,
                      (unsigned long long)s->zero_bytes, (unsigned long long)s->ones_bytes);
        if (s->has_nibbles) {
            mr_buf_printf(b, ",\"nibble\":[");
            for (int k = 0; k < 16; k++) mr_buf_printf(b, k ? ",%llu" : "%llu", (unsigned long long)s->nibble[k]);
            mr_buf_printf(b, "]");
        }
    }
    mr_buf_printf(b, "}");
}

void mr_shard_json(mr_buf *b, const mr_shard *s, int with_tensors) {
    char hx[65];
    mr_buf_printf(b, "{\"file\":");
    buf_json_str(b, s->name, strlen(s->name));
    if (s->err) {
        mr_buf_printf(b, ",\"error\":\"%s\",\"message\":", mr_err_name(s->err));
        buf_json_str(b, s->errmsg, strlen(s->errmsg));
        mr_buf_printf(b, "}");
        return;
    }
    mr_buf_printf(b, ",\"bytes\":%llu,\"header_bytes\":%llu", (unsigned long long)s->file_size, (unsigned long long)s->header_len);
    mr_hex32(s->file_sha, hx);
    mr_buf_printf(b, ",\"file_sha256\":\"%s\"", hx);
    mr_hex32(s->header_sha, hx);
    mr_buf_printf(b, ",\"header_sha256\":\"%s\"", hx);
    mr_hex32(s->merkle, hx);
    mr_buf_printf(b, ",\"merkle_root\":\"%s\",\"tensor_count\":%zu", hx, s->n);
    if (with_tensors) {
        mr_buf_printf(b, ",\"tensors\":[");
        for (size_t i = 0; i < s->n; i++) {
            const mr_tensor *t = &s->t[i];
            mr_buf_printf(b, i ? ",{\"name\":" : "{\"name\":");
            buf_json_str(b, t->name, t->name_len);
            mr_buf_printf(b, ",\"dtype\":\"%s\",\"shape\":[", mr_dtype_name(t->dtype));
            for (uint32_t d = 0; d < t->ndim; d++) mr_buf_printf(b, d ? ",%llu" : "%llu", (unsigned long long)t->shape[d]);
            mr_hex32(t->sha, hx);
            mr_buf_printf(b, "],\"begin\":%llu,\"end\":%llu,\"sha256\":\"%s\",\"stats\":", (unsigned long long)t->begin, (unsigned long long)t->end, hx);
            stats_json(b, t);
            mr_buf_printf(b, "}");
        }
        mr_buf_printf(b, "]");
    }
    mr_buf_printf(b, "}");
}

/* ======================================================================== structure-aware tensor Merkle tree (--merkle) */
static const char TREE_LEAF[] = "mr-leaf-v1";   /* hashed with its terminating NUL */
static const char TREE_NODE[] = "mr-node-v1";
static const char TREE_EMPTY[] = "mr-empty-v1"; /* hashed without a NUL */

MR_NOINLINE void mr_tree_leaf(const char *shard, size_t shard_len, const char *name, size_t name_len, const char *dtype, size_t dtype_len,
                  const char *shape_csv, size_t csv_len, const uint8_t digest[32], uint8_t out[32]) {
    static const uint8_t z = 0;
    mr_sha256 c;
    mr_sha256_init(&c);
    mr_sha256_update(&c, TREE_LEAF, sizeof TREE_LEAF);
    mr_sha256_update(&c, shard, shard_len);
    mr_sha256_update(&c, &z, 1);
    mr_sha256_update(&c, name, name_len);
    mr_sha256_update(&c, &z, 1);
    mr_sha256_update(&c, dtype, dtype_len);
    mr_sha256_update(&c, &z, 1);
    mr_sha256_update(&c, shape_csv, csv_len);
    mr_sha256_update(&c, &z, 1);
    mr_sha256_update(&c, digest, 32);
    mr_sha256_final(&c, out);
}

MR_NOINLINE static void tree_node(const uint8_t *l, const uint8_t *r, uint8_t out[32]) {
    mr_sha256 c;
    mr_sha256_init(&c);
    mr_sha256_update(&c, TREE_NODE, sizeof TREE_NODE);
    mr_sha256_update(&c, l, 32);
    mr_sha256_update(&c, r, 32);
    mr_sha256_final(&c, out);
}

void mr_tree_free(mr_tree *t) {
    free(t->h);
    t->h = NULL;
}

int mr_tree_build(mr_tree *t, const uint8_t *leaves, size_t n) {
    memset(t, 0, sizeof *t);
    t->n = n;
    if (n == 0) {
        mr_sha256_oneshot(TREE_EMPTY, sizeof TREE_EMPTY - 1, t->root);
        return 0;
    }
    size_t total = 0, c = n, L = 0;
    for (;;) {
        t->off[L] = total;
        t->cnt[L] = c;
        total += c;
        L++;
        if (c == 1) break;
        c = c / 2 + (c & 1u);
    }
    t->nlev = L;
    if (total > SIZE_MAX / 32) return -1;
    t->h = (uint8_t *)malloc(total * 32);
    if (!t->h) return -1;
    memcpy(t->h, leaves, n * 32);
    for (size_t l = 1; l < L; l++) {
        const uint8_t *src = t->h + 32 * t->off[l - 1];
        uint8_t *dst = t->h + 32 * t->off[l];
        size_t pc = t->cnt[l - 1];
        for (size_t i = 0; i < t->cnt[l]; i++) {
            const uint8_t *a = src + 64 * i;
            tree_node(a, 2 * i + 1 < pc ? a + 32 : a, dst + 32 * i); /* odd level: the last node is paired with itself */
        }
    }
    memcpy(t->root, t->h + 32 * t->off[L - 1], 32);
    return 0;
}

size_t mr_tree_proof(const mr_tree *t, size_t index, uint8_t *sib) {
    size_t k = 0, i = index;
    for (size_t l = 0; l + 1 < t->nlev; l++) {
        if (i & 1u) memcpy(sib + 32 * k++, t->h + 32 * (t->off[l] + i - 1), 32);
        else if (i + 1 < t->cnt[l]) memcpy(sib + 32 * k++, t->h + 32 * (t->off[l] + i + 1), 32);
        i >>= 1;
    }
    return k;
}

int mr_tree_verify(const uint8_t leaf[32], uint64_t index, uint64_t count, const uint8_t *sib, size_t nsib, const uint8_t root[32]) {
    uint8_t cur[32], nx[32];
    size_t k = 0;
    if (count == 0 || index >= count) return 0;
    memcpy(cur, leaf, 32);
    while (count > 1) {
        if ((index & 1u) || index + 1 < count) {
            if (k >= nsib || memcmp(sib + 32 * k, cur, 32) == 0) return 0;
            if (index & 1u) tree_node(sib + 32 * k, cur, nx);
            else tree_node(cur, sib + 32 * k, nx);
            k++;
        } else {
            tree_node(cur, cur, nx);
        }
        memcpy(cur, nx, 32);
        index >>= 1;
        count = count / 2 + (count & 1u);
    }
    return k == nsib && memcmp(cur, root, 32) == 0;
}

static void shape_csv(mr_buf *b, const mr_tensor *t) {
    b->len = 0;
    if (b->p) b->p[0] = 0;
    for (uint32_t i = 0; i < t->ndim; i++) mr_buf_printf(b, i ? ",%llu" : "%llu", (unsigned long long)t->shape[i]);
}

static const char TREE_CONFIG[] = "mr-config-v1"; /* hashed with its terminating NUL */

MR_NOINLINE void mr_config_leaf(const char *name, size_t name_len, const uint8_t digest[32], uint8_t out[32]) {
    static const uint8_t z = 0;
    mr_sha256 c;
    mr_sha256_init(&c);
    mr_sha256_update(&c, TREE_CONFIG, sizeof TREE_CONFIG);
    mr_sha256_update(&c, name, name_len);
    mr_sha256_update(&c, &z, 1);
    mr_sha256_update(&c, digest, 32);
    mr_sha256_final(&c, out);
}

int mr_model_tree(mr_shard *const *sh, size_t n, mr_tree *t) { return mr_bundle_tree(sh, n, NULL, 0, t); }

int mr_bundle_tree(mr_shard *const *sh, size_t n, const mr_config *cfg, size_t ncfg, mr_tree *t) {
    size_t total = 0, k = 0;
    for (size_t i = 0; i < n; i++) total += sh[i]->n;
    uint8_t *lv = (uint8_t *)malloc((total + ncfg ? total + ncfg : 1) * 32);
    mr_buf csv = {0};
    if (!lv) return -1;
    for (size_t i = 0; i < ncfg; i++) mr_config_leaf(cfg[i].name, strlen(cfg[i].name), cfg[i].sha, lv + 32 * (total + i));
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < sh[i]->n; j++, k++) {
            const mr_tensor *tt = &sh[i]->t[j];
            const char *dn = mr_dtype_name(tt->dtype);
            shape_csv(&csv, tt);
            mr_tree_leaf(sh[i]->name, strlen(sh[i]->name), tt->name, tt->name_len, dn, strlen(dn), csv.len ? csv.p : "", csv.len,
                         tt->sha, lv + 32 * k);
        }
    }
    int rc = csv.oom ? -1 : mr_tree_build(t, lv, total + ncfg);
    mr_buf_free(&csv);
    free(lv);
    return rc;
}

void mr_merkle_leaves_json(mr_buf *b, mr_shard *const *sh, size_t n, const mr_tree *t) {
    char hx[65];
    size_t k = 0;
    mr_buf_printf(b, ",\"merkle_leaves\":[");
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < sh[i]->n && k < t->n; j++, k++) {
            mr_buf_printf(b, k ? ",{\"shard\":" : "{\"shard\":");
            buf_json_str(b, sh[i]->name, strlen(sh[i]->name));
            mr_buf_printf(b, ",\"tensor\":");
            buf_json_str(b, sh[i]->t[j].name, sh[i]->t[j].name_len);
            mr_hex32(t->h + 32 * k, hx);
            mr_buf_printf(b, ",\"leaf\":\"%s\"}", hx);
        }
    }
    mr_buf_printf(b, "]");
}

static void finding(mr_buf *b, int *first, int sev, const mr_shard *s, const mr_tensor *t, const char *what, uint64_t count) {
    mr_buf_printf(b, *first ? "{\"severity\":\"%s\",\"shard\":" : ",{\"severity\":\"%s\",\"shard\":", sev == 2 ? "FAIL" : "WARN");
    *first = 0;
    buf_json_str(b, s->name, strlen(s->name));
    mr_buf_printf(b, ",\"tensor\":");
    buf_json_str(b, t->name, t->name_len);
    mr_buf_printf(b, ",\"what\":\"%s\",\"count\":%llu}", what, (unsigned long long)count);
}

void mr_findings_json(mr_buf *b, const mr_shard *s, int *first, int *worst) {
    for (size_t i = 0; i < s->n; i++) {
        const mr_tensor *t = &s->t[i];
        const mr_stats *st = &t->st;
        if (!st->is_float) continue;
        if (st->nan) { finding(b, first, 2, s, t, "nan", st->nan); *worst = 2; }
        if (st->inf) { finding(b, first, 2, s, t, "inf", st->inf); *worst = 2; }
        if (st->subnormal) { finding(b, first, 1, s, t, "subnormal", st->subnormal); if (*worst < 1) *worst = 1; }
        if (st->zero_run_max >= MR_ZERO_RUN_WARN) { finding(b, first, 1, s, t, "zero_run", st->zero_run_max); if (*worst < 1) *worst = 1; }
    }
}

/* ======================================================================== index.json cross-check */
typedef struct { const char *name; size_t nlen; const char *shard; size_t slen; } wm_ent;

static int cmp_wm(const void *a, const void *b) {
    const wm_ent *x = (const wm_ent *)a, *y = (const wm_ent *)b;
    size_t l = x->nlen < y->nlen ? x->nlen : y->nlen;
    int c = memcmp(x->name, y->name, l);
    return c ? c : (x->nlen > y->nlen) - (x->nlen < y->nlen);
}

int mr_index_check(const char *index_path, mr_shard *const *sh, size_t ns, mr_buf *b) {
    /* a FIFO, device or directory in place of the index must fail, not block in open() or read() */
    int fd = open(index_path, O_RDONLY | O_NONBLOCK);
    struct stat st;
    if (fd < 0) return -1;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) { close(fd); return -1; }
    FILE *f = fdopen(fd, "rb");
    if (!f) { close(fd); return -1; }
    size_t cap = 1 << 20, len = 0;
    char *buf = (char *)malloc(cap);
    while (buf) {
        size_t r = fread(buf + len, 1, cap - len, f);
        len += r;
        if (len < cap) break;
        if (cap > (64u << 20)) { free(buf); buf = NULL; break; }
        cap *= 2;
        char *nb = (char *)realloc(buf, cap);
        if (!nb) { free(buf); buf = NULL; }
        else buf = nb;
    }
    fclose(f);
    if (!buf) return -1;
    jparser P;
    if (j_parse(&P, buf, len) || P.n[0].t != J_OBJ) { free(buf); j_free(&P); return -1; }
    free(buf);
    const jnode *wm = NULL, *meta = NULL;
    for (size_t k = P.n[0].child; k; k = P.n[k].next) {
        if (j_keyeq(&P.n[k], "weight_map")) wm = &P.n[P.n[k].child];
        else if (j_keyeq(&P.n[k], "metadata")) meta = &P.n[P.n[k].child];
    }
    if (!wm || wm->t != J_OBJ) { j_free(&P); return -1; }
    wm_ent *ent = (wm_ent *)malloc((wm->count ? wm->count : 1) * sizeof(wm_ent));
    if (!ent) { j_free(&P); return -1; }
    size_t ne = 0;
    for (size_t k = wm->child; k; k = P.n[k].next) {
        const jnode *v = &P.n[P.n[k].child];
        if (v->t != J_STR) { free(ent); j_free(&P); return -1; }
        ent[ne].name = P.n[k].s; ent[ne].nlen = P.n[k].slen; ent[ne].shard = v->s; ent[ne].slen = v->slen;
        ne++;
    }
    qsort(ent, ne, sizeof(wm_ent), cmp_wm);
    int has_total = 0;
    uint64_t total_idx = 0;
    if (meta && meta->t == J_OBJ)
        for (size_t k = meta->child; k; k = P.n[k].next)
            if (j_keyeq(&P.n[k], "total_size") && P.n[P.n[k].child].isuint) { has_total = 1; total_idx = P.n[P.n[k].child].u; }
    uint64_t tensors = 0, tbytes = 0, wrong = 0, missing_in_index = 0;
    for (size_t i = 0; i < ns; i++) {
        if (sh[i]->err) continue;
        for (size_t j = 0; j < sh[i]->n; j++) {
            const mr_tensor *t = &sh[i]->t[j];
            tensors++;
            tbytes += t->end - t->begin;
            wm_ent key = {t->name, t->name_len, NULL, 0};
            wm_ent *hit = (wm_ent *)bsearch(&key, ent, ne, sizeof(wm_ent), cmp_wm);
            if (!hit) missing_in_index++;
            else if (hit->slen != strlen(sh[i]->name) || memcmp(hit->shard, sh[i]->name, hit->slen) != 0) wrong++;
        }
    }
    int ok = (missing_in_index == 0 && wrong == 0 && tensors == ne);
    int total_ok = has_total && total_idx == tbytes;
    mr_buf_printf(b, "{\"present\":true,\"weight_map_entries\":%zu,\"tensors_in_shards\":%llu,\"tensors_missing_in_index\":%llu,\"tensors_in_wrong_shard\":%llu,",
                  ne, (unsigned long long)tensors, (unsigned long long)missing_in_index, (unsigned long long)wrong);
    mr_buf_printf(b, "\"total_size_index\":");
    if (has_total) mr_buf_printf(b, "%llu", (unsigned long long)total_idx); else mr_buf_printf(b, "null");
    mr_buf_printf(b, ",\"total_size_tensors\":%llu,\"total_size_match\":%s,\"ok\":%s}", (unsigned long long)tbytes, total_ok ? "true" : "false", ok ? "true" : "false");
    free(ent);
    j_free(&P);
    return ok ? 0 : 1;
}

/* ======================================================================== receipt diff */
typedef struct {
    jparser P;
    char *buf;            /* the receipt text; number tokens of the parser point into it */
} rdoc;

typedef struct {
    const char *s;
    size_t n;
    size_t node;          /* node index of the shard object / tensor object */
    const char *sh;       /* tensors: file name of the shard that holds it */
    size_t shn;
} nent;

static int cmp_nent(const void *a, const void *b) {
    const nent *x = (const nent *)a, *y = (const nent *)b;
    size_t l = x->n < y->n ? x->n : y->n;
    int c = l ? memcmp(x->s, y->s, l) : 0;
    return c ? c : (x->n > y->n) - (x->n < y->n);
}

static int slurp(const char *path, char **out, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t cap = 1u << 20, n = 0;
    char *buf = (char *)malloc(cap);
    while (buf) {
        size_t r = fread(buf + n, 1, cap - n, f);
        n += r;
        if (n < cap) break;
        if (cap > (256u << 20)) { free(buf); buf = NULL; break; }
        cap *= 2;
        char *nb = (char *)realloc(buf, cap);
        if (!nb) { free(buf); buf = NULL; } else buf = nb;
    }
    int bad = ferror(f);
    fclose(f);
    if (!buf || bad) { free(buf); return -1; }
    *out = buf;
    *len = n;
    return 0;
}

static void rdoc_free(rdoc *d) {
    j_free(&d->P);
    free(d->buf);
    memset(d, 0, sizeof *d);
}

/* value node index of `key` in the object node `obj` (0 = the root is a valid object index), 0 when absent */
static size_t jget(const jparser *P, size_t obj, const char *key) {
    if (P->n[obj].t != J_OBJ) return 0;
    for (size_t k = P->n[obj].child; k; k = P->n[k].next)
        if (j_keyeq(&P->n[k], key)) return P->n[k].child;
    return 0;
}

static int jv_eq(const jparser *Pa, size_t a, const jparser *Pb, size_t b) {
    if (!a || !b) return a == b;
    const jnode *x = &Pa->n[a], *y = &Pb->n[b];
    if (x->t != y->t) return 0;
    switch (x->t) {
    case J_NULL: return 1;
    case J_BOOL: return x->u == y->u;
    case J_NUM:
    case J_STR: return x->slen == y->slen && (x->slen == 0 || memcmp(x->s, y->s, x->slen) == 0);
    case J_ARR: {
        if (x->count != y->count) return 0;
        size_t i = x->child, j = y->child;
        while (i && j) {
            if (!jv_eq(Pa, i, Pb, j)) return 0;
            i = Pa->n[i].next;
            j = Pb->n[j].next;
        }
        return 1;
    }
    default: {
        if (x->count != y->count) return 0;
        for (size_t k = x->child; k; k = Pa->n[k].next) {
            size_t m = 0;
            for (size_t q = y->child; q; q = Pb->n[q].next)
                if (Pb->n[q].slen == Pa->n[k].slen && (Pa->n[k].slen == 0 || memcmp(Pb->n[q].s, Pa->n[k].s, Pa->n[k].slen) == 0)) { m = Pb->n[q].child; break; }
            if (!jv_eq(Pa, Pa->n[k].child, Pb, m)) return 0;
        }
        return 1;
    }
    }
}

static void jv_out(mr_buf *b, const jparser *P, size_t v) {
    if (!v) { mr_buf_printf(b, "null"); return; }
    const jnode *x = &P->n[v];
    switch (x->t) {
    case J_NULL: mr_buf_printf(b, "null"); break;
    case J_BOOL: mr_buf_printf(b, x->u ? "true" : "false"); break;
    case J_NUM: mr_buf_printf(b, "%.*s", (int)x->slen, x->s); break;
    case J_STR: buf_json_str(b, x->s, x->slen); break;
    case J_ARR:
        mr_buf_printf(b, "[");
        for (size_t k = x->child; k; k = P->n[k].next) {
            jv_out(b, P, k);
            if (P->n[k].next) mr_buf_printf(b, ",");
        }
        mr_buf_printf(b, "]");
        break;
    default:
        mr_buf_printf(b, "{");
        for (size_t k = x->child; k; k = P->n[k].next) {
            buf_json_str(b, P->n[k].s, P->n[k].slen);
            mr_buf_printf(b, ":");
            jv_out(b, P, P->n[k].child);
            if (P->n[k].next) mr_buf_printf(b, ",");
        }
        mr_buf_printf(b, "}");
        break;
    }
}

/* {"field":..,"a":..,"b":..}; *first is 1 before the first item of the list */
static void field_diff(mr_buf *b, int *first, const char *field, const jparser *Pa, size_t a, const jparser *Pb, size_t bn) {
    mr_buf_printf(b, "%s{\"field\":\"%s\",\"a\":", *first ? "" : ",", field);
    *first = 0;
    jv_out(b, Pa, a);
    mr_buf_printf(b, ",\"b\":");
    jv_out(b, Pb, bn);
    mr_buf_printf(b, "}");
}

typedef struct { mr_buf b; size_t count, shown; } dlist;

/* 1 when the next item of the list is written (cap not reached), else 0; the count always grows */
static int dlist_next(dlist *l, size_t max_items) {
    l->count++;
    if (max_items && l->shown >= max_items) return 0;
    if (l->shown++) mr_buf_printf(&l->b, ",");
    return 1;
}

/* dlist_next for the metadata list: remembers that the cap hid an item */
static int meta_slot(dlist *l, size_t max_items, int *truncated) {
    if (dlist_next(l, max_items)) return 1;
    *truncated = 1;
    return 0;
}

typedef struct {
    int ok;
    int salted;
    size_t salt_id, class_id, status, model, version;
    size_t n_shards, n_tensors;
    int tensor_level;
    nent *shards, *tensors;
    size_t ns, nt;
} rinfo;

static void rinfo_free(rinfo *r) {
    free(r->shards);
    free(r->tensors);
    memset(r, 0, sizeof *r);
}

/* validate a parsed receipt and index its shards and tensors (sorted by name); 0 ok, -1 not a receipt */
static int rinfo_load(rdoc *d, rinfo *r) {
    const jparser *P = &d->P;
    memset(r, 0, sizeof *r);
    if (P->n[0].t != J_OBJ) return -1;
    size_t ver = jget(P, 0, "modelreceipt"), shards = jget(P, 0, "shards");
    if (!ver || P->n[ver].t != J_STR || !shards || P->n[shards].t != J_ARR) return -1;
    r->version = ver;
    r->model = jget(P, 0, "model_receipt_sha256");
    r->status = jget(P, 0, "status");
    size_t sv = jget(P, 0, "salted");
    r->salted = sv && P->n[sv].t == J_BOOL && P->n[sv].u;
    r->salt_id = jget(P, 0, "salt_sha256");
    r->class_id = jget(P, 0, "determinism_class");
    r->ns = P->n[shards].count;
    r->shards = (nent *)calloc(r->ns ? r->ns : 1, sizeof(nent));
    size_t nt_total = 0;
    for (size_t k = P->n[shards].child; k; k = P->n[k].next) {
        size_t tl = jget(P, k, "tensors");
        if (tl && P->n[tl].t == J_ARR) nt_total += P->n[tl].count;
    }
    r->tensors = (nent *)calloc(nt_total ? nt_total : 1, sizeof(nent));
    if (!r->shards || !r->tensors) { rinfo_free(r); return -1; }
    r->tensor_level = 1;
    size_t si = 0, ti = 0;
    for (size_t k = P->n[shards].child; k; k = P->n[k].next) {
        size_t fn = jget(P, k, "file");
        if (P->n[k].t != J_OBJ || !fn || P->n[fn].t != J_STR) { rinfo_free(r); return -1; }
        r->shards[si].s = P->n[fn].s; r->shards[si].n = P->n[fn].slen; r->shards[si].node = k;
        si++;
        size_t tl = jget(P, k, "tensors");
        size_t tc = jget(P, k, "tensor_count");
        if (!tl || P->n[tl].t != J_ARR) {
            if (tc && P->n[tc].isuint && P->n[tc].u > 0) r->tensor_level = 0;
            if (jget(P, k, "error")) r->tensor_level = 0;
            continue;
        }
        r->n_tensors += P->n[tl].count;
        for (size_t t = P->n[tl].child; t; t = P->n[t].next) {
            size_t nm = jget(P, t, "name");
            if (P->n[t].t != J_OBJ || !nm || P->n[nm].t != J_STR) { rinfo_free(r); return -1; }
            r->tensors[ti].s = P->n[nm].s; r->tensors[ti].n = P->n[nm].slen; r->tensors[ti].node = t;
            r->tensors[ti].sh = P->n[fn].s; r->tensors[ti].shn = P->n[fn].slen;
            ti++;
        }
    }
    r->n_shards = si;
    r->nt = ti;
    qsort(r->shards, r->ns, sizeof(nent), cmp_nent);
    qsort(r->tensors, r->nt, sizeof(nent), cmp_nent);
    r->ok = 1;
    return 0;
}

static void receipt_summary_json(mr_buf *b, const rdoc *d, const rinfo *r) {
    const jparser *P = &d->P;
    mr_buf_printf(b, "{\"modelreceipt\":");
    jv_out(b, P, r->version);
    mr_buf_printf(b, ",\"status\":");
    jv_out(b, P, r->status);
    mr_buf_printf(b, ",\"model_receipt_sha256\":");
    jv_out(b, P, r->model);
    mr_buf_printf(b, ",\"salted\":%s,\"determinism_class\":", r->salted ? "true" : "false");
    if (r->class_id) jv_out(b, P, r->class_id); else mr_buf_printf(b, "\"UNSPECIFIED\"");
    mr_buf_printf(b, ",\"shards\":%zu,\"tensors\":%zu,\"tensor_level\":%s}", r->n_shards, r->n_tensors, r->tensor_level ? "true" : "false");
}

static int is_scale_or_bias(const nent *e) {
    static const char sc[] = ".scales", bi[] = ".biases";
    if (e->n >= sizeof sc - 1 && memcmp(e->s + e->n - (sizeof sc - 1), sc, sizeof sc - 1) == 0) return 1;
    return e->n >= sizeof bi - 1 && memcmp(e->s + e->n - (sizeof bi - 1), bi, sizeof bi - 1) == 0;
}

static void diff_error(mr_buf *b, const char *msg) {
    mr_buf_printf(b, "{\"modelreceipt_diff\":\"%s\",\"error\":\"%s\"}\n", MR_DIFF_VERSION, msg);
}

/* ---- the Merkle view of a receipt: its tensor leaves rebuilt from the tensor list (or read from "merkle_leaves") ---- */
typedef struct {
    const char *sh, *nm; /* shard file, tensor name */
    size_t shn, nmn;
    size_t node;         /* tensor object, 0 when the leaf comes from "merkle_leaves" */
    uint8_t leaf[32];
    size_t idx;          /* canonical leaf index */
} lent;

typedef struct {
    int ok;
    const char *why;
    int from_leaves;
    lent *e;             /* sorted by (name, shard) */
    size_t n;
    mr_tree tree;
    int has_pub, pub_match, has_cnt, cnt_match;
    uint8_t pub[32];
    const uint8_t *root; /* proofs are checked against this root: the published one when present */
} mside;

static void mside_free(mside *m) {
    free(m->e);
    mr_tree_free(&m->tree);
    memset(m, 0, sizeof *m);
}

static int has_nul(const char *s, size_t n) { return n && memchr(s, 0, n) != NULL; }

static int bytes_cmp(const char *a, size_t an, const char *b, size_t bn) {
    size_t l = an < bn ? an : bn;
    int c = l ? memcmp(a, b, l) : 0;
    return c ? c : (an > bn) - (an < bn);
}

static int cmp_lent_name(const void *a, const void *b) {
    const lent *x = (const lent *)a, *y = (const lent *)b;
    int c = bytes_cmp(x->nm, x->nmn, y->nm, y->nmn);
    return c ? c : bytes_cmp(x->sh, x->shn, y->sh, y->shn);
}

static int cmp_lent_canon(const void *a, const void *b) {
    const lent *x = *(const lent *const *)a, *y = *(const lent *const *)b;
    int c = bytes_cmp(x->sh, x->shn, y->sh, y->shn);
    return c ? c : bytes_cmp(x->nm, x->nmn, y->nm, y->nmn);
}

/* leaf of a tensor object of a receipt or a proof (dtype, shape and a hash field); 0 ok, -1 malformed */
static int json_leaf(const jparser *P, size_t node, const char *hash_key, const char *sh, size_t shn, const char *nm, size_t nmn,
                     mr_buf *csv, uint8_t out[32]) {
    size_t dt = jget(P, node, "dtype"), sp = jget(P, node, "shape"), hs = jget(P, node, hash_key);
    uint8_t dig[32];
    if (!dt || P->n[dt].t != J_STR || !sp || P->n[sp].t != J_ARR || !hs || P->n[hs].t != J_STR) return -1;
    if (P->n[sp].count > MR_MAX_DIMS || mr_unhex32(P->n[hs].s, P->n[hs].slen, dig) != 0) return -1;
    if (has_nul(sh, shn) || has_nul(nm, nmn) || has_nul(P->n[dt].s, P->n[dt].slen)) return -1;
    csv->len = 0;
    if (csv->p) csv->p[0] = 0;
    for (size_t k = P->n[sp].child; k; k = P->n[k].next) {
        if (P->n[k].t != J_NUM || !P->n[k].isuint) return -1;
        mr_buf_printf(csv, csv->len ? ",%llu" : "%llu", (unsigned long long)P->n[k].u);
    }
    if (csv->oom) return -1;
    mr_tree_leaf(sh, shn, nm, nmn, P->n[dt].s, P->n[dt].slen, csv->len ? csv->p : "", csv->len, dig, out);
    return 0;
}

static int mside_fail(mside *m, const char *why) {
    m->ok = 0;
    m->why = why;
    return -1;
}

static int mside_load(const rdoc *d, const rinfo *r, mside *m) {
    const jparser *P = &d->P;
    size_t shards = jget(P, 0, "shards"), leaves = jget(P, 0, "merkle_leaves");
    memset(m, 0, sizeof *m);
    for (size_t k = P->n[shards].child; k; k = P->n[k].next)
        if (jget(P, k, "error")) return mside_fail(m, "a shard of the receipt failed");
    if (r->tensor_level) {
        mr_buf csv = {0};
        m->n = r->nt;
        m->e = (lent *)calloc(m->n ? m->n : 1, sizeof(lent));
        if (!m->e) return mside_fail(m, "out of memory");
        for (size_t k = 0; k < m->n; k++) {
            lent *e = &m->e[k];
            e->sh = r->tensors[k].sh; e->shn = r->tensors[k].shn;
            e->nm = r->tensors[k].s; e->nmn = r->tensors[k].n;
            e->node = r->tensors[k].node;
            if (json_leaf(P, e->node, "sha256", e->sh, e->shn, e->nm, e->nmn, &csv, e->leaf) != 0) {
                mr_buf_free(&csv);
                return mside_fail(m, "a tensor entry has no valid dtype, shape or sha256");
            }
        }
        mr_buf_free(&csv);
    } else if (leaves && P->n[leaves].t == J_ARR) {
        m->from_leaves = 1;
        m->n = P->n[leaves].count;
        m->e = (lent *)calloc(m->n ? m->n : 1, sizeof(lent));
        if (!m->e) return mside_fail(m, "out of memory");
        size_t k = 0;
        for (size_t q = P->n[leaves].child; q; q = P->n[q].next, k++) {
            size_t s = jget(P, q, "shard"), t = jget(P, q, "tensor"), l = jget(P, q, "leaf");
            if (P->n[q].t != J_OBJ || !s || !t || !l || P->n[s].t != J_STR || P->n[t].t != J_STR || P->n[l].t != J_STR ||
                mr_unhex32(P->n[l].s, P->n[l].slen, m->e[k].leaf) != 0)
                return mside_fail(m, "malformed merkle_leaves");
            m->e[k].sh = P->n[s].s; m->e[k].shn = P->n[s].slen;
            m->e[k].nm = P->n[t].s; m->e[k].nmn = P->n[t].slen;
        }
    } else {
        return mside_fail(m, "the receipt has no tensor list and no merkle_leaves");
    }
    qsort(m->e, m->n, sizeof(lent), cmp_lent_name);
    lent **ord = (lent **)malloc((m->n ? m->n : 1) * sizeof(lent *));
    uint8_t *lv = (uint8_t *)malloc((m->n ? m->n : 1) * 32);
    if (!ord || !lv) { free(ord); free(lv); return mside_fail(m, "out of memory"); }
    for (size_t k = 0; k < m->n; k++) ord[k] = &m->e[k];
    qsort(ord, m->n, sizeof(lent *), cmp_lent_canon);
    int dup = 0;
    for (size_t k = 0; k < m->n; k++) {
        ord[k]->idx = k;
        memcpy(lv + 32 * k, ord[k]->leaf, 32);
        if (k && cmp_lent_canon(&ord[k - 1], &ord[k]) == 0) dup = 1;
    }
    int rc = dup ? 0 : mr_tree_build(&m->tree, lv, m->n);
    free(ord);
    free(lv);
    if (dup) return mside_fail(m, "the same tensor is listed twice in one shard");
    if (rc != 0) return mside_fail(m, "out of memory");
    size_t pr = jget(P, 0, "merkle_root_sha256"), pc = jget(P, 0, "merkle_leaf_count");
    if (pr && P->n[pr].t == J_STR && mr_unhex32(P->n[pr].s, P->n[pr].slen, m->pub) == 0) {
        m->has_pub = 1;
        m->pub_match = memcmp(m->pub, m->tree.root, 32) == 0;
    }
    if (pc && P->n[pc].t == J_NUM && P->n[pc].isuint) {
        m->has_cnt = 1;
        m->cnt_match = P->n[pc].u == (uint64_t)m->n;
    }
    m->root = m->has_pub ? m->pub : m->tree.root;
    m->ok = 1;
    return 0;
}

/* leaf, index, count, siblings and root of a proof document; returns 1 when the path verifies */
MR_NOINLINE static int proof_tail(mr_buf *b, const lent *e, const mr_tree *t, const uint8_t *root, const uint8_t *sib, size_t ns) {
    char hx[65];
    mr_hex32(e->leaf, hx);
    mr_buf_printf(b, ",\"leaf_sha256\":\"%s\",\"leaf_index\":%zu,\"leaf_count\":%zu,\"siblings\":[", hx, e->idx, t->n);
    for (size_t k = 0; k < ns; k++) {
        mr_hex32(sib + 32 * k, hx);
        mr_buf_printf(b, k ? ",\"%s\"" : "\"%s\"", hx);
    }
    mr_hex32(root, hx);
    mr_buf_printf(b, "],\"merkle_root_sha256\":\"%s\"}", hx);
    return mr_tree_verify(e->leaf, e->idx, t->n, sib, ns, root);
}

/* the inclusion proof of one leaf as a document `modelreceipt verify-proof` reads; returns 1 when it verifies */
static int proof_json(mr_buf *b, const rdoc *d, const mside *m, const lent *e) {
    const jparser *P = &d->P;
    uint8_t sib[64 * 32];
    size_t ns = mr_tree_proof(&m->tree, e->idx, sib);
    mr_buf_printf(b, "{\"modelreceipt_proof\":\"%s\",\"merkle_scheme\":\"%s\",\"shard\":", MR_PROOF_VERSION, MR_MERKLE_SCHEME);
    buf_json_str(b, e->sh, e->shn);
    mr_buf_printf(b, ",\"tensor\":");
    buf_json_str(b, e->nm, e->nmn);
    if (e->node) {
        mr_buf_printf(b, ",\"dtype\":");
        jv_out(b, P, jget(P, e->node, "dtype"));
        mr_buf_printf(b, ",\"shape\":");
        jv_out(b, P, jget(P, e->node, "shape"));
        mr_buf_printf(b, ",\"tensor_sha256\":");
        jv_out(b, P, jget(P, e->node, "sha256"));
    }
    return proof_tail(b, e, &m->tree, m->root, sib, ns);
}

static void mside_json(mr_buf *b, const mside *m) {
    char hx[65];
    mr_hex32(m->tree.root, hx);
    mr_buf_printf(b, "{\"leaves_from\":\"%s\",\"leaf_count\":%zu,\"root_rebuilt\":\"%s\",\"published_root\":",
                  m->from_leaves ? "merkle_leaves" : "tensors", m->n, hx);
    if (m->has_pub) {
        mr_hex32(m->pub, hx);
        mr_buf_printf(b, "\"%s\",\"published_root_matches\":%s", hx, m->pub_match ? "true" : "false");
    } else {
        mr_buf_printf(b, "null,\"published_root_matches\":null");
    }
    mr_buf_printf(b, ",\"published_leaf_count_matches\":%s}", m->has_cnt ? (m->cnt_match ? "true" : "false") : "null");
}

static void side_ref(mr_buf *b, const lent *e) {
    char hx[65];
    if (!e) { mr_buf_printf(b, "null"); return; }
    mr_hex32(e->leaf, hx);
    mr_buf_printf(b, "{\"shard\":");
    buf_json_str(b, e->sh, e->shn);
    mr_buf_printf(b, ",\"leaf_index\":%zu,\"leaf\":\"%s\"}", e->idx, hx);
}

/* Merkle part of a diff: writes the "merkle" object into mo and the tampered tensors into tl */
static void diff_merkle(mr_buf *mo, dlist *tl, size_t max_items, int *truncated, size_t *nver, size_t *nfail, const rdoc *da,
                        const rinfo *ra, const rdoc *db, const rinfo *rb, int comparable) {
    mside ma, mb;
    const jparser *Pa = &da->P, *Pb = &db->P;
    *nver = *nfail = 0;
    memset(&ma, 0, sizeof ma);
    memset(&mb, 0, sizeof mb);
    if (!comparable) {
        mr_buf_printf(mo, "{\"available\":false,\"reason\":\"receipts use different salts\"}");
        return;
    }
    mside_load(da, ra, &ma);
    mside_load(db, rb, &mb);
    if (!ma.ok || !mb.ok) {
        mr_buf_printf(mo, "{\"available\":false,\"reason\":\"%s: %s\"}", ma.ok ? "receipt B" : "receipt A", ma.ok ? mb.why : ma.why);
        mside_free(&ma);
        mside_free(&mb);
        return;
    }
    mr_buf_printf(mo, "{\"available\":true,\"scheme\":\"%s\",\"a\":", MR_MERKLE_SCHEME);
    mside_json(mo, &ma);
    mr_buf_printf(mo, ",\"b\":");
    mside_json(mo, &mb);
    mr_buf_printf(mo, ",\"roots_equal\":%s}", memcmp(ma.tree.root, mb.tree.root, 32) == 0 ? "true" : "false");
    size_t i = 0, j = 0;
    while (i < ma.n || j < mb.n) {
        int c = i >= ma.n ? 1 : j >= mb.n ? -1 : bytes_cmp(ma.e[i].nm, ma.e[i].nmn, mb.e[j].nm, mb.e[j].nmn);
        const lent *ea = c <= 0 ? &ma.e[i] : NULL, *eb = c >= 0 ? &mb.e[j] : NULL;
        if (c <= 0) i++;
        if (c >= 0) j++;
        if (ea && eb && memcmp(ea->leaf, eb->leaf, 32) == 0) continue;
        mr_buf pa = {0}, pb = {0};
        int va = ea ? proof_json(&pa, da, &ma, ea) : 1, vb = eb ? proof_json(&pb, db, &mb, eb) : 1;
        int ok = va && vb && !pa.oom && !pb.oom;
        *nver += (size_t)((ea && va) + (eb && vb));
        *nfail += (size_t)((ea && !va) + (eb && !vb));
        if (dlist_next(tl, max_items)) {
            const lent *e = ea ? ea : eb;
            mr_buf_printf(&tl->b, "{\"name\":");
            buf_json_str(&tl->b, e->nm, e->nmn);
            mr_buf_printf(&tl->b, ",\"change\":[");
            if (!ea) mr_buf_printf(&tl->b, "\"added\"");
            else if (!eb) mr_buf_printf(&tl->b, "\"removed\"");
            else {
                int n = 0;
                if (bytes_cmp(ea->sh, ea->shn, eb->sh, eb->shn) != 0) mr_buf_printf(&tl->b, n++ ? ",\"moved\"" : "\"moved\"");
                if (ea->node && eb->node) {
                    if (!jv_eq(Pa, jget(Pa, ea->node, "dtype"), Pb, jget(Pb, eb->node, "dtype"))) mr_buf_printf(&tl->b, n++ ? ",\"dtype\"" : "\"dtype\"");
                    if (!jv_eq(Pa, jget(Pa, ea->node, "shape"), Pb, jget(Pb, eb->node, "shape"))) mr_buf_printf(&tl->b, n++ ? ",\"shape\"" : "\"shape\"");
                    if (!jv_eq(Pa, jget(Pa, ea->node, "sha256"), Pb, jget(Pb, eb->node, "sha256"))) mr_buf_printf(&tl->b, n++ ? ",\"content\"" : "\"content\"");
                }
                if (!n) mr_buf_printf(&tl->b, "\"leaf\"");
            }
            mr_buf_printf(&tl->b, "],\"a\":");
            side_ref(&tl->b, ea);
            mr_buf_printf(&tl->b, ",\"b\":");
            side_ref(&tl->b, eb);
            mr_buf_printf(&tl->b, ",\"merkle_proof\":{\"a\":%s,\"b\":%s},\"verify_merkle_proof\":%s}", (ea && pa.p) ? pa.p : "null", (eb && pb.p) ? pb.p : "null",
                          ok ? "true" : "false");
        } else {
            *truncated = 1;
        }
        mr_buf_free(&pa);
        mr_buf_free(&pb);
    }
    mside_free(&ma);
    mside_free(&mb);
}

/* ---- companion files (--include-configs): the config leaves and the bundle tree of a receipt ---- */
typedef struct {
    int present, listed, ok; /* config_files present / every entry valid, sorted, unique / bundle tree built */
    const char *why;
    lent *e;                 /* sorted by name; sh unused; node = the config_files entry; idx = index in the bundle tree */
    size_t n;
    mr_tree tree;
    int has_pub, pub_match;
    uint8_t pub[32];
    const uint8_t *root;
} cside;

static void cside_free(cside *c) {
    free(c->e);
    mr_tree_free(&c->tree);
    memset(c, 0, sizeof *c);
}

static int cside_fail(cside *c, const char *why) {
    c->why = why;
    return -1;
}

/* m is the tensor view of the same receipt: the bundle tree is its tensor leaves followed by the config leaves */
static int cside_load(const rdoc *d, const mside *m, cside *c) {
    const jparser *P = &d->P;
    size_t cf = jget(P, 0, "config_files"), uf = jget(P, 0, "unsupported_files"), k = 0;
    memset(c, 0, sizeof *c);
    if (!cf) { c->listed = 1; return cside_fail(c, "the receipt has no config_files"); }
    c->present = 1;
    if (P->n[cf].t != J_ARR) return cside_fail(c, "config_files is not a list");
    c->e = (lent *)calloc(P->n[cf].count ? P->n[cf].count : 1, sizeof(lent));
    if (!c->e) return cside_fail(c, "out of memory");
    for (size_t q = P->n[cf].child; q; q = P->n[q].next, k++) {
        size_t nm = jget(P, q, "name"), hs = jget(P, q, "sha256"), by = jget(P, q, "bytes");
        uint8_t dig[32];
        if (P->n[q].t != J_OBJ || jget(P, q, "error")) return cside_fail(c, "a config file of the receipt failed");
        if (!nm || P->n[nm].t != J_STR || !P->n[nm].slen || has_nul(P->n[nm].s, P->n[nm].slen) || !hs || P->n[hs].t != J_STR ||
            mr_unhex32(P->n[hs].s, P->n[hs].slen, dig) != 0 || !by || P->n[by].t != J_NUM || !P->n[by].isuint)
            return cside_fail(c, "a config_files entry has no valid name, bytes or sha256");
        c->e[k].nm = P->n[nm].s;
        c->e[k].nmn = P->n[nm].slen;
        c->e[k].node = q;
        mr_config_leaf(c->e[k].nm, c->e[k].nmn, dig, c->e[k].leaf);
    }
    c->n = k;
    qsort(c->e, c->n, sizeof(lent), cmp_lent_name);
    for (k = 1; k < c->n; k++)
        if (bytes_cmp(c->e[k - 1].nm, c->e[k - 1].nmn, c->e[k].nm, c->e[k].nmn) == 0) { c->n = 0; return cside_fail(c, "the same config file is listed twice"); }
    c->listed = 1;
    if (uf && (P->n[uf].t != J_ARR || P->n[uf].count)) return cside_fail(c, "the receipt lists unsupported weight files");
    if (!m->ok) return cside_fail(c, m->why);
    uint8_t *lv = (uint8_t *)malloc((m->n + c->n ? m->n + c->n : 1) * 32);
    if (!lv) return cside_fail(c, "out of memory");
    for (k = 0; k < m->n; k++) memcpy(lv + 32 * m->e[k].idx, m->e[k].leaf, 32);
    for (k = 0; k < c->n; k++) {
        c->e[k].idx = m->n + k;
        memcpy(lv + 32 * (m->n + k), c->e[k].leaf, 32);
    }
    int rc = mr_tree_build(&c->tree, lv, m->n + c->n);
    free(lv);
    if (rc) return cside_fail(c, "out of memory");
    size_t pr = jget(P, 0, "bundle_merkle_root_sha256");
    if (pr && P->n[pr].t == J_STR && mr_unhex32(P->n[pr].s, P->n[pr].slen, c->pub) == 0) {
        c->has_pub = 1;
        c->pub_match = memcmp(c->pub, c->tree.root, 32) == 0;
    }
    c->root = c->has_pub ? c->pub : c->tree.root;
    c->ok = 1;
    return 0;
}

/* inclusion proof of one companion file in the bundle tree */
static int cproof_json(mr_buf *b, const rdoc *d, const cside *c, const lent *e) {
    const jparser *P = &d->P;
    uint8_t sib[64 * 32];
    size_t ns = mr_tree_proof(&c->tree, e->idx, sib);
    mr_buf_printf(b, "{\"modelreceipt_proof\":\"%s\",\"merkle_scheme\":\"%s+%s\",\"config\":", MR_PROOF_VERSION_CONFIG, MR_MERKLE_SCHEME, MR_CONFIG_SCHEME);
    buf_json_str(b, e->nm, e->nmn);
    mr_buf_printf(b, ",\"bytes\":");
    jv_out(b, P, jget(P, e->node, "bytes"));
    mr_buf_printf(b, ",\"config_sha256\":");
    jv_out(b, P, jget(P, e->node, "sha256"));
    return proof_tail(b, e, &c->tree, c->root, sib, ns);
}

static void cside_json(mr_buf *b, const cside *c) {
    char hx[65];
    mr_buf_printf(b, "{\"config_files\":%s,\"config_count\":%zu,\"bundle_tree\":%s,\"reason\":", c->present ? "true" : "false", c->n,
                  c->ok ? "true" : "false");
    if (c->ok) mr_buf_printf(b, "null"); else buf_json_str(b, c->why, strlen(c->why));
    mr_hex32(c->tree.root, hx);
    if (c->ok) mr_buf_printf(b, ",\"root_rebuilt\":\"%s\",\"leaf_count\":%zu", hx, c->tree.n);
    mr_buf_printf(b, ",\"published_root_matches\":%s}", c->has_pub ? (c->pub_match ? "true" : "false") : "null");
}

static void cside_ref(mr_buf *b, const jparser *P, const lent *e, const cside *c) {
    char hx[65];
    if (!e) { mr_buf_printf(b, "null"); return; }
    mr_buf_printf(b, "{\"bytes\":");
    jv_out(b, P, jget(P, e->node, "bytes"));
    mr_buf_printf(b, ",\"sha256\":");
    jv_out(b, P, jget(P, e->node, "sha256"));
    mr_hex32(e->leaf, hx);
    if (c->ok) mr_buf_printf(b, ",\"leaf_index\":%zu", e->idx);
    mr_buf_printf(b, ",\"leaf\":\"%s\"}", hx);
}

/* companion-file part of a diff: "bundle" object into bo, the changed files with their bundle proofs into tl.
 * cnt: added, removed, changed, proofs verified, proofs failed */
static void diff_configs(mr_buf *bo, dlist *tl, size_t max_items, int *truncated, size_t cnt[5], const rdoc *da, const rinfo *ra,
                         const rdoc *db, const rinfo *rb, int comparable) {
    mside ma, mb;
    cside ca, cb;
    const jparser *Pa = &da->P, *Pb = &db->P;
    mside_load(da, ra, &ma);
    mside_load(db, rb, &mb);
    cside_load(da, &ma, &ca);
    cside_load(db, &mb, &cb);
    mr_buf_printf(bo, "{\"scheme\":\"%s+%s\",\"a\":", MR_MERKLE_SCHEME, MR_CONFIG_SCHEME);
    cside_json(bo, &ca);
    mr_buf_printf(bo, ",\"b\":");
    cside_json(bo, &cb);
    mr_buf_printf(bo, ",\"roots_equal\":%s}", ca.ok && cb.ok ? (memcmp(ca.tree.root, cb.tree.root, 32) == 0 ? "true" : "false") : "null");
    if (!ca.listed || !cb.listed) {   /* a malformed list: compared as JSON only */
        if (!jv_eq(Pa, jget(Pa, 0, "config_files"), Pb, jget(Pb, 0, "config_files"))) cnt[2]++;
        ca.n = cb.n = 0;
    }
    size_t i = 0, j = 0;
    while (i < ca.n || j < cb.n) {
        int c = i >= ca.n ? 1 : j >= cb.n ? -1 : bytes_cmp(ca.e[i].nm, ca.e[i].nmn, cb.e[j].nm, cb.e[j].nmn);
        const lent *ea = c <= 0 ? &ca.e[i] : NULL, *eb = c >= 0 ? &cb.e[j] : NULL;
        int sz = 0, ct = 0;
        if (c <= 0) i++;
        if (c >= 0) j++;
        if (ea && eb) {
            sz = !jv_eq(Pa, jget(Pa, ea->node, "bytes"), Pb, jget(Pb, eb->node, "bytes"));
            ct = comparable && memcmp(ea->leaf, eb->leaf, 32) != 0;
            if (!sz && !ct) continue;
            cnt[2]++;
        } else {
            cnt[ea ? 1 : 0]++;
        }
        mr_buf pa = {0}, pb = {0};
        int va = ea ? ca.ok && cproof_json(&pa, da, &ca, ea) : 1, vb = eb ? cb.ok && cproof_json(&pb, db, &cb, eb) : 1;
        int ok = va && vb && !pa.oom && !pb.oom;
        cnt[3] += (size_t)((ea && va) + (eb && vb));
        cnt[4] += (size_t)((ea && !va) + (eb && !vb));
        if (dlist_next(tl, max_items)) {
            const lent *e = ea ? ea : eb;
            mr_buf_printf(&tl->b, "{\"name\":");
            buf_json_str(&tl->b, e->nm, e->nmn);
            mr_buf_printf(&tl->b, ",\"change\":[%s%s%s%s],\"a\":", !ea ? "\"added\"" : "", !eb ? "\"removed\"" : "", sz ? "\"bytes\"" : "",
                          ct ? (sz ? ",\"content\"" : "\"content\"") : "");
            cside_ref(&tl->b, Pa, ea, &ca);
            mr_buf_printf(&tl->b, ",\"b\":");
            cside_ref(&tl->b, Pb, eb, &cb);
            mr_buf_printf(&tl->b, ",\"merkle_proof\":{\"a\":%s,\"b\":%s},\"verify_merkle_proof\":%s}", pa.p ? pa.p : "null", pb.p ? pb.p : "null",
                          ok ? "true" : "false");
        } else {
            *truncated = 1;
        }
        mr_buf_free(&pa);
        mr_buf_free(&pb);
    }
    cside_free(&ca);
    cside_free(&cb);
    mside_free(&ma);
    mside_free(&mb);
}

int mr_diff_files(const char *path_a, const char *path_b, size_t max_items, mr_buf *b) {
    rdoc da, db;
    rinfo ra, rb;
    memset(&da, 0, sizeof da);
    memset(&db, 0, sizeof db);
    memset(&ra, 0, sizeof ra);
    memset(&rb, 0, sizeof rb);
    size_t la = 0, lb = 0;
    if (slurp(path_a, &da.buf, &la) != 0) { diff_error(b, "cannot read receipt A"); return 2; }
    if (slurp(path_b, &db.buf, &lb) != 0) { diff_error(b, "cannot read receipt B"); rdoc_free(&da); return 2; }
    if (j_parse(&da.P, da.buf, la) != 0) { diff_error(b, "receipt A is not valid JSON"); rdoc_free(&da); rdoc_free(&db); return 2; }
    if (rinfo_load(&da, &ra) != 0) { diff_error(b, "receipt A is not a ModelReceipt document"); rinfo_free(&ra); rdoc_free(&da); rdoc_free(&db); return 2; }
    if (j_parse(&db.P, db.buf, lb) != 0) { diff_error(b, "receipt B is not valid JSON"); rinfo_free(&ra); rdoc_free(&da); rdoc_free(&db); return 2; }
    if (rinfo_load(&db, &rb) != 0) { diff_error(b, "receipt B is not a ModelReceipt document"); rinfo_free(&ra); rinfo_free(&rb); rdoc_free(&da); rdoc_free(&db); return 2; }
    const jparser *Pa = &da.P, *Pb = &db.P;

    int comparable = (ra.salted == rb.salted) && (!ra.salted || jv_eq(Pa, ra.salt_id, Pb, rb.salt_id));
    int tensor_level = ra.tensor_level && rb.tensor_level;
    dlist meta = {{0}, 0, 0}, sadd = {{0}, 0, 0}, srem = {{0}, 0, 0}, sch = {{0}, 0, 0};
    dlist tadd = {{0}, 0, 0}, trem = {{0}, 0, 0}, tch = {{0}, 0, 0}, thl = {{0}, 0, 0};
    size_t moved = 0;
    int truncated = 0;

    /* top-level declarations and verdicts; an absent field of a version 1.0 receipt means "unsalted" / "UNSPECIFIED" */
    {
        int f;
        const char *ca = "UNSPECIFIED", *cb = "UNSPECIFIED";
        size_t cla = 11, clb = 11;
        if (ra.class_id && Pa->n[ra.class_id].t == J_STR) { ca = Pa->n[ra.class_id].s; cla = Pa->n[ra.class_id].slen; }
        if (rb.class_id && Pb->n[rb.class_id].t == J_STR) { cb = Pb->n[rb.class_id].s; clb = Pb->n[rb.class_id].slen; }
        if (ra.salted != rb.salted && meta_slot(&meta, max_items, &truncated))
            mr_buf_printf(&meta.b, "{\"field\":\"salted\",\"a\":%s,\"b\":%s}", ra.salted ? "true" : "false", rb.salted ? "true" : "false");
        if (!jv_eq(Pa, ra.salt_id, Pb, rb.salt_id) && meta_slot(&meta, max_items, &truncated)) {
            f = 1;
            field_diff(&meta.b, &f, "salt_sha256", Pa, ra.salt_id, Pb, rb.salt_id);
        }
        if ((cla != clb || memcmp(ca, cb, cla) != 0) && meta_slot(&meta, max_items, &truncated)) {
            mr_buf_printf(&meta.b, "{\"field\":\"determinism_class\",\"a\":");
            buf_json_str(&meta.b, ca, cla);
            mr_buf_printf(&meta.b, ",\"b\":");
            buf_json_str(&meta.b, cb, clb);
            mr_buf_printf(&meta.b, "}");
        }
        if (!jv_eq(Pa, ra.status, Pb, rb.status) && meta_slot(&meta, max_items, &truncated)) {
            f = 1;
            field_diff(&meta.b, &f, "status", Pa, ra.status, Pb, rb.status);
        }
        if (comparable && !jv_eq(Pa, ra.model, Pb, rb.model) && meta_slot(&meta, max_items, &truncated)) {
            f = 1;
            field_diff(&meta.b, &f, "model_receipt_sha256", Pa, ra.model, Pb, rb.model);
        }
        /* published tensor Merkle roots (--merkle): compared only when both receipts carry one */
        size_t mra = jget(Pa, 0, "merkle_root_sha256"), mrb = jget(Pb, 0, "merkle_root_sha256");
        if (comparable && mra && mrb && !jv_eq(Pa, mra, Pb, mrb) && meta_slot(&meta, max_items, &truncated)) {
            f = 1;
            field_diff(&meta.b, &f, "merkle_root_sha256", Pa, mra, Pb, mrb);
        }
        mra = jget(Pa, 0, "bundle_merkle_root_sha256");
        mrb = jget(Pb, 0, "bundle_merkle_root_sha256");
        if (comparable && mra && mrb && !jv_eq(Pa, mra, Pb, mrb) && meta_slot(&meta, max_items, &truncated)) {
            f = 1;
            field_diff(&meta.b, &f, "bundle_merkle_root_sha256", Pa, mra, Pb, mrb);
        }
    }

    /* shards by file name */
    {
        size_t i = 0, j = 0;
        while (i < ra.ns || j < rb.ns) {
            int c = i >= ra.ns ? 1 : j >= rb.ns ? -1 : cmp_nent(&ra.shards[i], &rb.shards[j]);
            if (c < 0) {
                if (dlist_next(&srem, max_items)) buf_json_str(&srem.b, ra.shards[i].s, ra.shards[i].n); else truncated = 1;
                i++;
            } else if (c > 0) {
                if (dlist_next(&sadd, max_items)) buf_json_str(&sadd.b, rb.shards[j].s, rb.shards[j].n); else truncated = 1;
                j++;
            } else {
                static const char *const keys[] = {"bytes", "header_bytes", "file_sha256", "header_sha256", "merkle_root", "tensor_count"};
                mr_buf fb = {0};
                int first = 1, any = 0;
                for (size_t k = 0; k < sizeof keys / sizeof keys[0]; k++) {
                    if (k >= 2 && k <= 4 && !comparable) continue;
                    size_t va = jget(Pa, ra.shards[i].node, keys[k]), vb = jget(Pb, rb.shards[j].node, keys[k]);
                    if (!jv_eq(Pa, va, Pb, vb)) { field_diff(&fb, &first, keys[k], Pa, va, Pb, vb); any = 1; }
                }
                if (any) {
                    if (dlist_next(&sch, max_items)) {
                        mr_buf_printf(&sch.b, "{\"file\":");
                        buf_json_str(&sch.b, ra.shards[i].s, ra.shards[i].n);
                        mr_buf_printf(&sch.b, ",\"fields\":[%s]}", fb.len ? fb.p : "");
                    } else truncated = 1;
                }
                mr_buf_free(&fb);
                i++;
                j++;
            }
        }
    }

    /* tensors by name (all shards together, so a tensor that moves between shards is one change, not two) */
    if (tensor_level) {
        size_t i = 0, j = 0;
        while (i < ra.nt || j < rb.nt) {
            int c = i >= ra.nt ? 1 : j >= rb.nt ? -1 : cmp_nent(&ra.tensors[i], &rb.tensors[j]);
            if (c != 0) {
                const jparser *P = c < 0 ? Pa : Pb;
                const nent *e = c < 0 ? &ra.tensors[i] : &rb.tensors[j];
                dlist *l = c < 0 ? &trem : &tadd;
                if (dlist_next(l, max_items)) {
                    mr_buf_printf(&l->b, "{\"name\":");
                    buf_json_str(&l->b, e->s, e->n);
                    mr_buf_printf(&l->b, ",\"shard\":");
                    buf_json_str(&l->b, e->sh, e->shn);
                    mr_buf_printf(&l->b, ",\"dtype\":");
                    jv_out(&l->b, P, jget(P, e->node, "dtype"));
                    mr_buf_printf(&l->b, "}");
                } else truncated = 1;
                if (c < 0) i++; else j++;
                continue;
            }
            {
                const nent *ea = &ra.tensors[i], *eb = &rb.tensors[j];
                static const char *const keys[] = {"dtype", "shape", "begin", "end", "sha256"};
                mr_buf fb = {0}, hb = {0};
                int first = 1, hfirst = 1, any = 0, hany = 0;
                if (ea->shn != eb->shn || memcmp(ea->sh, eb->sh, ea->shn) != 0) {
                    mr_buf_printf(&fb, "{\"field\":\"shard\",\"a\":");
                    buf_json_str(&fb, ea->sh, ea->shn);
                    mr_buf_printf(&fb, ",\"b\":");
                    buf_json_str(&fb, eb->sh, eb->shn);
                    mr_buf_printf(&fb, "}");
                    first = 0;
                    any = 1;
                    moved++;
                }
                for (size_t k = 0; k < sizeof keys / sizeof keys[0]; k++) {
                    if (k == 4 && !comparable) continue;
                    size_t va = jget(Pa, ea->node, keys[k]), vb = jget(Pb, eb->node, keys[k]);
                    if (!jv_eq(Pa, va, Pb, vb)) { field_diff(&fb, &first, keys[k], Pa, va, Pb, vb); any = 1; }
                }
                size_t sa = jget(Pa, ea->node, "stats"), sb = jget(Pb, eb->node, "stats");
                if (sa && sb && Pa->n[sa].t == J_OBJ && Pb->n[sb].t == J_OBJ) {
                    for (size_t k = Pa->n[sa].child; k; k = Pa->n[k].next) {
                        size_t other = 0;
                        for (size_t q = Pb->n[sb].child; q; q = Pb->n[q].next)
                            if (Pb->n[q].slen == Pa->n[k].slen && !memcmp(Pb->n[q].s, Pa->n[k].s, Pa->n[k].slen)) { other = Pb->n[q].child; break; }
                        if (!jv_eq(Pa, Pa->n[k].child, Pb, other)) {
                            char key[48];
                            snprintf(key, sizeof key, "%.*s", (int)(Pa->n[k].slen < 47 ? Pa->n[k].slen : 47), Pa->n[k].s);
                            field_diff(&hb, &hfirst, key, Pa, Pa->n[k].child, Pb, other);
                            hany = 1;
                        }
                    }
                    for (size_t q = Pb->n[sb].child; q; q = Pb->n[q].next) {
                        int seen = 0;
                        for (size_t k = Pa->n[sa].child; k; k = Pa->n[k].next)
                            if (Pb->n[q].slen == Pa->n[k].slen && !memcmp(Pb->n[q].s, Pa->n[k].s, Pb->n[q].slen)) { seen = 1; break; }
                        if (!seen) {
                            char key[48];
                            snprintf(key, sizeof key, "%.*s", (int)(Pb->n[q].slen < 47 ? Pb->n[q].slen : 47), Pb->n[q].s);
                            field_diff(&hb, &hfirst, key, Pa, 0, Pb, Pb->n[q].child);
                            hany = 1;
                        }
                    }
                } else if (!jv_eq(Pa, sa, Pb, sb)) {
                    field_diff(&hb, &hfirst, "stats", Pa, sa, Pb, sb);
                    hany = 1;
                }
                if (any) {
                    if (dlist_next(&tch, max_items)) {
                        mr_buf_printf(&tch.b, "{\"name\":");
                        buf_json_str(&tch.b, ea->s, ea->n);
                        mr_buf_printf(&tch.b, ",\"fields\":[%s]}", fb.len ? fb.p : "");
                    } else truncated = 1;
                }
                if (hany) {
                    if (dlist_next(&thl, max_items)) {
                        mr_buf_printf(&thl.b, "{\"name\":");
                        buf_json_str(&thl.b, ea->s, ea->n);
                        mr_buf_printf(&thl.b, ",\"scale_or_bias\":%s,\"fields\":[%s]}", is_scale_or_bias(ea) ? "true" : "false", hb.len ? hb.p : "");
                    } else truncated = 1;
                }
                mr_buf_free(&fb);
                mr_buf_free(&hb);
            }
            i++;
            j++;
        }
    }

    /* the Merkle view: tampered tensors with their inclusion proofs */
    dlist ttl = {{0}, 0, 0};
    mr_buf mo = {0};
    size_t nver = 0, nfail = 0;
    diff_merkle(&mo, &ttl, max_items, &truncated, &nver, &nfail, &da, &ra, &db, &rb, comparable);
    /* companion files (--include-configs): only when a receipt carries them, so older diffs stay byte-identical */
    int cfg_mode = jget(Pa, 0, "config_files") || jget(Pb, 0, "config_files");
    dlist ctl = {{0}, 0, 0};
    mr_buf co = {0};
    size_t cc[5] = {0, 0, 0, 0, 0};
    if (cfg_mode) diff_configs(&co, &ctl, max_items, &truncated, cc, &da, &ra, &db, &rb, comparable);

    size_t total = meta.count + sadd.count + srem.count + sch.count + tadd.count + trem.count + tch.count + thl.count + cc[0] + cc[1] + cc[2];
    int identical = comparable && total == 0;
    mr_buf_printf(b, "{\"modelreceipt_diff\":\"%s\",\"identical\":%s,\"comparable\":%s,\"a\":", cfg_mode ? MR_DIFF_VERSION_CONFIGS : MR_DIFF_VERSION,
                  identical ? "true" : "false", comparable ? "true" : "false");
    receipt_summary_json(b, &da, &ra);
    mr_buf_printf(b, ",\"b\":");
    receipt_summary_json(b, &db, &rb);
    mr_buf_printf(b, ",\"summary\":{\"metadata_changed\":%zu,\"shards_added\":%zu,\"shards_removed\":%zu,\"shards_changed\":%zu,"
                     "\"tensors_added\":%zu,\"tensors_removed\":%zu,\"tensors_changed\":%zu,\"tensors_moved\":%zu,\"health_changed\":%zu,"
                     "\"tampered_tensors\":%zu,\"merkle_proofs_verified\":%zu,\"merkle_proofs_failed\":%zu,"
                     "\"hash_comparison\":\"%s\",\"tensor_level\":%s",
                  meta.count, sadd.count, srem.count, sch.count, tadd.count, trem.count, tch.count, moved, thl.count,
                  ttl.count, nver, nfail, comparable ? "compared" : "skipped: receipts use different salts", tensor_level ? "true" : "false");
    if (cfg_mode)
        mr_buf_printf(b, ",\"configs_added\":%zu,\"configs_removed\":%zu,\"configs_changed\":%zu,\"tampered_configs\":%zu,"
                         "\"config_proofs_verified\":%zu,\"config_proofs_failed\":%zu", cc[0], cc[1], cc[2], ctl.count, cc[3], cc[4]);
    mr_buf_printf(b, "}");
    mr_buf_printf(b, ",\"metadata_changes\":[%s],\"shards_added\":[%s],\"shards_removed\":[%s],\"shards_changed\":[%s]",
                  meta.b.len ? meta.b.p : "", sadd.b.len ? sadd.b.p : "", srem.b.len ? srem.b.p : "", sch.b.len ? sch.b.p : "");
    mr_buf_printf(b, ",\"tensors_added\":[%s],\"tensors_removed\":[%s],\"tensors_changed\":[%s],\"health_changed\":[%s]",
                  tadd.b.len ? tadd.b.p : "", trem.b.len ? trem.b.p : "", tch.b.len ? tch.b.p : "", thl.b.len ? thl.b.p : "");
    mr_buf_printf(b, ",\"merkle\":%s,\"tampered_tensors\":[%s]", mo.len ? mo.p : "null", ttl.b.len ? ttl.b.p : "");
    if (cfg_mode) mr_buf_printf(b, ",\"bundle\":%s,\"tampered_configs\":[%s]", co.len ? co.p : "null", ctl.b.len ? ctl.b.p : "");
    mr_buf_printf(b, ",\"truncated\":%s}\n", truncated ? "true" : "false");
    if (mo.oom || ttl.b.oom || co.oom || ctl.b.oom) b->oom = 1;
    mr_buf_free(&co); mr_buf_free(&ctl.b);
    mr_buf_free(&meta.b); mr_buf_free(&sadd.b); mr_buf_free(&srem.b); mr_buf_free(&sch.b);
    mr_buf_free(&tadd.b); mr_buf_free(&trem.b); mr_buf_free(&tch.b); mr_buf_free(&thl.b);
    mr_buf_free(&mo); mr_buf_free(&ttl.b);
    rinfo_free(&ra); rinfo_free(&rb);
    rdoc_free(&da); rdoc_free(&db);
    if (b->oom) return 2;
    return identical ? 0 : 3;
}

/* ======================================================================== Merkle inclusion proofs */
static int proof_error(mr_buf *b, const char *what, const char *msg, int rc) {
    mr_buf_printf(b, "{\"%s\":\"%s\",\"error\":", what, MR_PROOF_VERSION);
    buf_json_str(b, msg, strlen(msg));
    mr_buf_printf(b, "}\n");
    return rc;
}

static int load_doc(const char *path, rdoc *d) {
    size_t len = 0;
    memset(d, 0, sizeof *d);
    if (slurp(path, &d->buf, &len) != 0) return -1;
    if (j_parse(&d->P, d->buf, len) != 0 || d->P.n[0].t != J_OBJ) return -2;
    return 0;
}

/* proof of the companion file `name` when the receipt lists it: returns 1 and sets *rc, else 0 (the name is then a tensor name) */
static int cfg_proof(mr_buf *b, const rdoc *d, const mside *m, const char *name, int *rc) {
    static const char W[] = "modelreceipt_proof";
    cside c;
    const lent *hit = NULL;
    cside_load(d, m, &c);
    for (size_t k = 0; k < c.n && c.listed; k++)
        if (bytes_cmp(c.e[k].nm, c.e[k].nmn, name, strlen(name)) == 0) hit = &c.e[k];
    if (hit) {
        if (!c.ok) *rc = proof_error(b, W, c.why, 2);
        else if (c.has_pub && !c.pub_match) *rc = proof_error(b, W, "the receipt's bundle_merkle_root_sha256 does not match its tensors and config files", 3);
        else {
            *rc = cproof_json(b, d, &c, hit) ? 0 : 3;
            mr_buf_printf(b, "\n");
        }
    }
    cside_free(&c);
    return hit != NULL;
}

int mr_proof_file(const char *receipt_path, const char *tensor, const char *shard, mr_buf *b) {
    static const char W[] = "modelreceipt_proof";
    rdoc d;
    rinfo r;
    mside m;
    int rc = load_doc(receipt_path, &d);
    if (rc != 0) {
        rdoc_free(&d);
        return proof_error(b, W, rc == -1 ? "cannot read the receipt" : "the receipt is not valid JSON", 2);
    }
    if (rinfo_load(&d, &r) != 0) {
        rdoc_free(&d);
        return proof_error(b, W, "not a ModelReceipt document", 2);
    }
    mside_load(&d, &r, &m);
    if (!m.ok) {
        rc = proof_error(b, W, m.why, 2);
    } else if (!strncmp(tensor, "config:", 7) && cfg_proof(b, &d, &m, tensor + 7, &rc)) {
        /* done: a companion file of the receipt */
    } else {
        const lent *hit = NULL;
        size_t hits = 0, tl = strlen(tensor), sl = shard ? strlen(shard) : 0;
        for (size_t k = 0; k < m.n; k++)
            if (bytes_cmp(m.e[k].nm, m.e[k].nmn, tensor, tl) == 0 && (!shard || bytes_cmp(m.e[k].sh, m.e[k].shn, shard, sl) == 0)) {
                hit = &m.e[k];
                hits++;
            }
        if (!hits) rc = proof_error(b, W, "tensor not found in the receipt", 2);
        else if (hits > 1) rc = proof_error(b, W, "the tensor name is in more than one shard: add --shard", 2);
        else if (m.has_pub && !m.pub_match) rc = proof_error(b, W, "the receipt's merkle_root_sha256 does not match its tensors", 3);
        else {
            rc = proof_json(b, &d, &m, hit) ? 0 : 3;
            mr_buf_printf(b, "\n");
        }
    }
    mside_free(&m);
    rinfo_free(&r);
    rdoc_free(&d);
    return rc;
}

static int verify_out(mr_buf *b, const jparser *P, int valid, const char *reason, size_t sh, size_t tn, size_t cf, uint64_t idx,
                      uint64_t cnt, const uint8_t *root) {
    char hx[65];
    mr_buf_printf(b, "{\"modelreceipt_verify_proof\":\"%s\",\"valid\":%s,\"reason\":", cf ? MR_PROOF_VERSION_CONFIG : MR_PROOF_VERSION,
                  valid ? "true" : "false");
    buf_json_str(b, reason, strlen(reason));
    mr_buf_printf(b, ",\"shard\":");
    jv_out(b, P, sh);
    mr_buf_printf(b, ",\"tensor\":");
    jv_out(b, P, tn);
    if (cf) {
        mr_buf_printf(b, ",\"config\":");
        jv_out(b, P, cf);
    }
    mr_buf_printf(b, ",\"leaf_index\":%llu,\"leaf_count\":%llu,\"merkle_root_sha256\":", (unsigned long long)idx, (unsigned long long)cnt);
    if (root) {
        mr_hex32(root, hx);
        mr_buf_printf(b, "\"%s\"}\n", hx);
    } else {
        mr_buf_printf(b, "null}\n");
    }
    return valid ? 0 : 3;
}

int mr_verify_proof_file(const char *proof_path, const char *root_hex, long long leaf_count, mr_buf *b) {
    static const char W[] = "modelreceipt_verify_proof";
    rdoc d;
    int rc = load_doc(proof_path, &d);
    if (rc != 0) {
        rdoc_free(&d);
        return proof_error(b, W, rc == -1 ? "cannot read the proof" : "the proof is not valid JSON", 2);
    }
    const jparser *P = &d.P;
    size_t li = jget(P, 0, "leaf_index"), lc = jget(P, 0, "leaf_count"), sb = jget(P, 0, "siblings");
    size_t rt = jget(P, 0, "merkle_root_sha256"), lf = jget(P, 0, "leaf_sha256");
    size_t sh = jget(P, 0, "shard"), tn = jget(P, 0, "tensor"), th = jget(P, 0, "tensor_sha256");
    size_t cf = jget(P, 0, "config"), cs = jget(P, 0, "config_sha256");
    uint8_t leaf[32], given[32], root[32], other[32], cdig[32], sib[64 * 32];
    const char *bad = NULL;
    size_t ns = 0;
    if (!li || !lc || P->n[li].t != J_NUM || !P->n[li].isuint || P->n[lc].t != J_NUM || !P->n[lc].isuint) bad = "leaf_index and leaf_count must be integers";
    else if (!sb || P->n[sb].t != J_ARR || P->n[sb].count > 64) bad = "siblings must be a list of at most 64 hashes";
    else {
        for (size_t k = P->n[sb].child; k && !bad; k = P->n[k].next, ns++)
            if (P->n[k].t != J_STR || mr_unhex32(P->n[k].s, P->n[k].slen, sib + 32 * ns) != 0) bad = "a sibling is not a SHA-256 hex string";
    }
    if (!bad && lf && (P->n[lf].t != J_STR || mr_unhex32(P->n[lf].s, P->n[lf].slen, given) != 0)) bad = "leaf_sha256 is not a SHA-256 hex string";
    if (!bad && rt && (P->n[rt].t != J_STR || mr_unhex32(P->n[rt].s, P->n[rt].slen, other) != 0)) bad = "merkle_root_sha256 is not a SHA-256 hex string";
    if (!bad && root_hex && mr_unhex32(root_hex, strlen(root_hex), root) != 0) bad = "--root is not a SHA-256 hex string";
    if (!bad && !root_hex && !rt) bad = "no root: the proof has no merkle_root_sha256 and --root is not given";
    int fields = sh && tn && th;
    if (!bad && fields) {
        mr_buf csv = {0};
        if (P->n[sh].t != J_STR || P->n[tn].t != J_STR ||
            json_leaf(P, 0, "tensor_sha256", P->n[sh].s, P->n[sh].slen, P->n[tn].s, P->n[tn].slen, &csv, leaf) != 0)
            bad = "shard, tensor, dtype, shape or tensor_sha256 is malformed";
        mr_buf_free(&csv);
    }
    if (!bad && (cf || cs)) {   /* a companion file: leaf = SHA256("mr-config-v1" 00 name 00 config_sha256) */
        if (fields || sh || tn || th) bad = "a proof is for a tensor or for a config file, not both";
        else if (!cf || !cs || P->n[cf].t != J_STR || !P->n[cf].slen || has_nul(P->n[cf].s, P->n[cf].slen) || P->n[cs].t != J_STR ||
                 mr_unhex32(P->n[cs].s, P->n[cs].slen, cdig) != 0)
            bad = "config or config_sha256 is malformed";
        else {
            mr_config_leaf(P->n[cf].s, P->n[cf].slen, cdig, leaf);
            fields = 2;
        }
    }
    if (!bad && !fields && !lf) bad = "no leaf: give leaf_sha256 or shard, tensor, dtype, shape and tensor_sha256";
    if (bad) {
        rc = proof_error(b, W, bad, 2);
        rdoc_free(&d);
        return rc;
    }
    if (!fields) memcpy(leaf, given, 32);
    if (!root_hex) memcpy(root, other, 32);
    uint64_t idx = P->n[li].u, cnt = P->n[lc].u;
    const char *why = "the leaf hashes up to the root";
    int valid = 1;
    if (fields && lf && memcmp(leaf, given, 32) != 0) { valid = 0; why = fields == 2 ? "leaf_sha256 does not match the config fields" : "leaf_sha256 does not match the tensor fields"; }
    else if (root_hex && rt && memcmp(root, other, 32) != 0) { valid = 0; why = "the proof is for another root"; }
    else if (leaf_count >= 0 && (uint64_t)leaf_count != cnt) { valid = 0; why = "leaf_count differs from the trusted leaf count"; }
    else if (!mr_tree_verify(leaf, idx, cnt, sib, ns, root)) { valid = 0; why = "the path does not lead to the root"; }
    rc = verify_out(b, P, valid, why, sh, tn, cf, idx, cnt, root);
    rdoc_free(&d);
    return rc;
}

/* ======================================================================== --float-audit: gate_proj <-> down_proj */
static const mr_tensor *fa_find(mr_shard *const *sh, size_t n, const char *name, size_t len, size_t *shard) {
    mr_tensor key;
    memset(&key, 0, sizeof key);
    key.name = (char *)name;
    key.name_len = len;
    for (size_t i = 0; i < n; i++) {
        if (sh[i]->err || !sh[i]->n) continue;
        const mr_tensor *hit = (const mr_tensor *)bsearch(&key, sh[i]->t, sh[i]->n, sizeof(mr_tensor), cmp_tensor_name);
        if (hit) { *shard = i; return hit; }
    }
    return NULL;
}

static int fa_ends(const char *s, size_t n, const char *suf) {
    size_t l = strlen(suf);
    return n > l && memcmp(s + n - l, suf, l) == 0;
}

int mr_fa_pair(mr_shard *const *sh, size_t n) {
    static const char GATE[] = "gate_proj", DOWN[] = "down_proj"; /* same length: the partner name has the same length */
    static const char *const SUF[] = {".weight", ".scales", ".biases"};
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; !sh[i]->err && j < sh[i]->n; j++) {
            mr_tensor *t = &sh[i]->t[j];
            mr_fa_tensor *f = t->fa;
            if (!f || !f->cols) continue;
            size_t stem = t->name_len, hits = 0, at = 0;
            for (size_t k = 0; k < sizeof SUF / sizeof SUF[0]; k++)
                if (fa_ends(t->name, t->name_len, SUF[k])) stem = t->name_len - strlen(SUF[k]);
            for (size_t k = 0; k + sizeof GATE - 1 <= stem; k++)
                if (!memcmp(t->name + k, GATE, sizeof GATE - 1)) { hits++; at = k; }
            if (!hits) continue; /* not a gate projection: pair_status not_applicable */
            f->pair = MR_FA_PAIR_NONE;
            if (hits != 1) continue; /* ambiguous name: no pairing on a guess */
            char *pn = (char *)malloc(t->name_len + 1);
            if (!pn) return MR_E_ALLOC;
            memcpy(pn, t->name, t->name_len + 1);
            memcpy(pn + at, DOWN, sizeof DOWN - 1);
            size_t ps = 0;
            const mr_tensor *p = fa_find(sh, n, pn, t->name_len, &ps);
            free(pn);
            if (!p) continue;
            if (p->dtype != MR_BF16 && p->dtype != MR_F16) { f->pair = MR_FA_PAIR_QUANT; continue; }
            if (p->ndim != 2 || p->shape[0] != f->cols || p->shape[1] != f->rows) { f->pair = MR_FA_PAIR_SHAPE; continue; }
            f->pair = MR_FA_PAIR_OK;
            f->partner_len = p->shape[0];
            if (!f->nhits) continue;
            /* the partner columns of the listed rows: strided reads from a read-only map of the partner shard */
            const mr_shard *s = sh[ps];
            int fd = open(s->path, O_RDONLY);
            struct stat st;
            if (fd < 0) return MR_E_IO;
            if (fstat(fd, &st) != 0 || (uint64_t)st.st_size != s->file_size || !s->file_size) { close(fd); return MR_E_IO; }
            void *m = mmap(NULL, (size_t)s->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (m == MAP_FAILED) return MR_E_IO;
            const uint8_t *base = (const uint8_t *)m + 8 + s->header_len + p->begin;
            for (uint32_t h = 0; h < f->nhits; h++)
                f->partner_high[h] = mr_fa_column_high(p->dtype == MR_F16, base, p->shape[0], p->shape[1], f->hits[h].row);
            munmap(m, (size_t)s->file_size);
        }
    return 0;
}

/* the float audit is its own file (no floating-point instruction, checked on float_audit.o) and part of this translation unit,
 * so the two-file build line of version 1.2 keeps building the whole tool */
#include "float_audit.c"
#include "quant_audit.c"
