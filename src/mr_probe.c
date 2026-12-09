/* ModelReceipt 1.3 hardware probe, see mr_probe.h for the vector, the paths and the output. SPDX-License-Identifier: Apache-2.0
 * Included once at the end of modelreceipt_main.c (one translation unit with the CLI). */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "modelreceipt.h"
#include "mr_probe.h"

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/sysctl.h>
#define MR_PROBE_APPLE 1
#else
#define MR_PROBE_APPLE 0
#endif

#if !defined(MR_PORTABLE) && defined(__aarch64__)
#include <arm_neon.h>
#define MR_PROBE_NEON 1
#else
#define MR_PROBE_NEON 0
#endif

extern char **environ;

/* ---------------------------------------------------------------- softfloat reference (integers only) */

uint16_t mr_softfloat_bf16_mul(uint16_t a, uint16_t b) {
    unsigned sign = (unsigned)((a ^ b) & 0x8000u);
    unsigned ea = (a >> 7) & 0xFFu, eb = (b >> 7) & 0xFFu;
    unsigned ma = a & 0x7Fu, mb = b & 0x7Fu;
    if (ea == 0xFFu && ma) return (uint16_t)(0x7FC0u | (a & 0x8000u));
    if (eb == 0xFFu && mb) return (uint16_t)(0x7FC0u | (b & 0x8000u));
    int a_zero = ea == 0 && ma == 0, b_zero = eb == 0 && mb == 0;
    if (ea == 0xFFu || eb == 0xFFu) {
        if (a_zero || b_zero) return 0x7FC0u; /* inf x 0: default NaN */
        return (uint16_t)(sign | 0x7F80u);
    }
    if (a_zero || b_zero) return (uint16_t)sign;
    /* value = m * 2^E with integer significands; a subnormal has exponent field 1 and no hidden bit */
    if (ea) ma |= 0x80u; else ea = 1;
    if (eb) mb |= 0x80u; else eb = 1;
    uint32_t m = (uint32_t)ma * (uint32_t)mb; /* < 2^16, never 0 here */
    int E = (int)ea + (int)eb - 254 - 14;
    int p = 0;
    while ((m >> (p + 1)) != 0) p++;
    /* weight of the last kept bit: 8 significant bits when normal, 2^-133 at the bottom of the subnormal range */
    int L = p + E - 7;
    if (L < -133) L = -133;
    int shift = L - E;
    uint32_t q;
    if (shift <= 0) {
        q = m << (unsigned)(-shift);
    } else if (shift > 17) {
        q = 0; /* m < 2^16 is below half an ulp */
    } else {
        uint32_t rem = m & ((1u << (unsigned)shift) - 1u), half = 1u << (unsigned)(shift - 1);
        q = m >> (unsigned)shift;
        if (rem > half || (rem == half && (q & 1u))) q++;
    }
    /* q carries the hidden bit, so the encoding is ((L + 133) << 7) + q; a carry out of the significand bumps the exponent */
    uint32_t enc = ((uint32_t)(L + 133) << 7) + q;
    if (enc >= 0x7F80u) enc = 0x7F80u;
    return (uint16_t)(sign | enc);
}

/* ---------------------------------------------------------------- vector and counting */

/* read at run time, so no path can be folded at compile time (const keeps it out of __DATA) */
static const volatile uint16_t mr_probe_seed[3] = {0x0008u, 0x8008u, 0x4000u};

typedef struct {
    const char *status; /* "measured", "unavailable", "error" */
    const char *reason; /* for unavailable / error */
    uint32_t exact, zero_pos, zero_neg, other;
    uint32_t nsamples;
    uint16_t samples[8];
} mr_probe_res;

static uint16_t mr_probe_expected(size_t i) { return (i & 1) ? 0x8010u : 0x0010u; }

static void mr_probe_count(mr_probe_res *r, const uint16_t *z, size_t n) {
    r->status = "measured";
    r->reason = NULL;
    for (size_t i = 0; i < n; i++) {
        uint16_t v = z[i];
        if (v == mr_probe_expected(i)) { r->exact++; continue; }
        if (v == 0x0000u) r->zero_pos++;
        else if (v == 0x8000u) r->zero_neg++;
        else r->other++;
        if (r->nsamples < 8) r->samples[r->nsamples++] = v;
    }
}

static void mr_probe_unavailable(mr_probe_res *r, const char *status, const char *reason) {
    memset(r, 0, sizeof *r);
    r->status = status;
    r->reason = reason;
}

static void mr_probe_res_json(mr_buf *b, const char *name, const mr_probe_res *r) {
    mr_buf_printf(b, "\"%s\":{\"status\":\"%s\"", name, r->status);
    if (r->reason) mr_buf_printf(b, ",\"reason\":\"%s\"", r->reason);
    if (!strcmp(r->status, "measured")) {
        mr_buf_printf(b, ",\"exact\":%u,\"zero_pos\":%u,\"zero_neg\":%u,\"other\":%u,\"samples\":[", (unsigned)r->exact,
                      (unsigned)r->zero_pos, (unsigned)r->zero_neg, (unsigned)r->other);
        for (uint32_t k = 0; k < r->nsamples; k++) mr_buf_printf(b, "%s\"0x%04X\"", k ? "," : "", (unsigned)r->samples[k]);
        mr_buf_printf(b, "]");
    }
    mr_buf_printf(b, "}");
}

/* ---------------------------------------------------------------- NEON paths */

#if MR_PROBE_NEON
static uint64_t mr_fpcr_get(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, fpcr" : "=r"(v) : : "memory");
    return v;
}

static void mr_fpcr_set(uint64_t v) { __asm__ volatile("msr fpcr, %0\n\tisb" : : "r"(v) : "memory"); }

/* bf16 -> f32 (shift left 16), f32 multiply, keep the upper 16 bits */
__attribute__((noinline)) static void mr_probe_neon_f32(const uint16_t *x, uint16_t y, uint16_t *z, size_t n) {
    float32x4_t vy = vreinterpretq_f32_u32(vdupq_n_u32((uint32_t)y << 16));
    for (size_t i = 0; i + 4 <= n; i += 4) {
        float32x4_t vx = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(x + i), 16));
        uint32x4_t p = vreinterpretq_u32_f32(vmulq_f32(vx, vy));
        vst1_u16(z + i, vshrn_n_u32(p, 16));
    }
}

/* BFMLALB / BFMLALT into a -0.0 accumulator (so a flushed -0 product stays -0); built for FEAT_BF16 by attribute only, run
 * only when the CPU reports FEAT_BF16, so the binary still runs on CPUs without it */
__attribute__((target("bf16"), noinline)) static void mr_probe_neon_bf16_run(const uint16_t *x, uint16_t y, uint16_t *z,
                                                                             size_t n) {
    bfloat16x8_t vy = vreinterpretq_bf16_u16(vdupq_n_u16(y));
    float32x4_t neg0 = vreinterpretq_f32_u32(vdupq_n_u32(0x80000000u));
    for (size_t i = 0; i + 8 <= n; i += 8) {
        bfloat16x8_t vx = vreinterpretq_bf16_u16(vld1q_u16(x + i));
        uint32x4_t ev = vreinterpretq_u32_f32(vbfmlalbq_f32(neg0, vx, vy)); /* lanes 0, 2, 4, 6 */
        uint32x4_t od = vreinterpretq_u32_f32(vbfmlaltq_f32(neg0, vx, vy)); /* lanes 1, 3, 5, 7 */
        uint16x4x2_t zz = vzip_u16(vshrn_n_u32(ev, 16), vshrn_n_u32(od, 16));
        vst1_u16(z + i, zz.val[0]);
        vst1_u16(z + i + 4, zz.val[1]);
    }
}

static int mr_probe_cpu_bf16(void) {
#if MR_PROBE_APPLE
    int v = 0;
    size_t len = sizeof v;
    if (sysctlbyname("hw.optional.arm.FEAT_BF16", &v, &len, NULL, 0) != 0) return 0;
    return v == 1;
#else
    return 0;
#endif
}
#endif

/* ---------------------------------------------------------------- machine */

static void mr_probe_sysctl_str(mr_buf *b, const char *key, const char *name) {
    char v[128];
    size_t len = sizeof v;
    mr_buf_printf(b, "\"%s\":", key);
#if MR_PROBE_APPLE
    if (sysctlbyname(name, v, &len, NULL, 0) == 0 && len > 0 && len <= sizeof v) {
        v[len - 1] = 0;
        mr_buf_json_str(b, v, strlen(v));
        return;
    }
#else
    (void)v; (void)len; (void)name;
#endif
    mr_buf_printf(b, "null");
}

/* ---------------------------------------------------------------- metal helper */

#define MR_PROBE_HELPER_MAX 65536u

/* the helper prints one compact JSON object of printable ASCII; check its shape before it is embedded */
static int mr_probe_helper_ok(const char *s, size_t n) {
    if (n < 2 || s[0] != '{' || s[n - 1] != '}') return 0;
    int depth = 0, in_str = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20 || c > 0x7E || c == '\\') return 0;
        if (c == '"') { in_str = !in_str; continue; }
        if (in_str) continue;
        if (c == '{' || c == '[') depth++;
        else if (c == '}' || c == ']') { if (--depth < 0) return 0; if (depth == 0 && i != n - 1) return 0; }
    }
    return depth == 0 && !in_str && !strncmp(s, "{\"status\":\"measured\"", 20);
}

static void mr_probe_metal(mr_buf *b) {
#if MR_PROBE_APPLE
    char path[4096];
    const char *env = getenv("MR_METALPROBE");
    if (env && *env) {
        if (strlen(env) >= sizeof path) { mr_buf_printf(b, "\"metal\":{\"status\":\"unavailable\",\"reason\":\"helper path too long\"}"); return; }
        strcpy(path, env);
    } else {
        uint32_t sz = (uint32_t)sizeof path;
        char *slash;
        if (_NSGetExecutablePath(path, &sz) != 0 || !(slash = strrchr(path, '/')) ||
            (size_t)(slash + 1 - path) + sizeof "mr-metalprobe" > sizeof path) {
            mr_buf_printf(b, "\"metal\":{\"status\":\"unavailable\",\"reason\":\"executable path unknown\"}");
            return;
        }
        strcpy(slash + 1, "mr-metalprobe");
    }
    if (access(path, X_OK) != 0) {
        mr_buf_printf(b, "\"metal\":{\"status\":\"unavailable\",\"reason\":\"helper mr-metalprobe not found\"}");
        return;
    }
    int fd[2];
    if (pipe(fd) != 0) { mr_buf_printf(b, "\"metal\":{\"status\":\"error\",\"reason\":\"pipe\"}"); return; }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fd[1], 1);
    posix_spawn_file_actions_addclose(&fa, fd[0]);
    posix_spawn_file_actions_addclose(&fa, fd[1]);
    char *argv_h[2];
    argv_h[0] = path;
    argv_h[1] = NULL;
    pid_t pid;
    int sp = posix_spawn(&pid, path, &fa, NULL, argv_h, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fd[1]);
    if (sp != 0) {
        close(fd[0]);
        mr_buf_printf(b, "\"metal\":{\"status\":\"unavailable\",\"reason\":\"helper could not be started\"}");
        return;
    }
    char *out = (char *)malloc(MR_PROBE_HELPER_MAX + 1);
    size_t n = 0;
    int big = 0;
    for (;;) {
        char tmp[4096];
        ssize_t r = read(fd[0], tmp, sizeof tmp);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        if (out && n + (size_t)r <= MR_PROBE_HELPER_MAX) { memcpy(out + n, tmp, (size_t)r); n += (size_t)r; }
        else big = 1;
    }
    close(fd[0]);
    int st = 0;
    pid_t wp;
    do { wp = waitpid(pid, &st, 0); } while (wp < 0 && errno == EINTR);
    while (out && n > 0 && (out[n - 1] == '\n' || out[n - 1] == '\r')) n--;
    if (!out || big || wp != pid || !WIFEXITED(st) || WEXITSTATUS(st) != 0 || !mr_probe_helper_ok(out, n)) {
        mr_buf_printf(b, "\"metal\":{\"status\":\"error\",\"reason\":\"helper failed or printed malformed output\"}");
    } else {
        out[n] = 0;
        mr_buf_printf(b, "\"metal\":%s", out);
    }
    free(out);
#else
    mr_buf_printf(b, "\"metal\":{\"status\":\"unavailable\",\"reason\":\"not macOS\"}");
#endif
}

/* ---------------------------------------------------------------- main */

int mr_probe_main(int argc, char **argv) {
    (void)argv;
    if (argc != 2) { fprintf(stderr, "usage: modelreceipt probe\n"); return 1; }
    const size_t n = MR_PROBE_N;
    uint16_t *x = (uint16_t *)malloc(n * sizeof *x), *z = (uint16_t *)malloc(n * sizeof *z);
    if (!x || !z) { free(x); free(z); fprintf(stderr, "out of memory\n"); return 2; }
    const uint16_t x_even = mr_probe_seed[0], x_odd = mr_probe_seed[1], y = mr_probe_seed[2];
    for (size_t i = 0; i < n; i++) x[i] = (i & 1) ? x_odd : x_even;
    int rc = 0;

    mr_probe_res soft, ist, fz1, bf16;
    memset(&soft, 0, sizeof soft); memset(&ist, 0, sizeof ist); memset(&fz1, 0, sizeof fz1); memset(&bf16, 0, sizeof bf16);
    for (size_t i = 0; i < n; i++) z[i] = mr_softfloat_bf16_mul(x[i], y);
    mr_probe_count(&soft, z, n);
    if (soft.exact != n) rc = 70;

    unsigned long long fpcr_found = 0;
    int have_fpcr = 0, fpcr_restored = 1;
#if MR_PROBE_NEON
    uint64_t f0 = mr_fpcr_get();
    fpcr_found = f0;
    have_fpcr = 1;
    memset(z, 0, n * sizeof *z);
    mr_probe_neon_f32(x, y, z, n);
    mr_probe_count(&ist, z, n);

    memset(z, 0, n * sizeof *z);
    mr_fpcr_set(f0 | (UINT64_C(1) << 24)); /* FPCR.FZ */
    mr_probe_neon_f32(x, y, z, n);
    mr_fpcr_set(f0);
    if (mr_fpcr_get() != f0) { fpcr_restored = 0; rc = 70; }
    mr_probe_count(&fz1, z, n);

    if (mr_probe_cpu_bf16()) {
        memset(z, 0, n * sizeof *z);
        mr_probe_neon_bf16_run(x, y, z, n);
        mr_probe_count(&bf16, z, n);
        if (mr_fpcr_get() != f0) { fpcr_restored = 0; rc = 70; }
    } else {
        mr_probe_unavailable(&bf16, "unavailable", "CPU does not report FEAT_BF16");
    }
#else
    mr_probe_unavailable(&ist, "unavailable", "portable build or not ARM64");
    mr_probe_unavailable(&fz1, "unavailable", "portable build or not ARM64");
    mr_probe_unavailable(&bf16, "unavailable", "portable build or not ARM64");
#endif

    mr_buf b;
    memset(&b, 0, sizeof b);
    mr_buf_printf(&b, "{\"schema\":\"%s\",\"modelreceipt\":\"%s\",\"limit\":", MR_PROBE_SCHEMA, MR_VERSION_FA);
    mr_buf_json_str(&b, MR_PROBE_LIMIT, strlen(MR_PROBE_LIMIT));
    mr_buf_printf(&b, ",\"machine\":{");
    mr_probe_sysctl_str(&b, "hw_model", "hw.model");
    mr_buf_printf(&b, ",");
    mr_probe_sysctl_str(&b, "os_product_version", "kern.osproductversion");
    mr_buf_printf(&b, "},\"vector\":{\"n\":%u,\"x_even\":\"0x%04X\",\"x_odd\":\"0x%04X\",\"y\":\"0x%04X\","
                      "\"expected_even\":\"0x0010\",\"expected_odd\":\"0x8010\"}",
                  (unsigned)n, (unsigned)x_even, (unsigned)x_odd, (unsigned)y);
    if (have_fpcr) mr_buf_printf(&b, ",\"fpcr_found\":\"0x%08llX\",\"fpcr_restored\":%s", fpcr_found, fpcr_restored ? "true" : "false");
    else mr_buf_printf(&b, ",\"fpcr_found\":null,\"fpcr_restored\":null");
    mr_buf_printf(&b, ",\"paths\":{");
    mr_probe_res_json(&b, "softfloat", &soft);
    mr_buf_printf(&b, ",");
    mr_probe_res_json(&b, "neon_f32_ist", &ist);
    mr_buf_printf(&b, ",");
    mr_probe_res_json(&b, "neon_f32_fz1", &fz1);
    mr_buf_printf(&b, ",");
    mr_probe_res_json(&b, "neon_bf16", &bf16);
    mr_buf_printf(&b, ",");
    mr_probe_metal(&b);
    mr_buf_printf(&b, "}");
    if (b.oom) { mr_buf_free(&b); free(x); free(z); fprintf(stderr, "out of memory\n"); return 2; }
    /* sha256 over exactly the bytes before ,"sha256" plus the closing brace */
    mr_sha256 c;
    uint8_t d[32];
    char hex[65];
    mr_sha256_init(&c);
    mr_sha256_update(&c, b.p, b.len);
    mr_sha256_update(&c, "}", 1);
    mr_sha256_final(&c, d);
    mr_hex32(d, hex);
    printf("%s,\"sha256\":\"%s\"}\n", b.p, hex);
    mr_buf_free(&b);
    free(x);
    free(z);
    return rc;
}
