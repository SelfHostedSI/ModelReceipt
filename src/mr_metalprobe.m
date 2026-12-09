/* mr-metalprobe: the Metal part of `modelreceipt probe`, a separate helper so modelreceipt itself links only libSystem.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Same vector as mr_probe.h: n = 4096 raw uint16 values x[i] = (i & 1) ? 0x8008 : 0x0008, y[0] = 0x4000, expected +-0x0010.
 * Kernels are compiled at run time in the safe and in the fast math mode:
 *   *_bf16   z[i] = x[i] * y[0] in bfloat
 *   *_f32    z[i] = bfloat(float(x[i]) * float(y[0]))
 * Output: one compact JSON object on stdout. Exit 0 measured, 1 no Metal device or a kernel failed. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define N 4096u

static const char *g_math_api = "fastMathEnabled"; /* which compile option selected the math mode */

static NSString *const kSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void mul_bf16(device const ushort *x [[buffer(0)]], device const ushort *y [[buffer(1)]],\n"
     "                     device ushort *z [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
     "    bfloat a = as_type<bfloat>(x[i]);\n"
     "    bfloat b = as_type<bfloat>(y[0]);\n"
     "    bfloat c = a * b;\n"
     "    z[i] = as_type<ushort>(c);\n"
     "}\n"
     "kernel void mul_f32(device const ushort *x [[buffer(0)]], device const ushort *y [[buffer(1)]],\n"
     "                    device ushort *z [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
     "    float a = float(as_type<bfloat>(x[i]));\n"
     "    float b = float(as_type<bfloat>(y[0]));\n"
     "    z[i] = as_type<ushort>(bfloat(a * b));\n"
     "}\n";

static void fail(const char *why) {
    fprintf(stderr, "mr-metalprobe: %s\n", why);
    exit(1);
}

static id<MTLLibrary> compile(id<MTLDevice> dev, int fast, MTLLanguageVersion *lv) {
    MTLCompileOptions *o = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        o.mathMode = fast ? MTLMathModeFast : MTLMathModeSafe;
        g_math_api = "mathMode";
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        o.fastMathEnabled = fast ? YES : NO;
#pragma clang diagnostic pop
    }
    *lv = o.languageVersion;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:o error:&err];
    if (!lib) fail("kernel compilation failed");
    return lib;
}

static void run(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib, NSString *fn, id<MTLBuffer> bx,
                id<MTLBuffer> by, id<MTLBuffer> bz) {
    NSError *err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:fn];
    if (!f) fail("kernel function missing");
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!ps) fail("pipeline creation failed");
    memset(bz.contents, 0xA5, N * sizeof(uint16_t)); /* poison, so an unwritten element counts as "other" */
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:by offset:0 atIndex:1];
    [enc setBuffer:bz offset:0 atIndex:2];
    NSUInteger w = ps.maxTotalThreadsPerThreadgroup;
    if (w > 256) w = 256;
    [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) fail("command buffer failed");
}

static void emit(const char *name, const uint16_t *z) {
    unsigned exact = 0, zp = 0, zn = 0, other = 0, ns = 0;
    uint16_t s[8];
    for (unsigned i = 0; i < N; i++) {
        uint16_t e = (i & 1) ? 0x8010u : 0x0010u, v = z[i];
        if (v == e) { exact++; continue; }
        if (v == 0x0000u) zp++;
        else if (v == 0x8000u) zn++;
        else other++;
        if (ns < 8) s[ns++] = v;
    }
    printf(",\"%s\":{\"status\":\"measured\",\"exact\":%u,\"zero_pos\":%u,\"zero_neg\":%u,\"other\":%u,\"samples\":[", name, exact,
           zp, zn, other);
    for (unsigned k = 0; k < ns; k++) printf("%s\"0x%04X\"", k ? "," : "", (unsigned)s[k]);
    printf("]}");
}

static void json_ascii(const char *s) {
    putchar('"');
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        putchar(c >= 0x20 && c <= 0x7E && c != '"' && c != '\\' ? c : '?');
    }
    putchar('"');
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) fail("no Metal device");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) fail("no command queue");
        id<MTLBuffer> bx = [dev newBufferWithLength:N * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bz = [dev newBufferWithLength:N * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        if (!bx || !by || !bz) fail("buffer allocation failed");
        uint16_t *x = (uint16_t *)bx.contents;
        for (unsigned i = 0; i < N; i++) x[i] = (i & 1) ? 0x8008u : 0x0008u;
        ((uint16_t *)by.contents)[0] = 0x4000u;

        MTLLanguageVersion lv_safe = 0, lv_fast = 0;
        id<MTLLibrary> safe = compile(dev, 0, &lv_safe);
        id<MTLLibrary> fast = compile(dev, 1, &lv_fast);
        static uint16_t res[4][N];
        NSString *fns[2] = {@"mul_bf16", @"mul_f32"};
        for (int k = 0; k < 4; k++) {
            run(dev, q, k < 2 ? safe : fast, fns[k & 1], bx, by, bz);
            memcpy(res[k], bz.contents, sizeof res[k]);
        }
        printf("{\"status\":\"measured\",\"device\":");
        json_ascii(dev.name.UTF8String ? dev.name.UTF8String : "");
        printf(",\"metal_language_version\":\"%u.%u\"", (unsigned)((NSUInteger)lv_safe >> 16), (unsigned)((NSUInteger)lv_safe & 0xFFFFu));
        if (lv_safe != lv_fast) fail("language version differs between math modes");
        printf(",\"math_mode_api\":\"%s\"", g_math_api);
        emit("metal4_safe_bf16", res[0]);
        emit("metal4_safe_f32", res[1]);
        emit("metal4_fast_bf16", res[2]);
        emit("metal4_fast_f32", res[3]);
        printf("}\n");
    }
    return 0;
}
