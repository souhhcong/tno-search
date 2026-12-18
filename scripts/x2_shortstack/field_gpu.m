// Metal host for field_gpu.metal. Every entry point returns 0 or a nonzero status; the Python side raises on
// any nonzero status, so a GPU failure stops the run.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <string.h>

static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pMax, pGauss, pBilin, pStack, pHist;

typedef struct { int h, w, r, axis; } Shape;
typedef struct { unsigned n, prefix, pmask, shift, use_abs, use_mask; float center; } Select;

static id<MTLComputePipelineState> pipe_for(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    id<MTLComputePipelineState> p = [gpu newComputePipelineStateWithFunction:fn error:&err];
    if (!p) NSLog(@"Pipeline %@: %@", name, err);
    return p;
}

int setup(const char *source) {
    @autoreleasepool {
        gpu = MTLCreateSystemDefaultDevice();
        if (!gpu) return 1;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError *err = nil;
        id<MTLLibrary> lib = [gpu newLibraryWithSource:[NSString stringWithUTF8String:source] options:opts error:&err];
        if (!lib) { NSLog(@"Shader: %@", err); return 2; }
        pMax = pipe_for(lib, @"maxfilt"); pGauss = pipe_for(lib, @"gauss1d"); pBilin = pipe_for(lib, @"bilinear");
        pStack = pipe_for(lib, @"stackmed"); pHist = pipe_for(lib, @"hist");
        if (!pMax || !pGauss || !pBilin || !pStack || !pHist) return 3;
        queue = [gpu newCommandQueue];
        return queue ? 0 : 4;
    }
}

static id<MTLBuffer> buf(const void *src, size_t len) {
    if (src) return [gpu newBufferWithBytes:src length:len options:MTLResourceStorageModeShared];
    return [gpu newBufferWithLength:len options:MTLResourceStorageModeShared];
}

static int finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"GPU error: %@", cb.error); return 20; }
    return 0;
}

static void grid2(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, int w, int h) {
    [enc setComputePipelineState:p];
    [enc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
}

static void grid1(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, size_t n) {
    [enc setComputePipelineState:p];
    NSUInteger t = p.maxTotalThreadsPerThreadgroup < 256 ? p.maxTotalThreadsPerThreadgroup : 256;
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(t, 1, 1)];
}

// out = max over a (2r+1) square, reflect edges. Inputs must hold no NaN (checked by the caller).
int max_filter(int h, int w, int r, const float *in, float *out) {
    @autoreleasepool {
        if (!queue) return 10;
        if (h < 1 || w < 1 || r < 0 || r >= h || r >= w) return 11;
        size_t len = (size_t)h * w * sizeof(float);
        id<MTLBuffer> a = buf(in, len), b = buf(NULL, len);
        if (!a || !b) return 13;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Shape s0 = {h, w, r, 0}, s1 = {h, w, r, 1};
        [enc setBuffer:a offset:0 atIndex:0]; [enc setBuffer:b offset:0 atIndex:1];
        [enc setBytes:&s0 length:sizeof s0 atIndex:2]; grid2(enc, pMax, w, h);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setBuffer:b offset:0 atIndex:0]; [enc setBuffer:a offset:0 atIndex:1];
        [enc setBytes:&s1 length:sizeof s1 atIndex:2]; grid2(enc, pMax, w, h);
        [enc endEncoding];
        int st = finish(cb);
        if (!st) memcpy(out, a.contents, len);
        return st;
    }
}

// SciPy gaussian_filter: axis 0 then axis 1, each rounded to float32. w: r+1 (hi, lo) pairs from the centre.
int gaussian(int h, int w, int r, const float *weights, const float *in, float *out) {
    @autoreleasepool {
        if (!queue) return 10;
        if (h < 1 || w < 1 || r < 0 || r >= h || r >= w) return 11;
        size_t len = (size_t)h * w * sizeof(float);
        id<MTLBuffer> a = buf(in, len), b = buf(NULL, len), wb = buf(weights, (r + 1) * 2 * sizeof(float));
        if (!a || !b || !wb) return 13;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Shape s0 = {h, w, r, 0}, s1 = {h, w, r, 1};
        [enc setBuffer:wb offset:0 atIndex:3];
        [enc setBuffer:a offset:0 atIndex:0]; [enc setBuffer:b offset:0 atIndex:1];
        [enc setBytes:&s0 length:sizeof s0 atIndex:2]; grid2(enc, pGauss, w, h);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setBuffer:b offset:0 atIndex:0]; [enc setBuffer:a offset:0 atIndex:1];
        [enc setBytes:&s1 length:sizeof s1 atIndex:2]; grid2(enc, pGauss, w, h);
        [enc endEncoding];
        int st = finish(cb);
        if (!st) memcpy(out, a.contents, len);
        return st;
    }
}

// Bilinear samples of `count` data arrays [h, w] at n points (40-byte Sample records), out [count, n];
// near [count, n] marks samples within 2^-38 of a float32 rounding boundary.
int bilinear(int h, int w, int count, long n, const float *data, const void *points, float *out, unsigned char *near) {
    @autoreleasepool {
        if (!queue) return 10;
        if (h < 2 || w < 2 || count < 1 || n < 1 || (size_t)h * w >= 4294967295u) return 11;
        size_t dlen = (size_t)h * w * sizeof(float);
        id<MTLBuffer> pb = buf(points, (size_t)n * 40), ob = buf(NULL, (size_t)count * n * sizeof(float)),
                      nb = buf(NULL, (size_t)count * n);
        if (!pb || !ob || !nb) return 13;
        unsigned nw[2] = {(unsigned)n, (unsigned)w};
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        NSMutableArray *keep = [NSMutableArray array];
        for (int k = 0; k < count; k++) {
            id<MTLBuffer> db = buf(data + (size_t)k * h * w, dlen);
            if (!db) { [enc endEncoding]; return 13; }
            [keep addObject:db];
            [enc setBuffer:db offset:0 atIndex:0]; [enc setBuffer:pb offset:0 atIndex:1];
            [enc setBuffer:ob offset:(size_t)k * n * sizeof(float) atIndex:2];
            [enc setBytes:nw length:sizeof nw atIndex:3];
            [enc setBuffer:nb offset:(size_t)k * n atIndex:4]; grid1(enc, pBilin, n);
        }
        [enc endEncoding];
        int st = finish(cb);
        if (!st) { memcpy(out, ob.contents, (size_t)count * n * sizeof(float)); memcpy(near, nb.contents, (size_t)count * n); }
        return st;
    }
}

// Per-pixel median of the finite values of stack [n, P]; NaN and count 0 where none.
int stack_median(int n, long P, const float *stack, float *ref, int *count) {
    @autoreleasepool {
        if (!queue) return 10;
        if (n < 1 || n > 128 || P < 1 || P >= 4294967295L / n) return 11;
        id<MTLBuffer> sb = buf(stack, (size_t)n * P * sizeof(float)), rb = buf(NULL, P * sizeof(float)),
                      cnt = buf(NULL, P * sizeof(int));
        if (!sb || !rb || !cnt) return 13;
        unsigned np[2] = {(unsigned)n, (unsigned)P};
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:sb offset:0 atIndex:0]; [enc setBuffer:rb offset:0 atIndex:1];
        [enc setBuffer:cnt offset:0 atIndex:2]; [enc setBytes:np length:sizeof np atIndex:3];
        grid1(enc, pStack, P);
        [enc endEncoding];
        int st = finish(cb);
        if (!st) { memcpy(ref, rb.contents, P * sizeof(float)); memcpy(count, cnt.contents, P * sizeof(int)); }
        return st;
    }
}

static inline unsigned key(float v) {
    unsigned u; memcpy(&u, &v, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
static inline float unkey(unsigned u) {
    u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
    float v; memcpy(&v, &u, 4);
    return v;
}

static int histogram(id<MTLBuffer> xb, id<MTLBuffer> mb, Select s, unsigned *bins) {
    id<MTLBuffer> bb = buf(NULL, 256 * sizeof(unsigned));
    if (!bb) return 13;
    memset(bb.contents, 0, 256 * sizeof(unsigned));
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pHist];
    [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:mb offset:0 atIndex:1];
    [enc setBuffer:bb offset:0 atIndex:2]; [enc setBytes:&s length:sizeof s atIndex:3];
    NSUInteger groups = (s.n + 256 * 64 - 1) / (256 * 64);
    if (groups < 1) groups = 1;
    if (groups > 4096) groups = 4096;
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    int st = finish(cb);
    if (!st) memcpy(bins, bb.contents, 256 * sizeof(unsigned));
    return st;
}

// Values of ranks lo <= hi (0-based) among the selected keys; first holds the top-byte histogram.
// One histogram serves both ranks while their key prefixes agree (nearly always until the last byte).
static int select_ranks(id<MTLBuffer> xb, id<MTLBuffer> mb, Select s, const unsigned *first, unsigned klo,
                        unsigned khi, float *vlo, float *vhi) {
    unsigned bins[256], other[256], k[2] = {klo, khi}, prefix[2] = {0, 0}, pmask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        int split = prefix[0] != prefix[1];
        if (shift == 24) memcpy(bins, first, sizeof bins);
        else {
            s.pmask = pmask; s.shift = shift; s.prefix = prefix[0];
            int st = histogram(xb, mb, s, bins);
            if (st) return st;
            if (split) { s.prefix = prefix[1]; if ((st = histogram(xb, mb, s, other))) return st; }
        }
        for (int r = 0; r < 2; r++) {
            const unsigned *h = (r == 1 && split) ? other : bins;
            unsigned b = 0;
            while (b < 256 && k[r] >= h[b]) { k[r] -= h[b]; b++; }
            if (b == 256) return 21;
            prefix[r] |= b << shift;
        }
        pmask |= 255u << shift;
    }
    *vlo = unkey(prefix[0]); *vhi = unkey(prefix[1]);
    return 0;
}

// np.median of x[mask] (NaN skipped), and if want_mad, np.median(|x - med|) over the same values.
// The two middle values are summed then halved in float32, as NumPy does. NaN where nothing is selected.
int median(long n, const float *x, const unsigned char *mask, int want_mad, float *med, float *mad, long *count) {
    @autoreleasepool {
        if (!queue) return 10;
        if (n < 1 || n >= 4294967295L) return 11;
        id<MTLBuffer> xb = buf(x, (size_t)n * sizeof(float)), mb = mask ? buf(mask, (size_t)n) : buf(NULL, 4);
        if (!xb || !mb) return 13;
        Select s = {(unsigned)n, 0, 0, 24, 0, mask ? 1u : 0u, 0.f};
        float *outs[2] = {med, mad};
        for (int pass = 0; pass < (want_mad ? 2 : 1); pass++) {
            unsigned first[256];
            int st = histogram(xb, mb, s, first);
            if (st) return st;
            unsigned long c = 0;
            for (int b = 0; b < 256; b++) c += first[b];
            if (pass == 0) *count = (long)c;
            if (!c) { *outs[pass] = NAN; if (pass == 0 && want_mad) *mad = NAN; return 0; }
            unsigned hi = (unsigned)(c / 2), lo = (c % 2) ? hi : hi - 1;
            float a, b;
            if ((st = select_ranks(xb, mb, s, first, lo, hi, &a, &b))) return st;
            // np.median: the mean of the middle value(s), summed from +0 (so -0 gives +0)
            *outs[pass] = hi == lo ? 0.f + a : ((0.f + a) + b) / 2.f;
            s.use_abs = 1; s.center = *med;
        }
        return 0;
    }
}
