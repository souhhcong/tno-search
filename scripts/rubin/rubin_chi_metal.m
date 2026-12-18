// Host for rubin_chi_metal.metal. Built by rubin_chi_gpu.py with cc into a dylib and called through ctypes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    uint32_t m, k;
    float gmin, gmax, prior_k;
} ChiParams;

static id<MTLDevice> g_gpu;
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_chi, g_count, g_write;

typedef struct {
    float x0, y0, cell, margin;
    uint32_t nx, ny, nq;
} BallParams;

uint32_t rc_ball_params_size(void) { return (uint32_t)sizeof(BallParams); }

uint32_t rc_params_size(void) { return (uint32_t)sizeof(ChiParams); }

// 0 on success, 1 without a Metal GPU, 2 if the shader does not compile.
int rc_setup(const char *source) {
    @autoreleasepool {
        g_gpu = MTLCreateSystemDefaultDevice();
        if (!g_gpu) return 1;
        NSError *err = nil;
        id<MTLLibrary> lib = [g_gpu newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                 options:[MTLCompileOptions new] error:&err];
        if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 2; }
        g_chi = [g_gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"chi"] error:&err];
        if (!g_chi) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 2; }
        g_count = [g_gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"balls_count"] error:&err];
        if (!g_count) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 2; }
        g_write = [g_gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"balls_write"] error:&err];
        if (!g_write) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 2; }
        g_queue = [g_gpu newCommandQueue];
        return 0;
    }
}

// data: nd x 6 floats, cols: m x k uint32, nights: k x 3 floats. Writes m x 6 floats to out. 0 on success, -1 on error.
int rc_chi(const ChiParams *params, const float *data, uint32_t nd, const uint32_t *cols, const float *nights, float *out) {
    @autoreleasepool {
        if (!g_chi) return -1;
        ChiParams p = *params;
        if (p.m == 0) return 0;
        id<MTLBuffer> bd = [g_gpu newBufferWithBytes:data length:MAX(1u, nd) * 6 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [g_gpu newBufferWithBytes:cols length:(size_t)p.m * p.k * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bn = [g_gpu newBufferWithBytes:nights length:p.k * 3 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [g_gpu newBufferWithLength:(size_t)p.m * 6 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_chi];
        [enc setBuffer:bd offset:0 atIndex:0];
        [enc setBuffer:bc offset:0 atIndex:1];
        [enc setBuffer:bn offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc setBuffer:bo offset:0 atIndex:4];
        NSUInteger w = MIN((NSUInteger)256, g_chi.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(p.m, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) { fprintf(stderr, "%s\n", cmd.error.localizedDescription.UTF8String); return -1; }
        memcpy(out, bo.contents, (size_t)p.m * 6 * sizeof(float));
        return 0;
    }
}

static int run(id<MTLComputePipelineState> pipe, NSArray<id<MTLBuffer>> *bufs, const BallParams *p, NSUInteger pidx) {
    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    for (NSUInteger k = 0, b = 0; k < bufs.count + 1; k++) {
        if (k == pidx) [enc setBytes:p length:sizeof(*p) atIndex:k];
        else [enc setBuffer:bufs[b++] offset:0 atIndex:k];
    }
    NSUInteger w = MIN((NSUInteger)256, pipe.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(p->nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.error) { fprintf(stderr, "%s\n", cmd.error.localizedDescription.UTF8String); return -1; }
    return 0;
}

// Ordered radius search. q: nq x 4 floats, pts: npts x 2 floats sorted by cell, start: ncell + 1, order: npts.
// Writes each query's count to counts and, if the total fits in cap, the points to out (query by query, ascending,
// bit 31 marking a point to decide on the host). Returns the total, or -1 on error.
int64_t rc_balls(const BallParams *params, const float *q, const float *pts, uint32_t npts, const uint32_t *start,
                 uint32_t ncell, const uint32_t *order, uint32_t *counts, uint64_t cap, uint32_t *out) {
    @autoreleasepool {
        if (!g_count || !g_write) return -1;
        BallParams p = *params;
        if (p.nq == 0) return 0;
        MTLResourceOptions sh = MTLResourceStorageModeShared;
        id<MTLBuffer> bq = [g_gpu newBufferWithBytes:q length:(size_t)p.nq * 4 * sizeof(float) options:sh];
        id<MTLBuffer> bp = [g_gpu newBufferWithBytes:pts length:MAX(1u, npts) * 2 * sizeof(float) options:sh];
        id<MTLBuffer> bs = [g_gpu newBufferWithBytes:start length:(size_t)(ncell + 1) * sizeof(uint32_t) options:sh];
        id<MTLBuffer> bc = [g_gpu newBufferWithLength:(size_t)p.nq * sizeof(uint32_t) options:sh];
        if (run(g_count, @[bq, bp, bs, bc], &p, 3)) return -1;
        const uint32_t *cnt = (const uint32_t *)bc.contents;
        memcpy(counts, cnt, (size_t)p.nq * sizeof(uint32_t));
        uint64_t total = 0;
        for (uint32_t i = 0; i < p.nq; i++) total += cnt[i];
        if (total > cap || total > 0xffffffffull) return (int64_t)total;
        if (total == 0) return 0;
        id<MTLBuffer> bo = [g_gpu newBufferWithLength:(size_t)p.nq * sizeof(uint32_t) options:sh];
        uint32_t *off = (uint32_t *)bo.contents;
        uint64_t acc = 0;
        for (uint32_t i = 0; i < p.nq; i++) { off[i] = (uint32_t)acc; acc += cnt[i]; }
        id<MTLBuffer> br = [g_gpu newBufferWithBytes:order length:MAX(1u, npts) * sizeof(uint32_t) options:sh];
        id<MTLBuffer> bout = [g_gpu newBufferWithLength:(size_t)total * sizeof(uint32_t) options:sh];
        if (run(g_write, @[bq, bp, bs, bo, br, bout], &p, 3)) return -1;
        memcpy(out, bout.contents, (size_t)total * sizeof(uint32_t));
        return (int64_t)total;
    }
}
