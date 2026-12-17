// Host for rubin_link_metal.metal. Built by rubin_link_gpu.py with cc into a dylib and called through ctypes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    float radius2, gmin, gmax, x0, y0, cell;
    uint32_t nx, ny;
    int32_t reach;
    float as, ktol, gfloor, tolpad;
    uint32_t na, cap;
} PairParams;

static id<MTLDevice> g_gpu;
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_pairs, g_balls;

typedef struct {
    float x0, y0, cell;
    uint32_t nx, ny, nq, cap;
} BallParams;

uint32_t rl_params_size(void) { return (uint32_t)sizeof(PairParams); }
uint32_t rl_ball_params_size(void) { return (uint32_t)sizeof(BallParams); }

// 0 on success, 1 without a Metal GPU, 2 if the shader does not compile.
int rl_setup(const char *source) {
    @autoreleasepool {
        g_gpu = MTLCreateSystemDefaultDevice();
        if (!g_gpu) return 1;
        NSError *err = nil;
        MTLCompileOptions *opt = [MTLCompileOptions new];
        id<MTLLibrary> lib = [g_gpu newLibraryWithSource:[NSString stringWithUTF8String:source] options:opt error:&err];
        if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 2; }
        g_pairs = [g_gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"pairs"] error:&err];
        if (!g_pairs) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 2; }
        g_balls = [g_gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"balls"] error:&err];
        if (!g_balls) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 2; }
        g_queue = [g_gpu newCommandQueue];
        return 0;
    }
}

// Writes up to params->cap pairs (i, j) to out and returns how many there are in all (may exceed cap), or -1 on error.
int64_t rl_pairs(const PairParams *params, const float *a, const float *d, uint32_t nd, const uint32_t *start,
                 uint32_t ncell, uint32_t *out) {
    @autoreleasepool {
        if (!g_pairs) return -1;
        PairParams p = *params;
        id<MTLBuffer> ba = [g_gpu newBufferWithBytes:a length:MAX(1u, p.na) * 6 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bd = [g_gpu newBufferWithBytes:d length:MAX(1u, nd) * 6 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [g_gpu newBufferWithBytes:start length:(ncell + 1) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [g_gpu newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        memset(bc.contents, 0, sizeof(uint32_t));
        id<MTLBuffer> bo = [g_gpu newBufferWithLength:MAX(1u, p.cap) * 2 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_pairs];
        [enc setBuffer:ba offset:0 atIndex:0];
        [enc setBuffer:bd offset:0 atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc setBuffer:bc offset:0 atIndex:4];
        [enc setBuffer:bo offset:0 atIndex:5];
        NSUInteger w = MIN((NSUInteger)256, g_pairs.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(MAX(1u, p.na), 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) { fprintf(stderr, "%s\n", cmd.error.localizedDescription.UTF8String); return -1; }
        uint32_t n = *(uint32_t *)bc.contents;
        memcpy(out, bo.contents, (size_t)MIN(n, p.cap) * 2 * sizeof(uint32_t));
        return (int64_t)n;
    }
}

// Queries q (4 floats each: x, y, padded radius, unused) against points pts (2 floats each, sorted by cell).
// Writes up to params->cap pairs (query, point) and returns how many there are in all, or -1 on error.
int64_t rl_balls(const BallParams *params, const float *q, const float *pts, uint32_t npts, const uint32_t *start,
                 uint32_t ncell, uint32_t *out) {
    @autoreleasepool {
        if (!g_balls) return -1;
        BallParams p = *params;
        id<MTLBuffer> bq = [g_gpu newBufferWithBytes:q length:MAX(1u, p.nq) * 4 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bp = [g_gpu newBufferWithBytes:pts length:MAX(1u, npts) * 2 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [g_gpu newBufferWithBytes:start length:(ncell + 1) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [g_gpu newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        memset(bc.contents, 0, sizeof(uint32_t));
        id<MTLBuffer> bo = [g_gpu newBufferWithLength:MAX(1u, p.cap) * 2 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_balls];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bp offset:0 atIndex:1];
        [enc setBuffer:bs offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc setBuffer:bc offset:0 atIndex:4];
        [enc setBuffer:bo offset:0 atIndex:5];
        NSUInteger w = MIN((NSUInteger)256, g_balls.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(MAX(1u, p.nq), 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) { fprintf(stderr, "%s\n", cmd.error.localizedDescription.UTF8String); return -1; }
        uint32_t n = *(uint32_t *)bc.contents;
        memcpy(out, bo.contents, (size_t)MIN(n, p.cap) * 2 * sizeof(uint32_t));
        return (int64_t)n;
    }
}
