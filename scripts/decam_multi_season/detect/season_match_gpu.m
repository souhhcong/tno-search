#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <string.h>

static id<MTLDevice> g_gpu;
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_pipes[4];

int setup(const char *source) {
    @autoreleasepool {
        g_gpu = MTLCreateSystemDefaultDevice();
        if (!g_gpu) return 1;
        NSError *error = nil;
        id<MTLLibrary> lib = [g_gpu newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:&error];
        if (!lib) { NSLog(@"season_match_gpu.metal: %@", error); return 2; }
        NSArray *names = @[@"refine_alone", @"score_trials", @"pick_best", @"climb_best"];
        for (int i = 0; i < 4; i++) {
            g_pipes[i] = [g_gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:names[i]] error:&error];
            if (!g_pipes[i]) { NSLog(@"%@: %@", names[i], error); return 3; }
        }
        g_queue = [g_gpu newCommandQueue];
        return g_queue ? 0 : 4;
    }
}

/* Copy the window box = (x0, y0, width, height, offset) of every map, then the same window of its half-size root map. */
void cut(const uint8_t *const *sn, const uint8_t *const *root, long columns, const int32_t *box, long count, uint8_t *out) {
    dispatch_apply((size_t)((count + 31)/32), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t job) {
        for (long n = job*32; n < count && n < (long)(job+1)*32; n++) {
            const int32_t *b = box + 5*n;
            uint8_t *to = out + (uint32_t)b[4];
            for (long y = 0; y < b[3]; y++) memcpy(to + y*b[2], sn[n] + (b[1]+y)*columns + b[0], b[2]);
            to += (long)b[2]*b[3];
            for (long y = 0; y < b[3]/2; y++) memcpy(to + y*(b[2]/2), root[n] + (b[1]/2+y)*(columns/2) + b[0]/2, b[2]/2);
        }
    });
}

typedef struct { float gm, light, scale, nearest, farthest, left, low; int32_t trials, keep; } Setup;

/* start: [jobs][7], the peak refined in its own season. climbed: [jobs][keep][7]. Each is an orbit and its score. */
int match(const uint8_t *const *sn, const uint8_t *const *root, long columns, const int32_t *box, long bytes, const float *floats, long nf,
          const int32_t *ints, long ni, const float *normals, long jobs, const Setup *s, float *start, float *climbed) {
    @autoreleasepool {
        MTLResourceOptions shared = MTLResourceStorageModeShared;
        long nights = (ni - 2)/5;
        id<MTLBuffer> maps = [g_gpu newBufferWithLength:bytes options:shared], first = [g_gpu newBufferWithLength:jobs*28 options:shared],
                      last = [g_gpu newBufferWithLength:jobs*s->keep*28 options:shared];
        if (!maps || !first || !last) return 1;
        cut(sn, root, columns, box, jobs*nights, maps.contents);
        id<MTLBuffer> all[9] = {[g_gpu newBufferWithBytes:floats length:jobs*nf*4 options:shared],
                                [g_gpu newBufferWithBytes:ints length:jobs*ni*4 options:shared], maps,
                                [g_gpu newBufferWithBytes:s length:sizeof *s options:shared], first,
                                [g_gpu newBufferWithBytes:normals length:s->trials*24l options:shared],
                                [g_gpu newBufferWithLength:jobs*s->trials*4 options:MTLResourceStorageModePrivate],
                                [g_gpu newBufferWithLength:jobs*s->keep*4 options:MTLResourceStorageModePrivate], last};
        for (int i = 0; i < 9; i++) if (!all[i]) return 1;
        MTLSize grids[4] = {MTLSizeMake(jobs, 1, 1), MTLSizeMake(s->trials, jobs, 1), MTLSizeMake(jobs, 1, 1), MTLSizeMake(s->keep, jobs, 1)};
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        for (int step = 0; step < 4; step++) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_pipes[step]];
            for (int i = 0; i < 9; i++) [enc setBuffer:all[i] offset:0 atIndex:i];
            NSUInteger wide = MIN(grids[step].width, 32u);
            [enc dispatchThreads:grids[step] threadsPerThreadgroup:MTLSizeMake(wide, 1, 1)];
            [enc endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) { NSLog(@"season match: %@", cmd.error); return 2; }
        memcpy(start, first.contents, first.length);
        memcpy(climbed, last.contents, last.length);
        return 0;
    }
}

/* psi/sqrt(phi) and sqrt(phi) at one place (column, row) of each map, as look() in season_match.c. 0 where there is no data. */
void probe(const uint8_t *const *sn, const uint8_t *const *root, long columns, long rows, const double *at, long count, double *out) {
    for (long n = 0; n < count; n++) {
        double p = at[2*n], q = at[2*n+1];
        out[2*n] = out[2*n+1] = 0;
        if (!(p >= 0 && q >= 0 && p < columns - 1 && q < rows - 1)) continue;
        long c = p, r = q;
        double a = p - c, b = q - r;
        const uint8_t *top = sn[n] + r*columns + c, *low = top + columns;
        if (!top[0] || !top[1] || !low[0] || !low[1]) continue;
        out[2*n] = ((1-b)*((1-a)*top[0] + a*top[1]) + b*((1-a)*low[0] + a*low[1]) - 128)/31;
        out[2*n+1] = root[n][((long)(q+.5)/2)*(columns/2) + (long)(p+.5)/2]/32.;
    }
}
