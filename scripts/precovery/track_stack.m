// Shift-and-add along trial orbits on the GPU. Called by track_stack.py.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdatomic.h>
#include "track_stack.h"

enum { MAX_SEASONS = 8, SLOTS = 3, WIDTH = 32 };  // SLOTS groups of jobs are prepared and run at the same time
typedef struct { uint32_t start; int nx, ny; } Layer;
typedef struct { uint32_t start; int na, nb, first, count; } Patch;
typedef struct { int x, y, exposure; } Corner;
typedef struct { uint32_t start; int across; } Part;
typedef struct { int na, nb; Part part[MAX_SEASONS]; } Job;
typedef struct { float value; int column; } Peak;

static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> stack_season, add_seasons;

int setup(const char *source) {
    @autoreleasepool {
        NSError *error = nil;
        gpu = MTLCreateSystemDefaultDevice();
        id<MTLLibrary> lib = [gpu newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:&error];
        if (!lib) { NSLog(@"track_stack.metal: %@", error); return 1; }
        stack_season = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stack_season"] error:&error];
        add_seasons = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"add_seasons"] error:&error];
        queue = [gpu newCommandQueue];
        return !stack_season || !add_seasons || !queue || add_seasons.threadExecutionWidth != WIDTH ? 2 : 0;
    }
}

static id<MTLBuffer> room(id<MTLBuffer> old, size_t bytes, MTLResourceOptions kind) {
    return old.length >= bytes ? old : [gpu newBufferWithLength:bytes * 5 / 4 + 4096 options:kind];
}

typedef struct { double x0, y0, x1, y1; int index; } Extent;

// Jobs share g and gd: {g, gd, va, vb, a0, b0, na, nb}, a box of positions a and b for one drift.
// Orbits of similar drift stay together within a season, so each season is stacked once per coarse drift cell and
// the seasons are then added for every job. mid is each season's mean date, cell its coarse drift step ("/yr).
// best gets {score, a, b} of the strongest pixel in each box.
static int scan_group(const Exposure *ex, int n_ex, const int *season, int n_season, const double *mid, const double *cell,
                      const double *jobs, long n_jobs, double *best, id<MTLBuffer> maps, id<MTLBuffer> layers, __strong id<MTLBuffer> *own) {
    MTLResourceOptions shared = MTLResourceStorageModeShared;
    double step = ex[0].step, g = jobs[0], gd = jobs[1], v0 = 1e9, v1 = -1e9, u0 = 1e9, u1 = -1e9;
    int widest = 0, rows = 0;
    for (long j = 0; j < n_jobs; j++) {
        const double *q = jobs + 8 * j;
        v0 = fmin(v0, q[2]); v1 = fmax(v1, q[2]); u0 = fmin(u0, q[3]); u1 = fmax(u1, q[3]);
        widest = MAX(widest, (int)q[6]); rows = MAX(rows, (int)q[7]);
    }
    int across[MAX_SEASONS];
    long cells = 0, first[MAX_SEASONS];
    for (int s = 0; s < n_season; s++) {
        first[s] = cells;
        across[s] = (int)((v1 - v0) / cell[s]) + 1;
        cells += (long)across[s] * ((int)((u1 - u0) / cell[s]) + 1);
    }
    Extent *extent = malloc(cells * sizeof *extent);
    for (long c = 0; c < cells; c++) extent[c] = (Extent){1e9, 1e9, -1e9, -1e9, -1};
#define CELL(q, s) (first[s] + (long)((q[3] - u0) / cell[s]) * across[s] + (long)((q[2] - v0) / cell[s]))
    for (long j = 0; j < n_jobs; j++) for (int s = 0; s < n_season; s++) {
        const double *q = jobs + 8 * j;
        Extent *c = extent + CELL(q, s);
        double x = q[4] + q[2] * mid[s], y = q[5] + q[3] * mid[s];
        c->x0 = fmin(c->x0, x); c->x1 = fmax(c->x1, x + step * q[6]);
        c->y0 = fmin(c->y0, y); c->y1 = fmax(c->y1, y + step * q[7]);
    }
    own[0] = room(own[0], cells * sizeof(Patch), shared);
    own[1] = room(own[1], cells * n_ex * sizeof(Corner), shared);
    own[2] = room(own[2], n_jobs * sizeof(Job), shared);
    own[3] = room(own[3], n_jobs * rows * sizeof(Peak), shared);
    Patch *patch = own[0].contents;
    Corner *corner = own[1].contents;
    int n_patch = 0, n_corner = 0, patch_na = 0, patch_nb = 0;
    size_t pixels = 0;
    for (int s = 0; s < n_season; s++) for (long c = first[s]; c < (s + 1 < n_season ? first[s + 1] : cells); c++) {
        Extent *h = extent + c;
        if (h->x1 < h->x0) continue;
        int na = (int)((h->x1 - h->x0) / step) + 3, nb = (int)((h->y1 - h->y0) / step) + 3;
        double va = v0 + ((c - first[s]) % across[s] + .5) * cell[s], vb = u0 + ((c - first[s]) / across[s] + .5) * cell[s];
        double mx = h->x0 + step * (na / 2), my = h->y0 + step * (nb / 2);
        double centre[6] = {mx - va * mid[s], my - vb * mid[s], g, va, vb, gd};
        h->index = n_patch;
        Patch *p = patch + n_patch++;
        *p = (Patch){(uint32_t)pixels, na, nb, n_corner, 0};
        for (int k = 0; k < n_ex; k++) {
            if (season[k] != s) continue;
            double x, y;
            place(ex + k, centre, &x, &y);
            corner[n_corner++] = (Corner){(int)lround(x) - na / 2, (int)lround(y) - nb / 2, k};
            p->count++;
        }
        pixels += (size_t)na * nb;
        patch_na = MAX(patch_na, na); patch_nb = MAX(patch_nb, nb);
    }
    own[4] = room(own[4], pixels * 4, MTLResourceStorageModePrivate);
    Job *job = own[2].contents;
    for (long j = 0; j < n_jobs; j++) {
        const double *q = jobs + 8 * j;
        job[j].na = (int)q[6]; job[j].nb = (int)q[7];
        for (int s = 0; s < n_season; s++) {
            const Extent *h = extent + CELL(q, s);
            const Patch *p = patch + h->index;
            long i0 = lround((q[4] + q[2] * mid[s] - h->x0) / step), j0 = lround((q[5] + q[3] * mid[s] - h->y0) / step);
            job[j].part[s] = (Part){(uint32_t)(p->start + j0 * p->na + i0), p->na};
        }
    }
    free(extent);
    for (int i = 0; i < 5; i++) if (!own[i]) return 1;

    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:stack_season];
    id<MTLBuffer> in[5] = {maps, layers, own[0], own[1], own[4]};
    for (int i = 0; i < 5; i++) [enc setBuffer:in[i] offset:0 atIndex:i];
    [enc dispatchThreads:MTLSizeMake(patch_na, patch_nb, n_patch) threadsPerThreadgroup:MTLSizeMake(WIDTH, 8, 1)];
    [enc endEncoding];
    enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:add_seasons];
    [enc setBuffer:own[4] offset:0 atIndex:0];
    [enc setBuffer:own[2] offset:0 atIndex:1];
    [enc setBytes:&n_season length:4 atIndex:2];
    [enc setBytes:&rows length:4 atIndex:3];
    [enc setBuffer:own[3] offset:0 atIndex:4];
    [enc dispatchThreads:MTLSizeMake(WIDTH, rows, n_jobs) threadsPerThreadgroup:MTLSizeMake(WIDTH, 8, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { NSLog(@"track_stack: %@", cmd.error); return 2; }

    const Peak *peak = own[3].contents;
    for (long j = 0; j < n_jobs; j++) {
        const Peak *p = peak + j * rows;
        int at = 0;
        for (int r = 1; r < job[j].nb; r++) if (p[r].value > p[at].value) at = r;
        best[3 * j] = sqrt(p[at].value);
        best[3 * j + 1] = jobs[8 * j + 4] + step * p[at].column;
        best[3 * j + 2] = jobs[8 * j + 5] + step * at;
    }
    return 0;
}

// Group i holds jobs starts[i] to starts[i + 1]. Returns 0 when every group ran.
int scan(const Exposure *ex, int n_ex, const int *season, int n_season, const double *mid, const double *cell,
         const double *jobs, const long *starts, long n_groups, double *best) {
    if (n_season > MAX_SEASONS) return 3;
    @autoreleasepool {
        size_t pixels = 0;
        id<MTLBuffer> layers = [gpu newBufferWithLength:n_ex * sizeof(Layer) options:MTLResourceStorageModeShared];
        Layer *layer = layers.contents;
        for (int k = 0; k < n_ex; k++) {
            layer[k] = (Layer){(uint32_t)pixels, ex[k].nx, ex[k].ny};
            pixels += (size_t)ex[k].nx * ex[k].ny;
        }
        id<MTLBuffer> maps = [gpu newBufferWithLength:pixels * 4 options:MTLResourceStorageModeShared];
        if (!maps) return 1;
        __fp16 *to = maps.contents;
        dispatch_apply(n_ex, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
            __fp16 *out = to + 2 * (size_t)layer[k].start;
            for (long i = 0; i < (long)ex[k].nx * ex[k].ny; i++) {
                out[2 * i + 1] = ex[k].phi[i];
                out[2 * i] = out[2 * i + 1] > 0 ? ex[k].psi[i] : 0;
            }
        });
        __block atomic_long next = 0;
        __block atomic_int failed = 0;
        dispatch_apply(SLOTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t slot) {
            id<MTLBuffer> own[5] = {nil, nil, nil, nil, nil};
            long i;
            while (!atomic_load(&failed) && (i = atomic_fetch_add(&next, 1)) < n_groups) @autoreleasepool {
                int code = scan_group(ex, n_ex, season, n_season, mid, cell, jobs + 8 * starts[i], starts[i + 1] - starts[i],
                                      best + 3 * starts[i], maps, layers, own);
                if (code) atomic_store(&failed, code);
            }
        });
        return atomic_load(&failed);
    }
}
