// Full-GPU Metal port of scripts/south/triples.c.
// Emits TripleOut directly on Metal with 1.25x buffer growth (no CPU verify loop).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dispatch/dispatch.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    double x, y, t, px, py, ex, ey, ez, mag, var;
} Det;

typedef struct {
    float x_hi, x_lo;
    float y_hi, y_lo;
    float t_hi, t_lo;
    float px_hi, px_lo;
    float py_hi, py_lo;
    float ex, ey, ez;
    float mag, var;
    float _pad;
} GPUDet;

typedef struct {
    float x0, y0, size, inv_size;
    float x1, y1, px0, px1;
    float py0, py1, span, radius;
    float ex, ey, ez;
    int nx, ny, n;
    int start_off, item_off, area_off, area_stride;
    int d0_idx;
} GridMeta;

typedef struct {
    int c_grid;
    int mid_off;
    int nm;
} PairDesc;

typedef struct {
    int pair_idx;
    int a_det;
} WorkItem;

typedef struct {
    uint32_t pair_s;
    int a_det;
    int c_det;
} ACPair;

typedef struct {
    int a_det;
    int b_det;
    int c_det;
    float g;
    float w;
} TripleOut;

typedef struct {
    uint32_t tg_x, tg_y, tg_z;
} IndirectArgs;

typedef struct {
    float gmin, gmax, step;
    float fastest, tol, dimmest;
    float east_x, east_y, mag_limit;
    int bins, prograde, n_work, lanes;
    uint32_t max_ac, max_out;
} TriplesParams;

typedef struct {
    long n_ac;
    long n_surv;
    long n_out;
    double t_prep;
    double t_gpu;
    double t_verify;
    int overflow;
} TriplesGpuStats;

#define TRIM_BYTES (64u << 20)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void trim_slot(__strong id<MTLBuffer> *slot, size_t *cap) {
    if (*cap > TRIM_BYTES) {
        *slot = nil;
        *cap = 0;
    }
}

static inline int triple_lt(const TripleOut *a, const TripleOut *b) {
    if (a->a_det != b->a_det) return a->a_det < b->a_det;
    if (a->b_det != b->b_det) return a->b_det < b->b_det;
    if (a->c_det != b->c_det) return a->c_det < b->c_det;
    if (a->g != b->g) return a->g < b->g;
    return a->w < b->w;
}

static void sort_triple_out(TripleOut *a, size_t n) {
    while (n > 24) {
        size_t mid = n >> 1;
        TripleOut p0 = a[0], p1 = a[mid], p2 = a[n - 1];
        TripleOut piv = triple_lt(&p0, &p1)
            ? (triple_lt(&p1, &p2) ? p1 : (triple_lt(&p0, &p2) ? p2 : p0))
            : (triple_lt(&p0, &p2) ? p0 : (triple_lt(&p1, &p2) ? p2 : p1));
        size_t i = 0, j = n;
        for (;;) {
            while (triple_lt(&a[i], &piv)) i++;
            do { j--; } while (triple_lt(&piv, &a[j]));
            if (i >= j) break;
            TripleOut tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
            i++;
        }
        size_t left = j + 1;
        size_t right = n - left;
        if (left < right) {
            sort_triple_out(a, left);
            a += left;
            n = right;
        } else {
            sort_triple_out(a + left, right);
            n = left;
        }
    }
    for (size_t i = 1; i < n; i++) {
        TripleOut key = a[i];
        size_t j = i;
        while (j > 0 && triple_lt(&key, &a[j - 1])) {
            a[j] = a[j - 1];
            j--;
        }
        a[j] = key;
    }
}

// ---------------------------------------------------------------------------
// Global Metal pipelines
// ---------------------------------------------------------------------------
static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pso_ac = nil;
static id<MTLComputePipelineState> g_pso_ind = nil;
static id<MTLComputePipelineState> g_pso_mid = nil;
static int g_setup_ok = 0;
static pthread_mutex_t g_init_mu = PTHREAD_MUTEX_INITIALIZER;

static id<MTLComputePipelineState> make_pso(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "triples_gpu: missing kernel %s\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [g_dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "triples_gpu: PSO failed for %s: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
        return nil;
    }
    if ([pso maxTotalThreadsPerThreadgroup] < 256) {
        fprintf(stderr, "triples_gpu: PSO %s maxTotalThreadsPerThreadgroup=%lu < 256\n",
                [name UTF8String], (unsigned long)[pso maxTotalThreadsPerThreadgroup]);
        return nil;
    }
    return pso;
}

int triples_gpu_setup(const char *metal_path) {
    @autoreleasepool {
        pthread_mutex_lock(&g_init_mu);
        if (g_setup_ok) {
            pthread_mutex_unlock(&g_init_mu);
            return 1;
        }
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) {
            fprintf(stderr, "triples_gpu: no Metal device\n");
            pthread_mutex_unlock(&g_init_mu);
            return 0;
        }
        g_queue = [g_dev newCommandQueue];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_path]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            fprintf(stderr, "triples_gpu: cannot read %s: %s\n",
                    metal_path, [[err localizedDescription] UTF8String]);
            pthread_mutex_unlock(&g_init_mu);
            return 0;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "triples_gpu: Metal compile failed: %s\n",
                    [[err localizedDescription] UTF8String]);
            pthread_mutex_unlock(&g_init_mu);
            return 0;
        }
        g_pso_ac  = make_pso(lib, @"find_ac_pairs");
        g_pso_ind = make_pso(lib, @"set_mid_indirect");
        g_pso_mid = make_pso(lib, @"scan_middle");
        g_setup_ok = g_pso_ac && g_pso_ind && g_pso_mid;
        pthread_mutex_unlock(&g_init_mu);
        return g_setup_ok;
    }
}

// ---------------------------------------------------------------------------
// Per-pass context with flat night grids uploaded once to Metal
// ---------------------------------------------------------------------------
typedef struct {
    Det *dets_d;
    int n_dets;

    GridMeta *grids;
    int n_grids, cap_grids;

    int *g_start;
    size_t len_start, cap_start;

    int *g_item;
    size_t len_item, cap_item;

    int *g_area;
    size_t len_area, cap_area;

    id<MTLBuffer> buf_dets;
    id<MTLBuffer> buf_grids;
    id<MTLBuffer> buf_start;
    id<MTLBuffer> buf_item;
    id<MTLBuffer> buf_area;
    int gpu_dirty;

    id<MTLBuffer> buf_pairs, buf_mids, buf_work;
    id<MTLBuffer> buf_ac, buf_out, buf_counters, buf_ind;
    size_t cap_pairs, cap_mids, cap_work, cap_ac, cap_out;
    uint32_t last_n_out;
} TriplesCtx;

static id<MTLBuffer> ensure_buf(__strong id<MTLBuffer> *slot, size_t *cap, size_t need_bytes) {
    if (need_bytes == 0) need_bytes = 64;
    if (*slot && *cap >= need_bytes) return *slot;
    size_t alloc = need_bytes + need_bytes / 4;
    if (alloc < 4096) alloc = 4096;
    if (alloc < need_bytes) alloc = need_bytes;
    id<MTLBuffer> nb = [g_dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
    if (!nb) return nil;
    *slot = nb;
    *cap = alloc;
    return nb;
}

static inline void split_dd(double v, float *hi, float *lo) {
    float h = (float)v;
    *hi = h;
    *lo = (float)(v - (double)h);
}

void *triples_ctx_new(const Det *dets, int n_dets) {
    if (!g_setup_ok) return NULL;
    TriplesCtx *ctx = (TriplesCtx *)calloc(1, sizeof(TriplesCtx));
    if (!ctx) return NULL;
    ctx->n_dets = n_dets;
    ctx->dets_d = (Det *)malloc((size_t)(n_dets > 0 ? n_dets : 1) * sizeof(Det));
    if (!ctx->dets_d) { free(ctx); return NULL; }
    if (n_dets > 0) memcpy(ctx->dets_d, dets, (size_t)n_dets * sizeof(Det));

    size_t bytes = (size_t)(n_dets > 0 ? n_dets : 1) * sizeof(GPUDet);
    ctx->buf_dets = [g_dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    ctx->buf_counters = [g_dev newBufferWithLength:4 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    ctx->buf_ind = [g_dev newBufferWithLength:sizeof(IndirectArgs) options:MTLResourceStorageModeShared];
    if (!ctx->buf_dets || !ctx->buf_counters || !ctx->buf_ind) {
        free(ctx->dets_d);
        ctx->buf_dets = nil; ctx->buf_counters = nil; ctx->buf_ind = nil;
        free(ctx);
        return NULL;
    }
    GPUDet *dg = (GPUDet *)[ctx->buf_dets contents];
    for (int i = 0; i < n_dets; i++) {
        const Det *d = &dets[i];
        split_dd(d->x, &dg[i].x_hi, &dg[i].x_lo);
        split_dd(d->y, &dg[i].y_hi, &dg[i].y_lo);
        split_dd(d->t, &dg[i].t_hi, &dg[i].t_lo);
        split_dd(d->px, &dg[i].px_hi, &dg[i].px_lo);
        split_dd(d->py, &dg[i].py_hi, &dg[i].py_lo);
        dg[i].ex = (float)d->ex;
        dg[i].ey = (float)d->ey;
        dg[i].ez = (float)d->ez;
        dg[i].mag = (float)d->mag;
        dg[i].var = (float)d->var;
        dg[i]._pad = 0.0f;
    }
    ctx->gpu_dirty = 1;
    return ctx;
}

void triples_ctx_free(void *ptr) {
    if (!ptr) return;
    TriplesCtx *ctx = (TriplesCtx *)ptr;
    free(ctx->dets_d);
    free(ctx->grids);
    free(ctx->g_start);
    free(ctx->g_item);
    free(ctx->g_area);
    ctx->buf_dets = nil; ctx->buf_grids = nil; ctx->buf_start = nil;
    ctx->buf_item = nil; ctx->buf_area = nil;
    ctx->buf_pairs = nil; ctx->buf_mids = nil; ctx->buf_work = nil;
    ctx->buf_ac = nil; ctx->buf_out = nil;
    ctx->buf_counters = nil; ctx->buf_ind = nil;
    free(ctx);
}

static int grow_int_vec(int **ptr, size_t *cap, size_t need) {
    if (*cap >= need) return 1;
    size_t nc = *cap ? *cap : 4096;
    while (nc < need) nc *= 2;
    int *np = (int *)realloc(*ptr, nc * sizeof(int));
    if (!np) return 0;
    *ptr = np;
    *cap = nc;
    return 1;
}

int triples_ctx_add_grid(void *ptr, const int *indices, int n, double size) {
    TriplesCtx *ctx = (TriplesCtx *)ptr;
    if (!ctx->dets_d) return -1;
    if (ctx->n_grids >= ctx->cap_grids) {
        int nc = ctx->cap_grids ? ctx->cap_grids * 2 : 256;
        GridMeta *ng = (GridMeta *)realloc(ctx->grids, (size_t)nc * sizeof(GridMeta));
        if (!ng) return -1;
        ctx->grids = ng;
        ctx->cap_grids = nc;
    }

    GridMeta gm;
    memset(&gm, 0, sizeof(gm));
    gm.size = (float)size;
    gm.inv_size = (float)(1.0 / size);
    gm.n = n;
    gm.area_off = -1;
    if (ctx->len_start > (size_t)INT_MAX || ctx->len_item > (size_t)INT_MAX || ctx->len_area > (size_t)INT_MAX) return -1;
    gm.start_off = (int)ctx->len_start;
    gm.item_off = (int)ctx->len_item;
    gm.d0_idx = (n > 0) ? indices[0] : 0;

    if (n == 0) {
        gm.nx = 1; gm.ny = 1;
        if (!grow_int_vec(&ctx->g_start, &ctx->cap_start, ctx->len_start + 3)) return -1;
        memset(ctx->g_start + ctx->len_start, 0, 3 * sizeof(int));
        ctx->len_start += 3;
        ctx->grids[ctx->n_grids] = gm;
        ctx->gpu_dirty = 1;
        return ctx->n_grids++;
    }

    const Det *dets = ctx->dets_d;
    double x0 = 1e30, y0 = 1e30, px0 = 1e30, py0 = 1e30, t0 = 1e30;
    double x1 = -1e30, y1 = -1e30, px1 = -1e30, py1 = -1e30, t1 = -1e30;
    double ex = 0, ey = 0, ez = 0;
    const Det *d0 = &dets[indices[0]];
    for (int i = 0; i < n; i++) {
        const Det *d = &dets[indices[i]];
        x0 = fmin(x0, d->x); x1 = fmax(x1, d->x);
        y0 = fmin(y0, d->y); y1 = fmax(y1, d->y);
        px0 = fmin(px0, d->px); px1 = fmax(px1, d->px);
        py0 = fmin(py0, d->py); py1 = fmax(py1, d->py);
        ex = fmax(ex, fabs(d->ex - d0->ex));
        ey = fmax(ey, fabs(d->ey - d0->ey));
        ez = fmax(ez, fabs(d->ez - d0->ez));
        t0 = fmin(t0, d->t); t1 = fmax(t1, d->t);
    }
    int nx = (int)((x1 - x0) / size) + 1;
    int ny = (int)((y1 - y0) / size) + 1;
    size_t start_len = (size_t)nx * (size_t)ny + 2;
    if (!grow_int_vec(&ctx->g_start, &ctx->cap_start, ctx->len_start + start_len)) return -1;
    if (!grow_int_vec(&ctx->g_item, &ctx->cap_item, ctx->len_item + (size_t)n)) return -1;

    int *st = ctx->g_start + ctx->len_start;
    int *it = ctx->g_item + ctx->len_item;
    memset(st, 0, start_len * sizeof(int));
    int *cell = (int *)malloc((size_t)n * sizeof(int));
    if (!cell) return -1;
    for (int i = 0; i < n; i++) {
        const Det *d = &dets[indices[i]];
        int c = (int)((d->y - y0) / size) * nx + (int)((d->x - x0) / size);
        cell[i] = c;
        st[c + 2]++;
    }
    for (int c = 0; c < nx * ny; c++) st[c + 2] += st[c + 1];
    for (int i = 0; i < n; i++) it[st[cell[i] + 1]++] = indices[i];
    free(cell);

    if (nx >= 16 && ny >= 16) {
        int stride = (nx + 7) / 8 + 1;
        int rows_a = (ny + 7) / 8 + 1;
        size_t alen = (size_t)stride * (size_t)rows_a;
        if (grow_int_vec(&ctx->g_area, &ctx->cap_area, ctx->len_area + alen)) {
            int *area = ctx->g_area + ctx->len_area;
            memset(area, 0, alen * sizeof(int));
            for (int y = 0; y < ny; y++) {
                const int *row = st + y * nx;
                for (int x = 0; x < nx; x += 8) {
                    int endx = x + 8 < nx ? x + 8 : nx;
                    area[(1 + y / 8) * stride + 1 + x / 8] += row[endx] - row[x];
                }
            }
            for (int j = 1; j <= (ny + 7) / 8; j++) {
                for (int i = 1; i < stride; i++) {
                    int *p = area + j * stride + i;
                    *p += p[-1] + p[-stride] - p[-stride - 1];
                }
            }
            gm.area_off = (int)ctx->len_area;
            gm.area_stride = stride;
            ctx->len_area += alen;
        }
    }

    gm.x0 = (float)x0; gm.y0 = (float)y0;
    gm.x1 = (float)x1; gm.y1 = (float)y1;
    gm.px0 = (float)px0; gm.px1 = (float)px1;
    gm.py0 = (float)py0; gm.py1 = (float)py1;
    gm.span = (float)(t1 - t0);
    gm.radius = (float)fmax(fmax(fabs(x0), fabs(x1)), fmax(fabs(y0), fabs(y1)));
    gm.ex = (float)ex; gm.ey = (float)ey; gm.ez = (float)ez;
    gm.nx = nx; gm.ny = ny;

    ctx->len_start += start_len;
    ctx->len_item += (size_t)n;
    ctx->grids[ctx->n_grids] = gm;
    ctx->gpu_dirty = 1;
    return ctx->n_grids++;
}

int triples_ctx_upload(void *ptr) {
    TriplesCtx *ctx = (TriplesCtx *)ptr;
    if (!ctx->gpu_dirty) return 1;
    size_t g_bytes = (size_t)(ctx->n_grids > 0 ? ctx->n_grids : 1) * sizeof(GridMeta);
    size_t s_bytes = (ctx->len_start > 0 ? ctx->len_start : 1) * sizeof(int);
    size_t i_bytes = (ctx->len_item > 0 ? ctx->len_item : 1) * sizeof(int);
    size_t a_bytes = (ctx->len_area > 0 ? ctx->len_area : 1) * sizeof(int);

    ctx->buf_grids = [g_dev newBufferWithLength:g_bytes options:MTLResourceStorageModeShared];
    ctx->buf_start = [g_dev newBufferWithLength:s_bytes options:MTLResourceStorageModeShared];
    ctx->buf_item  = [g_dev newBufferWithLength:i_bytes options:MTLResourceStorageModeShared];
    ctx->buf_area  = [g_dev newBufferWithLength:a_bytes options:MTLResourceStorageModeShared];
    if (!ctx->buf_grids || !ctx->buf_start || !ctx->buf_item || !ctx->buf_area) return 0;

    if (ctx->n_grids > 0) memcpy([ctx->buf_grids contents], ctx->grids, g_bytes);
    if (ctx->len_start > 0) memcpy([ctx->buf_start contents], ctx->g_start, s_bytes);
    if (ctx->len_item > 0) memcpy([ctx->buf_item contents], ctx->g_item, i_bytes);
    if (ctx->len_area > 0) memcpy([ctx->buf_area contents], ctx->g_area, a_bytes);
    free(ctx->dets_d); ctx->dets_d = NULL;
    free(ctx->grids); ctx->grids = NULL; ctx->cap_grids = 0;
    free(ctx->g_start); ctx->g_start = NULL; ctx->cap_start = 0;
    free(ctx->g_item); ctx->g_item = NULL; ctx->cap_item = 0;
    free(ctx->g_area); ctx->g_area = NULL; ctx->cap_area = 0;
    ctx->gpu_dirty = 0;
    return 1;
}

long triples_gpu_run_batch(
    void *ptr,
    const PairDesc *pairs, int n_pairs,
    const int *pair_mids, int n_mids,
    const WorkItem *work, int n_work,
    double gmin, double gmax, int bins,
    double fastest, double tol, double dimmest,
    double east_x, double east_y, double mag_limit,
    int lanes,
    TriplesGpuStats *st
) {
    memset(st, 0, sizeof(*st));
    if (n_pairs <= 0 || n_work <= 0 || bins <= 0 || bins > 16) {
        if (bins > 16) { fprintf(stderr, "triples_gpu: bins=%d exceeds 4-bit pack limit 16\n", bins); st->overflow = 3; }
        return 0;
    }
    TriplesCtx *ctx = (TriplesCtx *)ptr;
    ctx->last_n_out = 0u;
    if (ctx->gpu_dirty && !triples_ctx_upload(ctx)) {
        st->overflow = 3;
        return 0;
    }

    double tp0 = now_sec();
    size_t p_bytes = (size_t)n_pairs * sizeof(PairDesc);
    size_t m_bytes = (size_t)(n_mids > 0 ? n_mids : 1) * sizeof(int);
    size_t w_bytes = (size_t)n_work * sizeof(WorkItem);
    if (!ensure_buf(&ctx->buf_pairs, &ctx->cap_pairs, p_bytes) ||
        !ensure_buf(&ctx->buf_mids, &ctx->cap_mids, m_bytes) ||
        !ensure_buf(&ctx->buf_work, &ctx->cap_work, w_bytes)) {
        st->overflow = 2;
        return 0;
    }
    memcpy([ctx->buf_pairs contents], pairs, p_bytes);
    if (n_mids > 0) memcpy([ctx->buf_mids contents], pair_mids, m_bytes);
    memcpy([ctx->buf_work contents], work, w_bytes);

    if (ctx->cap_ac < 1048576u * sizeof(ACPair)) {
        if (!ensure_buf(&ctx->buf_ac, &ctx->cap_ac, 1048576u * sizeof(ACPair))) {
            st->overflow = 2; return 0;
        }
    }
    if (ctx->cap_out < 1048576u * sizeof(TripleOut)) {
        if (!ensure_buf(&ctx->buf_out, &ctx->cap_out, 1048576u * sizeof(TripleOut))) {
            st->overflow = 2; return 0;
        }
    }
    uint32_t max_ac = (uint32_t)(ctx->cap_ac / sizeof(ACPair));
    uint32_t max_gpu_out = (uint32_t)(ctx->cap_out / sizeof(TripleOut));

    double step_d = (gmax - gmin) / bins;
    int prograde = (east_x != 0.0 || east_y != 0.0) ? 1 : 0;
    if (lanes < 1) lanes = 4;

    TriplesParams tp;
    tp.gmin = (float)gmin;
    tp.gmax = (float)gmax;
    tp.step = (float)step_d;
    tp.fastest = (float)fastest;
    tp.tol = (float)tol;
    tp.dimmest = (float)dimmest;
    tp.east_x = (float)east_x;
    tp.east_y = (float)east_y;
    tp.mag_limit = (float)mag_limit;
    tp.bins = bins;
    tp.prograde = prograde;
    tp.n_work = n_work;
    tp.lanes = lanes;
    tp.max_ac = max_ac;
    tp.max_out = max_gpu_out;
    st->t_prep = now_sec() - tp0;

    double tg0 = now_sec();
    uint32_t n_ac = 0, n_out = 0;
    for (int attempt = 0; attempt < 2; attempt++) {
        uint32_t *ctrs = (uint32_t *)[ctx->buf_counters contents];
        ctrs[0] = 0u;
        ctrs[1] = 0u;
        tp.max_ac = max_ac;
        tp.max_out = max_gpu_out;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:g_pso_ac];
            [enc setBuffer:ctx->buf_dets offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_grids offset:0 atIndex:1];
            [enc setBuffer:ctx->buf_start offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_item offset:0 atIndex:3];
            [enc setBuffer:ctx->buf_pairs offset:0 atIndex:4];
            [enc setBuffer:ctx->buf_work offset:0 atIndex:5];
            [enc setBytes:&tp length:sizeof(tp) atIndex:6];
            [enc setBuffer:ctx->buf_ac offset:0 atIndex:7];
            [enc setBuffer:ctx->buf_counters offset:0 atIndex:8];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_work, (NSUInteger)bins, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:g_pso_ind];
            [enc setBuffer:ctx->buf_counters offset:0 atIndex:0];
            [enc setBytes:&tp length:sizeof(tp) atIndex:1];
            [enc setBuffer:ctx->buf_ind offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:g_pso_mid];
            [enc setBuffer:ctx->buf_dets offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_grids offset:0 atIndex:1];
            [enc setBuffer:ctx->buf_start offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_item offset:0 atIndex:3];
            [enc setBuffer:ctx->buf_area offset:0 atIndex:4];
            [enc setBuffer:ctx->buf_pairs offset:0 atIndex:5];
            [enc setBuffer:ctx->buf_mids offset:0 atIndex:6];
            [enc setBuffer:ctx->buf_ac offset:0 atIndex:7];
            [enc setBytes:&tp length:sizeof(tp) atIndex:8];
            [enc setBuffer:ctx->buf_out offset:0 atIndex:9];
            [enc setBuffer:ctx->buf_counters offset:0 atIndex:10];
            [enc dispatchThreadgroupsWithIndirectBuffer:ctx->buf_ind
                                  indirectBufferOffset:0
                                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "triples_gpu: GPU pipeline failed: %s\n",
                        [[[cb error] localizedDescription] UTF8String]);
                st->overflow = 3;
                trim_slot(&ctx->buf_ac, &ctx->cap_ac);
                trim_slot(&ctx->buf_out, &ctx->cap_out);
                return 0;
            }
        }
        n_ac = ctrs[0];
        n_out = ctrs[1];
        if (n_ac <= max_ac) break;
        if (attempt == 1) {
            st->overflow = 2;
            trim_slot(&ctx->buf_ac, &ctx->cap_ac);
            trim_slot(&ctx->buf_out, &ctx->cap_out);
            return 0;
        }
        if (!ensure_buf(&ctx->buf_ac, &ctx->cap_ac, (size_t)n_ac * sizeof(ACPair))) {
            st->overflow = 2;
            trim_slot(&ctx->buf_ac, &ctx->cap_ac);
            trim_slot(&ctx->buf_out, &ctx->cap_out);
            return 0;
        }
        max_ac = (uint32_t)(ctx->cap_ac / sizeof(ACPair));
    }

    if (n_out > max_gpu_out) {
        if (!ensure_buf(&ctx->buf_out, &ctx->cap_out, (size_t)n_out * sizeof(TripleOut))) {
            st->overflow = 2;
            trim_slot(&ctx->buf_ac, &ctx->cap_ac);
            trim_slot(&ctx->buf_out, &ctx->cap_out);
            return 0;
        }
        max_gpu_out = (uint32_t)(ctx->cap_out / sizeof(TripleOut));
        tp.max_out = max_gpu_out;
        uint32_t *ctrs = (uint32_t *)[ctx->buf_counters contents];
        ctrs[1] = 0u;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_pso_mid];
            [enc setBuffer:ctx->buf_dets offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_grids offset:0 atIndex:1];
            [enc setBuffer:ctx->buf_start offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_item offset:0 atIndex:3];
            [enc setBuffer:ctx->buf_area offset:0 atIndex:4];
            [enc setBuffer:ctx->buf_pairs offset:0 atIndex:5];
            [enc setBuffer:ctx->buf_mids offset:0 atIndex:6];
            [enc setBuffer:ctx->buf_ac offset:0 atIndex:7];
            [enc setBytes:&tp length:sizeof(tp) atIndex:8];
            [enc setBuffer:ctx->buf_out offset:0 atIndex:9];
            [enc setBuffer:ctx->buf_counters offset:0 atIndex:10];
            [enc dispatchThreadgroupsWithIndirectBuffer:ctx->buf_ind
                                  indirectBufferOffset:0
                                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "triples_gpu: retry scan_middle failed: %s\n",
                        [[[cb error] localizedDescription] UTF8String]);
                st->overflow = 3;
                trim_slot(&ctx->buf_ac, &ctx->cap_ac);
                trim_slot(&ctx->buf_out, &ctx->cap_out);
                return 0;
            }
        }
        n_out = ctrs[1];
        if (n_out > max_gpu_out) {
            st->overflow = 2;
            trim_slot(&ctx->buf_ac, &ctx->cap_ac);
            trim_slot(&ctx->buf_out, &ctx->cap_out);
            return 0;
        }
    }
    st->t_gpu = now_sec() - tg0;
    st->n_ac = (long)n_ac;
    st->n_surv = (long)n_out;
    st->n_out = (long)n_out;
    ctx->last_n_out = n_out;
    if (n_out == 0u) {
        trim_slot(&ctx->buf_ac, &ctx->cap_ac);
        trim_slot(&ctx->buf_out, &ctx->cap_out);
    }
    return (long)n_out;
}

int triples_ctx_copy_out(void *ptr, int64_t *out_rows, double *out_g, double *out_w, long n_out) {
    TriplesCtx *ctx = (TriplesCtx *)ptr;
    if (!ctx || n_out < 0 || n_out > (long)ctx->last_n_out) return 0;
    if (n_out > 0) {
        TripleOut *src = (TripleOut *)[ctx->buf_out contents];
        size_t n = (size_t)n_out;
        if (n < 8192) {
            if (n > 1) sort_triple_out(src, n);
            for (size_t i = 0; i < n; i++) {
                size_t f3 = 3 * i;
                out_rows[f3] = (int64_t)src[i].a_det;
                out_rows[f3 + 1] = (int64_t)src[i].b_det;
                out_rows[f3 + 2] = (int64_t)src[i].c_det;
                out_g[i] = (double)src[i].g;
                out_w[i] = (double)src[i].w;
            }
        } else {
            int a_min = src[0].a_det, a_max = src[0].a_det;
            for (size_t i = 1; i < n; i++) {
                int v = src[i].a_det;
                if (v < a_min) a_min = v;
                if (v > a_max) a_max = v;
            }
            TripleOut *tmp = (a_max > a_min) ? (TripleOut *)malloc(n * sizeof(TripleOut)) : NULL;
            if (!tmp) {
                sort_triple_out(src, n);
                for (size_t i = 0; i < n; i++) {
                    size_t f3 = 3 * i;
                    out_rows[f3] = (int64_t)src[i].a_det;
                    out_rows[f3 + 1] = (int64_t)src[i].b_det;
                    out_rows[f3 + 2] = (int64_t)src[i].c_det;
                    out_g[i] = (double)src[i].g;
                    out_w[i] = (double)src[i].w;
                }
            } else {
                uint64_t span = (uint64_t)((int64_t)a_max - (int64_t)a_min) + 1ULL;
                size_t counts[256] = {0};
                size_t starts[256];
                size_t cursor[256];
                for (size_t i = 0; i < n; i++) {
                    uint32_t b = (uint32_t)(((uint64_t)((int64_t)src[i].a_det - (int64_t)a_min) * 256ULL) / span);
                    counts[b]++;
                }
                size_t acc = 0;
                for (int b = 0; b < 256; b++) {
                    starts[b] = acc;
                    cursor[b] = acc;
                    acc += counts[b];
                }
                for (size_t i = 0; i < n; i++) {
                    uint32_t b = (uint32_t)(((uint64_t)((int64_t)src[i].a_det - (int64_t)a_min) * 256ULL) / span);
                    tmp[cursor[b]++] = src[i];
                }
                const size_t *c_starts = starts;
                const size_t *c_counts = counts;
                dispatch_apply(256, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
                    size_t cnt = c_counts[b];
                    if (cnt == 0) return;
                    size_t lo = c_starts[b];
                    TripleOut *seg = tmp + lo;
                    if (cnt > 1) sort_triple_out(seg, cnt);
                    for (size_t i = 0; i < cnt; i++) {
                        size_t idx = lo + i;
                        size_t f3 = 3 * idx;
                        out_rows[f3] = (int64_t)seg[i].a_det;
                        out_rows[f3 + 1] = (int64_t)seg[i].b_det;
                        out_rows[f3 + 2] = (int64_t)seg[i].c_det;
                        out_g[idx] = (double)seg[i].g;
                        out_w[idx] = (double)seg[i].w;
                    }
                });
                free(tmp);
            }
        }
    }
    ctx->last_n_out = 0u;
    trim_slot(&ctx->buf_ac, &ctx->cap_ac);
    trim_slot(&ctx->buf_out, &ctx->cap_out);
    return 1;
}
