// Full-GPU Metal backend for scripts/south/doublets.py.
// Emits HLQuadF directly on Metal with Gram-Schmidt fit5, async per-w double-buffering,
// dynamic vg_start grow-and-retry, 1.25x buffer growth, and oversized trim.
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

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int g_profile = -1;

static inline int prof_enabled(void) {
    if (g_profile < 0) {
        const char *env = getenv("DOUBLETS_GPU_PROFILE");
        g_profile = (env != NULL && env[0] == '1') ? 1 : 0;
    }
    return g_profile;
}

static inline double cb_gpu_sec(id<MTLCommandBuffer> cb) {
    double dt = [cb GPUEndTime] - [cb GPUStartTime];
    return dt > 0.0 ? dt : 0.0;
}

#define AS 206264.80624709636
#define MU_TOT 0.00029630927493122773
#define MAX_DIM 512
#define NC_MAX ((MAX_DIM + 1) * (MAX_DIM + 1)) // 263,169
#define NUM_BLOCKS ((NC_MAX + 1023) / 1024)    // 257
#define DENSE_MIN 48
#define INIT_MAX_DENSE 16384u                  // initial vg_start cap, grown on retry if exceeded
#define TRIM_BYTES (64u << 20)                 // release >64 MB scratch after each g-group

typedef struct {
    double x, y, t, t2, t3, px, py, mag, var;
    int night, season;
    uint8_t first;
} HLDet;

typedef struct {
    int rows[4];
    double state[6];
} HLQuad;

typedef struct {
    int r0, r1, r2, r3;
    float a, b, vx, vy, g, w;
} HLQuadF;

typedef struct {
    long doublets;
    long kd_pairs;
    long lin_ok;
    int overflow;
} HLStats;

typedef struct {
    float u0, v0, mag, var;
    int night, season;
    uint32_t first;
} GPUDetStatic;

typedef struct {
    float x0, y0, inv_cell;
    int nx, ny, start_off, item_off, b0;
} NightGridMeta;

typedef struct {
    int b;
    float rad_f, rad2_f;
    uint32_t is_new;
} NightPair;

typedef struct {
    int i, j;
} RawDoub;

typedef struct {
    float uw_hi, uw_lo, vw_hi, vw_lo, tw_hi, tw_lo;
    float mag, var, f, gs, px, py, rx, ry;
    int night;
} GPUDetW;

typedef struct {
    float ap, bp, vxp, vyp, mp;
    int q0, q1;
    uint32_t old_flag;
} S1DoubF;

typedef struct {
    float a0, b0, vx, vy, mag;
    int i, j;
} SDoubF;

typedef struct {
    float x0, y0, inv_cell;
    int nx, ny, nc, n2, sub_n, stride;
    float vg_scale;
} GridMeta;

typedef struct {
    uint32_t tg_x, tg_y, tg_z;
} IndirectArgs;

typedef struct {
    int n_dets;
    uint32_t max_raw;
    float mag_chi_f;
} Phase1Params;

typedef struct {
    int count;
    int raw_off;
    float v_lim2_f;
    float prev_max;
} BuildParams;

typedef struct {
    int count;
    int n_seasons;
    float v_lim2_f;
    float prev_max;
    float x0, y0, inv_sx, inv_sy;
} S1BinParams;

typedef struct {
    int num_tgs;
    float cell_size;
    float v_lim;
    int sub_n;
    int max_dim;
} GridMetaParams;

typedef struct {
    float r_pos_f, r_vel_f, r_mag_f;
    float r_vel_pad;
    float mag_chi_f;
    float inv_T, w0;
    float gmin_f, gmax_f, rms2_f, mu_tot, prev_max;
    int has_new_s2, s2_idx;
    uint32_t max_out;
} ScanParams;

typedef struct {
    double x0, y0, inv_cell;
    int nx, ny;
    int *start, *item;
} Grid2D;

static inline int clip_int(int v, int n) {
    return v < 0 ? 0 : (v >= n ? n - 1 : v);
}

static int cmp_quad(const void *pa, const void *pb) {
    const HLQuad *a = (const HLQuad *)pa;
    const HLQuad *b = (const HLQuad *)pb;
    for (int i = 0; i < 4; i++) {
        if (a->rows[i] != b->rows[i]) return a->rows[i] < b->rows[i] ? -1 : 1;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Global Metal pipelines
// ---------------------------------------------------------------------------
static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pso_p1_scan = nil;
static id<MTLComputePipelineState> g_pso_p1_scatter = nil;
static id<MTLComputePipelineState> g_pso_s1_count = nil;
static id<MTLComputePipelineState> g_pso_s1_prefix = nil;
static id<MTLComputePipelineState> g_pso_s1_scatter = nil;
static id<MTLComputePipelineState> g_pso_s1_ind = nil;
static id<MTLComputePipelineState> g_pso_s2_eval = nil;
static id<MTLComputePipelineState> g_pso_s2_meta = nil;
static id<MTLComputePipelineState> g_pso_g2_hist = nil;
static id<MTLComputePipelineState> g_pso_g2_scan1 = nil;
static id<MTLComputePipelineState> g_pso_g2_scan2 = nil;
static id<MTLComputePipelineState> g_pso_g2_scan3 = nil;
static id<MTLComputePipelineState> g_pso_vg_ind = nil;
static id<MTLComputePipelineState> g_pso_g2_scatter = nil;
static id<MTLComputePipelineState> g_pso_vg_sort = nil;
static id<MTLComputePipelineState> g_pso_scan_s1 = nil;
static int g_setup_ok = 0;
static pthread_mutex_t g_init_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    id<MTLBuffer> dets_static, ng_meta, ng_start, ng_item;
    id<MTLBuffer> pairs, pair_lo, pair_hi;
    id<MTLBuffer> raw_tmp, raw_by_season;
    id<MTLBuffer> season_cnt, season_flags, season_cur, total_raw;
    id<MTLBuffer> dets_w[2], first_arr, night_day;
    id<MTLBuffer> s1_buf, s1_hist, s1_cursor, s1_season_off, s1_indirect;
    id<MTLBuffer> s2_tmp, s2_arr, cid, tg_bbox, grid_meta;
    id<MTLBuffer> g2_count, g2_start, g2_cursor, block_sums;
    id<MTLBuffer> vg_where, dense_cells, vg_start;
    id<MTLBuffer> counters, indirect_args, out_gpu, out_counter;
    size_t cap_ds, cap_ngm, cap_ngs, cap_ngi;
    size_t cap_pairs, cap_plo, cap_phi;
    size_t cap_raw_tmp, cap_raw_s, cap_sc, cap_sf, cap_scur;
    size_t cap_dw[2], cap_first, cap_nd;
    size_t cap_s1, cap_s1h, cap_s1c, cap_s1o, cap_s2t, cap_s2a, cap_cid, cap_bb;
    size_t cap_vgs, cap_dc, cap_out;
    float dw_bbox[2][4];
} DoubletsGpuCtx;

void doublets_gpu_ctx_free(void *ptr);

void *doublets_gpu_ctx_new(void) {
    if (!g_setup_ok) return NULL;
    DoubletsGpuCtx *b = (DoubletsGpuCtx *)calloc(1, sizeof(DoubletsGpuCtx));
    if (!b) return NULL;
    size_t nc_bytes = (size_t)(NC_MAX + 2) * sizeof(uint32_t);
    b->total_raw = [g_dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
    b->grid_meta = [g_dev newBufferWithLength:sizeof(GridMeta) options:MTLResourceStorageModeShared];
    b->g2_count = [g_dev newBufferWithLength:nc_bytes options:MTLResourceStorageModeShared];
    b->g2_start = [g_dev newBufferWithLength:nc_bytes options:MTLResourceStorageModeShared];
    b->g2_cursor = [g_dev newBufferWithLength:nc_bytes options:MTLResourceStorageModeShared];
    b->block_sums = [g_dev newBufferWithLength:(size_t)(NUM_BLOCKS + 4) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    b->vg_where = [g_dev newBufferWithLength:nc_bytes options:MTLResourceStorageModeShared];
    b->counters = [g_dev newBufferWithLength:4 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    b->out_counter = [g_dev newBufferWithLength:2 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    b->indirect_args = [g_dev newBufferWithLength:sizeof(IndirectArgs) options:MTLResourceStorageModeShared];
    b->s1_indirect = [g_dev newBufferWithLength:sizeof(IndirectArgs) options:MTLResourceStorageModeShared];
    if (!b->total_raw || !b->grid_meta || !b->g2_count || !b->g2_start ||
        !b->g2_cursor || !b->block_sums || !b->vg_where ||
        !b->counters || !b->out_counter || !b->indirect_args || !b->s1_indirect) {
        doublets_gpu_ctx_free(b);
        return NULL;
    }
    return b;
}

static void trim_slot(__strong id<MTLBuffer> *slot, size_t *cap) {
    if (*cap > TRIM_BYTES) {
        *slot = nil;
        *cap = 0;
    }
}

void doublets_gpu_ctx_free(void *ptr) {
    if (!ptr) return;
    DoubletsGpuCtx *b = (DoubletsGpuCtx *)ptr;
    b->dets_static = nil; b->ng_meta = nil; b->ng_start = nil; b->ng_item = nil;
    b->pairs = nil; b->pair_lo = nil; b->pair_hi = nil;
    b->raw_tmp = nil; b->raw_by_season = nil;
    b->season_cnt = nil; b->season_flags = nil; b->season_cur = nil; b->total_raw = nil;
    b->dets_w[0] = nil; b->dets_w[1] = nil; b->first_arr = nil; b->night_day = nil;
    b->s1_buf = nil; b->s1_hist = nil; b->s1_cursor = nil; b->s1_season_off = nil; b->s1_indirect = nil;
    b->s2_tmp = nil; b->s2_arr = nil; b->cid = nil; b->tg_bbox = nil; b->grid_meta = nil;
    b->g2_count = nil; b->g2_start = nil; b->g2_cursor = nil; b->block_sums = nil;
    b->vg_where = nil; b->dense_cells = nil; b->vg_start = nil;
    b->counters = nil; b->out_counter = nil; b->indirect_args = nil; b->out_gpu = nil;
    free(b);
}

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

static id<MTLComputePipelineState> make_pso(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "doublets_gpu: missing kernel %s\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [g_dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "doublets_gpu: PSO failed for %s: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
        return nil;
    }
    if ([pso maxTotalThreadsPerThreadgroup] < 256) {
        fprintf(stderr, "doublets_gpu: PSO %s maxTotalThreadsPerThreadgroup=%lu < 256\n",
                [name UTF8String], (unsigned long)[pso maxTotalThreadsPerThreadgroup]);
        return nil;
    }
    return pso;
}

int gpu_setup(const char *metal_path) {
    @autoreleasepool {
        pthread_mutex_lock(&g_init_mu);
        if (g_setup_ok) {
            pthread_mutex_unlock(&g_init_mu);
            return 1;
        }
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) {
            fprintf(stderr, "doublets_gpu: no Metal device\n");
            pthread_mutex_unlock(&g_init_mu);
            return 0;
        }
        g_queue = [g_dev newCommandQueue];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_path]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            fprintf(stderr, "doublets_gpu: cannot read %s: %s\n",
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
            fprintf(stderr, "doublets_gpu: Metal compile failed: %s\n",
                    [[err localizedDescription] UTF8String]);
            pthread_mutex_unlock(&g_init_mu);
            return 0;
        }
        g_pso_p1_scan    = make_pso(lib, @"phase1_scan");
        g_pso_p1_scatter = make_pso(lib, @"phase1_scatter");
        g_pso_s1_count   = make_pso(lib, @"build_s1_count");
        g_pso_s1_prefix  = make_pso(lib, @"s1_prefix");
        g_pso_s1_scatter = make_pso(lib, @"build_s1_scatter");
        g_pso_s1_ind     = make_pso(lib, @"set_s1_indirect");
        g_pso_s2_eval    = make_pso(lib, @"s2_eval");
        g_pso_s2_meta    = make_pso(lib, @"s2_grid_meta");
        g_pso_g2_hist    = make_pso(lib, @"g2_hist");
        g_pso_g2_scan1   = make_pso(lib, @"g2_scan_1");
        g_pso_g2_scan2   = make_pso(lib, @"g2_scan_2");
        g_pso_g2_scan3   = make_pso(lib, @"g2_scan_3");
        g_pso_vg_ind     = make_pso(lib, @"set_vg_indirect");
        g_pso_g2_scatter = make_pso(lib, @"g2_scatter");
        g_pso_vg_sort    = make_pso(lib, @"vg_sort_dense");
        g_pso_scan_s1    = make_pso(lib, @"scan_s1");
        g_setup_ok = g_pso_p1_scan && g_pso_p1_scatter &&
                     g_pso_s1_count && g_pso_s1_prefix && g_pso_s1_scatter && g_pso_s1_ind &&
                     g_pso_s2_eval && g_pso_s2_meta && g_pso_g2_hist &&
                     g_pso_g2_scan1 && g_pso_g2_scan2 && g_pso_g2_scan3 &&
                     g_pso_vg_ind && g_pso_g2_scatter && g_pso_vg_sort && g_pso_scan_s1;
        pthread_mutex_unlock(&g_init_mu);
        return g_setup_ok;
    }
}

static Grid2D build_grid(const double *xs, const double *ys, int n, double cell, int max_dim) {
    Grid2D g = {0, 0, 1.0, 1, 1, NULL, NULL};
    if (n <= 0) {
        g.start = (int *)calloc(2, sizeof(int));
        g.item = (int *)malloc(sizeof(int));
        return g;
    }
    double x0 = xs[0], x1 = xs[0], y0 = ys[0], y1 = ys[0];
    for (int i = 1; i < n; i++) {
        if (xs[i] < x0) x0 = xs[i];
        if (xs[i] > x1) x1 = xs[i];
        if (ys[i] < y0) y0 = ys[i];
        if (ys[i] > y1) y1 = ys[i];
    }
    double span_x = x1 - x0, span_y = y1 - y0;
    double max_span = fmax(span_x, span_y);
    if (cell <= 0.0) cell = 1e-3;
    if (max_span / cell > max_dim) cell = max_span / (double)max_dim;
    g.x0 = x0;
    g.y0 = y0;
    g.inv_cell = 1.0 / cell;
    g.nx = (int)(span_x * g.inv_cell) + 1;
    g.ny = (int)(span_y * g.inv_cell) + 1;
    if (g.nx > max_dim + 1) g.nx = max_dim + 1;
    if (g.ny > max_dim + 1) g.ny = max_dim + 1;

    size_t nc = (size_t)g.nx * (size_t)g.ny;
    g.start = (int *)calloc(nc + 2, sizeof(int));
    g.item = (int *)malloc((size_t)n * sizeof(int));
    int *cid = (int *)malloc((size_t)n * sizeof(int));
    if (!g.start || !g.item || !cid) {
        free(cid); free(g.start); free(g.item);
        return (Grid2D){0};
    }
    for (int i = 0; i < n; i++) {
        int ix = clip_int((int)((xs[i] - x0) * g.inv_cell), g.nx);
        int iy = clip_int((int)((ys[i] - y0) * g.inv_cell), g.ny);
        int c = iy * g.nx + ix;
        cid[i] = c;
        g.start[c + 2]++;
    }
    for (size_t c = 0; c < nc; c++) g.start[c + 2] += g.start[c + 1];
    for (int i = 0; i < n; i++) g.item[g.start[cid[i] + 1]++] = i;
    free(cid);
    return g;
}

static void free_grid(Grid2D *g) {
    free(g->start);
    free(g->item);
    g->start = NULL;
    g->item = NULL;
}

static void fill_dets_w(const HLDet *dets, int n_dets, double g, double u, double w, double inv_T, GPUDetW *dw, float bbox[4]) {
    float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
    for (int i = 0; i < n_dets; i++) {
        const HLDet *d = &dets[i];
        double f = 1.0 - 0.5 * u * d->t2 + 0.5 * u * w * d->t3;
        double gf = d->t - (1.0 / 6.0) * u * d->t3;
        double inv_f = 1.0 / f;
        double fw = f + w * gf;
        double sc = fw * inv_f;
        double gif = g * inv_f;
        double uwi = d->x * sc + gif * d->px;
        double vwi = d->y * sc + gif * d->py;
        double twi = gf * inv_f;
        float uwh = (float)uwi, vwh = (float)vwi, twh = (float)twi;
        if (uwh < x0) x0 = uwh;
        if (uwh > x1) x1 = uwh;
        if (vwh < y0) y0 = vwh;
        if (vwh > y1) y1 = vwh;
        dw[i] = (GPUDetW){
            uwh, (float)(uwi - (double)uwh),
            vwh, (float)(vwi - (double)vwh),
            twh, (float)(twi - (double)twh),
            (float)d->mag, (float)d->var,
            (float)f, (float)(gf * inv_T),
            (float)(-d->px), (float)(-d->py),
            (float)(d->x * fw), (float)(d->y * fw),
            d->night
        };
    }
    bbox[0] = x0; bbox[1] = x1; bbox[2] = y0; bbox[3] = y1;
}

void hl_run_g_group_gpu(
    void *ctx_ptr,
    const HLDet *dets, int n_dets,
    const int *night_start, int n_nights,
    const double *night_day, const int *night_season, int n_seasons,
    double g, double step_g, const double *w_mids, int nw,
    double dt_max, double previous_max, double r_pos, double r_vel, double r_mag,
    double mag_chi, double max_rms_rad, double gmin, double gmax,
    HLQuad *out, long max_out, HLStats *st
) {
    memset(st, 0, sizeof(*st));
    if (n_dets < 4 || n_nights < 4 || n_seasons < 2) return;
    if (!ctx_ptr || !g_pso_scan_s1) { st->overflow = 3; return; }

    DoubletsGpuCtx *tb = (DoubletsGpuCtx *)ctx_ptr;
    const int prof = prof_enabled();
    double t_cpu_grid = 0.0, t_cpu_fill = 0.0, t_cpu_qsort = 0.0;
    double t_gpu_p1 = 0.0, t_gpu_p1s = 0.0, t_gpu_s1 = 0.0;
    double t_gpu_s2e = 0.0, t_gpu_g2p = 0.0, t_gpu_g2s = 0.0, t_gpu_vg = 0.0, t_gpu_scan = 0.0;
    double t_grid0 = prof ? now_sec() : 0.0;
    double vmax = sqrt(2.0 * MU_TOT) * pow(g, 1.5);
    double u = MU_TOT * g * g * g;
    float mag_chi_f = (float)(mag_chi * 1.0005 + 1e-5);

    double *U0 = NULL, *V0 = NULL;
    Grid2D *ngrid = NULL;
    int *season_off = NULL;
    int *has_new = NULL, *owned = NULL;
    long *slice_start = NULL;

    U0 = (double *)malloc((size_t)n_dets * sizeof(double));
    V0 = (double *)malloc((size_t)n_dets * sizeof(double));
    ngrid = (Grid2D *)calloc((size_t)n_nights, sizeof(Grid2D));
    season_off = (int *)calloc((size_t)n_seasons + 1, sizeof(int));
    has_new = (int *)calloc((size_t)n_seasons, sizeof(int));
    owned = (int *)calloc((size_t)n_seasons, sizeof(int));
    if (!U0 || !V0 || !ngrid || !season_off || !has_new || !owned) {
        st->overflow = 2;
        goto cleanup;
    }

    if (!ensure_buf(&tb->dets_static, &tb->cap_ds, (size_t)n_dets * sizeof(GPUDetStatic)) ||
        !ensure_buf(&tb->ng_meta, &tb->cap_ngm, (size_t)n_nights * sizeof(NightGridMeta)) ||
        !ensure_buf(&tb->pair_lo, &tb->cap_plo, (size_t)n_nights * sizeof(int)) ||
        !ensure_buf(&tb->pair_hi, &tb->cap_phi, (size_t)n_nights * sizeof(int)) ||
        !ensure_buf(&tb->season_cnt, &tb->cap_sc, (size_t)n_seasons * sizeof(uint32_t)) ||
        !ensure_buf(&tb->season_flags, &tb->cap_sf, (size_t)n_seasons * sizeof(uint32_t)) ||
        !ensure_buf(&tb->season_cur, &tb->cap_scur, (size_t)n_seasons * sizeof(uint32_t))) {
        st->overflow = 2;
        goto cleanup;
    }

    GPUDetStatic *ds = (GPUDetStatic *)[tb->dets_static contents];
    for (int i = 0; i < n_dets; i++) {
        double f0 = 1.0 - 0.5 * u * dets[i].t2;
        double gif = g / f0;
        U0[i] = dets[i].x + gif * dets[i].px;
        V0[i] = dets[i].y + gif * dets[i].py;
        ds[i] = (GPUDetStatic){
            (float)U0[i], (float)V0[i], (float)dets[i].mag, (float)dets[i].var,
            dets[i].night, dets[i].season, (uint32_t)dets[i].first
        };
    }

    double cell_n = fmax(180.0 / AS, 0.5 * vmax * dt_max);
    size_t tot_ng_start = 0, tot_ng_item = 0;
    for (int ni = 0; ni < n_nights; ni++) {
        int lo = night_start[ni], hi = night_start[ni + 1];
        int cnt = hi - lo;
        ngrid[ni] = build_grid(U0 + lo, V0 + lo, cnt, cell_n, 1024);
        if (!ngrid[ni].start || !ngrid[ni].item) {
            st->overflow = 2;
            goto cleanup;
        }
        tot_ng_start += (size_t)ngrid[ni].nx * (size_t)ngrid[ni].ny + 2;
        tot_ng_item += (size_t)cnt;
    }
    free(U0); free(V0);
    U0 = NULL; V0 = NULL;

    if (!ensure_buf(&tb->ng_start, &tb->cap_ngs, tot_ng_start * sizeof(int)) ||
        !ensure_buf(&tb->ng_item, &tb->cap_ngi, tot_ng_item * sizeof(int))) {
        st->overflow = 2;
        goto cleanup;
    }

    NightGridMeta *ngm = (NightGridMeta *)[tb->ng_meta contents];
    int *ngs_flat = (int *)[tb->ng_start contents];
    int *ngi_flat = (int *)[tb->ng_item contents];
    size_t off_s = 0, off_i = 0;
    for (int ni = 0; ni < n_nights; ni++) {
        int lo = night_start[ni], hi = night_start[ni + 1];
        int cnt = hi - lo;
        size_t ns_len = (size_t)ngrid[ni].nx * (size_t)ngrid[ni].ny + 2;
        memcpy(ngs_flat + off_s, ngrid[ni].start, ns_len * sizeof(int));
        if (cnt > 0) memcpy(ngi_flat + off_i, ngrid[ni].item, (size_t)cnt * sizeof(int));
        ngm[ni] = (NightGridMeta){
            (float)ngrid[ni].x0, (float)ngrid[ni].y0, (float)ngrid[ni].inv_cell,
            ngrid[ni].nx, ngrid[ni].ny, (int)off_s, (int)off_i, lo
        };
        off_s += ns_len;
        off_i += (size_t)cnt;
        free_grid(&ngrid[ni]);
    }
    free(ngrid);
    ngrid = NULL;

    int n_pairs = 0;
    for (int a = 0; a < n_nights; a++) {
        int sa = night_season[a];
        for (int b = a + 1; b < n_nights; b++) {
            if (night_season[b] != sa) break;
            double dt_n = night_day[b] - night_day[a];
            if (dt_n < 1.0) continue;
            if (dt_n > dt_max) break;
            n_pairs++;
        }
    }
    if (n_pairs == 0) goto cleanup;

    if (!ensure_buf(&tb->pairs, &tb->cap_pairs, (size_t)n_pairs * sizeof(NightPair))) {
        st->overflow = 2;
        goto cleanup;
    }
    NightPair *pairs_arr = (NightPair *)[tb->pairs contents];
    int *plo_arr = (int *)[tb->pair_lo contents];
    int *phi_arr = (int *)[tb->pair_hi contents];
    int pidx = 0;
    for (int a = 0; a < n_nights; a++) {
        plo_arr[a] = pidx;
        int sa = night_season[a];
        for (int b = a + 1; b < n_nights; b++) {
            if (night_season[b] != sa) break;
            double dt_n = night_day[b] - night_day[a];
            if (dt_n < 1.0) continue;
            if (dt_n > dt_max) break;
            double rad = 1.15 * vmax * (dt_n + 1.0) + (step_g * 0.0175 * dt_n) + 15.0 / AS;
            double rad_pad = rad * (1.0 + 1e-4) + 1e-6;
            pairs_arr[pidx++] = (NightPair){
                b, (float)rad_pad, (float)(rad_pad * rad_pad), (dt_n > previous_max) ? 1u : 0u
            };
        }
        phi_arr[a] = pidx;
    }
    if (prof) t_cpu_grid += now_sec() - t_grid0;

    uint32_t max_raw = (uint32_t)(tb->cap_raw_tmp / sizeof(RawDoub));
    if (max_raw < 1048576u) {
        if (!ensure_buf(&tb->raw_tmp, &tb->cap_raw_tmp, 1048576u * sizeof(RawDoub))) {
            st->overflow = 2;
            goto cleanup;
        }
        max_raw = (uint32_t)(tb->cap_raw_tmp / sizeof(RawDoub));
    }

    uint32_t total_raw = 0;
    for (int attempt = 0; attempt < 2; attempt++) {
        *(uint32_t *)[tb->total_raw contents] = 0u;
        memset([tb->season_cnt contents], 0, (size_t)n_seasons * sizeof(uint32_t));
        memset([tb->season_flags contents], 0, (size_t)n_seasons * sizeof(uint32_t));
        Phase1Params p1 = { n_dets, max_raw, mag_chi_f };
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_pso_p1_scan];
            [enc setBuffer:tb->dets_static offset:0 atIndex:0];
            [enc setBuffer:tb->ng_meta offset:0 atIndex:1];
            [enc setBuffer:tb->ng_start offset:0 atIndex:2];
            [enc setBuffer:tb->ng_item offset:0 atIndex:3];
            [enc setBuffer:tb->pairs offset:0 atIndex:4];
            [enc setBuffer:tb->pair_lo offset:0 atIndex:5];
            [enc setBuffer:tb->pair_hi offset:0 atIndex:6];
            [enc setBytes:&p1 length:sizeof(p1) atIndex:7];
            [enc setBuffer:tb->raw_tmp offset:0 atIndex:8];
            [enc setBuffer:tb->total_raw offset:0 atIndex:9];
            [enc setBuffer:tb->season_cnt offset:0 atIndex:10];
            [enc setBuffer:tb->season_flags offset:0 atIndex:11];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_dets, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "doublets_gpu: phase1_scan failed at g=%.6f: %s\n",
                        g, [[[cb error] localizedDescription] UTF8String]);
                st->overflow = 3;
                goto cleanup;
            }
            if (prof) t_gpu_p1 += cb_gpu_sec(cb);
        }
        total_raw = *(uint32_t *)[tb->total_raw contents];
        if (total_raw <= max_raw) break;
        if (attempt == 1) { st->overflow = 2; goto cleanup; }
        if (!ensure_buf(&tb->raw_tmp, &tb->cap_raw_tmp, (size_t)total_raw * sizeof(RawDoub))) {
            st->overflow = 2;
            goto cleanup;
        }
        max_raw = (uint32_t)(tb->cap_raw_tmp / sizeof(RawDoub));
    }

    st->doublets = (long)total_raw;
    if (total_raw == 0) goto cleanup;

    uint32_t *scnt = (uint32_t *)[tb->season_cnt contents];
    uint32_t *sflg = (uint32_t *)[tb->season_flags contents];
    uint32_t *scur = (uint32_t *)[tb->season_cur contents];
    int active_s = 0;
    season_off[0] = 0;
    for (int s = 0; s < n_seasons; s++) {
        scur[s] = (uint32_t)season_off[s];
        season_off[s + 1] = season_off[s] + (int)scnt[s];
        owned[s] = (int)(sflg[s] & 3u);
        has_new[s] = (int)((sflg[s] >> 2) & 1u);
        if (scnt[s] > 0) active_s++;
    }
    if (active_s < 2) goto cleanup;

    if (!ensure_buf(&tb->raw_by_season, &tb->cap_raw_s, (size_t)total_raw * sizeof(RawDoub))) {
        st->overflow = 2;
        goto cleanup;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_p1_scatter];
        [enc setBuffer:tb->dets_static offset:0 atIndex:0];
        [enc setBuffer:tb->raw_tmp offset:0 atIndex:1];
        [enc setBytes:&total_raw length:sizeof(total_raw) atIndex:2];
        [enc setBuffer:tb->season_cur offset:0 atIndex:3];
        [enc setBuffer:tb->raw_by_season offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)total_raw, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "doublets_gpu: phase1_scatter failed at g=%.6f: %s\n",
                    g, [[[cb error] localizedDescription] UTF8String]);
            st->overflow = 3;
            goto cleanup;
        }
        if (prof) t_gpu_p1s += cb_gpu_sec(cb);
    }

    double half_span = 1.0;
    for (int i = 0; i < n_dets; i++) {
        double at = fabs(dets[i].t);
        if (at > half_span) half_span = at;
    }
    double inv_T = 1.0 / half_span;

    int n_s1_total = season_off[n_seasons - 1];
    int max_s2_raw = 0;
    for (int s2 = 1; s2 < n_seasons; s2++) {
        int c = season_off[s2 + 1] - season_off[s2];
        if (c > max_s2_raw) max_s2_raw = c;
    }
    if (n_s1_total == 0 || max_s2_raw == 0) goto cleanup;

    int max_tgs = (max_s2_raw + 255) / 256;
    size_t s1_hist_bytes = (size_t)n_seasons * 2048u * sizeof(uint32_t);
    if (!ensure_buf(&tb->dets_w[0], &tb->cap_dw[0], (size_t)n_dets * sizeof(GPUDetW)) ||
        !ensure_buf(&tb->dets_w[1], &tb->cap_dw[1], (size_t)n_dets * sizeof(GPUDetW)) ||
        !ensure_buf(&tb->first_arr, &tb->cap_first, (size_t)n_dets * sizeof(uint32_t)) ||
        !ensure_buf(&tb->night_day, &tb->cap_nd, (size_t)n_nights * sizeof(float)) ||
        !ensure_buf(&tb->s1_buf, &tb->cap_s1, (size_t)n_s1_total * sizeof(S1DoubF)) ||
        !ensure_buf(&tb->s1_hist, &tb->cap_s1h, s1_hist_bytes) ||
        !ensure_buf(&tb->s1_cursor, &tb->cap_s1c, s1_hist_bytes) ||
        !ensure_buf(&tb->s1_season_off, &tb->cap_s1o, (size_t)(n_seasons + 2) * sizeof(uint32_t)) ||
        !ensure_buf(&tb->s2_tmp, &tb->cap_s2t, (size_t)max_s2_raw * sizeof(SDoubF)) ||
        !ensure_buf(&tb->s2_arr, &tb->cap_s2a, (size_t)max_s2_raw * sizeof(SDoubF)) ||
        !ensure_buf(&tb->cid, &tb->cap_cid, (size_t)max_s2_raw * sizeof(int)) ||
        !ensure_buf(&tb->tg_bbox, &tb->cap_bb, (size_t)max_tgs * 4 * sizeof(float))) {
        st->overflow = 2;
        goto cleanup;
    }

    uint32_t *first_gpu = (uint32_t *)[tb->first_arr contents];
    for (int i = 0; i < n_dets; i++) first_gpu[i] = (uint32_t)dets[i].first;
    double nd0 = night_day[0];
    float *nd_gpu = (float *)[tb->night_day contents];
    for (int ni = 0; ni < n_nights; ni++) nd_gpu[ni] = (float)(night_day[ni] - nd0);

    double v_lim = 1.18 * vmax + 0.45 / AS;
    double v_lim2 = v_lim * v_lim;
    float v_lim2_f = (float)(v_lim2 * 1.0005);

    // Wider spatial cells cut the number of grid lookups on the longer pass.
    // A finer velocity index keeps crowded cells cheap. ScanParams still sets the exact cuts.
    double cell_size = previous_max > 0 ? 2 * r_pos : r_pos;
    double velocity_cell = previous_max > 0 ? r_vel : 1.5 * r_vel;
    int sub_n = (int)ceil(2.0 * v_lim / fmax(velocity_cell, 1e-12));
    if (sub_n < 8) sub_n = 8;
    if (sub_n > 32) sub_n = 32;
    int vg_stride = sub_n * sub_n + 1;
    size_t full_max_dense = (size_t)(max_s2_raw / DENSE_MIN + 1);
    if (full_max_dense > (size_t)NC_MAX) full_max_dense = (size_t)NC_MAX;
    size_t max_dense = full_max_dense;
    if (max_dense > (size_t)INIT_MAX_DENSE) max_dense = (size_t)INIT_MAX_DENSE;
    size_t vgs_need = (max_dense * (size_t)vg_stride + 2) * sizeof(int);
    if (!ensure_buf(&tb->vg_start, &tb->cap_vgs, vgs_need) ||
        !ensure_buf(&tb->dense_cells, &tb->cap_dc, (max_dense + 4) * sizeof(uint32_t))) {
        st->overflow = 2;
        goto cleanup;
    }
    uint32_t max_dense_u = (uint32_t)max_dense;

    uint32_t max_out_gpu = (uint32_t)(tb->cap_out / sizeof(HLQuadF));
    if (max_out_gpu < 1048576u) {
        if (!ensure_buf(&tb->out_gpu, &tb->cap_out, 1048576u * sizeof(HLQuadF))) {
            st->overflow = 2;
            goto cleanup;
        }
        max_out_gpu = (uint32_t)(tb->cap_out / sizeof(HLQuadF));
    }

    float r_pos_f = (float)(r_pos * (1.0 + 1e-5) + 1e-6);
    float r_vel_f = (float)(r_vel * (1.0 + 1e-4) + 1e-9);
    float r_mag_f = (float)(r_mag + 1e-4);
    float r_vel_pad_f = (float)(r_vel * (1.0 + 1e-4) + v_lim * 1e-6 + 1e-9);
    float gmin_f = (float)(gmin / 1.16);
    float gmax_f = (float)(gmax / 0.84);
    float rms2_f = (float)pow(max_rms_rad * 1.02, 2.0);
    size_t nc_clear_bytes = (size_t)(NC_MAX + 2) * sizeof(uint32_t);
    long emitted = 0;
    slice_start = calloc((size_t)nw + 1, sizeof(*slice_start));
    if (!slice_start) { st->overflow = 2; goto cleanup; }

    // Pre-fill w=0 buffer before loop (double-buffered across w slices).
    double tf0 = prof ? now_sec() : 0.0;
    fill_dets_w(dets, n_dets, g, u, w_mids[0], inv_T, (GPUDetW *)[tb->dets_w[0] contents], tb->dw_bbox[0]);
    if (prof) t_cpu_fill += now_sec() - tf0;

    for (int wi = 0; wi < nw; wi++) {
        double w = w_mids[wi];
        id<MTLBuffer> cur_dw = tb->dets_w[wi & 1];
        const float *bb = tb->dw_bbox[wi & 1];
        float span_x = bb[1] - bb[0];
        float span_y = bb[3] - bb[2];
        S1BinParams bp1 = {
            n_s1_total, n_seasons, v_lim2_f, (float)previous_max,
            bb[0], bb[2],
            32.0f / (span_x > 1e-6f ? span_x : 1e-6f),
            32.0f / (span_y > 1e-6f ? span_y : 1e-6f)
        };
        int prefetched_next = 0;

        for (int attempt = 0; attempt < 2; attempt++) {
            uint32_t *oc = (uint32_t *)[tb->out_counter contents];
            oc[0] = 0u;
            oc[1] = 0u;
            id<MTLCommandBuffer> last_cb = nil;
            NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:(NSUInteger)n_seasons];

            @autoreleasepool {
                id<MTLCommandBuffer> cb1 = [g_queue commandBuffer];
                id<MTLBlitCommandEncoder> bl1 = [cb1 blitCommandEncoder];
                [bl1 fillBuffer:tb->s1_hist range:NSMakeRange(0, s1_hist_bytes) value:0];
                [bl1 endEncoding];

                id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
                [e1 setComputePipelineState:g_pso_s1_count];
                [e1 setBuffer:cur_dw offset:0 atIndex:0];
                [e1 setBuffer:tb->dets_static offset:0 atIndex:1];
                [e1 setBuffer:tb->first_arr offset:0 atIndex:2];
                [e1 setBuffer:tb->night_day offset:0 atIndex:3];
                [e1 setBuffer:tb->raw_by_season offset:0 atIndex:4];
                [e1 setBytes:&bp1 length:sizeof(bp1) atIndex:5];
                [e1 setBuffer:tb->s1_hist offset:0 atIndex:6];
                [e1 dispatchThreads:MTLSizeMake((NSUInteger)n_s1_total, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [e1 setComputePipelineState:g_pso_s1_prefix];
                [e1 setBuffer:tb->s1_hist offset:0 atIndex:0];
                [e1 setBuffer:tb->s1_cursor offset:0 atIndex:1];
                [e1 setBuffer:tb->s1_season_off offset:0 atIndex:2];
                [e1 setBytes:&n_seasons length:sizeof(n_seasons) atIndex:3];
                [e1 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [e1 setComputePipelineState:g_pso_s1_scatter];
                [e1 setBuffer:cur_dw offset:0 atIndex:0];
                [e1 setBuffer:tb->dets_static offset:0 atIndex:1];
                [e1 setBuffer:tb->first_arr offset:0 atIndex:2];
                [e1 setBuffer:tb->night_day offset:0 atIndex:3];
                [e1 setBuffer:tb->raw_by_season offset:0 atIndex:4];
                [e1 setBytes:&bp1 length:sizeof(bp1) atIndex:5];
                [e1 setBuffer:tb->s1_cursor offset:0 atIndex:6];
                [e1 setBuffer:tb->s1_buf offset:0 atIndex:7];
                [e1 dispatchThreads:MTLSizeMake((NSUInteger)n_s1_total, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e1 endEncoding];
                [cb1 commit];
                if (prof) {
                    [cb1 waitUntilCompleted];
                    if ([cb1 status] != MTLCommandBufferStatusCompleted) {
                        fprintf(stderr, "doublets_gpu: build_s1 failed at g=%.6f w=%.6f: %s\n",
                                g, w, [[[cb1 error] localizedDescription] UTF8String]);
                        st->overflow = 3;
                        goto cleanup;
                    }
                    t_gpu_s1 += cb_gpu_sec(cb1);
                } else {
                    [cbs addObject:cb1];
                    last_cb = cb1;
                }

                int earlier = 0;
                for (int s2 = 1; s2 < n_seasons; s2++) {
                    earlier |= owned[s2 - 1];
                    int n2_raw = season_off[s2 + 1] - season_off[s2];
                    if (!n2_raw || !earlier || (!(earlier & 2) && !has_new[s2])) continue;
                    int n_s1 = season_off[s2];
                    if (n_s1 <= 0) continue;

                    int num_tgs_s2 = (n2_raw + 255) / 256;
                    BuildParams bp2 = { n2_raw, season_off[s2], v_lim2_f, (float)previous_max };
                    GridMetaParams gm = { num_tgs_s2, (float)cell_size, (float)v_lim, sub_n, MAX_DIM };
                    ScanParams sp = {
                        r_pos_f, r_vel_f, r_mag_f, r_vel_pad_f, mag_chi_f,
                        (float)inv_T, (float)w, gmin_f, gmax_f, rms2_f, (float)MU_TOT, (float)previous_max,
                        has_new[s2], s2, max_out_gpu
                    };
                    int nc_max_val = NC_MAX;
                    int num_blocks_val = NUM_BLOCKS;

                    if (prof) {
                        id<MTLCommandBuffer> cb_a = [g_queue commandBuffer];
                        id<MTLBlitCommandEncoder> blit = [cb_a blitCommandEncoder];
                        [blit fillBuffer:tb->g2_count range:NSMakeRange(0, nc_clear_bytes) value:0];
                        [blit fillBuffer:tb->counters range:NSMakeRange(0, 4 * sizeof(uint32_t)) value:0];
                        [blit endEncoding];
                        id<MTLComputeCommandEncoder> ea = [cb_a computeCommandEncoder];
                        [ea setComputePipelineState:g_pso_s2_eval];
                        [ea setBuffer:cur_dw offset:0 atIndex:0];
                        [ea setBuffer:tb->raw_by_season offset:0 atIndex:1];
                        [ea setBytes:&bp2 length:sizeof(bp2) atIndex:2];
                        [ea setBuffer:tb->s2_tmp offset:0 atIndex:3];
                        [ea setBuffer:tb->counters offset:0 atIndex:4];
                        [ea setBuffer:tb->tg_bbox offset:0 atIndex:5];
                        [ea setBuffer:tb->night_day offset:0 atIndex:6];
                        [ea dispatchThreadgroups:MTLSizeMake((NSUInteger)num_tgs_s2, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [ea endEncoding];
                        [cb_a commit];

                        id<MTLCommandBuffer> cb_b = [g_queue commandBuffer];
                        id<MTLComputeCommandEncoder> eb = [cb_b computeCommandEncoder];
                        [eb setComputePipelineState:g_pso_s2_meta];
                        [eb setBuffer:tb->tg_bbox offset:0 atIndex:0];
                        [eb setBuffer:tb->counters offset:0 atIndex:1];
                        [eb setBytes:&gm length:sizeof(gm) atIndex:2];
                        [eb setBuffer:tb->grid_meta offset:0 atIndex:3];
                        [eb dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [eb setComputePipelineState:g_pso_g2_hist];
                        [eb setBuffer:tb->s2_tmp offset:0 atIndex:0];
                        [eb setBuffer:tb->grid_meta offset:0 atIndex:1];
                        [eb setBuffer:tb->cid offset:0 atIndex:2];
                        [eb setBuffer:tb->g2_count offset:0 atIndex:3];
                        [eb dispatchThreads:MTLSizeMake((NSUInteger)n2_raw, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [eb setComputePipelineState:g_pso_g2_scan1];
                        [eb setBuffer:tb->g2_count offset:0 atIndex:0];
                        [eb setBytes:&nc_max_val length:sizeof(nc_max_val) atIndex:1];
                        [eb setBuffer:tb->g2_start offset:0 atIndex:2];
                        [eb setBuffer:tb->block_sums offset:0 atIndex:3];
                        [eb dispatchThreadgroups:MTLSizeMake((NSUInteger)NUM_BLOCKS, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [eb setComputePipelineState:g_pso_g2_scan2];
                        [eb setBuffer:tb->block_sums offset:0 atIndex:0];
                        [eb setBytes:&num_blocks_val length:sizeof(num_blocks_val) atIndex:1];
                        [eb dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [eb setComputePipelineState:g_pso_g2_scan3];
                        [eb setBuffer:tb->g2_count offset:0 atIndex:0];
                        [eb setBuffer:tb->block_sums offset:0 atIndex:1];
                        [eb setBuffer:tb->grid_meta offset:0 atIndex:2];
                        [eb setBuffer:tb->g2_start offset:0 atIndex:3];
                        [eb setBuffer:tb->g2_cursor offset:0 atIndex:4];
                        [eb setBuffer:tb->vg_where offset:0 atIndex:5];
                        [eb setBuffer:tb->dense_cells offset:0 atIndex:6];
                        [eb setBuffer:tb->counters offset:0 atIndex:7];
                        [eb setBytes:&max_dense_u length:sizeof(max_dense_u) atIndex:8];
                        [eb setBuffer:tb->out_counter offset:0 atIndex:9];
                        [eb dispatchThreadgroups:MTLSizeMake((NSUInteger)NUM_BLOCKS, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [eb setComputePipelineState:g_pso_vg_ind];
                        [eb setBuffer:tb->counters offset:0 atIndex:0];
                        [eb setBuffer:tb->indirect_args offset:0 atIndex:1];
                        [eb setBytes:&max_dense_u length:sizeof(max_dense_u) atIndex:2];
                        [eb dispatchThreads:MTLSizeMake(1, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                        [eb setComputePipelineState:g_pso_s1_ind];
                        [eb setBuffer:tb->s1_season_off offset:0 atIndex:0];
                        [eb setBytes:&s2 length:sizeof(s2) atIndex:1];
                        [eb setBuffer:tb->s1_indirect offset:0 atIndex:2];
                        [eb dispatchThreads:MTLSizeMake(1, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                        [eb endEncoding];
                        [cb_b commit];

                        id<MTLCommandBuffer> cb_c = [g_queue commandBuffer];
                        id<MTLComputeCommandEncoder> ec = [cb_c computeCommandEncoder];
                        [ec setComputePipelineState:g_pso_g2_scatter];
                        [ec setBuffer:tb->s2_tmp offset:0 atIndex:0];
                        [ec setBuffer:tb->cid offset:0 atIndex:1];
                        [ec setBuffer:tb->grid_meta offset:0 atIndex:2];
                        [ec setBuffer:tb->g2_cursor offset:0 atIndex:3];
                        [ec setBuffer:tb->s2_arr offset:0 atIndex:4];
                        [ec dispatchThreads:MTLSizeMake((NSUInteger)n2_raw, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [ec endEncoding];
                        [cb_c commit];

                        id<MTLCommandBuffer> cb_d = [g_queue commandBuffer];
                        id<MTLComputeCommandEncoder> ed = [cb_d computeCommandEncoder];
                        [ed setComputePipelineState:g_pso_vg_sort];
                        [ed setBuffer:tb->dense_cells offset:0 atIndex:0];
                        [ed setBuffer:tb->g2_start offset:0 atIndex:1];
                        [ed setBuffer:tb->vg_where offset:0 atIndex:2];
                        [ed setBuffer:tb->grid_meta offset:0 atIndex:3];
                        [ed setBuffer:tb->vg_start offset:0 atIndex:4];
                        [ed setBuffer:tb->s2_arr offset:0 atIndex:5];
                        [ed setBuffer:tb->s2_tmp offset:0 atIndex:6];
                        [ed dispatchThreadgroupsWithIndirectBuffer:tb->indirect_args
                                              indirectBufferOffset:0
                                             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [ed endEncoding];
                        [cb_d commit];

                        id<MTLCommandBuffer> cb_e = [g_queue commandBuffer];
                        id<MTLComputeCommandEncoder> ee = [cb_e computeCommandEncoder];
                        [ee setComputePipelineState:g_pso_scan_s1];
                        [ee setBuffer:cur_dw offset:0 atIndex:0];
                        [ee setBuffer:tb->s1_season_off offset:0 atIndex:1];
                        [ee setBuffer:tb->s1_buf offset:0 atIndex:2];
                        [ee setBuffer:tb->s2_arr offset:0 atIndex:3];
                        [ee setBuffer:tb->g2_start offset:0 atIndex:4];
                        [ee setBuffer:tb->vg_where offset:0 atIndex:5];
                        [ee setBuffer:tb->vg_start offset:0 atIndex:6];
                        [ee setBuffer:tb->grid_meta offset:0 atIndex:7];
                        [ee setBytes:&sp length:sizeof(sp) atIndex:8];
                        [ee setBuffer:tb->out_gpu offset:0 atIndex:9];
                        [ee setBuffer:tb->out_counter offset:0 atIndex:10];
                        [ee dispatchThreadgroupsWithIndirectBuffer:tb->s1_indirect
                                              indirectBufferOffset:0
                                             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [ee endEncoding];
                        [cb_e commit];
                        [cb_e waitUntilCompleted];

                        id<MTLCommandBuffer> arr[5] = { cb_a, cb_b, cb_c, cb_d, cb_e };
                        for (int ci = 0; ci < 5; ci++) {
                            if ([arr[ci] status] != MTLCommandBufferStatusCompleted) {
                                fprintf(stderr, "doublets_gpu: GPU command failed at g=%.6f w=%.6f: %s\n",
                                        g, w, [[[arr[ci] error] localizedDescription] UTF8String]);
                                st->overflow = 3;
                                goto cleanup;
                            }
                        }
                        t_gpu_s2e  += cb_gpu_sec(cb_a);
                        t_gpu_g2p  += cb_gpu_sec(cb_b);
                        t_gpu_g2s  += cb_gpu_sec(cb_c);
                        t_gpu_vg   += cb_gpu_sec(cb_d);
                        t_gpu_scan += cb_gpu_sec(cb_e);
                        continue;
                    }

                    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit fillBuffer:tb->g2_count range:NSMakeRange(0, nc_clear_bytes) value:0];
                    [blit fillBuffer:tb->counters range:NSMakeRange(0, 4 * sizeof(uint32_t)) value:0];
                    [blit endEncoding];

                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                    [enc setComputePipelineState:g_pso_s2_eval];
                    [enc setBuffer:cur_dw offset:0 atIndex:0];
                    [enc setBuffer:tb->raw_by_season offset:0 atIndex:1];
                    [enc setBytes:&bp2 length:sizeof(bp2) atIndex:2];
                    [enc setBuffer:tb->s2_tmp offset:0 atIndex:3];
                    [enc setBuffer:tb->counters offset:0 atIndex:4];
                    [enc setBuffer:tb->tg_bbox offset:0 atIndex:5];
                    [enc setBuffer:tb->night_day offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)num_tgs_s2, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:g_pso_s2_meta];
                    [enc setBuffer:tb->tg_bbox offset:0 atIndex:0];
                    [enc setBuffer:tb->counters offset:0 atIndex:1];
                    [enc setBytes:&gm length:sizeof(gm) atIndex:2];
                    [enc setBuffer:tb->grid_meta offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:g_pso_g2_hist];
                    [enc setBuffer:tb->s2_tmp offset:0 atIndex:0];
                    [enc setBuffer:tb->grid_meta offset:0 atIndex:1];
                    [enc setBuffer:tb->cid offset:0 atIndex:2];
                    [enc setBuffer:tb->g2_count offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)n2_raw, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:g_pso_g2_scan1];
                    [enc setBuffer:tb->g2_count offset:0 atIndex:0];
                    [enc setBytes:&nc_max_val length:sizeof(nc_max_val) atIndex:1];
                    [enc setBuffer:tb->g2_start offset:0 atIndex:2];
                    [enc setBuffer:tb->block_sums offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)NUM_BLOCKS, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:g_pso_g2_scan2];
                    [enc setBuffer:tb->block_sums offset:0 atIndex:0];
                    [enc setBytes:&num_blocks_val length:sizeof(num_blocks_val) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:g_pso_g2_scan3];
                    [enc setBuffer:tb->g2_count offset:0 atIndex:0];
                    [enc setBuffer:tb->block_sums offset:0 atIndex:1];
                    [enc setBuffer:tb->grid_meta offset:0 atIndex:2];
                    [enc setBuffer:tb->g2_start offset:0 atIndex:3];
                    [enc setBuffer:tb->g2_cursor offset:0 atIndex:4];
                    [enc setBuffer:tb->vg_where offset:0 atIndex:5];
                    [enc setBuffer:tb->dense_cells offset:0 atIndex:6];
                    [enc setBuffer:tb->counters offset:0 atIndex:7];
                    [enc setBytes:&max_dense_u length:sizeof(max_dense_u) atIndex:8];
                    [enc setBuffer:tb->out_counter offset:0 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)NUM_BLOCKS, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:g_pso_vg_ind];
                    [enc setBuffer:tb->counters offset:0 atIndex:0];
                    [enc setBuffer:tb->indirect_args offset:0 atIndex:1];
                    [enc setBytes:&max_dense_u length:sizeof(max_dense_u) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(1, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                    [enc setComputePipelineState:g_pso_s1_ind];
                    [enc setBuffer:tb->s1_season_off offset:0 atIndex:0];
                    [enc setBytes:&s2 length:sizeof(s2) atIndex:1];
                    [enc setBuffer:tb->s1_indirect offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(1, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                    [enc setComputePipelineState:g_pso_g2_scatter];
                    [enc setBuffer:tb->s2_tmp offset:0 atIndex:0];
                    [enc setBuffer:tb->cid offset:0 atIndex:1];
                    [enc setBuffer:tb->grid_meta offset:0 atIndex:2];
                    [enc setBuffer:tb->g2_cursor offset:0 atIndex:3];
                    [enc setBuffer:tb->s2_arr offset:0 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)n2_raw, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:g_pso_vg_sort];
                    [enc setBuffer:tb->dense_cells offset:0 atIndex:0];
                    [enc setBuffer:tb->g2_start offset:0 atIndex:1];
                    [enc setBuffer:tb->vg_where offset:0 atIndex:2];
                    [enc setBuffer:tb->grid_meta offset:0 atIndex:3];
                    [enc setBuffer:tb->vg_start offset:0 atIndex:4];
                    [enc setBuffer:tb->s2_arr offset:0 atIndex:5];
                    [enc setBuffer:tb->s2_tmp offset:0 atIndex:6];
                    [enc dispatchThreadgroupsWithIndirectBuffer:tb->indirect_args
                                          indirectBufferOffset:0
                                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:g_pso_scan_s1];
                    [enc setBuffer:cur_dw offset:0 atIndex:0];
                    [enc setBuffer:tb->s1_season_off offset:0 atIndex:1];
                    [enc setBuffer:tb->s1_buf offset:0 atIndex:2];
                    [enc setBuffer:tb->s2_arr offset:0 atIndex:3];
                    [enc setBuffer:tb->g2_start offset:0 atIndex:4];
                    [enc setBuffer:tb->vg_where offset:0 atIndex:5];
                    [enc setBuffer:tb->vg_start offset:0 atIndex:6];
                    [enc setBuffer:tb->grid_meta offset:0 atIndex:7];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:8];
                    [enc setBuffer:tb->out_gpu offset:0 atIndex:9];
                    [enc setBuffer:tb->out_counter offset:0 atIndex:10];
                    [enc dispatchThreadgroupsWithIndirectBuffer:tb->s1_indirect
                                          indirectBufferOffset:0
                                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc endEncoding];
                    [cb commit];
                    [cbs addObject:cb];
                    last_cb = cb;
                }

                // Overlap CPU prep of the next w slice with GPU execution of this one.
                if (!prefetched_next && wi + 1 < nw) {
                    double tf = prof ? now_sec() : 0.0;
                    fill_dets_w(dets, n_dets, g, u, w_mids[wi + 1], inv_T,
                                (GPUDetW *)[tb->dets_w[(wi + 1) & 1] contents], tb->dw_bbox[(wi + 1) & 1]);
                    if (prof) t_cpu_fill += now_sec() - tf;
                    prefetched_next = 1;
                }

                if (last_cb) {
                    [last_cb waitUntilCompleted];
                    for (id<MTLCommandBuffer> queued in cbs) {
                        if ([queued status] != MTLCommandBufferStatusCompleted) {
                            fprintf(stderr, "doublets_gpu: GPU command failed at g=%.6f w=%.6f: %s\n",
                                    g, w, [[[queued error] localizedDescription] UTF8String]);
                            st->overflow = 3;
                            goto cleanup;
                        }
                    }
                }
            }

            oc = (uint32_t *)[tb->out_counter contents];
            uint32_t n_w = oc[0];
            uint32_t dense_dropped = oc[1];
            int need_retry = 0;
            if (dense_dropped > 0u) {
                if (attempt == 0 && max_dense < full_max_dense) {
                    max_dense = full_max_dense;
                    size_t new_vgs = (max_dense * (size_t)vg_stride + 2) * sizeof(int);
                    if (!ensure_buf(&tb->vg_start, &tb->cap_vgs, new_vgs) ||
                        !ensure_buf(&tb->dense_cells, &tb->cap_dc, (max_dense + 4) * sizeof(uint32_t))) {
                        st->overflow = 2;
                        goto cleanup;
                    }
                    max_dense_u = (uint32_t)max_dense;
                    need_retry = 1;
                } else {
                    fprintf(stderr, "doublets_gpu: WARNING %u dense cells exceeded max_dense=%u at g=%.6f w=%.6f (fell back to linear cell scan)\n",
                            dense_dropped, max_dense_u, g, w);
                }
            }
            if (n_w > max_out_gpu) {
                if (attempt == 1) {
                    st->overflow = 2;
                    goto cleanup;
                }
                if (!ensure_buf(&tb->out_gpu, &tb->cap_out, (size_t)n_w * sizeof(HLQuadF))) {
                    st->overflow = 2;
                    goto cleanup;
                }
                max_out_gpu = (uint32_t)(tb->cap_out / sizeof(HLQuadF));
                need_retry = 1;
            }
            if (need_retry) continue;

            if (n_w > 0) {
                double tq0 = prof ? now_sec() : 0.0;
                const HLQuadF *src = (const HLQuadF *)[tb->out_gpu contents];
                for (uint32_t i = 0; i < n_w; i++) {
                    if (emitted < max_out) {
                        out[emitted].rows[0] = src[i].r0;
                        out[emitted].rows[1] = src[i].r1;
                        out[emitted].rows[2] = src[i].r2;
                        out[emitted].rows[3] = src[i].r3;
                        out[emitted].state[0] = (double)src[i].a;
                        out[emitted].state[1] = (double)src[i].b;
                        out[emitted].state[2] = (double)src[i].vx;
                        out[emitted].state[3] = (double)src[i].vy;
                        out[emitted].state[4] = (double)src[i].g;
                        out[emitted].state[5] = (double)src[i].w;
                    } else {
                        st->overflow = 1;
                    }
                    emitted++;
                }
                if (prof) t_cpu_qsort += now_sec() - tq0;
            }
            break;
        }
        slice_start[wi + 1] = emitted;
    }

    // Keep the original radial-speed order for first-seen deduplication.
    // An overflow retries the entire group, so only sort complete groups.
    if (!st->overflow && emitted > 1) {
        double tq0 = prof ? now_sec() : 0.0;
        dispatch_apply(nw, DISPATCH_APPLY_AUTO, ^(size_t wi) {
            long count = slice_start[wi + 1] - slice_start[wi];
            if (count > 1) qsort(out + slice_start[wi], count, sizeof(HLQuad), cmp_quad);
        });
        if (prof) t_cpu_qsort += now_sec() - tq0;
    }
    st->lin_ok = emitted;

cleanup:
    if (prof) {
        fprintf(stderr,
                "doublets_gpu_prof: g=%.6f r=%.1fAU nw=%d doub=%ld lin=%ld | "
                "cpu(grid=%.0fms fill=%.0fms qsort=%.0fms) "
                "gpu(p1=%.0fms p1s=%.0fms s1=%.0fms s2e=%.0fms g2p=%.0fms g2s=%.0fms vg=%.0fms scan=%.0fms)\n",
                g, 1.0 / g, nw, st->doublets, st->lin_ok,
                t_cpu_grid * 1e3, t_cpu_fill * 1e3, t_cpu_qsort * 1e3,
                t_gpu_p1 * 1e3, t_gpu_p1s * 1e3, t_gpu_s1 * 1e3,
                t_gpu_s2e * 1e3, t_gpu_g2p * 1e3, t_gpu_g2s * 1e3,
                t_gpu_vg * 1e3, t_gpu_scan * 1e3);
    }
    if (ngrid) {
        for (int ni = 0; ni < n_nights; ni++) free_grid(&ngrid[ni]);
        free(ngrid);
    }
    free(U0); free(V0);
    free(season_off); free(has_new); free(owned); free(slice_start);
    trim_slot(&tb->raw_tmp, &tb->cap_raw_tmp);
    trim_slot(&tb->raw_by_season, &tb->cap_raw_s);
    trim_slot(&tb->s1_buf, &tb->cap_s1);
    trim_slot(&tb->s2_tmp, &tb->cap_s2t);
    trim_slot(&tb->s2_arr, &tb->cap_s2a);
    trim_slot(&tb->cid, &tb->cap_cid);
    trim_slot(&tb->vg_start, &tb->cap_vgs);
    trim_slot(&tb->dense_cells, &tb->cap_dc);
    trim_slot(&tb->out_gpu, &tb->cap_out);
}
