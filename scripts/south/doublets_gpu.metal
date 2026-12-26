#include <metal_stdlib>
using namespace metal;

#define DENSE 48

struct GPUDetStatic {
    float u0, v0, mag, var;
    int night, season;
    uint first;
};

struct NightGridMeta {
    float x0, y0, inv_cell;
    int nx, ny, start_off, item_off, b0;
};

struct NightPair {
    int b;
    float rad_f, rad2_f;
    uint is_new;
};

struct RawDoub {
    int i, j;
};

struct GPUDetW {
    float uw_hi, uw_lo, vw_hi, vw_lo, tw_hi, tw_lo;
    float mag, var, f, gs, px, py, rx, ry;
    int night;
};

struct S1DoubF {
    float ap, bp, vxp, vyp, mp;
    int q0, q1;
    uint old_flag;
};

struct SDoubF {
    float a0, b0, vx, vy, mag;
    int i, j;
};

struct HLQuadF {
    int r0, r1, r2, r3;
    float a, b, vx, vy, g, w;
};

struct GridMeta {
    float x0, y0, inv_cell;
    int nx, ny, nc, n2, sub_n, stride;
    float vg_scale;
};

struct IndirectArgs {
    uint tg_x, tg_y, tg_z;
};

struct Phase1Params {
    int n_dets;
    uint max_raw;
    float mag_chi_f;
};

struct BuildParams {
    int count;
    int raw_off;
    float v_lim2_f;
    float prev_max;
};

struct S1BinParams {
    int count;
    int n_seasons;
    float v_lim2_f;
    float prev_max;
    float x0, y0, inv_sx, inv_sy;
};

struct GridMetaParams {
    int num_tgs;
    float cell_size;
    float v_lim;
    int sub_n;
    int max_dim;
};

struct ScanParams {
    float r_pos_f, r_vel_f, r_mag_f;
    float r_vel_pad;
    float mag_chi_f;
    float inv_T, w0;
    float gmin_f, gmax_f, rms2_f, mu_tot, prev_max;
    int has_new_s2, s2_idx;
    uint max_out;
};

inline int clip_int(int v, int n) {
    return v < 0 ? 0 : (v >= n ? n - 1 : v);
}

inline int vbin_f(float v, float scale, int sub_n) {
    return clip_int((int)(v * scale + 0.5f * (float)sub_n), sub_n);
}

inline void sort4_t(thread int &a, thread int &b, thread int &c, thread int &d) {
    if (a > b) { int t = a; a = b; b = t; }
    if (c > d) { int t = c; c = d; d = t; }
    if (a > c) { int t = a; a = c; c = t; }
    if (b > d) { int t = b; b = d; d = t; }
    if (b > c) { int t = b; b = c; c = t; }
}

// Error-free subtraction of two hi+lo pseudo-double values.
inline float dd_sub(float ah, float al, float bh, float bl) {
    float s = ah - bh;
    float bb = s - ah;
    float e = (ah - (s - bb)) - (bh + bb);
    return s + (e + (al - bl));
}

inline bool mag_alike_s(const thread GPUDetStatic &a, const thread GPUDetStatic &b, float mag_chi_f) {
    float dm = a.mag - b.mag;
    return dm * dm <= mag_chi_f * (a.var + b.var);
}

inline bool mag_alike_w(const thread GPUDetW &a, const thread GPUDetW &b, float mag_chi_f) {
    float dm = a.mag - b.mag;
    return dm * dm <= mag_chi_f * (a.var + b.var);
}

// ---------------------------------------------------------------------------
// Phase 1: within-season doublets on GPU
// ---------------------------------------------------------------------------
kernel void phase1_scan(
    device const GPUDetStatic *dets     [[buffer(0)]],
    device const NightGridMeta *ng_meta [[buffer(1)]],
    device const int *ng_start          [[buffer(2)]],
    device const int *ng_item           [[buffer(3)]],
    device const NightPair *pairs       [[buffer(4)]],
    device const int *pair_lo           [[buffer(5)]],
    device const int *pair_hi           [[buffer(6)]],
    constant Phase1Params &p            [[buffer(7)]],
    device RawDoub *raw_tmp             [[buffer(8)]],
    device atomic_uint *total_raw       [[buffer(9)]],
    device atomic_uint *season_cnt      [[buffer(10)]],
    device atomic_uint *season_flags    [[buffer(11)]],
    uint i                              [[thread_position_in_grid]]
) {
    if ((int)i >= p.n_dets) return;
    GPUDetStatic di = dets[i];
    int a = di.night;
    int sa = di.season;
    int plo = pair_lo[a];
    int phi = pair_hi[a];
    if (plo >= phi) return;

    float ui = di.u0, vi = di.v0;
    for (int pidx = plo; pidx < phi; pidx++) {
        NightPair np = pairs[pidx];
        NightGridMeta gb = ng_meta[np.b];
        float rad = np.rad_f;
        if (ui + rad < gb.x0 || vi + rad < gb.y0 ||
            (ui - rad - gb.x0) * gb.inv_cell >= (float)gb.nx ||
            (vi - rad - gb.y0) * gb.inv_cell >= (float)gb.ny) {
            continue;
        }
        int ylo = clip_int((int)((vi - rad - gb.y0) * gb.inv_cell), gb.ny);
        int yhi = clip_int((int)((vi + rad - gb.y0) * gb.inv_cell), gb.ny);
        int xlo = clip_int((int)((ui - rad - gb.x0) * gb.inv_cell), gb.nx);
        int xhi = clip_int((int)((ui + rad - gb.x0) * gb.inv_cell), gb.nx);

        for (int gy = ylo; gy <= yhi; gy++) {
            int row_off = gb.start_off + gy * gb.nx;
            int k0 = ng_start[row_off + xlo];
            int k1 = ng_start[row_off + xhi + 1];
            for (int k = k0; k < k1; k++) {
                int j = gb.b0 + ng_item[gb.item_off + k];
                GPUDetStatic dj = dets[j];
                float du = dj.u0 - ui, dv = dj.v0 - vi;
                if (du * du + dv * dv > np.rad2_f) continue;
                if (!mag_alike_s(di, dj, p.mag_chi_f)) continue;

                uint pos = atomic_fetch_add_explicit(total_raw, 1u, memory_order_relaxed);
                if (pos < p.max_raw) {
                    raw_tmp[pos].i = (int)i;
                    raw_tmp[pos].j = j;
                }
                atomic_fetch_add_explicit(&season_cnt[sa], 1u, memory_order_relaxed);
                uint fl = np.is_new ? 4u : 0u;
                if (di.first | dj.first) fl |= np.is_new ? 2u : 1u;
                if (fl) atomic_fetch_or_explicit(&season_flags[sa], fl, memory_order_relaxed);
            }
        }
    }
}

kernel void phase1_scatter(
    device const GPUDetStatic *dets  [[buffer(0)]],
    device const RawDoub *raw_tmp    [[buffer(1)]],
    constant uint &n_raw             [[buffer(2)]],
    device atomic_uint *season_cur   [[buffer(3)]],
    device RawDoub *raw_by_season    [[buffer(4)]],
    uint d                           [[thread_position_in_grid]]
) {
    if (d >= n_raw) return;
    RawDoub r = raw_tmp[d];
    int sa = dets[r.i].season;
    uint pos = atomic_fetch_add_explicit(&season_cur[sa], 1u, memory_order_relaxed);
    raw_by_season[pos] = r;
}

// ---------------------------------------------------------------------------
// Phase 2: s1 count / prefix / scatter (spatially binned per season & old_flag)
// ---------------------------------------------------------------------------
kernel void build_s1_count(
    device const GPUDetW *dets       [[buffer(0)]],
    device const GPUDetStatic *ds    [[buffer(1)]],
    device const uint *first_arr     [[buffer(2)]],
    device const float *night_day    [[buffer(3)]],
    device const RawDoub *raw_season [[buffer(4)]],
    constant S1BinParams &p          [[buffer(5)]],
    device atomic_uint *s1_hist      [[buffer(6)]],
    uint d                           [[thread_position_in_grid]]
) {
    if ((int)d >= p.count) return;
    RawDoub r = raw_season[d];
    int q0 = r.i, q1 = r.j;
    if (!(first_arr[q0] | first_arr[q1])) return;
    GPUDetW d0 = dets[q0];
    GPUDetW d1 = dets[q1];
    float dtau = dd_sub(d1.tw_hi, d1.tw_lo, d0.tw_hi, d0.tw_lo);
    if (fabs(dtau) < 1e-6f) return;
    float vx = dd_sub(d1.uw_hi, d1.uw_lo, d0.uw_hi, d0.uw_lo) / dtau;
    float vy = dd_sub(d1.vw_hi, d1.vw_lo, d0.vw_hi, d0.vw_lo) / dtau;
    if (vx * vx + vy * vy > p.v_lim2_f) return;
    float ap = fma(-vx, d0.tw_hi, d0.uw_hi) + (d0.uw_lo - vx * d0.tw_lo);
    float bp = fma(-vy, d0.tw_hi, d0.vw_hi) + (d0.vw_lo - vy * d0.tw_lo);
    int old_flag = (night_day[d1.night] - night_day[d0.night] <= p.prev_max + 1e-3f) ? 1 : 0;
    int season = ds[q0].season;
    int ix = clip_int((int)((ap - p.x0) * p.inv_sx), 32);
    int iy = clip_int((int)((bp - p.y0) * p.inv_sy), 32);
    int bucket = (season * 2 + old_flag) * 1024 + (iy * 32 + ix);
    atomic_fetch_add_explicit(&s1_hist[bucket], 1u, memory_order_relaxed);
}

kernel void s1_prefix(
    device const uint *s1_hist       [[buffer(0)]],
    device uint *s1_cursor           [[buffer(1)]],
    device uint *s1_season_off       [[buffer(2)]],
    constant int &n_seasons          [[buffer(3)]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup uint sh[256];
    uint carry = 0u;
    uint total_buckets = (uint)(n_seasons * 2048);
    for (uint base = 0u; base < total_buckets; base += 256u) {
        uint idx = base + tid;
        uint v = (idx < total_buckets) ? s1_hist[idx] : 0u;
        sh[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 1u; step < 256u; step <<= 1u) {
            uint add = (tid >= step) ? sh[tid - step] : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sh[tid] += add;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint excl = (tid > 0u) ? sh[tid - 1u] : 0u;
        if (idx < total_buckets) {
            s1_cursor[idx] = carry + excl;
            if ((idx & 2047u) == 0u) {
                s1_season_off[idx >> 11] = carry + excl;
            }
        }
        carry += sh[255u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        s1_season_off[n_seasons] = carry;
    }
}

kernel void build_s1_scatter(
    device const GPUDetW *dets       [[buffer(0)]],
    device const GPUDetStatic *ds    [[buffer(1)]],
    device const uint *first_arr     [[buffer(2)]],
    device const float *night_day    [[buffer(3)]],
    device const RawDoub *raw_season [[buffer(4)]],
    constant S1BinParams &p          [[buffer(5)]],
    device atomic_uint *s1_cursor    [[buffer(6)]],
    device S1DoubF *s1_buf           [[buffer(7)]],
    uint d                           [[thread_position_in_grid]]
) {
    if ((int)d >= p.count) return;
    RawDoub r = raw_season[d];
    int q0 = r.i, q1 = r.j;
    if (!(first_arr[q0] | first_arr[q1])) return;
    GPUDetW d0 = dets[q0];
    GPUDetW d1 = dets[q1];
    float dtau = dd_sub(d1.tw_hi, d1.tw_lo, d0.tw_hi, d0.tw_lo);
    if (fabs(dtau) < 1e-6f) return;
    float vx = dd_sub(d1.uw_hi, d1.uw_lo, d0.uw_hi, d0.uw_lo) / dtau;
    float vy = dd_sub(d1.vw_hi, d1.vw_lo, d0.vw_hi, d0.vw_lo) / dtau;
    if (vx * vx + vy * vy > p.v_lim2_f) return;
    float ap = fma(-vx, d0.tw_hi, d0.uw_hi) + (d0.uw_lo - vx * d0.tw_lo);
    float bp = fma(-vy, d0.tw_hi, d0.vw_hi) + (d0.vw_lo - vy * d0.tw_lo);
    float mp = 0.5f * (d0.mag + d1.mag);
    uint old_flag = (night_day[d1.night] - night_day[d0.night] <= p.prev_max + 1e-3f) ? 1u : 0u;
    int season = ds[q0].season;
    int ix = clip_int((int)((ap - p.x0) * p.inv_sx), 32);
    int iy = clip_int((int)((bp - p.y0) * p.inv_sy), 32);
    int bucket = (season * 2 + (int)old_flag) * 1024 + (iy * 32 + ix);
    uint pos = atomic_fetch_add_explicit(&s1_cursor[bucket], 1u, memory_order_relaxed);
    s1_buf[pos] = (S1DoubF){ ap, bp, vx, vy, mp, q0, q1, old_flag };
}

kernel void set_s1_indirect(
    device const uint *s1_season_off [[buffer(0)]],
    constant int &s2_idx             [[buffer(1)]],
    device IndirectArgs *args        [[buffer(2)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid == 0u) {
        args->tg_x = (s1_season_off[s2_idx] + 255u) / 256u;
        args->tg_y = 1u;
        args->tg_z = 1u;
    }
}

// ---------------------------------------------------------------------------
// Phase 2: s2 eval + compact + tg bbox
// ---------------------------------------------------------------------------
kernel void s2_eval(
    device const GPUDetW *dets       [[buffer(0)]],
    device const RawDoub *raw_season [[buffer(1)]],
    constant BuildParams &p          [[buffer(2)]],
    device SDoubF *s2_tmp            [[buffer(3)]],
    device atomic_uint *counters     [[buffer(4)]], // [0]=n2_count
    device float4 *tg_bbox           [[buffer(5)]],
    device const float *night_day    [[buffer(6)]],
    uint d                           [[thread_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_id                       [[threadgroup_position_in_grid]]
) {
    float lx0 = FLT_MAX, lx1 = -FLT_MAX, ly0 = FLT_MAX, ly1 = -FLT_MAX;
    if ((int)d < p.count) {
        RawDoub r = raw_season[p.raw_off + (int)d];
        GPUDetW d0 = dets[r.i];
        GPUDetW d1 = dets[r.j];
        float dtau = dd_sub(d1.tw_hi, d1.tw_lo, d0.tw_hi, d0.tw_lo);
        if (fabs(dtau) >= 1e-6f) {
            float vx = dd_sub(d1.uw_hi, d1.uw_lo, d0.uw_hi, d0.uw_lo) / dtau;
            float vy = dd_sub(d1.vw_hi, d1.vw_lo, d0.vw_hi, d0.vw_lo) / dtau;
            if (vx * vx + vy * vy <= p.v_lim2_f) {
                float a0 = fma(-vx, d0.tw_hi, d0.uw_hi) + (d0.uw_lo - vx * d0.tw_lo);
                float b0 = fma(-vy, d0.tw_hi, d0.vw_hi) + (d0.vw_lo - vy * d0.tw_lo);
                uint old_bit = (night_day[d1.night] - night_day[d0.night] <= p.prev_max + 1e-3f) ? 0x80000000u : 0u;
                uint pos = atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
                s2_tmp[pos] = (SDoubF){ a0, b0, vx, vy, 0.5f * (d0.mag + d1.mag), (int)((uint)r.i | old_bit), r.j };
                lx0 = a0; lx1 = a0; ly0 = b0; ly1 = b0;
            }
        }
    }
    threadgroup float sx0[256], sx1[256], sy0[256], sy1[256];
    sx0[tid] = lx0; sx1[tid] = lx1; sy0[tid] = ly0; sy1[tid] = ly1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sx0[tid] = min(sx0[tid], sx0[tid + s]);
            sx1[tid] = max(sx1[tid], sx1[tid + s]);
            sy0[tid] = min(sy0[tid], sy0[tid + s]);
            sy1[tid] = max(sy1[tid], sy1[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) tg_bbox[tg_id] = float4(sx0[0], sx1[0], sy0[0], sy1[0]);
}

kernel void s2_grid_meta(
    device const float4 *tg_bbox     [[buffer(0)]],
    device const uint *counters      [[buffer(1)]],
    constant GridMetaParams &p       [[buffer(2)]],
    device GridMeta *meta_out        [[buffer(3)]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    float lx0 = FLT_MAX, lx1 = -FLT_MAX, ly0 = FLT_MAX, ly1 = -FLT_MAX;
    for (int i = (int)tid; i < p.num_tgs; i += 256) {
        float4 bb = tg_bbox[i];
        lx0 = min(lx0, bb.x);
        lx1 = max(lx1, bb.y);
        ly0 = min(ly0, bb.z);
        ly1 = max(ly1, bb.w);
    }
    threadgroup float sx0[256], sx1[256], sy0[256], sy1[256];
    sx0[tid] = lx0; sx1[tid] = lx1; sy0[tid] = ly0; sy1[tid] = ly1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sx0[tid] = min(sx0[tid], sx0[tid + s]);
            sx1[tid] = max(sx1[tid], sx1[tid + s]);
            sy0[tid] = min(sy0[tid], sy0[tid + s]);
            sy1[tid] = max(sy1[tid], sy1[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        int n2 = (int)counters[0];
        GridMeta m;
        int sub_n = p.sub_n;
        m.sub_n = sub_n;
        m.stride = sub_n * sub_n + 1;
        m.vg_scale = (0.5f * (float)sub_n) / (p.v_lim * 1.0001f);
        m.n2 = n2;
        if (n2 <= 0) {
            m.x0 = 0.0f; m.y0 = 0.0f; m.inv_cell = 1.0f;
            m.nx = 1; m.ny = 1; m.nc = 1;
        } else {
            float x0 = sx0[0], x1 = sx1[0], y0 = sy0[0], y1 = sy1[0];
            float span_x = x1 - x0, span_y = y1 - y0;
            float max_span = max(span_x, span_y);
            float cell = p.cell_size > 0.0f ? p.cell_size : 1e-3f;
            if (max_span / cell > (float)p.max_dim) cell = max_span / (float)p.max_dim;
            float inv_cell = 1.0f / cell;
            int nx = (int)(span_x * inv_cell) + 1;
            int ny = (int)(span_y * inv_cell) + 1;
            if (nx > p.max_dim + 1) nx = p.max_dim + 1;
            if (ny > p.max_dim + 1) ny = p.max_dim + 1;
            m.x0 = x0; m.y0 = y0; m.inv_cell = inv_cell;
            m.nx = nx; m.ny = ny; m.nc = nx * ny;
        }
        *meta_out = m;
    }
}

kernel void g2_hist(
    device const SDoubF *s2_tmp      [[buffer(0)]],
    device const GridMeta *meta_ptr  [[buffer(1)]],
    device int *cid                  [[buffer(2)]],
    device atomic_uint *g2_count     [[buffer(3)]],
    uint idx                         [[thread_position_in_grid]]
) {
    GridMeta m = *meta_ptr;
    if ((int)idx >= m.n2) return;
    SDoubF s = s2_tmp[idx];
    int ix = clip_int((int)((s.a0 - m.x0) * m.inv_cell), m.nx);
    int iy = clip_int((int)((s.b0 - m.y0) * m.inv_cell), m.ny);
    int c = iy * m.nx + ix;
    cid[idx] = c;
    atomic_fetch_add_explicit(&g2_count[c], 1u, memory_order_relaxed);
}

kernel void g2_scan_1(
    device const uint *g2_count      [[buffer(0)]],
    constant int &nc_max             [[buffer(1)]],
    device uint *g2_start            [[buffer(2)]],
    device uint *block_sums          [[buffer(3)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint gid                         [[threadgroup_position_in_grid]]
) {
    int base = (int)gid * 1024 + (int)tid * 4;
    uint v0 = (base + 0 < nc_max) ? g2_count[base + 0] : 0u;
    uint v1 = (base + 1 < nc_max) ? g2_count[base + 1] : 0u;
    uint v2 = (base + 2 < nc_max) ? g2_count[base + 2] : 0u;
    uint v3 = (base + 3 < nc_max) ? g2_count[base + 3] : 0u;
    uint s0 = 0u, s1 = v0, s2 = v0 + v1, s3 = v0 + v1 + v2;
    uint sum = s3 + v3;

    threadgroup uint sh[256];
    sh[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 1u; step < 256u; step <<= 1u) {
        uint add = (tid >= step) ? sh[tid - step] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh[tid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint off = (tid > 0u) ? sh[tid - 1u] : 0u;
    if (base + 0 < nc_max) g2_start[base + 0] = off + s0;
    if (base + 1 < nc_max) g2_start[base + 1] = off + s1;
    if (base + 2 < nc_max) g2_start[base + 2] = off + s2;
    if (base + 3 < nc_max) g2_start[base + 3] = off + s3;
    if (tid == 255u) block_sums[gid] = sh[255u];
}

kernel void g2_scan_2(
    device uint *block_sums          [[buffer(0)]],
    constant int &num_blocks         [[buffer(1)]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    int base = (int)tid * 4;
    uint v0 = (base + 0 < num_blocks) ? block_sums[base + 0] : 0u;
    uint v1 = (base + 1 < num_blocks) ? block_sums[base + 1] : 0u;
    uint v2 = (base + 2 < num_blocks) ? block_sums[base + 2] : 0u;
    uint v3 = (base + 3 < num_blocks) ? block_sums[base + 3] : 0u;
    uint s0 = 0u, s1 = v0, s2 = v0 + v1, s3 = v0 + v1 + v2;
    uint sum = s3 + v3;

    threadgroup uint sh[256];
    sh[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 1u; step < 256u; step <<= 1u) {
        uint add = (tid >= step) ? sh[tid - step] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh[tid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint off = (tid > 0u) ? sh[tid - 1u] : 0u;
    if (base + 0 < num_blocks) block_sums[base + 0] = off + s0;
    if (base + 1 < num_blocks) block_sums[base + 1] = off + s1;
    if (base + 2 < num_blocks) block_sums[base + 2] = off + s2;
    if (base + 3 < num_blocks) block_sums[base + 3] = off + s3;
}

kernel void g2_scan_3(
    device const uint *g2_count      [[buffer(0)]],
    device const uint *block_sums    [[buffer(1)]],
    device const GridMeta *meta_ptr  [[buffer(2)]],
    device uint *g2_start            [[buffer(3)]],
    device uint *g2_cursor           [[buffer(4)]],
    device int *vg_where             [[buffer(5)]],
    device int *dense_cells          [[buffer(6)]],
    device atomic_uint *counters     [[buffer(7)]], // [1]=dense_count
    constant uint &max_dense         [[buffer(8)]],
    device atomic_uint *out_counter  [[buffer(9)]], // [1]=dense_dropped
    uint tid                         [[thread_index_in_threadgroup]],
    uint gid                         [[threadgroup_position_in_grid]]
) {
    GridMeta m = *meta_ptr;
    uint add = block_sums[gid];
    int base = (int)gid * 1024 + (int)tid * 4;
    for (int k = 0; k < 4; k++) {
        int c = base + k;
        if (c < m.nc) {
            uint st = g2_start[c] + add;
            uint cnt = g2_count[c];
            g2_start[c] = st;
            g2_cursor[c] = st;
            if (c == m.nc - 1) g2_start[m.nc] = st + cnt;
            if (cnt >= DENSE) {
                uint slot = atomic_fetch_add_explicit(&counters[1], 1u, memory_order_relaxed);
                if (slot < max_dense) {
                    vg_where[c] = 1 + m.stride * (int)slot;
                    dense_cells[slot] = c;
                } else {
                    vg_where[c] = 0;
                    atomic_fetch_add_explicit(&out_counter[1], 1u, memory_order_relaxed);
                }
            } else {
                vg_where[c] = 0;
            }
        }
    }
}

kernel void set_vg_indirect(
    device const uint *counters      [[buffer(0)]],
    device IndirectArgs *args        [[buffer(1)]],
    constant uint &max_dense         [[buffer(2)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid == 0u) {
        args->tg_x = min(counters[1], max_dense);
        args->tg_y = 1u;
        args->tg_z = 1u;
    }
}

kernel void g2_scatter(
    device const SDoubF *s2_tmp      [[buffer(0)]],
    device const int *cid            [[buffer(1)]],
    device const GridMeta *meta_ptr  [[buffer(2)]],
    device atomic_uint *g2_cursor    [[buffer(3)]],
    device SDoubF *s2_arr            [[buffer(4)]],
    uint idx                         [[thread_position_in_grid]]
) {
    GridMeta m = *meta_ptr;
    if ((int)idx >= m.n2) return;
    int c = cid[idx];
    uint pos = atomic_fetch_add_explicit(&g2_cursor[c], 1u, memory_order_relaxed);
    s2_arr[pos] = s2_tmp[idx];
}

kernel void vg_sort_dense(
    device const int *dense_cells    [[buffer(0)]],
    device const int *g2_start       [[buffer(1)]],
    device const int *vg_where       [[buffer(2)]],
    device const GridMeta *meta_ptr  [[buffer(3)]],
    device int *vg_start             [[buffer(4)]],
    device SDoubF *s2_arr            [[buffer(5)]],
    device SDoubF *s2_tmp            [[buffer(6)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint gid                         [[threadgroup_position_in_grid]]
) {
    GridMeta m = *meta_ptr;
    int cell = dense_cells[gid];
    int lo = g2_start[cell];
    int hi = g2_start[cell + 1];
    int adr = vg_where[cell];
    int sub_n = m.sub_n;
    int n_bins = sub_n * sub_n;
    float sc = m.vg_scale;

    threadgroup atomic_uint bin_cnt[1024];
    threadgroup uint bin_off[1024];
    threadgroup uint sh[256];

    int base = (int)tid * 4;
    for (int k = 0; k < 4; k++) {
        if (base + k < 1024) atomic_store_explicit(&bin_cnt[base + k], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = lo + (int)tid; idx < hi; idx += 256) {
        SDoubF s = s2_arr[idx];
        int bx = vbin_f(s.vx, sc, sub_n);
        int by = vbin_f(s.vy, sc, sub_n);
        atomic_fetch_add_explicit(&bin_cnt[by * sub_n + bx], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v0 = (base + 0 < n_bins) ? atomic_load_explicit(&bin_cnt[base + 0], memory_order_relaxed) : 0u;
    uint v1 = (base + 1 < n_bins) ? atomic_load_explicit(&bin_cnt[base + 1], memory_order_relaxed) : 0u;
    uint v2 = (base + 2 < n_bins) ? atomic_load_explicit(&bin_cnt[base + 2], memory_order_relaxed) : 0u;
    uint v3 = (base + 3 < n_bins) ? atomic_load_explicit(&bin_cnt[base + 3], memory_order_relaxed) : 0u;
    uint s0 = 0u, s1 = v0, s2 = v0 + v1, s3 = v0 + v1 + v2;
    sh[tid] = s3 + v3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 1u; step < 256u; step <<= 1u) {
        uint add = (tid >= step) ? sh[tid - step] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh[tid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint off = (tid > 0u) ? sh[tid - 1u] : 0u;
    if (base + 0 < n_bins) bin_off[base + 0] = off + s0;
    if (base + 1 < n_bins) bin_off[base + 1] = off + s1;
    if (base + 2 < n_bins) bin_off[base + 2] = off + s2;
    if (base + 3 < n_bins) bin_off[base + 3] = off + s3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < 4; k++) {
        int b = base + k;
        if (b < n_bins) {
            uint bo = bin_off[b];
            vg_start[adr + b] = lo + (int)bo;
            atomic_store_explicit(&bin_cnt[b], bo, memory_order_relaxed);
        }
    }
    if (tid == 0u) vg_start[adr + n_bins] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = lo + (int)tid; idx < hi; idx += 256) {
        SDoubF s = s2_arr[idx];
        int bx = vbin_f(s.vx, sc, sub_n);
        int by = vbin_f(s.vy, sc, sub_n);
        uint pos = atomic_fetch_add_explicit(&bin_cnt[by * sub_n + bx], 1u, memory_order_relaxed);
        s2_tmp[lo + (int)pos] = s;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (int idx = lo + (int)tid; idx < hi; idx += 256) {
        s2_arr[idx] = s2_tmp[idx];
    }
}

// ---------------------------------------------------------------------------
// Phase 2: scan_s1 with Gram-Schmidt orthogonalised direct HLQuadF emission
inline bool fit5_direct(
    const thread GPUDetW &d0, const thread GPUDetW &d1,
    const thread GPUDetW &d2, const thread GPUDetW &d3,
    constant ScanParams &p,
    thread float *state_out
) {
    float s_ff = d0.f * d0.f + d1.f * d1.f + d2.f * d2.f + d3.f * d3.f;
    if (!(s_ff > 0.0f)) return false;
    float inv_ff = 1.0f / s_ff;
    float k_fg = (d0.f * d0.gs + d1.f * d1.gs + d2.f * d2.gs + d3.f * d3.gs) * inv_ff;

    float g0 = d0.gs - k_fg * d0.f;
    float g1 = d1.gs - k_fg * d1.f;
    float g2 = d2.gs - k_fg * d2.f;
    float g3 = d3.gs - k_fg * d3.f;
    float s_gg = g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3;
    if (!(s_gg > 0.0f)) return false;
    float inv_gg = 1.0f / s_gg;

    // Project out span(f, g') from px, py, rx, ry.
    float cf_px = (d0.f * d0.px + d1.f * d1.px + d2.f * d2.px + d3.f * d3.px) * inv_ff;
    float cg_px = (g0 * d0.px   + g1 * d1.px   + g2 * d2.px   + g3 * d3.px)   * inv_gg;
    float px0 = d0.px - cf_px * d0.f - cg_px * g0;
    float px1 = d1.px - cf_px * d1.f - cg_px * g1;
    float px2 = d2.px - cf_px * d2.f - cg_px * g2;
    float px3 = d3.px - cf_px * d3.f - cg_px * g3;

    float cf_py = (d0.f * d0.py + d1.f * d1.py + d2.f * d2.py + d3.f * d3.py) * inv_ff;
    float cg_py = (g0 * d0.py   + g1 * d1.py   + g2 * d2.py   + g3 * d3.py)   * inv_gg;
    float py0 = d0.py - cf_py * d0.f - cg_py * g0;
    float py1 = d1.py - cf_py * d1.f - cg_py * g1;
    float py2 = d2.py - cf_py * d2.f - cg_py * g2;
    float py3 = d3.py - cf_py * d3.f - cg_py * g3;

    float s_pp = d0.px * d0.px + d0.py * d0.py
               + d1.px * d1.px + d1.py * d1.py
               + d2.px * d2.px + d2.py * d2.py
               + d3.px * d3.px + d3.py * d3.py;
    float S = px0 * px0 + px1 * px1 + px2 * px2 + px3 * px3
            + py0 * py0 + py1 * py1 + py2 * py2 + py3 * py3;
    if (!(S > 1e-9f * s_pp)) return false;

    float cf_rx = (d0.f * d0.rx + d1.f * d1.rx + d2.f * d2.rx + d3.f * d3.rx) * inv_ff;
    float cg_rx = (g0 * d0.rx   + g1 * d1.rx   + g2 * d2.rx   + g3 * d3.rx)   * inv_gg;
    float rx0 = d0.rx - cf_rx * d0.f - cg_rx * g0;
    float rx1 = d1.rx - cf_rx * d1.f - cg_rx * g1;
    float rx2 = d2.rx - cf_rx * d2.f - cg_rx * g2;
    float rx3 = d3.rx - cf_rx * d3.f - cg_rx * g3;

    float cf_ry = (d0.f * d0.ry + d1.f * d1.ry + d2.f * d2.ry + d3.f * d3.ry) * inv_ff;
    float cg_ry = (g0 * d0.ry   + g1 * d1.ry   + g2 * d2.ry   + g3 * d3.ry)   * inv_gg;
    float ry0 = d0.ry - cf_ry * d0.f - cg_ry * g0;
    float ry1 = d1.ry - cf_ry * d1.f - cg_ry * g1;
    float ry2 = d2.ry - cf_ry * d2.f - cg_ry * g2;
    float ry3 = d3.ry - cf_ry * d3.f - cg_ry * g3;

    float rhs_g = px0 * rx0 + px1 * rx1 + px2 * rx2 + px3 * rx3
                + py0 * ry0 + py1 * ry1 + py2 * ry2 + py3 * ry3;
    float g_fit = rhs_g / S;
    if (g_fit < p.gmin_f || g_fit > p.gmax_f) return false;

    // Residual directly in orthogonal complement.
    float ex0 = rx0 - g_fit * px0;
    float ey0 = ry0 - g_fit * py0;
    float ex1 = rx1 - g_fit * px1;
    float ey1 = ry1 - g_fit * py1;
    float ex2 = rx2 - g_fit * px2;
    float ey2 = ry2 - g_fit * py2;
    float ex3 = rx3 - g_fit * px3;
    float ey3 = ry3 - g_fit * py3;
    float ss = ex0 * ex0 + ey0 * ey0 + ex1 * ex1 + ey1 * ey1
             + ex2 * ex2 + ey2 * ey2 + ex3 * ex3 + ey3 * ey3;
    if (ss * 0.125f > p.rms2_f) return false;

    float vx_s = cg_rx - g_fit * cg_px;
    float vy_s = cg_ry - g_fit * cg_py;
    float a = cf_rx - g_fit * cf_px - k_fg * vx_s;
    float b = cf_ry - g_fit * cf_py - k_fg * vy_s;
    float vx = vx_s * p.inv_T;
    float vy = vy_s * p.inv_T;

    float v2 = (vx * vx + vy * vy + p.w0 * p.w0) / (g_fit * g_fit);
    float vesc2 = 2.0f * p.mu_tot * g_fit * rsqrt(1.0f + a * a + b * b);
    if (v2 > vesc2 * 1.36f) return false;

    state_out[0] = a;
    state_out[1] = b;
    state_out[2] = vx;
    state_out[3] = vy;
    state_out[4] = g_fit;
    state_out[5] = p.w0;
    return true;
}

kernel void scan_s1(
    device const GPUDetW *dets       [[buffer(0)]],
    device const uint *s1_season_off [[buffer(1)]],
    device const S1DoubF *s1_arr     [[buffer(2)]],
    device const SDoubF *s2_arr      [[buffer(3)]],
    device const int *g2_start       [[buffer(4)]],
    device const int *vg_where       [[buffer(5)]],
    device const int *vg_start       [[buffer(6)]],
    device const GridMeta *meta_ptr  [[buffer(7)]],
    constant ScanParams &p           [[buffer(8)]],
    device HLQuadF *out_gpu          [[buffer(9)]],
    device atomic_uint *out_counter  [[buffer(10)]],
    uint d                           [[thread_position_in_grid]]
) {
    int n_s1 = (int)s1_season_off[p.s2_idx];
    if ((int)d >= n_s1) return;
    GridMeta m = *meta_ptr;
    if (m.n2 <= 0) return;

    S1DoubF s1 = s1_arr[d];
    if (s1.old_flag && !p.has_new_s2) return;

    float r_pos_pad = p.r_pos_f + 1e-5f;
    if (s1.ap + r_pos_pad < m.x0 || s1.bp + r_pos_pad < m.y0 ||
        (s1.ap - r_pos_pad - m.x0) * m.inv_cell >= (float)m.nx ||
        (s1.bp - r_pos_pad - m.y0) * m.inv_cell >= (float)m.ny) {
        return;
    }

    int ylo = clip_int((int)((s1.bp - r_pos_pad - m.y0) * m.inv_cell), m.ny);
    int yhi = clip_int((int)((s1.bp + r_pos_pad - m.y0) * m.inv_cell), m.ny);
    int xlo = clip_int((int)((s1.ap - r_pos_pad - m.x0) * m.inv_cell), m.nx);
    int xhi = clip_int((int)((s1.ap + r_pos_pad - m.x0) * m.inv_cell), m.nx);

    float r_vel_s = p.r_vel_pad * 1.0001f + 1e-9f;
    int xl = vbin_f(s1.vxp - r_vel_s, m.vg_scale, m.sub_n);
    int xh = vbin_f(s1.vxp + r_vel_s, m.vg_scale, m.sub_n);
    int yl = vbin_f(s1.vyp - r_vel_s, m.vg_scale, m.sub_n);
    int yh = vbin_f(s1.vyp + r_vel_s, m.vg_scale, m.sub_n);

    for (int gy = ylo; gy <= yhi; gy++) {
        int row_off = gy * m.nx;
        for (int gx = xlo; gx <= xhi; gx++) {
            int cell = row_off + gx;
            int adr = vg_where[cell];
            int y_end = adr ? yh : yl;
            for (int yy = yl; yy <= y_end; yy++) {
                int k0 = adr ? vg_start[adr + yy * m.sub_n + xl] : g2_start[cell];
                int k1 = adr ? vg_start[adr + yy * m.sub_n + xh + 1] : g2_start[cell + 1];
                for (int k = k0; k < k1; k++) {
                    SDoubF s2 = s2_arr[k];
                    if (s1.old_flag && s2.i < 0) continue;
                    if (fabs(s2.a0 - s1.ap) > p.r_pos_f || fabs(s2.b0 - s1.bp) > p.r_pos_f) continue;
                    if (fabs(s2.vx - s1.vxp) > p.r_vel_f || fabs(s2.vy - s1.vyp) > p.r_vel_f) continue;
                    if (fabs(s2.mag - s1.mp) > p.r_mag_f) continue;

                    int i2 = s2.i & 0x7fffffff;
                    GPUDetW d0 = dets[s1.q0];
                    GPUDetW d1 = dets[s1.q1];
                    GPUDetW d2 = dets[i2];
                    GPUDetW d3 = dets[s2.j];

                    if (!mag_alike_w(d0, d2, p.mag_chi_f)) continue;
                    if (!mag_alike_w(d0, d3, p.mag_chi_f)) continue;
                    if (!mag_alike_w(d1, d2, p.mag_chi_f)) continue;
                    if (!mag_alike_w(d1, d3, p.mag_chi_f)) continue;

                    float state[6];
                    if (!fit5_direct(d0, d1, d2, d3, p, state)) continue;

                    int r0 = s1.q0, r1 = s1.q1, r2 = i2, r3 = s2.j;
                    sort4_t(r0, r1, r2, r3);
                    uint pos = atomic_fetch_add_explicit(out_counter, 1u, memory_order_relaxed);
                    if (pos < p.max_out) {
                        out_gpu[pos] = (HLQuadF){ r0, r1, r2, r3, state[0], state[1], state[2], state[3], state[4], state[5] };
                    }
                }
            }
        }
    }
}
