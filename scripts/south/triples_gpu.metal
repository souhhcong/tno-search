#include <metal_stdlib>
using namespace metal;

#define AS_VAL 206264.80624709636

struct GPUDet {
    float x_hi, x_lo;
    float y_hi, y_lo;
    float t_hi, t_lo;
    float px_hi, px_lo;
    float py_hi, py_lo;
    float ex, ey, ez;
    float mag, var;
    float _pad;
};

struct GridMeta {
    float x0, y0, size, inv_size;
    float x1, y1, px0, px1;
    float py0, py1, span, radius;
    float ex, ey, ez;
    int nx, ny, n;
    int start_off, item_off, area_off, area_stride;
    int d0_idx;
};

struct PairDesc {
    int c_grid;
    int mid_off;
    int nm;
};

struct WorkItem {
    int pair_idx;
    int a_det;
};

struct ACPair {
    uint pair_s;   // (pair_idx << 4) | s
    int a_det;
    int c_det;
};

struct TripleOut {
    int a_det;
    int b_det;
    int c_det;
    float g;
    float w;
};

struct IndirectArgs {
    uint tg_x, tg_y, tg_z;
};

struct TriplesParams {
    float gmin, gmax, step;
    float fastest, tol, dimmest;
    float east_x, east_y, mag_limit;
    int bins, prograde, n_work, lanes;
    uint max_ac, max_out;
};

inline int clip_int(float v, int n) {
    return v < 0.0f ? 0 : (v >= (float)n ? n - 1 : (int)v);
}

inline float hypot2(float x, float y) {
    return sqrt(x * x + y * y);
}

// Error-free subtraction of two hi+lo pseudo-double values.
inline float dd_sub(float ah, float al, float bh, float bl) {
    float s = ah - bh;
    float bb = s - ah;
    float e = (ah - (s - bb)) - (bh + bb);
    return s + (e + (al - bl));
}

inline bool alike_f(const thread GPUDet &a, const thread GPUDet &b, float dimmest_f, float mag_limit_f) {
    float d = a.mag - b.mag;
    if (mag_limit_f > 0.0f) return fabs(d) < mag_limit_f;
    return d * d < dimmest_f * (a.var + b.var);
}

// ---------------------------------------------------------------------------
// Kernel 1: find candidate (a, c) pairs for each (work_item, g-bin)
// ---------------------------------------------------------------------------
kernel void find_ac_pairs(
    device const GPUDet *dets       [[buffer(0)]],
    device const GridMeta *grids    [[buffer(1)]],
    device const int *grid_start    [[buffer(2)]],
    device const int *grid_item     [[buffer(3)]],
    device const PairDesc *pairs    [[buffer(4)]],
    device const WorkItem *work     [[buffer(5)]],
    constant TriplesParams &p       [[buffer(6)]],
    device ACPair *ac_buf           [[buffer(7)]],
    device atomic_uint *counters    [[buffer(8)]], // [0]=n_ac
    uint2 gid                       [[thread_position_in_grid]]
) {
    if ((int)gid.x >= p.n_work || (int)gid.y >= p.bins) return;
    WorkItem wi = work[gid.x];
    int s = (int)gid.y;
    PairDesc pd = pairs[wi.pair_idx];
    GridMeta gc = grids[pd.c_grid];
    if (gc.n <= 0) return;

    GPUDet da = dets[wi.a_det];
    GPUDet dc0 = dets[gc.d0_idx];

    float lo = p.gmin + (float)s * p.step;
    float mid = lo + 0.5f * p.step;
    float hi = p.gmin + (float)(s + 1) * p.step;
    float min_east = 0.12f * p.fastest * pow(lo, 1.5f);
    float speed = p.fastest * pow(hi, 1.5f);
    float wmost = speed / (float)AS_VAL;
    float drift = (float)AS_VAL * p.gmax * 0.0175f + p.fastest * pow(p.gmax, 1.5f);
    float driftc = drift * gc.span;

    float dt = dd_sub(dc0.t_hi, dc0.t_lo, da.t_hi, da.t_lo);
    float da_px = da.px_hi + da.px_lo;
    float da_py = da.py_hi + da.py_lo;
    float dpx = (float)AS_VAL * dc0.ex - da.x_hi * dc0.ez - da_px;
    float dpy = (float)AS_VAL * dc0.ey - da.y_hi * dc0.ez - da_py;
    float cx = da.x_hi - mid * dpx;
    float cy = da.y_hi - mid * dpy;
    float hdp = hypot2(dpx, dpy);
    float reach = speed * (dt + 1.0f) + 0.5f * p.step * hdp;
    reach += driftc + (hi * fabs(dc0.ez) + wmost * (dt + 1.0f)) * (reach + mid * hdp) * 1.1f + 5.0f;
    float reach_f = reach * 1.002f + 2.0f;

    int y0 = clip_int((cy - reach_f - gc.y0) * gc.inv_size, gc.ny);
    int y1 = clip_int((cy + reach_f - gc.y0) * gc.inv_size, gc.ny);
    int x0 = clip_int((cx - reach_f - gc.x0) * gc.inv_size, gc.nx);
    int x1 = clip_int((cx + reach_f - gc.x0) * gc.inv_size, gc.nx);

    float dimmest_f = p.dimmest * 1.0005f + 1e-5f;
    float mag_limit_f = p.mag_limit > 0.0f ? (p.mag_limit * 1.0005f + 1e-5f) : 0.0f;

    uint pair_s = ((uint)wi.pair_idx << 4) | (uint)s;
    for (int gy = y0; gy <= y1; gy++) {
        int row = gc.start_off + gy * gc.nx;
        int k0 = grid_start[row + x0];
        int k1 = grid_start[row + x1 + 1];
        for (int k = k0; k < k1; k++) {
            int c_det = grid_item[gc.item_off + k];
            GPUDet dc = dets[c_det];
            if (!alike_f(da, dc, dimmest_f, mag_limit_f)) continue;

            float T = dd_sub(dc.t_hi, dc.t_lo, da.t_hi, da.t_lo);
            float dx = dd_sub(dc.x_hi, dc.x_lo, da.x_hi, da.x_lo);
            float dy = dd_sub(dc.y_hi, dc.y_lo, da.y_hi, da.y_lo);
            float qx = dd_sub(dc.px_hi, dc.px_lo, da.px_hi, da.px_lo);
            float qy = dd_sub(dc.py_hi, dc.py_lo, da.py_hi, da.py_lo);
            float hq = hypot2(qx, qy);
            float hd = hypot2(dx, dy);
            float ux = dx + mid * qx;
            float uy = dy + mid * qy;
            if (hypot2(ux, uy) > speed * T + 0.5f * p.step * hq + wmost * T * hd + 1.05f) continue;

            if (p.prograde) {
                float along = p.east_x * ux + p.east_y * uy;
                float across = fabs(p.east_x * uy - p.east_y * ux);
                float pad = 0.5f * p.step * hq + wmost * T * hd + 3.05f;
                if (along + pad < min_east * T || across > 0.83f * speed * T + pad || across > 1.5f * along + 2.0f * pad) continue;
            }

            float q2 = qx * qx + qy * qy;
            float best = clamp(-(dx * qx + dy * qy) / max(q2, 1e-20f), lo, hi);
            float ux0 = dx + best * qx;
            float uy0 = dy + best * qy;
            float bound = speed * T + 1.05f + wmost * T * hd;
            if (ux0 * ux0 + uy0 * uy0 > bound * bound) continue;

            uint pos = atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
            if (pos < p.max_ac) {
                ac_buf[pos] = (ACPair){ pair_s, wi.a_det, c_det };
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: set indirect dispatch size for scan_middle
// ---------------------------------------------------------------------------
kernel void set_mid_indirect(
    device const uint *counters     [[buffer(0)]],
    constant TriplesParams &p       [[buffer(1)]],
    device IndirectArgs *args       [[buffer(2)]],
    uint tid                        [[thread_position_in_grid]]
) {
    if (tid == 0u) {
        uint n_ac = min(counters[0], p.max_ac);
        uint total_threads = n_ac * (uint)p.lanes;
        args->tg_x = (total_threads + 255u) / 256u;
        args->tg_y = 1u;
        args->tg_z = 1u;
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: scan middle nights and emit TripleOut directly on GPU
// ---------------------------------------------------------------------------
kernel void scan_middle(
    device const GPUDet *dets       [[buffer(0)]],
    device const GridMeta *grids    [[buffer(1)]],
    device const int *grid_start    [[buffer(2)]],
    device const int *grid_item     [[buffer(3)]],
    device const int *grid_area     [[buffer(4)]],
    device const PairDesc *pairs    [[buffer(5)]],
    device const int *pair_mids     [[buffer(6)]],
    device const ACPair *ac_buf     [[buffer(7)]],
    constant TriplesParams &p       [[buffer(8)]],
    device TripleOut *out_buf       [[buffer(9)]],
    device atomic_uint *counters    [[buffer(10)]], // [0]=n_ac, [1]=n_out
    uint gidx                       [[thread_position_in_grid]]
) {
    uint n_ac = min(atomic_load_explicit(&counters[0], memory_order_relaxed), p.max_ac);
    uint ac_idx = gidx / (uint)p.lanes;
    if (ac_idx >= n_ac) return;
    uint lane = gidx % (uint)p.lanes;

    ACPair ac = ac_buf[ac_idx];
    int pair_idx = (int)(ac.pair_s >> 4);
    int s = (int)(ac.pair_s & 15u);
    PairDesc pd = pairs[pair_idx];
    GridMeta gc = grids[pd.c_grid];

    GPUDet da = dets[ac.a_det];
    GPUDet dc = dets[ac.c_det];
    GPUDet dc0 = dets[gc.d0_idx];

    float lo = p.gmin + (float)s * p.step;
    float mid = lo + 0.5f * p.step;
    float hi = p.gmin + (float)(s + 1) * p.step;
    float speed = p.fastest * pow(hi, 1.5f);
    float wmost = speed / (float)AS_VAL;
    float drift = (float)AS_VAL * p.gmax * 0.0175f + p.fastest * pow(p.gmax, 1.5f);

    float dt = dd_sub(dc0.t_hi, dc0.t_lo, da.t_hi, da.t_lo);
    float T = dd_sub(dc.t_hi, dc.t_lo, da.t_hi, da.t_lo);
    float dx = dd_sub(dc.x_hi, dc.x_lo, da.x_hi, da.x_lo);
    float dy = dd_sub(dc.y_hi, dc.y_lo, da.y_hi, da.y_lo);
    float qx = dd_sub(dc.px_hi, dc.px_lo, da.px_hi, da.px_lo);
    float qy = dd_sub(dc.py_hi, dc.py_lo, da.py_hi, da.py_lo);

    float da_px = da.px_hi + da.px_lo, da_py = da.py_hi + da.py_lo;
    float dc_px = dc.px_hi + dc.px_lo, dc_py = dc.py_hi + dc.py_lo;
    float pu = da.x_hi + mid * da_px;
    float pv = da.y_hi + mid * da_py;
    float du = dx + mid * qx;
    float dv = dy + mid * qy;
    float max_par = max(max(fabs(da_px), fabs(dc_px)), max(fabs(da_py), fabs(dc_py)));
    float pad0 = p.tol + 1e-3f + 0.5f * p.step * max_par + wmost * T * max(fabs(dc.x_hi), fabs(dc.y_hi));
    float rate = max(fabs(du), fabs(dv)) / max(T, 1e-6f);
    float shift = 0.5f * p.step * max(fabs(da_px), fabs(da_py));
    float extent = max(fabs(da.x_hi), fabs(da.y_hi));

    float dimmest_f = p.dimmest * 1.0005f + 1e-5f;
    float mag_limit_f = p.mag_limit > 0.0f ? (p.mag_limit * 1.0005f + 1e-5f) : 0.0f;
    float tol_f = p.tol * 1.01f;

    for (int mi = (int)lane; mi < pd.nm; mi += p.lanes) {
        int m_grid = pair_mids[pd.mid_off + mi];
        GridMeta gm = grids[m_grid];
        if (gm.n <= 0) continue;

        float n_xmin = gm.x0 + min(lo * gm.px0, hi * gm.px0);
        float n_xmax = gm.x1 + max(lo * gm.px1, hi * gm.px1);
        float n_ymin = gm.y0 + min(lo * gm.py0, hi * gm.py0);
        float n_ymax = gm.y1 + max(lo * gm.py1, hi * gm.py1);
        float n_drift = drift * gm.span;

        GPUDet db0 = dets[gm.d0_idx];
        float tb0 = dd_sub(db0.t_hi, db0.t_lo, da.t_hi, da.t_lo);
        float tb = tb0 + gm.span;
        float room = (shift + 1.0001f + p.tol + tb * (speed + wmost * (extent + gm.radius))) * 1.005f + 2.0f;
        if (tb <= dt - gc.span - 1e-3f && tb >= 2.0f * gm.span + 1e-3f &&
            (pu < n_xmin - room || pu > n_xmax + room ||
             pv < n_ymin - room || pv > n_ymax + room)) {
            continue;
        }

        float f = tb0 / T;
        float lean = 1.0f - mid * db0.ez;
        float pad = (pad0 + gm.span * rate + wmost * T * gm.radius) * 1.005f + 2.0f;
        float u = pu + f * du;
        float v = pv + f * dv;
        if (T > 0.0f && f * T >= gm.span + 1e-3f && (1.0f - f) * T >= gm.span + 1e-3f &&
            (u < n_xmin - pad || u > n_xmax + pad || v < n_ymin - pad || v > n_ymax + pad)) {
            continue;
        }

        float mx = (da.x_hi + mid * da_px + f * du - (float)AS_VAL * mid * db0.ex) / lean;
        float my = (da.y_hi + mid * da_py + f * dv - (float)AS_VAL * mid * db0.ey) / lean;
        float rx = (float)AS_VAL * db0.ex - mx * db0.ez - da_px - f * qx;
        float ry = (float)AS_VAL * db0.ey - my * db0.ez - da_py - f * qy;
        float radial = wmost * f * T * hypot2(mx - dc.x_hi, my - dc.y_hi);
        float ball = 1.1f * (0.5f * p.step * hypot2(rx, ry) + radial) + p.tol + n_drift + 1.0f;
        float bx = ball, by = ball;
        if (ball > gm.size && T > 0.0f) {
            float lean_min = 1.0f - hi * (fabs(db0.ez) + gm.ez) - wmost * (fabs(f * T) + gm.span);
            if (lean_min > 0.5f) {
                float radial_span = wmost * (fabs(f * T) + gm.span);
                float drift_x = hi * ((float)AS_VAL * gm.ex + fabs(mx) * gm.ez) + gm.span / T * (fabs(du) + 0.5f * p.step * fabs(qx));
                float drift_y = hi * ((float)AS_VAL * gm.ey + fabs(my) * gm.ez) + gm.span / T * (fabs(dv) + 0.5f * p.step * fabs(qy));
                bx = min(bx, (p.tol + 1e-3f + drift_x + radial_span * fabs(mx - dc.x_hi) + 0.5f * p.step * fabs(rx)) / lean_min);
                by = min(by, (p.tol + 1e-3f + drift_y + radial_span * fabs(my - dc.y_hi) + 0.5f * p.step * fabs(ry)) / lean_min);
            }
        }
        float bx_f = bx * 1.005f + 2.0f;
        float by_f = by * 1.005f + 2.0f;
        int yl = clip_int((my - by_f - gm.y0) * gm.inv_size, gm.ny);
        int yh = clip_int((my + by_f - gm.y0) * gm.inv_size, gm.ny);
        int xl = clip_int((mx - bx_f - gm.x0) * gm.inv_size, gm.nx);
        int xh = clip_int((mx + bx_f - gm.x0) * gm.inv_size, gm.nx);

        if (yh - yl >= 4 && gm.area_off >= 0) {
            int st = gm.area_stride;
            device const int *top = grid_area + gm.area_off + (yh / 8 + 1) * st;
            device const int *bot = grid_area + gm.area_off + (yl / 8) * st;
            if (top[xh / 8 + 1] - top[xl / 8] == bot[xh / 8 + 1] - bot[xl / 8]) continue;
        }

        for (int gy = yl; gy <= yh; gy++) {
            int row = gm.start_off + gy * gm.nx;
            int idx0 = grid_start[row + xl];
            int idx1 = grid_start[row + xh + 1];
            for (int idx = idx0; idx < idx1; idx++) {
                int b_det = grid_item[gm.item_off + idx];
                GPUDet dj = dets[b_det];
                if (!alike_f(da, dj, dimmest_f, mag_limit_f) || !alike_f(dc, dj, dimmest_f, mag_limit_f)) continue;

                float t_b = dd_sub(dj.t_hi, dj.t_lo, da.t_hi, da.t_lo);
                float h = t_b / T;
                float Rx = dd_sub(dj.px_hi, dj.px_lo, da.px_hi, da.px_lo) - h * qx;
                float Ry = dd_sub(dj.py_hi, dj.py_lo, da.py_hi, da.py_lo) - h * qy;
                float RR = Rx * Rx + Ry * Ry;
                if (!(RR > 0.0f)) continue;
                float Ex = dd_sub(dj.x_hi, dj.x_lo, da.x_hi, da.x_lo) - h * dx;
                float Ey = dd_sub(dj.y_hi, dj.y_lo, da.y_hi, da.y_lo) - h * dy;
                float Wx = t_b * dd_sub(dj.x_hi, dj.x_lo, dc.x_hi, dc.x_lo);
                float Wy = t_b * dd_sub(dj.y_hi, dj.y_lo, dc.y_hi, dc.y_lo);

                float side = Ex * Ry - Ey * Rx;
                float lever = Wx * Ry - Wy * Rx;
                float w = fabs(lever) > 0.0f ? (-side / lever) : 0.0f;
                w = clamp(w, -wmost, wmost);
                float ex = Ex + w * Wx;
                float ey = Ey + w * Wy;
                float g = clamp(-(ex * Rx + ey * Ry) / RR, p.gmin, p.gmax);
                if (g < lo || (g >= hi && s < p.bins - 1)) continue;
                if (hypot2(ex + g * Rx, ey + g * Ry) > tol_f) continue;

                float vx = (1.0f + w * T) * dx + g * qx;
                float vy = (1.0f + w * T) * dy + g * qy;
                float most_v = p.fastest * pow(g, 1.5f) * T + 1.0f;
                if (p.prograde) {
                    float along = p.east_x * vx + p.east_y * vy;
                    float across = fabs(p.east_x * vy - p.east_y * vx);
                    if (along < 0.14f * most_v || across > 1.42f * along || vx * vx + vy * vy < 0.065f * most_v * most_v) continue;
                }
                float wt = w * (float)AS_VAL * T;
                if (vx * vx + vy * vy + wt * wt > most_v * most_v) {
                    float left = most_v * most_v - vx * vx - vy * vy;
                    if (left < 0.0f) continue;
                    w = copysign(sqrt(left) / (float)AS_VAL / T, w);
                    ex = Ex + w * Wx;
                    ey = Ey + w * Wy;
                    if (hypot2(ex + g * Rx, ey + g * Ry) > tol_f) continue;
                }

                uint pos = atomic_fetch_add_explicit(&counters[1], 1u, memory_order_relaxed);
                if (pos < p.max_out) {
                    out_buf[pos] = (TripleOut){ ac.a_det, b_det, ac.c_det, g, w };
                }
            }
        }
    }
}
