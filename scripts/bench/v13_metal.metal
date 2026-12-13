#include <metal_stdlib>
using namespace metal;

/* ============================================================================
 * Part 1: Packed float2 (p, f) + 4-pixel-per-thread tiled score_dist + pruned
 * ============================================================================ */

kernel void pack_pf(
    device const float *p [[buffer(0)]],
    device const float *f [[buffer(1)]],
    device float2 *pf [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) pf[i] = float2(p[i], f[i]);
}

/* 4 horizontal pixels per thread, threadgroup-tiled shifts/bonus (T_TILE=64). */
kernel void score_dist_tiled(
    device const float2 *pf [[buffer(0)]],
    device const uint *shifts [[buffer(1)]],
    device const float *bonus [[buffer(2)]],
    constant uint *cfg [[buffer(3)]], /* {stride, width, nights, height, width4} */
    device float *high [[buffer(4)]],
    device float *low [[buffer(5)]],
    device int *hi [[buffer(6)]],
    device int *lo [[buffer(7)]],
    constant uint2 &range [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint stride = cfg[0], width = cfg[1], nights = cfg[2], height = cfg[3], width4 = cfg[4];
    uint pixels4 = height * width4;
    bool active = gid < pixels4;
    uint y = active ? (gid / width4) : 0u;
    uint x0 = active ? ((gid % width4) * 4u) : 0u;
    uint start = y * stride + x0;
    uint out0 = y * width + x0;
    bool ok1 = active && (x0 + 1u < width);
    bool ok2 = active && (x0 + 2u < width);
    bool ok3 = active && (x0 + 3u < width);

    float bh0 = -INFINITY, bh1 = -INFINITY, bh2 = -INFINITY, bh3 = -INFINITY;
    float bl0 = -INFINITY, bl1 = -INFINITY, bl2 = -INFINITY, bl3 = -INFINITY;
    int wh0 = 0, wh1 = 0, wh2 = 0, wh3 = 0;
    int wl0 = 0, wl1 = 0, wl2 = 0, wl3 = 0;
    if (range.x && active) {
        bh0 = high[out0]; bl0 = low[out0]; wh0 = hi[out0]; wl0 = lo[out0];
        if (ok1) { bh1 = high[out0+1u]; bl1 = low[out0+1u]; wh1 = hi[out0+1u]; wl1 = lo[out0+1u]; }
        if (ok2) { bh2 = high[out0+2u]; bl2 = low[out0+2u]; wh2 = hi[out0+2u]; wl2 = lo[out0+2u]; }
        if (ok3) { bh3 = high[out0+3u]; bl3 = low[out0+3u]; wh3 = hi[out0+3u]; wl3 = lo[out0+3u]; }
    }

    threadgroup uint tg_shifts[64 * 16];
    threadgroup float tg_bon[64];
    bool use_tg = (nights <= 16u);

    for (uint tb = range.x; tb < range.y; tb += 64u) {
        uint tc = min(64u, range.y - tb);
        if (use_tg) {
            if (tid < tc) tg_bon[tid] = bonus[tb + tid];
            uint total_s = tc * nights;
            for (uint s = tid; s < total_s; s += 128u) {
                tg_shifts[s] = shifts[tb * nights + s];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (active) {
            for (uint lt = 0u; lt < tc; ++lt) {
                uint t = tb + lt;
                float2 s0 = float2(0.0f), s1 = float2(0.0f), s2 = float2(0.0f), s3 = float2(0.0f);
                uint base_s = use_tg ? (lt * nights) : (t * nights);
                for (uint k = 0u; k < nights; ++k) {
                    uint j = start + (use_tg ? tg_shifts[base_s + k] : shifts[base_s + k]);
                    s0 += pf[j];
                    if (ok1) s1 += pf[j + 1u];
                    if (ok2) s2 += pf[j + 2u];
                    if (ok3) s3 += pf[j + 3u];
                }
                float bon = use_tg ? tg_bon[lt] : bonus[t];
                int ti = int(t);
                if (s0.y > 0.0f) {
                    float v = s0.x * rsqrt(max(s0.y, 1e-30f));
                    float sp = v + bon, sn = -v + bon;
                    if (sp > bh0) { bh0 = sp; wh0 = ti; }
                    if (sn > bl0) { bl0 = sn; wl0 = ti; }
                }
                if (ok1 && s1.y > 0.0f) {
                    float v = s1.x * rsqrt(max(s1.y, 1e-30f));
                    float sp = v + bon, sn = -v + bon;
                    if (sp > bh1) { bh1 = sp; wh1 = ti; }
                    if (sn > bl1) { bl1 = sn; wl1 = ti; }
                }
                if (ok2 && s2.y > 0.0f) {
                    float v = s2.x * rsqrt(max(s2.y, 1e-30f));
                    float sp = v + bon, sn = -v + bon;
                    if (sp > bh2) { bh2 = sp; wh2 = ti; }
                    if (sn > bl2) { bl2 = sn; wl2 = ti; }
                }
                if (ok3 && s3.y > 0.0f) {
                    float v = s3.x * rsqrt(max(s3.y, 1e-30f));
                    float sp = v + bon, sn = -v + bon;
                    if (sp > bh3) { bh3 = sp; wh3 = ti; }
                    if (sn > bl3) { bl3 = sn; wl3 = ti; }
                }
            }
        }
        if (use_tg) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        high[out0] = bh0; low[out0] = bl0; hi[out0] = wh0; lo[out0] = wl0;
        if (ok1) { high[out0+1u] = bh1; low[out0+1u] = bl1; hi[out0+1u] = wh1; lo[out0+1u] = wl1; }
        if (ok2) { high[out0+2u] = bh2; low[out0+2u] = bl2; hi[out0+2u] = wh2; lo[out0+2u] = wl2; }
        if (ok3) { high[out0+3u] = bh3; low[out0+3u] = bl3; hi[out0+3u] = wh3; lo[out0+3u] = wl3; }
    }
}

/* Unrolled 8-night specialization of score_dist_tiled. */
kernel void score_dist_tiled_n8(
    device const float2 *pf [[buffer(0)]],
    device const uint *shifts [[buffer(1)]],
    device const float *bonus [[buffer(2)]],
    constant uint *cfg [[buffer(3)]],
    device float *high [[buffer(4)]],
    device float *low [[buffer(5)]],
    device int *hi [[buffer(6)]],
    device int *lo [[buffer(7)]],
    constant uint2 &range [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint stride = cfg[0], width = cfg[1], height = cfg[3], width4 = cfg[4];
    uint pixels4 = height * width4;
    bool active = gid < pixels4;
    uint y = active ? (gid / width4) : 0u;
    uint x0 = active ? ((gid % width4) * 4u) : 0u;
    uint start = y * stride + x0;
    uint out0 = y * width + x0;
    bool full4 = active && (x0 + 3u < width);
    bool ok1 = active && (x0 + 1u < width);
    bool ok2 = active && (x0 + 2u < width);
    bool ok3 = full4;

    float bh0 = -INFINITY, bh1 = -INFINITY, bh2 = -INFINITY, bh3 = -INFINITY;
    float bl0 = -INFINITY, bl1 = -INFINITY, bl2 = -INFINITY, bl3 = -INFINITY;
    int wh0 = 0, wh1 = 0, wh2 = 0, wh3 = 0;
    int wl0 = 0, wl1 = 0, wl2 = 0, wl3 = 0;
    if (range.x && active) {
        bh0 = high[out0]; bl0 = low[out0]; wh0 = hi[out0]; wl0 = lo[out0];
        if (ok1) { bh1 = high[out0+1u]; bl1 = low[out0+1u]; wh1 = hi[out0+1u]; wl1 = lo[out0+1u]; }
        if (ok2) { bh2 = high[out0+2u]; bl2 = low[out0+2u]; wh2 = hi[out0+2u]; wl2 = lo[out0+2u]; }
        if (ok3) { bh3 = high[out0+3u]; bl3 = low[out0+3u]; wh3 = hi[out0+3u]; wl3 = lo[out0+3u]; }
    }

    threadgroup uint tg_shifts[64 * 8];
    threadgroup float tg_bon[64];

    for (uint tb = range.x; tb < range.y; tb += 64u) {
        uint tc = min(64u, range.y - tb);
        if (tid < tc) tg_bon[tid] = bonus[tb + tid];
        uint total_s = tc * 8u;
        for (uint s = tid; s < total_s; s += 128u) {
            tg_shifts[s] = shifts[tb * 8u + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (full4) {
            for (uint lt = 0u; lt < tc; ++lt) {
                float2 s0 = float2(0.0f), s1 = float2(0.0f), s2 = float2(0.0f), s3 = float2(0.0f);
                uint bs = lt * 8u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) {
                    uint j = start + tg_shifts[bs + k];
                    s0 += pf[j];
                    s1 += pf[j + 1u];
                    s2 += pf[j + 2u];
                    s3 += pf[j + 3u];
                }
                float bon = tg_bon[lt];
                int ti = int(tb + lt);
                if (s0.y > 0.0f) {
                    float v = s0.x * rsqrt(max(s0.y, 1e-30f));
                    if (v + bon > bh0) { bh0 = v + bon; wh0 = ti; }
                    if (-v + bon > bl0) { bl0 = -v + bon; wl0 = ti; }
                }
                if (s1.y > 0.0f) {
                    float v = s1.x * rsqrt(max(s1.y, 1e-30f));
                    if (v + bon > bh1) { bh1 = v + bon; wh1 = ti; }
                    if (-v + bon > bl1) { bl1 = -v + bon; wl1 = ti; }
                }
                if (s2.y > 0.0f) {
                    float v = s2.x * rsqrt(max(s2.y, 1e-30f));
                    if (v + bon > bh2) { bh2 = v + bon; wh2 = ti; }
                    if (-v + bon > bl2) { bl2 = -v + bon; wl2 = ti; }
                }
                if (s3.y > 0.0f) {
                    float v = s3.x * rsqrt(max(s3.y, 1e-30f));
                    if (v + bon > bh3) { bh3 = v + bon; wh3 = ti; }
                    if (-v + bon > bl3) { bl3 = -v + bon; wl3 = ti; }
                }
            }
        } else if (active) {
            for (uint lt = 0u; lt < tc; ++lt) {
                float2 s0 = float2(0.0f), s1 = float2(0.0f), s2 = float2(0.0f);
                uint bs = lt * 8u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) {
                    uint j = start + tg_shifts[bs + k];
                    s0 += pf[j];
                    if (ok1) s1 += pf[j + 1u];
                    if (ok2) s2 += pf[j + 2u];
                }
                float bon = tg_bon[lt];
                int ti = int(tb + lt);
                if (s0.y > 0.0f) {
                    float v = s0.x * rsqrt(max(s0.y, 1e-30f));
                    if (v + bon > bh0) { bh0 = v + bon; wh0 = ti; }
                    if (-v + bon > bl0) { bl0 = -v + bon; wl0 = ti; }
                }
                if (ok1 && s1.y > 0.0f) {
                    float v = s1.x * rsqrt(max(s1.y, 1e-30f));
                    if (v + bon > bh1) { bh1 = v + bon; wh1 = ti; }
                    if (-v + bon > bl1) { bl1 = -v + bon; wl1 = ti; }
                }
                if (ok2 && s2.y > 0.0f) {
                    float v = s2.x * rsqrt(max(s2.y, 1e-30f));
                    if (v + bon > bh2) { bh2 = v + bon; wh2 = ti; }
                    if (-v + bon > bl2) { bl2 = -v + bon; wl2 = ti; }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        high[out0] = bh0; low[out0] = bl0; hi[out0] = wh0; lo[out0] = wl0;
        if (ok1) { high[out0+1u] = bh1; low[out0+1u] = bl1; hi[out0+1u] = wh1; lo[out0+1u] = wl1; }
        if (ok2) { high[out0+2u] = bh2; low[out0+2u] = bl2; hi[out0+2u] = wh2; lo[out0+2u] = wl2; }
        if (ok3) { high[out0+3u] = bh3; low[out0+3u] = bl3; hi[out0+3u] = wh3; lo[out0+3u] = wl3; }
    }
}

/* Exact 2-level branch-and-bound windowed pruning with 8-byte aligned half4 bounds. */
kernel void windows_pf_h4(
    device const float2 *pf [[buffer(0)]],
    device half4 *out [[buffer(1)]],
    constant uint4 &cfg [[buffer(2)]], /* {w, h, size, night} */
    uint i [[thread_position_in_grid]]
) {
    uint w = cfg.x, h = cfg.y, size = cfg.z;
    if (i >= w * h) return;
    uint x = i % w, y = i / w, base = cfg.w * w * h;
    float3 v = float3(-INFINITY, INFINITY, INFINITY);
    for (uint dy = 0u; dy < size; ++dy) {
        for (uint dx = 0u; dx < size; ++dx) {
            bool in_b = (x + dx < w) && (y + dy < h);
            float2 cur = in_b ? pf[base + (y + dy) * w + (x + dx)] : float2(0.0f);
            v = float3(max(v.x, cur.x), min(v.y, cur.x), min(v.z, cur.y));
        }
    }
    /* Conservative rounding so half4 upper bound is provably >= fp32 upper bound */
    float vx = clamp(v.x + fabs(v.x) * 0.002f + 1e-3f, -60000.0f, 60000.0f);
    float vy = clamp(v.y - fabs(v.y) * 0.002f - 1e-3f, -60000.0f, 60000.0f);
    float vz = clamp(max(0.0f, v.z * 0.998f - 1e-4f), 0.0f, 60000.0f);
    out[i] = half4(vx, vy, vz, 0.0f);
}

inline bool reachable_h4(
    device const half4 *win, device const uint *corner,
    uint start, uint nights, float bon_max, float least
) {
    float3 v = float3(0.0f);
    for (uint k = 0u; k < nights; ++k) v += float3(win[start + corner[k]].xyz);
    return max(v.x, -v.y) * rsqrt(max(v.z, 1e-30f)) + bon_max >= least;
}

inline bool reachable_h4_n8(
    device const half4 *win, device const uint *corner,
    uint start, float bon_max, float least
) {
    float3 v = float3(0.0f);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) v += float3(win[start + corner[k]].xyz);
    return max(v.x, -v.y) * rsqrt(max(v.z, 1e-30f)) + bon_max >= least;
}

/* 2D 16x8 threadgroup -> four 8x4 SIMD tiles for low warp divergence + high L1 reuse. */
kernel void score_dist_pruned_h4(
    device const float2 *pf [[buffer(0)]],
    device const uint *shifts [[buffer(1)]],
    device const float *bonus [[buffer(2)]],
    constant uint *cfg [[buffer(3)]], /* {stride, width, nights, height} */
    device float *high [[buffer(4)]],
    device float *low [[buffer(5)]],
    device int *hi [[buffer(6)]],
    device int *lo [[buffer(7)]],
    constant uint &n_coarse [[buffer(8)]],
    device const half4 *win [[buffer(9)]],
    device const uint *coarse [[buffer(10)]],
    device const uint *fine [[buffer(11)]],
    device const uint *first [[buffer(12)]],
    device const uint *begin [[buffer(13)]],
    device const uint *ids [[buffer(14)]],
    device const float *coarse_bon [[buffer(15)]],
    device const float *fine_bon [[buffer(16)]],
    constant float &least [[buffer(17)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint stride = cfg[0], width = cfg[1], nights = cfg[2], height = cfg[3];
    uint sub = tid >> 5u;
    uint x = tg.x * 16u + (sub & 1u) * 8u + (tid & 7u);
    uint y = tg.y * 8u + (sub >> 1u) * 4u + ((tid >> 3u) & 3u);
    if (x >= width || y >= height) return;

    uint start = y * stride + x;
    uint out_i = y * width + x;
    float bh = -INFINITY, bl = -INFINITY;
    int wh = 0, wl = 0;

    for (uint g = 0u; g < n_coarse; ++g) {
        if (!reachable_h4(win, coarse + g * nights, start, nights, coarse_bon[g], least)) continue;
        for (uint c = first[g]; c < first[g + 1u]; ++c) {
            if (!reachable_h4(win, fine + c * nights, start, nights, fine_bon[c], least)) continue;
            for (uint t = begin[c]; t < begin[c + 1u]; ++t) {
                float2 s = float2(0.0f);
                uint bs = t * nights;
                for (uint k = 0u; k < nights; ++k) s += pf[start + shifts[bs + k]];
                if (!(s.y > 0.0f)) continue;
                float v = s.x * rsqrt(max(s.y, 1e-30f));
                float bon = bonus[t];
                float sp = v + bon, sn = -v + bon;
                int id = int(ids[t]);
                if (sp > bh || (sp == bh && id < wh)) { bh = sp; wh = id; }
                if (sn > bl || (sn == bl && id < wl)) { bl = sn; wl = id; }
            }
        }
    }
    high[out_i] = bh; low[out_i] = bl; hi[out_i] = wh; lo[out_i] = wl;
}

kernel void score_dist_pruned_h4_n8(
    device const float2 *pf [[buffer(0)]],
    device const uint *shifts [[buffer(1)]],
    device const float *bonus [[buffer(2)]],
    constant uint *cfg [[buffer(3)]], /* {stride, width, nights, height} */
    device float *high [[buffer(4)]],
    device float *low [[buffer(5)]],
    device int *hi [[buffer(6)]],
    device int *lo [[buffer(7)]],
    constant uint &n_coarse [[buffer(8)]],
    device const half4 *win [[buffer(9)]],
    device const uint *coarse [[buffer(10)]],
    device const uint *fine [[buffer(11)]],
    device const uint *first [[buffer(12)]],
    device const uint *begin [[buffer(13)]],
    device const uint *ids [[buffer(14)]],
    device const float *coarse_bon [[buffer(15)]],
    device const float *fine_bon [[buffer(16)]],
    constant float &least [[buffer(17)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint stride = cfg[0], width = cfg[1], height = cfg[3];
    uint sub = tid >> 5u;
    uint x = tg.x * 16u + (sub & 1u) * 8u + (tid & 7u);
    uint y = tg.y * 8u + (sub >> 1u) * 4u + ((tid >> 3u) & 3u);
    if (x >= width || y >= height) return;

    uint start = y * stride + x;
    uint out_i = y * width + x;
    float bh = -INFINITY, bl = -INFINITY;
    int wh = 0, wl = 0;

    for (uint g = 0u; g < n_coarse; ++g) {
        if (!reachable_h4_n8(win, coarse + g * 8u, start, coarse_bon[g], least)) continue;
        for (uint c = first[g]; c < first[g + 1u]; ++c) {
            if (!reachable_h4_n8(win, fine + c * 8u, start, fine_bon[c], least)) continue;
            for (uint t = begin[c]; t < begin[c + 1u]; ++t) {
                float2 s = float2(0.0f);
                uint bs = t * 8u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) s += pf[start + shifts[bs + k]];
                if (!(s.y > 0.0f)) continue;
                float v = s.x * rsqrt(max(s.y, 1e-30f));
                float bon = bonus[t];
                float sp = v + bon, sn = -v + bon;
                int id = int(ids[t]);
                if (sp > bh || (sp == bh && id < wh)) { bh = sp; wh = id; }
                if (sn > bl || (sn == bl && id < wl)) { bl = sn; wl = id; }
            }
        }
    }
    high[out_i] = bh; low[out_i] = bl; hi[out_i] = wh; lo[out_i] = wl;
}

inline bool reachable_pos_h4(
    device const half4 *win, device const uint *corner,
    uint start, uint nights, float bon_max, float thr
) {
    float2 v = float2(0.0f);
    for (uint k = 0u; k < nights; ++k) v += float2(win[start + corner[k]].xz);
    return v.x * rsqrt(max(v.y, 1e-30f)) + bon_max >= thr;
}

inline bool reachable_pos_h4_n8(
    device const half4 *win, device const uint *corner,
    uint start, float bon_max, float thr
) {
    float2 v = float2(0.0f);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) v += float2(win[start + corner[k]].xz);
    return v.x * rsqrt(max(v.y, 1e-30f)) + bon_max >= thr;
}

inline bool reachable_pos_h4_n5(
    device const half4 *win, device const uint *corner,
    uint start, float bon_max, float thr
) {
    float2 v = float2(0.0f);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) v += float2(win[start + corner[k]].xz);
    return v.x * rsqrt(max(v.y, 1e-30f)) + bon_max >= thr;
}

/* Positive-only dynamic-threshold pruned scan (exact upper-bound tightening). */
kernel void score_dist_pruned_pos_h4(
    device const float2 *pf [[buffer(0)]],
    device const uint *shifts [[buffer(1)]],
    device const float *bonus [[buffer(2)]],
    constant uint *cfg [[buffer(3)]], /* {stride, width, nights, height} */
    device float *high [[buffer(4)]],
    device int *hi [[buffer(5)]],
    constant uint &n_coarse [[buffer(6)]],
    device const half4 *win [[buffer(7)]],
    device const uint *coarse [[buffer(8)]],
    device const uint *fine [[buffer(9)]],
    device const uint *first [[buffer(10)]],
    device const uint *begin [[buffer(11)]],
    device const uint *ids [[buffer(12)]],
    device const float *coarse_bon [[buffer(13)]],
    device const float *fine_bon [[buffer(14)]],
    constant float &least [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint stride = cfg[0], width = cfg[1], nights = cfg[2], height = cfg[3];
    uint sub = tid >> 5u;
    uint x = tg.x * 16u + (sub & 1u) * 8u + (tid & 7u);
    uint y = tg.y * 8u + (sub >> 1u) * 4u + ((tid >> 3u) & 3u);
    if (x >= width || y >= height) return;

    uint start = y * stride + x;
    uint out_i = y * width + x;
    float bh = -INFINITY;
    int wh = 0;

    for (uint g = 0u; g < n_coarse; ++g) {
        float thr = max(least, bh);
        if (!reachable_pos_h4(win, coarse + g * nights, start, nights, coarse_bon[g], thr)) continue;
        for (uint c = first[g]; c < first[g + 1u]; ++c) {
            thr = max(least, bh);
            if (!reachable_pos_h4(win, fine + c * nights, start, nights, fine_bon[c], thr)) continue;
            for (uint t = begin[c]; t < begin[c + 1u]; ++t) {
                float2 s = float2(0.0f);
                uint bs = t * nights;
                for (uint k = 0u; k < nights; ++k) s += pf[start + shifts[bs + k]];
                if (!(s.y > 0.0f)) continue;
                float sp = s.x * rsqrt(max(s.y, 1e-30f)) + bonus[t];
                int id = int(ids[t]);
                if (sp > bh || (sp == bh && id < wh)) { bh = sp; wh = id; }
            }
        }
    }
    high[out_i] = bh; hi[out_i] = wh;
}

kernel void score_dist_pruned_pos_h4_n8(
    device const float2 *pf [[buffer(0)]],
    device const uint *shifts [[buffer(1)]],
    device const float *bonus [[buffer(2)]],
    constant uint *cfg [[buffer(3)]], /* {stride, width, nights, height} */
    device float *high [[buffer(4)]],
    device int *hi [[buffer(5)]],
    constant uint &n_coarse [[buffer(6)]],
    device const half4 *win [[buffer(7)]],
    device const uint *coarse [[buffer(8)]],
    device const uint *fine [[buffer(9)]],
    device const uint *first [[buffer(10)]],
    device const uint *begin [[buffer(11)]],
    device const uint *ids [[buffer(12)]],
    device const float *coarse_bon [[buffer(13)]],
    device const float *fine_bon [[buffer(14)]],
    constant float &least [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint stride = cfg[0], width = cfg[1], height = cfg[3];
    uint sub = tid >> 5u;
    uint x = tg.x * 16u + (sub & 1u) * 8u + (tid & 7u);
    uint y = tg.y * 8u + (sub >> 1u) * 4u + ((tid >> 3u) & 3u);
    if (x >= width || y >= height) return;

    uint start = y * stride + x;
    uint out_i = y * width + x;
    float bh = -INFINITY;
    int wh = 0;

    for (uint g = 0u; g < n_coarse; ++g) {
        float thr = max(least, bh);
        if (!reachable_pos_h4_n8(win, coarse + g * 8u, start, coarse_bon[g], thr)) continue;
        for (uint c = first[g]; c < first[g + 1u]; ++c) {
            thr = max(least, bh);
            if (!reachable_pos_h4_n8(win, fine + c * 8u, start, fine_bon[c], thr)) continue;
            for (uint t = begin[c]; t < begin[c + 1u]; ++t) {
                float2 s = float2(0.0f);
                uint bs = t * 8u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) s += pf[start + shifts[bs + k]];
                if (!(s.y > 0.0f)) continue;
                float sp = s.x * rsqrt(max(s.y, 1e-30f)) + bonus[t];
                int id = int(ids[t]);
                if (sp > bh || (sp == bh && id < wh)) { bh = sp; wh = id; }
            }
        }
    }
    high[out_i] = bh; hi[out_i] = wh;
}

kernel void score_dist_pruned_pos_h4_n5(
    device const float2 *pf [[buffer(0)]],
    device const uint *shifts [[buffer(1)]],
    device const float *bonus [[buffer(2)]],
    constant uint *cfg [[buffer(3)]], /* {stride, width, nights, height} */
    device float *high [[buffer(4)]],
    device int *hi [[buffer(5)]],
    constant uint &n_coarse [[buffer(6)]],
    device const half4 *win [[buffer(7)]],
    device const uint *coarse [[buffer(8)]],
    device const uint *fine [[buffer(9)]],
    device const uint *first [[buffer(10)]],
    device const uint *begin [[buffer(11)]],
    device const uint *ids [[buffer(12)]],
    device const float *coarse_bon [[buffer(13)]],
    device const float *fine_bon [[buffer(14)]],
    constant float &least [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint stride = cfg[0], width = cfg[1], height = cfg[3];
    uint sub = tid >> 5u;
    uint x = tg.x * 16u + (sub & 1u) * 8u + (tid & 7u);
    uint y = tg.y * 8u + (sub >> 1u) * 4u + ((tid >> 3u) & 3u);
    if (x >= width || y >= height) return;

    uint start = y * stride + x;
    uint out_i = y * width + x;
    float bh = -INFINITY;
    int wh = 0;

    for (uint g = 0u; g < n_coarse; ++g) {
        float thr = max(least, bh);
        if (!reachable_pos_h4_n5(win, coarse + g * 5u, start, coarse_bon[g], thr)) continue;
        for (uint c = first[g]; c < first[g + 1u]; ++c) {
            thr = max(least, bh);
            if (!reachable_pos_h4_n5(win, fine + c * 5u, start, fine_bon[c], thr)) continue;
            for (uint t = begin[c]; t < begin[c + 1u]; ++t) {
                float2 s = float2(0.0f);
                uint bs = t * 5u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 5u; ++k) s += pf[start + shifts[bs + k]];
                if (!(s.y > 0.0f)) continue;
                float sp = s.x * rsqrt(max(s.y, 1e-30f)) + bonus[t];
                int id = int(ids[t]);
                if (sp > bh || (sp == bh && id < wh)) { bh = sp; wh = id; }
            }
        }
    }
    high[out_i] = bh; hi[out_i] = wh;
}

/* Zero-copy cropped anchor prep + global f_max reduction */
kernel void prep_crop_anchor(
    device const float *psi [[buffer(0)]],
    device const float *phi [[buffer(1)]],
    device float2 *pf_crop [[buffer(2)]],
    device atomic_uint *fmax_bits [[buffer(3)]],
    constant int *cfg [[buffer(4)]], /* {n_n, h_hi, w_hi, h_s, w_s, h_c, w_c, ox_s, oy_s, step} */
    constant float &cap [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    int n_n = cfg[0], h_hi = cfg[1], w_hi = cfg[2], h_s = cfg[3], w_s = cfg[4];
    int h_c = cfg[5], w_c = cfg[6], ox_s = cfg[7], oy_s = cfg[8], step = cfg[9];
    bool in_grid = (int(gid.x) < w_c && int(gid.y) < h_c && int(gid.z) < n_n);
    float f = 0.0f;
    if (in_grid) {
        int xs = int(gid.x) + ox_s;
        int ys = int(gid.y) + oy_s;
        float p = 0.0f;
        if (xs >= 0 && xs < w_s && ys >= 0 && ys < h_s) {
            uint idx = (gid.z * uint(h_hi) + uint(ys * step)) * uint(w_hi) + uint(xs * step);
            float a = psi[idx], b = phi[idx];
            bool ok = isfinite(a) && isfinite(b) && (b > 0.0f);
            if (ok) {
                f = b;
                float lim = cap * sqrt(f);
                p = clamp(a, -lim, lim);
            }
        }
        pf_crop[(gid.z * uint(h_c) + gid.y) * uint(w_c) + gid.x] = float2(p, f);
    }
    float sg_max = simd_max(f);
    if (simd_is_first() && sg_max > 0.0f) {
        atomic_fetch_max_explicit(fmax_bits, as_type<uint>(sg_max), memory_order_relaxed);
    }
}

/* Separable horizontal forward window [x..x+size-1] quantized conservatively into uchar2 */
kernel void win_h_u8(
    device const float2 *pf [[buffer(0)]],
    device uchar2 *tmp [[buffer(1)]],
    device const uint *fmax_bits [[buffer(2)]],
    constant uint4 &cfg [[buffer(3)]], /* {w, h, size, night} */
    constant float &cap [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = cfg.x, h = cfg.y, sz = cfg.z;
    if (gid.x >= w || gid.y >= h) return;
    float f_max = max(as_type<float>(fmax_bits[0]), 1e-30f);
    float inv_f = 1.0f / f_max;
    float inv_sf = rsqrt(f_max);
    float scale_p = 255.0f / (2.0f * cap);
    uint row = (cfg.w * h + gid.y) * w;
    float mx = -INFINITY, mn = INFINITY;
    for (uint dx = 0u; dx < sz; ++dx) {
        float2 c = (gid.x + dx < w) ? pf[row + gid.x + dx] : float2(0.0f);
        mx = max(mx, c.x);
        mn = min(mn, c.y);
    }
    int qp = int(ceil((mx * inv_sf + cap) * scale_p));
    int qf = int(floor((mn * inv_f) * 255.0f));
    tmp[gid.y * w + gid.x] = uchar2(uchar(clamp(qp, 0, 255)), uchar(clamp(qf, 0, 255)));
}

/* Separable vertical forward window [y..y+size-1] over uchar2 */
kernel void win_v_u8(
    device const uchar2 *tmp [[buffer(0)]],
    device uchar2 *out [[buffer(1)]],
    constant uint4 &cfg [[buffer(2)]], /* {w, h, size, night} */
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = cfg.x, h = cfg.y, sz = cfg.z;
    if (gid.x >= w || gid.y >= h) return;
    uchar mx = 0u, mn = 255u;
    for (uint dy = 0u; dy < sz; ++dy) {
        uchar2 c = (gid.y + dy < h) ? tmp[(gid.y + dy) * w + gid.x] : uchar2(128u, 0u);
        mx = max(mx, c.x);
        mn = min(mn, c.y);
    }
    out[gid.y * w + gid.x] = uchar2(mx, mn);
}

kernel void score_pruned_u8_n8(
    device const float2 *pf [[buffer(0)]],
    device const uint *shifts [[buffer(1)]],
    constant uint *cfg [[buffer(2)]], /* {stride, width, nights, height} */
    device float *high [[buffer(3)]],
    device int *hi [[buffer(4)]],
    constant uint &n_coarse [[buffer(5)]],
    device const uchar2 *win [[buffer(6)]],
    device const uint *coarse [[buffer(7)]],
    device const uint *fine [[buffer(8)]],
    device const uint *first [[buffer(9)]],
    device const uint *begin [[buffer(10)]],
    device const uint *ids [[buffer(11)]],
    constant float &least [[buffer(12)]],
    constant float &cap [[buffer(13)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint stride = cfg[0], width = cfg[1], height = cfg[3];
    uint sub = tid >> 5u;
    uint x = tg.x * 16u + (sub & 1u) * 8u + (tid & 7u);
    uint y = tg.y * 8u + (sub >> 1u) * 4u + ((tid >> 3u) & 3u);
    bool active = (x < width && y < height);

    uint start = active ? (y * stride + x) : 0u;
    uint out_i = y * width + x;
    float bh = -INFINITY;
    int wh = 0;

    const float p_bias = 127.5f * 8.0f;
    const uint bias_int = 1020u;
    const float k_scale = (255.0f / (4.0f * cap * cap)) * 0.9999f;
    float thr = least;
    float thr_sq = thr * thr;
    float thr_k = thr_sq * k_scale;

    threadgroup uint tg_c[64 * 8];
    for (uint gb = 0u; gb < n_coarse; gb += 64u) {
        uint gc = min(64u, n_coarse - gb);
        uint tot = gc * 8u;
        for (uint i = tid; i < tot; i += 128u) tg_c[i] = coarse[gb * 8u + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint lg = 0u; lg < gc; ++lg) {
                uint cb = lg * 8u;
                uint sp_q = 0u, sf_q = 0u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) {
                    uchar2 wv = win[start + tg_c[cb + k]];
                    sp_q += uint(wv.x);
                    sf_q += uint(wv.y);
                }
                if (sp_q <= bias_int) continue;
                float dp = float(sp_q) - p_bias;
                if (dp * dp < thr_k * float(sf_q)) continue;

                uint g = gb + lg;
                for (uint c = first[g]; c < first[g + 1u]; ++c) {
                    uint fb = c * 8u;
                    uint fp_q = 0u, ff_q = 0u;
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < 8u; ++k) {
                        uchar2 wv = win[start + fine[fb + k]];
                        fp_q += uint(wv.x);
                        ff_q += uint(wv.y);
                    }
                    if (fp_q <= bias_int) continue;
                    float dfp = float(fp_q) - p_bias;
                    if (dfp * dfp < thr_k * float(ff_q)) continue;

                    for (uint t = begin[c]; t < begin[c + 1u]; ++t) {
                        float2 s = float2(0.0f);
                        uint bs = t * 8u;
                        #pragma clang loop unroll(full)
                        for (uint k = 0u; k < 8u; ++k) s += pf[start + shifts[bs + k]];
                        if (s.y > 0.0f && s.x > 0.0f && s.x * s.x >= thr_sq * s.y) {
                            float sp = s.x * rsqrt(s.y);
                            int id = int(ids[t]);
                            if (sp > bh || (sp == bh && id < wh)) {
                                bh = sp; wh = id;
                                thr = max(least, bh);
                                thr_sq = thr * thr;
                                thr_k = thr_sq * k_scale;
                            }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) { high[out_i] = bh; hi[out_i] = wh; }
}

kernel void score_pruned_u8_n5(
    device const float2 *pf [[buffer(0)]],
    device const uint *shifts [[buffer(1)]],
    constant uint *cfg [[buffer(2)]], /* {stride, width, nights, height} */
    device float *high [[buffer(3)]],
    device int *hi [[buffer(4)]],
    constant uint &n_coarse [[buffer(5)]],
    device const uchar2 *win [[buffer(6)]],
    device const uint *coarse [[buffer(7)]],
    device const uint *fine [[buffer(8)]],
    device const uint *first [[buffer(9)]],
    device const uint *begin [[buffer(10)]],
    device const uint *ids [[buffer(11)]],
    constant float &least [[buffer(12)]],
    constant float &cap [[buffer(13)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint stride = cfg[0], width = cfg[1], height = cfg[3];
    uint sub = tid >> 5u;
    uint x = tg.x * 16u + (sub & 1u) * 8u + (tid & 7u);
    uint y = tg.y * 8u + (sub >> 1u) * 4u + ((tid >> 3u) & 3u);
    bool active = (x < width && y < height);

    uint start = active ? (y * stride + x) : 0u;
    uint out_i = y * width + x;
    float bh = -INFINITY;
    int wh = 0;

    const float p_bias = 127.5f * 5.0f;
    const uint bias_int = 637u;
    const float k_scale = (255.0f / (4.0f * cap * cap)) * 0.9999f;
    float thr = least;
    float thr_sq = thr * thr;
    float thr_k = thr_sq * k_scale;

    threadgroup uint tg_c[64 * 5];
    for (uint gb = 0u; gb < n_coarse; gb += 64u) {
        uint gc = min(64u, n_coarse - gb);
        uint tot = gc * 5u;
        for (uint i = tid; i < tot; i += 128u) tg_c[i] = coarse[gb * 5u + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint lg = 0u; lg < gc; ++lg) {
                uint cb = lg * 5u;
                uint sp_q = 0u, sf_q = 0u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 5u; ++k) {
                    uchar2 wv = win[start + tg_c[cb + k]];
                    sp_q += uint(wv.x);
                    sf_q += uint(wv.y);
                }
                if (sp_q <= bias_int) continue;
                float dp = float(sp_q) - p_bias;
                if (dp * dp < thr_k * float(sf_q)) continue;

                uint g = gb + lg;
                for (uint c = first[g]; c < first[g + 1u]; ++c) {
                    uint fb = c * 5u;
                    uint fp_q = 0u, ff_q = 0u;
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < 5u; ++k) {
                        uchar2 wv = win[start + fine[fb + k]];
                        fp_q += uint(wv.x);
                        ff_q += uint(wv.y);
                    }
                    if (fp_q <= bias_int) continue;
                    float dfp = float(fp_q) - p_bias;
                    if (dfp * dfp < thr_k * float(ff_q)) continue;

                    for (uint t = begin[c]; t < begin[c + 1u]; ++t) {
                        float2 s = float2(0.0f);
                        uint bs = t * 5u;
                        #pragma clang loop unroll(full)
                        for (uint k = 0u; k < 5u; ++k) s += pf[start + shifts[bs + k]];
                        if (s.y > 0.0f && s.x > 0.0f && s.x * s.x >= thr_sq * s.y) {
                            float sp = s.x * rsqrt(s.y);
                            int id = int(ids[t]);
                            if (sp > bh || (sp == bh && id < wh)) {
                                bh = sp; wh = id;
                                thr = max(least, bh);
                                thr_sq = thr * thr;
                                thr_k = thr_sq * k_scale;
                            }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) { high[out_i] = bh; hi[out_i] = wh; }
}

kernel void score_pruned_u8(
    device const float2 *pf [[buffer(0)]],
    device const uint *shifts [[buffer(1)]],
    constant uint *cfg [[buffer(2)]], /* {stride, width, nights, height} */
    device float *high [[buffer(3)]],
    device int *hi [[buffer(4)]],
    constant uint &n_coarse [[buffer(5)]],
    device const uchar2 *win [[buffer(6)]],
    device const uint *coarse [[buffer(7)]],
    device const uint *fine [[buffer(8)]],
    device const uint *first [[buffer(9)]],
    device const uint *begin [[buffer(10)]],
    device const uint *ids [[buffer(11)]],
    constant float &least [[buffer(12)]],
    constant float &cap [[buffer(13)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint stride = cfg[0], width = cfg[1], nights = cfg[2], height = cfg[3];
    uint sub = tid >> 5u;
    uint x = tg.x * 16u + (sub & 1u) * 8u + (tid & 7u);
    uint y = tg.y * 8u + (sub >> 1u) * 4u + ((tid >> 3u) & 3u);
    if (x >= width || y >= height) return;

    uint start = y * stride + x;
    uint out_i = y * width + x;
    float bh = -INFINITY;
    int wh = 0;

    const float p_bias = 127.5f * float(nights);
    const float k_scale = (255.0f / (4.0f * cap * cap)) * 0.9999f;

    for (uint g = 0u; g < n_coarse; ++g) {
        uint cb = g * nights;
        uint sp_q = 0u, sf_q = 0u;
        for (uint k = 0u; k < nights; ++k) {
            uchar2 wv = win[start + coarse[cb + k]];
            sp_q += uint(wv.x);
            sf_q += uint(wv.y);
        }
        float dp = float(sp_q) - p_bias;
        float thr = max(least, bh);
        if (dp <= 0.0f || dp * dp < (thr * thr * k_scale) * float(sf_q)) continue;

        for (uint c = first[g]; c < first[g + 1u]; ++c) {
            uint fb = c * nights;
            uint fp_q = 0u, ff_q = 0u;
            for (uint k = 0u; k < nights; ++k) {
                uchar2 wv = win[start + fine[fb + k]];
                fp_q += uint(wv.x);
                ff_q += uint(wv.y);
            }
            float dfp = float(fp_q) - p_bias;
            thr = max(least, bh);
            if (dfp <= 0.0f || dfp * dfp < (thr * thr * k_scale) * float(ff_q)) continue;

            float thr_sq = thr * thr;
            for (uint t = begin[c]; t < begin[c + 1u]; ++t) {
                float2 s = float2(0.0f);
                uint bs = t * nights;
                for (uint k = 0u; k < nights; ++k) s += pf[start + shifts[bs + k]];
                if (s.y > 0.0f && s.x > 0.0f && s.x * s.x >= thr_sq * s.y) {
                    float sp = s.x * rsqrt(s.y);
                    int id = int(ids[t]);
                    if (sp > bh || (sp == bh && id < wh)) {
                        bh = sp; wh = id;
                        thr = max(least, bh);
                        thr_sq = thr * thr;
                    }
                }
            }
        }
    }
    high[out_i] = bh; hi[out_i] = wh;
}

/* ============================================================================
 * Part 2: GPU Prep + Separable Gaussian Blur + Zero-Divergence link_seeds_27
 * ============================================================================ */

kernel void prep_pack_hi_ds(
    device const float *psi [[buffer(0)]],
    device const float *phi [[buffer(1)]],
    device float2 *pf_hi [[buffer(2)]],
    device float2 *ds_sm [[buffer(3)]],
    constant uint *cfg [[buffer(4)]], /* {n_nights, h_hi, w_hi, h_sm, w_sm} */
    constant float &cap [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    uint n_n = cfg[0], h_hi = cfg[1], w_hi = cfg[2], h_sm = cfg[3], w_sm = cfg[4];
    uint plane_hi = h_hi * w_hi;
    if (i >= n_n * plane_hi) return;
    float a = psi[i];
    float b = phi[i];
    bool ok = isfinite(a) && isfinite(b) && (b > 0.0f);
    float f = ok ? b : 0.0f;
    float lim = cap * sqrt(f);
    float p = ok ? clamp(a, -lim, lim) : 0.0f;
    float2 pf = float2(p, f);
    pf_hi[i] = pf;

    uint k = i / plane_hi;
    uint rem = i - k * plane_hi;
    uint y = rem / w_hi;
    uint x = rem - y * w_hi;
    if (((x | y) & 1u) == 0u) {
        ds_sm[(k * h_sm + (y >> 1u)) * w_sm + (x >> 1u)] = pf;
    }
}

/* 13-tap Gaussian weights for sigma=1.5 (radius=6). */
constant float G15[7] = {
    0.26596152f, 0.21296534f, 0.10934005f, 0.03599398f,
    0.00759732f, 0.00102819f, 0.00008922f
};

/* Horizontal 1D Gaussian blur on contiguous 2x-downsampled ds_sm. */
kernel void ds_blur_h(
    device const float2 *ds_sm [[buffer(0)]],
    device float2 *tmp [[buffer(1)]],
    constant uint *cfg [[buffer(2)]], /* {n_nights, h_hi, w_hi, h_sm, w_sm} */
    uint gid [[thread_position_in_grid]]
) {
    uint n_n = cfg[0], h_sm = cfg[3], w_sm = cfg[4];
    uint plane_sm = h_sm * w_sm;
    if (gid >= n_n * plane_sm) return;
    uint k = gid / plane_sm;
    uint rem = gid - k * plane_sm;
    uint y = rem / w_sm;
    uint x = rem - y * w_sm;
    uint row_sm = (k * h_sm + y) * w_sm;

    float2 acc = ds_sm[row_sm + x] * G15[0];
    for (int d = 1; d <= 6; ++d) {
        int xl = int(x) - d; if (xl < 0) xl = -xl - 1;
        int xr = int(x) + d; if (xr >= int(w_sm)) xr = 2 * int(w_sm) - xr - 1;
        xl = clamp(xl, 0, int(w_sm) - 1);
        xr = clamp(xr, 0, int(w_sm) - 1);
        acc += (ds_sm[row_sm + uint(xl)] + ds_sm[row_sm + uint(xr)]) * G15[d];
    }
    tmp[gid] = acc;
}

/* Vertical 1D Gaussian blur and pack into flat half2 pf_sm. */
kernel void blur_v_half2(
    device const float2 *tmp [[buffer(0)]],
    device half2 *pf_sm [[buffer(1)]],
    constant uint *cfg [[buffer(2)]], /* {n_nights, h_sm, w_sm} */
    uint gid [[thread_position_in_grid]]
) {
    uint n_n = cfg[0], h_sm = cfg[1], w_sm = cfg[2];
    uint plane_sm = h_sm * w_sm;
    if (gid >= n_n * plane_sm) return;
    uint k = gid / plane_sm;
    uint rem = gid - k * plane_sm;
    uint y = rem / w_sm;
    uint x = rem - y * w_sm;
    uint base = k * plane_sm;

    float2 acc = tmp[base + y * w_sm + x] * G15[0];
    for (int d = 1; d <= 6; ++d) {
        int yu = int(y) - d; if (yu < 0) yu = -yu - 1;
        int yd = int(y) + d; if (yd >= int(h_sm)) yd = 2 * int(h_sm) - yd - 1;
        yu = clamp(yu, 0, int(h_sm) - 1);
        yd = clamp(yd, 0, int(h_sm) - 1);
        acc += (tmp[base + uint(yu) * w_sm + x] + tmp[base + uint(yd) * w_sm + x]) * G15[d];
    }
    pf_sm[gid] = half2(clamp(acc.x, -60000.0f, 60000.0f), clamp(acc.y, 0.0f, 60000.0f));
}

/* Single-pass 3x3 max-pool from pf_sm (1.0") -> pf_sm2 (2.0"): preserves 100% peak amplitude. */
kernel void maxpool_2x(
    device const half2 *pf_sm [[buffer(0)]],
    device half2 *pf_sm2 [[buffer(1)]],
    constant uint *cfg [[buffer(2)]], /* {n_nights, h_sm, w_sm, h_sm2, w_sm2} */
    uint gid [[thread_position_in_grid]]
) {
    uint n_n = cfg[0], h_sm = cfg[1], w_sm = cfg[2], h_sm2 = cfg[3], w_sm2 = cfg[4];
    uint plane2 = h_sm2 * w_sm2;
    if (gid >= n_n * plane2) return;
    uint k = gid / plane2;
    uint rem = gid - k * plane2;
    int cy = int((rem / w_sm2) * 2u);
    int cx = int((rem % w_sm2) * 2u);
    uint base = k * h_sm * w_sm;

    half2 best = half2(0.0h, 0.0h);
    bool has = false;
    for (int dy = -1; dy <= 1; ++dy) {
        int y = cy + dy;
        if (y < 0 || y >= int(h_sm)) continue;
        uint row = base + uint(y) * w_sm;
        for (int dx = -1; dx <= 1; ++dx) {
            int x = cx + dx;
            if (x < 0 || x >= int(w_sm)) continue;
            half2 cur = pf_sm[row + uint(x)];
            if (cur.y > 0.0h && (!has || cur.x > best.x)) {
                best = cur;
                has = true;
            }
        }
    }
    pf_sm2[gid] = best;
}

struct LinkParamsFast {
    int n_seeds;
    int seed_offset;
    int n_nights;
    float s_hat_e;
    float s_hat_n;
    float p_hat_e;
    float p_hat_n;
    float slope_norm;
    float escape_const;
    float inv_min;
    float inv_max;
};

struct NightFast {
    uint base_sm2;
    uint w_sm2;
    uint h_sm2;
    uint season_bit;
    float par_ex_sm2;
    float dt_ex_sm2;
    float ox_sm2;
    float inv_pix_sm2;
    float par_ny_sm2;
    float dt_ny_sm2;
    float oy_sm2;

    uint base_sm;
    uint w_sm;
    uint h_sm;
    float par_ex_sm;
    float dt_ex_sm;
    float ox_sm;
    float inv_pix_sm;
    float par_ny_sm;
    float dt_ny_sm;
    float oy_sm;

    uint base_hi;
    uint w_hi;
    uint h_hi;
    int season_id;
    float par_ex_hi;
    float dt_ex_hi;
    float ox_hi;
    float inv_pix_hi;
    float par_ny_hi;
    float dt_ny_hi;
    float oy_hi;
};

struct LinkResult {
    float score;
    float rem_snr;
    float e0;
    float n0;
    float inv_d;
    float ve;
    float vn;
    int n_val;
    int n_seas;
};

struct CoarsePeak {
    float sc;
    float vp;
    float dq;
    float dp;
};

inline float eval_exact_27_fast(
    float e0, float n0, float inv_d, float ve, float vn,
    int n_nights,
    constant NightFast *nights,
    device const float2 *pf_hi,
    thread float &out_rem_snr, thread int &out_n_val, thread int &out_n_seas
) {
    float p_sum = 0.0f;
    float f_sum = 0.0f;
    float sp[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sf[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint smask = 0u;
    int n_val = 0;

    for (int k = 0; k < n_nights; ++k) {
        NightFast nm = nights[k];
        float fx = fma(ve, nm.dt_ex_hi, fma(inv_d, nm.par_ex_hi, fma(-e0, nm.inv_pix_hi, nm.ox_hi)));
        float fy = fma(vn, nm.dt_ny_hi, fma(inv_d, nm.par_ny_hi, fma(n0, nm.inv_pix_hi, nm.oy_hi)));
        int ix = int(round(fx));
        int iy = int(round(fy));
        if (uint(ix) >= nm.w_hi || uint(iy) >= nm.h_hi) continue;
        float2 pf = pf_hi[nm.base_hi + uint(iy) * nm.w_hi + uint(ix)];
        if (pf.y <= 0.0f) continue;
        p_sum += pf.x;
        f_sum += pf.y;
        n_val += 1;
        int sid = nm.season_id;
        sp[sid] += pf.x;
        sf[sid] += pf.y;
        smask |= nm.season_bit;
    }

    int n_seas = int(popcount(smask));
    out_n_val = n_val;
    out_n_seas = n_seas;
    if (n_val < 12 || n_seas < 3 || f_sum <= 0.0f) {
        out_rem_snr = -1e9f;
        return -1e9f;
    }

    int best_s = -1;
    float best_ss = -1e9f;
    for (int s = 0; s < 5; ++s) {
        if (sf[s] > 0.0f) {
            float ss = sp[s] * rsqrt(sf[s]);
            if (ss > best_ss) { best_ss = ss; best_s = s; }
        }
    }
    if (best_s < 0) { out_rem_snr = -1e9f; return -1e9f; }
    float rem_p = p_sum - sp[best_s];
    float rem_f = f_sum - sf[best_s];
    if (rem_f <= 0.0f) { out_rem_snr = -1e9f; return -1e9f; }
    float rem_snr = rem_p * rsqrt(rem_f);
    out_rem_snr = rem_snr;
    if (rem_snr < 2.5f) return -1e9f;
    return p_sum * rsqrt(f_sum);
}

struct NightSm2 {
    uint base;
    uint w;
    uint h;
    uint season_bit;
    float x0;
    float par_x;
    float dtp_x;
    float dtq_x;
    float y0;
    float par_y;
    float dtp_y;
    float dtq_y;
};

/* Stage 1A: L2-resident 2.0" max-pooled map + deterministic SIMD compaction + early-skip. */
kernel void link_stage1a(
    constant LinkParamsFast &cfg [[buffer(0)]],
    device const float4 *seeds [[buffer(1)]],
    constant NightFast *nights [[buffer(2)]],
    device const half2 *pf_sm2 [[buffer(3)]],
    device CoarsePeak *all_top48 [[buffer(4)]],
    device int *all_n1a [[buffer(5)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int seed_i = cfg.seed_offset + int(tg_idx);
    if (seed_i >= cfg.n_seeds) return;

    float4 sd = seeds[seed_i];
    float e_i = sd.x, n_i = sd.y, up_i = sd.z, uq_i = sd.w;
    int n_nights = cfg.n_nights;

    threadgroup NightSm2 tg_nm[32];
    if (int(tid) < n_nights) {
        NightFast nm = nights[tid];
        float dtp_x = cfg.s_hat_e * nm.dt_ex_sm2;
        float dtq_x = cfg.p_hat_e * nm.dt_ex_sm2;
        float dtp_y = cfg.s_hat_n * nm.dt_ny_sm2;
        float dtq_y = cfg.p_hat_n * nm.dt_ny_sm2;
        NightSm2 ns;
        ns.base = nm.base_sm2;
        ns.w = nm.w_sm2;
        ns.h = nm.h_sm2;
        ns.season_bit = nm.season_bit;
        ns.x0 = fma(uq_i, dtq_x, fma(-e_i, nm.inv_pix_sm2, nm.ox_sm2));
        ns.par_x = nm.par_ex_sm2;
        ns.dtp_x = dtp_x;
        ns.dtq_x = dtq_x;
        ns.y0 = fma(uq_i, dtq_y, fma(n_i, nm.inv_pix_sm2, nm.oy_sm2));
        ns.par_y = nm.par_ny_sm2;
        ns.dtp_y = dtp_y;
        ns.dtq_y = dtq_y;
        tg_nm[tid] = ns;
    }

    const float du_par_vals[5] = {-0.10f, -0.05f, 0.0f, 0.05f, 0.10f};
    const float dv_1a = 0.0078f;
    const float inv_dv = 1.0f / dv_1a;
    const float du_perp_max = 0.12f;
    const float v_esc_max = 1.03f * cfg.escape_const * cfg.inv_max * sqrt(cfg.inv_max);
    const int n_vp = int(ceil(2.0f * v_esc_max * inv_dv)) + 1;
    const int n_dq = int(ceil(2.0f * du_perp_max * inv_dv)) + 1; /* 32 == 1 SIMD group */
    const float sep_sq = 0.018f * 0.018f;

    threadgroup union {
        uint iv[1024];
        CoarsePeak cand[384];
    } tg_shared;
    threadgroup uint tg_warp_tot[4];

    uint warp = tid >> 5u;
    uint lane = tid & 31u;

    CoarsePeak my0 = {-1e9f, 0.0f, 0.0f, 0.0f};
    CoarsePeak my1 = {-1e9f, 0.0f, 0.0f, 0.0f};
    CoarsePeak my2 = {-1e9f, 0.0f, 0.0f, 0.0f};

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ip = 0; ip < 5; ++ip) {
        float dp = du_par_vals[ip];
        uint count = 0u;

        for (int iv_base = 0; iv_base < n_vp; iv_base += 128) {
            int iv = iv_base + int(tid);
            bool ok = false;
            uint packed = 0u;
            if (iv < n_vp) {
                float vp = -v_esc_max + float(iv) * dv_1a;
                float inv_d = (up_i + dp - vp) / cfg.slope_norm;
                if (inv_d >= cfg.inv_min && inv_d <= cfg.inv_max) {
                    float v_esc = 1.03f * cfg.escape_const * inv_d * sqrt(inv_d);
                    float rem_sq = v_esc * v_esc - vp * vp;
                    if (rem_sq >= 0.0f) {
                        float lim_vq = sqrt(rem_sq);
                        float lo_dq = max(-du_perp_max, -lim_vq - uq_i);
                        float hi_dq = min(du_perp_max, lim_vq - uq_i);
                        int iq_lo = max(0, int(ceil((lo_dq + du_perp_max) * inv_dv)));
                        int iq_hi = min(n_dq - 1, int(floor((hi_dq + du_perp_max) * inv_dv)));
                        if (iq_hi >= iq_lo) {
                            ok = true;
                            packed = (uint(iv) << 12u) | (uint(iq_lo) << 6u) | uint(iq_hi - iq_lo);
                        }
                    }
                }
            }
            uint lane_off = simd_prefix_exclusive_sum(ok ? 1u : 0u);
            uint warp_sum = simd_sum(ok ? 1u : 0u);
            if (lane == 0u) tg_warp_tot[warp] = warp_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint warp_off = 0u;
            for (uint w = 0u; w < warp; ++w) warp_off += tg_warp_tot[w];
            uint pos = count + warp_off + lane_off;
            if (ok && pos < 1024u) tg_shared.iv[pos] = packed;
            count = min(count + tg_warp_tot[0] + tg_warp_tot[1] + tg_warp_tot[2] + tg_warp_tot[3], 1024u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (count >= 1024u) break;
        }

        for (uint u = warp; u < count; u += 4u) {
            uint packed = tg_shared.iv[u];
            int iv = int(packed >> 12u);
            int iq_lo = int((packed >> 6u) & 63u);
            int iq_hi = iq_lo + int(packed & 63u);
            int iq = iq_lo + int(lane);
            if (iq > iq_hi) continue;

            float vp = -v_esc_max + float(iv) * dv_1a;
            float inv_d = (up_i + dp - vp) / cfg.slope_norm;
            float dq = -du_perp_max + float(iq) * dv_1a;

            float p_sum = 0.0f;
            float f_sum = 0.0f;
            int n_val = 0;
            uint smask = 0u;

            #pragma clang loop unroll_count(4)
            for (int k = 0; k < n_nights; ++k) {
                NightSm2 ns = tg_nm[k];
                float bx = fma(vp, ns.dtp_x, fma(inv_d, ns.par_x, ns.x0));
                float by = fma(vp, ns.dtp_y, fma(inv_d, ns.par_y, ns.y0));
                int ix = int(round(fma(dq, ns.dtq_x, bx)));
                int iy = int(round(fma(dq, ns.dtq_y, by)));
                if (uint(ix) < ns.w && uint(iy) < ns.h) {
                    half2 pf = pf_sm2[ns.base + uint(iy) * ns.w + uint(ix)];
                    bool ok = (pf.y > 0.0h);
                    p_sum += ok ? float(pf.x) : 0.0f;
                    f_sum += ok ? float(pf.y) : 0.0f;
                    n_val += ok ? 1 : 0;
                    smask |= ok ? ns.season_bit : 0u;
                }
            }

            if (n_val < 12 || f_sum <= 0.0f || popcount(smask) < 3u || p_sum <= 0.0f) continue;
            if (my2.sc > 0.0f && p_sum * p_sum <= my2.sc * my2.sc * f_sum) continue;
            float sc = p_sum * rsqrt(f_sum);

            float d0 = (vp - my0.vp) * (vp - my0.vp) + (dq - my0.dq) * (dq - my0.dq);
            float d1 = (vp - my1.vp) * (vp - my1.vp) + (dq - my1.dq) * (dq - my1.dq);
            float d2 = (vp - my2.vp) * (vp - my2.vp) + (dq - my2.dq) * (dq - my2.dq);
            if (my0.sc > -1e8f && d0 < sep_sq) {
                if (sc > my0.sc) my0 = {sc, vp, dq, dp};
            } else if (my1.sc > -1e8f && d1 < sep_sq) {
                if (sc > my1.sc) {
                    my1 = {sc, vp, dq, dp};
                    if (my1.sc > my0.sc) { CoarsePeak tmp = my0; my0 = my1; my1 = tmp; }
                }
            } else if (my2.sc > -1e8f && d2 < sep_sq) {
                if (sc > my2.sc) {
                    my2 = {sc, vp, dq, dp};
                    if (my2.sc > my1.sc) { CoarsePeak tmp = my1; my1 = my2; my2 = tmp; }
                    if (my1.sc > my0.sc) { CoarsePeak tmp = my0; my0 = my1; my1 = tmp; }
                }
            } else if (sc > my0.sc) {
                my2 = my1; my1 = my0; my0 = {sc, vp, dq, dp};
            } else if (sc > my1.sc) {
                my2 = my1; my1 = {sc, vp, dq, dp};
            } else if (sc > my2.sc) {
                my2 = {sc, vp, dq, dp};
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tg_shared.cand[3u * tid] = my0;
    tg_shared.cand[3u * tid + 1u] = my1;
    tg_shared.cand[3u * tid + 2u] = my2;
    threadgroup CoarsePeak tg_top[48];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        int np = 0;
        for (int c = 0; c < 384; ++c) {
            CoarsePeak cp = tg_shared.cand[c];
            if (cp.sc <= -1e8f) continue;
            int near_idx = -1;
            for (int m = 0; m < np; ++m) {
                float dvp = cp.vp - tg_top[m].vp;
                float ddq = cp.dq - tg_top[m].dq;
                if (dvp * dvp + ddq * ddq < sep_sq) { near_idx = m; break; }
            }
            if (near_idx >= 0) {
                if (cp.sc > tg_top[near_idx].sc) tg_top[near_idx] = cp;
            } else if (np < 48) {
                tg_top[np++] = cp;
            } else {
                int min_m = 0;
                float min_sc = tg_top[0].sc;
                for (int m = 1; m < 48; ++m) {
                    if (tg_top[m].sc < min_sc) { min_sc = tg_top[m].sc; min_m = m; }
                }
                if (cp.sc > min_sc) tg_top[min_m] = cp;
            }
        }
        int base_out = seed_i * 48;
        for (int m = 0; m < np; ++m) all_top48[base_out + m] = tg_top[m];
        all_n1a[seed_i] = np;
    }
}

/* Stage 1B: 1.0" refinement around the 48 Stage-1A peaks -> top-24 separated peaks. */
kernel void link_stage1b(
    constant LinkParamsFast &cfg [[buffer(0)]],
    device const float4 *seeds [[buffer(1)]],
    constant NightFast *nights [[buffer(2)]],
    device const half2 *pf_sm [[buffer(3)]],
    device const CoarsePeak *all_top48 [[buffer(4)]],
    device const int *all_n1a [[buffer(5)]],
    device CoarsePeak *all_top24 [[buffer(6)]],
    device int *all_n1b [[buffer(7)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int seed_i = cfg.seed_offset + int(tg_idx);
    if (seed_i >= cfg.n_seeds) return;

    float4 sd = seeds[seed_i];
    float e_i = sd.x, n_i = sd.y, up_i = sd.z, uq_i = sd.w;
    int n_nights = cfg.n_nights;
    int n1a = all_n1a[seed_i];

    threadgroup float tg_x0[32];
    threadgroup float tg_y0[32];
    if (int(tid) < n_nights) {
        NightFast nm = nights[tid];
        tg_x0[tid] = fma(-e_i, nm.inv_pix_sm, nm.ox_sm);
        tg_y0[tid] = fma(n_i, nm.inv_pix_sm, nm.oy_sm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sep_sq = 0.012f * 0.012f;
    CoarsePeak my0 = {-1e9f, 0.0f, 0.0f, 0.0f};
    CoarsePeak my1 = {-1e9f, 0.0f, 0.0f, 0.0f};

    int base_in = seed_i * 48;
    int total_mid = n1a * 75;
    for (int idx = int(tid); idx < total_mid; idx += 128) {
        int m = idx / 75;
        int rem = idx - m * 75;
        int idp = (rem / 25) - 1;
        int rem2 = rem % 25;
        int ivp = (rem2 / 5) - 2;
        int idq = (rem2 % 5) - 2;

        CoarsePeak pk = all_top48[base_in + m];
        float dp = pk.dp + float(idp) * 0.025f;
        float vp = pk.vp + float(ivp) * 0.0024f;
        float inv_d = (up_i + dp - vp) / cfg.slope_norm;
        if (inv_d < cfg.inv_min || inv_d > cfg.inv_max) continue;
        float v_esc = 1.03f * cfg.escape_const * inv_d * sqrt(inv_d);
        if (fabs(vp) > v_esc) continue;
        float dq = pk.dq + float(idq) * 0.0024f;
        float vq = uq_i + dq;
        if (vp * vp + vq * vq > v_esc * v_esc) continue;

        float ve = fma(vp, cfg.s_hat_e, vq * cfg.p_hat_e);
        float vn = fma(vp, cfg.s_hat_n, vq * cfg.p_hat_n);

        float p_sum = 0.0f;
        float f_sum = 0.0f;
        int n_val = 0;
        uint smask = 0u;

        #pragma clang loop unroll_count(4)
        for (int k = 0; k < n_nights; ++k) {
            NightFast nm = nights[k];
            int ix = int(round(fma(ve, nm.dt_ex_sm, fma(inv_d, nm.par_ex_sm, tg_x0[k]))));
            int iy = int(round(fma(vn, nm.dt_ny_sm, fma(inv_d, nm.par_ny_sm, tg_y0[k]))));
            if (uint(ix) < nm.w_sm && uint(iy) < nm.h_sm) {
                half2 pf = pf_sm[nm.base_sm + uint(iy) * nm.w_sm + uint(ix)];
                bool ok = (pf.y > 0.0h);
                p_sum += ok ? float(pf.x) : 0.0f;
                f_sum += ok ? float(pf.y) : 0.0f;
                n_val += ok ? 1 : 0;
                smask |= ok ? nm.season_bit : 0u;
            }
        }

        if (n_val < 12 || f_sum <= 0.0f || popcount(smask) < 3u) continue;
        float sc = p_sum * rsqrt(f_sum);

        float d0 = (vp - my0.vp) * (vp - my0.vp) + (dq - my0.dq) * (dq - my0.dq);
        float d1 = (vp - my1.vp) * (vp - my1.vp) + (dq - my1.dq) * (dq - my1.dq);
        if (my0.sc > -1e8f && d0 < sep_sq) {
            if (sc > my0.sc) my0 = {sc, vp, dq, dp};
        } else if (my1.sc > -1e8f && d1 < sep_sq) {
            if (sc > my1.sc) my1 = {sc, vp, dq, dp};
        } else if (sc > my0.sc) {
            my1 = my0;
            my0 = {sc, vp, dq, dp};
        } else if (sc > my1.sc) {
            my1 = {sc, vp, dq, dp};
        }
    }

    threadgroup CoarsePeak tg_cand[256];
    threadgroup CoarsePeak tg_top24[24];
    tg_cand[2u * tid] = my0;
    tg_cand[2u * tid + 1u] = my1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        int np = 0;
        for (int c = 0; c < 256; ++c) {
            CoarsePeak cp = tg_cand[c];
            if (cp.sc <= -1e8f) continue;
            int near_idx = -1;
            for (int m = 0; m < np; ++m) {
                float dvp = cp.vp - tg_top24[m].vp;
                float ddq = cp.dq - tg_top24[m].dq;
                if (dvp * dvp + ddq * ddq < sep_sq) { near_idx = m; break; }
            }
            if (near_idx >= 0) {
                if (cp.sc > tg_top24[near_idx].sc) tg_top24[near_idx] = cp;
            } else if (np < 24) {
                tg_top24[np++] = cp;
            } else {
                int min_m = 0;
                float min_sc = tg_top24[0].sc;
                for (int m = 1; m < 24; ++m) {
                    if (tg_top24[m].sc < min_sc) { min_sc = tg_top24[m].sc; min_m = m; }
                }
                if (cp.sc > min_sc) tg_top24[min_m] = cp;
            }
        }
        int base_out = seed_i * 24;
        for (int m = 0; m < np; ++m) all_top24[base_out + m] = tg_top24[m];
        all_n1b[seed_i] = np;
    }
}

/* Dedicated Stage 2 + Stage 3 exact fp32 refinement & 81-way sub-pixel polish kernel. */
kernel void link_stage23(
    constant LinkParamsFast &cfg [[buffer(0)]],
    device const float4 *seeds [[buffer(1)]],
    constant NightFast *nights [[buffer(2)]],
    device const float2 *pf_hi [[buffer(3)]],
    device const CoarsePeak *all_top24 [[buffer(4)]],
    device const int *all_n1b [[buffer(5)]],
    device LinkResult *results [[buffer(6)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int seed_i = cfg.seed_offset + int(tg_idx);
    if (seed_i >= cfg.n_seeds) return;

    float4 sd = seeds[seed_i];
    float e_i = sd.x, n_i = sd.y, up_i = sd.z, uq_i = sd.w;
    int n_nights = cfg.n_nights;
    int np = all_n1b[seed_i];

    LinkResult loc = {-1e9f, -1e9f, e_i, n_i, 0.0f, 0.0f, 0.0f, 0, 0};
    int base_in = seed_i * 24;
    int total_fine = np * 75;
    for (int idx = int(tid); idx < total_fine; idx += 128) {
        int m = idx / 75;
        int rem = idx - m * 75;
        int idp = (rem / 25) - 1;
        int rem2 = rem % 25;
        int ivp = (rem2 / 5) - 2;
        int idq = (rem2 % 5) - 2;

        CoarsePeak pk = all_top24[base_in + m];
        float dp = pk.dp + float(idp) * 0.015f;
        float vp = pk.vp + float(ivp) * 0.0010f;
        float inv_d = (up_i + dp - vp) / cfg.slope_norm;
        if (inv_d < cfg.inv_min || inv_d > cfg.inv_max) continue;
        float v_esc = 1.03f * cfg.escape_const * inv_d * sqrt(inv_d);
        if (fabs(vp) > v_esc) continue;
        float dq = pk.dq + float(idq) * 0.0010f;
        float vq = uq_i + dq;
        if (vp * vp + vq * vq > v_esc * v_esc) continue;

        float ve = fma(vp, cfg.s_hat_e, vq * cfg.p_hat_e);
        float vn = fma(vp, cfg.s_hat_n, vq * cfg.p_hat_n);
        float rem_snr = -1e9f;
        int nv = 0, ns = 0;
        float sc = eval_exact_27_fast(e_i, n_i, inv_d, ve, vn, n_nights, nights, pf_hi, rem_snr, nv, ns);
        if (sc > loc.score) {
            loc = {sc, rem_snr, e_i, n_i, inv_d, ve, vn, nv, ns};
        }
    }

    threadgroup LinkResult tg_res[128];
    threadgroup LinkResult tg_best;
    tg_res[tid] = loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        LinkResult best = tg_res[0];
        for (int t = 1; t < 128; ++t) {
            if (tg_res[t].score > best.score) best = tg_res[t];
        }
        tg_best = best;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_best.score >= 5.0f) {
        LinkResult ploc = {-1e9f, -1e9f, tg_best.e0, tg_best.n0, tg_best.inv_d, tg_best.ve, tg_best.vn, 0, 0};
        if (tid < 81u) {
            int t = int(tid);
            int ie = (t / 27) - 1;
            int r1 = t % 27;
            int in_ = (r1 / 9) - 1;
            int r2 = r1 % 9;
            int ive = (r2 / 3) - 1;
            int ivn = (r2 % 3) - 1;

            float e_t = tg_best.e0 + float(ie) * 0.75f;
            float n_t = tg_best.n0 + float(in_) * 0.75f;
            float ve_t = tg_best.ve + float(ive) * 0.0005f;
            float vn_t = tg_best.vn + float(ivn) * 0.0005f;
            float rem_snr = -1e9f;
            int nv = 0, ns = 0;
            float sc = eval_exact_27_fast(e_t, n_t, tg_best.inv_d, ve_t, vn_t, n_nights, nights, pf_hi, rem_snr, nv, ns);
            ploc = {sc, rem_snr, e_t, n_t, tg_best.inv_d, ve_t, vn_t, nv, ns};
        }
        tg_res[tid] = ploc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            LinkResult best = tg_best;
            for (int t = 0; t < 81; ++t) {
                if (tg_res[t].score > best.score) best = tg_res[t];
            }
            results[seed_i] = best;
        }
    } else if (tid == 0u) {
        results[seed_i] = tg_best;
    }
}

/* ============================================================================
 * Part 3: Zero-pf_hi Fused Tiled Pyramid + 4-Stage L2-Resident Linker
 * ============================================================================ */

kernel void prep_ds_blur_h_tiled(
    device const float *psi [[buffer(0)]],
    device const float *phi [[buffer(1)]],
    device half2 *tmp_sm [[buffer(2)]],
    constant uint *cfg [[buffer(3)]], /* {n_n, h_hi, w_hi, h_sm, w_sm} */
    constant float &cap [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint n_n = cfg[0], h_hi = cfg[1], w_hi = cfg[2], h_sm = cfg[3], w_sm = cfg[4];
    uint k = tg.z, y = tg.y;
    if (k >= n_n || y >= h_sm) return;
    int x_base = int(tg.x * 128u);
    uint row_hi = (k * h_hi + (y << 1u)) * w_hi;

    threadgroup float2 sh[140];
    for (int i = int(tid); i < 140; i += 128) {
        int xs = x_base + i - 6;
        if (xs < 0) xs = -xs - 1;
        if (xs >= int(w_sm)) xs = 2 * int(w_sm) - xs - 1;
        xs = clamp(xs, 0, int(w_sm) - 1);
        uint idx = row_hi + uint(xs << 1);
        float a = psi[idx], b = phi[idx];
        bool ok = isfinite(a) && isfinite(b) && (b > 0.0f);
        float f = ok ? b : 0.0f;
        float lim = cap * sqrt(f);
        sh[i] = float2(ok ? clamp(a, -lim, lim) : 0.0f, f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint x = uint(x_base) + tid;
    if (x < w_sm) {
        int c = int(tid) + 6;
        float2 acc = sh[c] * G15[0];
        #pragma clang loop unroll(full)
        for (int d = 1; d <= 6; ++d) acc += (sh[c - d] + sh[c + d]) * G15[d];
        tmp_sm[(k * h_sm + y) * w_sm + x] = half2(clamp(acc.x, -60000.0f, 60000.0f), clamp(acc.y, 0.0f, 60000.0f));
    }
}

kernel void blur_v_tiled_half2(
    device const half2 *tmp_sm [[buffer(0)]],
    device half2 *pf_sm [[buffer(1)]],
    constant uint *cfg [[buffer(2)]], /* {n_n, h_sm, w_sm} */
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 ltid [[thread_position_in_threadgroup]]
) {
    uint n_n = cfg[0], h_sm = cfg[1], w_sm = cfg[2];
    uint k = tg.z, x = tg.x * 16u + ltid.x;
    int y_base = int(tg.y * 16u);
    if (k >= n_n) return;
    uint base = k * h_sm * w_sm;

    threadgroup float2 sh[28][16];
    for (int ly = int(ltid.y); ly < 28; ly += 16) {
        int ys = y_base + ly - 6;
        if (ys < 0) ys = -ys - 1;
        if (ys >= int(h_sm)) ys = 2 * int(h_sm) - ys - 1;
        ys = clamp(ys, 0, int(h_sm) - 1);
        sh[ly][ltid.x] = (x < w_sm) ? float2(tmp_sm[base + uint(ys) * w_sm + x]) : float2(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint y = uint(y_base) + ltid.y;
    if (x < w_sm && y < h_sm) {
        int c = int(ltid.y) + 6;
        float2 acc = sh[c][ltid.x] * G15[0];
        #pragma clang loop unroll(full)
        for (int d = 1; d <= 6; ++d) acc += (sh[c - d][ltid.x] + sh[c + d][ltid.x]) * G15[d];
        pf_sm[base + y * w_sm + x] = half2(clamp(acc.x, -60000.0f, 60000.0f), clamp(acc.y, 0.0f, 60000.0f));
    }
}

kernel void maxpool_2x_3x3(
    device const half2 *src [[buffer(0)]],
    device half2 *dst [[buffer(1)]],
    constant uint *cfg [[buffer(2)]], /* {n_n, h_in, w_in, h_out, w_out} */
    uint3 gid [[thread_position_in_grid]]
) {
    uint n_n = cfg[0], h_in = cfg[1], w_in = cfg[2], h_out = cfg[3], w_out = cfg[4];
    if (gid.x >= w_out || gid.y >= h_out || gid.z >= n_n) return;
    int cy = int(gid.y * 2u), cx = int(gid.x * 2u);
    uint base = gid.z * h_in * w_in;
    half2 best = half2(0.0h, 0.0h);
    bool has = false;
    for (int dy = -1; dy <= 1; ++dy) {
        int y = cy + dy;
        if (y < 0 || y >= int(h_in)) continue;
        uint row = base + uint(y) * w_in;
        for (int dx = -1; dx <= 1; ++dx) {
            int x = cx + dx;
            if (x < 0 || x >= int(w_in)) continue;
            half2 cur = src[row + uint(x)];
            if (cur.y > 0.0h && (!has || cur.x > best.x)) { best = cur; has = true; }
        }
    }
    dst[(gid.z * h_out + gid.y) * w_out + gid.x] = best;
}

struct LinkParams4 {
    int n_seeds, seed_offset, n_nights;
    float s_hat_e, s_hat_n, p_hat_e, p_hat_n, slope_norm, escape_const, inv_min, inv_max, cap;
    int k0, k1, k2;
    int n_anchor, n_inner; /* nights are ordered anchor season | within 400 d | further out */
};

struct Night4 {
    uint base_sm4, w_sm4, h_sm4, season_bit;
    float par_ex_sm4, dt_ex_sm4, ox_sm4, inv_pix_sm4, par_ny_sm4, dt_ny_sm4, oy_sm4;
    uint base_sm2, w_sm2, h_sm2;
    float par_ex_sm2, dt_ex_sm2, ox_sm2, inv_pix_sm2, par_ny_sm2, dt_ny_sm2, oy_sm2;
    uint base_sm, w_sm, h_sm;
    float par_ex_sm, dt_ex_sm, ox_sm, inv_pix_sm, par_ny_sm, dt_ny_sm, oy_sm;
    uint layer_id, nl_hi, w_hi, h_hi;
    int season_id;
    float par_ex_hi, dt_ex_hi, ox_hi, inv_pix_hi, par_ny_hi, dt_ny_hi, oy_hi;
};

struct NightProj {
    uint base, w, h, season_bit;
    float x0, par_x, dtp_x, dtq_x, y0, par_y, dtp_y, dtq_y;
};

/* Stage 1AB: rank a coarse grid on the inner seasons only, then score the best cells on every night.
 *
 * The anchor nights cannot separate these paths (they all pass through the seed) and the outer
 * nights are the ones that force a fine grid, so pass A sums only the inner nights (8 of 27 on E1)
 * at 2*dv on the max-pooled map. Each thread keeps its best k0 cells. Pass B splits every kept cell
 * 2x2, which lands on the full dv grid, and sums every other-season night on the 2" map. */
kernel void link_stage1ab(
    constant LinkParams4 &cfg [[buffer(0)]],
    device const float4 *seeds [[buffer(1)]],
    constant Night4 *nights [[buffer(2)]],
    device const half2 *pf_sm24 [[buffer(3)]],
    device CoarsePeak *all_out [[buffer(4)]],
    device int *all_nout [[buffer(5)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int seed_i = cfg.seed_offset + int(tg_idx);
    if (seed_i >= cfg.n_seeds) return;
    float4 sd = seeds[seed_i];
    float e_i = sd.x, n_i = sd.y, up_i = sd.z, uq_i = sd.w;
    const int n_nights = cfg.n_nights, n_a = cfg.n_anchor, n_ab = cfg.n_anchor + cfg.n_inner;

    threadgroup NightProj tg_nm[32], tg_n2[32];
    if (int(tid) < n_nights) {
        Night4 nm = nights[tid];
        tg_nm[tid] = {
            nm.base_sm4, nm.w_sm4, nm.h_sm4, nm.season_bit,
            fma(uq_i, cfg.p_hat_e * nm.dt_ex_sm4, fma(-e_i, nm.inv_pix_sm4, nm.ox_sm4)), nm.par_ex_sm4, cfg.s_hat_e * nm.dt_ex_sm4, cfg.p_hat_e * nm.dt_ex_sm4,
            fma(uq_i, cfg.p_hat_n * nm.dt_ny_sm4, fma(n_i, nm.inv_pix_sm4, nm.oy_sm4)), nm.par_ny_sm4, cfg.s_hat_n * nm.dt_ny_sm4, cfg.p_hat_n * nm.dt_ny_sm4
        };
        tg_n2[tid] = {
            nm.base_sm2, nm.w_sm2, nm.h_sm2, nm.season_bit,
            fma(uq_i, cfg.p_hat_e * nm.dt_ex_sm2, fma(-e_i, nm.inv_pix_sm2, nm.ox_sm2)), nm.par_ex_sm2, cfg.s_hat_e * nm.dt_ex_sm2, cfg.p_hat_e * nm.dt_ex_sm2,
            fma(uq_i, cfg.p_hat_n * nm.dt_ny_sm2, fma(n_i, nm.inv_pix_sm2, nm.oy_sm2)), nm.par_ny_sm2, cfg.s_hat_n * nm.dt_ny_sm2, cfg.p_hat_n * nm.dt_ny_sm2
        };
    }

    const float dv = 0.0078f, dv2 = 2.0f * dv, inv_dv2 = 1.0f / dv2;
    const float dq0 = -7.5f * dv2; /* 16 lanes: cell centres to +-0.117, sub-cells to +-0.121 */
    const float v_esc_max = 1.03f * cfg.escape_const * cfg.inv_max * sqrt(cfg.inv_max);
    const int n_vp = int(ceil(2.0f * v_esc_max * inv_dv2)) + 1;

    threadgroup union { uint iv[512]; CoarsePeak cand[1024]; } tg_sh;
    threadgroup uint tg_wt[4];
    uint warp = tid >> 5u, lane = tid & 31u, hgroup = tid >> 4u, hlane = tid & 15u;
    const int per = clamp(cfg.k0, 1, 8), n_cell = per * 128;
    CoarsePeak a[8];
    for (int m = 0; m < 8; ++m) a[m] = {-1e9f, 0, 0, 0};
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ip = 0; ip < 5; ++ip) {
        float dp = -0.10f + 0.05f * float(ip);
        uint count = 0u;
        for (int iv_base = 0; iv_base < n_vp; iv_base += 128) {
            int iv = iv_base + int(tid);
            bool ok = false;
            if (iv < n_vp) {
                float vp = -v_esc_max + float(iv) * dv2;
                float inv_d = (up_i + dp - vp) / cfg.slope_norm;
                if (inv_d >= cfg.inv_min && inv_d <= cfg.inv_max) {
                    float v_esc = 1.03f * cfg.escape_const * inv_d * sqrt(inv_d);
                    float rem_sq = v_esc * v_esc - vp * vp;
                    ok = rem_sq >= 0.0f && fabs(uq_i) <= sqrt(rem_sq) + 0.125f;
                }
            }
            uint lane_off = simd_prefix_exclusive_sum(ok ? 1u : 0u);
            uint warp_sum = simd_sum(ok ? 1u : 0u);
            if (lane == 0u) tg_wt[warp] = warp_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint woff = 0u;
            for (uint w = 0u; w < warp; ++w) woff += tg_wt[w];
            uint pos = count + woff + lane_off;
            if (ok && pos < 512u) tg_sh.iv[pos] = uint(iv);
            count = min(count + tg_wt[0] + tg_wt[1] + tg_wt[2] + tg_wt[3], 512u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (count >= 512u) break;
        }

        float dq = dq0 + float(hlane) * dv2, vq = uq_i + dq;
        for (uint u = hgroup; u < count; u += 8u) {
            float vp = -v_esc_max + float(tg_sh.iv[u]) * dv2;
            float inv_d = (up_i + dp - vp) / cfg.slope_norm;
            float v_lim = 1.03f * cfg.escape_const * inv_d * sqrt(inv_d) + dv;
            if (vp * vp + vq * vq > v_lim * v_lim) continue;
            float p_sum = 0.0f, f_sum = 0.0f;
            int n_val = 0;
            /* Where the inner seasons do not cover the seed, go on to the outer ones. */
            for (int k = n_a; k < n_nights; ++k) {
                if (k >= n_ab && n_val >= 3) break;
                NightProj ns = tg_nm[k];
                int ix = int(round(fma(dq, ns.dtq_x, fma(vp, ns.dtp_x, fma(inv_d, ns.par_x, ns.x0)))));
                int iy = int(round(fma(dq, ns.dtq_y, fma(vp, ns.dtp_y, fma(inv_d, ns.par_y, ns.y0)))));
                if (uint(ix) < ns.w && uint(iy) < ns.h) {
                    half2 pf = pf_sm24[ns.base + uint(iy) * ns.w + uint(ix)];
                    bool ok = (pf.y > 0.0h);
                    p_sum += ok ? float(pf.x) : 0.0f;
                    f_sum += ok ? float(pf.y) : 0.0f;
                    n_val += ok ? 1 : 0;
                }
            }
            if (f_sum <= 0.0f || p_sum <= 0.0f) continue;
            CoarsePeak c = {p_sum * rsqrt(f_sum), vp, dq, dp};
            if (c.sc <= a[per - 1].sc) continue;
            int m = per - 1;
            for (; m > 0 && c.sc > a[m - 1].sc; --m) a[m] = a[m - 1];
            a[m] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int m = 0; m < per; ++m) tg_sh.cand[m * 128 + int(tid)] = a[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sep_sq = 0.018f * 0.018f;
    CoarsePeak my0 = {-1e9f, 0, 0, 0}, my1 = my0, my2 = my0;
    for (int idx = int(tid); idx < n_cell * 4; idx += 128) {
        CoarsePeak pk = tg_sh.cand[idx >> 2];
        if (pk.sc <= 0.0f) continue;
        float vp = pk.vp + ((idx & 1) ? 0.5f : -0.5f) * dv;
        float dq = pk.dq + ((idx & 2) ? 0.5f : -0.5f) * dv;
        float dp = pk.dp, vq = uq_i + dq;
        float inv_d = (up_i + dp - vp) / cfg.slope_norm;
        if (inv_d < cfg.inv_min || inv_d > cfg.inv_max) continue;
        float v_esc = 1.03f * cfg.escape_const * inv_d * sqrt(inv_d);
        if (vp * vp + vq * vq > v_esc * v_esc) continue;

        float p_sum = 0.0f, f_sum = 0.0f;
        int n_val = 0; uint smask = 0u;
        for (int k = n_a; k < n_nights; ++k) /* anchor nights add the same to every path */ {
            NightProj ns = tg_n2[k];
            int ix = int(round(fma(dq, ns.dtq_x, fma(vp, ns.dtp_x, fma(inv_d, ns.par_x, ns.x0)))));
            int iy = int(round(fma(dq, ns.dtq_y, fma(vp, ns.dtp_y, fma(inv_d, ns.par_y, ns.y0)))));
            if (uint(ix) < ns.w && uint(iy) < ns.h) {
                half2 pf = pf_sm24[ns.base + uint(iy) * ns.w + uint(ix)];
                bool ok = (pf.y > 0.0h);
                p_sum += ok ? float(pf.x) : 0.0f;
                f_sum += ok ? float(pf.y) : 0.0f;
                n_val += ok ? 1 : 0;
                smask |= ok ? ns.season_bit : 0u;
            }
        }
        if (n_val + n_a < 12 || popcount(smask) < 2u || p_sum <= 0.0f) continue; /* stage 1B applies the exact rule */
        CoarsePeak c = {p_sum * rsqrt(f_sum), vp, dq, dp};
        if (c.sc <= my2.sc) continue;
        float d0 = (vp - my0.vp)*(vp - my0.vp) + (dq - my0.dq)*(dq - my0.dq);
        float d1 = (vp - my1.vp)*(vp - my1.vp) + (dq - my1.dq)*(dq - my1.dq);
        if (my0.sc > 0.0f && d0 < sep_sq) { if (c.sc > my0.sc) my0 = c; }
        else if (my1.sc > 0.0f && d1 < sep_sq) { if (c.sc > my1.sc) my1 = c; if (my1.sc > my0.sc) { CoarsePeak t = my0; my0 = my1; my1 = t; } }
        else if (c.sc > my0.sc) { my2 = my1; my1 = my0; my0 = c; }
        else if (c.sc > my1.sc) { my2 = my1; my1 = c; }
        else my2 = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup CoarsePeak tg_top[48];
    tg_sh.cand[tid] = my0; tg_sh.cand[128u + tid] = my1; tg_sh.cand[256u + tid] = my2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int np = 0, lim = min(cfg.k1, 48);
        for (int c = 0; c < 384; ++c) {
            CoarsePeak cp = tg_sh.cand[c];
            if (cp.sc <= 0.0f) continue;
            int ni = -1;
            for (int m = 0; m < np; ++m) {
                float dvp = cp.vp - tg_top[m].vp, ddq = cp.dq - tg_top[m].dq;
                if (dvp * dvp + ddq * ddq < sep_sq) { ni = m; break; }
            }
            if (ni >= 0) { if (cp.sc > tg_top[ni].sc) tg_top[ni] = cp; }
            else if (np < lim) { tg_top[np++] = cp; }
            else {
                int mm = 0; float ms = tg_top[0].sc;
                for (int m = 1; m < lim; ++m) if (tg_top[m].sc < ms) { ms = tg_top[m].sc; mm = m; }
                if (cp.sc > ms) tg_top[mm] = cp;
            }
        }
        int base_out = seed_i * lim;
        for (int m = 0; m < np; ++m) all_out[base_out + m] = tg_top[m];
        all_nout[seed_i] = np;
    }
}

/* Stage 1B: 1.0" pf_sm refinement (75 points per Stage-1A1 peak -> top-k2) */
kernel void link_stage1b_fast(
    constant LinkParams4 &cfg [[buffer(0)]],
    device const float4 *seeds [[buffer(1)]],
    constant Night4 *nights [[buffer(2)]],
    device const half2 *pf_sm [[buffer(3)]],
    device const CoarsePeak *all_in [[buffer(4)]],
    device const int *all_nin [[buffer(5)]],
    device CoarsePeak *all_out [[buffer(6)]],
    device int *all_nout [[buffer(7)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int seed_i = cfg.seed_offset + int(tg_idx);
    if (seed_i >= cfg.n_seeds) return;
    float4 sd = seeds[seed_i];
    float e_i = sd.x, n_i = sd.y, up_i = sd.z, uq_i = sd.w;
    int n_nights = cfg.n_nights, nin = all_nin[seed_i];

    threadgroup NightProj tg_nm[32];
    if (int(tid) < n_nights) {
        Night4 nm = nights[tid];
        float dtp_x = cfg.s_hat_e * nm.dt_ex_sm, dtq_x = cfg.p_hat_e * nm.dt_ex_sm;
        float dtp_y = cfg.s_hat_n * nm.dt_ny_sm, dtq_y = cfg.p_hat_n * nm.dt_ny_sm;
        tg_nm[tid] = {
            nm.base_sm, nm.w_sm, nm.h_sm, nm.season_bit,
            fma(uq_i, dtq_x, fma(-e_i, nm.inv_pix_sm, nm.ox_sm)), nm.par_ex_sm, dtp_x, dtq_x,
            fma(uq_i, dtq_y, fma(n_i, nm.inv_pix_sm, nm.oy_sm)), nm.par_ny_sm, dtp_y, dtq_y
        };
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sep_sq = 0.012f * 0.012f;
    CoarsePeak my0 = {-1e9f, 0, 0, 0}, my1 = {-1e9f, 0, 0, 0};
    int k1 = min(cfg.k1, 48);
    int base_in = seed_i * k1;
    int total = nin * 75;
    for (int idx = int(tid); idx < total; idx += 128) {
        int m = idx / 75, rem = idx - m * 75;
        int idp = (rem / 25) - 1, rem2 = rem % 25;
        int ivp = (rem2 / 5) - 2, idq = (rem2 % 5) - 2;
        CoarsePeak pk = all_in[base_in + m];
        float dp = pk.dp + float(idp) * 0.025f;
        float vp = pk.vp + float(ivp) * 0.0024f;
        float inv_d = (up_i + dp - vp) / cfg.slope_norm;
        if (inv_d < cfg.inv_min || inv_d > cfg.inv_max) continue;
        float v_esc = 1.03f * cfg.escape_const * inv_d * sqrt(inv_d);
        if (fabs(vp) > v_esc) continue;
        float dq = pk.dq + float(idq) * 0.0024f;
        float vq = uq_i + dq;
        if (vp * vp + vq * vq > v_esc * v_esc) continue;

        float p_sum = 0.0f, f_sum = 0.0f;
        int n_val = 0; uint smask = 0u;
        #pragma clang loop unroll_count(4)
        for (int k = 0; k < n_nights; ++k) {
            NightProj ns = tg_nm[k];
            int ix = int(round(fma(dq, ns.dtq_x, fma(vp, ns.dtp_x, fma(inv_d, ns.par_x, ns.x0)))));
            int iy = int(round(fma(dq, ns.dtq_y, fma(vp, ns.dtp_y, fma(inv_d, ns.par_y, ns.y0)))));
            if (uint(ix) < ns.w && uint(iy) < ns.h) {
                half2 pf = pf_sm[ns.base + uint(iy) * ns.w + uint(ix)];
                bool ok = (pf.y > 0.0h);
                p_sum += ok ? float(pf.x) : 0.0f;
                f_sum += ok ? float(pf.y) : 0.0f;
                n_val += ok ? 1 : 0;
                smask |= ok ? ns.season_bit : 0u;
            }
        }
        if (n_val < 12 || f_sum <= 0.0f || popcount(smask) < 3u || p_sum <= 0.0f) continue;
        if (my1.sc > 0.0f && p_sum * p_sum <= my1.sc * my1.sc * f_sum) continue;
        float sc = p_sum * rsqrt(f_sum);
        float d0 = (vp - my0.vp)*(vp - my0.vp) + (dq - my0.dq)*(dq - my0.dq);
        float d1 = (vp - my1.vp)*(vp - my1.vp) + (dq - my1.dq)*(dq - my1.dq);
        if (my0.sc > -1e8f && d0 < sep_sq) { if (sc > my0.sc) my0 = {sc, vp, dq, dp}; }
        else if (my1.sc > -1e8f && d1 < sep_sq) { if (sc > my1.sc) { my1 = {sc, vp, dq, dp}; if (my1.sc > my0.sc) { CoarsePeak t=my0; my0=my1; my1=t; } } }
        else if (sc > my0.sc) { my1 = my0; my0 = {sc, vp, dq, dp}; }
        else if (sc > my1.sc) { my1 = {sc, vp, dq, dp}; }
    }

    threadgroup CoarsePeak tg_cand[256], tg_top[24];
    tg_cand[2u * tid] = my0; tg_cand[2u * tid + 1u] = my1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int np = 0, lim = min(cfg.k2, 24);
        for (int c = 0; c < 256; ++c) {
            CoarsePeak cp = tg_cand[c];
            if (cp.sc <= -1e8f) continue;
            int ni = -1;
            for (int m = 0; m < np; ++m) {
                float dvp = cp.vp - tg_top[m].vp, ddq = cp.dq - tg_top[m].dq;
                if (dvp * dvp + ddq * ddq < sep_sq) { ni = m; break; }
            }
            if (ni >= 0) { if (cp.sc > tg_top[ni].sc) tg_top[ni] = cp; }
            else if (np < lim) { tg_top[np++] = cp; }
            else {
                int mm = 0; float ms = tg_top[0].sc;
                for (int m = 1; m < lim; ++m) if (tg_top[m].sc < ms) { ms = tg_top[m].sc; mm = m; }
                if (cp.sc > ms) tg_top[mm] = cp;
            }
        }
        int base_out = seed_i * lim;
        for (int m = 0; m < np; ++m) all_out[base_out + m] = tg_top[m];
        all_nout[seed_i] = np;
    }
}

inline float eval_direct_27(
    float e0, float n0, float inv_d, float ve, float vn, int n_nights, float cap,
    constant Night4 *nights,
    device const float *psi0, device const float *phi0,
    device const float *psi1, device const float *phi1,
    device const float *psi2, device const float *phi2,
    thread float &out_rem_snr, thread int &out_n_val, thread int &out_n_seas
) {
    float p_sum = 0.0f, f_sum = 0.0f;
    float sp[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sf[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint smask = 0u;
    int n_val = 0;
    for (int k = 0; k < n_nights; ++k) {
        Night4 nm = nights[k];
        int ix = int(round(fma(ve, nm.dt_ex_hi, fma(inv_d, nm.par_ex_hi, fma(-e0, nm.inv_pix_hi, nm.ox_hi)))));
        int iy = int(round(fma(vn, nm.dt_ny_hi, fma(inv_d, nm.par_ny_hi, fma(n0, nm.inv_pix_hi, nm.oy_hi)))));
        if (uint(ix) >= nm.w_hi || uint(iy) >= nm.h_hi) continue;
        uint off = (nm.nl_hi * nm.h_hi + uint(iy)) * nm.w_hi + uint(ix);
        float a, b;
        if (nm.layer_id == 0u) { a = psi0[off]; b = phi0[off]; }
        else if (nm.layer_id == 1u) { a = psi1[off]; b = phi1[off]; }
        else { a = psi2[off]; b = phi2[off]; }
        if (!isfinite(a) || !isfinite(b) || b <= 0.0f) continue;
        float lim = cap * sqrt(b);
        float p = clamp(a, -lim, lim);
        p_sum += p; f_sum += b; n_val += 1;
        sp[nm.season_id] += p; sf[nm.season_id] += b; smask |= nm.season_bit;
    }
    int n_seas = int(popcount(smask));
    out_n_val = n_val; out_n_seas = n_seas;
    if (n_val < 12 || n_seas < 3 || f_sum <= 0.0f) { out_rem_snr = -1e9f; return -1e9f; }
    int best_s = -1; float best_ss = -1e9f;
    for (int s = 0; s < 5; ++s) {
        if (sf[s] > 0.0f) { float ss = sp[s] * rsqrt(sf[s]); if (ss > best_ss) { best_ss = ss; best_s = s; } }
    }
    if (best_s < 0) { out_rem_snr = -1e9f; return -1e9f; }
    float rem_p = p_sum - sp[best_s], rem_f = f_sum - sf[best_s];
    if (rem_f <= 0.0f) { out_rem_snr = -1e9f; return -1e9f; }
    float rem_snr = rem_p * rsqrt(rem_f);
    out_rem_snr = rem_snr;
    if (rem_snr < 2.5f) return -1e9f;
    return p_sum * rsqrt(f_sum);
}

kernel void link_stage23_direct(
    constant LinkParams4 &cfg [[buffer(0)]],
    device const float4 *seeds [[buffer(1)]],
    constant Night4 *nights [[buffer(2)]],
    device const float *psi0 [[buffer(3)]], device const float *phi0 [[buffer(4)]],
    device const float *psi1 [[buffer(5)]], device const float *phi1 [[buffer(6)]],
    device const float *psi2 [[buffer(7)]], device const float *phi2 [[buffer(8)]],
    device const CoarsePeak *all_in [[buffer(9)]],
    device const int *all_nin [[buffer(10)]],
    device LinkResult *results [[buffer(11)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int seed_i = cfg.seed_offset + int(tg_idx);
    if (seed_i >= cfg.n_seeds) return;
    float4 sd = seeds[seed_i];
    float e_i = sd.x, n_i = sd.y, up_i = sd.z, uq_i = sd.w;
    int n_nights = cfg.n_nights, np = all_nin[seed_i];

    LinkResult loc = {-1e9f, -1e9f, e_i, n_i, 0, 0, 0, 0, 0};
    int k2 = min(cfg.k2, 24);
    int base_in = seed_i * k2;
    int total = np * 75;
    for (int idx = int(tid); idx < total; idx += 128) {
        int m = idx / 75, rem = idx - m * 75;
        int idp = (rem / 25) - 1, rem2 = rem % 25;
        int ivp = (rem2 / 5) - 2, idq = (rem2 % 5) - 2;
        CoarsePeak pk = all_in[base_in + m];
        float dp = pk.dp + float(idp) * 0.015f;
        float vp = pk.vp + float(ivp) * 0.0010f;
        float inv_d = (up_i + dp - vp) / cfg.slope_norm;
        if (inv_d < cfg.inv_min || inv_d > cfg.inv_max) continue;
        float v_esc = 1.03f * cfg.escape_const * inv_d * sqrt(inv_d);
        if (fabs(vp) > v_esc) continue;
        float dq = pk.dq + float(idq) * 0.0010f;
        float vq = uq_i + dq;
        if (vp * vp + vq * vq > v_esc * v_esc) continue;
        float ve = fma(vp, cfg.s_hat_e, vq * cfg.p_hat_e);
        float vn = fma(vp, cfg.s_hat_n, vq * cfg.p_hat_n);
        float rem_snr = -1e9f; int nv = 0, ns = 0;
        float sc = eval_direct_27(e_i, n_i, inv_d, ve, vn, n_nights, cfg.cap, nights, psi0, phi0, psi1, phi1, psi2, phi2, rem_snr, nv, ns);
        if (sc > loc.score) loc = {sc, rem_snr, e_i, n_i, inv_d, ve, vn, nv, ns};
    }

    threadgroup LinkResult tg_res[128], tg_best;
    tg_res[tid] = loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        LinkResult best = tg_res[0];
        for (int t = 1; t < 128; ++t) if (tg_res[t].score > best.score) best = tg_res[t];
        tg_best = best;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_best.score >= 5.5f) {
        LinkResult ploc = {-1e9f, -1e9f, tg_best.e0, tg_best.n0, tg_best.inv_d, tg_best.ve, tg_best.vn, 0, 0};
        if (tid < 81u) {
            int t = int(tid);
            int ie = (t / 27) - 1, r1 = t % 27;
            int in_ = (r1 / 9) - 1, r2 = r1 % 9;
            int ive = (r2 / 3) - 1, ivn = (r2 % 3) - 1;
            float e_t = tg_best.e0 + float(ie) * 0.75f;
            float n_t = tg_best.n0 + float(in_) * 0.75f;
            float ve_t = tg_best.ve + float(ive) * 0.0005f;
            float vn_t = tg_best.vn + float(ivn) * 0.0005f;
            float rem_snr = -1e9f; int nv = 0, ns = 0;
            float sc = eval_direct_27(e_t, n_t, tg_best.inv_d, ve_t, vn_t, n_nights, cfg.cap, nights, psi0, phi0, psi1, phi1, psi2, phi2, rem_snr, nv, ns);
            ploc = {sc, rem_snr, e_t, n_t, tg_best.inv_d, ve_t, vn_t, nv, ns};
        }
        tg_res[tid] = ploc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            LinkResult best = tg_best;
            for (int t = 0; t < 81; ++t) if (tg_res[t].score > best.score) best = tg_res[t];
            results[seed_i] = best;
        }
    } else if (tid == 0u) {
        results[seed_i] = tg_best;
    }
}
