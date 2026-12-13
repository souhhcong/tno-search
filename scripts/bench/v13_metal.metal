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

/* ============================================================================
 * Part 2: GPU Prep + Separable Gaussian Blur + Zero-Divergence link_seeds_27
 * ============================================================================ */

kernel void prep_pack_hi(
    device const float *psi [[buffer(0)]],
    device const float *phi [[buffer(1)]],
    device float2 *pf_hi [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant float &cap [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    float a = psi[i];
    float b = phi[i];
    bool ok = isfinite(a) && isfinite(b) && (b > 0.0f);
    float f = ok ? b : 0.0f;
    float lim = cap * sqrt(f);
    float p = ok ? clamp(a, -lim, lim) : 0.0f;
    pf_hi[i] = float2(p, f);
}

/* 13-tap Gaussian weights for sigma=1.5 (radius=6). */
constant float G15[7] = {
    0.26596152f, 0.21296534f, 0.10934005f, 0.03599398f,
    0.00759732f, 0.00102819f, 0.00008922f
};

/* Downsample 2x (::2, ::2) from pf_hi and apply horizontal 1D Gaussian blur. */
kernel void ds_blur_h(
    device const float2 *pf_hi [[buffer(0)]],
    device float2 *tmp [[buffer(1)]],
    constant uint *cfg [[buffer(2)]], /* {n_nights, h_hi, w_hi, h_sm, w_sm} */
    uint gid [[thread_position_in_grid]]
) {
    uint n_n = cfg[0], h_hi = cfg[1], w_hi = cfg[2], h_sm = cfg[3], w_sm = cfg[4];
    uint plane_sm = h_sm * w_sm;
    if (gid >= n_n * plane_sm) return;
    uint k = gid / plane_sm;
    uint rem = gid - k * plane_sm;
    uint y = rem / w_sm;
    uint x = rem - y * w_sm;
    uint row_hi = (k * h_hi + 2u * y) * w_hi;

    float2 acc = pf_hi[row_hi + 2u * x] * G15[0];
    for (int d = 1; d <= 6; ++d) {
        int xl = int(x) - d; if (xl < 0) xl = -xl - 1;
        int xr = int(x) + d; if (xr >= int(w_sm)) xr = 2 * int(w_sm) - xr - 1;
        xl = clamp(xl, 0, int(w_sm) - 1);
        xr = clamp(xr, 0, int(w_sm) - 1);
        acc += (pf_hi[row_hi + 2u * uint(xl)] + pf_hi[row_hi + 2u * uint(xr)]) * G15[d];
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

/* Stage 1A: L2-resident 2.0" max-pooled map (30 MB) + SIMD-coalesced iq (32 lanes share iv). */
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

    threadgroup float tg_x0[32];
    threadgroup float tg_y0[32];
    if (int(tid) < n_nights) {
        NightFast nm = nights[tid];
        tg_x0[tid] = fma(-e_i, nm.inv_pix_sm2, nm.ox_sm2);
        tg_y0[tid] = fma(n_i, nm.inv_pix_sm2, nm.oy_sm2);
    }

    const float du_par_vals[5] = {-0.10f, -0.05f, 0.0f, 0.05f, 0.10f};
    const float dv_1a = 0.0078f;
    const float inv_dv = 1.0f / dv_1a;
    const float du_perp_max = 0.12f;
    const float v_esc_max = 1.03f * cfg.escape_const * cfg.inv_max * sqrt(cfg.inv_max);
    const int n_vp = int(ceil(2.0f * v_esc_max * inv_dv)) + 1;
    const int n_dq = int(ceil(2.0f * du_perp_max * inv_dv)) + 1; /* 32 == 1 SIMD group */
    const float sep_sq = 0.018f * 0.018f;

    threadgroup uint tg_iv[1024];
    threadgroup atomic_uint tg_cnt;

    uint warp = tid >> 5u;
    uint lane = tid & 31u;

    CoarsePeak my0 = {-1e9f, 0.0f, 0.0f, 0.0f};
    CoarsePeak my1 = {-1e9f, 0.0f, 0.0f, 0.0f};
    CoarsePeak my2 = {-1e9f, 0.0f, 0.0f, 0.0f};

    for (int ip = 0; ip < 5; ++ip) {
        float dp = du_par_vals[ip];
        if (tid == 0u) atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int iv = int(tid); iv < n_vp; iv += 128) {
            float vp = -v_esc_max + float(iv) * dv_1a;
            float inv_d = (up_i + dp - vp) / cfg.slope_norm;
            if (inv_d < cfg.inv_min || inv_d > cfg.inv_max) continue;
            float v_esc = 1.03f * cfg.escape_const * inv_d * sqrt(inv_d);
            float rem_sq = v_esc * v_esc - vp * vp;
            if (rem_sq < 0.0f) continue;
            float lim_vq = sqrt(rem_sq);
            float lo_dq = max(-du_perp_max, -lim_vq - uq_i);
            float hi_dq = min(du_perp_max, lim_vq - uq_i);
            int iq_lo = max(0, int(ceil((lo_dq + du_perp_max) * inv_dv)));
            int iq_hi = min(n_dq - 1, int(floor((hi_dq + du_perp_max) * inv_dv)));
            if (iq_hi >= iq_lo) {
                uint pos = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                if (pos < 1024u) {
                    tg_iv[pos] = (uint(iv) << 12u) | (uint(iq_lo) << 6u) | uint(iq_hi - iq_lo);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint count = min(atomic_load_explicit(&tg_cnt, memory_order_relaxed), 1024u);
        for (uint u = warp; u < count; u += 4u) {
            uint packed = tg_iv[u];
            int iv = int(packed >> 12u);
            int iq_lo = int((packed >> 6u) & 63u);
            int iq_hi = iq_lo + int(packed & 63u);
            int iq = iq_lo + int(lane);
            if (iq > iq_hi) continue;

            float vp = -v_esc_max + float(iv) * dv_1a;
            float inv_d = (up_i + dp - vp) / cfg.slope_norm;
            float dq = -du_perp_max + float(iq) * dv_1a;
            float vq = uq_i + dq;
            float ve = fma(vp, cfg.s_hat_e, vq * cfg.p_hat_e);
            float vn = fma(vp, cfg.s_hat_n, vq * cfg.p_hat_n);

            float p_sum = 0.0f;
            float f_sum = 0.0f;
            int n_val = 0;
            uint smask = 0u;

            #pragma clang loop unroll_count(4)
            for (int k = 0; k < n_nights; ++k) {
                NightFast nm = nights[k];
                int ix = int(round(fma(ve, nm.dt_ex_sm2, fma(inv_d, nm.par_ex_sm2, tg_x0[k]))));
                int iy = int(round(fma(vn, nm.dt_ny_sm2, fma(inv_d, nm.par_ny_sm2, tg_y0[k]))));
                if (uint(ix) < nm.w_sm2 && uint(iy) < nm.h_sm2) {
                    half2 pf = pf_sm2[nm.base_sm2 + uint(iy) * nm.w_sm2 + uint(ix)];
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
            float d2 = (vp - my2.vp) * (vp - my2.vp) + (dq - my2.dq) * (dq - my2.dq);
            if (my0.sc > -1e8f && d0 < sep_sq) {
                if (sc > my0.sc) my0 = {sc, vp, dq, dp};
            } else if (my1.sc > -1e8f && d1 < sep_sq) {
                if (sc > my1.sc) my1 = {sc, vp, dq, dp};
            } else if (my2.sc > -1e8f && d2 < sep_sq) {
                if (sc > my2.sc) my2 = {sc, vp, dq, dp};
            } else if (sc > my0.sc) {
                my2 = my1; my1 = my0; my0 = {sc, vp, dq, dp};
            } else if (sc > my1.sc) {
                my2 = my1; my1 = {sc, vp, dq, dp};
            } else if (sc > my2.sc) {
                my2 = {sc, vp, dq, dp};
            }
        }
    }

    threadgroup CoarsePeak tg_cand[384];
    tg_cand[3u * tid] = my0;
    tg_cand[3u * tid + 1u] = my1;
    tg_cand[3u * tid + 2u] = my2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        CoarsePeak top[48];
        int np = 0;
        for (int c = 0; c < 384; ++c) {
            CoarsePeak cp = tg_cand[c];
            if (cp.sc <= -1e8f) continue;
            int near_idx = -1;
            for (int m = 0; m < np; ++m) {
                float dvp = cp.vp - top[m].vp;
                float ddq = cp.dq - top[m].dq;
                if (dvp * dvp + ddq * ddq < sep_sq) { near_idx = m; break; }
            }
            if (near_idx >= 0) {
                if (cp.sc > top[near_idx].sc) top[near_idx] = cp;
            } else if (np < 48) {
                top[np++] = cp;
            } else {
                int min_m = 0;
                float min_sc = top[0].sc;
                for (int m = 1; m < 48; ++m) {
                    if (top[m].sc < min_sc) { min_sc = top[m].sc; min_m = m; }
                }
                if (cp.sc > min_sc) top[min_m] = cp;
            }
        }
        int base_out = seed_i * 48;
        for (int m = 0; m < np; ++m) all_top48[base_out + m] = top[m];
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
    tg_cand[2u * tid] = my0;
    tg_cand[2u * tid + 1u] = my1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        CoarsePeak top[24];
        int np = 0;
        for (int c = 0; c < 256; ++c) {
            CoarsePeak cp = tg_cand[c];
            if (cp.sc <= -1e8f) continue;
            int near_idx = -1;
            for (int m = 0; m < np; ++m) {
                float dvp = cp.vp - top[m].vp;
                float ddq = cp.dq - top[m].dq;
                if (dvp * dvp + ddq * ddq < sep_sq) { near_idx = m; break; }
            }
            if (near_idx >= 0) {
                if (cp.sc > top[near_idx].sc) top[near_idx] = cp;
            } else if (np < 24) {
                top[np++] = cp;
            } else {
                int min_m = 0;
                float min_sc = top[0].sc;
                for (int m = 1; m < 24; ++m) {
                    if (top[m].sc < min_sc) { min_sc = top[m].sc; min_m = m; }
                }
                if (cp.sc > min_sc) top[min_m] = cp;
            }
        }
        int base_out = seed_i * 24;
        for (int m = 0; m < np; ++m) all_top24[base_out + m] = top[m];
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
