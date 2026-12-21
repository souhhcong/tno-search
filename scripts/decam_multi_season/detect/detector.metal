#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;

constant uint NIGHTS [[function_constant(0)]];

/* Zero-copy cropped anchor prep + global f_max reduction */
kernel void prep_crop_anchor(
    device const float *psi [[buffer(0)]],
    device const float *phi [[buffer(1)]],
    device half2 *pf_crop [[buffer(2)]],
    device atomic_uint *fmax_bits [[buffer(3)]],
    constant int *cfg [[buffer(4)]], /* {n_n, h_hi, w_hi, h_s, w_s, h_c, w_c, ox_s, oy_s, step} */
    constant float &cap [[buffer(5)]],
    constant uint *perm [[buffer(6)]], /* night gid.z reads source map perm[gid.z] */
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
            uint idx = (perm[gid.z] * uint(h_hi) + uint(ys * step)) * uint(w_hi) + uint(xs * step);
            float a = psi[idx], b = phi[idx];
            bool ok = isfinite(a) && isfinite(b) && (b > 0.0f);
            if (ok) {
                f = b;
                float lim = cap * sqrt(f);
                p = clamp(a, -lim, lim);
            }
        }
        pf_crop[(gid.z * uint(h_c) + gid.y) * uint(w_c) + gid.x] = f >= 6.104e-5f ? half2(p, f) : half2(0.0h);
    }
    float sg_max = simd_max(f);
    if (simd_is_first() && sg_max > 0.0f) {
        atomic_fetch_max_explicit(fmax_bits, as_type<uint>(sg_max), memory_order_relaxed);
    }
}

/* The same crop from maps already capped, cut to the scan grid and packed as half2. */
kernel void crop_packed(
    device const half2 *maps [[buffer(0)]],
    device half2 *pf_crop [[buffer(2)]],
    constant int *cfg [[buffer(4)]], /* as prep_crop_anchor */
    constant uint *perm [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    int h = cfg[1], w = cfg[2], h_c = cfg[5], w_c = cfg[6];
    int x = int(gid.x) + cfg[7], y = int(gid.y) + cfg[8];
    bool inside = x >= 0 && x < w && y >= 0 && y < h;
    pf_crop[(gid.z * uint(h_c) + gid.y) * uint(w_c) + gid.x] =
        inside ? maps[(ulong(perm[gid.z]) * uint(h) + uint(y)) * uint(w) + uint(x)] : half2(0.0h);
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

/* v23: a second window bound. For any track, by Cauchy-Schwarz over nights with weight,
   (sum p)^2 / sum f <= sum over nights of p+^2 / f, and an uncovered pixel has p = f = 0 and adds nothing.
   So score^2 <= sum over nights of the window maximum of p+^2 / f. Unlike the (p, f) bound it stays finite
   where windows reach uncovered pixels, which is where that bound passes every group. Quantized upwards. */
kernel void win_h_s2(
    device const float2 *pf [[buffer(0)]],
    device uchar *tmp [[buffer(1)]],
    constant uint4 &cfg [[buffer(2)]], /* {w, h, size, night} */
    constant float &cap [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = cfg.x, h = cfg.y, sz = cfg.z;
    if (gid.x >= w || gid.y >= h) return;
    uint row = (cfg.w * h + gid.y) * w;
    float mx = 0.0f;
    for (uint dx = 0u; dx < sz; ++dx) {
        float2 c = (gid.x + dx < w) ? pf[row + gid.x + dx] : float2(0.0f);
        float s2 = (c.y > 0.0f && c.x > 0.0f) ? c.x * c.x / c.y : 0.0f;
        mx = max(mx, s2);
    }
    /* p is clamped to cap * sqrt(f), so s2 <= cap^2 up to rounding; the 1.001 covers that rounding */
    int q = int(ceil(mx * 1.001f * (255.0f / (cap * cap))));
    tmp[gid.y * w + gid.x] = uchar(clamp(q, 0, 255));
}

kernel void win_v_s2(
    device const uchar *tmp [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant uint4 &cfg [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = cfg.x, h = cfg.y, sz = cfg.z;
    if (gid.x >= w || gid.y >= h) return;
    uchar mx = 0u;
    for (uint dy = 0u; dy < sz; ++dy) {
        uchar c = (gid.y + dy < h) ? tmp[(gid.y + dy) * w + gid.x] : uchar(0u);
        mx = max(mx, c);
    }
    out[gid.y * w + gid.x] = mx;
}

// Dense search for a small physical bank. One thread owns a 2 x 2 patch.
// The v23 driver gives the cropped maps at least eight extra rows and columns.
kernel void score_pruned_u8_k(
    device const half2 *pf [[buffer(0)]],
    device const uint *shifts [[buffer(1)]],
    constant uint *cfg [[buffer(2)]],
    device float *high [[buffer(3)]],
    device int *hi [[buffer(4)]],
    constant uint &tracks [[buffer(5)]],
    constant float &least [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint stride = cfg[0], width = cfg[1], height = cfg[3];
    uint x = tg.x * 32u + (tid & 15u)*2u;
    uint y = tg.y * 16u + (tid >> 4u)*2u;
    if (x >= width || y >= height) return;
    uint start = y * stride + x;
    float4 best = float4(-INFINITY);
    int4 index = int4(0);
    for (uint i = 0; i < tracks; ++i) {
        float4 p = 0.0f, f = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < NIGHTS; ++k) {
            uint a = start + shifts[i * NIGHTS + k];
            half2 u = pf[a], v = pf[a+1], w = pf[a+stride], z = pf[a+stride+1];
            p += float4(u.x,v.x,w.x,z.x);
            f += float4(u.y,v.y,w.y,z.y);
        }
        float4 score = p * rsqrt(max(f, 1.e-30f));
        bool4 update = (f > 0.f) & (score >= least) & (score > best);
        best = select(best, score, update);
        index = select(index, int4(i), update);
    }
    for (uint j = 0u; j < 4u; j++) {
        uint xx = x + (j & 1u), yy = y + (j >> 1u);
        if (xx < width && yy < height) {
            high[yy * width + xx] = best[j];
            hi[yy * width + xx] = index[j];
        }
    }
}

// One SIMD group per peak, 3x3 start positions x 3x3 velocity offsets.
// At the end of the anchor season one velocity step is two raw pixels.
kernel void v26_local(
    device const float *psi [[buffer(0)]], device const float *phi [[buffer(1)]],
    device const float2 *xy [[buffer(2)]], constant float *time [[buffer(3)]],
    constant uint *order [[buffer(4)]], constant uint3 &shape [[buffer(5)]],
    device float2 *result [[buffer(6)]],
    uint i [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    float best = -INFINITY;
    uint index = 81;
    for (uint j = lane; j < 81; j += 32) {
        float2 delta = float2(j%3, (j/3)%3) - 1.f;
        float2 dv = float2((j/9)%3, j/27) - 1.f;
        float2 sum = 0.f;
        for (uint k = 0; k < shape.x; ++k) {
            int2 pos = int2(rint(xy[i*shape.x+k] + delta + dv*time[k]));
            if (uint(pos.x) >= shape.z || uint(pos.y) >= shape.y) continue;
            uint a = (order[k]*shape.y + uint(pos.y))*shape.z + uint(pos.x);
            float p = psi[a], f = phi[a];
            if (isfinite(p) && isfinite(f) && f > 0.f) {
                float cap = 4.f*sqrt(f);
                sum += float2(clamp(p, -cap, cap), f);
            }
        }
        float score = sum.y > 0.f ? sum.x*rsqrt(sum.y) : -INFINITY;
        if (score > best) { best = score; index = j; }
    }
    float score = simd_max(best);
    uint pick = simd_min(best == score ? index : 81u);
    if (!lane) result[i] = float2(score, float(pick));
}
/* 13-tap Gaussian weights for sigma=1.5 (radius=6). */
constant float G15[7] = {
    0.26596152f, 0.21296534f, 0.10934005f, 0.03599398f,
    0.00759732f, 0.00102819f, 0.00008922f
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

// The linker gathers along short arcs in both axes. Pack each full 4x8
// block into 128 bytes in Morton order. Each eight-row strip still takes
// exactly 8*w elements. Store its right edge and any bottom rows linearly.
inline uint pyramid_index(uint x, uint y, uint w, uint h) {
    if ((y | 7u) >= h) return y * w + x;
    uint strip = (y & ~7u) * w;
    uint full = w & ~3u;
    if (x >= full) return strip + full * 8u + (y & 7u) * (w - full) + (x - full);
    uint offset = (x & 1u) | ((y & 1u) << 1) | ((x & 2u) << 1) | ((y & 6u) << 2);
    return strip + (x & ~3u) * 8u + offset;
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
        pf_sm[base + pyramid_index(x, y, w_sm, h_sm)] = half2(clamp(acc.x, -60000.0f, 60000.0f), clamp(acc.y, 0.0f, 60000.0f));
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
        for (int dx = -1; dx <= 1; ++dx) {
            int x = cx + dx;
            if (x < 0 || x >= int(w_in)) continue;
            half2 cur = src[base + pyramid_index(x, y, w_in, h_in)];
            if (cur.y > 0.0h && (!has || cur.x > best.x)) { best = cur; has = true; }
        }
    }
    dst[gid.z * h_out * w_out + pyramid_index(gid.x, gid.y, w_out, h_out)] = best;
}

struct LinkParams4 {
    int n_seeds, seed_offset, n_nights;
    float s_hat_e, s_hat_n, p_hat_e, p_hat_n, slope_norm, escape_const, inv_min, inv_max, cap;
    int k0, k1, k2;
    int n_anchor, n_inner;
    int min_seas, min_nights_2s;
    float pen_2s, dist_pen_k;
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

    threadgroup NightProj tg_nm[48], tg_n2[48];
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
    const float dq0 = -7.5f * dv2;
    const float v_esc_max = 1.03f * cfg.escape_const * cfg.inv_max * sqrt(cfg.inv_max);
    const int n_vp = int(ceil(2.0f * v_esc_max * inv_dv2)) + 1;

    // The three phases share storage. After the coarse scan only the grid
    // indices are needed, not a copy of all four floats for every peak.
    threadgroup union { uint iv[512]; uint keys[1024]; CoarsePeak cand[384]; } tg_sh;
    threadgroup uint tg_wt[4];
    uint warp = tid >> 5u, lane = tid & 31u, hgroup = tid >> 4u, hlane = tid & 15u;
    const int per = clamp(cfg.k0, 1, 8), n_cell = per * 128;
    float scores[8];
    uint keys[8];
    for (int m = 0; m < 8; ++m) { scores[m] = -1e9f; keys[m] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ip = 1; ip < 4; ++ip) {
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
            for (int k = n_a; k < n_nights; ++k) {
                if (k >= n_ab && n_val >= 3) break;
                NightProj ns = tg_nm[k];
                int ix = int(round(fma(dq, ns.dtq_x, fma(vp, ns.dtp_x, fma(inv_d, ns.par_x, ns.x0)))));
                int iy = int(round(fma(dq, ns.dtq_y, fma(vp, ns.dtp_y, fma(inv_d, ns.par_y, ns.y0)))));
                if (uint(ix) < ns.w && uint(iy) < ns.h) {
                    half2 pf = pf_sm24[ns.base + pyramid_index(ix, iy, ns.w, ns.h)];
                    bool ok = (pf.y > 0.0h);
                    p_sum += ok ? float(pf.x) : 0.0f;
                    f_sum += ok ? float(pf.y) : 0.0f;
                    n_val += ok ? 1 : 0;
                }
            }
            if (f_sum <= 0.0f || p_sum <= 0.0f) continue;
            float score = p_sum * rsqrt(f_sum);
            if (score <= scores[7]) continue;
            // Low bits 1..5 encode ip, leaving key zero for empty slots.
            // Strict comparisons retain the original order on equal scores.
            uint key = (tg_sh.iv[u] << 3) | uint(ip + 1);
            #pragma clang loop unroll(full)
            for (int m = 7; m >= 0; --m) {
                if (score > scores[m]) {
                    bool shift = m > 0 && score > scores[max(m - 1, 0)];
                    scores[m] = shift ? scores[max(m - 1, 0)] : score;
                    keys[m] = shift ? keys[max(m - 1, 0)] : key;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < 8; ++m) tg_sh.keys[m * 128 + int(tid)] = keys[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sep_sq = 0.018f * 0.018f;
    const uint min_other_seas = (cfg.min_seas > 2) ? 2u : 1u;
    CoarsePeak my0 = {-1e9f, 0, 0, 0}, my1 = my0, my2 = my0;
    for (int idx = int(tid); idx < n_cell * 4; idx += 128) {
        // Four refinements per retained cell. Its original lane determines
        // dq. Reconstruct vp and dp from the same grid expressions as above.
        uint key = tg_sh.keys[idx >> 2];
        if (!key) continue;
        float vp = (-v_esc_max + float(key >> 3) * dv2) + ((idx & 1) ? 0.5f : -0.5f) * dv;
        float dq = (dq0 + float((idx >> 2) & 15) * dv2) + ((idx & 2) ? 0.5f : -0.5f) * dv;
        float dp = -0.10f + 0.05f * float((key & 7u) - 1u), vq = uq_i + dq;
        float inv_d = (up_i + dp - vp) / cfg.slope_norm;
        if (inv_d < cfg.inv_min || inv_d > cfg.inv_max) continue;
        float v_esc = 1.03f * cfg.escape_const * inv_d * sqrt(inv_d);
        if (vp * vp + vq * vq > v_esc * v_esc) continue;

        float p_sum = 0.0f, f_sum = 0.0f;
        int n_val = 0; uint smask = 0u;
        for (int k = n_a; k < n_nights; ++k) {
            NightProj ns = tg_n2[k];
            int ix = int(round(fma(dq, ns.dtq_x, fma(vp, ns.dtp_x, fma(inv_d, ns.par_x, ns.x0)))));
            int iy = int(round(fma(dq, ns.dtq_y, fma(vp, ns.dtp_y, fma(inv_d, ns.par_y, ns.y0)))));
            if (uint(ix) < ns.w && uint(iy) < ns.h) {
                half2 pf = pf_sm24[ns.base + pyramid_index(ix, iy, ns.w, ns.h)];
                bool ok = (pf.y > 0.0h);
                p_sum += ok ? float(pf.x) : 0.0f;
                f_sum += ok ? float(pf.y) : 0.0f;
                n_val += ok ? 1 : 0;
                smask |= ok ? ns.season_bit : 0u;
            }
        }
        uint n_other_s = popcount(smask);
        int req_n = (n_other_s >= 2u) ? 12 : cfg.min_nights_2s;
        if (n_val < 2 || n_val + n_a < req_n || n_other_s < min_other_seas || p_sum <= 0.0f || f_sum <= 0.0f) continue;
        float pen = (n_other_s == 1u) ? cfg.pen_2s : 0.0f;
        CoarsePeak c = {p_sum * rsqrt(f_sum) - pen, vp, dq, dp};
        if (c.sc <= my2.sc) continue;
        float d0 = (vp - my0.vp)*(vp - my0.vp) + (dq - my0.dq)*(dq - my0.dq);
        float d1 = (vp - my1.vp)*(vp - my1.vp) + (dq - my1.dq)*(dq - my1.dq);
        if (my0.sc > -1e8f && d0 < sep_sq) { if (c.sc > my0.sc) my0 = c; }
        else if (my1.sc > -1e8f && d1 < sep_sq) { if (c.sc > my1.sc) my1 = c; if (my1.sc > my0.sc) { CoarsePeak t = my0; my0 = my1; my1 = t; } }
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

    threadgroup NightProj tg_nm[48];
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
                half2 pf = pf_sm[ns.base + pyramid_index(ix, iy, ns.w, ns.h)];
                bool ok = (pf.y > 0.0h);
                p_sum += ok ? float(pf.x) : 0.0f;
                f_sum += ok ? float(pf.y) : 0.0f;
                n_val += ok ? 1 : 0;
                smask |= ok ? ns.season_bit : 0u;
            }
        }
        int n_seas = int(popcount(smask));
        bool ok_cand = (n_seas >= 3 && n_val >= 12) || (cfg.min_seas <= 2 && n_seas == 2 && n_val >= cfg.min_nights_2s);
        if (!ok_cand || f_sum <= 0.0f || p_sum <= 0.0f) continue;
        float pen = (n_seas == 2) ? cfg.pen_2s : 0.0f;
        float thr = my1.sc + pen;
        if (my1.sc > 0.0f && thr > 0.0f && p_sum * p_sum <= thr * thr * f_sum) continue;
        float sc = p_sum * rsqrt(f_sum) - pen;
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
    float e0, float n0, float inv_d, float ve, float vn, int n_nights,
    constant LinkParams4 &cfg,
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
    int n_val = 0, n_other = 0;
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
        float lim = cfg.cap * sqrt(b);
        float p = clamp(a, -lim, lim);
        p_sum += p; f_sum += b; n_val += 1;
        if (nm.layer_id != 0u) n_other += 1;
        sp[nm.season_id] += p; sf[nm.season_id] += b; smask |= nm.season_bit;
    }
    int n_seas = int(popcount(smask));
    out_n_val = n_val; out_n_seas = n_seas;
    bool ok_cand = (n_seas >= 3 && n_val >= 12) || (cfg.min_seas <= 2 && n_seas == 2 && n_val >= cfg.min_nights_2s && n_other >= 2);
    if (!ok_cand || f_sum <= 0.0f) { out_rem_snr = -1e9f; return -1e9f; }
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
    float pen = (n_seas == 2) ? cfg.pen_2s : 0.0f;
    float dpen = cfg.dist_pen_k * log(max(inv_d / cfg.inv_min, 1.0f));
    return p_sum * rsqrt(f_sum) - pen - dpen;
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
        float sc = eval_direct_27(e_i, n_i, inv_d, ve, vn, n_nights, cfg, nights, psi0, phi0, psi1, phi1, psi2, phi2, rem_snr, nv, ns);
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
            float sc = eval_direct_27(e_t, n_t, tg_best.inv_d, ve_t, vn_t, n_nights, cfg, nights, psi0, phi0, psi1, phi1, psi2, phi2, rem_snr, nv, ns);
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

// Each chunk covers up to 32 full tracks at one half-season peak.
struct NearBox {
    int n, H, W, x0, y0, w, h;
    float least;
};
kernel void complete_tracks(device const half2 *pf [[buffer(0)]], constant int *perm [[buffer(1)]],
                            device const int4 *chunk [[buffer(2)]], device const int *gt [[buffer(3)]],
                            device const int *mu [[buffer(4)]], device const short *offs [[buffer(5)]],
                            device atomic_ulong *best [[buffer(6)]], constant NearBox &c [[buffer(7)]],
                            uint id [[thread_position_in_grid]]) {
    int4 q = chunk[id];
    for (int k = q.z; k < q.w; k++) {
        int t = gt[k];
        int X0 = q.x - mu[2 * t], Y0 = q.y - mu[2 * t + 1];
        if (X0 + 1 < c.x0 || X0 - 1 >= c.x0 + c.w || Y0 + 1 < c.y0 || Y0 - 1 >= c.y0 + c.h)
            continue;
        float P[9] = {0}, F[9] = {0};
        device const short *o = offs + (long)t * 2 * c.n;
        for (int j = 0; j < c.n; j++) {
            int xx = X0 + o[j], yy = Y0 + o[c.n + j];
            device const half2 *m = pf + (long)perm[j] * c.H * c.W;
            for (int a = 0; a < 9; a++) {
                int u = xx + a % 3 - 1, v = yy + a / 3 - 1;
                if (u < 0 || v < 0 || u >= c.W || v >= c.H)
                    continue;
                half2 z = m[(long)v * c.W + u];
                P[a] += z.x;
                F[a] += z.y;
            }
        }
        for (int a = 0; a < 9; a++) {
            int X = X0 + a % 3 - 1, Y = Y0 + a / 3 - 1;
            if (F[a] <= 0 || X < c.x0 || X >= c.x0 + c.w || Y < c.y0 || Y >= c.y0 + c.h)
                continue;
            float s = P[a] * rsqrt(F[a]);
            if (s < c.least)
                continue;
            // Positive score first, then smallest track index on ties.
            atomic_max_explicit(best + (long)(Y - c.y0) * c.w + X - c.x0,
                                ((ulong)as_type<uint>(s) << 32) | (ulong)(0x7fffffff - t),
                                memory_order_relaxed);
        }
    }
}
