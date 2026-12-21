/* v18 linking kernels. radial_gpu.py compiles them after the scan and smoothing kernels of linker_gpu.metal.

   They differ from v17's in one thing, the path. v17 follows  x0 + vx dt + parallax / d  with d fixed.
   Here  (x0 + vx dt + parallax / d) / (1 + w dt - eu / d),  where w is the line-of-sight speed over the distance.
   Each pass tries one w, as a fraction u of the escape speed, so a near object's path can bend as it should. */

struct LinkParams4 {
    int n_seeds, seed_offset, n_nights;
    float s_hat_e, s_hat_n, p_hat_e, p_hat_n, slope_norm, escape_const, inv_min, inv_max, cap;
    int k0, k1, k2;
    int n_anchor, n_inner;
    int min_seas, min_nights_2s;
    float pen_2s, dist_pen_k;
    float u, u_free;  /* line-of-sight speed, and tangential room left, as fractions of escape speed */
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
    float dt, eu;  /* days since the reference date, Earth's motion toward the tile in AU */
};

struct NightProj {
    uint base, w, h, season_bit;
    float x0, par_x, dtp_x, dtq_x, y0, par_y, dtp_y, dtq_y;
    float ox, oy, dt, eu;
};

/* Fractional line-of-sight speed per day of this pass at distance 1/inv_d. */
inline float radial(constant LinkParams4 &cfg, float inv_d) {
    return cfg.u * cfg.escape_const * inv_d * sqrt(inv_d) / 206264.806f;
}

/* 1 / (1 + w dt - eu / d): how much closer or farther than on the reference date. Off by under 0.1 arcsec. */
inline float nearer(float w, float inv_d, float dt, float eu) {
    float x = fma(-w, dt, eu * inv_d);
    return 1.0f + x + x * x;
}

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
            fma(uq_i, cfg.p_hat_e * nm.dt_ex_sm4, -e_i * nm.inv_pix_sm4), nm.par_ex_sm4, cfg.s_hat_e * nm.dt_ex_sm4, cfg.p_hat_e * nm.dt_ex_sm4,
            fma(uq_i, cfg.p_hat_n * nm.dt_ny_sm4, n_i * nm.inv_pix_sm4), nm.par_ny_sm4, cfg.s_hat_n * nm.dt_ny_sm4, cfg.p_hat_n * nm.dt_ny_sm4,
            nm.ox_sm4, nm.oy_sm4, nm.dt, nm.eu
        };
        tg_n2[tid] = {
            nm.base_sm2, nm.w_sm2, nm.h_sm2, nm.season_bit,
            fma(uq_i, cfg.p_hat_e * nm.dt_ex_sm2, -e_i * nm.inv_pix_sm2), nm.par_ex_sm2, cfg.s_hat_e * nm.dt_ex_sm2, cfg.p_hat_e * nm.dt_ex_sm2,
            fma(uq_i, cfg.p_hat_n * nm.dt_ny_sm2, n_i * nm.inv_pix_sm2), nm.par_ny_sm2, cfg.s_hat_n * nm.dt_ny_sm2, cfg.p_hat_n * nm.dt_ny_sm2,
            nm.ox_sm2, nm.oy_sm2, nm.dt, nm.eu
        };
    }

    const float dv = 0.0078f, dv2 = 2.0f * dv, inv_dv2 = 1.0f / dv2;
    const float dq0 = -7.5f * dv2;
    const float v_esc_max = 1.03f * cfg.u_free * cfg.escape_const * cfg.inv_max * sqrt(cfg.inv_max);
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
                    float v_esc = 1.03f * cfg.u_free * cfg.escape_const * inv_d * sqrt(inv_d);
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
            float v_lim = 1.03f * cfg.u_free * cfg.escape_const * inv_d * sqrt(inv_d) + dv;
            if (vp * vp + vq * vq > v_lim * v_lim) continue;
            float p_sum = 0.0f, f_sum = 0.0f, w = radial(cfg, inv_d);
            int n_val = 0;
            for (int k = n_a; k < n_nights; ++k) {
                if (k >= n_ab && n_val >= 3) break;
                NightProj ns = tg_nm[k];
                float g = nearer(w, inv_d, ns.dt, ns.eu);
                int ix = int(round(fma(g, fma(dq, ns.dtq_x, fma(vp, ns.dtp_x, fma(inv_d, ns.par_x, ns.x0))), ns.ox)));
                int iy = int(round(fma(g, fma(dq, ns.dtq_y, fma(vp, ns.dtp_y, fma(inv_d, ns.par_y, ns.y0))), ns.oy)));
                if (uint(ix) < ns.w && uint(iy) < ns.h) {
                    half2 pf = pf_sm24[ns.base + pyramid_index(ix, iy, ns.w, ns.h)];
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
    const uint min_other_seas = (cfg.min_seas > 2) ? 2u : 1u;
    CoarsePeak my0 = {-1e9f, 0, 0, 0}, my1 = my0, my2 = my0;
    for (int idx = int(tid); idx < n_cell * 4; idx += 128) {
        CoarsePeak pk = tg_sh.cand[idx >> 2];
        if (pk.sc <= 0.0f) continue;
        float vp = pk.vp + ((idx & 1) ? 0.5f : -0.5f) * dv;
        float dq = pk.dq + ((idx & 2) ? 0.5f : -0.5f) * dv;
        float dp = pk.dp, vq = uq_i + dq;
        float inv_d = (up_i + dp - vp) / cfg.slope_norm;
        if (inv_d < cfg.inv_min || inv_d > cfg.inv_max) continue;
        float v_esc = 1.03f * cfg.u_free * cfg.escape_const * inv_d * sqrt(inv_d);
        if (vp * vp + vq * vq > v_esc * v_esc) continue;

        float p_sum = 0.0f, f_sum = 0.0f, w = radial(cfg, inv_d);
        int n_val = 0; uint smask = 0u;
        for (int k = n_a; k < n_nights; ++k) {
            NightProj ns = tg_n2[k];
            float g = nearer(w, inv_d, ns.dt, ns.eu);
                int ix = int(round(fma(g, fma(dq, ns.dtq_x, fma(vp, ns.dtp_x, fma(inv_d, ns.par_x, ns.x0))), ns.ox)));
            int iy = int(round(fma(g, fma(dq, ns.dtq_y, fma(vp, ns.dtp_y, fma(inv_d, ns.par_y, ns.y0))), ns.oy)));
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
            fma(uq_i, dtq_x, -e_i * nm.inv_pix_sm), nm.par_ex_sm, dtp_x, dtq_x,
            fma(uq_i, dtq_y, n_i * nm.inv_pix_sm), nm.par_ny_sm, dtp_y, dtq_y,
            nm.ox_sm, nm.oy_sm, nm.dt, nm.eu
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
        float v_esc = 1.03f * cfg.u_free * cfg.escape_const * inv_d * sqrt(inv_d);
        if (fabs(vp) > v_esc) continue;
        float dq = pk.dq + float(idq) * 0.0024f;
        float vq = uq_i + dq;
        if (vp * vp + vq * vq > v_esc * v_esc) continue;

        float p_sum = 0.0f, f_sum = 0.0f, w = radial(cfg, inv_d);
        int n_val = 0; uint smask = 0u;
        #pragma clang loop unroll_count(4)
        for (int k = 0; k < n_nights; ++k) {
            NightProj ns = tg_nm[k];
            float g = nearer(w, inv_d, ns.dt, ns.eu);
                int ix = int(round(fma(g, fma(dq, ns.dtq_x, fma(vp, ns.dtp_x, fma(inv_d, ns.par_x, ns.x0))), ns.ox)));
            int iy = int(round(fma(g, fma(dq, ns.dtq_y, fma(vp, ns.dtp_y, fma(inv_d, ns.par_y, ns.y0))), ns.oy)));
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
    float p_sum = 0.0f, f_sum = 0.0f, w = radial(cfg, inv_d);
    float sp[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sf[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint smask = 0u;
    int n_val = 0, n_other = 0;
    for (int k = 0; k < n_nights; ++k) {
        Night4 nm = nights[k];
        float g = nearer(w, inv_d, nm.dt, nm.eu);
        int ix = int(round(fma(g, fma(ve, nm.dt_ex_hi, fma(inv_d, nm.par_ex_hi, -e0 * nm.inv_pix_hi)), nm.ox_hi)));
        int iy = int(round(fma(g, fma(vn, nm.dt_ny_hi, fma(inv_d, nm.par_ny_hi, n0 * nm.inv_pix_hi)), nm.oy_hi)));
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
        float v_esc = 1.03f * cfg.u_free * cfg.escape_const * inv_d * sqrt(inv_d);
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
