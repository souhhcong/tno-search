#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define TOP_K 24

typedef struct {
    float sc;
    float vp;
    float dq;
    float dp;
} CoarsePeak;

static inline float eval_exact_27(
    float e0, float n0, float inv_d, float ve, float vn,
    int n_nights,
    const float *dt, const float *par_e, const float *par_n,
    const int *season_id, const int *layer_id, const int *night_in_layer,
    const float *p_hi[3], const float *f_hi[3],
    const int h_hi[3], const int w_hi[3],
    const float orig_e[3], const float orig_n[3], const float pix_hi[3],
    float *out_rem_snr, int *out_n_val, int *out_n_seas
) {
    float p_sum = 0.0f;
    float f_sum = 0.0f;
    float sp[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sf[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int shit[5] = {0, 0, 0, 0, 0};
    int n_val = 0;

    for (int k = 0; k < n_nights; ++k) {
        int lid = layer_id[k];
        int nl = night_in_layer[k];
        int h = h_hi[lid];
        int w = w_hi[lid];
        float cx = 0.5f * (float)w - 0.5f;
        float cy = 0.5f * (float)h - 0.5f;
        float e = e0 + inv_d * par_e[k] + ve * dt[k];
        float n = n0 + inv_d * par_n[k] + vn * dt[k];
        int ix = (int)lroundf(cx - (e - orig_e[lid]) / pix_hi[lid]);
        int iy = (int)lroundf(cy + (n - orig_n[lid]) / pix_hi[lid]);
        if (ix < 0 || ix >= w || iy < 0 || iy >= h) {
            continue;
        }
        size_t off = ((size_t)nl * (size_t)h + (size_t)iy) * (size_t)w + (size_t)ix;
        float fk = f_hi[lid][off];
        if (fk <= 0.0f) {
            continue;
        }
        float pk = p_hi[lid][off];
        p_sum += pk;
        f_sum += fk;
        n_val += 1;
        int sid = season_id[k];
        if (sid >= 0 && sid < 5) {
            sp[sid] += pk;
            sf[sid] += fk;
            shit[sid] = 1;
        }
    }

    int n_seas = shit[0] + shit[1] + shit[2] + shit[3] + shit[4];
    *out_n_val = n_val;
    *out_n_seas = n_seas;
    if (n_val < 12 || n_seas < 3 || f_sum <= 0.0f) {
        *out_rem_snr = -1e9f;
        return -1e9f;
    }

    int best_s = -1;
    float best_ss = -1e9f;
    for (int s = 0; s < 5; ++s) {
        if (sf[s] > 0.0f) {
            float ss = sp[s] / sqrtf(sf[s]);
            if (ss > best_ss) {
                best_ss = ss;
                best_s = s;
            }
        }
    }
    if (best_s < 0) {
        *out_rem_snr = -1e9f;
        return -1e9f;
    }
    float rem_p = p_sum - sp[best_s];
    float rem_f = f_sum - sf[best_s];
    if (rem_f <= 0.0f) {
        *out_rem_snr = -1e9f;
        return -1e9f;
    }
    float rem_snr = rem_p / sqrtf(rem_f);
    *out_rem_snr = rem_snr;
    if (rem_snr < 2.5f) {
        return -1e9f;
    }
    return p_sum / sqrtf(f_sum);
}

void link_seed_batch(
    int start_idx, int end_idx,
    const float *se, const float *sn, const float *su_par, const float *su_perp,
    float s_hat_e, float s_hat_n, float p_hat_e, float p_hat_n,
    float slope_norm, float escape_const, float inv_min, float inv_max,
    int n_nights,
    const float *dt, const float *par_e, const float *par_n,
    const int *season_id, const int *layer_id, const int *night_in_layer,
    const float *p_sm_0, const float *f_sm_0,
    const float *p_sm_1, const float *f_sm_1,
    const float *p_sm_2, const float *f_sm_2,
    const int *h_sm, const int *w_sm,
    const float *orig_e, const float *orig_n, const float *pix_sm,
    const float *p_hi_0, const float *f_hi_0,
    const float *p_hi_1, const float *f_hi_1,
    const float *p_hi_2, const float *f_hi_2,
    const int *h_hi, const int *w_hi, const float *pix_hi,
    float *out_score, float *out_rem_snr,
    float *out_e0, float *out_n0, float *out_inv_d, float *out_ve, float *out_vn,
    int *out_n_val, int *out_n_seas
) {
    const float *p_sm[3] = {p_sm_0, p_sm_1, p_sm_2};
    const float *f_sm[3] = {f_sm_0, f_sm_1, f_sm_2};
    const float *p_hi[3] = {p_hi_0, p_hi_1, p_hi_2};
    const float *f_hi[3] = {f_hi_0, f_hi_1, f_hi_2};

    float cx_sm[3], cy_sm[3], inv_pix_sm[3];
    for (int l = 0; l < 3; ++l) {
        cx_sm[l] = 0.5f * (float)w_sm[l] - 0.5f;
        cy_sm[l] = 0.5f * (float)h_sm[l] - 0.5f;
        inv_pix_sm[l] = 1.0f / pix_sm[l];
    }

    const float du_par_vals[5] = {-0.10f, -0.05f, 0.0f, 0.05f, 0.10f};
    const float dv_coarse = 0.0045f;
    const float du_perp_max = 0.12f;
    const float v_esc_max = 1.03f * escape_const * inv_max * sqrtf(inv_max);
    const int n_vp = (int)ceilf(2.0f * v_esc_max / dv_coarse) + 1;
    const int n_dq = (int)ceilf(2.0f * du_perp_max / dv_coarse) + 1;
    const float sep_sq = 0.015f * 0.015f;

    for (int i = start_idx; i < end_idx; ++i) {
        float e_i = se[i];
        float n_i = sn[i];
        float up_i = su_par[i];
        float uq_i = su_perp[i];

        CoarsePeak peaks[TOP_K];
        int n_peaks = 0;

        /* Stage 1: Coarse 27-night scan on 1.0"-pixel smoothed maps */
        for (int ip = 0; ip < 5; ++ip) {
            float dp = du_par_vals[ip];
            for (int iv = 0; iv < n_vp; ++iv) {
                float vp = -v_esc_max + (float)iv * dv_coarse;
                float inv_d = (up_i + dp - vp) / slope_norm;
                if (inv_d < inv_min || inv_d > inv_max) {
                    continue;
                }
                float v_esc = 1.03f * escape_const * inv_d * sqrtf(inv_d);
                if (fabsf(vp) > v_esc) {
                    continue;
                }
                float v_esc_sq = v_esc * v_esc;
                float vp_sq = vp * vp;

                for (int iq = 0; iq < n_dq; ++iq) {
                    float dq = -du_perp_max + (float)iq * dv_coarse;
                    float vq = uq_i + dq;
                    if (vp_sq + vq * vq > v_esc_sq) {
                        continue;
                    }
                    float ve = vp * s_hat_e + vq * p_hat_e;
                    float vn = vp * s_hat_n + vq * p_hat_n;

                    float p_sum = 0.0f;
                    float f_sum = 0.0f;
                    int n_val = 0;
                    int smask = 0;

                    for (int k = 0; k < n_nights; ++k) {
                        int lid = layer_id[k];
                        int h = h_sm[lid];
                        int w = w_sm[lid];
                        float e = e_i + inv_d * par_e[k] + ve * dt[k];
                        float n = n_i + inv_d * par_n[k] + vn * dt[k];
                        int ix = (int)lroundf(cx_sm[lid] - (e - orig_e[lid]) * inv_pix_sm[lid]);
                        int iy = (int)lroundf(cy_sm[lid] + (n - orig_n[lid]) * inv_pix_sm[lid]);
                        if (ix < 0 || ix >= w || iy < 0 || iy >= h) {
                            continue;
                        }
                        size_t off = ((size_t)night_in_layer[k] * (size_t)h + (size_t)iy) * (size_t)w + (size_t)ix;
                        float fk = f_sm[lid][off];
                        if (fk <= 0.0f) {
                            continue;
                        }
                        p_sum += p_sm[lid][off];
                        f_sum += fk;
                        n_val += 1;
                        smask |= (1 << season_id[k]);
                    }

                    if (n_val < 12 || f_sum <= 0.0f) {
                        continue;
                    }
                    int n_seas = __builtin_popcount((unsigned int)smask);
                    if (n_seas < 3) {
                        continue;
                    }
                    float sc = p_sum / sqrtf(f_sum);

                    /* Insert into separated top-K */
                    int near_idx = -1;
                    for (int m = 0; m < n_peaks; ++m) {
                        float dvp = vp - peaks[m].vp;
                        float ddq = dq - peaks[m].dq;
                        if (dvp * dvp + ddq * ddq < sep_sq) {
                            near_idx = m;
                            break;
                        }
                    }
                    if (near_idx >= 0) {
                        if (sc > peaks[near_idx].sc) {
                            peaks[near_idx].sc = sc;
                            peaks[near_idx].vp = vp;
                            peaks[near_idx].dq = dq;
                            peaks[near_idx].dp = dp;
                        }
                    } else if (n_peaks < TOP_K) {
                        peaks[n_peaks].sc = sc;
                        peaks[n_peaks].vp = vp;
                        peaks[n_peaks].dq = dq;
                        peaks[n_peaks].dp = dp;
                        n_peaks += 1;
                    } else {
                        int min_m = 0;
                        float min_sc = peaks[0].sc;
                        for (int m = 1; m < TOP_K; ++m) {
                            if (peaks[m].sc < min_sc) {
                                min_sc = peaks[m].sc;
                                min_m = m;
                            }
                        }
                        if (sc > min_sc) {
                            peaks[min_m].sc = sc;
                            peaks[min_m].vp = vp;
                            peaks[min_m].dq = dq;
                            peaks[min_m].dp = dp;
                        }
                    }
                }
            }
        }

        /* Stage 2: Exact 0.5"-pixel fine refinement around top-K coarse peaks */
        float best_sc = -1e9f;
        float best_rem = -1e9f;
        float best_e0 = e_i, best_n0 = n_i;
        float best_inv = 0.0f, best_ve = 0.0f, best_vn = 0.0f;
        int best_nv = 0, best_ns = 0;

        for (int m = 0; m < n_peaks; ++m) {
            float vp0 = peaks[m].vp;
            float dq0 = peaks[m].dq;
            float dp0 = peaks[m].dp;
            for (int idp = -1; idp <= 1; ++idp) {
                float dp = dp0 + (float)idp * 0.025f;
                for (int ivp = -2; ivp <= 2; ++ivp) {
                    float vp = vp0 + (float)ivp * 0.0012f;
                    float inv_d = (up_i + dp - vp) / slope_norm;
                    if (inv_d < inv_min || inv_d > inv_max) {
                        continue;
                    }
                    float v_esc = 1.03f * escape_const * inv_d * sqrtf(inv_d);
                    if (fabsf(vp) > v_esc) {
                        continue;
                    }
                    float v_esc_sq = v_esc * v_esc;
                    for (int idq = -2; idq <= 2; ++idq) {
                        float dq = dq0 + (float)idq * 0.0012f;
                        float vq = uq_i + dq;
                        if (vp * vp + vq * vq > v_esc_sq) {
                            continue;
                        }
                        float ve = vp * s_hat_e + vq * p_hat_e;
                        float vn = vp * s_hat_n + vq * p_hat_n;
                        float rem_snr = -1e9f;
                        int nv = 0, ns = 0;
                        float sc = eval_exact_27(
                            e_i, n_i, inv_d, ve, vn,
                            n_nights, dt, par_e, par_n, season_id, layer_id, night_in_layer,
                            p_hi, f_hi, h_hi, w_hi, orig_e, orig_n, pix_hi,
                            &rem_snr, &nv, &ns
                        );
                        if (sc > best_sc) {
                            best_sc = sc;
                            best_rem = rem_snr;
                            best_inv = inv_d;
                            best_ve = ve;
                            best_vn = vn;
                            best_nv = nv;
                            best_ns = ns;
                        }
                    }
                }
            }
        }

        /* Stage 3: Sub-pixel local polish for promising seeds */
        if (best_sc >= 5.0f) {
            float b_e0 = best_e0, b_n0 = best_n0, b_ve = best_ve, b_vn = best_vn;
            for (int ie = -1; ie <= 1; ++ie) {
                float e_t = b_e0 + (float)ie * 0.75f;
                for (int in = -1; in <= 1; ++in) {
                    float n_t = b_n0 + (float)in * 0.75f;
                    for (int ive = -1; ive <= 1; ++ive) {
                        float ve_t = b_ve + (float)ive * 0.0005f;
                        for (int ivn = -1; ivn <= 1; ++ivn) {
                            float vn_t = b_vn + (float)ivn * 0.0005f;
                            float rem_snr = -1e9f;
                            int nv = 0, ns = 0;
                            float sc = eval_exact_27(
                                e_t, n_t, best_inv, ve_t, vn_t,
                                n_nights, dt, par_e, par_n, season_id, layer_id, night_in_layer,
                                p_hi, f_hi, h_hi, w_hi, orig_e, orig_n, pix_hi,
                                &rem_snr, &nv, &ns
                            );
                            if (sc > best_sc) {
                                best_sc = sc;
                                best_rem = rem_snr;
                                best_e0 = e_t;
                                best_n0 = n_t;
                                best_ve = ve_t;
                                best_vn = vn_t;
                                best_nv = nv;
                                best_ns = ns;
                            }
                        }
                    }
                }
            }
        }

        out_score[i] = best_sc;
        out_rem_snr[i] = best_rem;
        out_e0[i] = best_e0;
        out_n0[i] = best_n0;
        out_inv_d[i] = best_inv;
        out_ve[i] = best_ve;
        out_vn[i] = best_vn;
        out_n_val[i] = best_nv;
        out_n_seas[i] = best_ns;
    }
}
