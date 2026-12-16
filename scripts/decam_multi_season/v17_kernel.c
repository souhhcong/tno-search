#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline int is_finite_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return (u & 0x7f800000u) != 0x7f800000u;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_sorted(const double *a, int n) {
    if (n <= 0) return 0.0;
    if (n & 1) return a[n >> 1];
    return 0.5 * (a[(n >> 1) - 1] + a[n >> 1]);
}

void refine_and_vet_v17(
    int n_cands,
    const double *cand_score, const double *cand_e0, const double *cand_n0,
    const double *cand_dist_au, const double *cand_ve, const double *cand_vn,
    const int *cand_n_seas,
    int n_nights, const float *dt_all, const float *par_e, const float *par_n,
    const int *season_id, const int *layer_id, const int *night_in_layer,
    int n_layers, const float **psis, const float **phis,
    const int *hs, const int *ws,
    const float *orig_es, const float *orig_ns, const float *pixs,
    double cap, double box_e0, double box_e1, double box_n0, double box_n1,
    int use_bg_slack, double bg_slack_base, double bg_slack_slope,
    int use_mad_slack, double mad_slack,
    int uncapped_refit, double min_score,
    int use_redesc, double redesc_eps, double redesc_sigma_out, double redesc_sigma_rot,
    double pen_2s, double dist_pen_k, double inv_min,
    double *out_score, double *out_ring_med, double *out_ring_mad,
    double *out_e0, double *out_n0, int *out_vetted
) {
    if (n_cands <= 0 || n_layers <= 0) return;
    double pix0 = (double)pixs[0];
    int rad = (int)llround(7.0 / pix0);
    int core_rad = (int)llround(3.5 / pix0);
    int c0 = rad - core_rad;
    int size = 2 * rad + 1;
    int core_size = 2 * core_rad + 1;
    int npix = size * size;
    int ncore = core_size * core_size;

    uint8_t *ring_mask = (uint8_t *)malloc((size_t)npix);
    uint8_t *core_sub_mask = (uint8_t *)malloc((size_t)ncore);
    double *sp_c = (double *)malloc((size_t)npix * sizeof(double));
    double *sf = (double *)malloc((size_t)npix * sizeof(double));
    double *sp_u_core = (double *)malloc((size_t)ncore * sizeof(double));
    double *max_p = (double *)malloc((size_t)ncore * sizeof(double));
    double *max_pf = (double *)malloc((size_t)ncore * sizeof(double));
    double *snr_u = (double *)malloc((size_t)ncore * sizeof(double));
    double *vals = (double *)malloc((size_t)npix * sizeof(double));
    double *devs = (double *)malloc((size_t)npix * sizeof(double));

    int max_n = (n_nights > 0) ? n_nights : 1;
    double *tr_pu = (double *)malloc((size_t)max_n * sizeof(double));
    double *tr_pc = (double *)malloc((size_t)max_n * sizeof(double));
    double *tr_f = (double *)malloc((size_t)max_n * sizeof(double));
    double *tr_flux = (double *)malloc((size_t)max_n * sizeof(double));
    int *tr_sid = (int *)malloc((size_t)max_n * sizeof(int));

    for (int dy = -rad; dy <= rad; ++dy) {
        for (int dx = -rad; dx <= rad; ++dx) {
            double r = hypot((double)dx, (double)dy) * pix0;
            int idx = (dy + rad) * size + (dx + rad);
            ring_mask[idx] = (r >= 3.5 && r <= 6.5) ? 1 : 0;
            if (dy >= -core_rad && dy <= core_rad && dx >= -core_rad && dx <= core_rad) {
                core_sub_mask[(dy + core_rad) * core_size + (dx + core_rad)] = (r <= 3.5) ? 1 : 0;
            }
        }
    }

    double log_1me = log(1.0 - redesc_eps);
    double log_e = log(redesc_eps);
    double var_out = redesc_sigma_out * redesc_sigma_out;
    double log_var_out = log(var_out);

    for (int ci = 0; ci < n_cands; ++ci) {
        double raw_score = cand_score[ci];
        double e0 = cand_e0[ci];
        double n0 = cand_n0[ci];
        int n_seas = cand_n_seas[ci];
        if (raw_score < min_score) {
            out_score[ci] = raw_score;
            out_ring_med[ci] = 0.0;
            out_ring_mad[ci] = 1.0;
            out_e0[ci] = e0;
            out_n0[ci] = n0;
            out_vetted[ci] = 0;
            continue;
        }

        double inv_d = 1.0 / cand_dist_au[ci];
        double ve = cand_ve[ci];
        double vn = cand_vn[ci];

        memset(sp_c, 0, (size_t)npix * sizeof(double));
        memset(sf, 0, (size_t)npix * sizeof(double));
        if (uncapped_refit) {
            memset(sp_u_core, 0, (size_t)ncore * sizeof(double));
            memset(max_p, 0, (size_t)ncore * sizeof(double));
            memset(max_pf, 0, (size_t)ncore * sizeof(double));
        }
        int n_clipped = 0;
        int n_tr = 0;

        for (int k = 0; k < n_nights; ++k) {
            int lid = layer_id[k];
            int nl = night_in_layer[k];
            int h = hs[lid], w = ws[lid];
            double pix = (double)pixs[lid];
            double cx = 0.5 * (double)w - 0.5;
            double cy = 0.5 * (double)h - 0.5;
            double ek = e0 + inv_d * (double)par_e[k] + ve * (double)dt_all[k];
            double nk = n0 + inv_d * (double)par_n[k] + vn * (double)dt_all[k];
            int ix = (int)llrint(cx - (ek - (double)orig_es[lid]) / pix);
            int iy = (int)llrint(cy + (nk - (double)orig_ns[lid]) / pix);
            if (ix < 0 || ix >= w || iy < 0 || iy >= h) continue;

            const float *p_img = psis[lid] + (size_t)nl * (size_t)h * (size_t)w;
            const float *f_img = phis[lid] + (size_t)nl * (size_t)h * (size_t)w;
            {
                float ca = p_img[(size_t)iy * (size_t)w + (size_t)ix];
                float cb = f_img[(size_t)iy * (size_t)w + (size_t)ix];
                if (is_finite_f32(ca) && is_finite_f32(cb) && cb > 0.0f) {
                    double ff = (double)cb;
                    double pu = (double)ca;
                    double lim = cap * sqrt(ff);
                    double pc = (pu < -lim) ? -lim : ((pu > lim) ? lim : pu);
                    tr_pu[n_tr] = pu;
                    tr_pc[n_tr] = pc;
                    tr_f[n_tr] = ff;
                    tr_flux[n_tr] = pu / ff;
                    tr_sid[n_tr] = season_id[k];
                    n_tr += 1;
                }
            }

            if (ix < rad || ix >= w - rad || iy < rad || iy >= h - rad) continue;
            int clipped_night = 0;

            for (int dy = 0; dy < size; ++dy) {
                size_t row_off = (size_t)(iy - rad + dy) * (size_t)w + (size_t)(ix - rad);
                int out_row = dy * size;
                int cy_sub = dy - c0;
                int in_cy = (cy_sub >= 0 && cy_sub < core_size);
                for (int dx = 0; dx < size; ++dx) {
                    float a = p_img[row_off + (size_t)dx];
                    float b = f_img[row_off + (size_t)dx];
                    int ok = is_finite_f32(a) && is_finite_f32(b) && (b > 0.0f);
                    double ff = ok ? (double)b : 0.0;
                    double pu = ok ? (double)a : 0.0;
                    double lim = cap * sqrt(ff);
                    double pc = (pu < -lim) ? -lim : ((pu > lim) ? lim : pu);
                    int oi = out_row + dx;
                    sp_c[oi] += pc;
                    sf[oi] += ff;
                    if (uncapped_refit && in_cy) {
                        int cx_sub = dx - c0;
                        if (cx_sub >= 0 && cx_sub < core_size) {
                            int ci_sub = cy_sub * core_size + cx_sub;
                            sp_u_core[ci_sub] += pu;
                            if (ok && core_sub_mask[ci_sub] && pu >= 0.99 * lim) {
                                clipped_night = 1;
                            }
                            if (pu > max_p[ci_sub]) {
                                max_p[ci_sub] = pu;
                                max_pf[ci_sub] = ff;
                            }
                        }
                    }
                }
            }
            if (clipped_night) n_clipped += 1;
        }

        double base_score = raw_score;
        if (use_redesc && n_tr >= 5) {
            qsort(tr_flux, (size_t)n_tr, sizeof(double), cmp_double);
            double f_hat = median_sorted(tr_flux, n_tr);
            if (f_hat < 0.0) f_hat = 0.0;

            double num = 0.0, den = 0.0;
            double sp_s[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
            double sf_s[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
            for (int k = 0; k < n_tr; ++k) {
                double fk = tr_f[k];
                double sfk = sqrt(fk);
                double zk = tr_pu[k] / sfk;
                double muk = f_hat * sfk;
                double var1 = 1.0 + (redesc_sigma_rot * muk) * (redesc_sigma_rot * muk);
                double log_in = log_1me - 0.5 * (log(var1) + (zk - muk) * (zk - muk) / var1);
                double log_out = log_e - 0.5 * (log_var_out + (zk * zk) / var_out);
                double diff = log_out - log_in;
                if (diff > 40.0) diff = 40.0;
                if (diff < -40.0) diff = -40.0;
                double wk = 1.0 / (1.0 + exp(diff));
                double wp = wk * tr_pc[k];
                double wf = wk * wk * fk;
                num += wp;
                den += wf;
                int sid = tr_sid[k];
                if (sid >= 0 && sid < 5) {
                    sp_s[sid] += wp;
                    sf_s[sid] += wf;
                }
            }
            if (den <= 0.0) {
                base_score = -1e9;
            } else {
                base_score = num / sqrt(den);
                if (n_seas >= 2) {
                    int best_s = -1;
                    double best_ss = -1e9;
                    for (int s = 0; s < 5; ++s) {
                        if (sf_s[s] > 0.0) {
                            double ss = sp_s[s] / sqrt(sf_s[s]);
                            if (ss > best_ss) {
                                best_ss = ss;
                                best_s = s;
                            }
                        }
                    }
                    double rem_f = (best_s >= 0) ? (den - sf_s[best_s]) : 0.0;
                    double rem_snr = (rem_f > 0.0) ? ((num - sp_s[best_s]) / sqrt(rem_f)) : -1e9;
                    if (rem_snr < 2.5) base_score = -1e9;
                }
                if (base_score > -1e8) {
                    if (n_seas == 2) base_score -= pen_2s;
                    if (dist_pen_k != 0.0 && inv_min > 0.0) {
                        double ratio = inv_d / inv_min;
                        if (ratio > 1.0) base_score -= dist_pen_k * log(ratio);
                    }
                }
            }
        }

        double ring_med = 0.0, ring_mad = 1.0;
        if ((use_bg_slack || use_mad_slack) && base_score > -1e8) {
            int n_ring = 0;
            for (int m = 0; m < npix; ++m) {
                if (ring_mask[m] && sf[m] > 0.0) {
                    vals[n_ring++] = sp_c[m] / sqrt(sf[m]);
                }
            }
            if (n_ring >= 20) {
                qsort(vals, (size_t)n_ring, sizeof(double), cmp_double);
                ring_med = median_sorted(vals, n_ring);
                for (int j = 0; j < n_ring; ++j) devs[j] = fabs(vals[j] - ring_med);
                qsort(devs, (size_t)n_ring, sizeof(double), cmp_double);
                ring_mad = 1.4826 * median_sorted(devs, n_ring);
            }
            double adj = base_score;
            double eff_bg = bg_slack_base + bg_slack_slope * ((base_score > 8.0) ? (base_score - 8.0) : 0.0);
            if (use_bg_slack && ring_med > eff_bg) adj -= (ring_med - eff_bg);
            if (use_mad_slack && ring_mad > mad_slack) adj /= (ring_mad / mad_slack);
            out_score[ci] = adj;
            out_ring_med[ci] = ring_med;
            out_ring_mad[ci] = ring_mad;
            out_vetted[ci] = 1;
        } else {
            out_score[ci] = base_score;
            out_ring_med[ci] = 0.0;
            out_ring_mad[ci] = 1.0;
            out_vetted[ci] = 0;
        }

        if (uncapped_refit && n_clipped >= 2) {
            double max_sub = -1e9;
            int best_py = 0, best_px = 0;
            for (int py = 0; py < core_size; ++py) {
                for (int px = 0; px < core_size; ++px) {
                    int m = py * core_size + px;
                    int sf_idx = (py + c0) * size + (px + c0);
                    double sf_drop1 = sf[sf_idx] - max_pf[m];
                    if (sf_drop1 < 0.0) sf_drop1 = 0.0;
                    double s = (sf_drop1 > 0.0) ? ((sp_u_core[m] - max_p[m]) / sqrt(sf_drop1)) : 0.0;
                    snr_u[m] = s;
                    if (core_sub_mask[m] && s > max_sub) {
                        max_sub = s;
                        best_py = py;
                        best_px = px;
                    }
                }
            }
            if (max_sub > raw_score + 0.5) {
                double dy = (double)(best_py - core_rad);
                double dx = (double)(best_px - core_rad);
                if (best_py >= 1 && best_py < core_size - 1 && best_px >= 1 && best_px < core_size - 1) {
                    double ws_sum = 0.0, wy_sum = 0.0, wx_sum = 0.0;
                    for (int wy = -1; wy <= 1; ++wy) {
                        for (int wx = -1; wx <= 1; ++wx) {
                            double w3 = snr_u[(best_py + wy) * core_size + (best_px + wx)];
                            if (w3 > 0.0) {
                                ws_sum += w3;
                                wy_sum += w3 * (double)wy;
                                wx_sum += w3 * (double)wx;
                            }
                        }
                    }
                    if (ws_sum > 0.0) {
                        dy += wy_sum / ws_sum;
                        dx += wx_sum / ws_sum;
                    }
                }
                double e_new = e0 - dx * pix0;
                double n_new = n0 + dy * pix0;
                if (e_new >= box_e0 - 5.0 && e_new <= box_e1 + 5.0 && n_new >= box_n0 - 5.0 && n_new <= box_n1 + 5.0) {
                    e0 = e_new;
                    n0 = n_new;
                }
            }
        }
        out_e0[ci] = e0;
        out_n0[ci] = n0;
    }

    free(ring_mask); free(core_sub_mask); free(sp_c); free(sf);
    free(sp_u_core); free(max_p); free(max_pf); free(snr_u);
    free(vals); free(devs);
    free(tr_pu); free(tr_pc); free(tr_f); free(tr_flux); free(tr_sid);
}

void mask_static_accum_layer(
    int gy0_chunk,
    int gy1_chunk,
    int n_nights,
    int h,
    int w,
    const float *psi,
    const float *phi,
    int gx0,
    int gy0,
    int gw,
    int x0,
    int y0_off,
    float z_thr,
    float z_thr_3,
    int track_var,
    int16_t *n_hi,
    int16_t *n_3,
    int16_t *n_layers_hi,
    int16_t *n_valid,
    float *sum_z2,
    float *max_z2
) {
    size_t plane = (size_t)h * (size_t)w;
    int gx_start = (x0 > gx0) ? x0 : gx0;
    int gx_end = (x0 + w < gx0 + gw) ? (x0 + w) : (gx0 + gw);
    if (gx_start >= gx_end) return;
    int col_start = gx_start - gx0;
    int col_end = gx_end - gx0;
    int lx_off = gx0 - x0;

    for (int gy = gy0_chunk; gy < gy1_chunk; ++gy) {
        int ly = (gy + gy0) - y0_off;
        if (ly < 0 || ly >= h) continue;
        size_t grow = (size_t)gy * (size_t)gw;
        size_t lrow = (size_t)ly * (size_t)w;
        for (int gc = col_start; gc < col_end; ++gc) {
            int lx = gc + lx_off;
            size_t gidx = grow + (size_t)gc;
            size_t lidx = lrow + (size_t)lx;
            int16_t hi_cnt = 0;
            int16_t hi3_cnt = 0;
            int16_t val_cnt = 0;
            float sz2 = 0.0f;
            float mz2 = track_var ? max_z2[gidx] : 0.0f;

            for (int k = 0; k < n_nights; ++k) {
                size_t idx = (size_t)k * plane + lidx;
                float p = psi[idx];
                float f = phi[idx];
                if (isfinite(p) && isfinite(f) && f > 0.0f) {
                    val_cnt += 1;
                    float z = p / sqrtf(f);
                    float az = fabsf(z);
                    if (az > z_thr) hi_cnt += 1;
                    if (az > z_thr_3) hi3_cnt += 1;
                    if (track_var) {
                        float z2 = z * z;
                        sz2 += z2;
                        if (z2 > mz2) mz2 = z2;
                    }
                }
            }
            if (val_cnt > 0) n_valid[gidx] += val_cnt;
            if (hi_cnt > 0) {
                n_hi[gidx] += hi_cnt;
                n_layers_hi[gidx] += 1;
            }
            if (hi3_cnt > 0) n_3[gidx] += hi3_cnt;
            if (track_var && val_cnt > 0) {
                sum_z2[gidx] += sz2;
                max_z2[gidx] = mz2;
            }
        }
    }
}

void mask_static_apply_layer(
    int gy0_chunk,
    int gy1_chunk,
    int n_nights,
    int h,
    int w,
    float *psi,
    float *phi,
    int gx0,
    int gy0,
    int gw,
    int x0,
    int y0_off,
    const uint8_t *hard_mask,
    const float *inv_ex
) {
    size_t plane = (size_t)h * (size_t)w;
    int gx_start = (x0 > gx0) ? x0 : gx0;
    int gx_end = (x0 + w < gx0 + gw) ? (x0 + w) : (gx0 + gw);
    if (gx_start >= gx_end) return;
    int col_start = gx_start - gx0;
    int col_end = gx_end - gx0;
    int lx_off = gx0 - x0;
    int has_scale = (inv_ex != NULL);

    for (int gy = gy0_chunk; gy < gy1_chunk; ++gy) {
        int ly = (gy + gy0) - y0_off;
        if (ly < 0 || ly >= h) continue;
        size_t grow = (size_t)gy * (size_t)gw;
        size_t lrow = (size_t)ly * (size_t)w;
        for (int gc = col_start; gc < col_end; ++gc) {
            size_t gidx = grow + (size_t)gc;
            int lx = gc + lx_off;
            size_t lidx = lrow + (size_t)lx;
            if (hard_mask[gidx]) {
                for (int k = 0; k < n_nights; ++k) {
                    size_t idx = (size_t)k * plane + lidx;
                    psi[idx] = 0.0f;
                    phi[idx] = 0.0f;
                }
            } else if (has_scale) {
                float s = inv_ex[gidx];
                if (s < 1.0f) {
                    for (int k = 0; k < n_nights; ++k) {
                        size_t idx = (size_t)k * plane + lidx;
                        psi[idx] *= s;
                        phi[idx] *= s;
                    }
                }
            }
        }
    }
}
