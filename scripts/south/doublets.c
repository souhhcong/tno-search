// Cross-season pairs of short within-season doublets (called by doublets.py).
//
// Processes one inverse-distance slice g across all its radial-speed slices w:
// 1. Build within-season doublets ONCE per g using flat 2D CSR spatial grids.
// 2. For each w, project doublets to the global survey midpoint t=0 via Lagrange f, g,
//    bin into per-season 2D spatial grids of width r_pos, and match ONLY cross-season
//    pairs (s1 < s2) where the earlier doublet owns sky.first.
// 3. Verify 5D box tolerance, cross-pair magnitude consistency, and inline 5-parameter
//    linear least-squares fit (a, b, vx, vy, g at fixed w).

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define AS 206264.80624709636
#define MU_TOT 0.00029630927493122773
#define MAX_DOUB_CAP 12000000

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
    long doublets;
    long kd_pairs;
    long lin_ok;
    int overflow;
} HLStats;

typedef struct {
    int i, j;
    int season;
    uint8_t is_first;
} Doublet;

typedef struct {
    double a0, b0, vx, vy, mag;
    int i, j;
    uint8_t is_first;
} SDoub;

typedef struct {
    double x0, y0, inv_cell;
    int nx, ny;
    int *start, *item;
} Grid2D;

static inline int clip_int(int v, int n) {
    return v < 0 ? 0 : (v >= n ? n - 1 : v);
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

static inline int mag_alike(const HLDet *a, const HLDet *b, double mag_chi) {
    double dm = a->mag - b->mag;
    return dm * dm <= mag_chi * (a->var + b->var);
}

// Gaussian elimination with partial pivoting for a 5x5 system A x = b.
static int solve5(double A[5][5], double b[5], double x[5]) {
    for (int col = 0; col < 5; col++) {
        int piv = col;
        double best = fabs(A[col][col]);
        for (int r = col + 1; r < 5; r++) {
            double v = fabs(A[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-24) return 0;
        if (piv != col) {
            for (int j = col; j < 5; j++) {
                double tmp = A[col][j]; A[col][j] = A[piv][j]; A[piv][j] = tmp;
            }
            double tb = b[col]; b[col] = b[piv]; b[piv] = tb;
        }
        double inv_d = 1.0 / A[col][col];
        for (int r = col + 1; r < 5; r++) {
            double fac = A[r][col] * inv_d;
            A[r][col] = 0.0;
            for (int j = col + 1; j < 5; j++) A[r][j] -= fac * A[col][j];
            b[r] -= fac * b[col];
        }
    }
    for (int i = 4; i >= 0; i--) {
        double s = b[i];
        for (int j = i + 1; j < 5; j++) s -= A[i][j] * x[j];
        x[i] = s / A[i][i];
    }
    return 1;
}

// Inline 5-parameter linear least-squares fit (a, b, vx, vy, g at fixed w0).
static int fit5_quad(const HLDet *dets, const int q[4], double g0, double w0,
                     double max_rms_rad, double gmin, double gmax, double state_out[6]) {
    double u = MU_TOT * g0 * g0 * g0;
    double AtA[5][5];
    double Aty[5];
    memset(AtA, 0, sizeof(AtA));
    memset(Aty, 0, sizeof(Aty));

    double f_k[4], gf_k[4], px_k[4], py_k[4], rx_k[4], ry_k[4];
    for (int k = 0; k < 4; k++) {
        const HLDet *d = &dets[q[k]];
        double f = 1.0 - 0.5 * u * d->t2 + 0.5 * u * w0 * d->t3;
        double gf = d->t - (1.0 / 6.0) * u * d->t3;
        double fw = f + w0 * gf;
        double px = -d->px;
        double py = -d->py;
        double rx = d->x * fw;
        double ry = d->y * fw;
        f_k[k] = f; gf_k[k] = gf; px_k[k] = px; py_k[k] = py; rx_k[k] = rx; ry_k[k] = ry;

        // x row: [f, 0, gf, 0, px]
        AtA[0][0] += f * f;   AtA[0][2] += f * gf;  AtA[0][4] += f * px;
        AtA[2][2] += gf * gf; AtA[2][4] += gf * px;
        AtA[4][4] += px * px;
        Aty[0] += f * rx;     Aty[2] += gf * rx;    Aty[4] += px * rx;

        // y row: [0, f, 0, gf, py]
        AtA[1][1] += f * f;   AtA[1][3] += f * gf;  AtA[1][4] += f * py;
        AtA[3][3] += gf * gf; AtA[3][4] += gf * py;
        AtA[4][4] += py * py;
        Aty[1] += f * ry;     Aty[3] += gf * ry;    Aty[4] += py * ry;
    }
    for (int i = 0; i < 5; i++) {
        AtA[i][i] += 1e-18;
        for (int j = 0; j < i; j++) AtA[i][j] = AtA[j][i];
    }

    double th[5];
    if (!solve5(AtA, Aty, th)) return 0;

    double g_fit = th[4];
    if (g_fit < gmin / 1.15 || g_fit > gmax / 0.85) return 0;
    double a = th[0], b = th[1], vx = th[2], vy = th[3];
    double v2 = (vx * vx + vy * vy + w0 * w0) / (g_fit * g_fit);
    double vesc2 = 2.0 * MU_TOT * g_fit / sqrt(1.0 + a * a + b * b);
    if (v2 > vesc2 * 1.35) return 0;

    double ss = 0.0;
    for (int k = 0; k < 4; k++) {
        double ex = f_k[k] * a + gf_k[k] * vx + px_k[k] * g_fit - rx_k[k];
        double ey = f_k[k] * b + gf_k[k] * vy + py_k[k] * g_fit - ry_k[k];
        ss += ex * ex + ey * ey;
    }
    if (sqrt(ss * 0.125) > max_rms_rad) return 0;

    state_out[0] = a; state_out[1] = b; state_out[2] = vx;
    state_out[3] = vy; state_out[4] = g_fit; state_out[5] = w0;
    return 1;
}

static inline void sort4(int r[4]) {
    if (r[0] > r[1]) { int t = r[0]; r[0] = r[1]; r[1] = t; }
    if (r[2] > r[3]) { int t = r[2]; r[2] = r[3]; r[3] = t; }
    if (r[0] > r[2]) { int t = r[0]; r[0] = r[2]; r[2] = t; }
    if (r[1] > r[3]) { int t = r[1]; r[1] = r[3]; r[3] = t; }
    if (r[1] > r[2]) { int t = r[1]; r[1] = r[2]; r[2] = t; }
}

void hl_run_g_group(
    const HLDet *dets, int n_dets,
    const int *night_start, int n_nights,
    const double *night_day, const int *night_season, int n_seasons,
    double g, double step_g, const double *w_mids, int nw,
    double dt_max, double r_pos, double r_vel, double r_mag,
    double mag_chi, double max_rms_rad, double gmin, double gmax,
    HLQuad *out, long max_out, HLStats *st
) {
    memset(st, 0, sizeof(*st));
    if (n_dets < 4 || n_nights < 4 || n_seasons < 2) return;

    double vmax = sqrt(2.0 * MU_TOT) * pow(g, 1.5);
    double u = MU_TOT * g * g * g;

    // Phase 1: w=0 parallax-removed positions & per-night 2D grids
    double *U0 = (double *)malloc((size_t)n_dets * sizeof(double));
    double *V0 = (double *)malloc((size_t)n_dets * sizeof(double));
    for (int i = 0; i < n_dets; i++) {
        double f0 = 1.0 - 0.5 * u * dets[i].t2;
        double gif = g / f0;
        U0[i] = dets[i].x + gif * dets[i].px;
        V0[i] = dets[i].y + gif * dets[i].py;
    }

    double cell_n = fmax(180.0 / AS, 0.5 * vmax * dt_max);
    Grid2D *ngrid = (Grid2D *)malloc((size_t)n_nights * sizeof(Grid2D));
    for (int ni = 0; ni < n_nights; ni++) {
        int lo = night_start[ni], hi = night_start[ni + 1];
        ngrid[ni] = build_grid(U0 + lo, V0 + lo, hi - lo, cell_n, 1024);
    }

    long dcap = 16384, ndoub = 0;
    Doublet *doubs = (Doublet *)malloc((size_t)dcap * sizeof(Doublet));

    for (int a = 0; a < n_nights; a++) {
        int a0 = night_start[a], a1 = night_start[a + 1];
        int sa = night_season[a];
        for (int b = a + 1; b < n_nights; b++) {
            if (night_season[b] != sa) break;
            double dt_n = night_day[b] - night_day[a];
            if (dt_n < 1.0) continue;
            if (dt_n > dt_max) break;
            double rad = 1.15 * vmax * (dt_n + 1.0) + (step_g * 0.0175 * dt_n) + 15.0 / AS;
            double rad2 = rad * rad;
            int b0 = night_start[b];
            const Grid2D *gb = &ngrid[b];

            for (int i = a0; i < a1; i++) {
                double ui = U0[i], vi = V0[i];
                int ylo = clip_int((int)((vi - rad - gb->y0) * gb->inv_cell), gb->ny);
                int yhi = clip_int((int)((vi + rad - gb->y0) * gb->inv_cell), gb->ny);
                int xlo = clip_int((int)((ui - rad - gb->x0) * gb->inv_cell), gb->nx);
                int xhi = clip_int((int)((ui + rad - gb->x0) * gb->inv_cell), gb->nx);
                for (int gy = ylo; gy <= yhi; gy++) {
                    int row_off = gy * gb->nx;
                    int k0 = gb->start[row_off + xlo];
                    int k1 = gb->start[row_off + xhi + 1];
                    for (int k = k0; k < k1; k++) {
                        int j = b0 + gb->item[k];
                        double du = U0[j] - ui, dv = V0[j] - vi;
                        if (du * du + dv * dv > rad2) continue;
                        if (!mag_alike(&dets[i], &dets[j], mag_chi)) continue;
                        if (ndoub >= dcap) {
                            if (dcap >= MAX_DOUB_CAP) { st->overflow = 1; break; }
                            dcap *= 2;
                            if (dcap > MAX_DOUB_CAP) dcap = MAX_DOUB_CAP;
                            doubs = (Doublet *)realloc(doubs, (size_t)dcap * sizeof(Doublet));
                        }
                        doubs[ndoub].i = i;
                        doubs[ndoub].j = j;
                        doubs[ndoub].season = sa;
                        doubs[ndoub].is_first = (uint8_t)(dets[i].first | dets[j].first);
                        ndoub++;
                    }
                    if (st->overflow) break;
                }
                if (st->overflow) break;
            }
            if (st->overflow) break;
        }
        if (st->overflow) break;
    }

    for (int ni = 0; ni < n_nights; ni++) free_grid(&ngrid[ni]);
    free(ngrid);
    free(U0);
    free(V0);

    st->doublets = ndoub;
    if (ndoub == 0) { free(doubs); return; }

    // Count distinct seasons with doublets
    int *s_cap = (int *)calloc((size_t)n_seasons, sizeof(int));
    for (long d = 0; d < ndoub; d++) s_cap[doubs[d].season]++;
    int active_s = 0;
    for (int s = 0; s < n_seasons; s++) if (s_cap[s] > 0) active_s++;
    if (active_s < 2) { free(s_cap); free(doubs); return; }

    // Phase 2: reuse doublets across all w slices
    double *Uw = (double *)malloc((size_t)n_dets * sizeof(double));
    double *Vw = (double *)malloc((size_t)n_dets * sizeof(double));
    double *tw = (double *)malloc((size_t)n_dets * sizeof(double));
    double v_lim2 = (1.18 * vmax + 0.45 / AS) * (1.18 * vmax + 0.45 / AS);

    SDoub **s_arr = (SDoub **)calloc((size_t)n_seasons, sizeof(SDoub *));
    double **s_ax = (double **)calloc((size_t)n_seasons, sizeof(double *));
    double **s_ay = (double **)calloc((size_t)n_seasons, sizeof(double *));
    int *s_cnt = (int *)calloc((size_t)n_seasons, sizeof(int));
    Grid2D *s_grid = (Grid2D *)calloc((size_t)n_seasons, sizeof(Grid2D));

    for (int s = 0; s < n_seasons; s++) {
        if (s_cap[s] > 0) {
            s_arr[s] = (SDoub *)malloc((size_t)s_cap[s] * sizeof(SDoub));
            s_ax[s] = (double *)malloc((size_t)s_cap[s] * sizeof(double));
            s_ay[s] = (double *)malloc((size_t)s_cap[s] * sizeof(double));
        }
    }

    long emitted = 0;
    for (int wi = 0; wi < nw; wi++) {
        double w = w_mids[wi];
        for (int i = 0; i < n_dets; i++) {
            const HLDet *d = &dets[i];
            double f = 1.0 - 0.5 * u * d->t2 + 0.5 * u * w * d->t3;
            double gf = d->t - (1.0 / 6.0) * u * d->t3;
            double inv_f = 1.0 / f;
            double sc = (f + w * gf) * inv_f;
            double gif = g * inv_f;
            Uw[i] = d->x * sc + gif * d->px;
            Vw[i] = d->y * sc + gif * d->py;
            tw[i] = gf * inv_f;
        }

        memset(s_cnt, 0, (size_t)n_seasons * sizeof(int));
        for (long d = 0; d < ndoub; d++) {
            int i = doubs[d].i, j = doubs[d].j;
            double dtau = tw[j] - tw[i];
            if (fabs(dtau) < 1e-6) continue;
            double vx = (Uw[j] - Uw[i]) / dtau;
            double vy = (Vw[j] - Vw[i]) / dtau;
            if (vx * vx + vy * vy > v_lim2) continue;
            int s = doubs[d].season;
            int idx = s_cnt[s]++;
            double a0 = Uw[i] - vx * tw[i];
            double b0 = Vw[i] - vy * tw[i];
            s_ax[s][idx] = a0;
            s_ay[s][idx] = b0;
            s_arr[s][idx] = (SDoub){a0, b0, vx, vy, 0.5 * (dets[i].mag + dets[j].mag), i, j, doubs[d].is_first};
        }

        for (int s = 0; s < n_seasons; s++) {
            if (s_cnt[s] > 0) s_grid[s] = build_grid(s_ax[s], s_ay[s], s_cnt[s], r_pos, 2048);
        }

        for (int s1 = 0; s1 < n_seasons; s1++) {
            if (s_cnt[s1] == 0) continue;
            const SDoub *d1_arr = s_arr[s1];
            int n1 = s_cnt[s1];
            for (int s2 = s1 + 1; s2 < n_seasons; s2++) {
                if (s_cnt[s2] == 0) continue;
                const SDoub *d2_arr = s_arr[s2];
                const Grid2D *g2 = &s_grid[s2];

                for (int p = 0; p < n1; p++) {
                    if (!d1_arr[p].is_first) continue;
                    double ap = d1_arr[p].a0, bp = d1_arr[p].b0;
                    double vxp = d1_arr[p].vx, vyp = d1_arr[p].vy, mp = d1_arr[p].mag;
                    int ylo = clip_int((int)((bp - r_pos - g2->y0) * g2->inv_cell), g2->ny);
                    int yhi = clip_int((int)((bp + r_pos - g2->y0) * g2->inv_cell), g2->ny);
                    int xlo = clip_int((int)((ap - r_pos - g2->x0) * g2->inv_cell), g2->nx);
                    int xhi = clip_int((int)((ap + r_pos - g2->x0) * g2->inv_cell), g2->nx);

                    for (int gy = ylo; gy <= yhi; gy++) {
                        int row_off = gy * g2->nx;
                        int k0 = g2->start[row_off + xlo];
                        int k1 = g2->start[row_off + xhi + 1];
                        for (int k = k0; k < k1; k++) {
                            const SDoub *d2 = &d2_arr[g2->item[k]];
                            if (fabs(d2->a0 - ap) > r_pos || fabs(d2->b0 - bp) > r_pos) continue;
                            if (fabs(d2->vx - vxp) > r_vel || fabs(d2->vy - vyp) > r_vel) continue;
                            if (fabs(d2->mag - mp) > r_mag) continue;
                            st->kd_pairs++;
                            int q0 = d1_arr[p].i, q1 = d1_arr[p].j;
                            int q2 = d2->i, q3 = d2->j;
                            if (!mag_alike(&dets[q0], &dets[q2], mag_chi)) continue;
                            if (!mag_alike(&dets[q0], &dets[q3], mag_chi)) continue;
                            if (!mag_alike(&dets[q1], &dets[q2], mag_chi)) continue;
                            if (!mag_alike(&dets[q1], &dets[q3], mag_chi)) continue;
                            int q[4] = {q0, q1, q2, q3};
                            double state[6];
                            if (fit5_quad(dets, q, g, w, max_rms_rad, gmin, gmax, state)) {
                                sort4(q);
                                if (emitted < max_out) {
                                    for (int c = 0; c < 4; c++) out[emitted].rows[c] = q[c];
                                    for (int c = 0; c < 6; c++) out[emitted].state[c] = state[c];
                                    emitted++;
                                } else {
                                    st->overflow = 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        for (int s = 0; s < n_seasons; s++) {
            if (s_cnt[s] > 0) free_grid(&s_grid[s]);
        }
    }

    st->lin_ok = emitted;
    for (int s = 0; s < n_seasons; s++) {
        free(s_arr[s]); free(s_ax[s]); free(s_ay[s]);
    }
    free(s_arr); free(s_ax); free(s_ay); free(s_cnt); free(s_grid); free(s_cap);
    free(Uw); free(Vw); free(tw);
    free(doubs);
}
