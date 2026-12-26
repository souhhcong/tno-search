// Pair doublets across seasons, materializing only the later season's velocity grid.
// The float filters have generous padding. Recompute hits in double before applying the cuts.
// Count even unwritten quads so Python can retry with the required capacity.
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define AS 206264.80624709636
#define MU_TOT 0.00029630927493122773
#define DENSE 48
#define MAX_SUB 32

typedef struct {
    double x, y, t, t2, t3, px, py, mag, var;
    int night, season;
    uint8_t first;
} HLDet;

typedef struct {
    int rows[4];
    double state[6];
} HLQuad;

// Same 64-bit row keys as first_of_each. Keep the first state in g-group
// order without concatenating or sorting all rows and six-element states.
int hl_first(int groups, const HLQuad *const *data, const size_t *sizes,
             const uint64_t *weights, uint8_t *keep) {
    size_t n = 0, capacity = 16;
    for (int b = 0; b < groups; b++) n += sizes[b];
    while (capacity - capacity / 4 < n) {
        if (capacity > SIZE_MAX / 2) return 0;
        capacity *= 2;
    }
    uint64_t *table = calloc(capacity, sizeof(*table));
    if (!table) return 0;
    int zero_seen = 0;
    for (int b = 0; b < groups; b++) {
        for (size_t i = 0; i < sizes[b]; i++) {
            uint64_t key = 0;
            for (int j = 0; j < 4; j++) {
                uint64_t v = data[b][i].rows[j] * weights[j];
                key += (v ^ (v >> 29)) * weights[3 - j];
            }
            if (!key) {
                *keep++ = !zero_seen;
                zero_seen = 1;
                continue;
            }
            size_t slot = key & (capacity - 1);
            while (table[slot] && table[slot] != key) slot = (slot + 1) & (capacity - 1);
            *keep++ = !table[slot];
            table[slot] = key;
        }
    }
    free(table);
    return 1;
}

typedef struct {
    uint64_t *table;
    size_t capacity;
    size_t count;
    uint64_t weights[4];
    int zero_seen;
} HLSeen;

HLSeen *hl_seen_new(const uint64_t *weights, size_t initial_cap) {
    HLSeen *s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    size_t cap = 16;
    while (cap < initial_cap) {
        if (cap > SIZE_MAX / 2) {
            free(s);
            return NULL;
        }
        cap *= 2;
    }
    s->table = calloc(cap, sizeof(*s->table));
    if (!s->table) {
        free(s);
        return NULL;
    }
    s->capacity = cap;
    for (int j = 0; j < 4; j++) s->weights[j] = weights[j];
    return s;
}

void hl_seen_free(HLSeen *s) {
    if (!s) return;
    free(s->table);
    free(s);
}

static int hl_seen_grow(HLSeen *s) {
    if (s->capacity > SIZE_MAX / 2) return 0;
    size_t new_cap = s->capacity * 2;
    uint64_t *nt = calloc(new_cap, sizeof(*nt));
    if (!nt) return 0;
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < s->capacity; i++) {
        uint64_t k = s->table[i];
        if (!k) continue;
        size_t slot = k & mask;
        while (nt[slot]) slot = (slot + 1) & mask;
        nt[slot] = k;
    }
    free(s->table);
    s->table = nt;
    s->capacity = new_cap;
    return 1;
}

int hl_seen_filter(HLSeen *s, const HLQuad *data, size_t n, uint8_t *keep) {
    for (size_t i = 0; i < n; i++) {
        uint64_t key = 0;
        for (int j = 0; j < 4; j++) {
            uint64_t v = (uint64_t)data[i].rows[j] * s->weights[j];
            key += (v ^ (v >> 29)) * s->weights[3 - j];
        }
        if (!key) {
            keep[i] = !s->zero_seen;
            s->zero_seen = 1;
            continue;
        }
        size_t mask = s->capacity - 1;
        size_t slot = key & mask;
        while (s->table[slot] && s->table[slot] != key) slot = (slot + 1) & mask;
        if (s->table[slot]) {
            keep[i] = 0;
            continue;
        }
        if (s->count >= s->capacity - s->capacity / 4) {
            if (!hl_seen_grow(s)) return 0;
            mask = s->capacity - 1;
            slot = key & mask;
            while (s->table[slot] && s->table[slot] != key) slot = (slot + 1) & mask;
        }
        s->table[slot] = key;
        s->count++;
        keep[i] = 1;
    }
    return 1;
}

typedef struct {
    long doublets;
    long kd_pairs;
    long lin_ok;
    int overflow;
} HLStats;

typedef struct {
    int i, j;
} RawDoub;

typedef struct {
    float a0, b0, vx, vy, mag;
    int i, j;
} SDoubF;

typedef struct {
    double x0, y0, inv_cell;
    int nx, ny;
    int *start, *item;
} Grid2D;

typedef struct {
    int *where;
    int *start;
    double scale;
    int sub_n;
} VelGrid;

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
    if (!g.start || !g.item || !cid) {
        free(cid);
        free(g.start);
        free(g.item);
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

static inline int vbin(double v, double scale, int sub_n) {
    return clip_int((int)(v * scale + 0.5 * sub_n), sub_n);
}

static VelGrid build_vgrid_inplace(const Grid2D *g, SDoubF *arr, double v_lim, double r_vel) {
    int sub_n = (int)ceil(2.0 * v_lim / fmax(1.5 * r_vel, 1e-12));
    if (sub_n < 8) sub_n = 8;
    if (sub_n > MAX_SUB) sub_n = MAX_SUB;
    double scale = (0.5 * sub_n) / (v_lim * 1.0001);

    int cells = g->nx * g->ny;
    int *where = (int *)calloc((size_t)cells, sizeof(int));
    if (!where) return (VelGrid){0};
    int dense = 0, cap = 0;
    int stride = sub_n * sub_n + 1;
    for (int c = 0; c < cells; c++) {
        int count = g->start[c + 1] - g->start[c];
        if (count >= DENSE) {
            if (dense >= INT_MAX / stride) {
                free(where);
                return (VelGrid){0};
            }
            if (count > cap) cap = count;
            where[c] = 1 + stride * dense++;
        }
    }
    if (dense == 0) {
        return (VelGrid){where, NULL, scale, sub_n};
    }

    int *start = (int *)calloc((size_t)dense * (size_t)stride + 1, sizeof(int));
    SDoubF *tmp = (SDoubF *)malloc((size_t)cap * sizeof(SDoubF));
    if (!start || !tmp) {
        free(tmp); free(start); free(where);
        return (VelGrid){0};
    }
    int next[MAX_SUB * MAX_SUB];
    int n_bins = sub_n * sub_n;

    for (int c = 0; c < cells; c++) {
        if (!where[c]) continue;
        int lo = g->start[c], hi = g->start[c + 1];
        int cnt = hi - lo;
        int *addr = start + where[c];
        for (int j = lo; j < hi; j++) {
            int bx = vbin((double)arr[j].vx, scale, sub_n);
            int by = vbin((double)arr[j].vy, scale, sub_n);
            addr[1 + by * sub_n + bx]++;
        }
        addr[0] = lo;
        for (int b = 0; b < n_bins; b++) {
            next[b] = addr[b];
            addr[b + 1] += addr[b];
        }
        for (int j = lo; j < hi; j++) {
            int bx = vbin((double)arr[j].vx, scale, sub_n);
            int by = vbin((double)arr[j].vy, scale, sub_n);
            int b = by * sub_n + bx;
            tmp[next[b]++ - lo] = arr[j];
        }
        memcpy(arr + lo, tmp, (size_t)cnt * sizeof(SDoubF));
    }
    free(tmp);
    return (VelGrid){where, start, scale, sub_n};
}

static inline int mag_alike(const HLDet *a, const HLDet *b, double mag_chi) {
    double dm = a->mag - b->mag;
    return dm * dm <= mag_chi * (a->var + b->var);
}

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

        AtA[0][0] += f * f;   AtA[0][2] += f * gf;  AtA[0][4] += f * px;
        AtA[2][2] += gf * gf; AtA[2][4] += gf * px;
        AtA[4][4] += px * px;
        Aty[0] += f * rx;     Aty[2] += gf * rx;    Aty[4] += px * rx;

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
    double dt_max, double previous_max, double r_pos, double r_vel, double r_mag,
    double mag_chi, double max_rms_rad, double gmin, double gmax,
    HLQuad *out, long max_out, HLStats *st
) {
    memset(st, 0, sizeof(*st));
    if (n_dets < 4 || n_nights < 4 || n_seasons < 2) return;

    double vmax = sqrt(2.0 * MU_TOT) * pow(g, 1.5);
    double u = MU_TOT * g * g * g;

    // Per-season compact RawDoub arrays (no MAX_DOUB_CAP)
    RawDoub **s_doubs = (RawDoub **)calloc((size_t)n_seasons, sizeof(RawDoub *));
    long *s_len = (long *)calloc((size_t)n_seasons, sizeof(long));
    long *s_cap = (long *)calloc((size_t)n_seasons, sizeof(long));
    int has_new[n_seasons], owned[n_seasons];
    memset(owned, 0, sizeof(owned));
    memset(has_new, 0, sizeof(has_new));
    long ndoub = 0;

    // Phase 1: w=0 parallax-removed positions & per-night 2D grids
    double *U0 = (double *)malloc((size_t)n_dets * sizeof(double));
    double *V0 = (double *)malloc((size_t)n_dets * sizeof(double));
    Grid2D *ngrid = calloc((size_t)n_nights, sizeof(Grid2D));
    if (!s_doubs || !s_len || !s_cap || !U0 || !V0 || !ngrid) {
        st->overflow = 2;
        goto cleanup_phase1;
    }
    for (int i = 0; i < n_dets; i++) {
        double f0 = 1.0 - 0.5 * u * dets[i].t2;
        double gif = g / f0;
        U0[i] = dets[i].x + gif * dets[i].px;
        V0[i] = dets[i].y + gif * dets[i].py;
    }

    double cell_n = fmax(180.0 / AS, 0.5 * vmax * dt_max);
    for (int ni = 0; ni < n_nights; ni++) {
        int lo = night_start[ni], hi = night_start[ni + 1];
        ngrid[ni] = build_grid(U0 + lo, V0 + lo, hi - lo, cell_n, 1024);
        if (!ngrid[ni].start || !ngrid[ni].item) {
            st->overflow = 2;
            goto cleanup_phase1;
        }
    }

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
                // Clamping a rectangle outside the grid otherwise scans its edge.
                if (ui + rad < gb->x0 - 1e-12 || vi + rad < gb->y0 - 1e-12 ||
                    (ui - rad - gb->x0 - 1e-12) * gb->inv_cell >= gb->nx ||
                    (vi - rad - gb->y0 - 1e-12) * gb->inv_cell >= gb->ny) continue;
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
                        if (s_len[sa] >= s_cap[sa]) {
                            long ncap = s_cap[sa] ? s_cap[sa] * 2 : 4096;
                            RawDoub *tmp = (RawDoub *)realloc(s_doubs[sa], (size_t)ncap * sizeof(RawDoub));
                            if (!tmp) { st->overflow = 2; goto cleanup_phase1; }
                            s_doubs[sa] = tmp;
                            s_cap[sa] = ncap;
                        }
                        s_doubs[sa][s_len[sa]++] = (RawDoub){i, j};
                        if (dt_n > previous_max) has_new[sa] = 1;
                        if (dets[i].first | dets[j].first) owned[sa] |= dt_n > previous_max ? 2 : 1;
                        ndoub++;
                    }
                }
            }
        }
    }

cleanup_phase1:
    if (ngrid) for (int ni = 0; ni < n_nights; ni++) free_grid(&ngrid[ni]);
    free(ngrid);
    free(U0);
    free(V0);

    st->doublets = ndoub;
    if (st->overflow) goto cleanup_seasons;
    int active_s = 0;
    for (int s = 0; s < n_seasons; s++) if (s_len[s] > 0) active_s++;
    if (active_s < 2) goto cleanup_seasons;

    // Phase 2: s2-outer, s1-streaming across all w slices
    double *Uw = (double *)malloc((size_t)n_dets * sizeof(double));
    double *Vw = (double *)malloc((size_t)n_dets * sizeof(double));
    double *tw = (double *)malloc((size_t)n_dets * sizeof(double));
    if (!Uw || !Vw || !tw) {
        st->overflow = 2;
        goto cleanup_phase2;
    }
    double v_lim = 1.18 * vmax + 0.45 / AS;
    double v_lim2 = v_lim * v_lim;

    float r_pos_f = (float)(r_pos * (1.0 + 1e-5) + 1e-6);
    float r_vel_f = (float)(r_vel * (1.0 + 1e-5) + 1e-8);
    float r_mag_f = (float)(r_mag + 1e-4);
    double r_vel_pad = r_vel + v_lim * 1e-7 + 1e-12;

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

        // Skip a whole grid when no earlier, owned pair can contribute a new quad.
        int earlier = 0;
        for (int s2 = 1; s2 < n_seasons; s2++) {
            earlier |= owned[s2 - 1];
            long n2_raw = s_len[s2];
            if (!n2_raw || !earlier || (!(earlier & 2) && !has_new[s2])) continue;

            if (n2_raw > INT_MAX) {
                st->overflow = 2;
                goto cleanup_phase2;
            }
            const RawDoub *raw2 = s_doubs[s2];
            SDoubF *s2_tmp = (SDoubF *)malloc((size_t)n2_raw * sizeof(SDoubF));
            double *ax2 = (double *)malloc((size_t)n2_raw * sizeof(double));
            double *ay2 = (double *)malloc((size_t)n2_raw * sizeof(double));
            if (!s2_tmp || !ax2 || !ay2) {
                free(s2_tmp); free(ax2); free(ay2);
                st->overflow = 2;
                goto cleanup_phase2;
            }
            int n2 = 0;
            for (long d = 0; d < n2_raw; d++) {
                int i = raw2[d].i, j = raw2[d].j;
                double dtau = tw[j] - tw[i];
                if (fabs(dtau) < 1e-6) continue;
                double vx = (Uw[j] - Uw[i]) / dtau;
                double vy = (Vw[j] - Vw[i]) / dtau;
                if (vx * vx + vy * vy > v_lim2) continue;
                double a0 = Uw[i] - vx * tw[i];
                double b0 = Vw[i] - vy * tw[i];
                ax2[n2] = a0;
                ay2[n2] = b0;
                s2_tmp[n2] = (SDoubF){
                    (float)a0, (float)b0, (float)vx, (float)vy,
                    (float)(0.5 * (dets[i].mag + dets[j].mag)), i, j
                };
                n2++;
            }
            if (n2 == 0) {
                free(s2_tmp); free(ax2); free(ay2);
                continue;
            }

            Grid2D g2 = build_grid(ax2, ay2, n2, r_pos, 2048);
            free(ax2);
            free(ay2);

            SDoubF *s2_arr = (SDoubF *)malloc((size_t)n2 * sizeof(SDoubF));
            if (!g2.start || !g2.item || !s2_arr) {
                free_grid(&g2);
                free(s2_tmp); free(s2_arr);
                st->overflow = 2;
                goto cleanup_phase2;
            }
            for (int k = 0; k < n2; k++) {
                s2_arr[k] = s2_tmp[g2.item[k]];
            }
            free(s2_tmp);
            free(g2.item);
            g2.item = NULL;

            VelGrid vg = build_vgrid_inplace(&g2, s2_arr, v_lim, r_vel);
            if (!vg.where) {
                free_grid(&g2);
                free(s2_arr);
                st->overflow = 2;
                goto cleanup_phase2;
            }
            int sub_n = vg.sub_n;

            for (int s1 = 0; s1 < s2; s1++) {
                long n1_raw = s_len[s1];
                if (!owned[s1] || (!(owned[s1] & 2) && !has_new[s2])) continue;
                const RawDoub *raw1 = s_doubs[s1];

                for (long d = 0; d < n1_raw; d++) {
                    int q0 = raw1[d].i, q1 = raw1[d].j;
                    if (!(dets[q0].first | dets[q1].first)) continue;
                    int old = night_day[dets[q1].night] - night_day[dets[q0].night] <= previous_max;
                    if (old && !has_new[s2]) continue;
                    double dtau1 = tw[q1] - tw[q0];
                    if (fabs(dtau1) < 1e-6) continue;
                    double vxp = (Uw[q1] - Uw[q0]) / dtau1;
                    double vyp = (Vw[q1] - Vw[q0]) / dtau1;
                    if (vxp * vxp + vyp * vyp > v_lim2) continue;
                    double ap = Uw[q0] - vxp * tw[q0];
                    double bp = Vw[q0] - vyp * tw[q0];
                    if (ap + r_pos < g2.x0 - 1e-12 || bp + r_pos < g2.y0 - 1e-12 ||
                        (ap - r_pos - g2.x0 - 1e-12) * g2.inv_cell >= g2.nx ||
                        (bp - r_pos - g2.y0 - 1e-12) * g2.inv_cell >= g2.ny) continue;
                    double mp = 0.5 * (dets[q0].mag + dets[q1].mag);

                    float ap_f = (float)ap, bp_f = (float)bp;
                    float vxp_f = (float)vxp, vyp_f = (float)vyp;
                    float mp_f = (float)mp;

                    int ylo = clip_int((int)((bp - r_pos - g2.y0) * g2.inv_cell), g2.ny);
                    int yhi = clip_int((int)((bp + r_pos - g2.y0) * g2.inv_cell), g2.ny);
                    int xlo = clip_int((int)((ap - r_pos - g2.x0) * g2.inv_cell), g2.nx);
                    int xhi = clip_int((int)((ap + r_pos - g2.x0) * g2.inv_cell), g2.nx);

                    int xl = vbin(vxp - r_vel_pad, vg.scale, sub_n);
                    int xh = vbin(vxp + r_vel_pad, vg.scale, sub_n);
                    int yl = vbin(vyp - r_vel_pad, vg.scale, sub_n);
                    int yh = vbin(vyp + r_vel_pad, vg.scale, sub_n);

                    for (int gy = ylo; gy <= yhi; gy++) {
                        int row_off = gy * g2.nx;
                        for (int gx = xlo; gx <= xhi; gx++) {
                            int cell = row_off + gx;
                            int adr = vg.where[cell];
                            int y_end = adr ? yh : yl;
                            for (int yy = yl; yy <= y_end; yy++) {
                                int k0 = adr ? vg.start[adr + yy * sub_n + xl] : g2.start[cell];
                                int k1 = adr ? vg.start[adr + yy * sub_n + xh + 1] : g2.start[cell + 1];
                                for (int k = k0; k < k1; k++) {
                                    const SDoubF *d2 = &s2_arr[k];
                                    if (fabsf(d2->a0 - ap_f) > r_pos_f || fabsf(d2->b0 - bp_f) > r_pos_f) continue;
                                    if (fabsf(d2->vx - vxp_f) > r_vel_f || fabsf(d2->vy - vyp_f) > r_vel_f) continue;
                                    if (fabsf(d2->mag - mp_f) > r_mag_f) continue;

                                    // Exact double recomputation and check
                                    int q2 = d2->i, q3 = d2->j;
                                    if (old && night_day[dets[q3].night] - night_day[dets[q2].night] <= previous_max) continue;
                                    double dtau2 = tw[q3] - tw[q2];
                                    double vx2 = (Uw[q3] - Uw[q2]) / dtau2;
                                    double vy2 = (Vw[q3] - Vw[q2]) / dtau2;
                                    double a2 = Uw[q2] - vx2 * tw[q2];
                                    double b2 = Vw[q2] - vy2 * tw[q2];
                                    double m2 = 0.5 * (dets[q2].mag + dets[q3].mag);
                                    if (fabs(a2 - ap) > r_pos || fabs(b2 - bp) > r_pos) continue;
                                    if (fabs(vx2 - vxp) > r_vel || fabs(vy2 - vyp) > r_vel) continue;
                                    if (fabs(m2 - mp) > r_mag) continue;

                                    st->kd_pairs++;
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
                                        } else {
                                            st->overflow = 1;
                                        }
                                        emitted++;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            free(vg.where);
            free(vg.start);
            free(g2.start);
            free(s2_arr);
        }
    }

    st->lin_ok = emitted;
cleanup_phase2:
    free(Uw); free(Vw); free(tw);
cleanup_seasons:
    if (s_doubs) for (int s = 0; s < n_seasons; s++) free(s_doubs[s]);
    free(s_doubs); free(s_len); free(s_cap);
}
