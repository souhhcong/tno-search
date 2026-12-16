// v18: refine each linked path in six numbers, the sixth being the speed toward or away from us, and vet it.
// Path on night k, arcsec:  (x0 + vx dt - Ex q) / (1 + w dt - Eu / d),  q = arcsec of parallax per AU = ARC / d.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define ARC 206264.80624709636
#define MAX_N 64

static inline int good(float a, float b) {
    uint32_t u, v;
    memcpy(&u, &a, 4);
    memcpy(&v, &b, 4);
    return (u & 0x7f800000u) != 0x7f800000u && (v & 0x7f800000u) != 0x7f800000u && b > 0.0f;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_sorted(const double *a, int n) {
    if (n <= 0) return 0.0;
    return (n & 1) ? a[n >> 1] : 0.5 * (a[(n >> 1) - 1] + a[n >> 1]);
}

typedef struct {
    int n;
    const double *dt, *ee, *en, *eu;
    const int *season, *layer, *night;
    const float **psi, **phi;
    const int *h, *w;
    const double *oe, *on, *pix;
    double cap, inv_min, inv_max, escape, box_e0, box_e1, box_n0, box_n1, pen_2s, dist_pen_k;
    int min_nights_2s;
} Ctx;

static inline void at(const Ctx *c, const double *p, double w, int k, double *e, double *n) {
    double den = 1.0 + w * c->dt[k] - c->eu[k] * p[2];
    *e = (p[0] + p[3] * c->dt[k] - c->ee[k] * p[2] * ARC) / den;
    *n = (p[1] + p[4] * c->dt[k] - c->en[k] * p[2] * ARC) / den;
}

static inline void pixel(const Ctx *c, int k, double e, double n, int *ix, int *iy) {
    int l = c->layer[k];
    *ix = (int)lrint(0.5 * c->w[l] - 0.5 - (e - c->oe[l]) / c->pix[l]);
    *iy = (int)lrint(0.5 * c->h[l] - 0.5 + (n - c->on[l]) / c->pix[l]);
}

static int allowed(const Ctx *c, const double *p, double w) {
    if (p[2] < c->inv_min || p[2] > c->inv_max) return 0;
    if (p[0] < c->box_e0 - 5 || p[0] > c->box_e1 + 5 || p[1] < c->box_n0 - 5 || p[1] > c->box_n1 + 5) return 0;
    double v = 1.03 * c->escape * p[2] * sqrt(p[2]);
    return p[3] * p[3] + p[4] * p[4] + w * w * ARC * ARC <= v * v;
}

static double score(const Ctx *c, const double *p, double w, int *n_val, int *n_seas, double *rest) {
    double sp[5] = {0}, sf[5] = {0}, P = 0, F = 0;
    int nv = 0, other = 0;
    for (int k = 0; k < c->n; ++k) {
        double e, n;
        int ix, iy, l = c->layer[k];
        at(c, p, w, k, &e, &n);
        pixel(c, k, e, n, &ix, &iy);
        if (ix < 0 || iy < 0 || ix >= c->w[l] || iy >= c->h[l]) continue;
        size_t o = ((size_t)c->night[k] * c->h[l] + iy) * c->w[l] + ix;
        float a = c->psi[l][o], b = c->phi[l][o];
        if (!good(a, b)) continue;
        double lim = c->cap * sqrt(b), v = a < -lim ? -lim : (a > lim ? lim : a);
        sp[c->season[k]] += v;
        sf[c->season[k]] += b;
        P += v;
        F += b;
        nv += 1;
        other += l != 0;
    }
    int ns = 0, best = -1;
    double top = -1e9;
    for (int s = 0; s < 5; ++s)
        if (sf[s] > 0) {
            ns += 1;
            double z = sp[s] / sqrt(sf[s]);
            if (z > top) { top = z; best = s; }
        }
    if (n_val) { *n_val = nv; *n_seas = ns; *rest = -1e9; }
    if (!((ns >= 3 && nv >= 12) || (ns == 2 && nv >= c->min_nights_2s && other >= 2))) return -1e9;
    double rf = F - sf[best];
    if (rf <= 0) return -1e9;
    double r = (P - sp[best]) / sqrt(rf);
    if (n_val) *rest = r;
    if (r < 2.5) return -1e9;
    return P / sqrt(F) - (ns == 2 ? c->pen_2s : 0.0) - c->dist_pen_k * log(fmax(p[2] / c->inv_min, 1.0));
}

// Climb along five independent directions, each scaled to move the path by 1 arcsec rms.
static double climb(const Ctx *c, const double *dirs, double *p, double w) {
    double best = allowed(c, p, w) ? score(c, p, w, 0, 0, 0) : -1e9;
    static const double steps[3] = {0.7, 0.35, 0.2};
    for (int s = 0; s < 3; ++s)
        for (int round = 0; round < 4; ++round) {
            int moved = 0;
            for (int j = 0; j < 5; ++j)
                for (int sign = -1; sign <= 1; sign += 2) {
                    double q[5];
                    for (int i = 0; i < 5; ++i) q[i] = p[i] + sign * steps[s] * dirs[j * 5 + i];
                    if (!allowed(c, q, w)) continue;
                    double v = score(c, q, w, 0, 0, 0);
                    if (v > best + 1e-9) {
                        best = v;
                        memcpy(p, q, sizeof q);
                        moved = 1;
                    }
                }
            if (!moved) break;
        }
    return best;
}

// Same background test as v17's refine_and_vet_v17, along the new path.
static double vet(const Ctx *c, const double *p, double w, double raw, double bg_base, double bg_slope, double mad_slack,
                  double *med_out, double *mad_out) {
    double pix = c->pix[0];
    int rad = (int)llround(7.0 / pix), size = 2 * rad + 1, npix = size * size, m = 0;
    double *sp = calloc((size_t)npix * 4, sizeof(double)), *sf = sp + npix, *v = sf + npix, *d = v + npix;
    for (int k = 0; k < c->n; ++k) {
        double e, n;
        int ix, iy, l = c->layer[k];
        at(c, p, w, k, &e, &n);
        pixel(c, k, e, n, &ix, &iy);
        if (ix < rad || iy < rad || ix >= c->w[l] - rad || iy >= c->h[l] - rad) continue;
        size_t plane = (size_t)c->night[k] * c->h[l] * c->w[l];
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x) {
                size_t o = plane + (size_t)(iy - rad + y) * c->w[l] + (ix - rad + x);
                float a = c->psi[l][o], b = c->phi[l][o];
                if (!good(a, b)) continue;
                double lim = c->cap * sqrt(b);
                sp[y * size + x] += a < -lim ? -lim : (a > lim ? lim : a);
                sf[y * size + x] += b;
            }
    }
    for (int y = -rad; y <= rad; ++y)
        for (int x = -rad; x <= rad; ++x) {
            double r = hypot(x, y) * pix;
            int i = (y + rad) * size + x + rad;
            if (r >= 3.5 && r <= 6.5 && sf[i] > 0) v[m++] = sp[i] / sqrt(sf[i]);
        }
    double med = 0, mad = 1;
    if (m >= 20) {
        qsort(v, m, sizeof(double), cmp_double);
        med = median_sorted(v, m);
        for (int i = 0; i < m; ++i) d[i] = fabs(v[i] - med);
        qsort(d, m, sizeof(double), cmp_double);
        mad = 1.4826 * median_sorted(d, m);
    }
    free(sp);
    double slack = bg_base + bg_slope * fmax(raw - 8.0, 0.0);
    if (med > slack) raw -= med - slack;
    if (mad > mad_slack) raw /= mad / mad_slack;
    *med_out = med;
    *mad_out = mad;
    return raw;
}

// cand: n x 6 (x0, y0, 1/d, vx, vy, w). dirs: 5 x 5. back: 5 x 2n, the least-squares inverse of the linear path.
// reach: steps of w tried on each side of the linked one. out: n x 10 (raw, vetted, x0, y0, 1/d, vx, vy, w, median, mad). counts: n x 2.
void refit_v18(int n_cand, const double *cand, int n, const double *dt, const double *ee, const double *en, const double *eu,
               const int *season, const int *layer, const int *night, const float **psi, const float **phi, const int *h,
               const int *w_px, const double *oe, const double *on, const double *pix, const double *lim, int min_nights_2s,
               const double *dirs, const double *back, const double *design, double w_step, int reach, double vet_from,
               double bg_base, double bg_slope, double mad_slack, double *out, int *counts) {
    Ctx c = {n, dt, ee, en, eu, season, layer, night, psi, phi, h, w_px, oe, on, pix,
             lim[0], lim[1], lim[2], lim[3], lim[4], lim[5], lim[6], lim[7], lim[8], lim[9], min_nights_2s};
    for (int i = 0; i < n_cand; ++i) {
        double p0[5], best_p[5], w0 = cand[6 * i + 5], best_w = w0;
        memcpy(p0, cand + 6 * i, sizeof p0);
        double best = climb(&c, dirs, p0, w0);
        memcpy(best_p, p0, sizeof p0);
        // What line-of-sight speed does to this path, and the part the other five numbers cannot absorb.
        double g[2 * MAX_N], fix[5] = {0}, left = 0;
        for (int k = 0; k < n; ++k) {
            double e, d;
            at(&c, p0, w0, k, &e, &d);
            g[k] = -dt[k] * e;
            g[n + k] = -dt[k] * d;
        }
        for (int j = 0; j < 5; ++j)
            for (int k = 0; k < 2 * n; ++k) fix[j] -= back[j * 2 * n + k] * g[k];
        for (int k = 0; k < 2 * n; ++k) {
            double r = g[k];
            for (int j = 0; j < 5; ++j) r += design[k * 5 + j] * fix[j];
            left += r * r;
        }
        left = sqrt(left / n);
        double dw = left > 0 ? w_step / left : 1e9;
        double w_max = 1.03 * c.escape * p0[2] * sqrt(p0[2]) / ARC;
        for (int sign = -1; sign <= 1 && best > -1e8; sign += 2) {
            double p[5];
            memcpy(p, p0, sizeof p);
            for (int s = 1; s <= reach && fabs(w0 + sign * s * dw) <= w_max; ++s) {
                for (int j = 0; j < 5; ++j) p[j] += sign * dw * fix[j];
                double v = climb(&c, dirs, p, w0 + sign * s * dw);
                if (v <= -1e8) break;
                if (v > best + 1e-9) {
                    best = v;
                    best_w = w0 + sign * s * dw;
                    memcpy(best_p, p, sizeof p);
                }
            }
        }
        double *o = out + 10 * i, rest = -1e9, med = 0, mad = 1;
        int nv = 0, ns = 0;
        score(&c, best_p, best_w, &nv, &ns, &rest);
        o[0] = best;
        o[1] = best >= vet_from ? vet(&c, best_p, best_w, best, bg_base, bg_slope, mad_slack, &med, &mad) : best;
        memcpy(o + 2, best_p, sizeof best_p);
        o[7] = best_w;
        o[8] = med;
        o[9] = mad;
        counts[2 * i] = nv;
        counts[2 * i + 1] = ns;
    }
}
