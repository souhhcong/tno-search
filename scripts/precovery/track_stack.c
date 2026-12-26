// Exact score of one orbit, and refinement of the scan's best ones. Called by track_stack.py.
#include <math.h>
#include <string.h>
#include "track_stack.h"

void place(const Exposure *e, const double *p, double *x, double *y) {
    double s = 1 + p[5] * e->t - p[2] * e->oz;
    *x = ((p[0] + p[3] * e->t - p[2] * e->ox) / s - e->west) / e->step;
    *y = ((p[1] + p[4] * e->t - p[2] * e->oy) / s - e->south) / e->step;
}

static int within(const Limits *l, const double *p) {
    if (p[2] < 1 / l->far || p[2] > 1 / l->near) return 0;
    double arcsec = M_PI / 180 / 3600, x, y;
    if ((p[3] * p[3] + p[4] * p[4]) * arcsec * arcsec + p[5] * p[5] > l->energy * p[2] * p[2] * p[2]) return 0;
    place(&l->old, p, &x, &y);
    return x * x + y * y <= l->reach * l->reach;
}

// Score of one orbit with bilinear interpolation, 0 outside the limits, if there are any.
// used gets psi and phi per exposure when not NULL.
static double score_within(const Exposure *ex, int n_ex, const double *p, const Limits *limits, double *used) {
    if (limits && !within(limits, p)) return 0;
    double s = 0, w = 0;
    int seen = 0;
    for (int k = 0; k < n_ex; k++) {
        const Exposure *e = ex + k;
        double x, y, a = 0, b = 0;
        place(e, p, &x, &y);
        if (x >= 0 && y >= 0 && x < e->nx - 1 && y < e->ny - 1) {
            int i = (int)x, j = (int)y;
            double fx = x - i, fy = y - j;
            const float *u = e->psi + (long)j * e->nx + i, *v = e->phi + (long)j * e->nx + i;
            if (v[0] > 0 && v[1] > 0 && v[e->nx] > 0 && v[e->nx + 1] > 0) {
                double m[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
                a = m[0] * u[0] + m[1] * u[1] + m[2] * u[e->nx] + m[3] * u[e->nx + 1];
                b = m[0] * v[0] + m[1] * v[1] + m[2] * v[e->nx] + m[3] * v[e->nx + 1];
            }
        }
        if (used) { used[2 * k] = a; used[2 * k + 1] = b; }
        s += a; w += b; seen += b > 0;
    }
    return w > 0 && (!limits || seen >= limits->least) ? s / sqrt(w) : 0;
}

double score(const Exposure *ex, int n_ex, const double *p, double *used) {
    return score_within(ex, n_ex, p, NULL, used);
}

static double normal(unsigned long long *u) {  // sum of uniforms, good enough for search steps
    double s = 0;
    for (int i = 0; i < 6; i++) {
        *u ^= *u << 13; *u ^= *u >> 7; *u ^= *u << 17;
        s += (double)(*u >> 11) / 9007199254740992.0;
    }
    return (s - 3) * 1.414;
}

// Random steps in all six numbers at once, since their effects on the track overlap. The step shrinks from
// 1.5 to 0.1 of size. Starts are overwritten.
void refine(const Exposure *ex, int n_ex, const Limits *limits, double *orbits, long n, const double *size, double *scores) {
    enum { TRIES = 20000 };  // with 1500 the strongest peaks changed by 0.1 with the order of the starts, now by 0.05
    for (long j = 0; j < n; j++) {
        double *p = orbits + 6 * j, top = score_within(ex, n_ex, p, limits, NULL), q[6];
        unsigned long long u = 88172645463325252ULL + 7919 * (unsigned long long)j;
        for (int i = 0; i < TRIES; i++) {
            double f = 1.5 * pow(0.1 / 1.5, (double)i / TRIES);
            for (int k = 0; k < 6; k++) q[k] = p[k] + f * size[k] * normal(&u);
            double v = score_within(ex, n_ex, q, limits, NULL);
            if (v > top) { top = v; memcpy(p, q, sizeof q); }
        }
        scores[j] = top;
    }
}
