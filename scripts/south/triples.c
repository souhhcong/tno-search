// Three detections on three nights that fit one slow distant body (called by search.py).
//
// Seen from the Sun a distant body moves in a straight line at steady speed. On the sky that means
//     xy (1 + w t) + g par = place + rate t
// with g the inverse distance, w the radial speed over the distance (both at the first night) and par the telescope's own
// shift (arcsec per unit g). Eliminating place and rate leaves the middle night's offset E + g R + w W = 0: two
// equations for g and w. A start is kept when g is in range, the whole speed stays bound and what is left is
// measurement error.
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double x, y, t, px, py, ex, ey, ez, mag, var; } Det;   // arcsec, days, arcsec per (1/AU), telescope in AU, V and its variance
typedef struct { int nx, ny; double x0, y0, size; int *start, *item; } Grid;
typedef struct { const Det *d; int n; const Grid *cells; double drift; } Night;

static Grid grid(const Det *d, int n, double size) {
    Grid g = {0, 0, 1e30, 1e30, size, 0, 0};
    double x1 = -1e30, y1 = -1e30;
    for (int i = 0; i < n; i++) {
        g.x0 = fmin(g.x0, d[i].x); x1 = fmax(x1, d[i].x);
        g.y0 = fmin(g.y0, d[i].y); y1 = fmax(y1, d[i].y);
    }
    if (!n) g.x0 = x1 = g.y0 = y1 = 0;
    g.nx = (int)((x1 - g.x0) / size) + 1; g.ny = (int)((y1 - g.y0) / size) + 1;
    g.start = calloc((size_t)g.nx * g.ny + 2, sizeof(int)); g.item = malloc(sizeof(int) * (n + 1));
    int *cell = malloc(sizeof(int) * (n + 1));
    for (int i = 0; i < n; i++) {
        cell[i] = (int)((d[i].y - g.y0) / size) * g.nx + (int)((d[i].x - g.x0) / size);
        g.start[cell[i] + 2]++;
    }
    for (int c = 0; c < g.nx * g.ny; c++) g.start[c + 2] += g.start[c + 1];
    for (int i = 0; i < n; i++) g.item[g.start[cell[i] + 1]++] = i;
    free(cell);
    return g;
}

// A night's detections in square cells of `size` arcsec; every set of nights that needs them shares one grid.
Grid *grid_new(const Det *d, int n, double size) {
    Grid *g = malloc(sizeof(Grid));
    *g = grid(d, n, size);
    return g;
}

void grid_free(Grid *g) { free(g->start); free(g->item); free(g); }

// Could both magnitudes belong to one body? `most` is the largest difference squared over its variance.
static int alike(const Det *a, const Det *b, double most) {
    double d = a->mag - b->mag;
    return d * d < most * (a->var + b->var);
}

static int clip(double v, int n) { return v < 0 ? 0 : v >= n ? n - 1 : (int)v; }

static double length_of(const Det *d, int n) {
    double lo = 1e30, hi = -1e30;
    for (int i = 0; i < n; i++) { lo = fmin(lo, d[i].t); hi = fmax(hi, d[i].t); }
    return hi - lo;
}

#define EACH(G, X, Y, R, J)                                                                              \
    for (int _y = clip(((Y) - (R) - (G).y0) / (G).size, (G).ny), _y1 = clip(((Y) + (R) - (G).y0) / (G).size, (G).ny); _y <= _y1; _y++) \
        for (int _k = (G).start[_y * (G).nx + clip(((X) - (R) - (G).x0) / (G).size, (G).nx)],             \
                 _e = (G).start[_y * (G).nx + clip(((X) + (R) - (G).x0) / (G).size, (G).nx) + 1]; _k < _e; _k++) \
            for (int J = (G).item[_k], _once = 1; _once; _once = 0)

// Starts on a first night a, a last night c and any of the `nm` nights b between them. Their grids have cells of about 60
// arcsec, c's of about 300. Writes up to `most` rows (i, m, j, k), m the middle night, and their g and w; returns how many there are.
long triples(const Det *a, int na, const Det *c, int nc, const Grid *last, const Det *const *b, const int *nb, const Grid *const *middle, int nm, double gmin, double gmax, int bins,
             double fastest, double tol, double dimmest, long most, int *out, double *gout, double *wout) {
    if (!na || !nc || !nm) return 0;
    const Grid gc = *last;
    long found = 0;
    const double AS = 180 * 3600 / M_PI;
    double step = (gmax - gmin) / bins;
    // How far a body may move during one night: the Earth's 0.0175 AU per day and its own speed.
    double drift = AS * gmax * 0.0175 + fastest * pow(gmax, 1.5), driftc = drift * length_of(c, nc);
    Night between[nm];
    for (int m = 0; m < nm; m++) between[m] = (Night){b[m], nb[m], middle[m], drift * length_of(b[m], nb[m])};
    for (int s = 0; s < bins; s++) {
        double lo = gmin + s * step, mid = lo + step / 2, hi = lo + step;
        double speed = fastest * pow(hi, 1.5), wmost = speed / AS;      // arcsec per day, 1 per day
        for (int i = 0; i < na; i++) {
            double dt = c[0].t - a[i].t;
            double dpx = AS * c[0].ex - a[i].x * c[0].ez - a[i].px, dpy = AS * c[0].ey - a[i].y * c[0].ez - a[i].py;
            double cx = a[i].x - mid * dpx, cy = a[i].y - mid * dpy;
            double reach = speed * (dt + 1) + step / 2 * hypot(dpx, dpy);
            reach += driftc + (hi * fabs(c[0].ez) + wmost * (dt + 1)) * (reach + mid * hypot(dpx, dpy)) * 1.1 + 5;
            EACH(gc, cx, cy, reach, k) {
                if (!alike(&a[i], &c[k], dimmest)) continue;
                double T = c[k].t - a[i].t, dx = c[k].x - a[i].x, dy = c[k].y - a[i].y;
                double qx = c[k].px - a[i].px, qy = c[k].py - a[i].py;
                if (hypot(dx + mid * qx, dy + mid * qy) > speed * T + step / 2 * hypot(qx, qy) + wmost * T * hypot(dx, dy) + 1) continue;
                for (int m = 0; m < nm; m++) {
                    const Night n = between[m];
                    // Where the body was at n.d[0]'s time if it lies at mid without radial speed.
                    double f = (n.d[0].t - a[i].t) / T, lean = 1 - mid * n.d[0].ez;
                    double mx = (a[i].x + mid * a[i].px + f * (dx + mid * qx) - AS * mid * n.d[0].ex) / lean;
                    double my = (a[i].y + mid * a[i].py + f * (dy + mid * qy) - AS * mid * n.d[0].ey) / lean;
                    double rx = AS * n.d[0].ex - mx * n.d[0].ez - a[i].px - f * qx, ry = AS * n.d[0].ey - my * n.d[0].ez - a[i].py - f * qy;
                    double radial = wmost * f * T * hypot(mx - c[k].x, my - c[k].y);
                    double ball = 1.1 * (step / 2 * hypot(rx, ry) + radial) + tol + n.drift + 1;
                    EACH(*n.cells, mx, my, ball, j) {
                        if (!alike(&a[i], &n.d[j], dimmest) || !alike(&c[k], &n.d[j], dimmest)) continue;
                        double tb = n.d[j].t - a[i].t, h = tb / T;
                        double Rx = n.d[j].px - a[i].px - h * qx, Ry = n.d[j].py - a[i].py - h * qy, RR = Rx * Rx + Ry * Ry;
                        double Ex = n.d[j].x - a[i].x - h * dx, Ey = n.d[j].y - a[i].y - h * dy;
                        double Wx = tb * (n.d[j].x - c[k].x), Wy = tb * (n.d[j].y - c[k].y);
                        // Across R only w counts; along R g takes up the rest.
                        double side = (Ex * Ry - Ey * Rx), lever = (Wx * Ry - Wy * Rx);
                        double w = fabs(lever) > 0 ? -side / lever : 0;
                        w = w < -wmost ? -wmost : w > wmost ? wmost : w;
                        double ex = Ex + w * Wx, ey = Ey + w * Wy;
                        double g = -(ex * Rx + ey * Ry) / RR;
                        g = g < gmin ? gmin : g > gmax ? gmax : g;
                        if (g < lo || (g >= hi && s < bins - 1)) continue;
                        if (hypot(ex + g * Rx, ey + g * Ry) > tol) continue;
                        double vx = (1 + w * T) * dx + g * qx, vy = (1 + w * T) * dy + g * qy, most_v = fastest * pow(g, 1.5) * T + 1;
                        if (vx * vx + vy * vy + pow(w * AS * T, 2) > most_v * most_v) {
                            // Too fast as solved; a slower radial motion may still fit within the error.
                            double left = most_v * most_v - vx * vx - vy * vy;
                            if (left < 0) continue;
                            w = copysign(sqrt(left) / AS / T, w);
                            ex = Ex + w * Wx; ey = Ey + w * Wy;
                            if (hypot(ex + g * Rx, ey + g * Ry) > tol) continue;
                        }
                        if (found < most) { long f4 = 4 * found; out[f4] = i; out[f4 + 1] = m; out[f4 + 2] = j; out[f4 + 3] = k; gout[found] = g; wout[found] = w; }
                        found++;
                    }
                }
            }
        }
    }
    return found;
}
