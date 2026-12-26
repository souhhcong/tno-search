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
typedef struct {
    int nx, ny;
    double x0, y0, size, x1, y1, px0, px1, py0, py1, span, radius;
    int *start, *item;
    int *area;  // integral image of counts per 8 by 8 cells
    double ex, ey, ez;  // maximum change from the first telescope position
} Grid;
typedef struct { const Det *d; int n; const Grid *cells; double drift, span, xmin, xmax, ymin, ymax, radius; } Night;

static Grid grid(const Det *d, int n, double size) {
    Grid g = {.size = size};
    double t0 = 1e30, t1 = -1e30;
    if (n) {
        g.x0 = g.y0 = g.px0 = g.py0 = 1e30;
        g.x1 = g.y1 = g.px1 = g.py1 = -1e30;
    }
    for (int i = 0; i < n; i++) {
        g.x0 = fmin(g.x0, d[i].x); g.x1 = fmax(g.x1, d[i].x);
        g.y0 = fmin(g.y0, d[i].y); g.y1 = fmax(g.y1, d[i].y);
        g.px0 = fmin(g.px0, d[i].px); g.px1 = fmax(g.px1, d[i].px);
        g.py0 = fmin(g.py0, d[i].py); g.py1 = fmax(g.py1, d[i].py);
        g.ex = fmax(g.ex, fabs(d[i].ex - d[0].ex));
        g.ey = fmax(g.ey, fabs(d[i].ey - d[0].ey));
        g.ez = fmax(g.ez, fabs(d[i].ez - d[0].ez));
        t0 = fmin(t0, d[i].t); t1 = fmax(t1, d[i].t);
    }
    g.span = n ? t1 - t0 : 0;
    g.radius = fmax(fmax(fabs(g.x0), fabs(g.x1)), fmax(fabs(g.y0), fabs(g.y1)));
    g.nx = (int)((g.x1 - g.x0) / size) + 1; g.ny = (int)((g.y1 - g.y0) / size) + 1;
    g.start = calloc((size_t)g.nx * g.ny + 2, sizeof(int)); g.item = malloc(sizeof(int) * (n + 1));
    int *cell = malloc(sizeof(int) * (n + 1));
    if (!cell || !g.start || !g.item) {
        free(cell); free(g.start); free(g.item);
        return (Grid){0};
    }
    for (int i = 0; i < n; i++) {
        cell[i] = (int)((d[i].y - g.y0) / size) * g.nx + (int)((d[i].x - g.x0) / size);
        g.start[cell[i] + 2]++;
    }
    for (int c = 0; c < g.nx * g.ny; c++) g.start[c + 2] += g.start[c + 1];
    for (int i = 0; i < n; i++) g.item[g.start[cell[i] + 1]++] = i;
    free(cell);
    // Prefix counts over fixed-size blocks skip holes in multi-pointing nights.
    if (g.nx >= 16 && g.ny >= 16) {
        int stride = (g.nx + 7)/8 + 1;
        g.area = calloc(stride * ((g.ny+7)/8 + 1), sizeof(int));
        if (g.area) {
            for (int y = 0; y < g.ny; y++) {
                const int *row = g.start + y*g.nx;
                for (int x = 0; x < g.nx; x += 8)
                    g.area[(1+y/8)*stride+1+x/8] += row[x+8 < g.nx ? x+8 : g.nx] - row[x];
            }
            for (int j = 1; j <= (g.ny+7)/8; j++)
                for (int i = 1; i < stride; i++) {
                    int *p = g.area + j*stride+i;
                    *p += p[-1] + p[-stride] - p[-stride-1];
                }
        }
    }
    return g;
}

// A night's detections in square cells of `size` arcsec; every set of nights that needs them shares one grid.
Grid *grid_new(const Det *d, int n, double size) {
    Grid *g = malloc(sizeof(Grid));
    if (!g) return NULL;
    *g = grid(d, n, size);
    if (!g->start) { free(g); return NULL; }
    return g;
}

void grid_free(Grid *g) { free(g->start); free(g->item); free(g->area); free(g); }

// Could both magnitudes belong to one body? `most` is the largest difference squared over its variance.
static int alike(const Det *a, const Det *b, double most, double mag_limit) {
    double d = a->mag - b->mag;
    if (mag_limit > 0) return fabs(d) < mag_limit;
    return d * d < most * (a->var + b->var);
}

static int clip(double v, int n) { return v < 0 ? 0 : v >= n ? n - 1 : (int)v; }

#define EACH(G, X, Y, R, J)                                                                              \
    for (int _y = clip(((Y) - (R) - (G).y0) / (G).size, (G).ny), _y1 = clip(((Y) + (R) - (G).y0) / (G).size, (G).ny); _y <= _y1; _y++) \
        for (int _k = (G).start[_y * (G).nx + clip(((X) - (R) - (G).x0) / (G).size, (G).nx)],             \
                 _e = (G).start[_y * (G).nx + clip(((X) + (R) - (G).x0) / (G).size, (G).nx) + 1]; _k < _e; _k++) \
            for (int J = (G).item[_k], _once = 1; _once; _once = 0)

// Starts on a first night a, a last night c and any of the `nm` nights b between them. Their grids have cells of about 60
// arcsec, c's of about 300. Writes up to `most` rows (i, m, j, k), m the middle night, and their g and w; returns how many there are.
long triples(const Det *a, int na, const Det *c, int nc, const Grid *last, const Det *const *b, const int *nb, const Grid *const *middle, int nm, double gmin, double gmax, int bins,
             double fastest, double tol, double dimmest, long most, int *out, double *gout, double *wout, double east_x, double east_y, double mag_limit) {
    if (!na || !nc || !nm) return 0;
    const Grid gc = *last;
    long found = 0;
    const double AS = 180 * 3600 / M_PI;
    // Only the optional long-arc search restricts the direction of motion.
    const int prograde = east_x != 0 || east_y != 0;
    double step = (gmax - gmin) / bins;
    // How far a body may move during one night: the Earth's 0.0175 AU per day and its own speed.
    double drift = AS * gmax * 0.0175 + fastest * pow(gmax, 1.5), driftc = drift * gc.span;
    for (int s = 0; s < bins; s++) {
        double lo = gmin + s * step, mid = lo + step / 2, hi = lo + step;
        double min_east = 0.12 * fastest * pow(lo, 1.5);
        double speed = fastest * pow(hi, 1.5), wmost = speed / AS;      // arcsec per day, 1 per day
        Night between[nm];
        for (int m = 0; m < nm; m++) {
            // Enclose x + g*px and y + g*py throughout this inverse-distance bin.
            const Grid *g = middle[m];
            between[m] = (Night){b[m], nb[m], g, drift * g->span, g->span,
                g->x0 + fmin(lo * g->px0, hi * g->px0), g->x1 + fmax(lo * g->px1, hi * g->px1),
                g->y0 + fmin(lo * g->py0, hi * g->py0), g->y1 + fmax(lo * g->py1, hi * g->py1), g->radius};
        }
        int active[nm];
        for (int i = 0; i < na; i++) {
            int count = -1;
            double dt = c[0].t - a[i].t;
            double dpx = AS * c[0].ex - a[i].x * c[0].ez - a[i].px, dpy = AS * c[0].ey - a[i].y * c[0].ez - a[i].py;
            double cx = a[i].x - mid * dpx, cy = a[i].y - mid * dpy;
            double reach = speed * (dt + 1) + step / 2 * hypot(dpx, dpy);
            reach += driftc + (hi * fabs(c[0].ez) + wmost * (dt + 1)) * (reach + mid * hypot(dpx, dpy)) * 1.1 + 5;
            EACH(gc, cx, cy, reach, k) {
                if (!alike(&a[i], &c[k], dimmest, mag_limit)) continue;
                double T = c[k].t - a[i].t, dx = c[k].x - a[i].x, dy = c[k].y - a[i].y;
                double qx = c[k].px - a[i].px, qy = c[k].py - a[i].py;
                if (hypot(dx + mid * qx, dy + mid * qy) > speed * T + step / 2 * hypot(qx, qy) + wmost * T * hypot(dx, dy) + 1) continue;
                if (prograde) {
                    double ux = dx + mid * qx, uy = dy + mid * qy;
                    double along = east_x * ux + east_y * uy, across = fabs(east_x * uy - east_y * ux);
                    double pad = 0.5 * step * hypot(qx, qy) + wmost * T * hypot(dx, dy) + 3;
                    if (along + pad < min_east * T || across > 0.83 * speed * T + pad || across > 1.5 * along + 2 * pad) continue;
                }
                // For any accepted g the parallax-corrected endpoint displacement
                // is inside a circle, enlarged for radial motion. Test the closest
                // point on the segment in this g bin before visiting middle nights.
                double q2 = qx*qx + qy*qy;
                double best = fmin(hi,fmax(lo, -(dx*qx + dy*qy)/fmax(q2,1.e-20)));
                double ux0 = dx + best*qx, uy0 = dy + best*qy;
                double bound = speed*T + 1.00001 + wmost*T*hypot(dx,dy);
                if (ux0*ux0 + uy0*uy0 > bound*bound) continue;
                double pu = a[i].x + mid * a[i].px, pv = a[i].y + mid * a[i].py;
                double du = dx + mid * qx, dv = dy + mid * qy;
                double max_par = fmax(fmax(fabs(a[i].px), fabs(c[k].px)), fmax(fabs(a[i].py), fabs(c[k].py)));
                double pad0 = tol + 1.e-5 + 0.5 * step * max_par + wmost * T * fmax(fabs(c[k].x), fabs(c[k].y));
                double rate = fmax(fabs(du), fabs(dv)) / T;
                // All last detections share this bound. The middle residual is
                // B-A + w*tb*(b-a) - (tb/T)*v, in parallax-corrected positions.
                if (count < 0) {
                    count = 0;
                    double shift = .5 * step * fmax(fabs(a[i].px), fabs(a[i].py));
                    double extent = fmax(fabs(a[i].x), fabs(a[i].y));
                    for (int m = 0; m < nm; m++) {
                        const Night *n = between + m;
                        if (!n->n) continue;
                        double tb = n->d[0].t - a[i].t + n->span;
                        double room = shift + 1.00001 + tol + tb * (speed + wmost * (extent + n->radius));
                        if (tb <= dt - gc.span && tb >= 2*n->span &&
                            (pu < n->xmin - room || pu > n->xmax + room ||
                             pv < n->ymin - room || pv > n->ymax + room)) continue;
                        active[count++] = m;
                    }
                }
                for (int h0 = 0; h0 < count; h0++) {
                    int m = active[h0];
                    const Night n = between[m];
                    // Where the body was at n.d[0]'s time if it lies at mid without radial speed.
                    double f = (n.d[0].t - a[i].t) / T, lean = 1 - mid * n.d[0].ez;
                    // x + g*px lies on the endpoint interpolation within the fit and radial tolerances.
                    double pad = pad0 + n.span * rate + wmost * T * n.radius;
                    double u = pu + f * du, v = pv + f * dv;
                    if (T > 0 && f * T >= n.span && (1 - f) * T >= n.span &&
                        (u < n.xmin - pad || u > n.xmax + pad || v < n.ymin - pad || v > n.ymax + pad)) continue;
                    double mx = (a[i].x + mid * a[i].px + f * (dx + mid * qx) - AS * mid * n.d[0].ex) / lean;
                    double my = (a[i].y + mid * a[i].py + f * (dy + mid * qy) - AS * mid * n.d[0].ey) / lean;
                    double rx = AS * n.d[0].ex - mx * n.d[0].ez - a[i].px - f * qx, ry = AS * n.d[0].ey - my * n.d[0].ez - a[i].py - f * qy;
                    double radial = wmost * f * T * hypot(mx - c[k].x, my - c[k].y);
                    double ball = 1.1 * (step / 2 * hypot(rx, ry) + radial) + tol + n.drift + 1;
                    const Grid *grid = n.cells;
                    double bx = ball, by = ball;
                    // Bound each axis separately. At trial time tb the coefficient
                    // of the middle position is 1 - g*ez + w*tb. Allow the whole
                    // bin in g, the full time span and all observer positions.
                    if (ball > grid->size && T > 0) {
                        double lean_min = 1 - hi * (fabs(n.d[0].ez) + grid->ez) - wmost * (fabs(f*T) + n.span);
                        if (lean_min > .5) {
                            double radial_span = wmost * (fabs(f*T) + n.span);
                            double drift_x = hi * (AS * grid->ex + fabs(mx) * grid->ez) + n.span/T * (fabs(du) + .5*step*fabs(qx));
                            double drift_y = hi * (AS * grid->ey + fabs(my) * grid->ez) + n.span/T * (fabs(dv) + .5*step*fabs(qy));
                            bx = fmin(bx, (tol + 1e-5 + drift_x + radial_span * fabs(mx - c[k].x) + .5*step*fabs(rx)) / lean_min);
                            by = fmin(by, (tol + 1e-5 + drift_y + radial_span * fabs(my - c[k].y) + .5*step*fabs(ry)) / lean_min);
                        }
                    }
                    int yl = clip((my-by-grid->y0)/grid->size,grid->ny);
                    int yh = clip((my+by-grid->y0)/grid->size,grid->ny);
                    int xl = clip((mx-bx-grid->x0)/grid->size,grid->nx);
                    int xh = clip((mx+bx-grid->x0)/grid->size,grid->nx);
                    if (yh - yl >= 4 && grid->area) {
                        int stride = (grid->nx+7)/8+1;
                        const int *top = grid->area + (yh/8+1)*stride, *bot = grid->area + yl/8*stride;
                        if (top[xh/8+1]-top[xl/8] == bot[xh/8+1]-bot[xl/8]) continue;
                    }
                    for (int y = yl; y <= yh; y++)
                    for (int idx = grid->start[y * grid->nx + xl], e = grid->start[y * grid->nx + xh + 1]; idx < e; idx++) {
                        int j = grid->item[idx];
                        if (!alike(&a[i], &n.d[j], dimmest, mag_limit) || !alike(&c[k], &n.d[j], dimmest, mag_limit)) continue;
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
                        if (prograde) {
                            double along = east_x * vx + east_y * vy, across = fabs(east_x * vy - east_y * vx);
                            if (along < 0.14 * most_v || across > 1.42 * along || vx * vx + vy * vy < 0.065 * most_v * most_v) continue;
                        }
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

typedef struct { float x, y, t, ex, ey, ez; } SPoint;
typedef struct { unsigned int first, count; float epoch; float state[6]; } STrack;

void as_tracks_c(const SPoint *three, const double *g, const double *w, long n, STrack *out) {
    for (long i = 0; i < n; i++) {
        const SPoint *p0 = &three[3 * i];
        const SPoint *p1 = &three[3 * i + 1];
        const SPoint *p2 = &three[3 * i + 2];
        float epoch_f = (p0->t + p1->t + p2->t) / 3.0f;
        double epoch = (double)epoch_f;
        double gi = g[i], wi = w[i];
        double dt0 = epoch - (double)p0->t;
        double span = (double)p2->t - (double)p0->t;
        double grown = 1.0 + wi * dt0;
        double inv_grown = 1.0 / grown;
        double px0 = (double)p0->ex - (double)p0->x * (double)p0->ez;
        double py0 = (double)p0->ey - (double)p0->y * (double)p0->ez;
        double px2 = (double)p2->ex - (double)p2->x * (double)p2->ez;
        double py2 = (double)p2->ey - (double)p2->y * (double)p2->ez;
        double qx0 = (double)p0->x + gi * px0;
        double qy0 = (double)p0->y + gi * py0;
        double qx1 = (double)p2->x * (1.0 + wi * span) + gi * px2;
        double qy1 = (double)p2->y * (1.0 + wi * span) + gi * py2;
        double vx = (qx1 - qx0) / span;
        double vy = (qy1 - qy0) / span;
        STrack *tr = &out[i];
        tr->first = (unsigned int)(3 * i);
        tr->count = 3u;
        tr->epoch = epoch_f;
        tr->state[0] = (float)((qx0 + vx * dt0) * inv_grown);
        tr->state[1] = (float)((qy0 + vy * dt0) * inv_grown);
        tr->state[2] = (float)(vx * inv_grown);
        tr->state[3] = (float)(vy * inv_grown);
        tr->state[4] = (float)(gi * inv_grown);
        tr->state[5] = (float)(wi * inv_grown);
    }
}
