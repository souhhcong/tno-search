/* Stacks of the stored maps of two seasons along exact orbits. */
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    const uint8_t *const *sn, *const *root;  /* [night]: see FieldMaps */
    const double *times, *seen;              /* [night], and the observer [night][3], AU */
    int nights, width, height;
    double ref, gm, light, scale;            /* scale: map pixels per radian */
    double frame[9], ray[9];                 /* rows east, north, towards: of the field, and of the orbit numbers */
    double start[6], steps[36];              /* orbit = start + steps u */
    double near, far;                        /* AU */
    int from, to;                            /* nights that count in the score */
} Match;

/* Position and speed of an orbit. 0 if it is unbound or outside the distance range. */
static int state(const Match *m, const double *u, double *r, double *v) {
    double o[6];
    for (int i = 0; i < 6; i++) {
        o[i] = m->start[i];
        for (int j = 0; j < 6; j++) o[i] += m->steps[6*i+j]*u[j];
    }
    double r2 = 0, v2 = 0;
    for (int a = 0; a < 3; a++) {
        const double *e = m->ray + a;
        r[a] = (o[0]*e[0] + o[1]*e[3] + e[6])/o[2];
        v[a] = (o[3]*e[0] + o[4]*e[3] + o[5]*e[6])/o[2];
        r2 += r[a]*r[a]; v2 += v[a]*v[a];
    }
    return o[2] > 0 && r2 >= m->near*m->near && r2 <= m->far*m->far && v2 <= 2*m->gm/sqrt(r2);
}

static void place(const Match *m, const double *r, const double *v, double pull, int k, double *x, double *y) {
    double dt = m->times[k] - m->ref, p[3], t = dt;
    for (int again = 0; again < 2; again++) {  /* light travel time */
        double d2 = 0;
        for (int a = 0; a < 3; a++) {
            p[a] = r[a]*(1 - .5*pull*t*t) + v[a]*t - m->seen[3*k+a];
            d2 += p[a]*p[a];
        }
        if (!again) t = dt - sqrt(d2)/m->light;
    }
    const double *f = m->frame;
    double z = m->scale/(p[0]*f[6] + p[1]*f[7] + p[2]*f[8]);
    *x = (p[0]*f[0] + p[1]*f[1] + p[2]*f[2])*z;
    *y = (p[0]*f[3] + p[1]*f[4] + p[2]*f[5])*z;
}

static double pull_of(const Match *m, const double *r) { return m->gm/pow(r[0]*r[0] + r[1]*r[1] + r[2]*r[2], 1.5); }

void path(const Match *m, const double *u, double *out) {
    double r[3], v[3];
    state(m, u, r, v);
    for (int k = 0; k < m->nights; k++) place(m, r, v, pull_of(m, r), k, out + 2*k, out + 2*k+1);
}

/* psi/sqrt(phi) and sqrt(phi) of a night at a place, from the four pixels around it that have data. */
static int look(const Match *m, int k, double x, double y, float *sn, float *root) {
    double p = (m->width-1)*.5 - x, q = (m->height-1)*.5 + y;
    if (!(p >= 0 && q >= 0 && p < m->width - 1 && q < m->height - 1)) return 0;
    int c = (int)p, r = (int)q;
    float a = p - c, b = q - r;
    const uint8_t *top = m->sn[k] + (size_t)r*m->width + c, *low = top + m->width;
    if (!top[0] || !top[1] || !low[0] || !low[1]) return 0;
    *sn = ((1-b)*((1-a)*top[0] + a*top[1]) + b*((1-a)*low[0] + a*low[1]) - 128)*(1.f/31);
    *root = m->root[k][(size_t)((int)(q+.5)/2)*(m->width/2) + (int)(p+.5)/2]*(1.f/32);
    return *root > 0;
}

static double stack(const Match *m, const double *u) {
    double r[3], v[3], x, y;
    if (!state(m, u, r, v)) return -1e30;
    double pull = pull_of(m, r);
    float sum = 0, norm = 0, sn, root;
    for (int k = m->from; k < m->to; k++) {
        place(m, r, v, pull, k, &x, &y);
        if (look(m, k, x, y, &sn, &root)) { sum += sn*root; norm += root*root; }
    }
    return norm > 0 ? sum/sqrtf(norm) : -1e30;
}

void nights(const Match *m, const double *u, double *psi, double *phi) {
    double r[3], v[3], x, y;
    float sn, root;
    state(m, u, r, v);
    for (int k = 0; k < m->nights; k++) {
        place(m, r, v, pull_of(m, r), k, &x, &y);
        int ok = look(m, k, x, y, &sn, &root);
        psi[k] = ok ? sn*root : 0;
        phi[k] = ok ? root*root : 0;
    }
}

/* Climb from u along six directions of six numbers each. */
double climb(const Match *m, double *u, const double *directions) {
    double best = stack(m, u);
    for (double step = 1; step > .05; step *= .5)
        for (int again = 1, round = 0; again && round < 20; round++) {
            again = 0;
            for (int d = 0; d < 12; d++) {
                double v[6], length = d & 1 ? -step : step;
                for (int i = 0; i < 6; i++) v[i] = u[i] + length*directions[6*(d/2)+i];
                double trial = stack(m, v);
                if (trial > best) { best = trial; memcpy(u, v, sizeof v); again = 1; }
            }
        }
    return best;
}

/* Best stack among the trial orbits, after climbing from the `keep` best of them. */
double search(const Match *m, const double *trials, int count, int keep, const double *directions, double *best) {
    double top[256], most = -1e30;
    int id[256], have = 0;
    if (keep > 256) keep = 256;
    for (int i = 0; i < count; i++) {
        double v = stack(m, trials + 6*i);
        if (v < -1e29 || (have == keep && v <= top[have-1])) continue;
        int j = have < keep ? have++ : have - 1;
        for (; j > 0 && top[j-1] < v; j--) { top[j] = top[j-1]; id[j] = id[j-1]; }
        top[j] = v; id[j] = i;
    }
    memset(best, 0, 6*sizeof *best);
    for (int j = 0; j < have; j++) {
        double u[6];
        memcpy(u, trials + 6*id[j], sizeof u);
        double v = climb(m, u, directions);
        if (v > most) { most = v; memcpy(best, u, sizeof u); }
    }
    return most;
}
