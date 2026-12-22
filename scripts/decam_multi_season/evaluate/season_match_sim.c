/* Stacks of simulated nights along orbits near a reference orbit. */
#include <math.h>
#include <string.h>

typedef struct {
    const float *noise;       /* unit variance, size x size, wraps around */
    int size, nights, first;  /* size: a power of two. The first season has nights 0..first-1 */
    float fine;               /* noise pixels per map pixel */
    const float *shift;       /* [night][axis][6]: map pixels per unit step of the orbit */
    const float *offset;      /* [night][2]: where in the noise the reference orbit lies */
    const float *amplitude;   /* [night]: source in sigma */
    const float *source;      /* [night][2]: its place */
    const float *weight;      /* [night]: 1/sigma of each night */
    float var;
    const float *limits;      /* two rows of (step[6], lowest, highest): distance and line-of-sight speed */
} Sky;

static float stack(const Sky *s, const float *u, int from, int to) {
    float sum = 0, norm = 0;
    const int m = s->size - 1;
    for (int k = from; k < to; k++) {
        const float *a = s->shift + 12*k;
        float x = 0, y = 0;
        for (int i = 0; i < 6; i++) { x += a[i]*u[i]; y += a[6+i]*u[i]; }
        float dx = x - s->source[2*k], dy = y - s->source[2*k+1], r2 = dx*dx + dy*dy, z = 0;
        if (r2 < 60) z = s->amplitude[k]*expf(-r2/(2*s->var));
        float p = s->offset[2*k] + s->fine*x, q = s->offset[2*k+1] + s->fine*y, fp = floorf(p), fq = floorf(q);
        int c = (int)fp, r = (int)fq;
        p -= fp; q -= fq;
        const float *top = s->noise + (size_t)(r & m)*s->size, *low = s->noise + (size_t)((r+1) & m)*s->size;
        z += (1-q)*((1-p)*top[c & m] + p*top[(c+1) & m]) + q*((1-p)*low[c & m] + p*low[(c+1) & m]);
        sum += s->weight[k]*z;
        norm += s->weight[k]*s->weight[k];
    }
    return sum/sqrtf(norm);
}

static int allowed(const Sky *s, const float *u) {
    for (int k = 0; k < 2; k++) {
        const float *a = s->limits + 8*k;
        float x = 0;
        for (int i = 0; i < 6; i++) x += a[i]*u[i];
        if (x < a[6] || x > a[7]) return 0;
    }
    return 1;
}

float score(const Sky *s, const float *u, int from, int to) { return stack(s, u, from, to); }

/* Climb from u along `count` directions of six numbers each. */
float climb(const Sky *s, float *u, int from, int to, const float *directions, int count) {
    float best = stack(s, u, from, to);
    for (float step = 1; step > .05f; step *= .5f)
        for (int again = 1, round = 0; again && round < 20; round++) {
            again = 0;
            for (int d = 0; d < 2*count; d++) {
                float v[6], length = d & 1 ? -step : step;
                for (int i = 0; i < 6; i++) v[i] = u[i] + length*directions[6*(d/2)+i];
                if (!allowed(s, v)) continue;
                float trial = stack(s, v, from, to);
                if (trial > best) { best = trial; memcpy(u, v, sizeof v); again = 1; }
            }
        }
    return best;
}

/* Best stack over both seasons among the trial orbits, after climbing from the `keep` best of them. */
float search(const Sky *s, const float *trials, int count, int keep, const float *directions, float *best) {
    float top[256]; int id[256], have = 0;
    for (int i = 0; i < count; i++) {
        float v = stack(s, trials + 6*i, 0, s->nights);
        if (have == keep && v <= top[have-1]) continue;
        int j = have < keep ? have++ : have - 1;
        for (; j > 0 && top[j-1] < v; j--) { top[j] = top[j-1]; id[j] = id[j-1]; }
        top[j] = v; id[j] = i;
    }
    float most = -1e30f;
    for (int j = 0; j < have; j++) {
        float u[6]; memcpy(u, trials + 6*id[j], sizeof u);
        float v = climb(s, u, 0, s->nights, directions, 6);
        if (v > most) { most = v; memcpy(best, u, sizeof u); }
    }
    return most;
}
