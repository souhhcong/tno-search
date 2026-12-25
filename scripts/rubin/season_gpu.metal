#include <metal_stdlib>
using namespace metal;

// Bound orbits through a season's track and the detections of another season. Lengths are AU, angles radians on the
// tangent plane, times days. State: x, y, u, v (position and velocity over distance), g (1 / distance), w (radial
// velocity over distance), all at the track's epoch. solve() uses QR, because normal equations lose too much in float32.

constant int MOST = 16;                 // points in one fit
constant int ROWS = 2 * MOST + 3;
constant int HITS = 8;                  // matched nights written out per fit
constant float LIGHT = 173.144633f;     // AU per day

struct Params {
    uint tracks, detections;
    float mu, sigma, floor2, reach2, match2, per_dof, spare;
};
struct Point { float x, y, t, ex, ey, ez; };
struct Track { uint first, count; float epoch; float state[6]; };
struct Fit { float state[6]; float chi; uint nights; float match_chi; uint hits[HITS]; };

static float2 predict(thread const float *s, float dt, float3 earth, float mu, thread float h[2][6]) {
    float3 q0 = float3(s[0], s[1], 1), qd = float3(s[2], s[3], s[5]), q = 0;
    float g = s[4], n2 = dot(q0, q0), k = mu * g * g * g / (n2 * sqrt(n2)), a = 1, b = dt, d = dt;
    for (int i = 0; i < 3; i++) {
        a = 1 - .5f * k * d * d + .5f * k * d * d * d * dot(q0, qd) / n2;
        b = d - k * d * d * d / 6;
        q = a * q0 + b * qd - g * earth;
        if (i < 2) d = dt - length(q) / g / LIGHT;
    }
    float2 p = q.xy / q.z;
    float3 dg = -earth - 1.5f * k / g * d * d * q0;
    h[0][0] = a / q.z; h[0][1] = 0; h[0][2] = b / q.z; h[0][3] = 0;
    h[1][0] = 0; h[1][1] = a / q.z; h[1][2] = 0; h[1][3] = b / q.z;
    for (int i = 0; i < 2; i++) { h[i][4] = (dg[i] - p[i] * dg.z) / q.z; h[i][5] = -p[i] * b / q.z; }
    return p;
}

// Gauss-Newton on the points; r returns the triangular factor, so the covariance is inverse(r' r). Returns chi-square.
static float solve(thread const Point *pts, int n, float epoch, float mu, float sigma, thread float *s, thread float r[6][6]) {
    float m[ROWS][7], chi = 0;
    int rows = 2 * n + 3;
    for (int turn = 0; turn < 7; turn++) {
        chi = 0;
        for (int i = 0; i < n; i++) {
            float h[2][6];
            float2 e = float2(pts[i].x, pts[i].y) - predict(s, pts[i].t - epoch, float3(pts[i].ex, pts[i].ey, pts[i].ez), mu, h);
            for (int c = 0; c < 2; c++) {
                for (int j = 0; j < 6; j++) m[2 * i + c][j] = h[c][j] / sigma;
                m[2 * i + c][6] = e[c] / sigma;
                chi += m[2 * i + c][6] * m[2 * i + c][6];
            }
        }
        float speed = sqrt(mu) * pow(s[4], 1.5f);
        const int moving[3] = {2, 3, 5};
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 6; j++) m[2 * n + i][j] = 0;
            m[2 * n + i][moving[i]] = 1 / speed;
            m[2 * n + i][6] = -s[moving[i]] / speed;
        }
        float y[6];
        for (int j = 0; j < 6; j++) {
            float norm = 0;
            for (int i = 0; i < rows; i++) norm += m[i][j] * m[i][j];
            r[j][j] = sqrt(norm);
            for (int i = 0; i < rows; i++) m[i][j] /= r[j][j];
            for (int k = j + 1; k < 7; k++) {
                float d = 0;
                for (int i = 0; i < rows; i++) d += m[i][j] * m[i][k];
                for (int i = 0; i < rows; i++) m[i][k] -= d * m[i][j];
                if (k < 6) r[j][k] = d; else y[j] = d;
            }
        }
        if (turn == 6) break;
        for (int j = 5; j >= 0; j--) {
            for (int k = j + 1; k < 6; k++) y[j] -= r[j][k] * y[k];
            y[j] /= r[j][j];
        }
        y[4] = clamp(y[4], -.3f * s[4], .3f * s[4]);
        for (int j = 0; j < 6; j++) s[j] += y[j];
        s[4] = clamp(s[4], .0004f, .08f);
    }
    return chi;
}

// Variance in x, covariance and variance in y of a predicted place: the orbit's own uncertainty and `extra` per axis.
static float3 spread(thread float h[2][6], thread float r[6][6], float extra) {
    float z[2][6];
    for (int c = 0; c < 2; c++)
        for (int j = 0; j < 6; j++) {
            float v = h[c][j];
            for (int k = 0; k < j; k++) v -= r[k][j] * z[c][k];
            z[c][j] = v / r[j][j];
        }
    float a = extra, b = 0, d = extra;
    for (int j = 0; j < 6; j++) { a += z[0][j] * z[0][j]; b += z[0][j] * z[1][j]; d += z[1][j] * z[1][j]; }
    return float3(a, b, d);
}

// Chi-square of an offset with that variance.
static float distance2(float2 e, thread float h[2][6], thread float r[6][6], float extra) {
    float3 v = spread(h, r, extra);
    return (v.z * e.x * e.x - 2 * v.y * e.x * e.y + v.x * e.y * e.y) / (v.x * v.z - v.y * v.y);
}

static int load(device const Point *points, device const Track &t, thread Point *pts, thread float *s) {
    int n = min(int(t.count), MOST - 1);
    for (int i = 0; i < n; i++) pts[i] = points[t.first + i];
    for (int i = 0; i < 6; i++) s[i] = t.state[i];
    return n;
}

// One night's detections in square cells, row by row. `first` is the night's first entry in the table of cell starts,
// which has one entry more than the night has cells. `span` is half the night's length in days.
struct Night { Point middle; float x0, y0, cell, span; uint first, columns, rows, id; };
struct Wanted { uint nights, own, least; };      // nights in all, own nights per track, fewest nights with a detection

// Detections each track may have become, night by night, outside its own nights. The track is predicted once per night and
// only the cells its strip crosses are opened. `placed` holds the detections in cell order, `item` their numbers.
// Counts them all, writes the first `room` from the track's offset on, and reports none if they lie on too few nights.
kernel void reach(device const Track *tracks [[buffer(0)]], device const Point *points [[buffer(1)]],
                  device const Point *placed [[buffer(2)]], constant Params &p [[buffer(3)]],
                  device const uint *offset [[buffer(4)]], device uint *count [[buffer(5)]],
                  device uint *out [[buffer(6)]], constant uint &room [[buffer(7)]],
                  device const Night *nights [[buffer(8)]], device const uint *start [[buffer(9)]],
                  device const uint *item [[buffer(10)]], device const uint *own [[buffer(11)]],
                  constant Wanted &want [[buffer(12)]], uint id [[thread_position_in_grid]]) {
    Point pts[MOST]; float s[6], r[6][6];
    device const Track &t = tracks[id];
    int n = load(points, t, pts, s);
    solve(pts, n, t.epoch, p.mu, p.sigma, s, r);
    uint found = 0, seen = 0;
    float rate = 2 * (.0175f * s[4] + length(float3(s[2], s[3], s[5])));      // most a track moves in a day
    for (uint k = 0; k < want.nights; k++) {
        device const Night &a = nights[k];
        bool used = false;
        for (uint i = 0; i < want.own; i++) used |= own[id * want.own + i] == a.id;
        if (used) continue;
        float h[2][6];
        float2 at = predict(s, a.middle.t - t.epoch, float3(a.middle.ex, a.middle.ey, a.middle.ez), p.mu, h) - float2(a.x0, a.y0);
        float3 v = spread(h, r, p.floor2);
        // The strip is an ellipse: at height y its middle is lean * y and its half-width at most `wide`. The orbit's
        // variance and the place change a little within the night, hence 1.05 and `spare`.
        float lean = v.y / v.z, side = 1.05f * sqrt(p.reach2), spare = rate * a.span + 1e-6f;
        float tall = side * sqrt(v.z) + spare, wide = side * sqrt(max(v.x - v.y * lean, 0.f)) + spare * (1 + fabs(lean));
        float low = floor((at.y - tall) / a.cell), high = floor((at.y + tall) / a.cell);
        if (!(high >= 0 && low < a.rows)) continue;
        uint before = found;
        for (int row = max(low, 0.f), last = min(high, a.rows - 1.f); row <= last; row++) {
            float y0 = lean * max(row * a.cell - at.y, -tall), y1 = lean * min((row + 1) * a.cell - at.y, tall);
            float left = floor((at.x + min(y0, y1) - wide) / a.cell), right = floor((at.x + max(y0, y1) + wide) / a.cell);
            if (!(right >= 0 && left < a.columns)) continue;
            uint line = a.first + row * a.columns;
            for (uint i = start[line + uint(max(left, 0.f))], end = start[line + uint(min(right, a.columns - 1.f)) + 1]; i < end; i++) {
                Point d = placed[i];
                float2 e = float2(d.x, d.y) - predict(s, d.t - t.epoch, float3(d.ex, d.ey, d.ez), p.mu, h);
                if (distance2(e, h, r, p.floor2) < p.reach2) {
                    if (found < room) out[offset[id] + found] = item[i];
                    found++;
                }
            }
        }
        seen += found > before;
    }
    count[id] = seen < want.least ? 0 : found;
}

// One fit per pairing of a track with a detection, then the nights of the other season it also hits.
kernel void extend(device const Track *tracks [[buffer(0)]], device const Point *points [[buffer(1)]],
                   device const Point *dets [[buffer(2)]], constant Params &p [[buffer(3)]],
                   device const uint *night [[buffer(4)]], device const uint *offset [[buffer(5)]],
                   device const uint *near [[buffer(6)]], device const uint2 *jobs [[buffer(7)]],
                   device Fit *fits [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    Point pts[MOST]; float s[6], r[6][6];
    uint k = jobs[id].x, me = near[jobs[id].y];
    device const Track &t = tracks[k];
    int n = load(points, t, pts, s);
    pts[n] = dets[me];
    device Fit &f = fits[id];
    f.chi = solve(pts, n + 1, t.epoch, p.mu, p.sigma, s, r);
    f.nights = 0; f.match_chi = 0;
    for (int i = 0; i < 6; i++) f.state[i] = s[i];
    if (!(f.chi < p.per_dof * (2 * (n + 1) - 5))) return;
    uint now = ~0u, best = 0;
    float low = p.match2;
    for (uint i = offset[k]; i <= offset[k + 1]; i++) {
        uint j = i < offset[k + 1] ? near[i] : 0, its = i < offset[k + 1] ? night[j] : ~0u;
        if (its != now) {
            if (low < p.match2) {
                if (f.nights < uint(HITS)) f.hits[f.nights] = best;
                f.nights++; f.match_chi += low;
            }
            now = its; low = p.match2;
        }
        if (its == ~0u || its == night[me]) continue;
        float h[2][6];
        Point d = dets[j];
        float2 e = float2(d.x, d.y) - predict(s, d.t - t.epoch, float3(d.ex, d.ey, d.ez), p.mu, h);
        float c = distance2(e, h, r, p.sigma * p.sigma);
        if (c < low) { low = c; best = j; }
    }
}

// Chi-square and state of each track through all its own points.
kernel void settle(device const Track *tracks [[buffer(0)]], device const Point *points [[buffer(1)]],
                   constant Params &p [[buffer(2)]], device Fit *fits [[buffer(3)]], uint id [[thread_position_in_grid]]) {
    Point pts[MOST]; float s[6], r[6][6];
    int n = load(points, tracks[id], pts, s);
    fits[id].chi = solve(pts, n, tracks[id].epoch, p.mu, p.sigma, s, r);
    for (int i = 0; i < 6; i++) fits[id].state[i] = s[i];
}

struct Seen { float x, y, z, hours; };
struct Speeds { float slowest, fastest, error; uint total; };   // radians per hour, radians

// Is the detection one of three that move steadily at an asteroid's speed? seen is sorted by time; range holds the
// detections within the time window of each.
kernel void asteroid(device const Seen *seen [[buffer(0)]], device const uint2 *range [[buffer(1)]],
                     constant Speeds &p [[buffer(2)]], device const uint *first [[buffer(3)]],
                     device uint *moving [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    const int most = 256;
    float4 with[most];
    uint i = id + first[0];
    Seen a = seen[i];
    int n = 0;
    for (uint j = range[i].x; j < range[i].y && n < most; j++) {
        Seen b = seen[j];
        float dt = b.hours - a.hours;
        float3 step = float3(b.x - a.x, b.y - a.y, b.z - a.z);
        float far = length(step), late = fabs(dt);
        if (late == 0 || far > p.fastest * late || far < p.slowest * late + p.error) continue;
        with[n++] = float4(step, dt);
    }
    uint yes = 0;
    for (int j = 0; j < n && !yes; j++)
        for (int k = 0; k < n; k++) {
            float f = with[k].w / with[j].w;
            if (k == j || with[k].w == with[j].w || fabs(f) > 1) continue;
            if (length(with[j].xyz * f - with[k].xyz) < p.error * (1 + .5f * fabs(f))) { yes = 1; break; }
        }
    moving[id] = yes;
}
