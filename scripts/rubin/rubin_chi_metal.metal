// Weighted closed-form chi-square of many detection combinations (rubin_chi_gpu.py), in float32.
// Same quantity as rubin_link_snr.points_chi_w, computed in a stable form: positions relative to the first point and
// shifted by g0 * parallax (chi-square is unchanged, as position and g are free), then explicit residuals after the
// ridge fit on time and the fit of g, so every sum is of nonnegative terms.
#include <metal_stdlib>
using namespace metal;

#define KMAX 8

struct ChiParams {
    uint m, k;
    float gmin, gmax, prior_k;
};

// D: 6 floats per detection (x, y, t - night time, px - night px, py - night py, weight), C: m rows of k indices into D,
// N: 3 floats per column (night time, px, py relative to column 0's night). Out, 6 floats per row: chi, c / pp,
// g (= g0 + fitted shift), var(g) = 1 / c, |velocity| and the trace of the velocity covariance (1 / D twice plus
// |gam|^2 / c), the quantities rubin_link_snr._exact_fit_w cuts on.
kernel void chi(device const float *D [[buffer(0)]], device const uint *C [[buffer(1)]],
                device const float *N [[buffer(2)]], constant ChiParams &p [[buffer(3)]],
                device float *O [[buffer(4)]], uint r [[thread_position_in_grid]]) {
    if (r >= p.m) return;
    const uint k = p.k;
    float x[KMAX], y[KMAX], t[KMAX], u[KMAX], v[KMAX], w[KMAX];
    for (uint q = 0; q < k; q++) {
        device const float *d = D + 6 * C[r * k + q];
        x[q] = d[0]; y[q] = d[1];
        t[q] = N[3 * q] + d[2]; u[q] = N[3 * q + 1] + d[3]; v[q] = N[3 * q + 2] + d[4];
        w[q] = d[5];
    }
    const float x0 = x[0], y0 = y[0], t0 = t[0], u0 = u[0], v0 = v[0];
    for (uint q = 0; q < k; q++) { x[q] -= x0; y[q] -= y0; t[q] -= t0; u[q] -= u0; v[q] -= v0; }
    const float g0 = clamp(length(float2(x[k - 1], y[k - 1])) / max(1.0f, length(float2(u[k - 1], v[k - 1]))),
                           p.gmin, p.gmax);
    const float prior = p.prior_k * g0 * sqrt(g0);
    const float ip2 = 1.0f / (prior * prior);
    float sw = 0, st = 0, sx = 0, sy = 0, su = 0, sv = 0;
    for (uint q = 0; q < k; q++) {
        x[q] -= g0 * u[q]; y[q] -= g0 * v[q];
        sw += w[q]; st += w[q] * t[q]; sx += w[q] * x[q]; sy += w[q] * y[q]; su += w[q] * u[q]; sv += w[q] * v[q];
    }
    st /= sw; sx /= sw; sy /= sw; su /= sw; sv /= sw;
    float dd = ip2;
    float2 tz = 0, tp = 0;
    float pp = 0;
    for (uint q = 0; q < k; q++) {
        t[q] -= st; x[q] -= sx; y[q] -= sy; u[q] -= su; v[q] -= sv;
        dd += w[q] * t[q] * t[q];
        tz += w[q] * t[q] * float2(x[q], y[q]);
        tp += w[q] * t[q] * float2(u[q], v[q]);
        pp += w[q] * (u[q] * u[q] + v[q] * v[q]);
    }
    const float2 beta = tz / dd, gam = tp / dd;
    float c = dot(gam, gam) * ip2, b = dot(beta, gam) * ip2;
    for (uint q = 0; q < k; q++) {
        const float2 zr = float2(x[q], y[q]) - beta * t[q], pr = float2(u[q], v[q]) - gam * t[q];
        c += w[q] * dot(pr, pr);
        b += w[q] * dot(zr, pr);
    }
    device float *o = O + 6 * r;
    if (!(c > 0.0f)) { o[0] = NAN; o[1] = 0.0f; o[2] = NAN; o[3] = NAN; o[4] = NAN; o[5] = NAN; return; }
    const float g = b / c;
    const float2 bg = beta - g * gam;
    float chi = dot(bg, bg) * ip2;
    for (uint q = 0; q < k; q++) {
        const float2 e = float2(x[q], y[q]) - beta * t[q] - g * (float2(u[q], v[q]) - gam * t[q]);
        chi += w[q] * dot(e, e);
    }
    o[0] = chi; o[1] = c / pp; o[2] = g0 + g; o[3] = 1.0f / c; o[4] = length(bg); o[5] = 2.0f / dd + dot(gam, gam) / c;
}

// Ordered radius search (rubin_chi_gpu.gpu_balls), two passes over the same grid as rubin_link_metal's balls kernel.
// Q: (x, y, exact radius, unused) relative to the grid corner. A point within r - margin is in; one beyond r + margin is
// out; one in between is written with bit 31 set, for the host to decide in float64. Pass 1 counts each query's
// points; pass 2 writes them, as original indices (order[]), ascending, from that query's offset.
struct BallParams {
    float x0, y0, cell, margin;
    uint nx, ny, nq;
};

static inline void cells(float qx, float qy, float reach, constant BallParams &p, thread int &xl, thread int &xh,
                         thread int &yl, thread int &yh) {
    xl = max(int(floor((qx - reach - p.x0) / p.cell)), 0);
    xh = min(int(floor((qx + reach - p.x0) / p.cell)), int(p.nx) - 1);
    yl = max(int(floor((qy - reach - p.y0) / p.cell)), 0);
    yh = min(int(floor((qy + reach - p.y0) / p.cell)), int(p.ny) - 1);
}

kernel void balls_count(device const float4 *Q [[buffer(0)]], device const float2 *P [[buffer(1)]],
                        device const uint *start [[buffer(2)]], constant BallParams &p [[buffer(3)]],
                        device uint *count [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.nq) return;
    const float qx = Q[i].x, qy = Q[i].y, reach = Q[i].z + p.margin, out2 = reach * reach;
    int xl, xh, yl, yh;
    cells(qx, qy, reach, p, xl, xh, yl, yh);
    uint n = 0;
    for (int yy = yl; yy <= yh; ++yy)
        for (int xx = xl; xx <= xh; ++xx) {
            const uint c = uint(yy) * p.nx + uint(xx);
            for (uint j = start[c]; j < start[c + 1]; ++j) {
                const float dx = P[j].x - qx, dy = P[j].y - qy;
                n += (dx * dx + dy * dy <= out2) ? 1u : 0u;
            }
        }
    count[i] = n;
}

kernel void balls_write(device const float4 *Q [[buffer(0)]], device const float2 *P [[buffer(1)]],
                        device const uint *start [[buffer(2)]], constant BallParams &p [[buffer(3)]],
                        device const uint *offset [[buffer(4)]], device const uint *order [[buffer(5)]],
                        device uint *out [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.nq) return;
    const float qx = Q[i].x, qy = Q[i].y, r = Q[i].z, reach = r + p.margin, out2 = reach * reach;
    const float in = max(r - p.margin, 0.0f), in2 = in * in;
    int xl, xh, yl, yh;
    cells(qx, qy, reach, p, xl, xh, yl, yh);
    device uint *o = out + offset[i];
    uint n = 0;
    for (int yy = yl; yy <= yh; ++yy)
        for (int xx = xl; xx <= xh; ++xx) {
            const uint c = uint(yy) * p.nx + uint(xx);
            for (uint j = start[c]; j < start[c + 1]; ++j) {
                const float dx = P[j].x - qx, dy = P[j].y - qy, d2 = dx * dx + dy * dy;
                if (d2 > out2) continue;
                const uint v = order[j] | ((r > p.margin && d2 <= in2) ? 0u : 0x80000000u);
                uint k = n++;  // insertion sort by original index (bit 31 ignored)
                while (k > 0 && (o[k - 1] & 0x7fffffffu) > (v & 0x7fffffffu)) { o[k] = o[k - 1]; --k; }
                o[k] = v;
            }
        }
}
