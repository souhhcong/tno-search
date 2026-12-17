// Pair search of rubin_link.seeds on the GPU, in float32 with generous margins.
// Every pair the float64 code keeps is in the output; the host rechecks each pair exactly in float64.
#include <metal_stdlib>
using namespace metal;

struct PairParams {
    float radius2;    // (radius * 1.001 + 0.01)^2, arcsec^2
    float gmin, gmax; // widened inverse-distance range, 1/AU
    float x0, y0;     // grid origin, arcsec
    float cell;       // grid cell size, arcsec
    uint nx, ny;      // grid shape
    int reach;        // cells scanned each side
    float as;         // arcsec per radian
    float ktol;       // arcsec/day of bound motion per (1/AU)^1.5, times 1.6
    float gfloor;     // inverse-distance floor of the tolerance
    float tolpad;     // arcsec added to the tolerance
    uint na, cap;
};

// A and D: 6 floats per detection (x, y, t, earth x, y, z). start: CSR offsets of D's grid cells.
kernel void pairs(device const float *A [[buffer(0)]],
                  device const float *D [[buffer(1)]],
                  device const uint *start [[buffer(2)]],
                  constant PairParams &p [[buffer(3)]],
                  device atomic_uint *count [[buffer(4)]],
                  device uint2 *out [[buffer(5)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= p.na) return;
    const float ax = A[6 * i], ay = A[6 * i + 1], at = A[6 * i + 2];
    const float ex = A[6 * i + 3], ey = A[6 * i + 4], ez = A[6 * i + 5];
    const int cx = int(floor((ax - p.x0) / p.cell)), cy = int(floor((ay - p.y0) / p.cell));
    const int y_lo = max(cy - p.reach, 0), y_hi = min(cy + p.reach, int(p.ny) - 1);
    const int x_lo = max(cx - p.reach, 0), x_hi = min(cx + p.reach, int(p.nx) - 1);
    for (int yy = y_lo; yy <= y_hi; ++yy) {
        for (int xx = x_lo; xx <= x_hi; ++xx) {
            const uint c = uint(yy) * p.nx + uint(xx);
            for (uint j = start[c]; j < start[c + 1]; ++j) {
                const float dx = D[6 * j] - ax, dy = D[6 * j + 1] - ay;
                if (dx * dx + dy * dy > p.radius2) continue;
                const float dex = D[6 * j + 3] - ex, dey = D[6 * j + 4] - ey, dez = D[6 * j + 5] - ez;
                const float px = -p.as * dex + ax * dez, py = -p.as * dey + ay * dez;
                const float g = (dx * px + dy * py) / max(1.0f, px * px + py * py);
                if (g <= p.gmin || g >= p.gmax) continue;
                const float dt = D[6 * j + 2] - at;
                const float tol = 1.2f + dt * p.ktol * precise::pow(max(g, p.gfloor), 1.5f);
                const float lim = tol * 1.001f + p.tolpad;
                const float rx = dx - px * g, ry = dy - py * g;
                if (rx * rx + ry * ry >= lim * lim) continue;
                const uint k = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
                if (k < p.cap) out[k] = uint2(i, j);
            }
        }
    }
}

struct BallParams {
    float x0, y0;  // grid origin, arcsec
    float cell;    // grid cell size, arcsec
    uint nx, ny;   // grid shape
    uint nq, cap;
};

// Points of P within radius Q.z of (Q.x, Q.y); radii already padded by the host. P is sorted by grid cell.
kernel void balls(device const float4 *Q [[buffer(0)]],
                  device const float2 *P [[buffer(1)]],
                  device const uint *start [[buffer(2)]],
                  constant BallParams &p [[buffer(3)]],
                  device atomic_uint *count [[buffer(4)]],
                  device uint2 *out [[buffer(5)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= p.nq) return;
    const float qx = Q[i].x, qy = Q[i].y, r = Q[i].z, r2 = r * r;
    const int x_lo = max(int(floor((qx - r - p.x0) / p.cell)), 0);
    const int x_hi = min(int(floor((qx + r - p.x0) / p.cell)), int(p.nx) - 1);
    const int y_lo = max(int(floor((qy - r - p.y0) / p.cell)), 0);
    const int y_hi = min(int(floor((qy + r - p.y0) / p.cell)), int(p.ny) - 1);
    for (int yy = y_lo; yy <= y_hi; ++yy) {
        for (int xx = x_lo; xx <= x_hi; ++xx) {
            const uint c = uint(yy) * p.nx + uint(xx);
            for (uint j = start[c]; j < start[c + 1]; ++j) {
                const float dx = P[j].x - qx, dy = P[j].y - qy;
                if (dx * dx + dy * dy > r2) continue;
                const uint k = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
                if (k < p.cap) out[k] = uint2(i, j);
            }
        }
    }
}
