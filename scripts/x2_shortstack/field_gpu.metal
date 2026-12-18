// Map-building kernels for field.py on Metal. Exact where the CPU result is a selection (max filters, medians);
// float-float arithmetic (about 48 bits) where SciPy accumulates in double (Gaussian filter, bilinear sampling).
// Bilinear flags the points whose rounding to float32 could differ from double, for the host to recompute.
#include <metal_stdlib>
using namespace metal;

// ---- float-float helpers ----------------------------------------------------------------------------
struct ff { float hi, lo; };

static inline ff two_sum(float a, float b) {
    float s = a + b, bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}
static inline ff ff_add(ff a, ff b) {
    ff s = two_sum(a.hi, b.hi);
    float lo = s.lo + a.lo + b.lo;
    float hi = s.hi + lo;
    return {hi, lo - (hi - s.hi)};
}
static inline ff ff_mul(ff a, ff b) {
    float p = a.hi * b.hi;
    float e = fma(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi);
    float hi = p + e;
    return {hi, e - (hi - p)};
}
static inline float ff_round(ff a) { return a.hi + a.lo; }

// SciPy "reflect": (d c b a | a b c d | d c b a)
static inline int reflect(int i, int n) {
    if (i < 0) i = -i - 1;
    if (i >= n) i = 2 * n - i - 1;
    return i;
}

struct Shape { int h, w, r, axis; };

// ---- separable max filter, odd size 2r+1 ---------------------------------------------------------------
kernel void maxfilt(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                    constant Shape &s [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    int x = g.x, y = g.y;
    if (x >= s.w || y >= s.h) return;
    float m = -INFINITY;
    for (int t = -s.r; t <= s.r; t++) {
        float v = s.axis == 0 ? in[reflect(y + t, s.h) * s.w + x] : in[y * s.w + reflect(x + t, s.w)];
        m = max(m, v);
    }
    out[y * s.w + x] = m;
}

// ---- Gaussian along one axis: SciPy's symmetric correlate1d, double emulated --------------------------
// out = x0*w0 + sum_{j=r..1} (x[-j] + x[j]) * w[j], rounded once to float32
kernel void gauss1d(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                    constant Shape &s [[buffer(2)]], device const float2 *w [[buffer(3)]],
                    uint2 g [[thread_position_in_grid]]) {
    int x = g.x, y = g.y;
    if (x >= s.w || y >= s.h) return;
    ff acc = ff_mul({in[y * s.w + x], 0.f}, {w[0].x, w[0].y});
    for (int j = s.r; j >= 1; j--) {
        float a, b;
        if (s.axis == 0) { a = in[reflect(y - j, s.h) * s.w + x]; b = in[reflect(y + j, s.h) * s.w + x]; }
        else { a = in[y * s.w + reflect(x - j, s.w)]; b = in[y * s.w + reflect(x + j, s.w)]; }
        acc = ff_add(acc, ff_mul(two_sum(a, b), {w[j].x, w[j].y}));
    }
    out[y * s.w + x] = ff_round(acc);
}

// ---- bilinear sampling: SciPy map_coordinates order 1, double emulated ---------------------------------
// per point (40 bytes): base index (row*w + col), padding, and the double weights wy0, wy1, wx0, wx1 as float pairs
struct Sample { uint base, pad; float2 wy0, wy1, wx0, wx1; };

// near: 1 where the float-float sum lies within 2^-38 of the terms' magnitude from a float32 rounding boundary,
// so double might round the other way; the host recomputes those points with SciPy.
static inline bool near_boundary(ff t, float r, float mag) {
    if (!(r != 0.f) || !isfinite(r) || !isfinite(mag)) return true;
    float a = fabs(r);
    float up = as_type<float>(as_type<uint>(a) + 1u) - a, down = a - as_type<float>(as_type<uint>(a) - 1u);
    float d = fabs((t.hi - r) + t.lo);
    return (0.5f * min(up, down) - d) < max(a, mag) * 3.637978807091713e-12f;
}

kernel void bilinear(device const float *data [[buffer(0)]], device const Sample *pts [[buffer(1)]],
                     device float *out [[buffer(2)]], constant uint2 &nw [[buffer(3)]],
                     device uchar *near [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= nw.x) return;
    Sample p = pts[i];
    float v[4] = {data[p.base], data[p.base + 1], data[p.base + nw.y], data[p.base + nw.y + 1]};
    ff wy[2] = {{p.wy0.x, p.wy0.y}, {p.wy1.x, p.wy1.y}};
    ff wx[2] = {{p.wx0.x, p.wx0.y}, {p.wx1.x, p.wx1.y}};
    ff t = {0.f, 0.f};
    float mag = 0.f;
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) {
            t = ff_add(t, ff_mul(ff_mul({v[2 * a + b], 0.f}, wy[a]), wx[b]));
            mag += fabs(v[2 * a + b]) * fabs(wy[a].hi) * fabs(wx[b].hi);
        }
    if (isnan(v[0]) || isnan(v[1]) || isnan(v[2]) || isnan(v[3])) { out[i] = NAN; near[i] = 0; return; }
    float r = ff_round(t);
    out[i] = r;
    near[i] = near_boundary(t, r, mag);
}

// ---- per-pixel median over a stack of frames, finite values only ---------------------------------------
#define MAXSTACK 128
kernel void stackmed(device const float *stack [[buffer(0)]], device float *ref [[buffer(1)]],
                     device int *count [[buffer(2)]], constant uint2 &np [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    uint n = np.x, P = np.y;
    if (i >= P) return;
    float v[MAXSTACK];
    int c = 0;
    for (uint j = 0; j < n; j++) {
        float x = stack[j * P + i];
        if (!isfinite(x)) continue;
        int k = c++;
        while (k > 0 && v[k - 1] > x) { v[k] = v[k - 1]; k--; }
        v[k] = x;
    }
    count[i] = c;
    if (!c) { ref[i] = NAN; return; }
    int hi = c / 2, lo = (c % 2) ? hi : hi - 1;
    ref[i] = ((0.f + v[lo]) + v[hi]) / 2.f;   // as NumPy: summed from +0
}

// ---- radix-select histogram: one byte of the order-preserving key ------------------------------------
struct Select { uint n, prefix, pmask, shift, use_abs, use_mask; float center; };

static inline uint key(float v) {
    uint u = as_type<uint>(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void hist(device const float *x [[buffer(0)]], device const uchar *mask [[buffer(1)]],
                 device atomic_uint *bins [[buffer(2)]], constant Select &s [[buffer(3)]],
                 uint gid [[thread_position_in_grid]], uint gsize [[threads_per_grid]],
                 uint tid [[thread_index_in_threadgroup]], uint tsize [[threads_per_threadgroup]]) {
    threadgroup atomic_uint local[256];
    for (uint b = tid; b < 256; b += tsize) atomic_store_explicit(&local[b], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = gid; i < s.n; i += gsize) {
        if (s.use_mask && !mask[i]) continue;
        float v = x[i];
        if (isnan(v)) continue;
        if (s.use_abs) v = fabs(v - s.center);
        uint u = key(v);
        if ((u & s.pmask) != s.prefix) continue;
        atomic_fetch_add_explicit(&local[(u >> s.shift) & 255u], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < 256; b += tsize) {
        uint c = atomic_load_explicit(&local[b], memory_order_relaxed);
        if (c) atomic_fetch_add_explicit(&bins[b], c, memory_order_relaxed);
    }
}
