// Shift-and-add for track_stack.m. Pixels hold (psi, phi) as half2.
#include <metal_stdlib>
using namespace metal;

constant int MAX_SEASONS = 8;
struct Layer { uint start; int nx, ny; };                 // one exposure's map
struct Patch { uint start; int na, nb, first, count; };   // one season stacked for one coarse drift
struct Corner { int x, y, exposure; };                    // where a patch starts on one exposure
struct Part { uint start; int across; };
struct Job { int na, nb; Part part[MAX_SEASONS]; };
struct Peak { float value; int column; };

// One thread per patch pixel.
kernel void stack_season(device const half2 *maps [[buffer(0)]], device const Layer *layers [[buffer(1)]],
                         device const Patch *patches [[buffer(2)]], device const Corner *corners [[buffer(3)]],
                         device half2 *out [[buffer(4)]], uint3 at [[thread_position_in_grid]]) {
    Patch p = patches[at.z];
    int c = at.x, r = at.y;
    if (c >= p.na || r >= p.nb) return;
    float2 sum = 0;
    for (int k = p.first; k < p.first + p.count; k++) {
        Corner q = corners[k];
        Layer m = layers[q.exposure];
        int x = q.x + c, y = q.y + r;
        if (x >= 0 && y >= 0 && x < m.nx && y < m.ny) sum += float2(maps[m.start + uint(y) * m.nx + x]);
    }
    out[p.start + uint(r) * p.na + c] = half2(sum);
}

// One SIMD group per row of a job: adds the seasons and reports the row's strongest pixel, as score squared.
kernel void add_seasons(device const half2 *patches [[buffer(0)]], device const Job *jobs [[buffer(1)]],
                        constant int &n_season [[buffer(2)]], constant int &rows [[buffer(3)]],
                        device Peak *peaks [[buffer(4)]], uint3 at [[thread_position_in_grid]]) {
    device const Job &j = jobs[at.z];
    int r = at.y;
    if (r >= j.nb) return;
    float top = 0;
    int place = 0;
    for (int c = at.x; c < j.na; c += 32) {
        float2 s = 0;
        for (int k = 0; k < n_season; k++) s += float2(patches[j.part[k].start + uint(r) * j.part[k].across + c]);
        float v = s.x > 0 ? s.x * s.x / (s.y + 1e-20f) : 0;
        if (v > top) { top = v; place = c; }
    }
    float best = simd_max(top);
    int column = simd_min(top == best ? place : INT_MAX);
    if (simd_is_first()) peaks[at.z * uint(rows) + r] = Peak{best, column};
}
