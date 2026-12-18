#include <metal_stdlib>
using namespace metal;

// Same stable insertion order, NaN handling and even median as temporal32.
// The host supplies one GPU address per exposure instead of a stacked cube.
struct Exposure { device const float *pixels; };

kernel void template_median(constant Exposure *images [[buffer(0)]],
                            device float *out [[buffer(1)]],
                            constant uint &depth [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    float a[32];
    int count = 0;
    for (uint k = 0; k < depth; ++k) {
        float v = images[k].pixels[i];
        if (isnan(v)) continue;
        int j = count++;
        while (j > 0 && v < a[j-1]) {
            a[j] = a[j-1];
            --j;
        }
        a[j] = v;
    }
    if (!count) out[i] = NAN;
    else if (count % 2) out[i] = a[count/2];
    else out[i] = (a[count/2-1] + a[count/2]) * 0.5f;
}
