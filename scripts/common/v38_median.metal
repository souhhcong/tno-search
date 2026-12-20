#include <metal_stdlib>
using namespace metal;

// Median over up to 256 exposures for each sky position, ignoring NaN, as np.nanmedian (v16_median.metal with a deeper buffer).
kernel void temporal256(device const float *images [[buffer(0)]],
                       device float *out [[buffer(1)]],
                       constant uint3 &dims [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= dims.x) return;
    float a[256];
    int count=0;
    for(uint k=0;k<dims.y;k++){
        float v=images[i+k*dims.x];
        if(isnan(v)) continue;
        int j=count++;
        while(j>0 && v<a[j-1]){ a[j]=a[j-1]; --j; }
        a[j]=v;
    }
    if(count<(int)dims.z)out[i]=NAN;
    else if(count%2)out[i]=a[count/2];
    else out[i]=(a[count/2-1]+a[count/2])*0.5f;
}
