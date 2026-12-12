#include <metal_stdlib>
using namespace metal;
kernel void score(device const float *p [[buffer(0)]], device const float *f [[buffer(1)]],
    device const uint *shifts [[buffer(2)]], constant uint *cfg [[buffer(3)]],
    device float2 *scores [[buffer(4)]],device uint2 *idx [[buffer(5)]],
    constant uint3 &range [[buffer(6)]],uint i [[thread_position_in_grid]]) {
    uint stride=cfg[0], width=cfg[1];
#ifdef FIXED_NIGHTS
    constexpr uint nights=FIXED_NIGHTS;
#else
    uint nights=cfg[2];
#endif
    uint start=i/width*stride+i%width;
    float2 best=range.x?scores[i]:float2(-INFINITY);
    uint2 winner=range.x?idx[i]:uint2(0);
    uint pixels=cfg[3];
    float2 runner=range.x?scores[i+pixels]:float2(-INFINITY);
    for(uint t=range.x;t<range.y;t++) {
        float a=0,b=0;
#ifdef FIXED_NIGHTS
        #pragma clang loop unroll(full)
#endif
        for(uint k=0;k<nights;k++){
            uint j=start+shifts[t*nights+k];
            a+=p[j]; b+=f[j];
        }
        float s=a/sqrt(max(b,1.e-30f));
        if(b>0) runner=max(runner,min(best,float2(s,-s)));
        if(b>0 && s>best.x){best.x=s;winner.x=t;}
        if(b>0 && -s>best.y){best.y=-s;winner.y=t;}
    }
    scores[i+pixels]=runner;
    if(range.y==range.z){
        if(best.x-runner.x<=1.e-5f) winner.x|=0x80000000u;
        if(best.y-runner.y<=1.e-5f) winner.y|=0x80000000u;
    }
    scores[i]=best;idx[i]=winner;
}
