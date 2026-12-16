#include <metal_stdlib>
using namespace metal;

inline float interp(device const float *a, uint w, float u, float v) {
    return mix(mix(a[0],a[1],u),mix(a[w],a[w+1],u),v);
}

// One thread per trial. Successive dispatches use the same cumulative
// score and coverage, with separate output columns for 3 and 5 years.
kernel void score(device const float *psi [[buffer(0)]],
                  device const float *phi [[buffer(1)]],
                  device const float4 *epochs [[buffer(2)]],
                  constant float *cfg [[buffer(3)]],
                  device const float *states [[buffer(4)]],
                  device float4 *out [[buffer(5)]],
                  constant uint &stage [[buffer(6)]],
                  uint i [[thread_position_in_grid]]) {
    uint w=uint(cfg[0]), h=uint(cfg[1]), n=uint(cfg[2]);
    device const float *q=states+7*i;
    if(q[6]<0){if(stage==0) out[i]=float4(0,-1,0,-1);return;}
    float3 base=float3(q[0],q[1],q[2]);
    float3 v=float3(q[3],q[4],q[5]);
    float4 result=stage==0?float4(0):out[i];
    if(stage!=0 && result.y<0) return;
    uint before=0, after=0;
    float sum=0;
    for(uint k=0;k<n;++k){
        float4 t=epochs[k];
        float3 r=base+v*t.x+t.yzw*q[6];
        float2 xy=(r.xy*(cfg[6]/r.z)-float2(cfg[3],cfg[4]))*float2(-1,1)/cfg[5]+0.5f*(float2(w,h)-1);
        if(any(xy<0) || any(xy>float2(w-1,h-1))) continue;
        uint2 ij=min(uint2(xy),uint2(w-2,h-2));
        uint j=(k*h+ij.y)*w+ij.x;
        float2 d=xy-float2(ij);
        float weight=interp(phi+j,w,d.x,d.y);
        if(weight<=0) continue;
        float sn=interp(psi+j,w,d.x,d.y)*rsqrt(weight);
        if(!isfinite(sn)) continue;
        sum+=clamp(sn,-4.0f,4.0f);
        if(t.x<0) ++before; else ++after;
    }
    bool valid=before+after>=5 && (stage==0 || min(before,after)>=2);
    float2 pair=valid?result.xy+float2(sum,before+after):float2(0,-1);
    if(stage<2) result.xy=pair; else result.zw=pair;
    out[i]=result;
}
