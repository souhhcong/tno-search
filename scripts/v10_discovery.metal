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

// Largest and smallest signal and smallest weight over a w by w window whose
// low corner is the pixel. Pixels beyond the map count as empty.
kernel void windows(device const float *p [[buffer(0)]], device const float *f [[buffer(1)]],
    device packed_float3 *out [[buffer(2)]], constant uint4 &cfg [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    uint w=cfg.x,h=cfg.y,size=cfg.z,x=i%w,y=i/w,base=cfg.w*w*h;
    float3 v=float3(-INFINITY,INFINITY,INFINITY);
    for(uint dy=0;dy<size;dy++) for(uint dx=0;dx<size;dx++){
        bool in=x+dx<w && y+dy<h;
        uint j=base+(y+dy)*w+x+dx;
        float a=in?p[j]:0,b=in?f[j]:0;
        v=float3(max(v.x,a),min(v.y,a),min(v.z,b));
    }
    out[i]=v;
}

// Same scores as above for every pixel that reaches the floor. Nearby tracks
// share a bound: rounded sums and quotients are monotone, so a group whose
// bound misses the floor cannot hold a track that reaches it.
#ifdef FIXED_NIGHTS
#define NIGHTS FIXED_NIGHTS
#else
#define NIGHTS cfg[2]
#endif
inline bool reachable(device const packed_float3 *win,device const uint *corner,
                      uint start,uint nights,float least){
    float3 v=0;
#ifdef FIXED_NIGHTS
    #pragma clang loop unroll(full)
#endif
    for(uint k=0;k<nights;k++) v+=float3(win[start+corner[k]]);
    return max(v.x,-v.y)/sqrt(max(v.z,1.e-30f))>=least;
}
kernel void pruned(device const float *p [[buffer(0)]], device const float *f [[buffer(1)]],
    device const uint *shifts [[buffer(2)]], constant uint *cfg [[buffer(3)]],
    device float2 *scores [[buffer(4)]],device uint2 *idx [[buffer(5)]],
    constant uint3 &range [[buffer(6)]],device const packed_float3 *win [[buffer(7)]],
    device const uint *coarse [[buffer(8)]],device const uint *fine [[buffer(9)]],
    device const uint *first [[buffer(10)]],device const uint *begin [[buffer(11)]],
    device const uint *ids [[buffer(12)]],constant float &least [[buffer(13)]],
    uint i [[thread_position_in_grid]]) {
    const uint nights=NIGHTS;
    uint start=i/cfg[1]*cfg[0]+i%cfg[1],pixels=cfg[3];
    float2 best=range.x?scores[i]:float2(-INFINITY);
    uint2 winner=range.x?idx[i]:uint2(0);
    float2 runner=range.x?scores[i+pixels]:float2(-INFINITY);
    for(uint g=range.x;g<range.y;g++){
        if(!reachable(win,coarse+g*nights,start,nights,least)) continue;
        for(uint c=first[g];c<first[g+1];c++){
            if(!reachable(win,fine+c*nights,start,nights,least)) continue;
            for(uint t=begin[c];t<begin[c+1];t++){
                float a=0,b=0;
#ifdef FIXED_NIGHTS
                #pragma clang loop unroll(full)
#endif
                for(uint k=0;k<nights;k++){
                    uint j=start+shifts[t*nights+k];
                    a+=p[j]; b+=f[j];
                }
                if(!(b>0)) continue;
                float s=a/sqrt(max(b,1.e-30f));
                uint id=ids[t];
                runner=max(runner,min(best,float2(s,-s)));
                // Tracks arrive out of order. An exact tie keeps the first.
                if(s>best.x || (s==best.x && id<winner.x)){best.x=s;winner.x=id;}
                if(-s>best.y || (-s==best.y && id<winner.y)){best.y=-s;winner.y=id;}
            }
        }
    }
    scores[i+pixels]=runner;
    if(range.y==range.z){
        if(best.x-runner.x<=1.e-5f) winner.x|=0x80000000u;
        if(best.y-runner.y<=1.e-5f) winner.y|=0x80000000u;
    }
    scores[i]=best;idx[i]=winner;
}

// Tracks within a margin of the best at selected pixels, for the CPU recheck.
// list holds (output pixel, strip) pairs and out receives (strip, track) pairs.
kernel void contenders(device const float *p [[buffer(0)]], device const float *f [[buffer(1)]],
    device const uint *shifts [[buffer(2)]], constant uint *cfg [[buffer(3)]],
    device const float2 *scores [[buffer(4)]],device const uint2 *list [[buffer(5)]],
    constant uint3 &range [[buffer(6)]],device const packed_float3 *win [[buffer(7)]],
    device const uint *coarse [[buffer(8)]],device const uint *fine [[buffer(9)]],
    device const uint *first [[buffer(10)]],device const uint *begin [[buffer(11)]],
    device const uint *ids [[buffer(12)]],constant float &least [[buffer(13)]],
    device uint2 *out [[buffer(14)]],device atomic_uint *counter [[buffer(15)]],
    uint i [[thread_position_in_grid]]) {
    const uint nights=NIGHTS;
    uint pixel=list[i].x,start=pixel/cfg[1]*cfg[0]+pixel%cfg[1];
    float2 cut=max(scores[pixel],float2(least))-1.e-4f;
    float low=min(cut.x,cut.y);
    for(uint g=0;g<range.x;g++){
        if(!reachable(win,coarse+g*nights,start,nights,low)) continue;
        for(uint c=first[g];c<first[g+1];c++){
            if(!reachable(win,fine+c*nights,start,nights,low)) continue;
            for(uint t=begin[c];t<begin[c+1];t++){
                float a=0,b=0;
                for(uint k=0;k<nights;k++){
                    uint j=start+shifts[t*nights+k];
                    a+=p[j]; b+=f[j];
                }
                float v=a/sqrt(max(b,1.e-30f));
                if(!(b>0) || !(v>=cut.x || -v>=cut.y)) continue;
                uint slot=atomic_fetch_add_explicit(counter,1,memory_order_relaxed);
                if(slot<range.y) out[slot]=uint2(list[i].y,ids[t]);
            }
        }
    }
}
