#include <metal_stdlib>
using namespace metal;

inline int reflect_index(int i,int n) {
    return i<0 ? -1-i : (i>=n ? 2*n-1-i : i);
}

// Keep the residual from each multiply and add. Round once per axis,
// as scipy.ndimage does when its destination is float32.
inline void accumulate(float2 x, float2 k, thread float2 &sum,
                       thread float2 &error, thread float2 &mass) {
    float2 prod=x*k.x;
    float2 next=sum+prod;
    float2 r=next-sum;
    error+=((sum-(next-r))+(prod-r))+(fma(x,k.x,-prod)+x*k.y);
    sum=next;
    mass+=abs(prod);
}

kernel void blur(device const float *src [[buffer(0)]],
                 device float2 *dst [[buffer(1)]],
                 constant uint4 &size [[buffer(2)]],
                 constant float2 *weights [[buffer(3)]],
                 device atomic_uint *counter [[buffer(4)]],
                 device uint *indices [[buffer(5)]],
                 uint i [[thread_position_in_grid]]) {
    int w=size.x,h=size.y,r=size.z;
    bool horizontal=size.w;
    int x=i%w,y=i/w;
    float2 sum=0,error=0,mass=0;
    for(int d=-r;d<=r;d++){
        int j=horizontal ? y*w+reflect_index(x+d,w) : reflect_index(y+d,h)*w+x;
        float2 v;
        if(horizontal)v=float2(src[2*j],src[2*j+1]);
        else v=isfinite(src[j])?float2(src[j],1):float2(0);
        accumulate(v,weights[abs(d)],sum,error,mass);
    }
    float2 rounded=sum+error;
    dst[i]=rounded;
    // Near a half-ulp boundary, or after severe cancellation, let the
    // host repeat this pixel with the original double-precision weights.
    float2 rem=error-(rounded-sum);
    float2 gap=abs(nextafter(rounded,select(float2(-INFINITY),float2(INFINITY),rem>0))-rounded);
    if(any((mass>0)&(abs(rem)+mass*3.e-12f>=gap*0.5f))){
        uint slot=atomic_fetch_add_explicit(counter,1,memory_order_relaxed);
        indices[slot]=i;
    }
}

kernel void temporal(device const float *images [[buffer(0)]],
                     device float *out [[buffer(1)]],
                     constant uint2 &dims [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    float a[16];
    int count=0;
    for(uint k=0;k<dims.y;k++){
        float v=images[i+k*dims.x];
        if(isnan(v)) continue;
        int j=count++;
        while(j>0 && v<a[j-1]){ a[j]=a[j-1]; --j; }
        a[j]=v;
    }
    if(count==0)out[i]=NAN;
    else if(count%2)out[i]=a[count/2];
    else out[i]=(a[count/2-1]+a[count/2])*0.5f;
}

// Exact order statistics for each complete 128 by 128 background block.
// Sortable bit keys let four radix passes find both middle values.
inline uint ordered(float x) {
    uint bits=as_type<uint>(x);
    return bits ^ ((bits>>31)?0xffffffffu:0x80000000u);
}
inline float unpack_key(uint key){
    return as_type<float>(key ^ ((key>>31)?0x80000000u:0xffffffffu));
}
kernel void blocks(device const float *image [[buffer(0)]],
                   device float *med [[buffer(1)]],
                   constant uint &width [[buffer(2)]],
                   uint t [[thread_index_in_threadgroup]],
                   uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint hist[512];
    threadgroup uint key[2],rank[2],count;
    if(t==0){key[0]=key[1]=0;}
    uint start=group.y*128*width+group.x*128;
    uint mask=0;
    for(int shift=24;shift>=0;shift-=8){
        atomic_store_explicit(hist+t,0,memory_order_relaxed);
        atomic_store_explicit(hist+256+t,0,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint a=key[0],b=key[1];
        for(uint j=t;j<16384;j+=256){
            float v=image[start+(j/128)*width+j%128];
            if(isnan(v))continue;
            uint u=ordered(v);
            uint bin=(u>>shift)&255;
            if((u&mask)==a)atomic_fetch_add_explicit(hist+bin,1,memory_order_relaxed);
            else if((u&mask)==b)atomic_fetch_add_explicit(hist+256+bin,1,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(t==0 && shift==24){
            uint n=0;
            for(int i=0;i<256;i++)n+=atomic_load_explicit(hist+i,memory_order_relaxed);
            count=n;
            rank[0]=(n-1)/2;rank[1]=n/2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(t<2){
            uint target=rank[t],offset=a==b?0:t*256;
            for(uint i=0;i<256;i++){
                uint n=atomic_load_explicit(hist+offset+i,memory_order_relaxed);
                if(target<n){rank[t]=target;key[t]|=i<<shift;break;}
                target-=n;
            }
        }
        mask|=255u<<shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(t==0)med[group.y*(width/128)+group.x]=count?(unpack_key(key[0])+unpack_key(key[1]))*.5f:NAN;
}
