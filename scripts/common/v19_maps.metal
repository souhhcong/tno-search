#pragma clang fp contract(off)
// Appended to v10_prep.metal. Safe math is essential for the error terms.
// Refine Metal's approximate division with the residual of the rounded quotient.
inline float quotient(float a, float b) {
    float q = a / b;
    q += fma(-q, b, a) / b;
    return q + fma(-q, b, a) / b;
}

inline bool uncertain(float2 sum, float2 err, float2 mass) {
    float2 a = sum + err;
    float2 tail = err - (a - sum);
    float2 gap = abs(nextafter(a, select(float2(-INFINITY), float2(INFINITY), tail > 0)) - a);
    return any((mass > 0) & (abs(tail) + mass * 3.e-12f >= gap * 0.5f)) || !all(isfinite(a));
}

struct Exposure { device const float *pixels; };
kernel void nightly(constant Exposure *images [[buffer(0)]],
                    constant float2 *weights [[buffer(1)]],
                    constant uint &n [[buffer(2)]],
                    device float2 *out [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    float top = 0, bottom = 0, mean = 0;
    for (uint pass = 0; pass < (n >= 3 ? 2u : 1u); ++pass) {
        for (uint j = 0; j < n; ++j) {
            float v = images[j].pixels[i];
            float q = isfinite(v) ? weights[j].x : 0;
            float z = isnan(v) ? 0 : v;
            if (pass && !(abs(z - mean) * weights[j].y < 5)) q = 0;
            top = j ? top + z*q : z*q;
            bottom = j ? bottom + q : q;
        }
        mean = quotient(top, max(bottom, 1.e-12f));
    }
    float var = quotient(1.f, max(bottom, 1.e-12f));
    out[i] = bottom > 0 ? float2(quotient(mean, var), quotient(1.f, var)) : float2(0);
}

// Separate axes, with one float32 rounding per axis and per channel.
kernel void matched(device const float2 *src [[buffer(0)]],
                    device float2 *dst [[buffer(1)]],
                    constant int4 &dims [[buffer(2)]],
                    constant float4 *weights [[buffer(3)]],
                    device atomic_uint *count [[buffer(4)]],
                    device uint *indices [[buffer(5)]],
                    uint i [[thread_position_in_grid]]) {
    int w=dims.x, h=dims.y, r=dims.z, x=i%w, y=i/w;
    float2 sum=0, err=0, mass=0;
    for (int d=-r; d<=r; d++) {
        int j=dims.w ? reflect_index(y+d,h)*w+x : y*w+reflect_index(x+d,w);
        float4 k=weights[abs(d)];
        float2 a=src[j], p=a*k.xy, next=sum+p, delta=next-sum;
        err+=((sum-(next-delta))+(p-delta))+(fma(a,k.xy,-p)+a*k.zw);
        sum=next;
        mass+=abs(p);
    }
    dst[i]=sum+err;
    // At mask corners even normal phi values can have subnormal
    // residuals. Metal flushes those residuals to zero.
    if (uncertain(sum,err,mass) || (mass.y > 0 && mass.y < 1.e-25f)) indices[atomic_fetch_add_explicit(count,1,memory_order_relaxed)]=i;
}

// Each mesh point has high and low parts for both coordinates. Keep the
// product residual of the two linear weights as well.
inline void term(float2 a, float2 low, float2 f, int j,
                 thread float2 &sum, thread float2 &err, thread float2 &mass) {
    float x=j&1 ? f.x:1-f.x, y=j&2 ? f.y:1-f.y;
    float dx=j&1 ? 0.f:(1-x)-f.x, dy=j&2 ? 0.f:(1-y)-f.y;
    float k=x*y;
    float2 p=a*k, next=sum+p, delta=next-sum;
    err+=((sum-(next-delta))+(p-delta))+(fma(a,k,-p)+a*(fma(x,y,-k)+dx*y+dy*x)+low*k);
    sum=next;
    mass+=abs(p);
}

kernel void resample(device const float2 *src [[buffer(0)]],
                     device const float4 *mesh [[buffer(1)]],
                     device const float *axis [[buffer(2)]],
                     constant int4 &dims [[buffer(3)]],
                     constant int4 &crop [[buffer(4)]],
                     constant float2 &scale [[buffer(5)]],
                     device float *dst [[buffer(6)]],
                     device atomic_uint *count [[buffer(7)]],
                     device uint *indices [[buffer(8)]],
                     uint i [[thread_position_in_grid]]) {
    int nx=dims.x, mw=dims.z, mh=dims.w;
    float2 xy=float2(axis[i%nx],axis[nx+i/nx]);
    int2 ij=int2(xy);
    float2 f=xy-float2(ij);
    int off=ij.y*mw+ij.x, right=ij.x<mw-1, down=ij.y<mh-1 ? mw:0;
    float2 sum=0, err=0, mass=0;
    for (int j=0; j<4; j++) {
        float4 a=mesh[off+(j&1 ? right:0)+(j&2 ? down:0)];
        term(a.xy,a.zw,f,j,sum,err,mass);
    }
    bool repair=uncertain(sum,err,mass);
    float2 pos=sum+err;
    int w=crop.z,h=crop.w;
    float result=NAN;
    if (!repair && all(pos>=float2(crop.xy)) && all(pos<=float2(crop.xy+crop.zw-1))) {
        ij=int2(pos);
        f=pos-float2(ij);
        ij-=crop.xy;
        off=ij.y*w+ij.x;
        right=ij.x<w-1;
        down=ij.y<h-1 ? w:0;
        sum=err=mass=0;
        for (int j=0;j<4;j++) {
            float2 a=src[off+(j&1 ? right:0)+(j&2 ? down:0)];
            term(a,0,f,j,sum,err,mass);
        }
        repair=uncertain(sum,err,mass);
        float2 pair=sum+err;
        if (pair.y>0.99f) {
            float v=quotient(pair.x,pair.y);
            float p=v*scale.x, e=fma(v,scale.x,-p)+v*scale.y;
            result=p+e;
            repair |= uncertain(float2(p),float2(e),float2(abs(p)));
        }
    }
    dst[i]=result;
    if (repair) indices[atomic_fetch_add_explicit(count,1,memory_order_relaxed)]=i;
}
