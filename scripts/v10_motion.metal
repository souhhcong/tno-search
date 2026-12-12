// The 125 x 125 velocity grid uses the same row-major order as v9_link.
// Each peak contributes a fitted state, distance limits, mean Jacobian,
// residual Gram matrix, celestial pole in tangent coordinates and constants.
kernel void generate(device const float *models [[buffer(0)]],
                     device float *states [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    device const float *p=models+42*(i/15625);
    device float *s=states+7*i;
    s[6]=-1;
    int a=int((i%15625)/125)-62,b=int(i%125)-62;
    if(4*(a*a+b*b)>=15625) return;
    float2 dv=float2(a,b)*(0.8f/365.25f);
    // Eliminate the two positional parameters from the normal equations,
    // then fit inverse distance conditional on this transverse velocity.
    device const float *g=p+13;
    float det=g[0]*g[6]-g[1]*g[5];
    float2 r=float2(g[20]*g[6]-g[21]*g[5],g[21]*g[0]-g[20]*g[1])/det;
    float denom=g[24]-dot(r,float2(g[4],g[9]));
    float2 crossTerms=float2(g[22],g[23])-r.x*float2(g[2],g[3])-r.y*float2(g[7],g[8]);
    float inv=clamp(p[4]-dot(crossTerms,dv)/denom,p[5],p[6]);
    float2 speed=float2(p[2],p[3])+dv;
    if(length(speed)>p[41]*inv*sqrt(inv)+2.e-7f) return;
    float3 dw=float3(dv,inv-p[4]);
    float x=-dot(dw,float3(p[7],p[8],p[9]));
    float y=-dot(dw,float3(p[10],p[11],p[12]));
    float delta[5]={x,y,dv.x,dv.y,dw.z};
    float rms2=0;
    for(int u=0;u<5;u++) for(int v=0;v<5;v++)
        rms2+=delta[u]*delta[v]*p[13+5*u+v];
    if(rms2>0.64002f) return;
    float3 line=normalize(float3(p[0]+x,p[1]+y,206264.806f));
    float3 east=normalize(cross(float3(p[38],p[39],p[40]),line));
    float3 v=speed.x*east+speed.y*cross(line,east);
    for(int k=0;k<3;k++){s[k]=line[k]*206264.806f;s[k+3]=v[k];}
    s[6]=inv;
}

// Experimental local motion fit. QR coordinates give approximately
// equal image-plane displacement per step for all five parameters.
inline float peak_value(device const float *img, uint w, float2 xy) {
    int2 ij=int2(rint(xy));
    float2 d=xy-float2(ij);
    float2 lo=d*(d-1)*0.5f, mid=1-d*d, hi=d*(d+1)*0.5f;
    float3 wx=float3(lo.x,mid.x,hi.x);
    float3 sum;
    for(int y=0;y<3;y++){
        device const float *row=img+(ij.y+y-1)*int(w)+ij.x-1;
        sum[y]=dot(wx,float3(row[0],row[1],row[2]));
    }
    return dot(sum,float3(lo.y,mid.y,hi.y));
}

inline float merit(device const float *p,device const float *psi,constant float *cfg,
                   thread const float *x){
    float3 vel=float3(p[0],p[1],p[2]);
    for(int j=0;j<5;j++)
        vel+=x[j]*float3(p[3+j],p[8+j],p[13+j]);
    if(vel.z<0.0005f || vel.z>0.004f || length(vel.xy)>p[18]*vel.z*sqrt(vel.z)+1.e-7f)
        return -INFINITY;
    float total=0;
    uint w=uint(cfg[0]),h=uint(cfg[1]);
    for(uint k=0;k<uint(cfg[2]);k++){
        device const float *night=p+19+18*k;
        float2 step=0;
        float ratio=1;
        for(int j=0;j<5;j++){
            step+=float2(night[3+j],night[8+j])*x[j];
            ratio+=night[13+j]*x[j];
        }
        if(any(abs(step)>1.0f) || ratio<0.99f || !isfinite(ratio)) return -INFINITY;
        if(night[2]==0)continue;
        float2 xy=float2(night[0],night[1])+step*float2(-1,1)/(ratio*cfg[5]);
        if(any(xy<2) || any(xy>float2(w,h)-3) || !all(isfinite(xy))) return -INFINITY;
        total+=night[2]*peak_value(psi+k*w*h,w,xy);
    }
    return total;
}

kernel void refit(device const float *psi [[buffer(0)]],
                  constant float *cfg [[buffer(1)]],
                  device const float *models [[buffer(2)]],
                  device float *out [[buffer(3)]],
                  uint i [[thread_position_in_grid]]){
    device const float *p=models+i*(19+18*uint(cfg[2]));
    float x[5]={0,0,0,0,0};
    float best=merit(p,psi,cfg,x);
    float step=1;
    for(int iteration=0;iteration<28 && step>=0.001f;iteration++){
        bool improved=false;
        for(int j=0;j<5;j++){
            float initial=x[j];
            x[j]=initial+step;
            float plus=merit(p,psi,cfg,x);
            x[j]=initial-step;
            float minus=merit(p,psi,cfg,x);
            x[j]=initial;
            if(max(plus,minus)>best){
                x[j]+=plus>minus?step:-step;
                best=max(plus,minus);
                improved=true;
            }
        }
        if(!improved)step*=0.5f;
    }
    for(int j=0;j<5;j++)out[5*i+j]=x[j];
}
