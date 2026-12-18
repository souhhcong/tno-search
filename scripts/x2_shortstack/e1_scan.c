// Fixed fixture: five nights of three exposures. Seven samples imply >=3 nights.
#include <math.h>
#include <stdlib.h>
static inline float lerp2(const float *p,int w,float a,float b){
    return (1-b)*((1-a)*p[0]+a*p[1])+b*((1-a)*p[w]+a*p[w+1]);
}
void scan(int h,int w,int n,int tracks,const float *p,const float *f,
          const double *offset,float *best,int *which){
    float sum[n],weight[n];
    int hits[n];
    for(int k=0;k<tracks;k++){
        int idx[15]; float a[15],b[15];
        for(int j=0;j<15;j++){
            const double *d=offset+2*(15*k+j);
            int x=floor(d[0]), y=floor(d[1]);
            idx[j]=(j*h+h/2-n/2+y)*w+w/2-n/2+x;
            a[j]=d[0]-x; b[j]=d[1]-y;
        }
        for(int y=0;y<n;y++){
            for(int i=0;i<n;i++){ sum[i]=weight[i]=0; hits[i]=0; }
            for(int j=0;j<15;j++){
                int start=idx[j]+y*w;
                for(int i=0;i<n;i++){
                    float u=lerp2(p+start+i,w,a[j],b[j]);
                    float v=lerp2(f+start+i,w,a[j],b[j]);
                    int ok=isfinite(u)&&isfinite(v)&&v>0;
                    sum[i]+=ok?u:0; weight[i]+=ok?v:0; hits[i]+=ok;
                }
            }
            for(int i=0;i<n;i++){
                float score=hits[i]>=7?sum[i]/sqrtf(weight[i]):-INFINITY;
                if(score>best[y*n+i]){best[y*n+i]=score;which[y*n+i]=k;}
            }
        }
    }
}
