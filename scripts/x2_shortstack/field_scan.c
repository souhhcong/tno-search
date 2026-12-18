// Any number of exposures (m). A trial counts at a pixel only with >=7 valid
// samples on >=3 distinct nights. night[j] is a 0-based index below 32.
// Same arithmetic and summation order as e1_scan.c.
#include <math.h>
#include <stdlib.h>
static inline float lerp2(const float *p,int w,float a,float b){
    return (1-b)*((1-a)*p[0]+a*p[1])+b*((1-a)*p[w]+a*p[w+1]);
}
void scan(int h,int w,int n,int m,int tracks,const int *night,const float *p,const float *f,
          const double *offset,float *best,int *which){
    float *sum=malloc(sizeof(float)*n),*weight=malloc(sizeof(float)*n);
    int *hits=malloc(sizeof(int)*n),*idx=malloc(sizeof(int)*m);
    unsigned *seen=malloc(sizeof(unsigned)*n);
    float *a=malloc(sizeof(float)*m),*b=malloc(sizeof(float)*m);
    for(int k=0;k<tracks;k++){
        for(int j=0;j<m;j++){
            const double *d=offset+2*((size_t)m*k+j);
            int x=floor(d[0]), y=floor(d[1]);
            idx[j]=(j*h+h/2-n/2+y)*w+w/2-n/2+x;
            a[j]=d[0]-x; b[j]=d[1]-y;
        }
        for(int y=0;y<n;y++){
            for(int i=0;i<n;i++){ sum[i]=weight[i]=0; hits[i]=0; seen[i]=0; }
            for(int j=0;j<m;j++){
                const float *pp=p+idx[j]+(size_t)y*w, *ff=f+idx[j]+(size_t)y*w;
                unsigned bit=1u<<night[j];
                for(int i=0;i<n;i++){
                    float u=lerp2(pp+i,w,a[j],b[j]);
                    float v=lerp2(ff+i,w,a[j],b[j]);
                    int ok=isfinite(u)&&isfinite(v)&&v>0;
                    sum[i]+=ok?u:0; weight[i]+=ok?v:0; hits[i]+=ok;
                    seen[i]|=ok?bit:0;
                }
            }
            for(int i=0;i<n;i++){
                float score=(hits[i]>=7&&__builtin_popcount(seen[i])>=3)?sum[i]/sqrtf(weight[i]):-INFINITY;
                if(score>best[y*n+i]){best[y*n+i]=score;which[y*n+i]=k;}
            }
        }
    }
    free(sum);free(weight);free(hits);free(idx);free(seen);free(a);free(b);
}
