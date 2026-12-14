// CPU steps of the V10 preparation, in the same order and precision as the
// numpy and ndimage reference. Images are float32. Build without contraction.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t key(float x){
    uint32_t u;memcpy(&u,&x,4);
    return u^((u>>31)?0xffffffffu:0x80000000u);
}
static int compare(const void *a,const void *b){
    float x=*(const float *)a,y=*(const float *)b;
    return (x>y)-(x<y);
}
// Mean of the middle pair, as np.median. Two passes over the leading 16 bits.
static int median(const float *a,size_t n,float *out){
    if(!n){*out=NAN;return 0;}
    uint32_t *hist=calloc(65536,sizeof *hist);
    if(!hist)return 1;
    for(size_t i=0;i<n;i++)hist[key(a[i])>>16]++;
    size_t rank[2]={(n-1)/2,n/2},below=0,total[2];
    uint32_t bin[2];
    for(uint32_t b=0,k=0;k<2 && b<65536;b++){
        while(k<2 && rank[k]<below+hist[b]){bin[k]=b;total[k]=below;k++;}
        below+=hist[b];
    }
    size_t m=hist[bin[0]]+(bin[1]!=bin[0]?hist[bin[1]]:0),j=0;
    free(hist);
    float *part=malloc(m*sizeof *part);
    if(!part)return 1;
    for(size_t i=0;i<n;i++){
        uint32_t b=key(a[i])>>16;
        if(b==bin[0] || b==bin[1])part[j++]=a[i];
    }
    qsort(part,m,sizeof *part,compare);
    // Both bins are adjacent in rank, so one offset serves the sorted pair.
    float low=part[rank[0]-total[0]],high=part[rank[1]-total[0]];
    free(part);
    *out=(low+high)/2;
    return 0;
}

// Background subtraction and flux scaling, with ndimage.zoom(order=1) inline.
// data is a packed window {x0,x1,y0,y1} of a width by height image.
int flatten_window(float *data,int width,int height,const int *win,const float *p,int w,int h,float scale){
    double sy=(double)(h-1)/(height-1),sx=(double)(w-1)/(width-1);
    int x0=win[0],n=win[1]-win[0];
    int *col=malloc(n*sizeof *col);
    double *frac=malloc(n*sizeof *frac);
    if(!col || !frac){free(col);free(frac);return 1;}
    for(int x=0;x<n;x++){
        double v=(x+x0)*sx;
        col[x]=v<=w-1?(int)v:-1;
        frac[x]=1-(v-(int)v);
    }
    for(int y=win[2];y<win[3];y++){
        double yy=y*sy;
        float *row=data+(size_t)(y-win[2])*n;
        int j=(int)yy,down=j<h-1?w:0,inside=yy<=h-1;
        double v=1-(yy-j);
        const float *a=p+(size_t)(inside?j:0)*w;
        // Four products are constant along each block column.
        for(int x=0,end;x<n;x=end){
            int i=col[x];
            for(end=x+1;end<n && col[end]==i;)end++;
            double q0=0,q1=0,q2=0,q3=0;
            if(inside && i>=0){
                int right=i<w-1;
                q0=a[i]*v;q1=a[i+right]*v;q2=a[i+down]*(1-v);q3=a[i+down+right]*(1-v);
            }
            for(int k=x;k<end;k++){
                double u=frac[k];
                row[k]=(row[k]-(float)(q0*u+q1*(1-u)+q2*u+q3*(1-u)))*scale;
            }
        }
    }
    free(col);free(frac);
    return 0;
}
int flatten(float *data,int width,int height,const float *p,int w,int h,float scale){
    int win[]={0,width,0,height};
    return flatten_window(data,width,height,win,p,w,h,scale);
}

// d -= template, blank stars, then the median absolute deviation.
int difference(float *d,const float *tmpl,const uint8_t *stars,size_t n,float *mad){
    float *a=malloc((n?n:1)*sizeof *a);
    if(!a)return 1;
    size_t m=0;
    for(size_t i=0;i<n;i++){
        d[i]=stars[i]?NAN:d[i]-tmpl[i];
        if(!isnan(d[i]))a[m++]=d[i];
    }
    float mid;
    int bad=median(a,m,&mid);
    for(size_t i=0;i<m;i++)a[i]=fabsf(a[i]-mid);
    if(!bad)bad=median(a,m,mad);
    free(a);
    return bad;
}

static inline int reflect(int x,int n){return x<0?-1-x:(x>=n?2*n-1-x:x);}
// One ndimage.convolve1d line for a symmetric kernel, with r reflected values
// on each side of c. scipy's arm64 build fuses the multiply and add, which
// changes about one float32 pixel in 10^8. Keep fma here.
void smooth_line(const double *c,int n,const double *k,int r,double *sum){
    for(int x=0;x<n;x++)sum[x]=c[x]*k[r];
    for(int d=r;d>0;d--)for(int x=0;x<n;x++)sum[x]=fma(c[x-d]+c[x+d],k[r+d],sum[x]);
}
// Both axes, x first, rounded to float32 after each.
static int separable(float *a,int w,int h,const double *k,int r){
    double *line=malloc((w+2*r)*sizeof *line),*sum=malloc(w*sizeof *sum);
    float *tmp=malloc((size_t)w*h*sizeof *tmp);
    if(!line || !sum || !tmp){free(line);free(sum);free(tmp);return 1;}
    for(int y=0;y<h;y++){
        const float *src=a+(size_t)y*w;
        for(int x=-r;x<w+r;x++)line[x+r]=src[reflect(x,w)];
        smooth_line(line+r,w,k,r,sum);
        for(int x=0;x<w;x++)tmp[(size_t)y*w+x]=(float)sum[x];
    }
    for(int y=0;y<h;y++){
        const float *c=tmp+(size_t)y*w;
        for(int x=0;x<w;x++)sum[x]=(double)c[x]*k[r];
        for(int d=r;d>0;d--){
            const float *up=tmp+(size_t)reflect(y-d,h)*w,*down=tmp+(size_t)reflect(y+d,h)*w;
            for(int x=0;x<w;x++)sum[x]=fma((double)up[x]+(double)down[x],k[r+d],sum[x]);
        }
        for(int x=0;x<w;x++)a[(size_t)y*w+x]=(float)sum[x];
    }
    free(line);free(sum);free(tmp);
    return 0;
}

// Clipped inverse-variance mean of one night, then both matched filters.
int combine_night(const float **d,const float *weight,int n,int w,int h,const double *k,
                  const double *k2,int r,float *psi,float *phi){
    for(size_t i=0;i<(size_t)w*h;i++){
        float top=0,bottom=0;
        for(int j=0;j<n;j++){
            float v=d[j][i],q=isfinite(v)?weight[j]:0.f,z=isnan(v)?0.f:v;
            top=j?top+z*q:z*q;bottom=j?bottom+q:q;
        }
        if(n>=3){
            float mean=top/fmaxf(bottom,1e-12f);
            for(int j=0;j<n;j++){
                float v=d[j][i],q=isfinite(v)?weight[j]:0.f,z=isnan(v)?0.f:v;
                q=fabsf(z-mean)*sqrtf(q)<5.f?q:0.f;
                top=j?top+z*q:z*q;bottom=j?bottom+q:q;
            }
        }
        float comb=top/fmaxf(bottom,1e-12f);
        float var=bottom>0?1/fmaxf(bottom,1e-12f):INFINITY;
        psi[i]=isfinite(var)?comb/var:0;
        phi[i]=isfinite(var)?1/var:0;
    }
    return separable(psi,w,h,k,r) || separable(phi,w,h,k2,r);
}

int positive_median(const float *phi,size_t n,float *out){
    float *a=malloc((n?n:1)*sizeof *a);
    if(!a)return 1;
    size_t m=0;
    for(size_t i=0;i<n;i++)if(phi[i]>0)a[m++]=phi[i];
    int bad=median(a,m,out);
    free(a);
    return bad;
}
// Median absolute deviation of the signal to noise where phi exceeds least.
int noise(const float *psi,const float *phi,size_t n,float least,float *mad){
    float *a=malloc((n?n:1)*sizeof *a);
    if(!a)return 1;
    size_t m=0;
    for(size_t i=0;i<n;i++)if(phi[i]>least)a[m++]=psi[i]/sqrtf(fmaxf(phi[i],1e-30f));
    float mid;
    int bad=median(a,m,&mid);
    for(size_t i=0;i<m;i++)a[i]=fabsf(a[i]-mid);
    if(!bad)bad=median(a,m,mad);
    free(a);
    return bad;
}

// Pack a window {x0,x1,y0,y1} of a wide image at its start. Rows only move down
// in memory, so a row is never overwritten before it is read.
void pack_window(float *a,int width,const int *win){
    size_t n=win[1]-win[0];
    for(int y=win[2];y<win[3];y++)memmove(a+(y-win[2])*n,a+(size_t)y*width+win[0],n*sizeof *a);
}

// Median and median absolute deviation of every step-th row and column.
int sky_level(const float *a,int w,int h,int step,float *out){
    float *b=malloc(((size_t)(w/step)+1)*((size_t)(h/step)+1)*sizeof *b);
    if(!b)return 1;
    size_t m=0;
    for(int y=0;y<h;y+=step)for(int x=0;x<w;x+=step){
        float v=a[(size_t)y*w+x];
        if(!isnan(v))b[m++]=v;
    }
    int bad=median(b,m,out);
    for(size_t i=0;i<m;i++)b[i]=fabsf(b[i]-out[0]);
    if(!bad)bad=median(b,m,out+1);
    free(b);
    return bad;
}

int spread(const float *a,size_t n,float *mad){
    float *b=malloc((n?n:1)*sizeof *b);
    if(!b)return 1;
    size_t m=0;
    for(size_t i=0;i<n;i++)if(!isnan(a[i]))b[m++]=a[i];
    float mid;
    int bad=median(b,m,&mid);
    for(size_t i=0;i<m;i++)b[i]=fabsf(b[i]-mid);
    if(!bad)bad=median(b,m,mad);
    free(b);
    return bad;
}

// Pixels within r steps of one above the cut, as r cross-shaped dilations.
void grow(const float *a,int w,int h,float cut,int r,uint8_t *d){
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        size_t i=(size_t)y*w+x;
        int v=a[i]>cut?0:r+1;
        if(x && d[i-1]+1<v)v=d[i-1]+1;
        if(y && d[i-w]+1<v)v=d[i-w]+1;
        d[i]=v;
    }
    for(int y=h-1;y>=0;y--)for(int x=w-1;x>=0;x--){
        size_t i=(size_t)y*w+x;
        int v=d[i];
        if(x<w-1 && d[i+1]+1<v)v=d[i+1]+1;
        if(y<h-1 && d[i+w]+1<v)v=d[i+w]+1;
        d[i]=v;
    }
    for(size_t i=0;i<(size_t)w*h;i++)d[i]=d[i]<=r;
}

// Row-ordered local maxima above the cut, at least three pixels from an edge.
// NaN neighbors exclude a pixel. Returns the count, which can exceed capacity.
int64_t local_maxima(const float *a,int w,int h,float cut,int32_t *out,int64_t capacity){
    int64_t n=0;
    for(int y=3;y<h-3;y++)for(int x=3;x<w-3;x++){
        const float *c=a+(size_t)y*w+x;
        float v=*c;
        if(!(v>cut))continue;
        if(!(c[-1]<=v && c[1]<=v && c[-w]<=v && c[w]<=v && c[-w-1]<=v && c[-w+1]<=v && c[w-1]<=v && c[w+1]<=v))continue;
        if(n<capacity){out[2*n]=y;out[2*n+1]=x;}
        n++;
    }
    return n;
}
