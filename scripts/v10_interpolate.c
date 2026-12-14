// Bilinear interpolation in the same order as ndimage (order=1).
// Keep double coefficients so that the float32 store rounds only once.
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
static inline float point(const float *p,int w,int h,double y,double x,int stride) {
    if(!(x>=0 && x<=w-1 && y>=0 && y<=h-1))return 0;
    int xx=(int)x, yy=(int)y;
    int right=xx<w-1?stride:0, down=yy<h-1?w*stride:0;
    const float *a=p+stride*(yy*w+xx);
    double v=1-(y-yy),u=1-(x-xx);
    return (float)(a[0]*v*u+a[right]*v*(1-u)+a[down]*(1-v)*u+a[down+right]*(1-v)*(1-u));
}
void zoom_grid(const float *p,int w,int h,float *result,int width,int height){
    double sy=(double)(h-1)/(height-1),sx=(double)(w-1)/(width-1);
    for(int y=0;y<height;y++)for(int x=0;x<width;x++)
        result[y*width+x]=point(p,w,h,y*sy,x*sx,1);
}
void sample_grid(const float *p,int w,int h,const float *y,const float *x,int n,float *a,float *b){
    for(int i=0;i<n;i++){
        a[i]=point(p,w,h,y[i],x[i],2);
        b[i]=point(p+1,w,h,y[i],x[i],2);
    }
}

// Sample the sparse WCS mesh in double precision without allocating
// two full-resolution coordinate grids or calling scipy twice.
static inline float mesh_point(const double *p,int w,int h,double y,double x){
    int j=(int)y,i=(int)x;
    int right=i<w-1,down=j<h-1?w:0;
    const double *a=p+j*w+i;
    double v=1-(y-j),u=1-(x-i);
    return (float)(a[0]*v*u+a[right]*v*(1-u)+a[down]*(1-v)*u+a[down+right]*(1-v)*(1-u));
}
void mesh_grid(const double *v,const double *u,int w,int h,const float *y,const float *x,
               int ny,int nx,float *a,float *b){
    for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){
        a[j*nx+i]=mesh_point(v,w,h,y[j],x[i]);
        b[j*nx+i]=mesh_point(u,w,h,y[j],x[i]);
    }
}

// Mesh, bilinear sampling, flux scale and merge in one pass over the output.
// p holds a crop of the smoothed image and its coverage starting at (x0, y0).
// Vectors carry the image and coverage together, with the products of point().
typedef double pair __attribute__((vector_size(16)));
static inline pair load(const float *a){return (pair){a[0],a[1]};}
int place_grid(const float *p,int cw,int ch,int x0,int y0,int w,int h,const double *v,const double *u,
               int mw,int mh,const float *y,const float *x,int ny,int nx,double scale,float *out,int stride){
    double *frac=malloc(nx*sizeof *frac);
    float *aa=malloc(2*nx*sizeof *aa),*bb=aa+nx;
    if(!frac || !aa){free(frac);free(aa);return 5;}
    for(int i=0;i<nx;i++)frac[i]=1-((double)x[i]-(int)x[i]);
    for(int j=0;j<ny;j++){
        int m=(int)y[j],down=m<mh-1?mw:0;
        double t=1-((double)y[j]-m);
        for(int i=0,end;i<nx;i=end){
            int c=(int)x[i],right=c<mw-1;
            for(end=i+1;end<nx && (int)x[end]==c;)end++;
            const double *e=u+(long)m*mw+c,*f=v+(long)m*mw+c;
            double e0=e[0]*t,e1=e[right]*t,e2=e[down]*(1-t),e3=e[down+right]*(1-t);
            double f0=f[0]*t,f1=f[right]*t,f2=f[down]*(1-t),f3=f[down+right]*(1-t);
            for(int k=i;k<end;k++){
                double g=frac[k];
                aa[k]=(float)(e0*g+e1*(1-g)+e2*g+e3*(1-g));
                bb[k]=(float)(f0*g+f1*(1-g)+f2*g+f3*(1-g));
            }
        }
        float *line=out+(long)j*stride;
        for(int i=0;i<nx;i++){
            double a=aa[i],b=bb[i];
            if(!(a>=0 && a<=w-1 && b>=0 && b<=h-1))continue;
            // Whole-pixel shifts of float32 coordinates are exact in double.
            a-=x0;b-=y0;
            if(!(a>=0 && a<=cw-1 && b>=0 && b<=ch-1))continue;
            int xx=(int)a,yy=(int)b;
            int right=xx<cw-1?2:0;
            long below=yy<ch-1?2*(long)cw:0;
            const float *q=p+2*((long)yy*cw+xx);
            double s=1-(b-yy),r=1-(a-xx);
            pair sum=load(q)*s*r+load(q+right)*s*(1-r)+load(q+below)*(1-s)*r+load(q+below+right)*(1-s)*(1-r);
            float foot=(float)sum[1];
            if(!(foot>0.99f))continue;
            float rep=(float)sum[0]/fmaxf(foot,1e-6f);
            rep=(float)(rep*scale);
            if(isfinite(rep))line[i]=rep;
        }
    }
    free(frac);free(aa);
    return 0;
}
