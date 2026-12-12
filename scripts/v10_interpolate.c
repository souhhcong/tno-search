// Bilinear interpolation in the same order as ndimage (order=1).
// Keep double coefficients so that the float32 store rounds only once.
#include <stdint.h>
#include <math.h>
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
