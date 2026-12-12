#include <math.h>
#include <stdint.h>

static double bilinear(const float *a, int width, double x, double y) {
    int i=(int)x, j=(int)y;
    double u=x-i, v=y-j;
    const float *b=a+(int64_t)j*width+i;
    return (1-v)*((1-u)*b[0]+u*b[1])+v*((1-u)*b[width]+u*b[width+1]);
}

// xyz contains the reference direction times arcsec/rad, transverse
// drift in arcsec/day and inverse distance in AU^-1, one row per orbit.
void sample_grid(int n, int nights, int h, int w, double pix, double east,
                 double north, double arc, const double *xyz, const double *times,
                 const float *p, const float *f, float *out) {
    for(int k=0;k<nights;k++){
        const double *t=times+4*k;
        for(int i=0;i<n;i++){
            const double *q=xyz+7*i;
            double norm=arc/(q[2]+q[5]*t[0]+q[6]*t[3]);
            double x=(w-1)*0.5-((q[0]+q[3]*t[0]+q[6]*t[1])*norm-east)/pix;
            double y=(h-1)*0.5+((q[1]+q[4]*t[0]+q[6]*t[2])*norm-north)/pix;
            float sn=NAN;
            if(x>=0 && y>=0 && x<=w-1 && y<=h-1){
                x=fmin(x,nextafter((double)(w-1),0));
                y=fmin(y,nextafter((double)(h-1),0));
                double weight=bilinear(f,w,x,y);
                if(weight>0) sn=bilinear(p,w,x,y)/sqrt(weight);
            }
            out[i*nights+k]=sn;
        }
        p+=(int64_t)h*w;
        f+=(int64_t)h*w;
    }
}
