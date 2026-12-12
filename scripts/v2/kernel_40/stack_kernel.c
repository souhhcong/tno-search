// A strip of 24 pixels fits six 4-wide vectors per accumulator.
// Keep night order unchanged. Use the scalar tail for arbitrary widths.
#include <stdint.h>
#include <math.h>

void scan(const float *restrict p, const float *restrict f, const int64_t *restrict shifts,
          int tracks, int nights, int stride, int width, int start, int end,
          float *restrict high, float *restrict low, int *restrict hi, int *restrict lo) {
    enum { TILE = 40 };
    for (int y=start; y<end; ++y)
    for (int left=0; left<width; left+=TILE) {
        int size = width-left < TILE ? width-left : TILE;
        int out = y*width+left;
        for (int t=0; t<tracks; ++t) {
            float a[TILE]={0}, b[TILE]={0};
            if (size==TILE) {
                for (int k=0; k<nights; ++k) {
                    int64_t i=shifts[t*nights+k]+y*stride+left;
                    #pragma clang loop unroll(full)
                    for (int x=0;x<TILE;++x) {
                        a[x]+=p[i+x];
                        b[x]+=f[i+x];
                    }
                }
            } else {
                for (int k=0;k<nights;++k) {
                    int64_t i=shifts[t*nights+k]+y*stride+left;
                    for (int x=0;x<size;++x) {
                        a[x]+=p[i+x];
                        b[x]+=f[i+x];
                    }
                }
            }
            for (int x=0; x<size; ++x) {
                int j=out+x;
                float s=a[x]/sqrtf(fmaxf(b[x],1e-30f));
                int up=b[x]>0 && s>high[j], down=b[x]>0 && -s>low[j];
                high[j]=up?s:high[j]; hi[j]=up?t:hi[j];
                low[j]=down?-s:low[j]; lo[j]=down?t:lo[j];
            }
        }
    }
}
