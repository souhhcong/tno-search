// Search both signs together. Python validates the complete footprint before entry.
// Each worker owns a disjoint strip of output rows.
#include <math.h>
#include <stdint.h>

void scan(const float *restrict p, const float *restrict f, const int64_t *restrict shifts,
          int tracks, int nights, int stride, int width, int start, int end,
          float *restrict high, float *restrict low, int *restrict hi, int *restrict lo) {
    enum { TILE = 128 };
    for (int y=start; y<end; ++y)
    for (int left=0; left<width; left+=TILE) {
        int size = width-left < TILE ? width-left : TILE;
        int out = y*width+left;
        for (int t=0; t<tracks; ++t) {
            float a[TILE], b[TILE];
            for (int x=0; x<size; ++x) a[x]=b[x]=0;
            for (int k=0; k<nights; ++k) {
                int64_t i = shifts[t*nights+k] + y*stride + left;
                for (int x=0; x<size; ++x) {
                    a[x]+=p[i+x];
                    b[x]+=f[i+x];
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
