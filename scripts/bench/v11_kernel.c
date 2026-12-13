// Fast tiled C scan kernels for Wave 1 ablations (v11_dist and v11_llr).
#include <stdint.h>
#include <math.h>

void scan_dist(const float *restrict p, const float *restrict f,
               const int64_t *restrict shifts, const float *restrict bonus,
               int tracks, int nights, int stride, int width, int start, int end,
               float *restrict high, float *restrict low, int *restrict hi, int *restrict lo) {
    enum { TILE = 24 };
    for (int y = start; y < end; ++y)
    for (int left = 0; left < width; left += TILE) {
        int size = width - left < TILE ? width - left : TILE;
        int out = y * width + left;
        for (int t = 0; t < tracks; ++t) {
            float a[TILE] = {0}, b[TILE] = {0};
            float bon = bonus[t];
            if (size == TILE) {
                for (int k = 0; k < nights; ++k) {
                    int64_t i = shifts[t * nights + k] + y * stride + left;
                    #pragma clang loop unroll(full)
                    for (int x = 0; x < TILE; ++x) {
                        a[x] += p[i + x];
                        b[x] += f[i + x];
                    }
                }
            } else {
                for (int k = 0; k < nights; ++k) {
                    int64_t i = shifts[t * nights + k] + y * stride + left;
                    for (int x = 0; x < size; ++x) {
                        a[x] += p[i + x];
                        b[x] += f[i + x];
                    }
                }
            }
            for (int x = 0; x < size; ++x) {
                int j = out + x;
                if (b[x] > 0.0f) {
                    float s = a[x] / sqrtf(fmaxf(b[x], 1e-30f));
                    float sp = s + bon;
                    float sn = -s + bon;
                    if (sp > high[j]) { high[j] = sp; hi[j] = t; }
                    if (sn > low[j])  { low[j] = sn;  lo[j] = t; }
                }
            }
        }
    }
}

void scan_llr(const float *restrict lo_pos, const float *restrict hi_pos,
              const float *restrict lo_neg, const float *restrict hi_neg,
              const float *restrict valid, const int64_t *restrict shifts,
              int tracks, int nights, int stride, int width, int start, int end,
              int min_nights,
              float *restrict high, float *restrict low, int *restrict hi, int *restrict lo) {
    enum { TILE = 24 };
    float min_v = (float)min_nights - 0.5f;
    for (int y = start; y < end; ++y)
    for (int left = 0; left < width; left += TILE) {
        int size = width - left < TILE ? width - left : TILE;
        int out = y * width + left;
        for (int t = 0; t < tracks; ++t) {
            float pl[TILE] = {0}, ph[TILE] = {0};
            float nl[TILE] = {0}, nh[TILE] = {0};
            float vc[TILE] = {0};
            if (size == TILE) {
                for (int k = 0; k < nights; ++k) {
                    int64_t i = shifts[t * nights + k] + y * stride + left;
                    #pragma clang loop unroll(full)
                    for (int x = 0; x < TILE; ++x) {
                        pl[x] += lo_pos[i + x];
                        ph[x] += hi_pos[i + x];
                        nl[x] += lo_neg[i + x];
                        nh[x] += hi_neg[i + x];
                        vc[x] += valid[i + x];
                    }
                }
            } else {
                for (int k = 0; k < nights; ++k) {
                    int64_t i = shifts[t * nights + k] + y * stride + left;
                    for (int x = 0; x < size; ++x) {
                        pl[x] += lo_pos[i + x];
                        ph[x] += hi_pos[i + x];
                        nl[x] += lo_neg[i + x];
                        nh[x] += hi_neg[i + x];
                        vc[x] += valid[i + x];
                    }
                }
            }
            for (int x = 0; x < size; ++x) {
                if (vc[x] >= min_v) {
                    int j = out + x;
                    float mp = pl[x] > ph[x] ? pl[x] : ph[x];
                    float mn = nl[x] > nh[x] ? nl[x] : nh[x];
                    float sp = mp > 0.0f ? sqrtf(2.0f * mp) : 0.0f;
                    float sn = mn > 0.0f ? sqrtf(2.0f * mn) : 0.0f;
                    if (sp > high[j]) { high[j] = sp; hi[j] = t; }
                    if (sn > low[j])  { low[j] = sn;  lo[j] = t; }
                }
            }
        }
    }
}
