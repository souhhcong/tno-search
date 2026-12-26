// The two slow steps of wide_maps.py, on square images of size x size pixels where NaN means no data.
#include <math.h>
#include <string.h>

static float median(float *v, int n) {
    for (int i = 1; i < n; i++) {  // insertion sort, n is about ten
        float x = v[i];
        int j = i - 1;
        for (; j >= 0 && v[j] > x; j--) v[j + 1] = v[j];
        v[j + 1] = x;
    }
    return n % 2 ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

// Median of the images with use[k] set, NaN where fewer than least of them have data. n is at most 256.
void sky(const float *const *images, const int *use, int n, int least, long size, float *out) {
    for (long i = 0; i < size * size; i++) {
        float v[256];
        int m = 0;
        for (int k = 0; k < n; k++) if (use[k] && !isnan(images[k][i])) v[m++] = images[k][i];
        out[i] = m >= least ? median(v, m) : NAN;
    }
}

// Matched filter at every thin-th pixel from edge: psi = sum(w d p), phi = sum(w p^2), the same psi for the fixed sky,
// and the share of p on good pixels. w = 1 / noise^2. p is odd, wide x wide, and flipped as in a convolution.
void filter(const float *difference, const float *fixed, const float *noise, long size, const float *p, int wide,
            long edge, long thin, float *psi, float *phi, float *sky_psi, float *covered) {
    int h = wide / 2;
    long at = 0;
    for (long j = edge; j < size - edge; j += thin) for (long i = edge; i < size - edge; i += thin, at++) {
        float a = 0, b = 0, c = 0, d = 0;
        for (int r = 0; r < wide; r++) {
            long row = (j + h - r) * size + i - h;
            const float *x = difference + row, *y = fixed + row, *s = noise + row, *q = p + r * wide;
            for (int k = 0; k < wide; k++) {
                float t = q[wide - 1 - k], e = x[k] - x[k] + s[k] - s[k];  // 0, or NaN without data
                int good = e == 0;
                float w = good ? t / (s[k] * s[k]) : 0;
                a += good ? w * x[k] : 0;
                b += w * t;
                c += good ? w * y[k] : 0;
                d += good ? t : 0;
            }
        }
        psi[at] = a; phi[at] = b; sky_psi[at] = c; covered[at] = d;
    }
}
