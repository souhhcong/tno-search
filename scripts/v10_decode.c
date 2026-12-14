/* Decode one row-tiled DECam CCD and apply its mask in a single call.
 * Image rows are RICE_1 int32 with SUBTRACTIVE_DITHER_1, mask rows are PLIO_1.
 * Any inconsistency returns nonzero so the caller can fall back to astropy. */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define RANDOMS 10000
static float randoms[RANDOMS];

/* Standard FITS dither sequence. Call once before starting threads. */
int decode_setup(void) {
  double seed = 1;
  for (int i = 0; i < RANDOMS; i++) {
    double t = 16807.0 * seed;
    seed = t - 2147483647.0 * (int)(t / 2147483647.0);
    randoms[i] = (float)(seed / 2147483647.0);
  }
  return (int)seed == 1043618065 ? 0 : 1;
}

static inline uint32_t be32(const uint8_t *p) {
  uint32_t v;
  memcpy(&v, p, 4);
  return __builtin_bswap32(v);
}

static inline double be_double(const uint8_t *p) {
  uint64_t v;
  double d;
  memcpy(&v, p, 8);
  v = __builtin_bswap64(v);
  memcpy(&d, &v, 8);
  return d;
}

/* acc holds n valid bits, left aligned. Bits past n are real stream bits. */
typedef struct {
  const uint8_t *p, *end;
  uint64_t acc;
  int n;
} Bits;

static inline void refill(Bits *b) {
  if (b->end - b->p >= 8) {
    uint64_t v;
    memcpy(&v, b->p, 8);
    b->acc |= __builtin_bswap64(v) >> b->n;
    int k = (63 - b->n) >> 3;
    b->p += k;
    b->n += 8 * k;
  } else {
    /* The wide path may have left a partial byte here. OR is idempotent. */
    while (b->n <= 56 && b->p < b->end) {
      b->acc |= (uint64_t)*b->p++ << (56 - b->n);
      b->n += 8;
    }
  }
}

/* 0 <= k <= 32. Returns 0 when the stream is exhausted. */
static inline int take(Bits *b, int k, uint32_t *v) {
  if (b->n < k) {
    refill(b);
    if (b->n < k) return 0;
  }
  *v = k ? (uint32_t)(b->acc >> (64 - k)) : 0;
  b->acc <<= k;
  b->n -= k;
  return 1;
}

static int rice_row(const uint8_t *src, int64_t len, int32_t *out, int nx,
                    int block) {
  if (len < 4) return 1;
  uint32_t last = be32(src);
  Bits b = {src + 4, src + len, 0, 0};
  for (int i = 0; i < nx;) {
    int stop = i + block < nx ? i + block : nx;
    uint32_t code;
    if (!take(&b, 5, &code)) return 1;
    int fs = (int)code - 1;
    if (fs < 0) {
      for (; i < stop; i++) out[i] = (int32_t)last;
    } else if (fs < 25) {
      for (; i < stop; i++) {
        uint32_t zeros = 0, low;
        if (b.n < 32) refill(&b);
        for (;;) {
          int z = b.acc ? __builtin_clzll(b.acc) : 64;
          if (z < b.n) {
            zeros += z;
            b.acc = b.acc << z << 1;
            b.n -= z + 1;
            break;
          }
          zeros += b.n;
          b.acc = 0;
          b.n = 0;
          refill(&b);
          if (!b.n) return 1;
        }
        if (!take(&b, fs, &low)) return 1;
        uint32_t d = zeros << fs | low;
        last += (d >> 1) ^ (0u - (d & 1));
        out[i] = (int32_t)last;
      }
    } else if (fs == 25) {
      for (; i < stop; i++) {
        uint32_t d;
        if (!take(&b, 32, &d)) return 1;
        last += (d >> 1) ^ (0u - (d & 1));
        out[i] = (int32_t)last;
      }
    } else {
      return 1;
    }
  }
  return 0;
}

/* Astropy's arm64 build contracts this expression to a fused multiply-add. */
static void unquantize(const int32_t *in, float *out, int nx, int64_t row,
                       double scale, double zero) {
  int seed = (int)(row % RANDOMS);
  int next = (int)(randoms[seed] * 500);
  for (int i = 0; i < nx;) {
    int count = nx - i < RANDOMS - next ? nx - i : RANDOMS - next;
    const float *r = randoms + next;
    for (int j = 0; j < count; j++)
      out[i + j] = (float)fma((double)in[i + j] - r[j] + 0.5, scale, zero);
    i += count;
    next += count;
    if (next == RANDOMS) {
      seed = seed + 1 == RANDOMS ? 0 : seed + 1;
      next = (int)(randoms[seed] * 500);
    }
  }
}

static inline int word(const uint8_t *p, int64_t i) {
  return (int16_t)(p[2 * i] << 8 | p[2 * i + 1]);
}

/* IRAF pixel list. Only zero versus nonzero matters here. */
static int mask_row(const uint8_t *src, int64_t words, float *out, int nx) {
  if (words < 3) return 1;
  int64_t length, i;
  if (word(src, 2) > 0) {
    length = word(src, 2);
    i = 3;
  } else {
    if (words < 5) return 1;
    length = ((int64_t)word(src, 4) << 15) + word(src, 3);
    i = word(src, 1);
  }
  if (length < 0 || length > words || i < 3) return 1;
  int64_t x = 0;
  int value = 1;
  for (; i < length && x < nx; i++) {
    int w = word(src, i);
    if (w < 0) return 1;
    int op = w >> 12, data = w & 4095;
    int64_t stop = x + data;
    switch (op) {
      case 0:
        x = stop;
        break;
      case 1:
        if (++i >= length) return 1;
        value = word(src, i) * 4096 + data;
        break;
      case 2:
        value += data;
        break;
      case 3:
        value -= data;
        break;
      case 4:
        if (value)
          for (int64_t j = x; j < stop && j < nx; j++) out[j] = NAN;
        x = stop;
        break;
      case 5:
        if (value && data && stop <= nx) out[stop - 1] = NAN;
        x = stop;
        break;
      default:
        value += op == 6 ? data : -data;
        if (value) out[x] = NAN;
        x++;
    }
  }
  return 0;
}

/* Table rows hold big-endian (count, offset) descriptors, then for the image
 * the scale and zero doubles. A null mask means no masking. Only the window
 * x0 <= x < x1, y0 <= y < y1 is written, without gaps between its rows. */
int decode_window(const uint8_t *table, const uint8_t *heap, int64_t heap_size,
                  const uint8_t *mask_table, const uint8_t *mask_heap,
                  int64_t mask_size, int nx, int ny, int block, int64_t dither,
                  int x0, int x1, int y0, int y1, float *out) {
  int32_t row[8192];
  float line[8192];
  if (nx < 1 || nx > 8192 || block < 1 || dither < 1) return 1;
  if (x0 < 0 || x0 >= x1 || x1 > nx || y0 < 0 || y0 >= y1 || y1 > ny) return 1;
  for (int y = y0; y < y1; y++, out += x1 - x0) {
    const uint8_t *t = table + 24 * (int64_t)y;
    int64_t len = be32(t), at = be32(t + 4);
    if (len < 1 || at + len > heap_size) return 1;
    /* Rice rows can stop early. Their start is always needed. */
    if (rice_row(heap + at, len, row, x1, block)) return 1;
    unquantize(row, line, x1, y + dither - 1, be_double(t + 8),
               be_double(t + 16));
    if (mask_table) {
      const uint8_t *m = mask_table + 8 * (int64_t)y;
      len = be32(m);
      at = be32(m + 4);
      if (len < 1 || at + 2 * len > mask_size) return 1;
      if (mask_row(mask_heap + at, len, line, nx)) return 1;
    }
    memcpy(out, line + x0, (size_t)(x1 - x0) * sizeof(float));
  }
  return 0;
}

int decode_ccd(const uint8_t *table, const uint8_t *heap, int64_t heap_size,
               const uint8_t *mask_table, const uint8_t *mask_heap,
               int64_t mask_size, int nx, int ny, int block, int64_t dither,
               float *out) {
  return decode_window(table, heap, heap_size, mask_table, mask_heap, mask_size,
                       nx, ny, block, dither, 0, nx, 0, ny, out);
}
