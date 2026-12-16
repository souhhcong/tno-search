#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define TILE_SZ 256

typedef struct {
    int T, H, W, Nv;
    const float *psi;
    const float *phi;
    const float *dt;
    const float *vx;
    const float *vy;
    float min_phi;
    float *best_snr;
    int *best_vidx;
    float *best_flux;
    int n_tiles_x;
    int n_tiles_total;
    atomic_int *next_tile;
} WorkerCtx;

static void *worker_fn(void *arg) {
    WorkerCtx *c = (WorkerCtx *)arg;
    const int T = c->T;
    const int H = c->H;
    const int W = c->W;
    const int Nv = c->Nv;
    const size_t plane = (size_t)H * (size_t)W;

    float *acc_psi = (float *)malloc((size_t)TILE_SZ * TILE_SZ * sizeof(float));
    float *acc_phi = (float *)malloc((size_t)TILE_SZ * TILE_SZ * sizeof(float));
    int *dx = (int *)malloc((size_t)T * sizeof(int));
    int *dy = (int *)malloc((size_t)T * sizeof(int));

    for (;;) {
        int tid = atomic_fetch_add(c->next_tile, 1);
        if (tid >= c->n_tiles_total) break;

        int ty = tid / c->n_tiles_x;
        int tx = tid % c->n_tiles_x;
        int y0 = ty * TILE_SZ;
        int x0 = tx * TILE_SZ;
        int th = (y0 + TILE_SZ <= H) ? TILE_SZ : (H - y0);
        int tw = (x0 + TILE_SZ <= W) ? TILE_SZ : (W - x0);
        size_t tsize = (size_t)th * (size_t)tw;

        for (int v = 0; v < Nv; ++v) {
            float vxv = c->vx[v];
            float vyv = c->vy[v];
            for (int t = 0; t < T; ++t) {
                dx[t] = (int)lrintf(vxv * c->dt[t]);
                dy[t] = (int)lrintf(vyv * c->dt[t]);
            }

            memset(acc_psi, 0, tsize * sizeof(float));
            memset(acc_phi, 0, tsize * sizeof(float));

            for (int t = 0; t < T; ++t) {
                const float *p_t = c->psi + (size_t)t * plane;
                const float *q_t = c->phi + (size_t)t * plane;
                int sdy = dy[t];
                int sdx = dx[t];

                int ly0 = (y0 + sdy < 0) ? (-y0 - sdy) : 0;
                int ly1 = (y0 + th + sdy > H) ? (H - y0 - sdy) : th;
                int lx0 = (x0 + sdx < 0) ? (-x0 - sdx) : 0;
                int lx1 = (x0 + tw + sdx > W) ? (W - x0 - sdx) : tw;
                if (ly0 >= ly1 || lx0 >= lx1) continue;

                for (int ly = ly0; ly < ly1; ++ly) {
                    const float *src_p = p_t + (size_t)(y0 + ly + sdy) * W + (x0 + sdx);
                    const float *src_q = q_t + (size_t)(y0 + ly + sdy) * W + (x0 + sdx);
                    float *dst_p = acc_psi + (size_t)ly * tw;
                    float *dst_q = acc_phi + (size_t)ly * tw;
                    for (int lx = lx0; lx < lx1; ++lx) {
                        dst_p[lx] += src_p[lx];
                        dst_q[lx] += src_q[lx];
                    }
                }
            }

            float min_phi = c->min_phi;
            for (int ly = 0; ly < th; ++ly) {
                float *dst_p = acc_psi + (size_t)ly * tw;
                float *dst_q = acc_phi + (size_t)ly * tw;
                size_t row_off = (size_t)(y0 + ly) * W + x0;
                float *bsnr = c->best_snr + row_off;
                int *bvidx = c->best_vidx + row_off;
                float *bflux = c->best_flux + row_off;
                for (int lx = 0; lx < tw; ++lx) {
                    float q = dst_q[lx];
                    if (q >= min_phi) {
                        float p = dst_p[lx];
                        float snr = p / sqrtf(q);
                        if (snr > bsnr[lx]) {
                            bsnr[lx] = snr;
                            bvidx[lx] = v;
                            bflux[lx] = p / q;
                        }
                    }
                }
            }
        }
    }

    free(acc_psi);
    free(acc_phi);
    free(dx);
    free(dy);
    return NULL;
}

void shift_stack_tiles(
    int T, int H, int W,
    const float *psi, const float *phi, const float *dt,
    int Nv, const float *vx, const float *vy,
    float min_phi, int n_threads,
    float *best_snr, int *best_vidx, float *best_flux
) {
    if (n_threads < 1) n_threads = 1;
    size_t npix = (size_t)H * (size_t)W;
    for (size_t i = 0; i < npix; ++i) {
        best_snr[i] = -1e30f;
        best_vidx[i] = -1;
        best_flux[i] = 0.0f;
    }

    int n_tiles_x = (W + TILE_SZ - 1) / TILE_SZ;
    int n_tiles_y = (H + TILE_SZ - 1) / TILE_SZ;
    atomic_int next_tile;
    atomic_init(&next_tile, 0);

    WorkerCtx ctx = {
        .T = T, .H = H, .W = W, .Nv = Nv,
        .psi = psi, .phi = phi, .dt = dt,
        .vx = vx, .vy = vy, .min_phi = min_phi,
        .best_snr = best_snr, .best_vidx = best_vidx, .best_flux = best_flux,
        .n_tiles_x = n_tiles_x,
        .n_tiles_total = n_tiles_x * n_tiles_y,
        .next_tile = &next_tile
    };

    pthread_t *threads = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
    for (int i = 0; i < n_threads; ++i) {
        pthread_create(&threads[i], NULL, worker_fn, &ctx);
    }
    for (int i = 0; i < n_threads; ++i) {
        pthread_join(threads[i], NULL);
    }
    free(threads);
}
