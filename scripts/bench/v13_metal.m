#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int32_t n_seeds;
    int32_t seed_offset;
    int32_t n_nights;
    float s_hat_e;
    float s_hat_n;
    float p_hat_e;
    float p_hat_n;
    float slope_norm;
    float escape_const;
    float inv_min;
    float inv_max;
} LinkParamsFast;

typedef struct {
    uint32_t base_sm2;
    uint32_t w_sm2;
    uint32_t h_sm2;
    uint32_t season_bit;
    float par_ex_sm2;
    float dt_ex_sm2;
    float ox_sm2;
    float inv_pix_sm2;
    float par_ny_sm2;
    float dt_ny_sm2;
    float oy_sm2;

    uint32_t base_sm;
    uint32_t w_sm;
    uint32_t h_sm;
    float par_ex_sm;
    float dt_ex_sm;
    float ox_sm;
    float inv_pix_sm;
    float par_ny_sm;
    float dt_ny_sm;
    float oy_sm;

    uint32_t base_hi;
    uint32_t w_hi;
    uint32_t h_hi;
    int32_t season_id;
    float par_ex_hi;
    float dt_ex_hi;
    float ox_hi;
    float inv_pix_hi;
    float par_ny_hi;
    float dt_ny_hi;
    float oy_hi;
} NightFast;

typedef struct {
    float score;
    float rem_snr;
    float e0;
    float n0;
    float inv_d;
    float ve;
    float vn;
    int32_t n_val;
    int32_t n_seas;
} LinkResult;

static id<MTLDevice> g_gpu = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pack_pf = nil;
static id<MTLComputePipelineState> g_score_tiled = nil;
static id<MTLComputePipelineState> g_score_tiled_n8 = nil;
static id<MTLComputePipelineState> g_windows_pf = nil;
static id<MTLComputePipelineState> g_score_pruned = nil;
static id<MTLComputePipelineState> g_score_pruned_n8 = nil;
static id<MTLComputePipelineState> g_prep_pack_hi = nil;
static id<MTLComputePipelineState> g_ds_blur_h = nil;
static id<MTLComputePipelineState> g_blur_v_half2 = nil;
static id<MTLComputePipelineState> g_maxpool_2x = nil;
static id<MTLComputePipelineState> g_link_stage1a = nil;
static id<MTLComputePipelineState> g_link_stage1b = nil;
static id<MTLComputePipelineState> g_link_stage23 = nil;

static id<MTLComputePipelineState> make_pipe(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) { NSLog(@"Missing Metal function: %@", name); return nil; }
    id<MTLComputePipelineState> p = [g_gpu newComputePipelineStateWithFunction:fn error:&err];
    if (!p) { NSLog(@"Pipeline error (%@): %@", name, err); return nil; }
    return p;
}

int v13_setup(const char *source) {
    @autoreleasepool {
        g_gpu = MTLCreateSystemDefaultDevice();
        if (!g_gpu) return 1;
        NSError *error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [g_gpu newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                 options:options
                                                   error:&error];
        if (!lib) { NSLog(@"v13_metal compile error: %@", error); return 2; }
        g_pack_pf = make_pipe(lib, @"pack_pf");
        g_score_tiled = make_pipe(lib, @"score_dist_tiled");
        g_score_tiled_n8 = make_pipe(lib, @"score_dist_tiled_n8");
        g_windows_pf = make_pipe(lib, @"windows_pf_h4");
        g_score_pruned = make_pipe(lib, @"score_dist_pruned_h4");
        g_score_pruned_n8 = make_pipe(lib, @"score_dist_pruned_h4_n8");
        g_prep_pack_hi = make_pipe(lib, @"prep_pack_hi");
        g_ds_blur_h = make_pipe(lib, @"ds_blur_h");
        g_blur_v_half2 = make_pipe(lib, @"blur_v_half2");
        g_maxpool_2x = make_pipe(lib, @"maxpool_2x");
        g_link_stage1a = make_pipe(lib, @"link_stage1a");
        g_link_stage1b = make_pipe(lib, @"link_stage1b");
        g_link_stage23 = make_pipe(lib, @"link_stage23");
        g_queue = [g_gpu newCommandQueue];
        if (!g_pack_pf || !g_score_tiled || !g_score_tiled_n8 || !g_windows_pf ||
            !g_score_pruned || !g_score_pruned_n8 || !g_prep_pack_hi || !g_ds_blur_h ||
            !g_blur_v_half2 || !g_maxpool_2x ||
            !g_link_stage1a || !g_link_stage1b || !g_link_stage23 || !g_queue) {
            return 3;
        }
        return 0;
    }
}

int v13_device_name(char *buf, uint32_t len) {
    @autoreleasepool {
        if (!g_gpu || !buf || len == 0) return 1;
        const char *name = g_gpu.name.UTF8String;
        if (!name) return 2;
        strncpy(buf, name, len - 1);
        buf[len - 1] = '\0';
        return 0;
    }
}

int v13_scan_dist(
    const float *p, const float *f, size_t map_elems,
    const uint32_t *shifts, const float *bonus,
    uint32_t tracks, uint32_t nights, uint32_t stride, uint32_t width, uint32_t height,
    uint32_t batch,
    float *high, float *low, int32_t *hi, int32_t *lo
) {
    @autoreleasepool {
        if (!g_gpu || !g_queue) return 1;
        if (batch == 0 || tracks == 0 || width == 0 || height == 0) return 2;
        uint32_t pixels = width * height;
        uint32_t width4 = (width + 3u) / 4u;
        uint32_t pixels4 = height * width4;
        uint32_t cfg[5] = {stride, width, nights, height, width4};
        uint32_t n_elems = (uint32_t)map_elems;

        id<MTLBuffer> bp = [g_gpu newBufferWithBytes:p length:map_elems * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bf = [g_gpu newBufferWithBytes:f length:map_elems * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bpf = [g_gpu newBufferWithLength:map_elems * 2 * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bs = [g_gpu newBufferWithBytes:shifts length:(size_t)tracks * nights * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [g_gpu newBufferWithBytes:bonus length:(size_t)tracks * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bhigh = [g_gpu newBufferWithLength:(size_t)pixels * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> blow = [g_gpu newBufferWithLength:(size_t)pixels * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bhi = [g_gpu newBufferWithLength:(size_t)pixels * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> blo = [g_gpu newBufferWithLength:(size_t)pixels * sizeof(int32_t) options:MTLResourceStorageModeShared];
        if (!bp || !bf || !bpf || !bs || !bb || !bhigh || !blow || !bhi || !blo) return 3;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 4;

        /* 1. Pack (p, f) -> float2 pf on GPU */
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_pack_pf];
            [enc setBuffer:bp offset:0 atIndex:0];
            [enc setBuffer:bf offset:0 atIndex:1];
            [enc setBuffer:bpf offset:0 atIndex:2];
            [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(map_elems, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }

        /* 2. Batched tiled 4-pixel-per-thread scan in single command buffer */
        id<MTLComputePipelineState> pipe = (nights == 8u) ? g_score_tiled_n8 : g_score_tiled;
        NSUInteger n_tgs = (pixels4 + 127u) / 128u;
        for (uint32_t begin = 0; begin < tracks; begin += batch) {
            uint32_t end = begin + batch < tracks ? begin + batch : tracks;
            uint32_t range[2] = {begin, end};
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setBuffer:bpf offset:0 atIndex:0];
            [enc setBuffer:bs offset:0 atIndex:1];
            [enc setBuffer:bb offset:0 atIndex:2];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
            [enc setBuffer:bhigh offset:0 atIndex:4];
            [enc setBuffer:blow offset:0 atIndex:5];
            [enc setBuffer:bhi offset:0 atIndex:6];
            [enc setBuffer:blo offset:0 atIndex:7];
            [enc setBytes:range length:sizeof(range) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"v13_scan_dist error: %@", cmd.error);
            return 5;
        }
        memcpy(high, bhigh.contents, (size_t)pixels * sizeof(float));
        memcpy(low, blow.contents, (size_t)pixels * sizeof(float));
        memcpy(hi, bhi.contents, (size_t)pixels * sizeof(int32_t));
        memcpy(lo, blo.contents, (size_t)pixels * sizeof(int32_t));
        return 0;
    }
}

int v13_scan_dist_pruned(
    const float *p, const float *f, size_t map_elems,
    const uint32_t *shifts, const float *bonus,
    uint32_t tracks, uint32_t nights, uint32_t map_w, uint32_t map_h,
    uint32_t width, uint32_t height,
    uint32_t n_slabs, const uint32_t *slabs,
    uint32_t n_coarse, const void **lists, const size_t *sizes,
    const float *coarse_bon, const float *fine_bon, uint32_t n_fine,
    float least, uint32_t group_batch,
    float *high, float *low, int32_t *hi, int32_t *lo
) {
    @autoreleasepool {
        if (!g_gpu || !g_queue) return 1;
        uint32_t pixels = width * height;
        uint32_t cfg[4] = {map_w, width, nights, height};
        uint32_t n_elems = (uint32_t)map_elems;
        size_t slab_bytes = 8 * (size_t)map_w * (size_t)map_h; /* half4 = 8 bytes */

        id<MTLBuffer> bp = [g_gpu newBufferWithBytes:p length:map_elems * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bf = [g_gpu newBufferWithBytes:f length:map_elems * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bpf = [g_gpu newBufferWithLength:map_elems * 2 * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bs = [g_gpu newBufferWithBytes:shifts length:(size_t)tracks * nights * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [g_gpu newBufferWithBytes:bonus length:(size_t)tracks * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bwin = [g_gpu newBufferWithLength:slab_bytes * n_slabs options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bcb = [g_gpu newBufferWithBytes:coarse_bon length:(size_t)n_coarse * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bfb = [g_gpu newBufferWithBytes:fine_bon length:(size_t)n_fine * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bhigh = [g_gpu newBufferWithLength:(size_t)pixels * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> blow = [g_gpu newBufferWithLength:(size_t)pixels * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bhi = [g_gpu newBufferWithLength:(size_t)pixels * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> blo = [g_gpu newBufferWithLength:(size_t)pixels * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> extra[5];
        for (int i = 0; i < 5; ++i) {
            extra[i] = [g_gpu newBufferWithBytes:lists[i] length:sizes[i] options:MTLResourceStorageModeShared];
            if (!extra[i]) return 3;
        }
        if (!bp || !bf || !bpf || !bs || !bb || !bwin || !bcb || !bfb || !bhigh || !blow || !bhi || !blo) return 3;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 4;

        /* 1. Pack pf */
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_pack_pf];
            [enc setBuffer:bp offset:0 atIndex:0];
            [enc setBuffer:bf offset:0 atIndex:1];
            [enc setBuffer:bpf offset:0 atIndex:2];
            [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(map_elems, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        /* 2. Build all half4 window bound slabs in ONE encoder */
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_windows_pf];
            [enc setBuffer:bpf offset:0 atIndex:0];
            for (uint32_t k = 0; k < n_slabs; ++k) {
                uint32_t wcfg[4] = {map_w, map_h, slabs[2 * k + 1], slabs[2 * k]};
                [enc setBuffer:bwin offset:(size_t)k * slab_bytes atIndex:1];
                [enc setBytes:wcfg length:sizeof(wcfg) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)map_w * map_h, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
        }
        /* 3. Single-pass 2D 16x8 (four 8x4 SIMD tiles) pruned scan */
        (void)group_batch;
        {
            id<MTLComputePipelineState> pipe = (nights == 8u) ? g_score_pruned_n8 : g_score_pruned;
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setBuffer:bpf offset:0 atIndex:0];
            [enc setBuffer:bs offset:0 atIndex:1];
            [enc setBuffer:bb offset:0 atIndex:2];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
            [enc setBuffer:bhigh offset:0 atIndex:4];
            [enc setBuffer:blow offset:0 atIndex:5];
            [enc setBuffer:bhi offset:0 atIndex:6];
            [enc setBuffer:blo offset:0 atIndex:7];
            [enc setBytes:&n_coarse length:sizeof(n_coarse) atIndex:8];
            [enc setBuffer:bwin offset:0 atIndex:9];
            for (int i = 0; i < 5; ++i) [enc setBuffer:extra[i] offset:0 atIndex:10 + i];
            [enc setBuffer:bcb offset:0 atIndex:15];
            [enc setBuffer:bfb offset:0 atIndex:16];
            [enc setBytes:&least length:sizeof(least) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake((width + 15u) / 16u, (height + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"v13_scan_dist_pruned error: %@", cmd.error);
            return 5;
        }
        memcpy(high, bhigh.contents, (size_t)pixels * sizeof(float));
        memcpy(low, blow.contents, (size_t)pixels * sizeof(float));
        memcpy(hi, bhi.contents, (size_t)pixels * sizeof(int32_t));
        memcpy(lo, blo.contents, (size_t)pixels * sizeof(int32_t));
        return 0;
    }
}

int v13_link_seeds_raw(
    const LinkParamsFast *cfg,
    const float *seeds4,
    const NightFast *nights,
    float cap,
    const float *psi_0, const float *phi_0, uint32_t n0, uint32_t h0, uint32_t w0,
    const float *psi_1, const float *phi_1, uint32_t n1, uint32_t h1, uint32_t w1,
    const float *psi_2, const float *phi_2, uint32_t n2, uint32_t h2, uint32_t w2,
    LinkResult *out_results
) {
    @autoreleasepool {
        if (!g_gpu || !g_queue) return 1;
        if (!cfg || cfg->n_seeds <= 0) return 2;

        const float *psis[3] = {psi_0, psi_1, psi_2};
        const float *phis[3] = {phi_0, phi_1, phi_2};
        uint32_t ns[3] = {n0, n1, n2};
        uint32_t hs[3] = {h0, h1, h2};
        uint32_t ws[3] = {w0, w1, w2};
        uint32_t h_sm[3], w_sm[3], h_sm2[3], w_sm2[3];
        size_t off_hi[3], off_sm[3], off_sm2[3];
        size_t total_hi = 0, total_sm = 0, total_sm2 = 0;

        for (int l = 0; l < 3; ++l) {
            h_sm[l] = (hs[l] + 1u) / 2u;
            w_sm[l] = (ws[l] + 1u) / 2u;
            h_sm2[l] = (h_sm[l] + 1u) / 2u;
            w_sm2[l] = (w_sm[l] + 1u) / 2u;
            off_hi[l] = total_hi;
            off_sm[l] = total_sm;
            off_sm2[l] = total_sm2;
            total_hi += (size_t)ns[l] * hs[l] * ws[l];
            total_sm += (size_t)ns[l] * h_sm[l] * w_sm[l];
            total_sm2 += (size_t)ns[l] * h_sm2[l] * w_sm2[l];
        }

        id<MTLBuffer> b_seeds = [g_gpu newBufferWithBytes:seeds4 length:(size_t)cfg->n_seeds * 4 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nights = [g_gpu newBufferWithBytes:nights length:(size_t)cfg->n_nights * sizeof(NightFast) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pf_hi = [g_gpu newBufferWithLength:total_hi * 2 * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_tmp_sm = [g_gpu newBufferWithLength:total_sm * 2 * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_pf_sm = [g_gpu newBufferWithLength:total_sm * 2 * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_pf_sm2 = [g_gpu newBufferWithLength:total_sm2 * 2 * sizeof(uint16_t) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_res = [g_gpu newBufferWithLength:(size_t)cfg->n_seeds * sizeof(LinkResult) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_psi[3], b_phi[3];
        for (int l = 0; l < 3; ++l) {
            size_t elems = (size_t)ns[l] * hs[l] * ws[l];
            b_psi[l] = [g_gpu newBufferWithBytes:psis[l] length:elems * sizeof(float) options:MTLResourceStorageModeShared];
            b_phi[l] = [g_gpu newBufferWithBytes:phis[l] length:elems * sizeof(float) options:MTLResourceStorageModeShared];
            if (!b_psi[l] || !b_phi[l]) return 3;
        }
        if (!b_seeds || !b_nights || !b_pf_hi || !b_tmp_sm || !b_pf_sm || !b_pf_sm2 || !b_res) return 3;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 4;

        /* 1. Prepare + pack pf_hi + 1.0" blur (pf_sm) + 2.0" blur (pf_sm2) on GPU */
        for (int l = 0; l < 3; ++l) {
            uint32_t elems_hi = ns[l] * hs[l] * ws[l];
            uint32_t elems_sm = ns[l] * h_sm[l] * w_sm[l];
            uint32_t elems_sm2 = ns[l] * h_sm2[l] * w_sm2[l];
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:g_prep_pack_hi];
                [enc setBuffer:b_psi[l] offset:0 atIndex:0];
                [enc setBuffer:b_phi[l] offset:0 atIndex:1];
                [enc setBuffer:b_pf_hi offset:off_hi[l] * 2 * sizeof(float) atIndex:2];
                [enc setBytes:&elems_hi length:sizeof(elems_hi) atIndex:3];
                [enc setBytes:&cap length:sizeof(cap) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(elems_hi, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            {
                uint32_t hcfg[5] = {ns[l], hs[l], ws[l], h_sm[l], w_sm[l]};
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:g_ds_blur_h];
                [enc setBuffer:b_pf_hi offset:off_hi[l] * 2 * sizeof(float) atIndex:0];
                [enc setBuffer:b_tmp_sm offset:off_sm[l] * 2 * sizeof(float) atIndex:1];
                [enc setBytes:hcfg length:sizeof(hcfg) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(elems_sm, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            {
                uint32_t vcfg[3] = {ns[l], h_sm[l], w_sm[l]};
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:g_blur_v_half2];
                [enc setBuffer:b_tmp_sm offset:off_sm[l] * 2 * sizeof(float) atIndex:0];
                [enc setBuffer:b_pf_sm offset:off_sm[l] * 2 * sizeof(uint16_t) atIndex:1];
                [enc setBytes:vcfg length:sizeof(vcfg) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(elems_sm, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            {
                uint32_t m2cfg[5] = {ns[l], h_sm[l], w_sm[l], h_sm2[l], w_sm2[l]};
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:g_maxpool_2x];
                [enc setBuffer:b_pf_sm offset:off_sm[l] * 2 * sizeof(uint16_t) atIndex:0];
                [enc setBuffer:b_pf_sm2 offset:off_sm2[l] * 2 * sizeof(uint16_t) atIndex:1];
                [enc setBytes:m2cfg length:sizeof(m2cfg) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(elems_sm2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
        }

        id<MTLBuffer> b_top48 = [g_gpu newBufferWithLength:(size_t)cfg->n_seeds * 48 * 4 * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_n1a = [g_gpu newBufferWithLength:(size_t)cfg->n_seeds * sizeof(int32_t) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_top24 = [g_gpu newBufferWithLength:(size_t)cfg->n_seeds * 24 * 4 * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_n1b = [g_gpu newBufferWithLength:(size_t)cfg->n_seeds * sizeof(int32_t) options:MTLResourceStorageModePrivate];
        if (!b_top48 || !b_n1a || !b_top24 || !b_n1b) return 3;

        /* 2. 3-level pyramid: Stage 1A (2.0" max-pooled L2) -> Stage 1B (1.0") -> Stage 2/3 (0.5") */
        LinkParamsFast cfg_run = *cfg;
        cfg_run.seed_offset = 0;
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_link_stage1a];
            [enc setBytes:&cfg_run length:sizeof(LinkParamsFast) atIndex:0];
            [enc setBuffer:b_seeds offset:0 atIndex:1];
            [enc setBuffer:b_nights offset:0 atIndex:2];
            [enc setBuffer:b_pf_sm2 offset:0 atIndex:3];
            [enc setBuffer:b_top48 offset:0 atIndex:4];
            [enc setBuffer:b_n1a offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)cfg->n_seeds, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_link_stage1b];
            [enc setBytes:&cfg_run length:sizeof(LinkParamsFast) atIndex:0];
            [enc setBuffer:b_seeds offset:0 atIndex:1];
            [enc setBuffer:b_nights offset:0 atIndex:2];
            [enc setBuffer:b_pf_sm offset:0 atIndex:3];
            [enc setBuffer:b_top48 offset:0 atIndex:4];
            [enc setBuffer:b_n1a offset:0 atIndex:5];
            [enc setBuffer:b_top24 offset:0 atIndex:6];
            [enc setBuffer:b_n1b offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)cfg->n_seeds, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_link_stage23];
            [enc setBytes:&cfg_run length:sizeof(LinkParamsFast) atIndex:0];
            [enc setBuffer:b_seeds offset:0 atIndex:1];
            [enc setBuffer:b_nights offset:0 atIndex:2];
            [enc setBuffer:b_pf_hi offset:0 atIndex:3];
            [enc setBuffer:b_top24 offset:0 atIndex:4];
            [enc setBuffer:b_n1b offset:0 atIndex:5];
            [enc setBuffer:b_res offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)cfg->n_seeds, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }

        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"v13_link_seeds_raw error: %@", cmd.error);
            return 5;
        }
        memcpy(out_results, b_res.contents, (size_t)cfg->n_seeds * sizeof(LinkResult));
        return 0;
    }
}
