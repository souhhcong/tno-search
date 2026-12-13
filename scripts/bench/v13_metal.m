#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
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
    float cap;
    int32_t k0;
    int32_t k1;
    int32_t k2;
    int32_t n_anchor;
    int32_t n_inner;
} LinkParams4;

typedef struct {
    uint32_t base_sm4, w_sm4, h_sm4, season_bit;
    float par_ex_sm4, dt_ex_sm4, ox_sm4, inv_pix_sm4, par_ny_sm4, dt_ny_sm4, oy_sm4;
    uint32_t base_sm2, w_sm2, h_sm2;
    float par_ex_sm2, dt_ex_sm2, ox_sm2, inv_pix_sm2, par_ny_sm2, dt_ny_sm2, oy_sm2;
    uint32_t base_sm, w_sm, h_sm;
    float par_ex_sm, dt_ex_sm, ox_sm, inv_pix_sm, par_ny_sm, dt_ny_sm, oy_sm;
    uint32_t layer_id, nl_hi, w_hi, h_hi;
    int32_t season_id;
    float par_ex_hi, dt_ex_hi, ox_hi, inv_pix_hi, par_ny_hi, dt_ny_hi, oy_hi;
} Night4;

static id<MTLDevice> g_gpu = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pack_pf = nil;
static id<MTLComputePipelineState> g_score_tiled = nil;
static id<MTLComputePipelineState> g_score_tiled_n8 = nil;
static id<MTLComputePipelineState> g_windows_pf = nil;
static id<MTLComputePipelineState> g_score_pruned = nil;
static id<MTLComputePipelineState> g_score_pruned_n8 = nil;
static id<MTLComputePipelineState> g_score_pruned_pos = nil;
static id<MTLComputePipelineState> g_score_pruned_pos_n8 = nil;
static id<MTLComputePipelineState> g_score_pruned_pos_n5 = nil;
static id<MTLComputePipelineState> g_prep_crop_anchor = nil;
static id<MTLComputePipelineState> g_win_h_u8 = nil;
static id<MTLComputePipelineState> g_win_v_u8 = nil;
static id<MTLComputePipelineState> g_score_u8 = nil;
static id<MTLComputePipelineState> g_score_u8_n8 = nil;
static id<MTLComputePipelineState> g_score_u8_n5 = nil;
static id<MTLComputePipelineState> g_prep_pack_hi_ds = nil;

static void copy_parallel(void *dst, const void *src, size_t bytes);

static id<MTLBuffer> ensure_buf(id<MTLBuffer> __strong *slot, size_t bytes, MTLResourceOptions opts) {
    if (bytes == 0) bytes = 4;
    if (*slot && (*slot).length >= bytes) return *slot;
    *slot = [g_gpu newBufferWithLength:bytes options:opts];
    return *slot;
}

static id<MTLBuffer> wrap_or_copy(id<MTLBuffer> __strong *fallback_slot, const void *ptr, size_t bytes) {
    if (bytes == 0) bytes = 4;
    if (ptr && bytes >= 16384u && (((uintptr_t)ptr & 16383u) == 0u)) {
        size_t aligned = (bytes + 16383u) & ~(size_t)16383u;
        mach_vm_address_t cur = (mach_vm_address_t)(uintptr_t)ptr;
        mach_vm_address_t end = cur + (mach_vm_address_t)aligned;
        int mapped_ok = 1;
        while (cur < end) {
            mach_vm_address_t vaddr = cur;
            mach_vm_size_t vsize = 0;
            vm_region_basic_info_data_64_t info;
            mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
            mach_port_t obj = MACH_PORT_NULL;
            kern_return_t kr = mach_vm_region(
                mach_task_self(), &vaddr, &vsize, VM_REGION_BASIC_INFO_64,
                (vm_region_info_t)&info, &count, &obj
            );
            if (obj != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), obj);
            if (kr != KERN_SUCCESS || vaddr > cur || vsize == 0) {
                mapped_ok = 0;
                break;
            }
            cur = vaddr + vsize;
        }
        if (mapped_ok) {
            id<MTLBuffer> b = [g_gpu newBufferWithBytesNoCopy:(void *)ptr
                                                      length:aligned
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
            if (b) return b;
        }
    }
    id<MTLBuffer> b = ensure_buf(fallback_slot, bytes, MTLResourceStorageModeShared);
    if (b && ptr) copy_parallel(b.contents, ptr, bytes);
    return b;
}
static id<MTLComputePipelineState> g_ds_blur_h = nil;
static id<MTLComputePipelineState> g_blur_v_half2 = nil;
static id<MTLComputePipelineState> g_maxpool_2x = nil;
static id<MTLComputePipelineState> g_link_stage1a = nil;
static id<MTLComputePipelineState> g_link_stage1b = nil;
static id<MTLComputePipelineState> g_link_stage23 = nil;
static id<MTLComputePipelineState> g_prep_ds_blur_h_tiled = nil;
static id<MTLComputePipelineState> g_blur_v_tiled_half2 = nil;
static id<MTLComputePipelineState> g_maxpool_2x_3x3 = nil;
static id<MTLComputePipelineState> g_link_stage1ab = nil;
static id<MTLComputePipelineState> g_link_stage1b_fast = nil;
static id<MTLComputePipelineState> g_link_stage23_direct = nil;

static id<MTLComputePipelineState> make_pipe(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) { NSLog(@"Missing Metal function: %@", name); return nil; }
    id<MTLComputePipelineState> p = [g_gpu newComputePipelineStateWithFunction:fn error:&err];
    if (!p) { NSLog(@"Pipeline error (%@): %@", name, err); return nil; }
    return p;
}

/* Struct sizes, so the Python side can refuse to run on a layout mismatch. */
void v13_struct_sizes(uint32_t out[3]) {
    out[0] = sizeof(LinkParams4); out[1] = sizeof(Night4); out[2] = sizeof(LinkResult);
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
        g_score_pruned_pos = make_pipe(lib, @"score_dist_pruned_pos_h4");
        g_score_pruned_pos_n8 = make_pipe(lib, @"score_dist_pruned_pos_h4_n8");
        g_score_pruned_pos_n5 = make_pipe(lib, @"score_dist_pruned_pos_h4_n5");
        g_prep_crop_anchor = make_pipe(lib, @"prep_crop_anchor");
        g_win_h_u8 = make_pipe(lib, @"win_h_u8");
        g_win_v_u8 = make_pipe(lib, @"win_v_u8");
        g_score_u8 = make_pipe(lib, @"score_pruned_u8");
        g_score_u8_n8 = make_pipe(lib, @"score_pruned_u8_n8");
        g_score_u8_n5 = make_pipe(lib, @"score_pruned_u8_n5");
        g_prep_pack_hi_ds = make_pipe(lib, @"prep_pack_hi_ds");
        g_ds_blur_h = make_pipe(lib, @"ds_blur_h");
        g_blur_v_half2 = make_pipe(lib, @"blur_v_half2");
        g_maxpool_2x = make_pipe(lib, @"maxpool_2x");
        g_link_stage1a = make_pipe(lib, @"link_stage1a");
        g_link_stage1b = make_pipe(lib, @"link_stage1b");
        g_link_stage23 = make_pipe(lib, @"link_stage23");
        g_prep_ds_blur_h_tiled = make_pipe(lib, @"prep_ds_blur_h_tiled");
        g_blur_v_tiled_half2 = make_pipe(lib, @"blur_v_tiled_half2");
        g_maxpool_2x_3x3 = make_pipe(lib, @"maxpool_2x_3x3");
        g_link_stage1ab = make_pipe(lib, @"link_stage1ab");
        g_link_stage1b_fast = make_pipe(lib, @"link_stage1b_fast");
        g_link_stage23_direct = make_pipe(lib, @"link_stage23_direct");
        g_queue = [g_gpu newCommandQueue];
        if (!g_pack_pf || !g_score_tiled || !g_score_tiled_n8 || !g_windows_pf ||
            !g_score_pruned || !g_score_pruned_n8 || !g_score_pruned_pos ||
            !g_score_pruned_pos_n8 || !g_score_pruned_pos_n5 ||
            !g_prep_crop_anchor || !g_win_h_u8 || !g_win_v_u8 ||
            !g_score_u8 || !g_score_u8_n8 || !g_score_u8_n5 ||
            !g_prep_pack_hi_ds || !g_ds_blur_h ||
            !g_blur_v_half2 || !g_maxpool_2x ||
            !g_link_stage1a || !g_link_stage1b || !g_link_stage23 ||
            !g_prep_ds_blur_h_tiled || !g_blur_v_tiled_half2 ||
            !g_maxpool_2x_3x3 || !g_link_stage1ab || !g_link_stage1b_fast || !g_link_stage23_direct ||
            !g_queue) {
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

int v13_scan_dist_pruned_ex(
    const float *p, const float *f, size_t map_elems,
    const uint32_t *shifts, const float *bonus,
    uint32_t tracks, uint32_t nights, uint32_t map_w, uint32_t map_h,
    uint32_t width, uint32_t height,
    uint32_t n_slabs, const uint32_t *slabs,
    uint32_t n_coarse, const void **lists, const size_t *sizes,
    const float *coarse_bon, const float *fine_bon, uint32_t n_fine,
    float least, uint32_t group_batch, uint32_t positive_only,
    float *high, float *low, int32_t *hi, int32_t *lo
) {
    @autoreleasepool {
        if (!g_gpu || !g_queue) return 1;
        uint32_t pixels = width * height;
        uint32_t cfg[4] = {map_w, width, nights, height};
        uint32_t n_elems = (uint32_t)map_elems;
        size_t slab_bytes = 8 * (size_t)map_w * (size_t)map_h; /* half4 = 8 bytes */

        static id<MTLBuffer> s_bp = nil, s_bf = nil, s_bpf = nil, s_bs = nil, s_bb = nil;
        static id<MTLBuffer> s_bwin = nil, s_bcb = nil, s_bfb = nil;
        static id<MTLBuffer> s_bhigh = nil, s_blow = nil, s_bhi = nil, s_blo = nil;
        static id<MTLBuffer> s_extra[5] = {nil, nil, nil, nil, nil};

        id<MTLBuffer> bp = ensure_buf(&s_bp, map_elems * sizeof(float), MTLResourceStorageModeShared);
        id<MTLBuffer> bf = ensure_buf(&s_bf, map_elems * sizeof(float), MTLResourceStorageModeShared);
        id<MTLBuffer> bpf = ensure_buf(&s_bpf, map_elems * 2 * sizeof(float), MTLResourceStorageModePrivate);
        id<MTLBuffer> bs = ensure_buf(&s_bs, (size_t)tracks * nights * sizeof(uint32_t), MTLResourceStorageModeShared);
        id<MTLBuffer> bb = ensure_buf(&s_bb, (size_t)tracks * sizeof(float), MTLResourceStorageModeShared);
        id<MTLBuffer> bwin = ensure_buf(&s_bwin, slab_bytes * n_slabs, MTLResourceStorageModePrivate);
        id<MTLBuffer> bcb = ensure_buf(&s_bcb, (size_t)n_coarse * sizeof(float), MTLResourceStorageModeShared);
        id<MTLBuffer> bfb = ensure_buf(&s_bfb, (size_t)n_fine * sizeof(float), MTLResourceStorageModeShared);
        id<MTLBuffer> bhigh = ensure_buf(&s_bhigh, (size_t)pixels * sizeof(float), MTLResourceStorageModeShared);
        id<MTLBuffer> blow = positive_only ? nil : ensure_buf(&s_blow, (size_t)pixels * sizeof(float), MTLResourceStorageModeShared);
        id<MTLBuffer> bhi = ensure_buf(&s_bhi, (size_t)pixels * sizeof(int32_t), MTLResourceStorageModeShared);
        id<MTLBuffer> blo = positive_only ? nil : ensure_buf(&s_blo, (size_t)pixels * sizeof(int32_t), MTLResourceStorageModeShared);
        id<MTLBuffer> extra[5];
        for (int i = 0; i < 5; ++i) {
            extra[i] = ensure_buf(&s_extra[i], sizes[i], MTLResourceStorageModeShared);
            if (!extra[i]) return 3;
            memcpy(extra[i].contents, lists[i], sizes[i]);
        }
        if (!bp || !bf || !bpf || !bs || !bb || !bwin || !bcb || !bfb || !bhigh || !bhi) return 3;
        if (!positive_only && (!blow || !blo)) return 3;

        memcpy(bp.contents, p, map_elems * sizeof(float));
        memcpy(bf.contents, f, map_elems * sizeof(float));
        memcpy(bs.contents, shifts, (size_t)tracks * nights * sizeof(uint32_t));
        memcpy(bb.contents, bonus, (size_t)tracks * sizeof(float));
        memcpy(bcb.contents, coarse_bon, (size_t)n_coarse * sizeof(float));
        memcpy(bfb.contents, fine_bon, (size_t)n_fine * sizeof(float));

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
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (positive_only) {
                id<MTLComputePipelineState> pipe = (nights == 8u) ? g_score_pruned_pos_n8
                                                 : (nights == 5u) ? g_score_pruned_pos_n5
                                                 : g_score_pruned_pos;
                [enc setComputePipelineState:pipe];
                [enc setBuffer:bpf offset:0 atIndex:0];
                [enc setBuffer:bs offset:0 atIndex:1];
                [enc setBuffer:bb offset:0 atIndex:2];
                [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
                [enc setBuffer:bhigh offset:0 atIndex:4];
                [enc setBuffer:bhi offset:0 atIndex:5];
                [enc setBytes:&n_coarse length:sizeof(n_coarse) atIndex:6];
                [enc setBuffer:bwin offset:0 atIndex:7];
                for (int i = 0; i < 5; ++i) [enc setBuffer:extra[i] offset:0 atIndex:8 + i];
                [enc setBuffer:bcb offset:0 atIndex:13];
                [enc setBuffer:bfb offset:0 atIndex:14];
                [enc setBytes:&least length:sizeof(least) atIndex:15];
            } else {
                id<MTLComputePipelineState> pipe = (nights == 8u) ? g_score_pruned_n8 : g_score_pruned;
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
            }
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
        memcpy(hi, bhi.contents, (size_t)pixels * sizeof(int32_t));
        if (!positive_only) {
            memcpy(low, blow.contents, (size_t)pixels * sizeof(float));
            memcpy(lo, blo.contents, (size_t)pixels * sizeof(int32_t));
        }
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
    return v13_scan_dist_pruned_ex(
        p, f, map_elems, shifts, bonus, tracks, nights, map_w, map_h,
        width, height, n_slabs, slabs, n_coarse, lists, sizes,
        coarse_bon, fine_bon, n_fine, least, group_batch, 0u,
        high, low, hi, lo
    );
}

int v13_scan_anchor_u8(
    const float *psi, const float *phi, int32_t n_n, int32_t h_hi, int32_t w_hi,
    int32_t h_c, int32_t w_c, int32_t ox_s, int32_t oy_s, int32_t step, float cap,
    const uint32_t *shifts, uint32_t tracks, uint32_t width, uint32_t height,
    uint32_t n_slabs, const uint32_t *slabs,
    uint32_t n_coarse, const void **lists, const size_t *sizes,
    uint64_t group_id, float least, float *high, int32_t *hi
) {
    @autoreleasepool {
        if (!g_gpu || !g_queue) return 1;
        if (n_n <= 0 || h_c <= 0 || w_c <= 0 || width == 0 || height == 0 || tracks == 0) return 2;

        int32_t h_s = (h_hi + step - 1) / step;
        int32_t w_s = (w_hi + step - 1) / step;
        size_t in_bytes = (size_t)n_n * (size_t)h_hi * (size_t)w_hi * sizeof(float);
        size_t crop_elems = (size_t)n_n * (size_t)h_c * (size_t)w_c;
        size_t slab_bytes = 2 * (size_t)w_c * (size_t)h_c; /* uchar2 = 2 bytes */
        uint32_t pixels = width * height;

        static id<MTLBuffer> s_psi = nil, s_phi = nil, s_bpf = nil, s_bfmax = nil;
        static id<MTLBuffer> s_btmp = nil, s_bwin = nil, s_bs = nil, s_bh = nil, s_bhi = nil;
        static id<MTLBuffer> s_extra[5] = {nil, nil, nil, nil, nil};
        static uint64_t last_group_id = 0;

        id<MTLBuffer> b_psi = wrap_or_copy(&s_psi, psi, in_bytes);
        id<MTLBuffer> b_phi = wrap_or_copy(&s_phi, phi, in_bytes);
        id<MTLBuffer> b_pf = ensure_buf(&s_bpf, crop_elems * 2 * sizeof(float), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_fmax = ensure_buf(&s_bfmax, sizeof(uint32_t), MTLResourceStorageModeShared);
        id<MTLBuffer> b_tmp = ensure_buf(&s_btmp, slab_bytes, MTLResourceStorageModePrivate);
        id<MTLBuffer> b_win = ensure_buf(&s_bwin, slab_bytes * n_slabs, MTLResourceStorageModePrivate);
        size_t shifts_bytes = (size_t)tracks * (size_t)n_n * sizeof(uint32_t);
        int need_upload = (group_id == 0 || group_id != last_group_id || !s_bs || s_bs.length < shifts_bytes);
        for (int i = 0; i < 5; ++i) {
            if (!s_extra[i] || s_extra[i].length < sizes[i]) need_upload = 1;
        }
        id<MTLBuffer> b_s = ensure_buf(&s_bs, shifts_bytes, MTLResourceStorageModeShared);
        id<MTLBuffer> b_high = ensure_buf(&s_bh, (size_t)pixels * sizeof(float), MTLResourceStorageModeShared);
        id<MTLBuffer> b_hi = ensure_buf(&s_bhi, (size_t)pixels * sizeof(int32_t), MTLResourceStorageModeShared);
        if (!b_psi || !b_phi || !b_pf || !b_fmax || !b_tmp || !b_win || !b_s || !b_high || !b_hi) return 3;

        id<MTLBuffer> extra[5];
        for (int i = 0; i < 5; ++i) {
            extra[i] = ensure_buf(&s_extra[i], sizes[i], MTLResourceStorageModeShared);
            if (!extra[i]) return 3;
            if (need_upload) memcpy(extra[i].contents, lists[i], sizes[i]);
        }
        if (need_upload) {
            memcpy(b_s.contents, shifts, shifts_bytes);
            last_group_id = group_id;
        }
        memset(b_fmax.contents, 0, sizeof(uint32_t));

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 4;

        {
            int32_t pcfg[10] = {n_n, h_hi, w_hi, h_s, w_s, h_c, w_c, ox_s, oy_s, step};
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_prep_crop_anchor];
            [enc setBuffer:b_psi offset:0 atIndex:0];
            [enc setBuffer:b_phi offset:0 atIndex:1];
            [enc setBuffer:b_pf offset:0 atIndex:2];
            [enc setBuffer:b_fmax offset:0 atIndex:3];
            [enc setBytes:pcfg length:sizeof(pcfg) atIndex:4];
            [enc setBytes:&cap length:sizeof(cap) atIndex:5];
            [enc dispatchThreads:MTLSizeMake((uint32_t)w_c, (uint32_t)h_c, (uint32_t)n_n)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            for (uint32_t k = 0; k < n_slabs; ++k) {
                uint32_t wcfg[4] = {(uint32_t)w_c, (uint32_t)h_c, slabs[2 * k + 1], slabs[2 * k]};
                [enc setComputePipelineState:g_win_h_u8];
                [enc setBuffer:b_pf offset:0 atIndex:0];
                [enc setBuffer:b_tmp offset:0 atIndex:1];
                [enc setBuffer:b_fmax offset:0 atIndex:2];
                [enc setBytes:wcfg length:sizeof(wcfg) atIndex:3];
                [enc setBytes:&cap length:sizeof(cap) atIndex:4];
                [enc dispatchThreads:MTLSizeMake((uint32_t)w_c, (uint32_t)h_c, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                [enc setComputePipelineState:g_win_v_u8];
                [enc setBuffer:b_tmp offset:0 atIndex:0];
                [enc setBuffer:b_win offset:(size_t)k * slab_bytes atIndex:1];
                [enc setBytes:wcfg length:sizeof(wcfg) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((uint32_t)w_c, (uint32_t)h_c, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }
            [enc endEncoding];
        }
        {
            uint32_t scfg[4] = {(uint32_t)w_c, width, (uint32_t)n_n, height};
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            id<MTLComputePipelineState> pipe = (n_n == 8) ? g_score_u8_n8
                                             : (n_n == 5) ? g_score_u8_n5
                                             : g_score_u8;
            [enc setComputePipelineState:pipe];
            [enc setBuffer:b_pf offset:0 atIndex:0];
            [enc setBuffer:b_s offset:0 atIndex:1];
            [enc setBytes:scfg length:sizeof(scfg) atIndex:2];
            [enc setBuffer:b_high offset:0 atIndex:3];
            [enc setBuffer:b_hi offset:0 atIndex:4];
            [enc setBytes:&n_coarse length:sizeof(n_coarse) atIndex:5];
            [enc setBuffer:b_win offset:0 atIndex:6];
            for (int i = 0; i < 5; ++i) [enc setBuffer:extra[i] offset:0 atIndex:7 + i];
            [enc setBytes:&least length:sizeof(least) atIndex:12];
            [enc setBytes:&cap length:sizeof(cap) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake((width + 15u) / 16u, (height + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"v13_scan_anchor_u8 error: %@", cmd.error);
            return 5;
        }
        memcpy(high, b_high.contents, (size_t)pixels * sizeof(float));
        memcpy(hi, b_hi.contents, (size_t)pixels * sizeof(int32_t));
        return 0;
    }
}

static void copy_parallel(void *dst, const void *src, size_t bytes) {
    if (bytes < (1u << 20)) {
        memcpy(dst, src, bytes);
        return;
    }
    const size_t chunk = (size_t)4u << 20; /* 4 MB chunks */
    size_t n_chunks = (bytes + chunk - 1u) / chunk;
    char *d = (char *)dst;
    const char *s = (const char *)src;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        size_t off = i * chunk;
        size_t len = (off + chunk <= bytes) ? chunk : (bytes - off);
        memcpy(d + off, s + off, len);
    });
}

int v13_link_seeds_raw_ex(
    const LinkParamsFast *cfg,
    const float *seeds4,
    const NightFast *nights,
    float cap,
    const float *psi_0, const float *phi_0, uint32_t n0, uint32_t h0, uint32_t w0,
    const float *psi_1, const float *phi_1, uint32_t n1, uint32_t h1, uint32_t w1,
    const float *psi_2, const float *phi_2, uint32_t n2, uint32_t h2, uint32_t w2,
    uint32_t reuse_pyramid,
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

        static id<MTLBuffer> s_seeds = nil, s_nights = nil, s_pf_hi = nil, s_ds_sm = nil;
        static id<MTLBuffer> s_tmp_sm = nil, s_pf_sm = nil, s_pf_sm2 = nil, s_res = nil;
        static id<MTLBuffer> s_psi[3] = {nil, nil, nil}, s_phi[3] = {nil, nil, nil};
        static id<MTLBuffer> s_top48 = nil, s_n1a = nil, s_top24 = nil, s_n1b = nil;
        static uint32_t p_ns[3] = {0, 0, 0}, p_hs[3] = {0, 0, 0}, p_ws[3] = {0, 0, 0};
        static float p_cap = -1.0f;
        static int p_valid = 0;

        int can_reuse = (reuse_pyramid != 0u) && p_valid && (p_cap == cap);
        if (can_reuse) {
            for (int l = 0; l < 3; ++l) {
                if (p_ns[l] != ns[l] || p_hs[l] != hs[l] || p_ws[l] != ws[l]) {
                    can_reuse = 0;
                    break;
                }
            }
        }

        id<MTLBuffer> b_seeds = ensure_buf(&s_seeds, (size_t)cfg->n_seeds * 4 * sizeof(float), MTLResourceStorageModeShared);
        id<MTLBuffer> b_nights = ensure_buf(&s_nights, (size_t)cfg->n_nights * sizeof(NightFast), MTLResourceStorageModeShared);
        id<MTLBuffer> b_pf_hi = ensure_buf(&s_pf_hi, total_hi * 2 * sizeof(float), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_ds_sm = ensure_buf(&s_ds_sm, total_sm * 2 * sizeof(float), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_tmp_sm = ensure_buf(&s_tmp_sm, total_sm * 2 * sizeof(float), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_pf_sm = ensure_buf(&s_pf_sm, total_sm * 2 * sizeof(uint16_t), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_pf_sm2 = ensure_buf(&s_pf_sm2, total_sm2 * 2 * sizeof(uint16_t), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_res = ensure_buf(&s_res, (size_t)cfg->n_seeds * sizeof(LinkResult), MTLResourceStorageModeShared);
        if (!b_seeds || !b_nights || !b_pf_hi || !b_ds_sm || !b_tmp_sm || !b_pf_sm || !b_pf_sm2 || !b_res) return 3;

        memcpy(b_seeds.contents, seeds4, (size_t)cfg->n_seeds * 4 * sizeof(float));
        memcpy(b_nights.contents, nights, (size_t)cfg->n_nights * sizeof(NightFast));

        id<MTLBuffer> b_psi[3], b_phi[3];
        if (!can_reuse) {
            for (int l = 0; l < 3; ++l) {
                size_t bytes = (size_t)ns[l] * hs[l] * ws[l] * sizeof(float);
                b_psi[l] = ensure_buf(&s_psi[l], bytes, MTLResourceStorageModeShared);
                b_phi[l] = ensure_buf(&s_phi[l], bytes, MTLResourceStorageModeShared);
                if (!b_psi[l] || !b_phi[l]) return 3;
                copy_parallel(b_psi[l].contents, psis[l], bytes);
                copy_parallel(b_phi[l].contents, phis[l], bytes);
            }
        }

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 4;

        /* 1. Prepare + pack pf_hi + fused 2x downsample + 1.0" blur (pf_sm) + 2.0" blur (pf_sm2) on GPU */
        if (!can_reuse) {
            for (int l = 0; l < 3; ++l) {
                uint32_t elems_hi = ns[l] * hs[l] * ws[l];
                uint32_t elems_sm = ns[l] * h_sm[l] * w_sm[l];
                uint32_t elems_sm2 = ns[l] * h_sm2[l] * w_sm2[l];
                uint32_t hcfg[5] = {ns[l], hs[l], ws[l], h_sm[l], w_sm[l]};
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:g_prep_pack_hi_ds];
                    [enc setBuffer:b_psi[l] offset:0 atIndex:0];
                    [enc setBuffer:b_phi[l] offset:0 atIndex:1];
                    [enc setBuffer:b_pf_hi offset:off_hi[l] * 2 * sizeof(float) atIndex:2];
                    [enc setBuffer:b_ds_sm offset:off_sm[l] * 2 * sizeof(float) atIndex:3];
                    [enc setBytes:hcfg length:sizeof(hcfg) atIndex:4];
                    [enc setBytes:&cap length:sizeof(cap) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(elems_hi, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:g_ds_blur_h];
                    [enc setBuffer:b_ds_sm offset:off_sm[l] * 2 * sizeof(float) atIndex:0];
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
            for (int l = 0; l < 3; ++l) { p_ns[l] = ns[l]; p_hs[l] = hs[l]; p_ws[l] = ws[l]; }
            p_cap = cap;
            p_valid = 1;
        }

        id<MTLBuffer> b_top48 = ensure_buf(&s_top48, (size_t)cfg->n_seeds * 48 * 4 * sizeof(float), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_n1a = ensure_buf(&s_n1a, (size_t)cfg->n_seeds * sizeof(int32_t), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_top24 = ensure_buf(&s_top24, (size_t)cfg->n_seeds * 24 * 4 * sizeof(float), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_n1b = ensure_buf(&s_n1b, (size_t)cfg->n_seeds * sizeof(int32_t), MTLResourceStorageModePrivate);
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
    return v13_link_seeds_raw_ex(
        cfg, seeds4, nights, cap,
        psi_0, phi_0, n0, h0, w0,
        psi_1, phi_1, n1, h1, w1,
        psi_2, phi_2, n2, h2, w2,
        0u, out_results
    );
}

int v13_link_seeds_4stage(
    const LinkParams4 *cfg,
    const float *seeds4,
    const Night4 *nights,
    const float *psi_0, const float *phi_0, uint32_t n0, uint32_t h0, uint32_t w0,
    const float *psi_1, const float *phi_1, uint32_t n1, uint32_t h1, uint32_t w1,
    const float *psi_2, const float *phi_2, uint32_t n2, uint32_t h2, uint32_t w2,
    uint32_t reuse_pyramid,
    LinkResult *out_results
) {
    @autoreleasepool {
        if (!g_gpu || !g_queue) return 1;
        if (!cfg || cfg->n_seeds <= 0) return 2;

        const float *psis[3] = {psi_0, psi_1, psi_2};
        const float *phis[3] = {phi_0, phi_1, phi_2};
        uint32_t ns[3] = {n0, n1, n2}, hs[3] = {h0, h1, h2}, ws[3] = {w0, w1, w2};
        uint32_t h_sm[3], w_sm[3], h_sm2[3], w_sm2[3], h_sm4[3], w_sm4[3];
        size_t off_sm[3], off_sm2[3], off_sm4[3];
        size_t total_sm = 0, total_sm2 = 0, total_sm4 = 0;

        for (int l = 0; l < 3; ++l) {
            h_sm[l] = (hs[l] + 1u) / 2u; w_sm[l] = (ws[l] + 1u) / 2u;
            h_sm2[l] = (h_sm[l] + 1u) / 2u; w_sm2[l] = (w_sm[l] + 1u) / 2u;
            h_sm4[l] = (h_sm2[l] + 1u) / 2u; w_sm4[l] = (w_sm2[l] + 1u) / 2u;
            off_sm[l] = total_sm; off_sm2[l] = total_sm2; off_sm4[l] = total_sm4;
            total_sm += (size_t)ns[l] * h_sm[l] * w_sm[l];
            total_sm2 += (size_t)ns[l] * h_sm2[l] * w_sm2[l];
            total_sm4 += (size_t)ns[l] * h_sm4[l] * w_sm4[l];
        }

        static id<MTLBuffer> s_seeds = nil, s_nights = nil, s_tmp = nil, s_sm = nil, s_sm24 = nil, s_res = nil;
        static id<MTLBuffer> s_psi[3] = {nil, nil, nil}, s_phi[3] = {nil, nil, nil};
        static id<MTLBuffer> s_t1 = nil, s_n1 = nil, s_t2 = nil, s_n2 = nil;
        static uint32_t p_ns[3] = {0, 0, 0}, p_hs[3] = {0, 0, 0}, p_ws[3] = {0, 0, 0};
        static float p_cap = -1.0f;
        static int p_valid = 0;

        int can_reuse = (reuse_pyramid != 0u) && p_valid && (p_cap == cfg->cap);
        if (can_reuse) {
            for (int l = 0; l < 3; ++l) {
                if (p_ns[l] != ns[l] || p_hs[l] != hs[l] || p_ws[l] != ws[l]) {
                    can_reuse = 0;
                    break;
                }
            }
        }

        id<MTLBuffer> b_seeds = ensure_buf(&s_seeds, (size_t)cfg->n_seeds * 4 * sizeof(float), MTLResourceStorageModeShared);
        id<MTLBuffer> b_nights = ensure_buf(&s_nights, (size_t)cfg->n_nights * sizeof(Night4), MTLResourceStorageModeShared);
        id<MTLBuffer> b_tmp = ensure_buf(&s_tmp, total_sm * 2 * sizeof(uint16_t), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_sm = ensure_buf(&s_sm, total_sm * 2 * sizeof(uint16_t), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_sm24 = ensure_buf(&s_sm24, (total_sm2 + total_sm4) * 2 * sizeof(uint16_t), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_res = ensure_buf(&s_res, (size_t)cfg->n_seeds * sizeof(LinkResult), MTLResourceStorageModeShared);
        if (!b_seeds || !b_nights || !b_tmp || !b_sm || !b_sm24 || !b_res) return 3;

        memcpy(b_seeds.contents, seeds4, (size_t)cfg->n_seeds * 4 * sizeof(float));
        memcpy(b_nights.contents, nights, (size_t)cfg->n_nights * sizeof(Night4));

        id<MTLBuffer> b_psi[3], b_phi[3];
        for (int l = 0; l < 3; ++l) {
            size_t bytes = (size_t)ns[l] * hs[l] * ws[l] * sizeof(float);
            b_psi[l] = wrap_or_copy(&s_psi[l], psis[l], bytes);
            b_phi[l] = wrap_or_copy(&s_phi[l], phis[l], bytes);
            if (!b_psi[l] || !b_phi[l]) return 3;
        }

        int k1 = (cfg->k1 > 48) ? 48 : cfg->k1;
        int k2 = (cfg->k2 > 24) ? 24 : cfg->k2;
        id<MTLBuffer> b_t1 = ensure_buf(&s_t1, (size_t)cfg->n_seeds * (size_t)k1 * 4 * sizeof(float), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_n1 = ensure_buf(&s_n1, (size_t)cfg->n_seeds * sizeof(int32_t), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_t2 = ensure_buf(&s_t2, (size_t)cfg->n_seeds * (size_t)k2 * 4 * sizeof(float), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_n2 = ensure_buf(&s_n2, (size_t)cfg->n_seeds * sizeof(int32_t), MTLResourceStorageModePrivate);
        if (!b_t1 || !b_n1 || !b_t2 || !b_n2) return 3;

        const int timing = getenv("V13_TIMING") != NULL; /* development aid: per-stage GPU times */
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 4;
#define LINK_SPLIT(label) if (timing) { [cmd commit]; [cmd waitUntilCompleted]; \
            NSLog(@"link %s %.1f ms%s", label, (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3, cmd.status == MTLCommandBufferStatusCompleted ? "" : " FAILED"); cmd = [g_queue commandBuffer]; }

        if (!can_reuse) {
            for (int l = 0; l < 3; ++l) {
                uint32_t hcfg[5] = {ns[l], hs[l], ws[l], h_sm[l], w_sm[l]};
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:g_prep_ds_blur_h_tiled];
                    [enc setBuffer:b_psi[l] offset:0 atIndex:0];
                    [enc setBuffer:b_phi[l] offset:0 atIndex:1];
                    [enc setBuffer:b_tmp offset:off_sm[l] * 2 * sizeof(uint16_t) atIndex:2];
                    [enc setBytes:hcfg length:sizeof(hcfg) atIndex:3];
                    [enc setBytes:&cfg->cap length:sizeof(cfg->cap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((w_sm[l] + 127u) / 128u, h_sm[l], ns[l])
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                }
                {
                    uint32_t vcfg[3] = {ns[l], h_sm[l], w_sm[l]};
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:g_blur_v_tiled_half2];
                    [enc setBuffer:b_tmp offset:off_sm[l] * 2 * sizeof(uint16_t) atIndex:0];
                    [enc setBuffer:b_sm offset:off_sm[l] * 2 * sizeof(uint16_t) atIndex:1];
                    [enc setBytes:vcfg length:sizeof(vcfg) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((w_sm[l] + 15u) / 16u, (h_sm[l] + 15u) / 16u, ns[l])
                        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [enc endEncoding];
                }
                {
                    uint32_t m1[5] = {ns[l], h_sm[l], w_sm[l], h_sm2[l], w_sm2[l]};
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:g_maxpool_2x_3x3];
                    [enc setBuffer:b_sm offset:off_sm[l] * 2 * sizeof(uint16_t) atIndex:0];
                    [enc setBuffer:b_sm24 offset:off_sm2[l] * 2 * sizeof(uint16_t) atIndex:1];
                    [enc setBytes:m1 length:sizeof(m1) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(w_sm2[l], h_sm2[l], ns[l])
                        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [enc endEncoding];
                }
                {
                    uint32_t m2[5] = {ns[l], h_sm2[l], w_sm2[l], h_sm4[l], w_sm4[l]};
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:g_maxpool_2x_3x3];
                    [enc setBuffer:b_sm24 offset:off_sm2[l] * 2 * sizeof(uint16_t) atIndex:0];
                    [enc setBuffer:b_sm24 offset:(total_sm2 + off_sm4[l]) * 2 * sizeof(uint16_t) atIndex:1];
                    [enc setBytes:m2 length:sizeof(m2) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(w_sm4[l], h_sm4[l], ns[l])
                        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [enc endEncoding];
                }
            }
            for (int l = 0; l < 3; ++l) { p_ns[l] = ns[l]; p_hs[l] = hs[l]; p_ws[l] = ws[l]; }
            p_cap = cfg->cap;
            p_valid = 1;
        }

        LinkParams4 cfg_run = *cfg;
        cfg_run.seed_offset = 0;
        LINK_SPLIT("pyramid");
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_link_stage1ab];
            [enc setBytes:&cfg_run length:sizeof(LinkParams4) atIndex:0];
            [enc setBuffer:b_seeds offset:0 atIndex:1];
            [enc setBuffer:b_nights offset:0 atIndex:2];
            [enc setBuffer:b_sm24 offset:0 atIndex:3];
            [enc setBuffer:b_t1 offset:0 atIndex:4];
            [enc setBuffer:b_n1 offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)cfg->n_seeds, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        LINK_SPLIT("stage1ab");
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_link_stage1b_fast];
            [enc setBytes:&cfg_run length:sizeof(LinkParams4) atIndex:0];
            [enc setBuffer:b_seeds offset:0 atIndex:1];
            [enc setBuffer:b_nights offset:0 atIndex:2];
            [enc setBuffer:b_sm offset:0 atIndex:3];
            [enc setBuffer:b_t1 offset:0 atIndex:4];
            [enc setBuffer:b_n1 offset:0 atIndex:5];
            [enc setBuffer:b_t2 offset:0 atIndex:6];
            [enc setBuffer:b_n2 offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)cfg->n_seeds, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        LINK_SPLIT("stage1b");
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_link_stage23_direct];
            [enc setBytes:&cfg_run length:sizeof(LinkParams4) atIndex:0];
            [enc setBuffer:b_seeds offset:0 atIndex:1];
            [enc setBuffer:b_nights offset:0 atIndex:2];
            [enc setBuffer:b_psi[0] offset:0 atIndex:3]; [enc setBuffer:b_phi[0] offset:0 atIndex:4];
            [enc setBuffer:b_psi[1] offset:0 atIndex:5]; [enc setBuffer:b_phi[1] offset:0 atIndex:6];
            [enc setBuffer:b_psi[2] offset:0 atIndex:7]; [enc setBuffer:b_phi[2] offset:0 atIndex:8];
            [enc setBuffer:b_t2 offset:0 atIndex:9];
            [enc setBuffer:b_n2 offset:0 atIndex:10];
            [enc setBuffer:b_res offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)cfg->n_seeds, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }

        [cmd commit];
        [cmd waitUntilCompleted];
        if (timing) NSLog(@"link stage23 %.1f ms", (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3);
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"v13_link_seeds_4stage error: %@", cmd.error);
            return 5;
        }
        memcpy(out_results, b_res.contents, (size_t)cfg->n_seeds * sizeof(LinkResult));
        return 0;
    }
}
