#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <stdatomic.h>
#include <mach/mach_vm.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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
    int32_t min_seas;
    int32_t min_nights_2s;
    float pen_2s;
    float dist_pen_k;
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
static id<MTLLibrary> g_lib = nil;
static id<MTLComputePipelineState> g_prep_ds_blur_h_tiled = nil;
static id<MTLComputePipelineState> g_blur_v_tiled_half2 = nil;
static id<MTLComputePipelineState> g_maxpool_2x_3x3 = nil;
static id<MTLComputePipelineState> g_link_stage1ab = nil;
static id<MTLComputePipelineState> g_link_stage1b_fast = nil;
static id<MTLComputePipelineState> g_link_stage23_direct = nil;
static id<MTLComputePipelineState> g_prep_crop_anchor = nil, g_crop_packed = nil;
static id<MTLComputePipelineState> g_win_h_u8 = nil;
static id<MTLComputePipelineState> g_win_v_u8 = nil;
static id<MTLComputePipelineState> g_win_h_s2 = nil, g_win_v_s2 = nil; /* v23 */
static id<MTLComputePipelineState> g_score_u8_cache[25] = {nil};

/* Optional GPU time per linker stage, for profiling only: V17_STAGE_TIMES=1 commits each stage in its own
 * command buffer, which changes no result. Order: pyramid, stage 1ab, stage 1b, stage 2/3. */
static double g_stage_ms[4] = {0, 0, 0, 0};
static int g_stage_prof = -1;

static double g_anchor_ms[3] = {0, 0, 0}; /* anchor scan: crop, window slabs, scoring */

void v17_stage_times(double out[7]) {
    for (int i = 0; i < 4; ++i) out[i] = g_stage_ms[i];
    for (int i = 0; i < 3; ++i) out[4 + i] = g_anchor_ms[i];
}

static id<MTLCommandBuffer> anchor_split(id<MTLCommandBuffer> cmd, int idx) {
    if (g_stage_prof <= 0) return cmd;
    [cmd commit];
    [cmd waitUntilCompleted];
    g_anchor_ms[idx] += 1000.0 * (cmd.GPUEndTime - cmd.GPUStartTime);
    return [g_queue commandBuffer];
}

static id<MTLCommandBuffer> stage_split(id<MTLCommandBuffer> cmd, int idx) {
    /* With profiling on, finish the work encoded so far as stage idx and start a new buffer. */
    if (g_stage_prof <= 0) return cmd;
    [cmd commit];
    [cmd waitUntilCompleted];
    g_stage_ms[idx] += 1000.0 * (cmd.GPUEndTime - cmd.GPUStartTime);
    return [g_queue commandBuffer];
}

/* Wrappers of the caller's maps, kept only within one control batch (v17_release_maps ends it). */
static id<MTLBuffer> g_link_wrap_psi[3] = {nil, nil, nil}, g_link_wrap_phi[3] = {nil, nil, nil};
static const void *g_link_wrap_ptr[6] = {0, 0, 0, 0, 0, 0};
static size_t g_link_wrap_bytes[3] = {0, 0, 0};
static id<MTLBuffer> g_anchor_wrap_psi = nil, g_anchor_wrap_phi = nil;
static const void *g_anchor_wrap_ptr[2] = {0, 0};
static size_t g_anchor_wrap_bytes = 0;
static uint64_t g_anchor_wrap_token = 0;

void v17_release_maps(void) {
    @autoreleasepool {
        for (int l = 0; l < 3; ++l) { g_link_wrap_psi[l] = nil; g_link_wrap_phi[l] = nil; g_link_wrap_bytes[l] = 0; }
        for (int i = 0; i < 6; ++i) g_link_wrap_ptr[i] = 0;
        g_anchor_wrap_psi = nil; g_anchor_wrap_phi = nil;
        g_anchor_wrap_ptr[0] = g_anchor_wrap_ptr[1] = 0;
        g_anchor_wrap_bytes = 0;
        g_anchor_wrap_token = 0;
    }
}

static void copy_parallel(void *dst, const void *src, size_t bytes) {
    if (bytes < (1u << 20)) {
        memcpy(dst, src, bytes);
        return;
    }
    const size_t chunk = (size_t)4u << 20;
    size_t n_chunks = (bytes + chunk - 1u) / chunk;
    char *d = (char *)dst;
    const char *s = (const char *)src;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        size_t off = i * chunk;
        size_t len = (off + chunk <= bytes) ? chunk : (bytes - off);
        memcpy(d + off, s + off, len);
    });
}

static id<MTLBuffer> ensure_buf(id<MTLBuffer> __strong *slot, size_t bytes, MTLResourceOptions opts) {
    if (bytes == 0) bytes = 4;
    if (*slot && (*slot).length >= bytes) return *slot;
    *slot = [g_gpu newBufferWithLength:bytes options:opts];
    return *slot;
}

static id<MTLBuffer> wrap_or_copy(id<MTLBuffer> __strong *fallback_slot, const void *ptr, size_t bytes) {
    if (bytes == 0) {
        return ensure_buf(fallback_slot, 16, MTLResourceStorageModeShared);
    }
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

static id<MTLComputePipelineState> make_pipe(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) { NSLog(@"Missing Metal function: %@", name); return nil; }
    id<MTLComputePipelineState> p = [g_gpu newComputePipelineStateWithFunction:fn error:&err];
    if (!p) { NSLog(@"Pipeline error (%@): %@", name, err); return nil; }
    return p;
}

void v17_struct_sizes(uint32_t out[3]) {
    out[0] = sizeof(LinkParams4); out[1] = sizeof(Night4); out[2] = sizeof(LinkResult);
}

int v17_setup(const char *source) {
    @autoreleasepool {
        g_gpu = MTLCreateSystemDefaultDevice();
        if (!g_gpu) return 1;
        NSError *error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [g_gpu newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                 options:options
                                                   error:&error];
        if (!lib) { NSLog(@"v17_metal compile error: %@", error); return 2; }
        g_lib = lib;
        g_prep_ds_blur_h_tiled = make_pipe(lib, @"prep_ds_blur_h_tiled");
        g_blur_v_tiled_half2 = make_pipe(lib, @"blur_v_tiled_half2");
        g_maxpool_2x_3x3 = make_pipe(lib, @"maxpool_2x_3x3");
        g_link_stage1ab = make_pipe(lib, @"link_stage1ab");
        g_link_stage1b_fast = make_pipe(lib, @"link_stage1b_fast");
        g_link_stage23_direct = make_pipe(lib, @"link_stage23_direct");
        g_prep_crop_anchor = make_pipe(lib, @"prep_crop_anchor");
        g_crop_packed = make_pipe(lib, @"crop_packed");
        g_win_h_u8 = make_pipe(lib, @"win_h_u8");
        g_win_v_u8 = make_pipe(lib, @"win_v_u8");
        g_win_h_s2 = make_pipe(lib, @"win_h_s2");
        g_win_v_s2 = make_pipe(lib, @"win_v_s2");
        for (int i = 0; i <= 24; ++i) g_score_u8_cache[i] = nil;
        g_queue = [g_gpu newCommandQueue];
        if (!g_prep_ds_blur_h_tiled || !g_blur_v_tiled_half2 ||
            !g_maxpool_2x_3x3 || !g_link_stage1ab || !g_link_stage1b_fast || !g_link_stage23_direct ||
            !g_prep_crop_anchor || !g_crop_packed || !g_win_h_u8 || !g_win_v_u8 || !g_win_h_s2 || !g_win_v_s2 ||
            !g_queue) {
            return 3;
        }
        return 0;
    }
}

int v17_link_seeds_4stage(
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

        /* The maps are immutable while the pyramid is reused (same live batch, see link_seeds_gpu), so the
         * wrappers made for its first call stay valid until v17_release_maps or the next rebuild. */
        id<MTLBuffer> b_psi[3], b_phi[3];
        for (int l = 0; l < 3; ++l) {
            size_t bytes = (size_t)ns[l] * hs[l] * ws[l] * sizeof(float);
            if (can_reuse && g_link_wrap_psi[l] && g_link_wrap_phi[l] && g_link_wrap_ptr[2 * l] == psis[l] &&
                g_link_wrap_ptr[2 * l + 1] == phis[l] && g_link_wrap_bytes[l] == bytes) {
                b_psi[l] = g_link_wrap_psi[l];
                b_phi[l] = g_link_wrap_phi[l];
                continue;
            }
            b_psi[l] = wrap_or_copy(&s_psi[l], psis[l], bytes);
            b_phi[l] = wrap_or_copy(&s_phi[l], phis[l], bytes);
            if (!b_psi[l] || !b_phi[l]) return 3;
            g_link_wrap_psi[l] = b_psi[l];
            g_link_wrap_phi[l] = b_phi[l];
            g_link_wrap_ptr[2 * l] = psis[l];
            g_link_wrap_ptr[2 * l + 1] = phis[l];
            g_link_wrap_bytes[l] = bytes;
        }

        int k1 = (cfg->k1 > 48) ? 48 : cfg->k1;
        int k2 = (cfg->k2 > 24) ? 24 : cfg->k2;
        id<MTLBuffer> b_t1 = ensure_buf(&s_t1, (size_t)cfg->n_seeds * (size_t)k1 * 4 * sizeof(float), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_n1 = ensure_buf(&s_n1, (size_t)cfg->n_seeds * sizeof(int32_t), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_t2 = ensure_buf(&s_t2, (size_t)cfg->n_seeds * (size_t)k2 * 4 * sizeof(float), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_n2 = ensure_buf(&s_n2, (size_t)cfg->n_seeds * sizeof(int32_t), MTLResourceStorageModePrivate);
        if (!b_t1 || !b_n1 || !b_t2 || !b_n2) return 3;

        if (g_stage_prof < 0) g_stage_prof = getenv("V17_STAGE_TIMES") ? 1 : 0;
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 4;

        if (!can_reuse) {
            for (int l = 0; l < 3; ++l) {
                if (ns[l] == 0u) continue;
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
            cmd = stage_split(cmd, 0);
        }

        LinkParams4 cfg_run = *cfg;
        cfg_run.seed_offset = 0;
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
        cmd = stage_split(cmd, 1);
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
        cmd = stage_split(cmd, 2);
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
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"v17_link_seeds_4stage error: %@", cmd.error);
            return 5;
        }
        if (g_stage_prof > 0) g_stage_ms[3] += 1000.0 * (cmd.GPUEndTime - cmd.GPUStartTime);
        memcpy(out_results, b_res.contents, (size_t)cfg->n_seeds * sizeof(LinkResult));
        return 0;
    }
}

static id<MTLComputePipelineState> get_score_u8_pipe(uint32_t nights) {
    if (nights < 1u || nights > 24u || !g_lib || !g_gpu) return nil;
    if (g_score_u8_cache[nights]) return g_score_u8_cache[nights];
    MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
    [fcv setConstantValue:&nights type:MTLDataTypeUInt atIndex:0];
    NSError *err = nil;
    id<MTLFunction> fn = [g_lib newFunctionWithName:@"score_pruned_u8_k" constantValues:fcv error:&err];
    if (!fn) {
        NSLog(@"v17_metal function constant error (nights=%u): %@", nights, err);
        return nil;
    }
    id<MTLComputePipelineState> pipe = [g_gpu newComputePipelineStateWithFunction:fn error:&err];
    if (!pipe) {
        NSLog(@"v17_metal pipeline error (nights=%u): %@", nights, err);
        return nil;
    }
    g_score_u8_cache[nights] = pipe;
    return pipe;
}

/* packed: half2 (psi, phi) maps already on the GPU, capped and cut to the scan grid. They replace psi and phi. */
static int scan_anchor(
    id<MTLBuffer> packed, const float *psi, const float *phi, const uint32_t *perm, uint64_t map_token,
    int32_t n_n, int32_t h_hi, int32_t w_hi,
    int32_t h_c, int32_t w_c, int32_t ox_s, int32_t oy_s, int32_t step, float cap,
    const uint32_t *shifts, uint32_t tracks, uint32_t width, uint32_t height,
    uint32_t n_slabs, const uint32_t *slabs,
    uint32_t n_coarse, const void **lists, const size_t *sizes,
    uint64_t group_id, float least, float *high, int32_t *hi
) {
    @autoreleasepool {
        if (!g_gpu || !g_queue) return 1;
        if (n_n <= 0 || n_n > 24 || h_c <= 0 || w_c <= 0 || width == 0 || height == 0 || tracks == 0) return 2;

        id<MTLComputePipelineState> score_pipe = get_score_u8_pipe((uint32_t)n_n);
        if (!score_pipe) return 2;

        int32_t h_s = (h_hi + step - 1) / step;
        int32_t w_s = (w_hi + step - 1) / step;
        size_t in_bytes = (size_t)n_n * (size_t)h_hi * (size_t)w_hi * sizeof(float);
        size_t crop_elems = (size_t)n_n * (size_t)h_c * (size_t)w_c;
        size_t slab_bytes = 2 * (size_t)w_c * (size_t)h_c; /* uchar2 = 2 bytes */
        uint32_t pixels = width * height;

        static id<MTLBuffer> s_psi = nil, s_phi = nil, s_bpf = nil, s_bfmax = nil;
        static id<MTLBuffer> s_btmp = nil, s_bwin = nil, s_bwins = nil, s_bs = nil, s_bh = nil, s_bhi = nil;
        static id<MTLBuffer> s_extra[5] = {nil, nil, nil, nil, nil};
        static uint64_t last_group_id = 0;

        /* map_token != 0 names one live control batch whose source maps never change (linker_gpu.py). */
        id<MTLBuffer> b_psi, b_phi;
        if (packed) {
            b_psi = b_phi = packed;
        } else if (map_token != 0 && map_token == g_anchor_wrap_token && g_anchor_wrap_psi && g_anchor_wrap_phi &&
            g_anchor_wrap_ptr[0] == psi && g_anchor_wrap_ptr[1] == phi && g_anchor_wrap_bytes == in_bytes) {
            b_psi = g_anchor_wrap_psi;
            b_phi = g_anchor_wrap_phi;
        } else {
            b_psi = wrap_or_copy(&s_psi, psi, in_bytes);
            b_phi = wrap_or_copy(&s_phi, phi, in_bytes);
            g_anchor_wrap_token = 0;
            g_anchor_wrap_psi = nil;
            g_anchor_wrap_phi = nil;
            if (map_token != 0 && b_psi && b_phi) {
                g_anchor_wrap_psi = b_psi; g_anchor_wrap_phi = b_phi;
                g_anchor_wrap_ptr[0] = psi; g_anchor_wrap_ptr[1] = phi;
                g_anchor_wrap_bytes = in_bytes; g_anchor_wrap_token = map_token;
            }
        }
        id<MTLBuffer> b_pf = ensure_buf(&s_bpf, crop_elems * 2 * sizeof(float), MTLResourceStorageModePrivate);
        id<MTLBuffer> b_fmax = ensure_buf(&s_bfmax, sizeof(uint32_t), MTLResourceStorageModeShared);
        id<MTLBuffer> b_tmp = ensure_buf(&s_btmp, slab_bytes, MTLResourceStorageModePrivate);
        id<MTLBuffer> b_win = ensure_buf(&s_bwin, slab_bytes * n_slabs, MTLResourceStorageModePrivate);
        id<MTLBuffer> b_wins = ensure_buf(&s_bwins, slab_bytes / 2 * n_slabs, MTLResourceStorageModePrivate); /* v23: snr^2 windows, 1 byte */
        size_t shifts_bytes = (size_t)tracks * (size_t)n_n * sizeof(uint32_t);
        int need_upload = (group_id == 0 || group_id != last_group_id || !s_bs || s_bs.length < shifts_bytes);
        for (int i = 0; i < 5; ++i) {
            if (!s_extra[i] || s_extra[i].length < sizes[i]) need_upload = 1;
        }
        id<MTLBuffer> b_s = ensure_buf(&s_bs, shifts_bytes, MTLResourceStorageModeShared);
        id<MTLBuffer> b_high = ensure_buf(&s_bh, (size_t)pixels * sizeof(float), MTLResourceStorageModeShared);
        id<MTLBuffer> b_hi = ensure_buf(&s_bhi, (size_t)pixels * sizeof(int32_t), MTLResourceStorageModeShared);
        if (!b_psi || !b_phi || !b_pf || !b_fmax || !b_tmp || !b_win || !b_wins || !b_s || !b_high || !b_hi) return 3;

        id<MTLBuffer> extra[5];
        for (int i = 0; i < 5; ++i) {
            extra[i] = ensure_buf(&s_extra[i], sizes[i], MTLResourceStorageModeShared);
            if (!extra[i]) return 3;
            if (need_upload) copy_parallel(extra[i].contents, lists[i], sizes[i]);
        }
        if (need_upload) {
            copy_parallel(b_s.contents, shifts, shifts_bytes);
            last_group_id = group_id;
        }
        memset(b_fmax.contents, 0, sizeof(uint32_t));

        if (g_stage_prof < 0) g_stage_prof = getenv("V17_STAGE_TIMES") ? 1 : 0;
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 4;

        {
            int32_t pcfg[10] = {n_n, h_hi, w_hi, h_s, w_s, h_c, w_c, ox_s, oy_s, step};
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:packed ? g_crop_packed : g_prep_crop_anchor];
            [enc setBuffer:b_psi offset:0 atIndex:0];
            [enc setBuffer:b_phi offset:0 atIndex:1];
            [enc setBuffer:b_pf offset:0 atIndex:2];
            [enc setBuffer:b_fmax offset:0 atIndex:3];
            [enc setBytes:pcfg length:sizeof(pcfg) atIndex:4];
            [enc setBytes:&cap length:sizeof(cap) atIndex:5];
            [enc setBytes:perm length:(size_t)n_n * sizeof(uint32_t) atIndex:6];
            [enc dispatchThreads:MTLSizeMake((uint32_t)w_c, (uint32_t)h_c, (uint32_t)n_n)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
        }
        cmd = anchor_split(cmd, 1);
        {
            uint32_t scfg[4] = {(uint32_t)w_c, width, (uint32_t)n_n, height};
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:score_pipe];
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
            [enc setBuffer:b_wins offset:0 atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake((width + 15u) / 16u, (height + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"v17_scan_anchor_u8 error: %@", cmd.error);
            return 5;
        }
        if (g_stage_prof > 0) g_anchor_ms[2] += 1000.0 * (cmd.GPUEndTime - cmd.GPUStartTime);
        copy_parallel(high, b_high.contents, (size_t)pixels * sizeof(float));
        copy_parallel(hi, b_hi.contents, (size_t)pixels * sizeof(int32_t));
        return 0;
    }
}
int v17_scan_anchor_u8(
    const float *psi, const float *phi, const uint32_t *perm, uint64_t map_token,
    int32_t n_n, int32_t h_hi, int32_t w_hi,
    int32_t h_c, int32_t w_c, int32_t ox_s, int32_t oy_s, int32_t step, float cap,
    const uint32_t *shifts, uint32_t tracks, uint32_t width, uint32_t height,
    uint32_t n_slabs, const uint32_t *slabs,
    uint32_t n_coarse, const void **lists, const size_t *sizes,
    uint64_t group_id, float least, float *high, int32_t *hi
) {
    return scan_anchor(nil, psi, phi, perm, map_token, n_n, h_hi, w_hi, h_c, w_c, ox_s, oy_s, step, cap, shifts,
                       tracks, width, height, n_slabs, slabs, n_coarse, lists, sizes, group_id, least, high, hi);
}

/* Direct scan of the packed maps. nights picks n of them, in the order of the tracks. */
int near_scan(void *maps, const uint32_t *nights, int32_t n, int32_t rows, int32_t columns,
              int32_t h_c, int32_t w_c, int32_t ox, int32_t oy, float cap,
              const uint32_t *shifts, uint32_t tracks, uint32_t width, uint32_t height,
              uint64_t group_id, float least, float *high, int32_t *hi) {
    if (!maps) return 1;
    uint32_t slabs[2] = {0, 1}, stub = 0;
    const void *lists[5] = {&stub, &stub, &stub, &stub, &stub};
    size_t sizes[5] = {4, 4, 4, 4, 4};
    return scan_anchor((__bridge id<MTLBuffer>)maps, NULL, NULL, nights, 0, n, rows, columns, h_c, w_c, ox, oy, 1, cap,
                       shifts, tracks, width, height, 1, slabs, tracks, lists, sizes, group_id, least, high, hi);
}
// Appended to the isolated experimental v23 Metal driver.
int v26_local(uint32_t count, const uint32_t *shape, const float *xy, const float *dt,
              const uint32_t *order, float *out) {
    @autoreleasepool {
        if (!g_anchor_wrap_psi || !g_anchor_wrap_phi || !g_anchor_wrap_token) return 1;
        static id<MTLComputePipelineState> pipe = nil;
        if (!pipe) pipe = make_pipe(g_lib, @"v26_local");
        if (!pipe || pipe.threadExecutionWidth != 32 || !count) return 2;
        uint32_t n = shape[0];
        if (n > 24 || (size_t)n * shape[1] * shape[2] * sizeof(float) != g_anchor_wrap_bytes) return 3;
        id<MTLBuffer> coords = [g_gpu newBufferWithBytes:xy length:count*n*8u options:MTLResourceStorageModeShared];
        id<MTLBuffer> results = [g_gpu newBufferWithLength:count*8u options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!coords || !results || !enc) return 4;
        [enc setComputePipelineState:pipe];
        [enc setBuffer:g_anchor_wrap_psi offset:0 atIndex:0];
        [enc setBuffer:g_anchor_wrap_phi offset:0 atIndex:1];
        [enc setBuffer:coords offset:0 atIndex:2];
        [enc setBytes:dt length:n*4u atIndex:3];
        [enc setBytes:order length:n*4u atIndex:4];
        [enc setBytes:shape length:16 atIndex:5];
        [enc setBuffer:results offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return 5;
        memcpy(out, results.contents, count*8u);
        return 0;
    }
}

typedef struct {
    int n, H, W, x0, y0, w, h;
    float least;
} NearBox;
void *near_upload(const void *a, long bytes) {
    @autoreleasepool {
        return (void *)CFBridgingRetain([g_gpu newBufferWithBytes:a
                                                           length:bytes
                                                          options:MTLResourceStorageModeShared]);
    }
}
void near_release(void *b) {
    @autoreleasepool { CFBridgingRelease(b); }
}
long near_allocated(void) { return g_gpu.currentAllocatedSize; }
int complete_tracks(void *pf, const int *perm, const int *chunk, long chunks, void *gt, void *mu,
                    void *offs, unsigned long *best, NearBox c) {
    @autoreleasepool {
        static id<MTLComputePipelineState> pso = nil;
        if (!pso)
            pso = make_pipe(g_lib, @"complete_tracks");
        if (!pso || !pf || !gt || !mu || !offs)
            return 1;
        if (!chunks)
            return 0;
        long nb = (long)c.w * c.h * 8;
        id<MTLBuffer> ch = [g_gpu newBufferWithBytes:chunk
                                              length:chunks * 16
                                             options:MTLResourceStorageModeShared],
                      bb = [g_gpu newBufferWithBytes:best length:nb options:MTLResourceStorageModeShared];
        if (!ch || !bb)
            return 2;
        /* split so that no single command runs long enough to be stopped */
        for (long a = 0; a < chunks; a += 200000) {
            long k = MIN(200000, chunks - a);
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pso];
            [e setBuffer:(__bridge id<MTLBuffer>)pf offset:0 atIndex:0];
            [e setBytes:perm length:c.n * 4 atIndex:1];
            [e setBuffer:ch offset:a * 16 atIndex:2];
            [e setBuffer:(__bridge id<MTLBuffer>)gt offset:0 atIndex:3];
            [e setBuffer:(__bridge id<MTLBuffer>)mu offset:0 atIndex:4];
            [e setBuffer:(__bridge id<MTLBuffer>)offs offset:0 atIndex:5];
            [e setBuffer:bb offset:0 atIndex:6];
            [e setBytes:&c length:sizeof c atIndex:7];
            [e dispatchThreads:MTLSizeMake(k, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(MIN(64, pso.maxTotalThreadsPerThreadgroup), 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                NSLog(@"%@", cb.error);
                return 3;
            }
        }
        memcpy(best, bb.contents, nb);
        return 0;
    }
}

// Some rows of the maps, stored in blocks of columns, with their masks (see strip_tiles.py). Whole maps are one block.
typedef struct {
    int top, rows, left, block, mask_columns, half;  // half: the maps are half precision, not float
    const uint16_t *zeroed;       // one bit per night, NULL for maps without separate masks
    const float *scale;
    const void *psi[16], *phi[16];  // NULL for a night without data here
} NearPart;

static const NearPart *find_part(const NearPart *parts, int count, int y) {
    for (int i = 0; i < count; ++i)
        if (y >= parts[i].top && y < parts[i].top + parts[i].rows) return parts + i;
    return NULL;
}

static inline float stored(const NearPart *part, const void *map, size_t at) {
    return part->half ? ((const __fp16 *)map)[at] : ((const float *)map)[at];
}

static inline void masked_pixel(const NearPart *part, int k, int y, int x, float *p, float *f) {
    *p = *f = 0;
    if (!part->psi[k]) return;
    size_t at = ((size_t)(x / part->block) * part->rows + y) * part->block + x % part->block;
    float a = stored(part, part->psi[k], at), b = stored(part, part->phi[k], at);
    if (part->zeroed) {
        size_t m = (size_t)y * part->mask_columns + x;
        float s = part->scale[m];
        // The bits also mark empty pixels, whose psi is kept as stored.
        if (s == 0 || ((part->zeroed[m] >> k & 1) && b != 0)) return;
        if (s < 1) { a *= s; b *= s; }
    }
    *p = a;
    *f = b;
}

// Every second pixel of a tile at (left, top), capped and in half precision, inside rects[k] = {x0, y0, x1, y1}
// of the packed map of each night.
void near_pack(const NearPart *parts, int count, int left, int top, int nights, int height, int width,
               const int *rects, float cap, __fp16 *packed) {
    dispatch_apply((size_t)nights * height, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t job) {
        int k = job / height, y = job % height;
        const int *r = rects + 4*k;
        const NearPart *part = y >= r[1] && y < r[3] ? find_part(parts, count, top + 2*y) : NULL;
        if (!part) return;
        __fp16 *out = packed + 2 * job * width;
        for (int x = r[0]; x < r[2]; ++x) {
            float a, b;
            masked_pixel(part, k, top + 2*y - part->top, left + 2*x - part->left, &a, &b);
            if (!isfinite(a) || !isfinite(b) || b <= 6.104e-5f) a = b = 0;
            float limit = cap * sqrtf(b);
            out[2*x] = fminf(limit, fmaxf(-limit, a));
            out[2*x+1] = b;
        }
    });
}

// Single masked pixels of psi or phi at field positions. Returns how many no part holds.
long near_points(const NearPart *parts, int count, int phi, long n, const int *k, const int *y, const int *x, float *out) {
    __block _Atomic long missing = 0;
    long size = 2048;
    dispatch_apply((n + size - 1) / size, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t job) {
        long lost = 0, end = MIN(n, (long)(job + 1) * size);
        for (long i = job * size; i < end; ++i) {
            const NearPart *part = find_part(parts, count, y[i]);
            if (!part) { ++lost; continue; }
            float a, b;
            masked_pixel(part, k[i], y[i] - part->top, x[i] - part->left, &a, &b);
            out[i] = phi ? b : a;
        }
        missing += lost;
    });
    return missing;
}

// Python threads never drain an autorelease pool, so each function that touches a buffer needs its own.
void *near_zeros(long bytes) {
    @autoreleasepool {
        id<MTLBuffer> b = [g_gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        return b ? (void *)CFBridgingRetain(b) : NULL;
    }
}
void *near_contents(void *b) {
    @autoreleasepool { return ((__bridge id<MTLBuffer>)b).contents; }
}

// Count, then fill, the same exact radius query. Adjacent bins in three axes suffice
// to find all neighbours. Check the full five-dimensional distance before accepting.
void near_groups(int count, const double *points, const int *tracks, const double *centres,
                 const int *cells, const int *starts, int stride, int plane, double radius,
                 int64_t *bounds, int *members) {
    dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        int64_t next = members ? bounds[i] : 0;
        const double *centre = centres + 5*i;
        for (int a = -1; a <= 1; ++a) {
            for (int b = -1; b <= 1; ++b) {
                int cell = cells[i] + a*plane + b*stride;
                for (int j = starts[cell-1]; j < starts[cell+2]; ++j) {
                    double d = 0;
                    for (int k = 0; k < 5; ++k) {
                        double delta = points[5*j+k] - centre[k];
                        d += delta*delta;
                    }
                    if (d <= radius*radius) {
                        if (members) members[next] = tracks[j];
                        ++next;
                    }
                }
            }
        }
        if (!members) bounds[i+1] = next;
    });
}
