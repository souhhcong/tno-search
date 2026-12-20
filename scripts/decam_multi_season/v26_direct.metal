// Dense search for a small physical bank. One thread owns a 2 x 2 patch.
// The v23 driver gives the cropped maps at least eight extra rows and columns.
kernel void score_pruned_u8_k(
    device const half2 *pf [[buffer(0)]],
    device const uint *shifts [[buffer(1)]],
    constant uint *cfg [[buffer(2)]],
    device float *high [[buffer(3)]],
    device int *hi [[buffer(4)]],
    constant uint &tracks [[buffer(5)]],
    constant float &least [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint stride = cfg[0], width = cfg[1], height = cfg[3];
    uint x = tg.x * 32u + (tid & 15u)*2u;
    uint y = tg.y * 16u + (tid >> 4u)*2u;
    if (x >= width || y >= height) return;
    uint start = y * stride + x;
    float4 best = float4(-INFINITY);
    int4 index = int4(0);
    for (uint i = 0; i < tracks; ++i) {
        float4 p = 0.0f, f = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < NIGHTS; ++k) {
            uint a = start + shifts[i * NIGHTS + k];
            half2 u = pf[a], v = pf[a+1], w = pf[a+stride], z = pf[a+stride+1];
            p += float4(u.x,v.x,w.x,z.x);
            f += float4(u.y,v.y,w.y,z.y);
        }
        float4 score = p * rsqrt(max(f, 1.e-30f));
        bool4 update = (f > 0.f) & (score >= least) & (score > best);
        best = select(best, score, update);
        index = select(index, int4(i), update);
    }
    for (uint j = 0u; j < 4u; j++) {
        uint xx = x + (j & 1u), yy = y + (j >> 1u);
        if (xx < width && yy < height) {
            high[yy * width + xx] = best[j];
            hi[yy * width + xx] = index[j];
        }
    }
}

// One SIMD group per peak, 3x3 start positions x 3x3 velocity offsets.
// At the end of the anchor season one velocity step is two raw pixels.
kernel void v26_local(
    device const float *psi [[buffer(0)]], device const float *phi [[buffer(1)]],
    device const float2 *xy [[buffer(2)]], constant float *time [[buffer(3)]],
    constant uint *order [[buffer(4)]], constant uint3 &shape [[buffer(5)]],
    device float2 *result [[buffer(6)]],
    uint i [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    float best = -INFINITY;
    uint index = 81;
    for (uint j = lane; j < 81; j += 32) {
        float2 delta = float2(j%3, (j/3)%3) - 1.f;
        float2 dv = float2((j/9)%3, j/27) - 1.f;
        float2 sum = 0.f;
        for (uint k = 0; k < shape.x; ++k) {
            int2 pos = int2(rint(xy[i*shape.x+k] + delta + dv*time[k]));
            if (uint(pos.x) >= shape.z || uint(pos.y) >= shape.y) continue;
            uint a = (order[k]*shape.y + uint(pos.y))*shape.z + uint(pos.x);
            float p = psi[a], f = phi[a];
            if (isfinite(p) && isfinite(f) && f > 0.f) {
                float cap = 4.f*sqrt(f);
                sum += float2(clamp(p, -cap, cap), f);
            }
        }
        float score = sum.y > 0.f ? sum.x*rsqrt(sum.y) : -INFINITY;
        if (score > best) { best = score; index = j; }
    }
    float score = simd_max(best);
    uint pick = simd_min(best == score ? index : 81u);
    if (!lane) result[i] = float2(score, float(pick));
}
