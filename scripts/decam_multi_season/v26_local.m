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
