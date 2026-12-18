#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>

static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline;

int template_open(const char *source) {
    @autoreleasepool {
        gpu = MTLCreateSystemDefaultDevice();
        if (!gpu || gpu.argumentBuffersSupport != MTLArgumentBuffersTier2) return 1;
        NSError *error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [gpu newLibraryWithSource:[NSString stringWithUTF8String:source]
                                              options:options error:&error];
        if (!lib) { NSLog(@"%@", error); return 2; }
        pipeline = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"template_median"]
                                                     error:&error];
        queue = [gpu newCommandQueue];
        if (!pipeline || !queue) { NSLog(@"%@", error); return 3; }
        return 0;
    }
}

int template_run(void **images, unsigned count, unsigned depth, float *out) {
    @autoreleasepool {
        if (!depth || depth > 32 || !count) return 4;
        NSUInteger bytes = (NSUInteger)count * sizeof(float);
        NSUInteger page = getpagesize();
        NSUInteger rounded = (bytes + page - 1) / page * page;
        id<MTLBuffer> dst = [gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!dst || !enc) return 5;
        uint64_t addresses[32];
        [enc setComputePipelineState:pipeline];
        for (unsigned k = 0; k < depth; ++k) {
            // NumPy owns the arrays until the synchronous call returns. Only wrap
            // page-aligned allocations. Small or sliced inputs use a Metal copy.
            id<MTLBuffer> src = nil;
            if (bytes >= page && (uintptr_t)images[k] % page == 0)
                src = [gpu newBufferWithBytesNoCopy:images[k] length:rounded
                                            options:MTLResourceStorageModeShared deallocator:nil];
            if (!src)
                src = [gpu newBufferWithBytes:images[k] length:bytes options:MTLResourceStorageModeShared];
            if (!src) { [enc endEncoding]; return 6; }
            addresses[k] = src.gpuAddress;
            [enc useResource:src usage:MTLResourceUsageRead];
        }
        [enc setBytes:addresses length:depth * sizeof(uint64_t) atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&depth length:sizeof(depth) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cmd.error); return 7; }
        memcpy(out, dst.contents, bytes);
        return 0;
    }
}
