// Runs a named kernel of season_gpu.metal. Built and called by season_gpu.py.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>

static id<MTLDevice> gpu;
static id<MTLLibrary> library;
static id<MTLCommandQueue> queue;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipes;

// 0 on success, 1 without a Metal GPU, 2 if the shader does not compile.
int so_setup(const char *source) {
    @autoreleasepool {
        gpu = MTLCreateSystemDefaultDevice();
        if (!gpu) return 1;
        NSError *err = nil;
        library = [gpu newLibraryWithSource:[NSString stringWithUTF8String:source] options:[MTLCompileOptions new] error:&err];
        if (!library) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 2; }
        queue = [gpu newCommandQueue];
        pipes = [NSMutableDictionary new];
        return 0;
    }
}

// Buffers with write[i] set are copied back. 0 on success.
int so_run(const char *name, uint32_t threads, int buffers, void **data, const uint64_t *bytes, const int *write) {
    @autoreleasepool {
        NSString *key = [NSString stringWithUTF8String:name];
        NSError *err = nil;
        if (!pipes[key]) {
            id<MTLComputePipelineState> made = [gpu newComputePipelineStateWithFunction:[library newFunctionWithName:key] error:&err];
            if (!made) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 2; }
            pipes[key] = made;
        }
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipes[key]];
        NSMutableArray<id<MTLBuffer>> *held = [NSMutableArray new];
        for (int i = 0; i < buffers; i++) {
            [held addObject:[gpu newBufferWithBytes:data[i] length:bytes[i] options:MTLResourceStorageModeShared]];
            [enc setBuffer:held[i] offset:0 atIndex:i];
        }
        [enc dispatchThreads:MTLSizeMake(threads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)64, pipes[key].maxTotalThreadsPerThreadgroup), 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) { fprintf(stderr, "%s\n", cmd.error.localizedDescription.UTF8String); return 3; }
        for (int i = 0; i < buffers; i++) if (write[i]) memcpy(data[i], held[i].contents, bytes[i]);
        return 0;
    }
}
