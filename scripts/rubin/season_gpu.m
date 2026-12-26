// Runs a named kernel of season_gpu.metal. Built and called by season_gpu.py.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>

#define SO_MAX_BUFS 16
#define SO_TRIM_BYTES (64ULL << 20)

static id<MTLDevice> gpu;
static id<MTLLibrary> library;
static id<MTLCommandQueue> queue;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipes;
static pthread_mutex_t so_mu = PTHREAD_MUTEX_INITIALIZER;
static id<MTLBuffer> so_scratch[SO_MAX_BUFS];
static uint64_t so_scratch_cap[SO_MAX_BUFS];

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

// One owned snapshot per read-only array, shared by every batch for this sky.
void *so_upload(const void *data, uint64_t bytes) {
    @autoreleasepool {
        id<MTLBuffer> buffer = [gpu newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        return (__bridge_retained void *)buffer;
    }
}

void so_release(void *buffer) {
    CFRelease(buffer);
}

static id<MTLBuffer> so_get_scratch(int slot, uint64_t need) {
    if (need == 0) need = 64;
    if (so_scratch[slot] && so_scratch_cap[slot] >= need) return so_scratch[slot];
    uint64_t alloc = need + need / 4;
    if (alloc < 4096) alloc = 4096;
    if (alloc < need) alloc = need;
    id<MTLBuffer> nb = [gpu newBufferWithLength:(NSUInteger)alloc options:MTLResourceStorageModeShared];
    if (!nb) return nil;
    so_scratch[slot] = nb;
    so_scratch_cap[slot] = alloc;
    return nb;
}

// A resident input is an opaque MTLBuffer handle. Only temporary buffers are copied back.
int so_run(const char *name, uint32_t threads, int buffers, void **data, const uint64_t *bytes, const int *write, const int *resident) {
    @autoreleasepool {
        pthread_mutex_lock(&so_mu);
        NSString *key = [NSString stringWithUTF8String:name];
        NSError *err = nil;
        if (!pipes[key]) {
            id<MTLComputePipelineState> made = [gpu newComputePipelineStateWithFunction:[library newFunctionWithName:key] error:&err];
            if (!made) {
                fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
                pthread_mutex_unlock(&so_mu);
                return 2;
            }
            pipes[key] = made;
        }
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipes[key]];
        NSMutableArray<id<MTLBuffer>> *held = [NSMutableArray new];
        for (int i = 0; i < buffers; i++) {
            id<MTLBuffer> buffer = nil;
            if (resident[i]) {
                buffer = (__bridge id<MTLBuffer>)data[i];
            } else if (i < SO_MAX_BUFS) {
                buffer = so_get_scratch(i, bytes[i]);
                if (buffer && bytes[i] > 0) memcpy(buffer.contents, data[i], (size_t)bytes[i]);
            } else {
                buffer = [gpu newBufferWithBytes:data[i] length:bytes[i] options:MTLResourceStorageModeShared];
            }
            if (!buffer || (resident[i] && write[i])) {
                [enc endEncoding];
                pthread_mutex_unlock(&so_mu);
                return 4;
            }
            [held addObject:buffer];
            [enc setBuffer:buffer offset:0 atIndex:i];
        }
        [enc dispatchThreads:MTLSizeMake(threads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)128, pipes[key].maxTotalThreadsPerThreadgroup), 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) {
            fprintf(stderr, "%s\n", cmd.error.localizedDescription.UTF8String);
            pthread_mutex_unlock(&so_mu);
            return 3;
        }
        for (int i = 0; i < buffers; i++) if (write[i]) memcpy(data[i], held[i].contents, bytes[i]);
        for (int i = 0; i < SO_MAX_BUFS; i++) {
            if (so_scratch_cap[i] > SO_TRIM_BYTES) {
                so_scratch[i] = nil;
                so_scratch_cap[i] = 0;
            }
        }
        pthread_mutex_unlock(&so_mu);
        return 0;
    }
}
