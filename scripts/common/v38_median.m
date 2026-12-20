#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> temporal;

int median_open(const char *source){
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        if(!gpu)return 1;
        NSError *err=nil;
        MTLCompileOptions *opt=[MTLCompileOptions new];
        opt.mathMode=MTLMathModeSafe;
        id<MTLLibrary> lib=[gpu newLibraryWithSource:[NSString stringWithUTF8String:source] options:opt error:&err];
        if(!lib){NSLog(@"%@",err);return 2;}
        temporal=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"temporal256"] error:&err];
        queue=[gpu newCommandQueue];
        if(!temporal || !queue){NSLog(@"%@",err);return 3;}
        return 0;
    }
}

// images holds depth images of count pixels each, one after the other.
int median_strip(const float *images,unsigned count,unsigned depth,unsigned min_n,float *result){
    @autoreleasepool {
        if(!depth || depth>256 || !count || count>UINT32_MAX/depth)return 4;
        if(min_n<1)min_n=1;
        NSUInteger size=(NSUInteger)count*sizeof(float);
        id<MTLBuffer> src=[gpu newBufferWithBytes:images length:size*depth options:MTLResourceStorageModeShared];
        id<MTLBuffer> dst=[gpu newBufferWithLength:size options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if(!src || !dst || !enc)return 5;
        unsigned shape[4]={count,depth,min_n,0};
        [enc setComputePipelineState:temporal];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:shape length:sizeof(shape) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cmd.error);return 6;}
        memcpy(result,dst.contents,size);
        return 0;
    }
}

// planes[k] points to exposure k's contiguous float32 image; copies [offset .. offset+count) from each plane directly into a shared Metal buffer.
int median_planes(const float *const *planes,unsigned depth,size_t offset,unsigned count,unsigned min_n,float *result){
    @autoreleasepool {
        if(!planes || !depth || depth>256 || !count || count>UINT32_MAX/depth)return 4;
        if(min_n<1)min_n=1;
        NSUInteger size=(NSUInteger)count*sizeof(float);
        id<MTLBuffer> src=[gpu newBufferWithLength:size*depth options:MTLResourceStorageModeShared];
        id<MTLBuffer> dst=[gpu newBufferWithLength:size options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if(!src || !dst || !enc)return 5;
        float *src_p=(float *)src.contents;
        for(unsigned k=0;k<depth;++k){
            memcpy(src_p+(size_t)k*count,planes[k]+offset,size);
        }
        unsigned shape[4]={count,depth,min_n,0};
        [enc setComputePipelineState:temporal];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:shape length:sizeof(shape) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cmd.error);return 6;}
        memcpy(result,dst.contents,size);
        return 0;
    }
}
