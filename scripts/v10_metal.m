#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// One map triplet per CLI process. Image data stays resident for all peaks.
static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline, generator, fitter, shrink, prune, contend;
static id<MTLBuffer> planes[3][4];
static id<MTLBuffer> input, output;
// Kept from the last pruned scan for its recheck.
static id<MTLBuffer> held[7];

int setup(const char *source) {
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        if (!gpu) return 1;
        NSError *error=nil;
        MTLCompileOptions *options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        id<MTLLibrary> lib=[gpu newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
        if(!lib){NSLog(@"%@",error);return 2;}
        pipeline=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"score"] error:&error];
        if([lib.functionNames containsObject:@"generate"]){
            generator=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"generate"] error:&error];
            if(!generator){NSLog(@"%@",error);return 4;}
        }
        if([lib.functionNames containsObject:@"refit"]){
            fitter=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"refit"] error:&error];
            if(!fitter){NSLog(@"%@",error);return 5;}
        }
        if([lib.functionNames containsObject:@"pruned"]){
            shrink=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"windows"] error:&error];
            prune=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"pruned"] error:&error];
            contend=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"contenders"] error:&error];
            if(!shrink || !prune || !contend){NSLog(@"%@",error);return 6;}
        }
        queue=[gpu newCommandQueue];
        if (!pipeline || !queue){NSLog(@"%@",error);return 3;}
        NSLog(@"Using %@",gpu.name);
        return 0;
    }
}

int upload(unsigned stage,unsigned slot,void *data,size_t bytes) {
    @autoreleasepool {
        if(stage>=3 || slot>=4) return 1;
        planes[stage][slot]=[gpu newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        return planes[stage][slot]?0:2;
    }
}

static int process(unsigned n,const float *states,float *result,unsigned peaks) {
    @autoreleasepool {
        // Synchronous completion lets successive batches reuse both buffers.
        if (!n || n >= (1u<<26)) return 1;
        if(input.length < 7*n*sizeof(float) || output.length < 4*n*sizeof(float)){
            NSUInteger capacity=(n+4095u)&~4095u;
            input=[gpu newBufferWithLength:7*capacity*sizeof(float) options:MTLResourceStorageModeShared];
            output=[gpu newBufferWithLength:4*capacity*sizeof(float) options:MTLResourceStorageModeShared];
        }
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        if (!input || !output || !cmd) return 1;
        if(peaks){
            if(!generator) return 4;
            id<MTLBuffer> model=[gpu newBufferWithBytes:states length:42*peaks*sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
            if(!model || !enc) return 2;
            [enc setComputePipelineState:generator];
            [enc setBuffer:model offset:0 atIndex:0];
            [enc setBuffer:input offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding];
        }else memcpy(input.contents,states,7*n*sizeof(float));
        for (unsigned k=0;k<3;k++) {
            id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
            if(!enc) return 2;
            [enc setComputePipelineState:pipeline];
            for(unsigned j=0;j<4;j++) [enc setBuffer:planes[k][j] offset:0 atIndex:j];
            [enc setBuffer:input offset:0 atIndex:4];
            [enc setBuffer:output offset:0 atIndex:5];
            [enc setBytes:&k length:sizeof(k) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(128,pipeline.maxTotalThreadsPerThreadgroup),1,1)];
            [enc endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cmd.error);return 3;}
        memcpy(result,output.contents,n*4*sizeof(float));
        return 0;
    }
}

int evaluate(unsigned n,const float *states,float *result){
    return process(n,states,result,0);
}

int generate_grid(unsigned peaks,const float *models,float *result){
    if(!peaks || peaks>64) return 1;
    return process(peaks*15625,models,result,peaks);
}

int discover(unsigned pixels,unsigned tracks,unsigned batch,float *scores,unsigned *idx) {
    @autoreleasepool {
        if(batch==0 || batch>16384) return 4;
        NSUInteger bytes=2*sizeof(float)*(NSUInteger)pixels;
        id<MTLBuffer> s=[gpu newBufferWithLength:2*bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> j=[gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!s || !j) return 1;
        // Bound each command's duration so the display remains responsive.
        for(unsigned begin=0;begin<tracks;begin+=batch){
            id<MTLCommandBuffer> cmd=[queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
            if(!enc) return 2;
            unsigned range[]={begin,MIN(tracks,begin+batch),tracks,0};
            [enc setComputePipelineState:pipeline];
            for(unsigned i=0;i<4;i++) [enc setBuffer:planes[0][i] offset:0 atIndex:i];
            [enc setBuffer:s offset:0 atIndex:4];
            [enc setBuffer:j offset:0 atIndex:5];
            [enc setBytes:range length:sizeof(range) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(pixels,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(128,pipeline.maxTotalThreadsPerThreadgroup),1,1)];
            [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
            if(cmd.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cmd.error);return 3;}
        }
        memcpy(scores,s.contents,bytes);
        memcpy(idx,j.contents,bytes);
        return 0;
    }
}

int refit_grid(unsigned peaks,unsigned stride,const float *models,float *result){
    @autoreleasepool {
        if(!fitter || !planes[0][3] || !peaks || peaks>65536 ||
           stride!=19+18*(unsigned)((float *)planes[0][3].contents)[2])return 1;
        NSUInteger bytes=5*(NSUInteger)peaks*sizeof(float);
        id<MTLBuffer> model=[gpu newBufferWithBytes:models length:(NSUInteger)stride*peaks*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> fitted=[gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if(!enc || !model || !fitted)return 2;
        [enc setComputePipelineState:fitter];
        [enc setBuffer:planes[0][0] offset:0 atIndex:0];
        [enc setBuffer:planes[0][3] offset:0 atIndex:1];
        [enc setBuffer:model offset:0 atIndex:2];
        [enc setBuffer:fitted offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(peaks,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(64,fitter.maxTotalThreadsPerThreadgroup),1,1)];
        [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cmd.error);return 3;}
        memcpy(result,fitted.contents,bytes);
        return 0;
    }
}

// Two nested levels of track groups share bounds from windowed extremes.
// slabs holds (night, window size) pairs and lists holds the corner offsets
// and ranges in shader buffer order 8 to 12.
int discover_pruned(unsigned pixels,unsigned groups,unsigned batch,unsigned w,unsigned h,
                    unsigned count,const unsigned *slabs,const void **lists,const size_t *sizes,
                    float least,float *scores,unsigned *idx) {
    @autoreleasepool {
        if(!prune || !batch || !groups || !count) return 4;
        NSUInteger bytes=2*sizeof(float)*(NSUInteger)pixels,slab=12*(NSUInteger)w*h;
        id<MTLBuffer> s=[gpu newBufferWithLength:2*bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> j=[gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> win=[gpu newBufferWithLength:slab*count options:MTLResourceStorageModePrivate];
        id<MTLBuffer> extra[5];
        for(unsigned i=0;i<5;i++){
            extra[i]=[gpu newBufferWithBytes:lists[i] length:sizes[i] options:MTLResourceStorageModeShared];
            if(!extra[i]) return 1;
        }
        if(!s || !j || !win) return 1;
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        for(unsigned k=0;k<count;k++){
            id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
            if(!enc) return 2;
            unsigned cfg[]={w,h,slabs[2*k+1],slabs[2*k]};
            [enc setComputePipelineState:shrink];
            [enc setBuffer:planes[0][0] offset:0 atIndex:0];
            [enc setBuffer:planes[0][1] offset:0 atIndex:1];
            [enc setBuffer:win offset:k*slab atIndex:2];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)w*h,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(128,shrink.maxTotalThreadsPerThreadgroup),1,1)];
            [enc endEncoding];
        }
        [cmd commit];
        for(unsigned start=0;start<groups;start+=batch){
            cmd=[queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
            if(!enc) return 2;
            unsigned range[]={start,MIN(groups,start+batch),groups,0};
            [enc setComputePipelineState:prune];
            for(unsigned i=0;i<4;i++) [enc setBuffer:planes[0][i] offset:0 atIndex:i];
            [enc setBuffer:s offset:0 atIndex:4];
            [enc setBuffer:j offset:0 atIndex:5];
            [enc setBytes:range length:sizeof(range) atIndex:6];
            [enc setBuffer:win offset:0 atIndex:7];
            for(unsigned i=0;i<5;i++) [enc setBuffer:extra[i] offset:0 atIndex:8+i];
            [enc setBytes:&least length:sizeof(least) atIndex:13];
            [enc dispatchThreads:MTLSizeMake(pixels,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(128,prune.maxTotalThreadsPerThreadgroup),1,1)];
            [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
            if(cmd.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cmd.error);return 3;}
        }
        memcpy(scores,s.contents,bytes);
        memcpy(idx,j.contents,bytes);
        held[0]=s;held[1]=win;
        for(unsigned i=0;i<5;i++) held[2+i]=extra[i];
        return 0;
    }
}

// Returns the number of (strip, track) pairs found in count, which can exceed
// the capacity. Releases the maps held by the scan.
int near_best(unsigned n,const unsigned *list,unsigned groups,float least,
              unsigned capacity,unsigned *pairs,unsigned *count) {
    @autoreleasepool {
        if(!contend || !held[0]) return 4;
        *count=0;
        int code=0;
        if(n){
            id<MTLBuffer> pick=[gpu newBufferWithBytes:list length:8*(NSUInteger)n options:MTLResourceStorageModeShared];
            id<MTLBuffer> out=[gpu newBufferWithLength:8*(NSUInteger)capacity options:MTLResourceStorageModeShared];
            id<MTLBuffer> total=[gpu newBufferWithBytes:count length:4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cmd=[queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
            if(!pick || !out || !total || !enc) return 2;
            unsigned range[]={groups,capacity,0,0};
            [enc setComputePipelineState:contend];
            for(unsigned i=0;i<4;i++) [enc setBuffer:planes[0][i] offset:0 atIndex:i];
            [enc setBuffer:held[0] offset:0 atIndex:4];
            [enc setBuffer:pick offset:0 atIndex:5];
            [enc setBytes:range length:sizeof(range) atIndex:6];
            for(unsigned i=1;i<7;i++) [enc setBuffer:held[i] offset:0 atIndex:6+i];
            [enc setBytes:&least length:sizeof(least) atIndex:13];
            [enc setBuffer:out offset:0 atIndex:14];
            [enc setBuffer:total offset:0 atIndex:15];
            [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(128,contend.maxTotalThreadsPerThreadgroup),1,1)];
            [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
            if(cmd.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cmd.error);code=3;}
            *count=*(unsigned *)total.contents;
            memcpy(pairs,out.contents,8*(NSUInteger)MIN(*count,capacity));
        }
        for(unsigned i=0;i<7;i++) held[i]=nil;
        return code;
    }
}
