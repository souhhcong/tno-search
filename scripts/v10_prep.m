#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> blur,temporal,blocks;

int initialize(const char *source) {
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        if(!gpu)return 1;
        NSError *err=nil;
        MTLCompileOptions *opt=[MTLCompileOptions new];
        opt.mathMode=MTLMathModeSafe;
        id<MTLLibrary> lib=[gpu newLibraryWithSource:[NSString stringWithUTF8String:source] options:opt error:&err];
        if(!lib){NSLog(@"%@",err);return 2;}
        blur=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"blur"] error:&err];
        temporal=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"temporal"] error:&err];
        blocks=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"blocks"] error:&err];
        queue=[gpu newCommandQueue];
        if(!blur || !temporal || !blocks || !queue){NSLog(@"%@",err);return 3;}
        NSLog(@"Preparing images on %@",gpu.name);
        return 0;
    }
}

static int finish(id<MTLCommandBuffer> cmd,id<MTLComputeCommandEncoder> enc,unsigned count){
    [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    if(cmd.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cmd.error);return 1;}
    return 0;
}

int median_image(const float *images,unsigned count,unsigned depth,float *result){
    @autoreleasepool {
        if(!depth || depth>16 || !count || count>UINT32_MAX/depth)return 1;
        NSUInteger size=(NSUInteger)count*sizeof(float);
        id<MTLBuffer> src=[gpu newBufferWithBytes:images length:size*depth options:MTLResourceStorageModeShared];
        id<MTLBuffer> dst=[gpu newBufferWithLength:size options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if(!src || !dst || !enc)return 2;
        unsigned shape[]={count,depth};
        [enc setComputePipelineState:temporal];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:shape length:sizeof(shape) atIndex:2];
        if(finish(cmd,enc,count))return 3;
        memcpy(result,dst.contents,size);
        return 0;
    }
}

static int reflect(int x,int n){return x<0?-1-x:(x>=n?2*n-1-x:x);}
static double value(const float *a,int j,int axis,int c){
    if(axis)return a[2*j+c];
    return isfinite(a[j])?(c?1.:a[j]):0.;
}
static void correct(const float *a,float *dst,int i,int w,int h,int r,int axis,const double *kernel){
    int x=i%w,y=i/w;
    for(int c=0;c<2;c++){
        double sum=value(a,i,axis,c)*kernel[0];
        for(int k=r;k>0;k--){
            int j=axis?y*w+reflect(x-k,w):reflect(y-k,h)*w+x;
            int l=axis?y*w+reflect(x+k,w):reflect(y+k,h)*w+x;
            sum+=(value(a,j,axis,c)+value(a,l,axis,c))*kernel[k];
        }
        dst[2*i+c]=(float)sum;
    }
}

int filter_image(const float *image,unsigned w,unsigned h,const double *kernel,unsigned r,float *result){
    @autoreleasepool {
        if(r>16 || w<=r || h<=r || w>INT32_MAX/2/h)return 1;
        float weights[34];
        for(unsigned i=0;i<=r;i++){
            weights[2*i]=(float)kernel[i];
            weights[2*i+1]=(float)(kernel[i]-weights[2*i]);
        }
        NSUInteger size=(NSUInteger)w*h*sizeof(float);
        id<MTLBuffer> a=[gpu newBufferWithBytes:image length:size options:MTLResourceStorageModeShared];
        id<MTLBuffer> b=[gpu newBufferWithLength:size*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> c=[gpu newBufferWithLength:size*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> list=[gpu newBufferWithLength:size options:MTLResourceStorageModeShared];
        id<MTLBuffer> counter=[gpu newBufferWithLength:4 options:MTLResourceStorageModeShared];
        if(!a || !b || !c || !list || !counter)return 2;
        for(unsigned axis=0;axis<2;axis++){
            id<MTLBuffer> src=axis?b:a, dst=axis?c:b;
            unsigned params[]={w,h,r,axis};
            *(unsigned *)counter.contents=0;
            id<MTLCommandBuffer> cmd=[queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
            if(!enc)return 3;
            [enc setComputePipelineState:blur];
            [enc setBuffer:src offset:0 atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc setBytes:params length:sizeof(params) atIndex:2];
            [enc setBytes:weights length:2*(r+1)*sizeof(float) atIndex:3];
            [enc setBuffer:counter offset:0 atIndex:4];
            [enc setBuffer:list offset:0 atIndex:5];
            if(finish(cmd,enc,w*h))return 4;
            unsigned n=*(unsigned *)counter.contents;
            const unsigned *indices=list.contents;
            for(unsigned i=0;i<n;i++)correct(src.contents,dst.contents,indices[i],w,h,r,axis,kernel);
        }
        memcpy(result,c.contents,size*2);
        return 0;
    }
}
int block_medians(const float *a,unsigned w,unsigned h,float *out){
    @autoreleasepool {
        if(!blocks || w<128 || h<128 || w>INT32_MAX/h)return 1;
        NSUInteger size=(w/128)*(h/128)*sizeof(float);
        id<MTLBuffer> src=[gpu newBufferWithBytes:a length:(NSUInteger)w*h*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> dst=[gpu newBufferWithLength:size options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if(!enc || !src || !dst)return 2;
        [enc setComputePipelineState:blocks];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&w length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(w/128,h/128,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted)return 3;
        memcpy(out,dst.contents,size);
        return 0;
    }
}
