// Metal host for field_scan.metal: any number of exposures, nights as bits.
// Same checks and CPU replay of the winner as shortstack.m, which serves E1.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <string.h>

static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeState;
typedef struct { int base; float a,b,weight; unsigned bit; } Step;

int setup(const char *source) {
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        if (!gpu) return 1;
        MTLCompileOptions *opts=[MTLCompileOptions new];
        opts.mathMode=MTLMathModeSafe;
        NSError *err=nil;
        id<MTLLibrary> lib=[gpu newLibraryWithSource:[NSString stringWithUTF8String:source]
                                            options:opts error:&err];
        if (!lib) { NSLog(@"Shader: %@",err); return 2; }
        id<MTLFunction> fn=[lib newFunctionWithName:@"shortstack"];
        if (!fn) return 3;
        pipeState=[gpu newComputePipelineStateWithFunction:fn error:&err];
        if (!pipeState) { NSLog(@"Pipeline: %@",err); return 4; }
        queue=[gpu newCommandQueue];
        NSLog(@"X2 field shortstack GPU: %@",gpu.name);
        return queue ? 0 : 5;
    }
}

static inline float interp(float a,float b,float u,float v,float r,float s) {
    return (1-b)*((1-a)*u+a*v)+b*((1-a)*r+a*s);
}

int run(int h,int w,int n,int m,int tracks,const int *night,const float *p,const float *f,
        const double *off,float *best,int *ids) {
    @autoreleasepool {
        if (!pipeState || !queue) return 10;
        if (m<1 || m>4096) return 18;
        float *weight=calloc(m,sizeof(float));
        if (!weight) return 13;
        // Verify the constant-weight specialization on every call.
        for(int j=0;j<m;j++){
            if (night[j]<0 || night[j]>31) { free(weight); return 19; }
            for(size_t i=(size_t)j*w*h;i<(size_t)(j+1)*w*h;i++){
                if (isnan(p[i]) && isnan(f[i])) continue;
                if (!isfinite(p[i]) || !isfinite(f[i]) || f[i]<=0) { free(weight); return 11; }
                if (!weight[j]) weight[j]=f[i];
                if (f[i]!=weight[j]) { free(weight); return 12; }
            }
        }
        id<MTLBuffer> samples=[gpu newBufferWithBytes:p length:(size_t)m*w*h*sizeof(float)
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> moves=[gpu newBufferWithLength:(size_t)m*tracks*sizeof(Step)
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> answers=[gpu newBufferWithLength:(size_t)n*n*sizeof(int)
                                              options:MTLResourceStorageModeShared];
        if (!samples || !moves || !answers) { free(weight); return 13; }
        Step *steps=moves.contents;
        for(size_t i=0;i<(size_t)tracks*m;i++){
            int dx=floor(off[2*i]),dy=floor(off[2*i+1]);
            int x=w/2-n/2+dx,y=h/2-n/2+dy,j=i%m;
            if (x<0 || y<0 || x+n>=w || y+n>=h) { free(weight); return 14; }
            float a=off[2*i]-dx,b=off[2*i+1]-dy,v=weight[j];
            steps[i]=(Step){(j*h+y)*w+x,a,b,interp(a,b,v,v,v,v),1u<<night[j]};
        }
        // One command buffer per block of rows keeps each GPU submission short.
        for(int row=0;row<n;row+=64){
            id<MTLCommandBuffer> cmd=[queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
            if (!cmd || !enc) { free(weight); return 15; }
            [enc setComputePipelineState:pipeState];
            [enc setBuffer:samples offset:0 atIndex:0];
            [enc setBuffer:moves offset:0 atIndex:1];
            [enc setBuffer:answers offset:0 atIndex:2];
            unsigned cfg[5]={w,n,tracks,row,m};
            [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n,MIN(n-row,64),1)
                threadsPerThreadgroup:MTLSizeMake(32,4,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status!=MTLCommandBufferStatusCompleted) {
                NSLog(@"Execution error: %@",cmd.error);
                free(weight);
                return 16;
            }
        }
        // Final score for every GPU winner uses the same operations as field_scan.c.
        int *pick=answers.contents;
        for(int y=0;y<n;y++) for(int x=0;x<n;x++){
            int i=y*n+x,k0=pick[i];
            ids[i]=-1;
            best[i]=-INFINITY;
            if (k0==-1) continue;
            if (k0 < -2 || k0>=tracks) { free(weight); return 17; }
            for(int k=k0==-2?0:k0;k<(k0==-2?tracks:k0+1);k++){
                float sum=0,den=0;
                int hits=0;
                unsigned seen=0;
                for(int j=0;j<m;j++){
                    Step s=steps[(size_t)m*k+j];
                    const float *v=p+s.base+(size_t)y*w+x;
                    float value=interp(s.a,s.b,v[0],v[1],v[w],v[w+1]);
                    if (isfinite(value)) { sum+=value;den+=s.weight;hits++;seen|=s.bit; }
                }
                float score=(hits>=7&&__builtin_popcount(seen)>=3)?sum/sqrtf(den):-INFINITY;
                if (score>best[i]) {best[i]=score;ids[i]=k;}
            }
        }
        free(weight);
        return 0;
    }
}
