#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> blur,temporal,blocks;

// Filters reuse buffers. Fresh ones cost more in page faults than the GPU work.
// A plain struct, so a second copy of this library cannot clash with the first.
typedef struct { id<MTLBuffer> a,b,c,list,counter; bool busy; } Scratch;
static Scratch pool[32];
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;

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

static void giveback(Scratch *s){
    pthread_mutex_lock(&lock);
    s->busy=false;
    pthread_mutex_unlock(&lock);
}
static Scratch *borrow(NSUInteger size){
    Scratch *s=NULL;
    pthread_mutex_lock(&lock);
    // Prefer a slot that is already large enough.
    for(int i=0;i<32;i++)if(!pool[i].busy && (!s || (s->a.length<size && pool[i].a.length>s->a.length)))s=pool+i;
    if(s)s->busy=true;
    pthread_mutex_unlock(&lock);
    if(!s)return NULL;
    if(s->a.length<size){
        s->a=[gpu newBufferWithLength:size options:MTLResourceStorageModeShared];
        s->b=[gpu newBufferWithLength:size*2 options:MTLResourceStorageModeShared];
        s->c=[gpu newBufferWithLength:size*2 options:MTLResourceStorageModeShared];
        s->list=[gpu newBufferWithLength:size options:MTLResourceStorageModeShared];
        s->counter=[gpu newBufferWithLength:4 options:MTLResourceStorageModeShared];
    }
    if(s->a && s->b && s->c && s->list && s->counter)return s;
    s->a=nil;
    giveback(s);
    return NULL;
}

// The caller fills s->a and reads the smoothed pair from s->c.
static int filter(Scratch *s,unsigned w,unsigned h,const double *kernel,unsigned r){
    float weights[34];
    for(unsigned i=0;i<=r;i++){
        weights[2*i]=(float)kernel[i];
        weights[2*i+1]=(float)(kernel[i]-weights[2*i]);
    }
    for(unsigned axis=0;axis<2;axis++){
        id<MTLBuffer> src=axis?s->b:s->a, dst=axis?s->c:s->b;
        unsigned params[]={w,h,r,axis};
        *(unsigned *)s->counter.contents=0;
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if(!enc)return 3;
        [enc setComputePipelineState:blur];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:params length:sizeof(params) atIndex:2];
        [enc setBytes:weights length:2*(r+1)*sizeof(float) atIndex:3];
        [enc setBuffer:s->counter offset:0 atIndex:4];
        [enc setBuffer:s->list offset:0 atIndex:5];
        if(finish(cmd,enc,w*h))return 4;
        unsigned n=*(unsigned *)s->counter.contents;
        const unsigned *indices=s->list.contents;
        for(unsigned i=0;i<n;i++)correct(src.contents,dst.contents,indices[i],w,h,r,axis,kernel);
    }
    return 0;
}
static int invalid(unsigned w,unsigned h,unsigned r){return r>16 || w<=r || h<=r || w>INT32_MAX/2/h;}

int filter_image(const float *image,unsigned w,unsigned h,const double *kernel,unsigned r,float *result){
    @autoreleasepool {
        if(invalid(w,h,r))return 1;
        NSUInteger size=(NSUInteger)w*h*sizeof(float);
        Scratch *s=borrow(size);
        if(!s)return 2;
        memcpy(s->a.contents,image,size);
        int code=filter(s,w,h,kernel,r);
        if(!code)memcpy(result,s->c.contents,size*2);
        giveback(s);
        return code;
    }
}

// Normalized convolution, blank where coverage is at most 0.9.
int homogenize_image(const float *image,unsigned w,unsigned h,const double *kernel,unsigned r,float *out){
    @autoreleasepool {
        if(invalid(w,h,r))return 1;
        NSUInteger n=(NSUInteger)w*h;
        Scratch *s=borrow(n*sizeof(float));
        if(!s)return 2;
        memcpy(s->a.contents,image,n*sizeof(float));
        int code=filter(s,w,h,kernel,r);
        const float *c=s->c.contents;
        if(!code)for(NSUInteger i=0;i<n;i++)out[i]=c[2*i+1]>0.9f?c[2*i]/fmaxf(c[2*i+1],1e-6f):NAN;
        giveback(s);
        return code;
    }
}

int place_grid(const float *,int,int,int,int,int,int,const double *,const double *,int,int,
                const float *,const float *,int,int,double,float *,int);
// Smooth only the crop {x0,y0,width,height} that the output grid can touch.
int place_image(const float *image,unsigned w,unsigned h,const unsigned *crop,const double *kernel,unsigned r,
                const double *v,const double *u,int mw,int mh,const float *y,const float *x,int ny,int nx,
                double scale,float *out,int stride){
    @autoreleasepool {
        unsigned x0=crop[0],y0=crop[1],cw=crop[2],ch=crop[3];
        if(x0+cw>w || y0+ch>h || invalid(cw,ch,r))return 1;
        Scratch *s=borrow((NSUInteger)cw*ch*sizeof(float));
        if(!s)return 2;
        float *a=s->a.contents;
        for(unsigned j=0;j<ch;j++)memcpy(a+(size_t)j*cw,image+(size_t)(y0+j)*w+x0,cw*sizeof(float));
        int code=filter(s,cw,ch,kernel,r);
        if(!code)code=place_grid(s->c.contents,cw,ch,x0,y0,w,h,v,u,mw,mh,y,x,ny,nx,scale,out,stride);
        giveback(s);
        return code;
    }
}
// A frame is a pooled buffer that the caller decodes into, so a CCD reaches
// the GPU without copies. Every opened frame must be closed.
int frame_open(size_t pixels,float **data){
    @autoreleasepool {
        Scratch *s=borrow(pixels*sizeof(float));
        if(!s)return -1;
        *data=s->a.contents;
        return (int)(s-pool);
    }
}
void frame_close(int slot){if(slot>=0 && slot<32)giveback(pool+slot);}

// Frees the buffers of idle slots and returns how many slots held some. A
// long-lived build worker calls it between tiles, so it does not keep
// gigabytes while the search runs. Later calls allocate fresh buffers.
int pool_release(void){
    int n=0;
    pthread_mutex_lock(&lock);
    for(int i=0;i<32;i++)if(!pool[i].busy && pool[i].a){
        pool[i].a=nil;pool[i].b=nil;pool[i].c=nil;pool[i].list=nil;pool[i].counter=nil;n++;
    }
    pthread_mutex_unlock(&lock);
    return n;
}

static int medians(id<MTLBuffer> src,unsigned w,unsigned h,float *out){
    NSUInteger size=(w/128)*(h/128)*sizeof(float);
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
int frame_medians(int slot,unsigned w,unsigned h,float *out){
    @autoreleasepool {
        if(slot<0 || slot>=32 || w<128 || h<128 || pool[slot].a.length<(NSUInteger)w*h*4)return 1;
        return medians(pool[slot].a,w,h,out);
    }
}
// The frame holds the packed window {x0,x1,y0,y1} of a w by h CCD.
int frame_place(int slot,const int *win,unsigned w,unsigned h,const double *kernel,unsigned r,
                const double *v,const double *u,int mw,int mh,const float *y,const float *x,int ny,int nx,
                double scale,float *out,int stride){
    @autoreleasepool {
        unsigned cw=win[1]-win[0],ch=win[3]-win[2];
        if(slot<0 || slot>=32 || invalid(cw,ch,r) || pool[slot].a.length<(NSUInteger)cw*ch*4)return 1;
        Scratch *s=pool+slot;
        int code=filter(s,cw,ch,kernel,r);
        if(!code)code=place_grid(s->c.contents,cw,ch,win[0],win[2],w,h,v,u,mw,mh,y,x,ny,nx,scale,out,stride);
        return code;
    }
}

int block_medians(const float *a,unsigned w,unsigned h,float *out){
    @autoreleasepool {
        if(!blocks || w<128 || h<128 || w>INT32_MAX/h)return 1;
        return medians([gpu newBufferWithBytes:a length:(NSUInteger)w*h*sizeof(float) options:MTLResourceStorageModeShared],w,h,out);
    }
}
