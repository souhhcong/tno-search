// Reuse the original blur, frame lifetime and checked command submission.
// Redirect both placement entry points in this library only.
#define place_grid metal_place
#include "v10_prep.m"
#undef place_grid
#include <unistd.h>

static id<MTLComputePipelineState> placement,nightly,matched;
int maps_open(const char *source) {
    @autoreleasepool {
        int rc=initialize(source);
        if(rc || gpu.argumentBuffersSupport!=MTLArgumentBuffersTier2)return 10+rc;
        NSError *error=nil;
        MTLCompileOptions *options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        id<MTLLibrary> lib=[gpu newLibraryWithSource:[NSString stringWithUTF8String:source]
                                            options:options error:&error];
        if(!lib){NSLog(@"%@",error);return 15;}
        placement=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"resample"] error:&error];
        nightly=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"nightly"] error:&error];
        matched=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matched"] error:&error];
        if(!placement || !nightly || !matched){NSLog(@"%@",error);return 16;}
        return 0;
    }
}

static id<MTLBuffer> buffer(size_t bytes) {
    return [gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

int place_grid(const float *,int,int,int,int,int,int,const double *,const double *,int,int,
               const float *,const float *,int,int,double,float *,int);

int metal_place(const float *p,int cw,int ch,int x0,int y0,int w,int h,const double *v,const double *u,
                int mw,int mh,const float *y,const float *x,int ny,int nx,double scale,float *out,int stride) {
    if(nx<=0 || ny<=0 || nx>INT_MAX/ny || mw<=0 || mh<=0 || mw>INT_MAX/mh)return 20;
    // The input is the exclusive caller's filtered frame. Wrap its storage
    // without copying, leaving the frame alive until the command completes.
    size_t page=getpagesize(), bytes=(size_t)cw*ch*8;
    id<MTLBuffer> src=[gpu newBufferWithBytesNoCopy:(void *)p length:(bytes+page-1)/page*page
                                           options:MTLResourceStorageModeShared deallocator:nil];
    id<MTLBuffer> mesh=buffer((size_t)mw*mh*16), axis=buffer(((size_t)nx+ny)*4);
    size_t length=(size_t)ny*nx*4;
    id<MTLBuffer> dst=buffer(length), list=buffer(length), counter=buffer(4);
    if(!src || !mesh || !axis || !dst || !list || !counter)return 21;
    float *m=mesh.contents;
    for(int i=0;i<mw*mh;i++,m+=4){
        m[0]=u[i];m[1]=v[i];m[2]=u[i]-m[0];m[3]=v[i]-m[1];
    }
    memcpy(axis.contents,x,nx*4UL);
    memcpy((float *)axis.contents+nx,y,ny*4UL);
    int dims[]={nx,ny,mw,mh},crop[]={x0,y0,cw,ch};
    float factor[]={(float)scale,scale-(float)scale};
    *(unsigned *)counter.contents=0;
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    if(!enc)return 22;
    [enc setComputePipelineState:placement];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:mesh offset:0 atIndex:1];
    [enc setBuffer:axis offset:0 atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    [enc setBytes:crop length:sizeof(crop) atIndex:4];
    [enc setBytes:factor length:sizeof(factor) atIndex:5];
    [enc setBuffer:dst offset:0 atIndex:6];
    [enc setBuffer:counter offset:0 atIndex:7];
    [enc setBuffer:list offset:0 atIndex:8];
    if(finish(cmd,enc,nx*ny))return 23;
    const unsigned *indices=list.contents;
    float *result=dst.contents;
    for(unsigned j=0;j<*(unsigned *)counter.contents;j++){
        unsigned i=indices[j];
        result[i]=NAN;
        if(place_grid(p,cw,ch,x0,y0,w,h,v,u,mw,mh,y+i/nx,x+i%nx,1,1,scale,result+i,1))return 24;
    }
    for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){
        float z=result[j*nx+i];
        if(isfinite(z))out[(size_t)j*stride+i]=z;
    }
    return 0;
}

static void repair_filter(const float *a,float *dst,int i,int w,int h,int r,int axis,
                          const double *k,const double *k2) {
    int x=i%w,y=i/w;
    for(int c=0;c<2;c++){
        const double *weights=c?k2:k;
        double sum=(double)a[2*i+c]*weights[r];
        for(int d=r;d>0;d--){
            int j=axis?reflect(y-d,h)*w+x:y*w+reflect(x-d,w);
            int l=axis?reflect(y+d,h)*w+x:y*w+reflect(x+d,w);
            sum=fma((double)a[2*j+c]+a[2*l+c],weights[r+d],sum);
        }
        dst[2*i+c]=sum;
    }
}

static int strip(Scratch *s,int first,int last,int origin,const float **images,const float *weight,int n,int w,int h,const double *k,
                 const double *k2,int r,float *psi,float *phi) {
    @autoreleasepool {
        if(n<1 || n>128 || r<0 || r>64 || w<=r || h<=r || w>INT_MAX/2/h)return 30;
        size_t size=(size_t)w*h*4, page=getpagesize();
        id<MTLBuffer> a=s->b, b=s->c, list=s->list, counter=s->counter;
        if(!a || !b || !list || !counter)return 31;
        uint64_t addr[128];
        float weights[256], kernel[65][4];
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if(!enc)return 32;
        [enc setComputePipelineState:nightly];
        for(int j=0;j<n;j++){
            id<MTLBuffer> src=nil;
            const float *start=images[j]+(size_t)origin*w;
            // The halo rarely starts at a page boundary. Wrap the enclosing
            // pages and offset the GPU address to the first row of the strip.
            size_t skip=(uintptr_t)start%page;
            if(size>=page && (uintptr_t)images[j]%page==0)
                src=[gpu newBufferWithBytesNoCopy:(void *)((uintptr_t)start-skip) length:(size+skip+page-1)/page*page
                                          options:MTLResourceStorageModeShared deallocator:nil];
            if(!src){
                skip=0;
                src=[gpu newBufferWithBytes:start length:size options:MTLResourceStorageModeShared];
            }
            if(!src){[enc endEncoding];return 33;}
            addr[j]=src.gpuAddress+skip;
            [enc useResource:src usage:MTLResourceUsageRead];
            weights[2*j]=weight[j];weights[2*j+1]=sqrtf(weight[j]);
        }
        [enc setBytes:addr length:n*8 atIndex:0];
        [enc setBytes:weights length:n*8 atIndex:1];
        [enc setBytes:&n length:4 atIndex:2];
        [enc setBuffer:a offset:0 atIndex:3];
        if(finish(cmd,enc,w*h))return 34;
        for(int d=0;d<=r;d++){
            float *t=kernel[d];
            t[0]=k[r+d];t[1]=k2[r+d];t[2]=k[r+d]-t[0];t[3]=k2[r+d]-t[1];
        }
        for(int axis=0;axis<2;axis++){
            int dims[]={w,h,r,axis};
            *(unsigned *)counter.contents=0;
            cmd=[queue commandBuffer];enc=[cmd computeCommandEncoder];
            if(!enc)return 35;
            [enc setComputePipelineState:matched];
            [enc setBuffer:a offset:0 atIndex:0];
            [enc setBuffer:b offset:0 atIndex:1];
            [enc setBytes:dims length:sizeof(dims) atIndex:2];
            [enc setBytes:kernel length:16*(r+1) atIndex:3];
            [enc setBuffer:counter offset:0 atIndex:4];
            [enc setBuffer:list offset:0 atIndex:5];
            if(finish(cmd,enc,w*h))return 36;
            const unsigned *idx=list.contents;
            for(unsigned j=0;j<*(unsigned *)counter.contents;j++)
                repair_filter(a.contents,b.contents,idx[j],w,h,r,axis,k,k2);
            id<MTLBuffer> tmp=a;a=b;b=tmp;
        }
        const float *pair=a.contents;
        for(int i=(first-origin)*w;i<(last-origin)*w;i++){
            psi[origin*w+i]=pair[2*i];
            phi[origin*w+i]=pair[2*i+1];
        }
        return 0;
    }
}

// Eight nights may be in flight at once. Keep just one strip per night,
// including the vertical filter halo. Only the true image edges reflect.
int maps_combine(const float **images,const float *weight,int n,int w,int h,const double *k,
                 const double *k2,int r,float *psi,float *phi) {
    @autoreleasepool {
        if(n<1 || n>128 || r<0 || r>64 || w<=r || h<=r || w>INT_MAX/2/h)return 30;
        const int rows=384;
        Scratch *s=borrow((size_t)w*MIN(h,rows+2*r)*4);
        if(!s)return 37;
        int rc=0;
        for(int y=0;y<h && !rc;y+=rows){
            int end=MIN(y+rows,h), origin=MAX(0,y-r), stop=MIN(end+r,h);
            rc=strip(s,y,end,origin,images,weight,n,w,stop-origin,k,k2,r,psi,phi);
        }
        giveback(s);
        return rc;
    }
}
