// Decode four independent Rice rows in lockstep to overlap the bit-position
// dependencies. Rare long codes, unusual layouts and truncated rows are
// handled by the original checked decoder.
#include "v10_decode.c"

static inline uint64_t peek(const uint8_t *p, unsigned bit) {
    uint64_t v;
    memcpy(&v, p+(bit>>3), sizeof v);
    return __builtin_bswap64(v) << (bit&7);
}

static int four(const uint8_t **src, const unsigned *length, int32_t row[4][8192], int nx) {
    unsigned bit[4], last[4], fs[4];
    for(int j=0;j<4;j++){
        bit[j]=32;
        last[j]=be32(src[j]);
    }
    for(int x=0;x<nx;x+=32){
        int count=nx-x<32 ? nx-x:32;
        for(int j=0;j<4;j++){
            // Descriptors inside the heap have up to seven bytes of
            // lookahead. Never consume a bit beyond the declared row.
            if(bit[j]+5>length[j])return 1;
            unsigned code=peek(src[j],bit[j])>>59;
            if(!code || code>16)return 1;
            fs[j]=code-1;
            bit[j]+=5;
        }
        for(int k=0;k<count;k++){
            unsigned bad=0;
            #pragma clang loop unroll(full)
            for(int j=0;j<4;j++){
                uint64_t a=peek(src[j],bit[j]);
                unsigned z=__builtin_clzll(a|1);
                unsigned n=z+1+fs[j];
                unsigned d=(z<<fs[j]) | ((a>>((64-n)&63)) & ((1u<<fs[j])-1));
                bit[j]+=n;
                bad|=(n>57) | (bit[j]>length[j]);
                last[j]+=(d>>1) ^ (0u-(d&1));
                row[j][x+k]=(int32_t)last[j];
            }
            if(bad)return 1;
        }
    }
    return 0;
}

int decode_four(const uint8_t *table,const uint8_t *heap,int64_t heap_size,
                const uint8_t *mt,const uint8_t *mh,int64_t ms,int nx,int ny,int block,int64_t dither,
                int x0,int x1,int y0,int y1,float *out) {
    if(nx<1 || nx>8192 || block!=32 || dither<1 || x0<0 || x0>=x1 || x1>nx || y0<0 || y0>=y1 || y1>ny)
        return decode_window(table,heap,heap_size,mt,mh,ms,nx,ny,block,dither,x0,x1,y0,y1,out);
    int32_t rows[4][8192];
    float line[8192];
    for(int y=y0;y<y1;y+=4){
        int count=y1-y<4 ? y1-y:4;
        const uint8_t *p[4];
        unsigned bits[4];
        int slow=count<4;
        for(int j=0;j<count;j++){
            const uint8_t *t=table+24LL*(y+j);
            int64_t len=be32(t), offset=be32(t+4);
            if(len<4 || offset+len>heap_size)return 1;
            slow|=offset+len+8>heap_size || len>100000;
            p[j]=heap+offset;
            bits[j]=(unsigned)len*8;
        }
        if(slow || four(p,bits,rows,x1)){
            if(decode_window(table,heap,heap_size,mt,mh,ms,nx,ny,block,dither,x0,x1,y,y+count,out))return 1;
            out+=(x1-x0)*count;
            continue;
        }
        for(int j=0;j<4;j++,out+=x1-x0){
            const uint8_t *t=table+24LL*(y+j);
            unquantize(rows[j],line,x1,y+j+dither-1,be_double(t+8),be_double(t+16));
            if(mt){
                const uint8_t *m=mt+8LL*(y+j);
                int64_t len=be32(m),offset=be32(m+4);
                if(len<1 || offset+2*len>ms || mask_row(mh+offset,len,line,nx))return 1;
            }
            memcpy(out,line+x0,(x1-x0)*sizeof(float));
        }
    }
    return 0;
}
