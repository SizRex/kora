//! Lean-A, native BSHD and packed two-stream kernels for HIP and CUDA.
//!
//! Launches enqueue work on the supplied stream. Keep allocations and the module
//! alive through completion (including graph replay). Sizes count elements.
//! T is f32 or BF16 storage (u16). Parameter gradients are FP32. Unless noted,
//! partials have one row per token (one per head-row for QK). Sum the leading
//! axis with reduce_f32_partials. M = B*T, D = width, H = number of heads.
//! The launch table below specifies buffer extents in ABI order.
//!
//! The fused mHC2 read requires D divisible by four and at most 1024.
//! It saves one more inverse RMS per row and accepts either gain convention.
//! grouped=1 uses gain_vec order and emits ceil(M/4) gain gradient rows.
//! grouped=2 preserves this order within each row and emits min(M,4096) rows.
//! The mHC2 read saves five controls per token. Backpropagate the write,
//! then the branch, then the read with accum=1, followed by mhc2_proj_bwd.
//! For KDA run prep per Q/K tensor, then kda_gates separately. Reduce dra
//! over tokens to get the bias gradient. For V3 keep the memory lookup
//! separate from each injection site. Apply engram_gate, the site's linear
//! projection, then engram_write. The caller supplies detached RMS scales
//! and differentiates the linear projection with its normal GEMM path.

use crate::hip::{HipBuffer, HipFunction, HipModule, HipRuntime, HipStream};
use crate::hiprtc::HiprtcCompiler;
use std::{path::Path, sync::Arc};

pub const CORE_HIP: &str = r#"
using B = unsigned short;
#define DEV __device__ __forceinline__
#define KERNEL extern "C" __global__ __launch_bounds__(256)
#define TX int(threadIdx.x)
#define ROW int(blockIdx.x)
#define IDX (ROW*256+TX)
#define COL(c,n) for(int c=TX;c<(n);c+=256)

DEV float up(B b) { return __uint_as_float(unsigned(b)<<16); }
DEV B down(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    B r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
    // Keep the host oracle's canonical NaN, including for signaling inputs.
    return x!=x?B(0x7fc0):r;
#else
    unsigned b=__float_as_uint(x);
    if ((b&0x7fffffffu)>0x7f800000u) return 0x7fc0u;
    return B((b+0x7fffu+((b>>16)&1u))>>16);
#endif
}
DEV float get(const void* p,int i,int bf) {
    return bf ? up(((const B*)p)[i]) : ((const float*)p)[i];
}
DEV void put(void* p,int i,float x,int bf) {
    if(bf) ((B*)p)[i]=down(x); else ((float*)p)[i]=x;
}
DEV void save(float* p,int i,float x,int acc) { p[i]=acc?p[i]+x:x; }
DEV float sig(float x) { return 1.f/(1.f+expf(-x)); }
DEV float wave(float x) {
    #pragma unroll
    for(int k=16;k;k>>=1) x+=__shfl_xor(x,k,32);
    return x;
}
// Shared scratch normally needs a second barrier before reuse. The two
// read-adjoint sums have distinct slots, separated by the next row's gain.
template<int Waves=8,int Slot=0> DEV float sum(float x) {
    __shared__ float tmp[8];
    int l=TX&31;
    x=wave(x);
    if(!l) tmp[TX>>5]=x;
    __syncthreads();
    float v=l<Waves?tmp[l]:0.f;
    if constexpr(Slot==0) __syncthreads();
    return wave(v);
}
union Pack { uint4 u; B b[8]; float f[4]; };
DEV Pack load16(const void* p) { Pack a; a.u=*(const uint4*)p; return a; }
DEV void store16(void* p,Pack a) { *(uint4*)p=a.u; }

// Native vector arithmetic with the HIP float4 / uint2 memory layout.
#ifdef __CUDACC__
// CUDA float4 has no indexing or arithmetic operators.
struct alignas(16) F4 {
    float x,y,z,w;
    DEV float& operator[](int i) { return i==0?x:i==1?y:i==2?z:w; }
};
DEV F4 operator+(F4 a,F4 b) { return {a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w}; }
DEV F4 operator-(F4 a,F4 b) { return {a.x-b.x,a.y-b.y,a.z-b.z,a.w-b.w}; }
DEV F4 operator*(F4 a,F4 b) { return {a.x*b.x,a.y*b.y,a.z*b.z,a.w*b.w}; }
DEV F4 operator*(F4 a,float s) { return {a.x*s,a.y*s,a.z*s,a.w*s}; }
DEV F4 operator*(float s,F4 a) { return a*s; }
DEV F4 operator/(F4 a,float s) { return {a.x/s,a.y/s,a.z/s,a.w/s}; }
DEV F4& operator+=(F4& a,F4 b) { return a=a+b; }
DEV F4 operator+(F4 a,float s) { return {a.x+s,a.y+s,a.z+s,a.w+s}; }
DEV bool aligned4(const void* p,int bf=0) {
    return !(reinterpret_cast<unsigned long long>(p)&(bf?7:15));
}
DEV F4 load4(const float* p) {
    float4 a=*(const float4*)p;
    return {a.x,a.y,a.z,a.w};
}
DEV void store4(float* p,F4 a) { *(float4*)p=float4{a.x,a.y,a.z,a.w}; }
#else
using F4 = float __attribute__((ext_vector_type(4)));
DEV bool aligned4(const void* p,int bf=0) {
    return !(reinterpret_cast<__UINTPTR_TYPE__>(p)&(bf?7:15));
}
DEV F4 load4(const float* p) { return __builtin_bit_cast(F4,*(const float4*)p); }
DEV void store4(float* p,F4 a) { *(float4*)p=__builtin_bit_cast(float4,a); }
#endif
DEV F4 unpack4(const B* p) {
    uint2 a=*(const uint2*)p;
    return F4{up(B(a.x)),up(B(a.x>>16)),up(B(a.y)),up(B(a.y>>16))};
}
DEV void pack4(B* p,F4 a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // PTX places the first input in the upper half of the packed word.
    unsigned lo,hi;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(a.y), "f"(a.x));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(a.w), "f"(a.z));
    if(a.x!=a.x) lo=(lo&0xffff0000u)|0x7fc0u;
    if(a.y!=a.y) lo=(lo&0xffffu)|0x7fc00000u;
    if(a.z!=a.z) hi=(hi&0xffff0000u)|0x7fc0u;
    if(a.w!=a.w) hi=(hi&0xffffu)|0x7fc00000u;
#else
    unsigned lo=down(a[0])|(unsigned(down(a[1]))<<16);
    unsigned hi=down(a[2])|(unsigned(down(a[3]))<<16);
#endif
    *(uint2*)p=uint2{lo,hi};
}

// Each launch covers 2048 elements per block. Stripe the two vectors so
// adjacent lanes issue contiguous loads and stores in both instructions.
template<class In,class Out> DEV void convert(const In* x,Out* y,int n) {
    int base=ROW*2048;
    if(aligned4(x,sizeof(In)==2) && aligned4(y,sizeof(Out)==2)) {
        #pragma unroll
        for(int j=0;j<2;j++) {
            int i=base+4*TX+j*1024;
            if(i+3<n) {
                if constexpr(sizeof(In)==4) pack4(y+i,load4(x+i));
                else store4(y+i,unpack4(x+i));
            }
        }
        if(!(n&3) || ROW!=((n-1)>>11)) return;
        base=n&~3;
    }
    for(int i=base+TX;i<n && i<ROW*2048+2048;i+=256) {
        if constexpr(sizeof(In)==4) y[i]=down(x[i]);
        else y[i]=up(x[i]);
    }
}
KERNEL void f32_to_bf16(const float* x,B* y,int n) {
    convert(x,y,n);
}
KERNEL void bf16_to_f32(const B* x,float* y,int n) {
    convert(x,y,n);
}
KERNEL void add_f32(const float* x,float* y,int n,float scale) {
    int i=IDX*4;
    if(i+3<n) {
        Pack a=load16(x+i), b=load16(y+i);
        for(int j=0;j<4;j++) b.f[j]+=scale*a.f[j];
        store16(y+i,b);
    } else for(;i<n;i++) y[i]+=scale*x[i];
}
KERNEL void add_bf16_to_bf16(const B* x,B* y,int n) {
    int i=IDX*8;
    if(i+7<n) {
        Pack a=load16(x+i), b=load16(y+i);
        for(int j=0;j<8;j++) b.b[j]=down(up(b.b[j])+up(a.b[j]));
        store16(y+i,b);
    } else for(;i<n;i++) y[i]=down(up(y[i])+up(x[i]));
}
KERNEL void scale_f32(float* y,int n,float scale) {
    int i=IDX*4;
    if(i+3<n) {
        Pack a=load16(y+i);
        for(int j=0;j<4;j++) a.f[j]*=scale;
        store16(y+i,a);
    } else for(;i<n;i++) y[i]*=scale;
}
template<class T> DEV void clear_vec(T* y,int n) {
    const int k=16/sizeof(T);
    int i=IDX*k;
    if(i+k<=n) { Pack a={}; store16(y+i,a); }
    else for(;i<n;i++) y[i]=0;
}
KERNEL void zero_f32(float* y,int n) { clear_vec(y,n); }
KERNEL void zero_bf16(B* y,int n) { clear_vec(y,n); }
// Stage four groups of four independent, coalesced reads before consuming
// them. Keep the per-thread addition order even for long Q/K head reductions.
DEV float column_sum(const float* x,int rows,int cols,int c,int r,int step) {
    float a=0;
    for(;r<rows-15*step;r+=16*step) {
        float v[16];
        #pragma unroll
        for(int j=0;j<16;j++) v[j]=x[(r+j*step)*cols+c];
        // Keep LLVM from scheduling a wait after the first load (no HW fence).
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for(int j=0;j<16;j++) a+=v[j];
    }
    for(;r<rows-3*step;r+=4*step) {
        #pragma unroll
        for(int j=0;j<4;j++) a+=x[(r+j*step)*cols+c];
    }
    for(;r<rows;r+=step) a+=x[r*cols+c];
    return a;
}
DEV void reduce_columns(const float* x,float* y,int blocks,int cols,int accum,int tile_id) {
    __shared__ float tile[8][32];
    int lane=TX&31,wid=TX>>5,c=tile_id*32+lane;
    float a=0;
    if(cols>=32) {
        if(c<cols) a=column_sum(x,blocks,cols,c,wid,8);
    } else {
        // Pack full rows, including non-power-of-two widths, into the block.
        int step=256/cols, r=TX/cols;
        c=TX-r*cols;
        if(r<step) a=column_sum(x,blocks,cols,c,r,step);
        if(cols&(cols-1)) {
            // The column boundaries drift between waves. Gather the packed
            // subtotals into padded lane groups in wave zero before shuffling.
            tile[wid][lane]=a;
            __syncthreads();
            if(wid) return;
            int w=cols<=4?4:cols<=8?8:cols<=16?16:32;
            c=lane&(w-1);
            a=0;
            if(c<cols) for(int j=lane/w;j<step;j+=32/w) {
                int i=j*cols+c;
                a+=tile[i>>5][i&31];
            }
            for(int k=16;k>=w;k>>=1) a+=__shfl_xor(a,k,32);
            if(lane<cols) save(y,lane,a,accum);
            return;
        }
        for(int k=16;k>=cols;k>>=1) a+=__shfl_xor(a,k,32);
    }
    if(lane<cols) tile[wid][lane]=a;
    __syncthreads();
    if(!wid && lane<cols && c<cols) {
        float total=0;
        #pragma unroll
        for(int j=0;j<8;j++) total+=tile[j][lane];
        save(y,c,total,accum);
    }
}

KERNEL void reduce_f32_partials(const float* x,float* y,int blocks,int cols,int accum) {
    reduce_columns(x,y,blocks,cols,accum,ROW);
}
DEV int split_row(int part,int rows,int parts) {
    return int((long long)part*rows/parts);
}
KERNEL void reduce_f32_split(const float* x,float* mid,int blocks,int cols,int splits) {
    int tiles=1+(cols-1)/32,sp=ROW/tiles,tile=ROW-sp*tiles;
    int r0=split_row(sp,blocks,splits),r1=split_row(sp+1,blocks,splits);
    x+=r0*cols; mid+=sp*cols;
    // Each wave loads four rows of eight vectors. Fold those four groups
    // before the eight waves exchange their sums in shared memory.
    if(cols>=32 && !(cols&3) && aligned4(x) && aligned4(mid)) {
        __shared__ F4 partial[8][8];
        int lane=TX&31,wid=TX>>5,c=tile*32+(lane&7)*4;
        F4 a={};
        if(c<cols) {
            #pragma unroll 4
            for(int r=TX>>3;r<r1-r0;r+=32) a+=load4(x+r*cols+c);
        }
        #pragma unroll
        for(int j=0;j<4;j++) {
            a[j]+=__shfl_xor(a[j],16,32);
            a[j]+=__shfl_xor(a[j],8,32);
        }
        if(lane<8) partial[wid][lane]=a;
        __syncthreads();
        if(TX<8 && c<cols) {
            F4 total={};
            #pragma unroll
            for(int j=0;j<8;j++) total+=partial[j][lane];
            store4(mid+c,total);
        }
    } else reduce_columns(x,mid,r1-r0,cols,0,tile);
}

template<class T> DEV void norm(const T* x,const float* w,B* y,float* inv,int d,float eps,int zc) {
    x+=ROW*d; y+=ROW*d;
    float sq=0;
    if(!(d&7)) {
        for(int i=TX*8;i<d;i+=2048) {
            Pack a=load16(x+i);
            if(sizeof(T)==2) {
                for(int j=0;j<8;j++) { float u=up(a.b[j]); sq+=u*u; }
            } else {
                Pack b=load16(x+i+4);
                for(int j=0;j<4;j++) sq+=a.f[j]*a.f[j]+b.f[j]*b.f[j];
            }
        }
    } else COL(i,d) { float u=get(x,i,sizeof(T)==2); sq+=u*u; }
    float r=rsqrtf(sum(sq)/d+eps);
    if(!TX) inv[ROW]=r;
    if(!(d&7)) {
        for(int i=TX*8;i<d;i+=2048) {
            Pack z;
            Pack a=load16(x+i), b={};
            if(sizeof(T)==4) b=load16(x+i+4);
            for(int k=0;k<2;k++) {
                Pack g=load16(w+i+4*k);
                for(int j=0;j<4;j++) {
                    float v=sizeof(T)==2?up(a.b[k*4+j]):(k?b.f[j]:a.f[j]);
                    z.b[k*4+j]=down(v*r*(g.f[j]+zc));
                }
            }
            store16(y+i,z);
        }
    } else COL(i,d) y[i]=down(get(x,i,sizeof(T)==2)*r*(w[i]+zc));
}
KERNEL void rmsnorm_fwd_bf16(const B* x,const float* w,B* y,float* inv,int m,int d,float eps,int zc) {
    norm(x,w,y,inv,d,eps,zc);
}
KERNEL void rmsnorm_fwd_f32_in_bf16_out(const float* x,const float* w,B* y,float* inv,int m,int d,float eps,int zc) {
    norm(x,w,y,inv,d,eps,zc);
}
KERNEL void rmsnorm_bwd_bf16(const void* x,const B* dy,const float* w,const float* inv,float* dx,float* dg,int m,int d,int zc,int accum,int bf) {
    int base=ROW*d;
    float r=inv[ROW], dot=0;
    COL(c,d) dot+=get(x,base+c,bf)*up(dy[base+c])*(w[c]+zc);
    float k=sum(dot)*r*r/d;
    COL(c,d) {
        int i=base+c;
        float v=get(x,i,bf), g=up(dy[i]);
        save(dx,i,r*(g*(w[c]+zc)-v*k),accum);
        dg[i]=g*v*r;
    }
}

// One wave per head. The KDA variant recomputes SiLU and the L2 norm on backward.
template<bool Kda,bool Back> DEV void heads(const void* x,const float* w,const void* dy,
    void* out,float* inv,const float* saved,float* dg,int rows,float eps,int zc,int bf) {
    int row=IDX>>5, lane=TX&31;
    if(row>=rows) return;
    float u[2],v[2],g[2],a[2],s[2],sq=0;
    for(int j=0;j<2;j++) {
        int c=lane+j*32;
        u[j]=get(x,row*64+c,bf);
        sq+=u[j]*u[j];
    }
    float r=Back?saved[row]:rsqrtf(wave(sq)/64.f+eps);
    if(!Back && !lane) inv[row]=r;
    float ss=0,dot=0;
    for(int j=0;j<2;j++) {
        int c=lane+j*32;
        v[j]=u[j]*r*(w[c]+zc);
        s[j]=Kda?sig(v[j]):1.f;
        a[j]=v[j]*s[j];
        ss+=a[j]*a[j];
        if(Back) { g[j]=get(dy,row*64+c,bf); dot+=g[j]*a[j]; }
    }
    float len=Kda?sqrtf(wave(ss)):1.f, ir=1.f/fmaxf(1e-6f,len);
    if(!Back) {
        for(int j=0;j<2;j++) put(out,row*64+lane+j*32,a[j]*ir,bf);
        return;
    }
    float corr=Kda && len>=1e-6f?wave(dot)*ir*ir:0.f;
    dot=0;
    for(int j=0;j<2;j++) {
        int c=lane+j*32;
        if(Kda) g[j]=(g[j]-a[j]*corr)*ir*s[j]*(1.f+v[j]*(1.f-s[j]));
        dg[row*64+c]=g[j]*u[j]*r;
        g[j]*=w[c]+zc;
        dot+=g[j]*u[j];
    }
    float k=wave(dot)*r*r/64.f;
    for(int j=0;j<2;j++) put(out,row*64+lane+j*32,r*(g[j]-u[j]*k),bf);
}
KERNEL void qk_rmsnorm_bshd_fwd(const void* x,const float* w,void* y,float* inv,int rows,float eps,int zc,int bf) {
    heads<false,false>(x,w,nullptr,y,inv,nullptr,nullptr,rows,eps,zc,bf);
}
KERNEL void qk_rmsnorm_bshd_bwd(const void* x,const float* w,const void* dy,const float* inv,void* dx,float* dg,int rows,int zc,int bf) {
    heads<false,true>(x,w,dy,dx,nullptr,inv,dg,rows,0,zc,bf);
}
KERNEL void kda_qk_prep_fwd(const void* x,const float* w,void* y,float* inv,int rows,float eps,int zc,int bf) {
    heads<true,false>(x,w,nullptr,y,inv,nullptr,nullptr,rows,eps,zc,bf);
}
KERNEL void kda_qk_prep_bwd(const void* x,const float* w,const void* dy,const float* inv,void* dx,float* dg,int rows,int zc,int bf) {
    heads<true,true>(x,w,dy,dx,nullptr,inv,dg,rows,0,zc,bf);
}
// Launch separately from Q and K: G can differ from H, and alpha may be scalar or diagonal.
KERNEL void kda_gates_fwd(const float* raw_a,const float* bias,const float* raw_b,float* alpha,float* beta,int m,int groups,int width) {
    int i=IDX;
    if(i<m*groups*width) alpha[i]=sig(raw_a[i]+bias[i%(groups*width)]);
    if(i<m*groups) beta[i]=2.f*sig(raw_b[i]-1.09861228866811f);
}
KERNEL void kda_gates_bwd(const float* alpha,const float* beta,const float* da,const float* db,float* dra,float* drb,int m,int groups,int width) {
    int i=IDX;
    if(i<m*groups*width) dra[i]=da[i]*alpha[i]*(1.f-alpha[i]);
    if(i<m*groups) drb[i]=db[i]*beta[i]*(1.f-.5f*beta[i]);
}

// The same arithmetic handles a single column and four aligned columns.
template<class V> DEV V readv(const void* p,int i,int bf=0) {
    if constexpr(sizeof(V)==4) return get(p,i,bf);
    else return bf?unpack4((const B*)p+i):load4((const float*)p+i);
}
template<class V> DEV void writev(void* p,int i,V a,int bf=0) {
    if constexpr(sizeof(V)==4) put(p,i,a,bf);
    else if(bf) pack4((B*)p+i,a);
    else store4((float*)p+i,a);
}
template<class V> DEV void savev(float* p,int i,V a,int accum) {
    if(accum) a=readv<V>(p,i)+a;
    writev(p,i,a);
}
DEV float madd(float a,float x,float y) { return a+x*y; }
DEV float madd(float a,F4 x,F4 y) {
    #pragma unroll
    for(int j=0;j<4;j++) a+=x[j]*y[j];
    return a;
}
// One block barrier for the whole set of control derivatives. Each call
// owns its scratch for the rest of the kernel.
template<int N> DEV void controls(float (&a)[N],int count=N) {
    __shared__ float tmp[N][8];
    int l=TX&31;
    #pragma unroll
    for(int j=0;j<N;j++) if(j<count) {
        float v=wave(a[j]);
        if(!l) tmp[j][TX>>5]=v;
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<N;j++) if(j<count) a[j]=wave(l<8?tmp[j][l]:0.f);
}
// A projection row has four coefficients, even on the scalar path.
DEV F4 projection(const float* p) {
    if(aligned4(p)) return load4(p);
    return F4{p[0],p[1],p[2],p[3]};
}
DEV F4 project(F4 t,float x,const float* p) { return t+x*projection(p); }
DEV F4 project(F4 t,F4 x,const float* p) {
    #pragma unroll
    for(int j=0;j<4;j++) t+=x[j]*load4(p+4*j);
    return t;
}
template<class V> DEV V adjoint(const float* p,F4 g) {
    if constexpr(sizeof(V)==4) return madd(0.f,projection(p),g);
    else {
        F4 v;
        #pragma unroll
        for(int j=0;j<4;j++) v[j]=madd(0.f,load4(p+4*j),g);
        return v;
    }
}

// Burn packed mHC2. aux = [mix, read, post0, post1, inv_rms] per token.
// The write adjoint returns three control derivatives. Feed them to the read
// adjoint together with the gradient through the branch, then reduce dproj.
template<class V,bool Cache=false> DEV float read_controls(const float* x,const float* proj,float* aux,int d,int ortho,V* first=nullptr,V* second=nullptr) {
    constexpr int n=sizeof(V)/4;
    float sq=0;
    F4 t={};
    for(int c=TX*n;c<2*d;c+=256*n) {
        V v=readv<V>(x,c);
        if constexpr(Cache) {
            if(c<d) *first=v;
            else second[(c-d)/n]=v;
        }
        sq=madd(sq,v,v);
        t=project(t,v,proj+4*c);
    }
    float s[5]={sq,t[0],t[1],t[2],t[3]};
    controls(s);
    float r=rsqrtf(s[0]/(2*d)+1e-5f);
    float a=sig(s[2]*r);
    if(!TX) {
        aux+=ROW*5;
        aux[0]=ortho?s[1]*r:sig(s[1]*r+3.f); aux[1]=a;
        aux[2]=2.f*sig(s[3]*r+.2f); aux[3]=2.f*sig(s[4]*r-.2f); aux[4]=r;
    }
    return a;
}
template<class V> DEV void read_streams(const float* x,const float* proj,void* y,float* aux,int d,int ortho,int bf) {
    constexpr int n=sizeof(V)/4;
    x+=ROW*2*d;
    float a=read_controls<V>(x,proj,aux,d,ortho);
    for(int c=TX*n;c<d;c+=256*n)
        writev(y,ROW*d+c,a*readv<V>(x,c)+(1.f-a)*readv<V>(x,d+c),bf);
}
KERNEL void mhc2_read_fwd(const float* x,const float* proj,void* y,float* aux,int m,int d,int ortho,int bf) {
    if(!(d&3) && aligned4(x) && aligned4(proj) && aligned4(y,bf))
        read_streams<F4>(x,proj,y,aux,d,ortho,bf);
    else read_streams<float>(x,proj,y,aux,d,ortho,bf);
}
// Only lane zero needs u for the adjoint.
struct Rotation { float p,q,u,a,b; };
DEV Rotation rotation(const float* aux,int ortho) {
    Rotation r={};
    if(!(TX&31)) {
        r.u=ortho?tanhf(.5f*aux[0]):0.f;
        float t=1.57079632679f*r.u;
        r.p=ortho?cosf(t):aux[0];
        r.q=ortho?sinf(t):1.f-r.p;
        r.a=aux[2]; r.b=aux[3];
    }
    r.p=__shfl(r.p,0,32); r.q=__shfl(r.q,0,32);
    r.a=__shfl(r.a,0,32); r.b=__shfl(r.b,0,32);
    return r;
}
template<class V> DEV void write_streams(const float* x,const void* delta,const float* aux,float* y,int m,int d,int ortho,int bf) {
    constexpr int n=sizeof(V)/4;
    int row=IDX/32;
    if(row>=m) return;
    Rotation r=rotation(aux+row*5,ortho);
    for(int c=(TX&31)*n;c<d;c+=32*n) {
        int i=row*d+c,b=i+row*d;
        V z=readv<V>(delta,i,bf),v=readv<V>(x,b),w=readv<V>(x,b+d);
        writev(y,b,r.p*v+(ortho?-r.q:r.q)*w+r.a*z);
        writev(y,b+d,r.q*v+r.p*w+r.b*z);
    }
}
KERNEL void mhc2_write_fwd(const float* x,const void* delta,const float* aux,float* y,int m,int d,int ortho,int bf) {
    if(!(d&3) && aligned4(x) && aligned4(delta,bf) && aligned4(y))
        write_streams<F4>(x,delta,aux,y,m,d,ortho,bf);
    else write_streams<float>(x,delta,aux,y,m,d,ortho,bf);
}
template<class V,class Out> DEV void write_grad(const float* x,const void* delta,const float* aux,const float* dy,float* dx,Out* dd,float* dc,int m,int d,int ortho,int accum,int bf) {
    constexpr int n=sizeof(V)/4;
    int row=IDX/32;
    if(row>=m) return;
    Rotation r=rotation(aux+row*5,ortho);
    float p=r.p,q=r.q;
    float s[3]={};
    for(int c=(TX&31)*n;c<d;c+=32*n) {
        int i=row*d+c,b=row*2*d+c;
        // The training graph aliases dy and dx. Read both streams first.
        V g=readv<V>(dy,b),h=readv<V>(dy,b+d);
        V v=readv<V>(x,b),w=readv<V>(x,b+d),z=readv<V>(delta,i,bf);
        savev(dx,b,p*g+q*h,accum);
        savev(dx,b+d,(ortho?-q:q)*g+p*h,accum);
        writev(dd,i,g*r.a+h*r.b,sizeof(Out)==2);
        if(ortho) {
            V dm=h*(p*v-q*w)-g*(q*v+p*w);
            if constexpr(n==1) s[0]+=dm;
            else for(int j=0;j<4;j++) s[0]+=dm[j];
        } else s[0]=madd(s[0],g-h,v-w);
        s[1]=madd(s[1],g,z); s[2]=madd(s[2],h,z);
    }
    #pragma unroll
    for(int j=0;j<3;j++) s[j]=wave(s[j]);
    if(!(TX&31)) {
        dc[row*3]=ortho?s[0]*.7853981634f*(1.f-r.u*r.u):s[0];
        dc[row*3+1]=s[1]; dc[row*3+2]=s[2];
    }
}
KERNEL void mhc2_write_bwd(const float* x,const void* delta,const float* aux,const float* dy,float* dx,float* dd,float* dc,int m,int d,int ortho,int accum,int bf) {
    if(!(d&3) && aligned4(x) && aligned4(delta,bf) && aligned4(dy) && aligned4(dx) && aligned4(dd))
        write_grad<F4>(x,delta,aux,dy,dx,dd,dc,m,d,ortho,accum,bf);
    else write_grad<float>(x,delta,aux,dy,dx,dd,dc,m,d,ortho,accum,bf);
}
// The branch GEMM consumes this gradient in BF16. Routed FFNs also need
// the unrounded gradient for their router and use the FP32 variant above.
KERNEL void mhc2_write_bwd_bf16(const float* x,const void* delta,const float* aux,const float* dy,float* dx,B* dd,float* dc,int m,int d,int ortho,int accum,int bf) {
    if(!(d&3) && aligned4(x) && aligned4(delta,bf) && aligned4(dy) && aligned4(dx) && aligned4(dd,1))
        write_grad<F4>(x,delta,aux,dy,dx,dd,dc,m,d,ortho,accum,bf);
    else write_grad<float>(x,delta,aux,dy,dx,dd,dc,m,d,ortho,accum,bf);
}
template<bool SingleTile=false,int Waves=8,class V> DEV void finish_read_grad(const float* x,const float* proj,const float* aux,const float* dy,const float* dc,float* dx,float* dl,int d,int ortho,int accum,int row,V h,V v,V w,float da) {
    constexpr int n=sizeof(V)/4, stride=256*n;
    // The fused path always fits one tile, so it needs no global dy replay.
    const int width=SingleTile?min(d,stride):d;
    float a=aux[1],r=aux[4];
    V p={},q={};
    F4 g={ortho?dc[0]:dc[0]*aux[0]*(1.f-aux[0]),sum<Waves,1>(da)*a*(1.f-a),
          dc[1]*aux[2]*(1.f-.5f*aux[2]),dc[2]*aux[3]*(1.f-.5f*aux[3])};
    if(TX<4) dl[row*4+TX]=g[TX];
    float dot=0;
    for(int c=TX*n;c<width;c+=stride) {
        p=adjoint<V>(proj+4*c,g); q=adjoint<V>(proj+4*(d+c),g);
        if(!SingleTile && c+stride<d) {
            dot=madd(dot,p,readv<V>(x,c));
            dot=madd(dot,q,readv<V>(x,d+c));
        } else {
            dot=madd(dot,p,v);
            dot=madd(dot,q,w);
        }
    }
    float k=sum<Waves,2>(dot)*r*r/(2*d);
    for(int c=TX*n;c<width;c+=stride) {
        bool replay=!SingleTile && c+stride<d;
        if(replay) {
            V z=readv<V>(dy,c);
            savev(dx,c,z*a+r*(adjoint<V>(proj+4*c,g)-k*readv<V>(x,c)),accum);
            savev(dx,d+c,z*(1.f-a)+r*(adjoint<V>(proj+4*(d+c),g)-k*readv<V>(x,d+c)),accum);
        } else {
            savev(dx,c,h*a+r*(p-k*v),accum);
            savev(dx,d+c,h*(1.f-a)+r*(q-k*w),accum);
        }
    }
}
template<class V> DEV void read_grad(const float* x,const float* proj,const float* aux,const float* dy,const float* dc,float* dx,float* dl,int d,int ortho,int accum) {
    constexpr int n=sizeof(V)/4, stride=256*n;
    x+=ROW*2*d; dx+=ROW*2*d; aux+=ROW*5; dc+=ROW*3; dy+=ROW*d;
    float da=0;
    // For d <= stride, retain both streams and their projections across
    // the reductions. Wider rows reuse the last tile and replay the rest.
    V h={},v={},w={};
    for(int c=TX*n;c<d;c+=stride) {
        h=readv<V>(dy,c); v=readv<V>(x,c); w=readv<V>(x,d+c);
        da=madd(da,h,v-w);
    }
    finish_read_grad(x,proj,aux,dy,dc,dx,dl,d,ortho,accum,ROW,h,v,w,da);
}
KERNEL void mhc2_read_bwd(const float* x,const float* proj,const float* aux,const float* dy,const float* dc,float* dx,float* dl,int m,int d,int ortho,int accum) {
    if(!(d&3) && aligned4(x) && aligned4(proj) && aligned4(dy) && aligned4(dx))
        read_grad<F4>(x,proj,aux,dy,dc,dx,dl,d,ortho,accum);
    else read_grad<float>(x,proj,aux,dy,dc,dx,dl,d,ortho,accum);
}
// One aligned vector per lane, up to 1024 channels. Only the reduction
// changes layout: reproduce gain's 256 scalar lanes or gain_vec's single
// wave of 32 float4 lanes, including its order of multiply-adds.
template<bool Back> DEV float gain_sum(F4 v,F4 g,const float* w,int d,int zc,int grouped) {
    __shared__ F4 aligned_tile[256];
    float* tile=(float*)aligned_tile;
    __shared__ float total;
    if(TX*4<d) store4(tile+4*TX,Back?v*g:v);
    __syncthreads();
    if(grouped) {
        if(TX<32) {
            F4 t={};
            for(int c=TX*4;c<d;c+=128) {
                F4 u=load4(tile+c);
                t+=u*(Back?load4(w+c)+float(zc):u);
            }
            float a=wave((t.x+t.y)+(t.z+t.w));
            if(!TX) total=a;
        }
        __syncthreads();
        return total;
    }
    float t=0;
    COL(c,d) {
        float u=tile[c];
        t+=u*(Back?w[c]+zc:u);
    }
    return sum(t);
}
KERNEL void mhc2_read_zc_rmsnorm_fwd_block(const float* x,const float* proj,const float* w,void* y,float* aux,float* inv,int m,int d,int ortho,int zc,int grouped,int bf) {
    x+=ROW*2*d;
    // Keep the first stream in registers. The barrier in controls() also
    // publishes the second stream, so mixing needs no global input replay.
    __shared__ F4 second[256];
    F4 first={},v={};
    float a=read_controls<F4,true>(x,proj,aux,d,ortho,&first,second);
    int c=TX*4;
    if(c<d) v=a*first+(1.f-a)*second[TX];
    float r=rsqrtf(gain_sum<false>(v,F4{},w,d,zc,grouped)/d+1e-5f);
    if(!TX) inv[ROW]=r;
    if(c<d) writev(y,ROW*d+c,v*r*(load4(w+c)+float(zc)),bf);
}
template<int Waves> DEV void fused_read_grad(const float* x,const float* proj,const float* aux,const void* dy,const float* dc,const float* w,const float* inv,float* dx,float* dl,float* dg,int m,int d,int ortho,int accum,int zc,int grouped,int bf) {
    int c=TX*4,rows=grouped?4:1;
    F4 grad={},weight={};
    if(c<d) weight=load4(w+c)+float(zc);
    // A block owns one partial. Every lane visits the same rows, including
    // the short final group. The two finish_read_grad sums fence tile reuse.
    int first=grouped==2?split_row(ROW,m,gridDim.x):ROW*rows;
    int end=grouped==2?split_row(ROW+1,m,gridDim.x):min(first+rows,m);
    for(int row=first;row<end;row++) {
        const float* src=x+row*2*d;
        const float* ctrl=aux+row*5;
        float a=ctrl[1],r=inv[row];
        F4 v={},u={},z={},g={},h={};
        if(c<d) {
            v=load4(src+c); u=load4(src+d+c);
            z=a*v+(1.f-a)*u;
            g=readv<F4>(dy,row*d+c,bf);
        }
        float q=gain_sum<true>(z,g,w,d,zc,grouped)*r*r/d;
        if(c<d) {
            h=r*(weight*g-q*z);
            if(grouped) grad+=g*r*z;
            else grad=g*r*z;
        }
        float da=madd(0.f,h,v-u);
        finish_read_grad<true,Waves>(src,proj,ctrl,nullptr,dc+row*3,dx+row*2*d,dl,d,ortho,accum,row,h,v,u,da);
    }
    if(c<d) store4(dg+ROW*d+c,grad);
}
KERNEL void mhc2_read_zc_rmsnorm_bwd_block(const float* x,const float* proj,const float* aux,const void* dy,const float* dc,const float* w,const float* inv,float* dx,float* dl,float* dg,int m,int d,int ortho,int accum,int zc,int grouped,int bf) {
    fused_read_grad<8>(x,proj,aux,dy,dc,w,inv,dx,dl,dg,m,d,ortho,accum,zc,grouped,bf);
}

DEV float finish_controls(float sq,F4 t,float* aux,int d,int ortho) {
    float r=rsqrtf(wave(sq)/(2*d)+1e-5f);
    #pragma unroll
    for(int i=0;i<4;i++) t[i]=wave(t[i]);
    float a=sig(t.y*r);
    if(!(TX&31)) {
        aux[0]=ortho?t.x*r:sig(t.x*r+3.f); aux[1]=a;
        aux[2]=2.f*sig(t.z*r+.2f); aux[3]=2.f*sig(t.w*r-.2f); aux[4]=r;
    }
    return a;
}
// Accumulate each lane's full stripe before the five independent butterflies.
template<bool Aligned> DEV float row_controls(const float* x,const float* proj,float* aux,int d,int ortho) {
    int l=TX&31;
    float sq=0;
    F4 t={};
    #pragma unroll 1
    for(int c=4*l;c<2*d;c+=128) {
        F4 v=Aligned?load4(x+c):projection(x+c);
        sq=madd(sq,v,v);
        if constexpr(Aligned) t=project(t,v,proj+4*c);
        else {
            #pragma unroll
            for(int i=0;i<4;i++) t=project(t,v[i],proj+4*(c+i));
        }
    }
    return finish_controls(sq,t,aux,d,ortho);
}
template<bool Aligned> DEV void mix_gain(const float* x,const float* w,void* y,float* inv,int row,int d,float a,int zc,int bf) {
    int l=TX&31;
    F4 sq={};
    #pragma unroll 1
    for(int c=4*l;c<d;c+=128) {
        F4 v=Aligned?load4(x+c):projection(x+c);
        F4 u=Aligned?load4(x+d+c):projection(x+d+c);
        F4 z=a*v+(1.f-a)*u;
        sq+=z*z;
    }
    float r=rsqrtf(wave((sq.x+sq.y)+(sq.z+sq.w))/d+1e-5f);
    if(!l) inv[row]=r;
    #pragma unroll 1
    for(int c=4*l;c<d;c+=128) {
        if constexpr(Aligned) {
            F4 z=a*load4(x+c)+(1.f-a)*load4(x+d+c);
            writev(y,row*d+c,z*r*(load4(w+c)+float(zc)),bf);
        } else {
            F4 z=a*projection(x+c)+(1.f-a)*projection(x+d+c);
            F4 out=z*r*(projection(w+c)+float(zc));
            #pragma unroll
            for(int i=0;i<4;i++) put(y,row*d+c+i,out[i],bf);
        }
    }
}
KERNEL void mhc2_read_zc_rmsnorm_fwd(const float* x,const float* proj,const float* w,void* y,float* aux,float* inv,int m,int d,int ortho,int zc,int grouped,int bf) {
    int row=IDX/32;
    if(row>=m) return;
    x+=row*2*d;
    bool aligned=aligned4(x) && aligned4(proj) && aligned4(w) && aligned4(y,bf);
    float a=aligned?row_controls<true>(x,proj,aux+row*5,d,ortho)
                   :row_controls<false>(x,proj,aux+row*5,d,ortho);
    if(aligned) mix_gain<true>(x,w,y,inv,row,d,a,zc,bf);
    else mix_gain<false>(x,w,y,inv,row,d,a,zc,bf);
}

// Keep the projection order of row_controls: all of stream zero, then
// stream one. Interleaving the streams changes rounding at BF16 ties.
template<int Tiles> DEV void write_read(const float* x,const void* delta,const float* aux,float* y,const float* proj,const float* w,void* z,float* next,float* inv,int row,int d,int ortho,int zc,int bf,int out_bf) {
    int l=TX&31;
    Rotation r=rotation(aux+row*5,ortho);
    float sq=0;
    constexpr int Unroll=Tiles?Tiles:1;
    F4 t={},v[Tiles?Tiles:1],u[Tiles?Tiles:1];
    #pragma unroll Unroll
    for(int j=0;j<(Tiles?Tiles:(d+127)/128);j++) {
        int c=4*l+128*j;
        if(c>=d) break;
        F4 a=load4(x+c),b=load4(x+d+c),g=readv<F4>(delta,row*d+c,bf);
        F4 first=r.p*a+(ortho?-r.q:r.q)*b+r.a*g;
        F4 second=r.q*a+r.p*b+r.b*g;
        store4(y+c,first); store4(y+d+c,second);
        if constexpr(Tiles) { v[j]=first; u[j]=second; }
        __builtin_amdgcn_sched_barrier(0);
        sq=madd(sq,first,first);
        t=project(t,first,proj+4*c);
        __builtin_amdgcn_sched_barrier(0);
    }
    // A partial stripe shifts the owner of the second stream. Rotate
    // accumulators so each lane still consumes only its own stores.
    int shift=(d/4)&31;
    if(shift) {
        sq=__shfl(sq,(l+shift)&31,32);
        #pragma unroll
        for(int i=0;i<4;i++) t[i]=__shfl(t[i],(l+shift)&31,32);
    }
    #pragma unroll Unroll
    for(int j=0;j<(Tiles?Tiles:(d+127)/128);j++) {
        int c=4*l+128*j;
        if(c>=d) break;
        F4 second=Tiles?u[j]:load4(y+d+c);
        sq=madd(sq,second,second);
        t=project(t,second,proj+4*(d+c));
        __builtin_amdgcn_sched_barrier(0);
    }
    if(shift) {
        sq=__shfl(sq,(l-shift)&31,32);
        #pragma unroll
        for(int i=0;i<4;i++) t[i]=__shfl(t[i],(l-shift)&31,32);
    }
    float a=finish_controls(sq,t,next+row*5,d,ortho);
    if constexpr(Tiles) {
        F4 ss={};
        #pragma unroll
        for(int j=0;j<Tiles;j++) {
            v[j]=a*v[j]+(1.f-a)*u[j];
            ss+=v[j]*v[j];
        }
        float ir=rsqrtf(wave((ss.x+ss.y)+(ss.z+ss.w))/d+1e-5f);
        if(!l) inv[row]=ir;
        #pragma unroll
        for(int j=0;j<Tiles;j++) {
            int c=4*l+128*j;
            writev(z,row*d+c,v[j]*ir*(load4(w+c)+float(zc)),out_bf);
        }
    } else mix_gain<true>(y,w,z,inv,row,d,a,zc,out_bf);
}
KERNEL void mhc2_write_read_zc_rmsnorm_fwd(const float* x,const void* delta,const float* aux,float* y,const float* proj,const float* w,void* z,float* next,float* inv,int m,int d,int ortho,int zc,int bf,int out_bf) {
    int row=__builtin_amdgcn_readfirstlane(IDX/32);
    if(row>=m) return;
    x+=row*2*d; y+=row*2*d;
#ifdef __CUDACC__
    // On gfx1100 the full unroll exceeds the register budget.
    if(d==512) return write_read<4>(x,delta,aux,y,proj,w,z,next,inv,row,512,ortho,zc,bf,out_bf);
#endif
    write_read<0>(x,delta,aux,y,proj,w,z,next,inv,row,d,ortho,zc,bf,out_bf);
}

// The butterfly already broadcasts the sum. On AMD, tell the compiler
// that it can use scalar registers for the rest of the row.
DEV float row_sum(float x) {
    float s=wave(x);
#ifdef __CUDACC__
    return s;
#else
    return __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(s)));
#endif
}
// A wave owns a contiguous row slice. Only gain partials survive a row.
// Each lane owns its shared slots, so no inter-lane fence is needed.
template<int N> DEV void read_slice(const float* x,const float* proj,const float* aux,const void* dy,const float* dc,const float* w,const float* inv,float* dx,float* dl,float* dg,int m,int d,int ortho,int accum,int zc,int bf) {
    int part=ROW*4+__builtin_amdgcn_readfirstlane(TX>>5),l=TX&31,parts=min(m,4096);
    if(part>=parts) return;
    int end=split_row(part+1,m,parts);
    __shared__ F4 gains[4][N*32];
    F4* grad=gains[TX>>5];
    for(int c=4*l;c<d;c+=128) grad[c/4]=F4{};
    for(int row=split_row(part,m,parts);row<end;row++) {
        const float* src=x+row*2*d;
        const float* ctrl=aux+row*5;
        const float* ds=dc+row*3;
        float a=ctrl[1],r=inv[row];
        // h=r*(wg-q*z). Reduce both coefficients of h.(v-u) and
        // P^T x alongside the RMS dot, before q and the gate VJP are known.
        F4 dot={},px={};
        float gd=0,zd=0,energy=0;
        #pragma unroll 1
        for(int c=4*l;c<d;c+=128) {
            F4 v=load4(src+c),u=load4(src+d+c),z=a*v+(1.f-a)*u;
            F4 g=readv<F4>(dy,row*d+c,bf),weight=load4(w+c)+float(zc);
            dot+=z*g*weight;
            __builtin_amdgcn_sched_barrier(0);
            F4 wg=weight*g;
            gd=madd(gd,wg,v-u);
            energy=madd(energy,wg,wg);
            zd=madd(zd,z,v-u);
            __builtin_amdgcn_sched_barrier(0);
            grad[c/4]+=g*r*z;
            __builtin_amdgcn_sched_barrier(0);
            px=project(px,v,proj+4*c);
            __builtin_amdgcn_sched_barrier(0);
            px=project(px,u,proj+4*(d+c));
        }
        float q=row_sum((dot.x+dot.y)+(dot.z+dot.w))*r*r/d;
        float da=r*(row_sum(gd)-q*row_sum(zd));
        // The two terms in da can nearly cancel. Bound their scale using
        // ||v-u|| <= 2*sqrt(d)/ir and ||q*z|| <= ||wg||. Replay the
        // original FP32 order for large unscaled gradients.
        float ir=ctrl[4];
        bool replay=row_sum(energy)*d*r*r>ir*ir;
        if(replay) {
            float sum=0;
            #pragma unroll 1
            for(int c=4*l;c<d;c+=128) {
                F4 v=load4(src+c),u=load4(src+d+c),z=a*v+(1.f-a)*u;
                F4 g=readv<F4>(dy,row*d+c,bf);
                F4 h=r*((load4(w+c)+float(zc))*g-q*z);
                sum=madd(sum,h,v-u);
            }
            da=row_sum(sum);
        }
        F4 t={ortho?ds[0]:ds[0]*ctrl[0]*(1.f-ctrl[0]),da*a*(1.f-a),
              ds[1]*ctrl[2]*(1.f-.5f*ctrl[2]),ds[2]*ctrl[3]*(1.f-.5f*ctrl[3])};
        if(!l) store4(dl+row*4,t);
        // x.(P t) = (P^T x).t, so dx needs only one more traversal.
        float dp=0;
        if(replay || madd(0.f,t,t)*ir*ir>1.f) {
            #pragma unroll 1
            for(int c=4*l;c<2*d;c+=128)
                dp=madd(dp,adjoint<F4>(proj+4*c,t),load4(src+c));
            dp=row_sum(dp);
        } else {
            #pragma unroll
            for(int i=0;i<4;i++) px[i]=row_sum(px[i]);
            dp=madd(0.f,px,t);
        }
        float k=dp*ir*ir/(2*d);
        #pragma unroll 1
        for(int c=4*l;c<d;c+=128) {
            F4 v=load4(src+c),u=load4(src+d+c),z=a*v+(1.f-a)*u;
            F4 g=readv<F4>(dy,row*d+c,bf);
            F4 h=r*((load4(w+c)+float(zc))*g-q*z);
            // Limit overlapping projection loads on AMD (no hardware fence).
            __builtin_amdgcn_sched_barrier(0);
            int i=row*2*d+c;
            savev(dx,i,h*a+ir*(adjoint<F4>(proj+4*c,t)-k*v),accum);
            __builtin_amdgcn_sched_barrier(0);
            savev(dx,i+d,h*(1.f-a)+ir*(adjoint<F4>(proj+4*(d+c),t)-k*u),accum);
        }
    }
    for(int c=4*l;c<d;c+=128) store4(dg+part*d+c,grad[c/4]);
}
KERNEL void mhc2_read_zc_rmsnorm_bwd(const float* x,const float* proj,const float* aux,const void* dy,const float* dc,const float* w,const float* inv,float* dx,float* dl,float* dg,int m,int d,int ortho,int accum,int zc,int grouped,int bf) {
    read_slice<4>(x,proj,aux,dy,dc,w,inv,dx,dl,dg,m,d,ortho,accum,zc,bf);
}
KERNEL void mhc2_read_zc_rmsnorm_bwd_768(const float* x,const float* proj,const float* aux,const void* dy,const float* dc,const float* w,const float* inv,float* dx,float* dl,float* dg,int m,int d,int ortho,int accum,int zc,int grouped,int bf) {
    read_slice<6>(x,proj,aux,dy,dc,w,inv,dx,dl,dg,m,d,ortho,accum,zc,bf);
}
KERNEL void mhc2_read_zc_rmsnorm_bwd_generic(const float* x,const float* proj,const float* aux,const void* dy,const float* dc,const float* w,const float* inv,float* dx,float* dl,float* dg,int m,int d,int ortho,int accum,int zc,int grouped,int bf) {
    read_slice<8>(x,proj,aux,dy,dc,w,inv,dx,dl,dg,m,d,ortho,accum,zc,bf);
}
KERNEL void mhc2_proj_bwd(const float* x,const float* aux,const float* dl,float* dw,int m,int d,int blocks) {
    if(!(d&3) && aligned4(x) && aligned4(dl) && aligned4(dw)) {
        int c=IDX*4%(2*d),b=IDX*4/(2*d);
        if(b>=blocks) return;
        F4 g[4]={};
        int end=split_row(b+1,m,blocks);
        #pragma unroll 4
        for(int i=split_row(b,m,blocks);i<end;i++) {
            F4 z=load4(x+i*2*d+c)*aux[i*5+4],v=load4(dl+4*i);
            #pragma unroll
            for(int j=0;j<4;j++) g[j]+=z[j]*v;
        }
        #pragma unroll
        for(int j=0;j<4;j++) store4(dw+IDX*16+4*j,g[j]);
    } else {
        for(int idx=IDX;idx<blocks*2*d;idx+=gridDim.x*256) {
            int c=idx%(2*d),b=idx/(2*d);
            F4 g={};
            int end=split_row(b+1,m,blocks);
            for(int i=split_row(b,m,blocks);i<end;i++)
                g+=x[i*2*d+c]*aux[i*5+4]*projection(dl+4*i);
            for(int j=0;j<4;j++) dw[idx*4+j]=g[j];
        }
    }
}

// Direct convolution. Never allow a lag to cross a batch row, even with repeated IDs.
template<class V> DEV void canon_forward(const void* x,const float* w,const int* doc,void* y,int m,int t,int d,int bf) {
    constexpr int n=sizeof(V)/4;
    if(IDX>=m*d/n) return;
    int i=IDX*n,r=i/d,c=i-r*d,pos=r%t,id=doc[r];
    V v={};
    v+=readv<V>(x,i,bf)*readv<V>(w,c);
    #pragma unroll
    for(int k=1;k<4;k++) if(pos>=k && id==doc[r-k])
        v+=readv<V>(x,i-k*d,bf)*readv<V>(w,k*d+c);
    writev(y,i,v,bf);
}
KERNEL void canon4_fwd(const void* x,const float* w,const int* doc,void* y,int m,int t,int d,int bf) {
    if(!(d&3) && aligned4(x,bf) && aligned4(w) && aligned4(y,bf))
        canon_forward<F4>(x,w,doc,y,m,t,d,bf);
    else canon_forward<float>(x,w,doc,y,m,t,d,bf);
}
template<class V> DEV void canon_backward(const void* x,const void* dy,const float* w,const int* doc,float* dx,float* dw,int m,int t,int d,int blocks,int bf) {
    constexpr int n=sizeof(V)/4;
    int width=d/n;
    if(IDX>=blocks*width) return;
    int b=IDX/width,c=(IDX-b*width)*n;
    int r0=split_row(b,m,blocks),r1=split_row(b+1,m,blocks);
    V g[4]={},weights[4],u[4]={};
    int ids[4]={};
    #pragma unroll
    for(int k=0;k<4;k++) weights[k]=readv<V>(w,k*d+c);
    // Look ahead across partition boundaries, masking batch and document
    // transitions at consumption. Never read past the final batch row.
    #pragma unroll
    for(int k=0;k<3;k++) if(k<m-r0) {
        ids[k]=doc[r0+k];
        u[k]=readv<V>(dy,(r0+k)*d+c,bf);
    }
    int left=t-r0%t;
    for(int r=r0;r<r1;r++) {
        int base=r*d+c;
        V v=readv<V>(x,base,bf);
        if(m-r>3) {
            ids[3]=doc[r+3];
            u[3]=readv<V>(dy,base+3*d,bf);
        }
        V a={};
        #pragma unroll
        for(int k=0;k<4;k++) if(k<left && ids[0]==ids[k]) {
            g[k]+=u[k]*v; a+=u[k]*weights[k];
        }
        writev(dx,base,a);
        #pragma unroll
        for(int k=0;k<3;k++) { u[k]=u[k+1]; ids[k]=ids[k+1]; }
        if(--left==0) left=t;
    }
    #pragma unroll
    for(int k=0;k<4;k++) writev(dw,(b*4+k)*d+c,g[k]);
}
KERNEL void canon4_bwd(const void* x,const void* dy,const float* w,const int* doc,float* dx,float* dw,int m,int t,int d,int blocks,int bf) {
    if(!(d&3) && aligned4(x,bf) && aligned4(dy,bf) && aligned4(w) && aligned4(dx) && aligned4(dw))
        canon_backward<F4>(x,dy,w,doc,dx,dw,m,t,d,blocks,bf);
    else canon_backward<float>(x,dy,w,doc,dx,dw,m,t,d,blocks,bf);
}
DEV void rope(const void* x,const int* pos,void* y,int m,int h,float theta,int bf,float sign) {
    // Reuse the exact frequencies across 32 heads. Replacing powf with
    // exp2f(log2f(...)) can perturb the phase at long sequence positions.
    __shared__ float freq[16];
    if(TX<16) freq[TX]=powf(theta,-float(TX)/32.f);
    __syncthreads();
    int row=IDX>>3,j=(TX&7)*4;
    if(row>=m*h) return;
    int i=row*64+j;
    F4 a=readv<F4>(x,i,bf),b=readv<F4>(x,i+32,bf);
    if(j<16) {
        float pos_scale=sign*pos[row/h];
        #pragma unroll
        for(int k=0;k<4;k++) {
            float phase=pos_scale*freq[j+k],co=cosf(phase),si=sinf(phase);
            float v=co*a[k]-si*b[k];
            b[k]=co*b[k]+si*a[k]; a[k]=v;
        }
    }
    writev(y,i,a,bf); writev(y,i+32,b,bf);
}
KERNEL void prope_bshd_fwd(const void* x,const int* pos,void* y,int m,int h,float theta,int bf) {
    rope(x,pos,y,m,h,theta,bf,1.f);
}
KERNEL void prope_bshd_bwd(const void* dy,const int* pos,void* dx,int m,int h,float theta,int bf) {
    rope(dy,pos,dx,m,h,theta,bf,-1.f);
}
template<bool Back> DEV void relu2(const B* x,const B* dy,B* out,int n,float cap) {
    int i=IDX*8;
    if(i>=n) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if(i+7<n) {
        #pragma unroll
        for(int p=0;p<8;p+=4) {
            F4 v=unpack4(x+i+p),g={},z;
            if(Back) g=unpack4(dy+i+p);
            #pragma unroll
            for(int j=0;j<4;j++) {
                float u=fmaxf(v[j],0.f);
                if(cap>0) u=fminf(u,cap);
                z[j]=Back?(v[j]>0 && (cap<=0 || v[j]<=cap)?2.f*v[j]*g[j]:0.f):u*u;
            }
            pack4(out+i+p,z);
        }
        return;
    }
#endif
    Pack a={},b={},z;
    if(i+7<n) { a=load16(x+i); if(Back) b=load16(dy+i); }
    #pragma unroll
    for(int j=0;j<8;j++) if(i+j<n) {
        float v=up(i+7<n?a.b[j]:x[i+j]),u=fmaxf(v,0.f);
        if(cap>0) u=fminf(u,cap);
        float r=u*u;
        if(Back) r=v>0 && (cap<=0 || v<=cap)?2.f*v*up(i+7<n?b.b[j]:dy[i+j]):0.f;
        if(i+7<n) z.b[j]=down(r); else out[i+j]=down(r);
    }
    if(i+7<n) store16(out+i,z);
}
KERNEL void relu2_bf16_fwd(const B* x,B* y,int n,float cap) { relu2<false>(x,nullptr,y,n,cap); }
KERNEL void relu2_bf16_bwd(const B* x,const B* dy,B* dx,int n,float cap) { relu2<true>(x,dy,dx,n,cap); }

// Eight lanes per head, each owning the same four columns in both halves.
// Fold the halves first, then the original XOR tree (16,8,4,2,1 columns).
DEV void gate64(const void* x,const void* gate,void* y,const void* dy,void* dx,void* dg,int rows,int bf,int out_bf,int gate_bf) {
    int r=IDX>>3,i=r*64+(TX&7)*4;
    bool live=r<rows;
    float a=live?sig(get(gate,r,gate_bf)):0.f;
    F4 dot={};
    #pragma unroll
    for(int j=0;j<2;j++,i+=32) if(live) {
        F4 v=readv<F4>(x,i,bf);
        if(dy) {
            F4 g=readv<F4>(dy,i,out_bf);
            writev(dx,i,a*g,bf);
            dot+=g*v;
        } else writev(y,i,a*v,out_bf);
    }
    if(dy) {
        // Keep all lanes participating in the final, partially filled wave.
        #pragma unroll
        for(int k=4;k;k>>=1) {
            #pragma unroll
            for(int j=0;j<4;j++) dot[j]+=__shfl_xor(dot[j],k,32);
        }
        float t=(dot.x+dot.z)+(dot.y+dot.w);
        if(live && !(TX&7)) put(dg,r,t*a*(1.f-a),gate_bf);
    }
}
KERNEL void attn_gate_mul_fwd(const void* x,const float* gate,void* y,int rows,int width,int bf) {
    if(width==64) gate64(x,gate,y,nullptr,nullptr,nullptr,rows,bf,bf,0);
    else if(IDX<rows) put(y,IDX,get(x,IDX,bf)*sig(gate[IDX]),bf);
}
KERNEL void attn_gate_mul_bwd(const void* x,const float* gate,const void* dy,void* dx,float* dg,int rows,int width,int bf) {
    if(width==64) gate64(x,gate,nullptr,dy,dx,dg,rows,bf,bf,0);
    else if(IDX<rows) {
        float a=sig(gate[IDX]),g=get(dy,IDX,bf);
        put(dx,IDX,a*g,bf);
        dg[IDX]=g*get(x,IDX,bf)*a*(1.f-a);
    }
}

// V4: anchors [K,M,H,64], logits [H,K]. Reduce partials over M.
template<bool Back> DEV void mix(const void* v,const void* anchors,const float* gate,
    const float* logits,const void* dy,void* y,float* dv,float* da,float* dg,float* dl,
    int m,int h,int k,int bf) {
    int r=IDX/32,l=TX&31;
    if(r>=m*h) return;
    float a=sig(gate[r%h]),p[8],mx=logits[(r%h)*k],z=0,dot=0,g[8]={};
    #pragma unroll
    for(int j=0;j<8;j++) if(j<k) { p[j]=logits[(r%h)*k+j]; mx=fmaxf(p[j],mx); }
    #pragma unroll
    for(int j=0;j<8;j++) if(j<k) { p[j]=expf(p[j]-mx); z+=p[j]; }
    #pragma unroll
    for(int j=0;j<8;j++) if(j<k) p[j]/=z;
    for(int i=r*64+l;i<(r+1)*64;i+=32) {
        float x=get(v,i,bf),ref=0;
        #pragma unroll
        for(int j=0;j<8;j++) if(j<k) ref+=p[j]*get(anchors,j*m*h*64+i,bf);
        if(Back) {
            float u=get(dy,i,bf);
            dv[i]=u*(1.f-a); dot+=u*(ref-x);
            #pragma unroll
            for(int j=0;j<8;j++) if(j<k) {
                int b=j*m*h*64+i;
                da[b]=u*a*p[j];
                g[j]+=u*(get(anchors,b,bf)-ref);
            }
        } else put(y,i,x+(ref-x)*a,bf);
    }
    if(Back) {
        dot=wave(dot);
        if(!l) dg[r]=a*(1.f-a)*dot;
        #pragma unroll
        for(int j=0;j<8;j++) if(j<k) {
            float s=wave(g[j]);
            if(!l) dl[r*k+j]=a*p[j]*s;
        }
    }
}
KERNEL void v4_anchor_mix_fwd(const void* v,const void* anchors,const float* gate,const float* logits,void* y,int m,int h,int k,int bf) {
    mix<false>(v,anchors,gate,logits,nullptr,y,nullptr,nullptr,nullptr,nullptr,m,h,k,bf);
}
KERNEL void v4_anchor_mix_bwd(const void* v,const void* anchors,const float* gate,const float* logits,const void* dy,float* dv,float* da,float* dg,float* dl,int m,int h,int k,int bf) {
    mix<true>(v,anchors,gate,logits,dy,nullptr,dv,da,dg,dl,m,h,k,bf);
}
DEV float blend(const float* x,int c,int d) {
    return .6f*x[c]+.4f*x[c+d];
}
DEV float blend(const float* x,int c,int d,float b) {
    return b*x[c]+(1.f-b)*x[c+d];
}
template<bool Fixed=true> DEV float radius(const float* x,int d,float b=.6f) {
    float sq=0;
    COL(c,d) { float v=Fixed?blend(x,c,d):blend(x,c,d,b); sq+=v*v; }
    return sqrtf(sum(sq)/d+1e-5f);
}
// Only the first k of the token's stride anchors participate. The model
// keeps all anchor slots resident and accumulates their gradients in place.
template<class V,bool Warp=false,int Tiles=0> DEV void route_forward(const float* x,const float* anchors,const float* q,const float* id,float* y,float* saved,int d,int k,int stride) {
    constexpr int n=sizeof(V)/4;
    constexpr int step=Warp?32:256;
    int row=Warp?IDX/32:ROW,lane=Warp?TX&31:TX;
    x+=row*2*d; y+=row*2*d; anchors+=row*stride*d; saved+=row*(k+2);
    float p[9]={};
    constexpr int count=Tiles?Tiles:1;
    V mixed[count];
    #pragma unroll count
    for(int c=lane*n,t=0;c<d;c+=step*n,t++) {
        V h=.6f*readv<V>(x,c)+.4f*readv<V>(x,c+d),query=readv<V>(q,c);
        if constexpr(Tiles) mixed[t]=h;
        p[0]=madd(p[0],h,h);
        #pragma unroll
        for(int j=0;j<8;j++) if(j<k) p[j+1]=madd(p[j+1],readv<V>(anchors,j*d+c),query);
    }
    if constexpr(Warp) {
        #pragma unroll
        for(int j=0;j<=8;j++) if(j<=k) p[j]=wave(p[j]);
    } else controls(p,k+1);
    float rho=sqrtf(p[0]/d+1e-5f);
    p[0]=id[0]+logf(float(k));
    float mx=p[0],z=0;
    #pragma unroll
    for(int j=1;j<=8;j++) if(j<=k) mx=fmaxf(mx,p[j]);
    #pragma unroll
    for(int j=0;j<=8;j++) if(j<=k) { p[j]=expf(p[j]-mx); z+=p[j]; }
    if(!lane) saved[0]=rho;
    #pragma unroll
    for(int j=0;j<=8;j++) if(j<=k) {
        p[j]/=z;
        if(lane==j) saved[j+1]=p[j];
    }
    #pragma unroll count
    for(int c=lane*n,t=0;c<d;c+=step*n,t++) {
        V a=readv<V>(x,c),b=readv<V>(x,c+d),h=Tiles?mixed[t]:.6f*a+.4f*b,ref={};
        #pragma unroll
        for(int j=0;j<8;j++) if(j<k) ref+=p[j+1]*readv<V>(anchors,j*d+c);
        V diff=(p[0]*h+rho*ref)-h;
        writev(y,c,a+diff); writev(y,c+d,b+diff);
    }
}
template<class V,int N=0> DEV void route_backward(const float* x,const float* anchors,const float* q,const float* saved,const float* dy,float* dx,float* da,float* dq,float* did,int d,int k,int stride,int accum,int m=0) {
    constexpr int n=sizeof(V)/4;
    constexpr bool Warp=N!=0;
    constexpr int step=Warp?32:256;
    int part=Warp?ROW*4+__builtin_amdgcn_readfirstlane(TX>>5):ROW,lane=Warp?TX&31:TX;
    int parts=min(m,2048);
    if(Warp && part>=parts) return;
    int first=Warp?split_row(part,m,parts):part;
    int end=Warp?split_row(part+1,m,parts):part+1;
    // A wave reuses its own slots, including on the short final stripe.
    __shared__ V partial[4][N?32*N:1];
    V* grad=partial[Warp?TX>>5:0];
    if constexpr(Warp) for(int c=lane*n;c<d;c+=step*n) grad[c/n]=V{};
    float identity=0;
    for(int row=first;row<end;row++) {
        const float* xr=x+row*2*d;
        const float* dyr=dy+row*2*d;
        float* dxr=dx+row*2*d;
        const float* ar=anchors+row*stride*d;
        float* dar=da+row*stride*d;
        const float* sr=saved+row*(k+2);
        float rho=sr[0],dp[9]={},dr=0;
        const float* p=sr+1;
        #pragma unroll 1
        for(int c=lane*n;c<d;c+=step*n) {
            V g=readv<V>(dyr,c)+readv<V>(dyr,d+c);
            dp[0]=madd(dp[0],g,.6f*readv<V>(xr,c)+.4f*readv<V>(xr,c+d));
            #pragma unroll
            for(int j=0;j<8;j++) if(j<k) {
                dp[j+1]=madd(dp[j+1],g,readv<V>(ar,j*d+c));
            }
        }
        if constexpr(Warp) {
            #pragma unroll
            for(int j=0;j<=8;j++) if(j<=k) dp[j]=wave(dp[j]);
        } else controls(dp,k+1);
        float av=p[0]*dp[0];
        #pragma unroll
        for(int j=1;j<=8;j++) if(j<=k) {
            dr+=dp[j]*p[j]; dp[j]*=rho; av+=p[j]*dp[j];
        }
        #pragma unroll
        for(int j=0;j<=8;j++) if(j<=k) dp[j]=p[j]*(dp[j]-av);
        float logit=0;
        if constexpr(Warp) {
            identity+=dp[0];
            // Distribute the logit derivatives instead of keeping eight
            // values live per thread throughout the second pass.
            #pragma unroll
            for(int j=0;j<8;j++) if(lane==j) logit=dp[j+1];
        } else if(!lane) did[part]=dp[0];
        #pragma unroll 1
        for(int base=0;base<d;base+=step*n) {
            int c=base+lane*n;
            V g={},query={},v={};
            if(c<d) {
                // Both streams are consumed before either in-place store.
                V a=readv<V>(dyr,c),b=readv<V>(dyr,d+c);
                g=a+b;
                V h=.6f*readv<V>(xr,c)+.4f*readv<V>(xr,c+d);
                V dh=g*(p[0]-1.f)+(dr*h)/(d*rho);
                writev(dxr,c,a+.6f*dh); writev(dxr,c+d,b+.4f*dh);
                query=readv<V>(q,c);
            }
            if constexpr(Warp) {
                // Even a short stripe must broadcast with a full warp.
                #pragma unroll 1
                for(int j=0;j<k;j++) {
                    float coeff=__shfl(logit,j,32);
                    if(c<d) {
                        savev(dar,j*d+c,g*rho*p[j+1]+coeff*query,accum);
                        v+=coeff*readv<V>(ar,j*d+c);
                    }
                }
                if(c<d) grad[c/n]+=v;
            } else if(c<d) {
                #pragma unroll
                for(int j=0;j<8;j++) if(j<k) {
                    savev(dar,j*d+c,g*rho*p[j+1]+dp[j+1]*query,accum);
                    v+=dp[j+1]*readv<V>(ar,j*d+c);
                }
                writev(dq,part*d+c,v);
            }
        }
    }
    if constexpr(Warp) {
        if(!lane) did[part]=identity;
        #pragma unroll
        for(int t=0;t<N;t++) {
            int c=(lane+t*step)*n;
            if(c<d) writev(dq,part*d+c,grad[c/n]);
        }
    }
}
KERNEL void depth_route_fwd(const float* x,const float* anchors,const float* q,const float* id,float* y,float* saved,int m,int d,int k) {
    if(!(d&3) && aligned4(x) && aligned4(anchors) && aligned4(q) && aligned4(y))
        route_forward<F4>(x,anchors,q,id,y,saved,d,k,k);
    else route_forward<float>(x,anchors,q,id,y,saved,d,k,k);
}
KERNEL void depth_route_bwd(const float* x,const float* anchors,const float* q,const float* saved,const float* dy,float* dx,float* da,float* dq,float* did,int m,int d,int k) {
    if(!(d&3) && aligned4(x) && aligned4(anchors) && aligned4(q) && aligned4(dy) && aligned4(dx) && aligned4(da) && aligned4(dq))
        route_backward<F4>(x,anchors,q,saved,dy,dx,da,dq,did,d,k,k,0);
    else route_backward<float>(x,anchors,q,saved,dy,dx,da,dq,did,d,k,k,0);
}
// Raw beta, no sigmoid. The subtraction is disabled for fewer than four anchors.
DEV float back_value(const float* a,const float* lam,int d,int c,int k) {
    return k<4?0.f:lam[0]*a[d+c]+lam[1]*a[2*d+c]+lam[2]*a[3*d+c];
}
KERNEL void depth_backout_fwd(const float* x,const float* anchors,const float* beta,const float* lam,float* y,int m,int d,int k) {
    x+=ROW*2*d; anchors+=ROW*k*d;
    float b=beta[0],rho=radius<false>(x,d,b);
    COL(c,d) y[ROW*d+c]=blend(x,c,d,b)-rho*back_value(anchors,lam,d,c,k);
}
KERNEL void depth_backout_bwd(const float* x,const float* anchors,const float* beta,const float* lam,const float* dy,float* dx,float* da,float* db,float* dl,int m,int d,int k) {
    x+=ROW*2*d; dx+=ROW*2*d; anchors+=ROW*k*d; da+=ROW*k*d; dy+=ROW*d;
    float b=beta[0],rho=radius<false>(x,d,b),dr=0,gb=0,g[3]={};
    COL(c,d) dr-=dy[c]*back_value(anchors,lam,d,c,k);
    dr=sum(dr)/(d*rho);
    COL(c,d) {
        float u=dy[c]+dr*blend(x,c,d,b);
        dx[c]=b*u; dx[d+c]=(1.f-b)*u; gb+=u*(x[c]-x[d+c]);
        if(k>=4) {
            da[c]=0.f;
            #pragma unroll
            for(int j=1;j<=3;j++) {
                da[j*d+c]=-rho*dy[c]*lam[j-1];
                g[j-1]-=rho*dy[c]*anchors[j*d+c];
            }
        }
        for(int j=k>=4?4:0;j<k;j++) da[j*d+c]=0.f;
    }
    gb=sum(gb);
    if(!TX) db[ROW]=gb;
    for(int j=0;j<3;j++) {
        float v=sum(g[j]);
        if(!TX) dl[ROW*3+j]=v;
    }
}
// cue_rows=1 shares the Burn cue, 2 supplies independent stream cues. Pass two uses scale=1.
KERNEL void loop_cue_add_fwd(const float* x,const float* cue,float* y,int m,int d,int cue_rows,float scale) {
    int i=IDX;
    if(i<m*2*d) y[i]=x[i]+scale*cue[i%(cue_rows*d)];
}
KERNEL void loop_cue_add_bwd(const float* dy,float* dx,float* dc,int m,int d,int cue_rows,float scale) {
    int c=IDX;
    if(c>=cue_rows*d) return;
    float g=0;
    for(int i=c;i<m*2*d;i+=cue_rows*d) { dx[i]=dy[i]; g+=dy[i]; }
    dc[c]=g*scale;
}

// V3 five bigrams, two trigrams, one skip-2. All modular arithmetic is u32.
DEV unsigned modp(unsigned v) {
    unsigned a=(v&0x7fffffffu)+(v>>31);
    return a>=0x7fffffffu?a-0x7fffffffu:a;
}
DEV unsigned mulp(unsigned a,unsigned b) {
    unsigned lo=a&65535u,hi=a>>16,x=b&65535u,y=b>>16;
    unsigned cross=lo*y+hi*x;
    unsigned mid=modp((cross>>15)+((cross&32767u)<<16));
    return modp(modp(modp(lo*x)+mid)+modp((hi*y)<<1));
}
DEV int hash_id(int j,unsigned a,unsigned prev,unsigned x,int bi,int tri) {
    const unsigned salt[]={7639,29717,53411,79193,9157,41611,67801,95203};
    const unsigned mult[]={1000003,1000033,1000037,1000039,1000003,1000033,1000037,1000081};
    const unsigned mixv[]={2000000011,2000000033,2000000063,2000000087,2000000089,2000000099,2000000137,2000000141};
    bool three=j==5 || j==6;
    unsigned h=modp((j<5?prev:a)^salt[j]);
    if(three) h=modp(mulp(h,mult[j])+modp(modp(prev)+9176u));
    h=modp(mulp(h,mult[j])+modp(modp(x)+(three?18352u:9176u)));
    h=mulp(modp(h^(h>>16)),mixv[j]);
    int n=j<4?bi:tri;
    return (j%4)*n+int((h^(h>>13))%unsigned(n));
}
// Static memory is returned separately, for injection at the configured layers.
// keep[B] is the unscaled sequence dropout mask (ones in evaluation).
KERNEL void embed_engram_fwd(const int* ids,const int* rel,const B* emb,const void* tab0,const void* tab1,const float* keep,float* streams,float* mem,int* keys,int m,int t,int d,int vocab,int bi,int tri,int sw,int bf) {
    int r=ROW,id=ids[r];
    __shared__ int rows[8];
    if(TX<8) {
        unsigned p=rel[r]>=1 && r%t>=1?ids[r-1]:vocab;
        unsigned a=rel[r]>=2 && r%t>=2?ids[r-2]:vocab;
        rows[TX]=hash_id(TX,a,p,id,bi,tri);
        keys[r*9+1+TX]=vocab+(TX>=4?4*bi:0)+rows[TX];
    }
    if(!TX) keys[r*9]=unsigned(id)<unsigned(vocab)?id:-1;
    __syncthreads();
    COL(c,d) {
        float v=0,u=0;
        if(unsigned(id)<unsigned(vocab)) {
            v=up(emb[id*d+c]); u=.05f*up(emb[id*d+(c+d/2)%d]);
        }
        streams[r*2*d+c]=v+u; streams[r*2*d+d+c]=v-u;
    }
    COL(c,8*sw) {
        int j=c/sw;
        mem[r*8*sw+c]=keep[r/t]*get(j<4?tab0:tab1,rows[j]*sw+c%sw,bf);
    }
}
// Within each of the nine columns, disjoint hash stripes own disjoint
// list heads. All lanes inspect a tile together, from high tiles to low.
KERNEL void segment_init(int* first,int count) {
    if(IDX<count) first[IDX]=-1;
}
KERNEL void segment_build(const int* keys,int* first,int* next,int m,int vocab,int bi,int tri) {
    int j=ROW%9,stripe=ROW/9,stripes=int(gridDim.x)/9;
    int lo=j==0?0:(j<5?vocab+(j-1)*bi:vocab+4*bi+(j-5)*tri);
    int hi=lo+(j==0?vocab:(j<5?bi:tri));
    __shared__ int ids[256];
    __shared__ unsigned masks[5][8];
    for(int base=(m-1)&~255;base>=0;base-=256) {
        int r=base+TX,i=r*9+j,id=r<m?keys[i]:-1;
        unsigned h=unsigned(id)*2654435761u;
        bool live=id>=lo && id<hi && int(((h>>16)*stripes)>>16)==stripe;
        ids[TX]=id;
        // A bit-sliced fingerprint filters candidates before exact comparison.
        unsigned valid=unsigned(__ballot(live));
        if(!(TX&31)) masks[0][TX>>5]=valid;
        #pragma unroll
        for(int k=0;k<4;k++) {
            unsigned bits=unsigned(__ballot((h>>k)&1u));
            if(!(TX&31)) masks[1+k][TX>>5]=bits;
        }
        __syncthreads();
        bool head=live;
        if(live) {
            int link=-1;
            for(int w=0;w<8 && link<0;w++) {
                if(!head && w<TX/32) continue;
                unsigned matches=masks[0][w];
                #pragma unroll
                for(int k=0;k<4;k++)
                    matches&=masks[1+k][w]^(((h>>k)&1u)-1u);
                while(matches) {
                    int t=w*32+__ffs(matches)-1;
                    if(ids[t]==id) {
                        if(t>TX) { link=base+t; break; }
                        if(t<TX) {
                            head=false;
                            // Skip the rest of the preceding lanes.
                            if(w<TX/32) break;
                            matches&=(~0u<<(TX&31));
                        }
                    }
                    matches&=matches-1;
                }
            }
            next[i]=link<0?first[id]:link;
        }
        // Every tail has read the next tile's head before we replace it.
        __syncthreads();
        if(head) first[id]=r;
    }
}
KERNEL void embed_engram_segments(const int* keys,const int* first,const int* next,const float* ds,const float* dm,const float* keep,float* de,float* dt0,float* dt1,int m,int t,int d,int vocab,int bi,int tri,int sw) {
    int j=ROW%9,r=ROW/9,id=keys[ROW];
    if(unsigned(id)>=unsigned(vocab+4*bi+4*tri) || first[id]!=r) return;
    bool e=j==0;
    int lo=e?0:(j<5?vocab+(j-1)*bi:vocab+4*bi+(j-5)*tri);
    if(id<lo || id>=lo+(e?vocab:(j<5?bi:tri))) return;
    COL(c,e?d:sw) {
        float g=0;
        for(int p=r;p>=0;p=next[p*9+j]) {
            if(e) {
                int i=p*2*d+c,b=p*2*d+(c+d/2)%d;
                g+=ds[i]+ds[i+d]+.05f*(ds[b]-ds[b+d]);
            } else g+=keep[p/t]*dm[(p*8+j-1)*sw+c];
        }
        if(e) de[id*d+c]+=g;
        else if(id<vocab+4*bi) dt0[(id-vocab)*sw+c]+=g;
        else dt1[(id-vocab-4*bi)*sw+c]+=g;
    }
}

// V3 injection surrounds the site's ordinary [M,8*sw] x [8*sw,D] linear
// projection. rho_tab and rho_out are detached scalar buffers shared by sites:
// mean(sqrt(mean(table_i^2)+1e-8)), sqrt(sum(Wout^2)/D+1e-6).
KERNEL void engram_gate_fwd(const float* x,const float* mem,const float* w,const float* bias,const float* gm,const float* rho,float* y,float* aux,int m,int d,int sw) {
    x+=ROW*2*d; mem+=ROW*8*sw; aux+=ROW*3;
    float inv=1.f/radius(x,d),g[2]={};
    COL(c,d) {
        float v=blend(x,c,d)*inv;
        for(int j=0;j<2;j++) g[j]+=v*w[c*2+j];
    }
    COL(c,8*sw) g[c>=5*sw]+=mem[c]/rho[0]*gm[c];
    for(int j=0;j<2;j++) g[j]=sig(sum(g[j])+bias[j]);
    if(!TX) { aux[0]=g[0]; aux[1]=g[1]; aux[2]=inv; }
    COL(c,8*sw) y[ROW*8*sw+c]=mem[c]/rho[0]*g[c>=5*sw];
}
KERNEL void engram_gate_bwd(const float* x,const float* mem,const float* w,const float* gm,const float* rho,const float* aux,const float* dy,float* dx,float* dm,float* dw,float* db,float* dgm,int m,int d,int sw) {
    x+=ROW*2*d; aux+=ROW*3; dx+=ROW*2*d;
    float inv=aux[2],g[2]={},dot=0;
    COL(c,8*sw) {
        int i=ROW*8*sw+c;
        g[c>=5*sw]+=dy[i]*mem[i]/rho[0];
    }
    for(int j=0;j<2;j++) {
        g[j]=sum(g[j])*aux[j]*(1.f-aux[j]);
        if(!TX) db[ROW*2+j]=g[j];
    }
    COL(c,8*sw) {
        int i=ROW*8*sw+c,j=c>=5*sw;
        dm[i]=(dy[i]*aux[j]+g[j]*gm[c])/rho[0];
        dgm[i]=g[j]*mem[i]/rho[0];
    }
    COL(c,d) dot+=blend(x,c,d)*(w[c*2]*g[0]+w[c*2+1]*g[1]);
    dot=sum(dot)*inv*inv/d;
    COL(c,d) {
        float h=blend(x,c,d),v=inv*(w[c*2]*g[0]+w[c*2+1]*g[1]-dot*h);
        dx[c]=.6f*v; dx[d+c]=.4f*v;
        for(int j=0;j<2;j++) dw[(ROW*d+c)*2+j]=h*inv*g[j];
    }
}
KERNEL void engram_write_fwd(const float* x,const float* proj,const float* scale,const float* rho,float* y,float* rms,int m,int d) {
    for(int j=0;j<2;j++) {
        int b=(ROW*2+j)*d;
        float sq=0;
        COL(c,d) sq+=x[b+c]*x[b+c];
        float r=sqrtf(sum(sq)/d+1e-5f);
        if(!TX) rms[ROW*2+j]=r;
        COL(c,d) y[b+c]=x[b+c]+.6f*sig(scale[j])*r*(proj[ROW*d+c]/rho[0]);
    }
}
KERNEL void engram_write_bwd(const float* proj,const float* scale,const float* rho,const float* rms,const float* dy,float* dx,float* dp,float* ds,int m,int d) {
    float g[2]={};
    COL(c,d) {
        int i=ROW*d+c;
        float u=0;
        for(int j=0;j<2;j++) {
            int b=(ROW*2+j)*d+c;
            float a=sig(scale[j]),v=.6f*rms[ROW*2+j]*dy[b]*a/rho[0];
            dx[b]=dy[b]; u+=v; g[j]+=v*proj[i]*(1.f-a);
        }
        dp[i]=u;
    }
    for(int j=0;j<2;j++) {
        float a=sum(g[j]);
        if(!TX) ds[ROW*2+j]=a;
    }
}
"#;

mod sealed {
    pub trait Storage {}
    impl Storage for f32 {}
    impl Storage for u16 {}
}
pub trait CoreFloat: sealed::Storage {
    const BF: i32;
}
impl CoreFloat for f32 {
    const BF: i32 = 0;
}
impl CoreFloat for u16 {
    const BF: i32 = 1;
}

type ResultOf<T> = Result<T, String>;
const LIMIT: u128 = i32::MAX as u128 - 4096;

fn checked<T>(buf: &HipBuffer<T>, n: u128, name: &str) -> ResultOf<*const std::ffi::c_void> {
    if n > LIMIT || n > buf.len() as u128 || !(buf.as_ptr() as usize).is_multiple_of(16) {
        return Err(format!(
            "{name}: need {n} aligned elements, got {}",
            buf.len()
        ));
    }
    Ok(buf.as_void_ptr())
}
fn argument<T>(p: &T) -> *mut std::ffi::c_void {
    std::ptr::from_ref(p).cast_mut().cast()
}
macro_rules! buffer {
    (read $ty:ident) => {&HipBuffer<$ty>};
    (write $ty:ident) => {&mut HipBuffer<$ty>};
}
macro_rules! valid {
    (scale, $v:expr) => {
        $v.is_finite()
    };
    (cap, $v:expr) => {
        $v.is_finite() && $v >= 0.0
    };
    (theta, $v:expr) => {
        $v.is_finite() && $v > 0.0
    };
    (eps, $v:expr) => {
        $v.is_finite() && $v > 0.0
    };
    (grouped, $v:expr) => {
        matches!($v, 0..=2)
    };
    ($flag:ident, $v:expr) => {
        matches!($v, 0 | 1)
    };
}

// One declaration drives function lookup, checked launch and the ABI audit.
// Alternate entry points share the same ABI. Later matches take priority.
// Extent arithmetic uses u128 before narrowing to the signed device index range.
macro_rules! kernels {
    ($($vis:vis $name:ident $(<$ty:ident $(,$out:ident)?>)? (
        $($arg:ident:$rw:ident $elem:ident [$size:expr]),+;
        $($dim:ident),+; $($scalar:ident:$st:ident),*
    ) [$guard:expr] => $grid:expr $(, $threads:expr)? $(=> $fallback:ident if $use_block:expr)*;)+) => {
        pub struct CoreKernels {
            _module: HipModule,
            $($name: HipFunction, $($fallback: HipFunction,)*)+
        }
        impl CoreKernels {
            pub fn new(hip:&Arc<HipRuntime>,compiler:&HiprtcCompiler)->ResultOf<Self>{
                let arch=hip.device_arch();
                if arch.is_empty(){return Err("cannot determine core kernel architecture".into());}
                Self::compile(hip,compiler,&arch)
            }
            pub fn compile(hip:&Arc<HipRuntime>,compiler:&HiprtcCompiler,arch:&str)->ResultOf<Self>{
                let target=format!("--offload-arch={arch}");
                let code=compiler.compile_cached(Path::new(".hip_cache"),"core.hip",CORE_HIP,&[&target,"-O3","-std=c++17"])?;
                let module=hip.load_module_data(&code)?;
                Ok(Self { $($name:module.function(stringify!($name))?, $($fallback:module.function(stringify!($fallback))?,)*)+ _module:module })
            }
            $(
            #[allow(clippy::too_many_arguments)]
            $vis fn $name $(<$ty:CoreFloat $(,$out:CoreFloat)?>)? (&self,stream:&HipStream,
                $($arg:buffer!($rw $elem),)+ $($dim:i32,)+ $($scalar:$st,)*
            )->ResultOf<()> {
                if !($($dim>0 && ($dim as u128)<=LIMIT &&)+ $(valid!($scalar,$scalar) &&)* true) {
                    return Err(concat!(stringify!($name),": invalid dimension or scalar").into());
                }
                let (grid,$($arg,)+)={
                    $(let $dim=$dim as u128;)+
                    if !($guard) { return Err(concat!(stringify!($name),": invalid shape").into()); }
                    let grid:u128=$grid;
                    if grid>LIMIT || grid==0 { return Err("invalid launch grid".into()); }
                    (grid as u32,$(checked($arg,$size,stringify!($arg))?,)+)
                };
                let kernel = &self.$name;
                $(let kernel = if $use_block { &self.$fallback } else { kernel };)*
                let threads = kernels!(@threads $($threads)?);
                let mut args=[$(argument(&$arg),)+ $(argument(&$dim),)+ $(argument(&$scalar),)* $(argument(&$ty::BF), $(argument(&$out::BF),)?)?];
                // SAFETY: the module owns the function. Every argument is a pointer to a
                // live ABI value, copied by HIP at enqueue. Lengths were checked above.
                unsafe { kernel.launch([grid,1,1],[threads,1,1],0,stream,&mut args) }
            }
            )+
        }

        #[cfg(test)]
        fn signatures()->Vec<(&'static str,Vec<(&'static str,&'static str,&'static str)>)> {
            let mut sigs = Vec::new();
            $(let args = vec![
                $((stringify!($rw),stringify!($elem),stringify!($arg)),)+
                $(("","i32",stringify!($dim)),)+
                $(("",stringify!($st),stringify!($scalar)),)*
                $(("",stringify!($ty),"bf"), $(("",stringify!($out),"out_bf"),)?)?
];
            $(sigs.push((stringify!($fallback),args.clone()));)*
            sigs.push((stringify!($name),args));)+
            sigs
        }
    };
    (@threads) => {256};
    (@threads $threads:expr) => {$threads};
}

kernels! {
    pub f32_to_bf16(x:read f32[n], y:write u16[n]; n;) [true] => n.div_ceil(2048);
    pub bf16_to_f32(x:read u16[n], y:write f32[n]; n;) [true] => n.div_ceil(2048);
    pub add_f32(x:read f32[n], y:write f32[n]; n; scale:f32) [true] => n.div_ceil(1024);
    pub add_bf16_to_bf16(x:read u16[n], y:write u16[n]; n;) [true] => n.div_ceil(2048);
    pub scale_f32(y:write f32[n]; n; scale:f32) [true] => n.div_ceil(1024);
    pub zero_f32(y:write f32[n]; n;) [true] => n.div_ceil(1024);
    pub zero_bf16(y:write u16[n]; n;) [true] => n.div_ceil(2048);
    reduce_f32_split(x:read f32[blocks*cols], mid:write f32[splits*cols]; blocks,cols,splits;)
        [splits<=blocks] => cols.div_ceil(32)*splits;
    pub reduce_f32_partials(x:read f32[blocks*cols], y:write f32[cols]; blocks,cols; accum:i32)
        [true] => cols.div_ceil(32);

    pub rmsnorm_fwd_bf16(x:read u16[m*d], w:read f32[d], y:write u16[m*d], inv:write f32[m];
        m,d; eps:f32,zc:i32) [true] => m;
    pub rmsnorm_fwd_f32_in_bf16_out(x:read f32[m*d], w:read f32[d], y:write u16[m*d], inv:write f32[m];
        m,d; eps:f32,zc:i32) [true] => m;
    pub rmsnorm_bwd_bf16<T>(x:read T[m*d], dy:read u16[m*d], w:read f32[d], inv:read f32[m],
        dx:write f32[m*d], dg:write f32[m*d]; m,d; zc:i32,accum:i32) [true] => m;
    pub qk_rmsnorm_bshd_fwd<T>(x:read T[rows*64], w:read f32[64], y:write T[rows*64], inv:write f32[rows];
        rows; eps:f32,zc:i32) [true] => rows.div_ceil(8);
    pub qk_rmsnorm_bshd_bwd<T>(x:read T[rows*64], w:read f32[64], dy:read T[rows*64], inv:read f32[rows],
        dx:write T[rows*64], dg:write f32[rows*64]; rows; zc:i32) [true] => rows.div_ceil(8);
    pub kda_qk_prep_fwd<T>(x:read T[rows*64], w:read f32[64], y:write T[rows*64], inv:write f32[rows];
        rows; eps:f32,zc:i32) [true] => rows.div_ceil(8);
    pub kda_qk_prep_bwd<T>(x:read T[rows*64], w:read f32[64], dy:read T[rows*64], inv:read f32[rows],
        dx:write T[rows*64], dg:write f32[rows*64]; rows; zc:i32) [true] => rows.div_ceil(8);
    pub kda_gates_fwd(raw_a:read f32[m*groups*width], bias:read f32[groups*width], raw_b:read f32[m*groups],
        alpha:write f32[m*groups*width], beta:write f32[m*groups]; m,groups,width;)
        [width==1 || width==64] => (m*groups*width).div_ceil(256);
    pub kda_gates_bwd(alpha:read f32[m*groups*width], beta:read f32[m*groups], da:read f32[m*groups*width],
        db:read f32[m*groups], dra:write f32[m*groups*width], drb:write f32[m*groups]; m,groups,width;)
        [width==1 || width==64] => (m*groups*width).div_ceil(256);

    pub mhc2_read_fwd<T>(x:read f32[m*2*d], proj:read f32[d*8], y:write T[m*d], aux:write f32[m*5];
        m,d; ortho:i32) [true] => m;
    pub mhc2_write_fwd<T>(x:read f32[m*2*d], delta:read T[m*d], aux:read f32[m*5], y:write f32[m*2*d];
        m,d; ortho:i32) [true] => m.div_ceil(8);
    pub mhc2_write_read_zc_rmsnorm_fwd<T,U>(x:read f32[m*2*d], delta:read T[m*d], aux:read f32[m*5],
        y:write f32[m*2*d], proj:read f32[d*8], w:read f32[d], z:write U[m*d], next:write f32[m*5],
        inv:write f32[m]; m,d; ortho:i32,zc:i32) [d<=1024 && d.is_multiple_of(4)] => m.div_ceil(8);
    pub mhc2_write_bwd<T>(x:read f32[m*2*d], delta:read T[m*d], aux:read f32[m*5], dy:read f32[m*2*d],
        dx:write f32[m*2*d], dd:write f32[m*d], dc:write f32[m*3]; m,d; ortho:i32,accum:i32) [true] => m.div_ceil(8);
    pub mhc2_write_bwd_bf16<T>(x:read f32[m*2*d], delta:read T[m*d], aux:read f32[m*5], dy:read f32[m*2*d],
        dx:write f32[m*2*d], dd:write u16[m*d], dc:write f32[m*3]; m,d; ortho:i32,accum:i32) [true] => m.div_ceil(8);
    pub mhc2_read_zc_rmsnorm_fwd<T>(x:read f32[m*2*d], proj:read f32[d*8], w:read f32[d], y:write T[m*d],
        aux:write f32[m*5], inv:write f32[m]; m,d; ortho:i32,zc:i32,grouped:i32)
        [d<=1024 && d.is_multiple_of(4)] => if grouped==0 {m} else {m.div_ceil(8)}
        => mhc2_read_zc_rmsnorm_fwd_block if grouped==0;
    pub mhc2_read_zc_rmsnorm_bwd<T>(x:read f32[m*2*d], proj:read f32[d*8], aux:read f32[m*5], dy:read T[m*d],
        dc:read f32[m*3], w:read f32[d], inv:read f32[m], dx:write f32[m*2*d], dl:write f32[m*4],
        dg:write f32[match grouped { 1=>m.div_ceil(4)*d, 2=>m.min(4096)*d, _=>m*d }]; m,d; ortho:i32,accum:i32,zc:i32,grouped:i32)
        [d<=1024 && d.is_multiple_of(4)] => match grouped { 1=>m.div_ceil(4), 2=>m.min(4096).div_ceil(4), _=>m },
        if grouped==2 {128} else {256}
        => mhc2_read_zc_rmsnorm_bwd_generic if d!=512
        => mhc2_read_zc_rmsnorm_bwd_768 if d==768
        => mhc2_read_zc_rmsnorm_bwd_block if grouped!=2;
    pub mhc2_read_bwd(x:read f32[m*2*d], proj:read f32[d*8], aux:read f32[m*5], dy:read f32[m*d],
        dc:read f32[m*3], dx:write f32[m*2*d], dl:write f32[m*4]; m,d; ortho:i32,accum:i32) [true] => m;
    pub mhc2_proj_bwd(x:read f32[m*2*d], aux:read f32[m*5], dl:read f32[m*4], dw:write f32[blocks*8*d];
        m,d,blocks;) [blocks<=m && m+blocks<=LIMIT] => (blocks*2*d).div_ceil(if d.is_multiple_of(4) {1024} else {256});

    pub canon4_fwd<T>(x:read T[m*d], w:read f32[4*d], doc:read i32[m], y:write T[m*d];
        m,t,d;) [m.is_multiple_of(t)] => (m*d).div_ceil(if d.is_multiple_of(4) {1024} else {256});
    pub canon4_bwd<T>(x:read T[m*d], dy:read T[m*d], w:read f32[4*d], doc:read i32[m],
        dx:write f32[m*d], dw:write f32[blocks*4*d]; m,t,d,blocks;)
        [m.is_multiple_of(t) && blocks<=m && m+blocks<=LIMIT] => (blocks*d).div_ceil(if d.is_multiple_of(4) {1024} else {256});
    pub prope_bshd_fwd<T>(x:read T[m*h*64], pos:read i32[m], y:write T[m*h*64];
        m,h; theta:f32) [true] => (m*h).div_ceil(32);
    pub prope_bshd_bwd<T>(dy:read T[m*h*64], pos:read i32[m], dx:write T[m*h*64];
        m,h; theta:f32) [true] => (m*h).div_ceil(32);
    pub relu2_bf16_fwd(x:read u16[n], y:write u16[n]; n; cap:f32) [true] => n.div_ceil(2048);
    pub relu2_bf16_bwd(x:read u16[n], dy:read u16[n], dx:write u16[n]; n; cap:f32) [true] => n.div_ceil(2048);
    pub attn_gate_mul_fwd<T>(x:read T[rows*width], gate:read f32[rows], y:write T[rows*width];
        rows,width;) [width==1 || width==64] => rows.div_ceil(if width==1 {256} else {32});
    pub attn_gate_mul_bwd<T>(x:read T[rows*width], gate:read f32[rows], dy:read T[rows*width],
        dx:write T[rows*width], dg:write f32[rows]; rows,width;)
        [width==1 || width==64] => rows.div_ceil(if width==1 {256} else {32});

    pub v4_anchor_mix_fwd<T>(v:read T[m*h*64], anchors:read T[k*m*h*64], gate:read f32[h], logits:read f32[h*k],
        y:write T[m*h*64]; m,h,k;) [k<=8] => (m*h).div_ceil(8);
    pub v4_anchor_mix_bwd<T>(v:read T[m*h*64], anchors:read T[k*m*h*64], gate:read f32[h], logits:read f32[h*k],
        dy:read T[m*h*64], dv:write f32[m*h*64], da:write f32[k*m*h*64], dg:write f32[m*h], dl:write f32[m*h*k];
        m,h,k;) [k<=8] => (m*h).div_ceil(8);
    pub depth_route_fwd(x:read f32[m*2*d], anchors:read f32[m*k*d], q:read f32[d], id:read f32[1],
        y:write f32[m*2*d], saved:write f32[m*(k+2)]; m,d,k;) [k<=8] => m;
    pub depth_route_bwd(x:read f32[m*2*d], anchors:read f32[m*k*d], q:read f32[d], saved:read f32[m*(k+2)],
        dy:read f32[m*2*d], dx:write f32[m*2*d], da:write f32[m*k*d], dq:write f32[m*d], did:write f32[m];
        m,d,k;) [k<=8] => m;
    pub depth_backout_fwd(x:read f32[m*2*d], anchors:read f32[m*k*d], beta:read f32[1], lam:read f32[3],
        y:write f32[m*d]; m,d,k;) [true] => m;
    pub depth_backout_bwd(x:read f32[m*2*d], anchors:read f32[m*k*d], beta:read f32[1], lam:read f32[3],
        dy:read f32[m*d], dx:write f32[m*2*d], da:write f32[m*k*d], db:write f32[m], dl:write f32[m*3];
        m,d,k;) [true] => m;
    pub loop_cue_add_fwd(x:read f32[m*2*d], cue:read f32[cue_rows*d], y:write f32[m*2*d];
        m,d,cue_rows; scale:f32) [cue_rows<=2] => (m*2*d).div_ceil(256);
    pub loop_cue_add_bwd(dy:read f32[m*2*d], dx:write f32[m*2*d], dc:write f32[cue_rows*d];
        m,d,cue_rows; scale:f32) [cue_rows<=2 && (2*m+cue_rows)*d<=LIMIT] => (cue_rows*d).div_ceil(256);

    pub embed_engram_fwd<T>(ids:read i32[m], rel:read i32[m], emb:read u16[vocab*d],
        tab0:read T[4*bi*sw], tab1:read T[4*tri*sw], keep:read f32[m/t], streams:write f32[m*2*d],
        mem:write f32[m*8*sw], keys:write i32[m*9]; m,t,d,vocab,bi,tri,sw;)
        [m.is_multiple_of(t) && d.is_multiple_of(2) && vocab+4*(bi+tri)<=LIMIT] => m;
    segment_init(first:write i32[count]; count;) [true] => count.div_ceil(256);
    segment_build(keys:read i32[m*9], first:write i32[vocab+4*(bi+tri)], next:write i32[m*9];
        m,vocab,bi,tri;) [vocab+4*(bi+tri)<=LIMIT] => 9*m.div_ceil(1024).min(32);
    embed_engram_segments(keys:read i32[m*9], first:read i32[vocab+4*(bi+tri)], next:read i32[m*9],
        ds:read f32[m*2*d], dm:read f32[m*8*sw], keep:read f32[m/t], de:write f32[vocab*d],
        dt0:write f32[4*bi*sw], dt1:write f32[4*tri*sw]; m,t,d,vocab,bi,tri,sw;)
        [m.is_multiple_of(t) && d.is_multiple_of(2)] => m*9;
    pub engram_gate_fwd(x:read f32[m*2*d], mem:read f32[m*8*sw], w:read f32[d*2], bias:read f32[2],
        gm:read f32[8*sw], rho:read f32[1], y:write f32[m*8*sw], aux:write f32[m*3]; m,d,sw;) [true] => m;
    pub engram_gate_bwd(x:read f32[m*2*d], mem:read f32[m*8*sw], w:read f32[d*2], gm:read f32[8*sw],
        rho:read f32[1], aux:read f32[m*3], dy:read f32[m*8*sw], dx:write f32[m*2*d], dm:write f32[m*8*sw],
        dw:write f32[m*2*d], db:write f32[m*2], dgm:write f32[m*8*sw]; m,d,sw;) [true] => m;
    pub engram_write_fwd(x:read f32[m*2*d], proj:read f32[m*d], scale:read f32[2], rho:read f32[1],
        y:write f32[m*2*d], rms:write f32[m*2]; m,d;) [true] => m;
    pub engram_write_bwd(proj:read f32[m*d], scale:read f32[2], rho:read f32[1], rms:read f32[m*2],
        dy:read f32[m*2*d], dx:write f32[m*2*d], dp:write f32[m*d], ds:write f32[m*2]; m,d;) [true] => m;
}

impl CoreKernels {
    /// Accumulate into existing tied embedding and table gradients. Scratch sizes
    /// are vocab + 4*(bi+tri) and 9*m i32s. Keys come from embed_engram_fwd.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_engram_bwd(
        &self,
        stream: &HipStream,
        keys: &HipBuffer<i32>,
        first: &mut HipBuffer<i32>,
        next: &mut HipBuffer<i32>,
        ds: &HipBuffer<f32>,
        dm: &HipBuffer<f32>,
        keep: &HipBuffer<f32>,
        de: &mut HipBuffer<f32>,
        dt0: &mut HipBuffer<f32>,
        dt1: &mut HipBuffer<f32>,
        m: i32,
        t: i32,
        d: i32,
        vocab: i32,
        bi: i32,
        tri: i32,
        sw: i32,
    ) -> ResultOf<()> {
        let count = i64::from(vocab) + 4 * (i64::from(bi) + i64::from(tri));
        self.segment_init(
            stream,
            first,
            i32::try_from(count).map_err(|_| "segment count overflow")?,
        )?;
        self.segment_build(stream, keys, first, next, m, vocab, bi, tri)?;
        self.embed_engram_segments(
            stream, keys, first, next, ds, dm, keep, de, dt0, dt1, m, t, d, vocab, bi, tri, sw,
        )
    }
}

// Independent scalar oracles. GPU verification uses f64 central differences
// rather than sharing any derivative implementation with the HIP program.
fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        0x7fc0
    } else {
        (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }
}
fn widen(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}
fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
fn rms(x: &[f64]) -> f64 {
    (dot(x, x) / x.len() as f64 + 1e-5).sqrt()
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn softmax(x: &[f64]) -> Vec<f64> {
    let mx = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let v: Vec<_> = x.iter().map(|z| (z - mx).exp()).collect();
    let z: f64 = v.iter().sum();
    v.iter().map(|p| p / z).collect()
}
fn hash_rows(a: u32, p: u32, x: u32, bi: usize, tri: usize) -> [usize; 8] {
    const PARAMS: [(u64, u64, u64); 8] = [
        (7639, 1_000_003, 2_000_000_011),
        (29717, 1_000_033, 2_000_000_033),
        (53411, 1_000_037, 2_000_000_063),
        (79193, 1_000_039, 2_000_000_087),
        (9157, 1_000_003, 2_000_000_089),
        (41611, 1_000_033, 2_000_000_099),
        (67801, 1_000_037, 2_000_000_137),
        (95203, 1_000_081, 2_000_000_141),
    ];
    const PRIME: u64 = 2_147_483_647;
    std::array::from_fn(|j| {
        let (salt, mult, mix) = PARAMS[j];
        let seq = [a, p, x];
        let skip = [a, x];
        let tokens = match j {
            0..=4 => &seq[1..],
            7 => &skip[..],
            _ => &seq[..],
        };
        let mut h = u64::from(tokens[0]) ^ salt;
        for (i, &token) in tokens.iter().enumerate().skip(1) {
            h = (h * mult + u64::from(token) + 9176 * i as u64) % PRIME;
        }
        h = ((h ^ (h >> 16)) * mix) % PRIME;
        let size = if j < 4 { bi } else { tri };
        (h ^ (h >> 13)) as usize % size + (j % 4) * size
    })
}
#[derive(Clone, Copy, Debug)]
enum Case {
    Head(bool),
    Gates,
    Mhc(bool),
    MhcNorm(bool),
    Canon(usize),
    Rope,
    Gate,
    Value,
    Route,
    Backout,
    Cue,
    Lookup,
    Band,
    Write,
}
const CASES: [Case; 18] = [
    Case::Head(false),
    Case::Head(true),
    Case::Gates,
    Case::Mhc(false),
    Case::Mhc(true),
    Case::MhcNorm(false),
    Case::MhcNorm(true),
    Case::Canon(3),
    Case::Canon(4),
    Case::Rope,
    Case::Gate,
    Case::Value,
    Case::Route,
    Case::Backout,
    Case::Cue,
    Case::Lookup,
    Case::Band,
    Case::Write,
];
const DOC: [i32; 8] = [0, 0, 0, 0, 0, 0, 1, 1];
const IDS: [i32; 5] = [1, 2, 1, 1, 2];
const REL: [i32; 5] = [0, 1, 2, 0, 1];
type Values = Vec<Vec<f64>>;
fn sample(n: usize, seed: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (((i * 19 + seed * 23) % 47) as f64 - 23.) / 32.)
        .collect()
}
impl Case {
    fn inputs(self) -> Values {
        let sizes: &[usize] = match self {
            Self::Head(_) => &[64, 64],
            Self::Gates => &[64, 64, 1],
            Self::Mhc(_) => &[8, 32, 4],
            Self::MhcNorm(_) => &[8, 32, 4, 4],
            Self::Canon(d) => &[8 * d, 4 * d],
            Self::Rope => &[64],
            Self::Gate => &[64, 1],
            Self::Value => &[64, 192, 1, 3],
            Self::Route => &[8, 16, 4, 1],
            Self::Backout => &[8, 16, 1, 3],
            Self::Cue => &[16, 4],
            Self::Lookup => &[12, 12, 20],
            Self::Band => &[8, 8, 8, 2, 8],
            Self::Write => &[8, 4, 2],
        };
        sizes
            .iter()
            .enumerate()
            .map(|(j, &n)| sample(n, j + 1))
            .collect()
    }
    fn eval(self, a: &[Vec<f64>]) -> Values {
        let x = &a[0];
        let blend =
            |b: f64| -> Vec<f64> { (0..4).map(|i| b * x[i] + (1. - b) * x[i + 4]).collect() };
        match self {
            Self::Head(kda) => {
                let r = rms(x);
                let mut y: Vec<_> = x.iter().zip(&a[1]).map(|(u, w)| u * (1. + w) / r).collect();
                if kda {
                    for v in &mut y {
                        *v *= sigmoid(*v);
                    }
                    let n = dot(&y, &y).sqrt().max(1e-6);
                    for v in &mut y {
                        *v /= n;
                    }
                }
                vec![y]
            }
            Self::Gates => vec![
                x.iter().zip(&a[1]).map(|(v, b)| sigmoid(v + b)).collect(),
                vec![2. * sigmoid(a[2][0] - 3f64.ln())],
            ],
            Self::MhcNorm(ortho) => {
                let mut out = Self::Mhc(ortho).eval(a);
                let radius = rms(&out[0]);
                for (v, w) in out[0].iter_mut().zip(&a[3]) {
                    *v = *v / radius * (1. + w);
                }
                out
            }
            Self::Mhc(ortho) => {
                let logits: [f64; 4] = std::array::from_fn(|j| {
                    x.iter()
                        .enumerate()
                        .map(|(i, v)| v * a[1][4 * i + j])
                        .sum::<f64>()
                        / rms(x)
                });
                let [mix, read, u, v] = logits;
                let (p, q, s) = if ortho {
                    let (sin, cos) = (std::f64::consts::FRAC_PI_2 * (mix / 2.).tanh()).sin_cos();
                    (cos, -sin, sin)
                } else {
                    let p = sigmoid(mix + 3.);
                    (p, 1. - p, 1. - p)
                };
                let mut out = vec![0.; 8];
                for i in 0..4 {
                    out[i] = p * x[i] + q * x[i + 4] + 2. * sigmoid(u + 0.2) * a[2][i];
                    out[i + 4] = s * x[i] + p * x[i + 4] + 2. * sigmoid(v - 0.2) * a[2][i];
                }
                vec![blend(sigmoid(read)), out]
            }
            Self::Canon(d) => vec![
                (0..8 * d)
                    .map(|i| {
                        let r = i / d;
                        (0..=r % 4)
                            .filter(|&j| DOC[r] == DOC[r - j])
                            .map(|j| x[i - j * d] * a[1][d * j + i % d])
                            .sum()
                    })
                    .collect(),
            ],
            Self::Rope => {
                let mut y = x.clone();
                for j in 0..16 {
                    let (s, c) = (7. * 500_000f64.powf(-(j as f64) / 32.)).sin_cos();
                    y[j] = x[j] * c - x[j + 32] * s;
                    y[j + 32] = x[j + 32] * c + x[j] * s;
                }
                vec![y]
            }
            Self::Gate => vec![x.iter().map(|v| v * sigmoid(a[1][0])).collect()],
            Self::Value => {
                let w = softmax(&a[3]);
                let g = sigmoid(a[2][0]);
                vec![
                    (0..64)
                        .map(|i| {
                            let target: f64 = (0..3).map(|j| w[j] * a[1][64 * j + i]).sum();
                            x[i] + g * (target - x[i])
                        })
                        .collect(),
                ]
            }
            Self::Route => {
                let h = blend(0.6);
                let mut logits = vec![a[3][0] + 4f64.ln()];
                logits.extend(a[1].chunks(4).map(|v| dot(v, &a[2])));
                let w = softmax(&logits);
                vec![
                    (0..8)
                        .map(|i| {
                            let read: f64 = (0..4).map(|j| w[j + 1] * a[1][4 * j + i % 4]).sum();
                            x[i] + (w[0] - 1.) * h[i % 4] + rms(&h) * read
                        })
                        .collect(),
                ]
            }
            Self::Backout => {
                let h = blend(a[2][0]);
                vec![
                    (0..4)
                        .map(|i| {
                            h[i] - rms(&h)
                                * (0..3).map(|j| a[3][j] * a[1][4 * (j + 1) + i]).sum::<f64>()
                        })
                        .collect(),
                ]
            }
            Self::Cue => vec![(0..16).map(|i| x[i] + a[1][i % 4]).collect()],
            Self::Lookup => {
                let mut streams = Vec::new();
                let mut mem = Vec::new();
                for (i, &id) in IDS.iter().enumerate() {
                    let b = id as usize * 4;
                    for sign in [1., -1.] {
                        streams.extend((0..4).map(|c| x[b + c] + sign * 0.05 * x[b + (c + 2) % 4]));
                    }
                    let prev = |n: usize| {
                        if REL[i] >= n as i32 {
                            IDS[i - n] as u32
                        } else {
                            3
                        }
                    };
                    for (j, key) in hash_rows(prev(2), prev(1), id as u32, 3, 5)
                        .into_iter()
                        .enumerate()
                    {
                        mem.push(a[1 + j / 4][key]);
                    }
                }
                vec![streams, mem]
            }
            Self::Band => {
                let h = blend(0.6);
                let mut y = a[1].clone();
                for (j, range) in [0..5, 5..8].into_iter().enumerate() {
                    let z: f64 = (0..4).map(|c| h[c] * a[2][2 * c + j] / rms(&h)).sum();
                    let gate = sigmoid(
                        z + a[3][j] + dot(&a[1][range.clone()], &a[4][range.clone()]) / 0.5,
                    );
                    for c in range {
                        y[c] *= gate / 0.5;
                    }
                }
                vec![y]
            }
            Self::Write => {
                // Detached scales stay fixed while perturbing x.
                let base = sample(8, 1);
                vec![
                    (0..8)
                        .map(|i| {
                            let j = i / 4;
                            x[i] + 0.6
                                * sigmoid(a[2][j])
                                * rms(&base[4 * j..4 * j + 4])
                                * a[1][i % 4]
                                / 0.75
                        })
                        .collect(),
                ]
            }
        }
    }
    fn loss(self, x: &Values, dy: &Values) -> f64 {
        self.eval(x).iter().zip(dy).map(|(a, b)| dot(a, b)).sum()
    }
    fn gradients(self, x: &Values, dy: &Values) -> Values {
        let mut point = x.clone();
        let mut grads = x.clone();
        let step = 1e-5;
        for (i, buf) in grads.iter_mut().enumerate() {
            for (j, g) in buf.iter_mut().enumerate() {
                point[i][j] = x[i][j] + step;
                let hi = self.loss(&point, dy);
                point[i][j] = x[i][j] - step;
                let lo = self.loss(&point, dy);
                point[i][j] = x[i][j];
                *g = (hi - lo) / (2. * step);
            }
        }
        grads
    }
}

// Disjoint ID ranges with a hot bucket, random collisions, invalid IDs,
// and long runs crossing both wave and tile boundaries.
const SEGMENT_ROWS: [usize; 5] = [1, 17, 1024, 8192, 65536];
const SEGMENT_WIDTH: usize = 4093;
fn segment_fixture(m: usize) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let mut keys = vec![-1; 9 * m];
    let mut first = vec![-1; 9 * SEGMENT_WIDTH];
    let mut next = vec![-1; 9 * m];
    for r in (0..m).rev() {
        for j in 0..9 {
            let i = 9 * r + j;
            if j == 0 && r % 17 == 3 {
                continue;
            }
            let bin = match j {
                1 => 0,
                2 => r / 513,
                3 => r % 13,
                _ => (i as u32).wrapping_mul(2654435761).rotate_left(7) as usize % SEGMENT_WIDTH,
            };
            let id = j * SEGMENT_WIDTH + bin;
            keys[i] = id as i32;
            next[i] = first[id];
            first[id] = r as i32;
        }
    }
    (keys, first, next)
}

type FBuffer = HipBuffer<f32>;
struct Audit<'a> {
    hip: &'a Arc<HipRuntime>,
    stream: &'a HipStream,
    kernels: &'a CoreKernels,
}
impl Audit<'_> {
    fn upload<T: Copy>(&self, x: &[T]) -> ResultOf<HipBuffer<T>> {
        let mut b = self.hip.alloc(x.len())?;
        b.copy_from_host(x)?;
        Ok(b)
    }
    fn read<T: Copy + Default>(&self, b: &HipBuffer<T>) -> ResultOf<Vec<T>> {
        self.stream.synchronize()?;
        let mut v = vec![T::default(); b.len()];
        b.copy_to_host(&mut v)?;
        Ok(v)
    }
    fn buffers(&self, x: &Values) -> ResultOf<Vec<FBuffer>> {
        x.iter()
            .map(|v| self.upload(&v.iter().map(|&a| a as f32).collect::<Vec<_>>()))
            .collect()
    }
    fn case(&self, case: Case) -> ResultOf<f64> {
        let k = self.kernels;
        let s = self.stream;
        let inputs = case.inputs();
        let outputs = case.eval(&inputs);
        let seed: Values = outputs
            .iter()
            .enumerate()
            .map(|(i, x)| sample(x.len(), 11 + i))
            .collect();
        let reference = case.gradients(&inputs, &seed);
        let x = self.buffers(&inputs)?;
        let dy = self.buffers(&seed)?;
        let empty = |a: &Values| -> ResultOf<Vec<FBuffer>> {
            a.iter()
                .map(|b| self.upload(&vec![f32::NAN; b.len()]))
                .collect()
        };
        let mut y = empty(&outputs)?;
        let mut dx = empty(&inputs)?;
        let temp = |n| self.hip.alloc::<f32>(n);
        // Destructure disjoint output borrows in ABI order.
        macro_rules! unpack {
            ($buf:ident,$($name:ident),+) => {
                let [$($name),+]=$buf.as_mut_slice() else {return Err("parity fixture arity".into())};
            };
        }
        match case {
            Case::Head(kda) => {
                let mut inv = temp(1)?;
                unpack!(dx, du, dw);
                if kda {
                    k.kda_qk_prep_fwd(s, &x[0], &x[1], &mut y[0], &mut inv, 1, 1e-5, 1)?;
                    k.kda_qk_prep_bwd(s, &x[0], &x[1], &dy[0], &inv, du, dw, 1, 1)?;
                } else {
                    k.qk_rmsnorm_bshd_fwd(s, &x[0], &x[1], &mut y[0], &mut inv, 1, 1e-5, 1)?;
                    k.qk_rmsnorm_bshd_bwd(s, &x[0], &x[1], &dy[0], &inv, du, dw, 1, 1)?;
                }
            }
            Case::Gates => {
                unpack!(y, a, b);
                unpack!(dx, da, dbias, db);
                k.kda_gates_fwd(s, &x[0], &x[1], &x[2], a, b, 1, 1, 64)?;
                k.kda_gates_bwd(s, a, b, &dy[0], &dy[1], da, db, 1, 1, 64)?;
                k.reduce_f32_partials(s, da, dbias, 1, 64, 0)?;
            }
            Case::MhcNorm(ortho) => {
                let (mut aux, mut dc, mut dl, mut inv) = (temp(5)?, temp(3)?, temp(4)?, temp(1)?);
                let mode = i32::from(ortho);
                unpack!(dx, du, dw, dd, dg);
                k.mhc2_read_zc_rmsnorm_fwd(
                    s, &x[0], &x[1], &x[3], &mut y[0], &mut aux, &mut inv, 1, 4, mode, 1, 0,
                )?;
                k.mhc2_write_fwd(s, &x[0], &x[2], &aux, &mut y[1], 1, 4, mode)?;
                k.mhc2_write_bwd(
                    s, &x[0], &x[2], &aux, &dy[1], du, dd, &mut dc, 1, 4, mode, 0,
                )?;
                k.mhc2_read_zc_rmsnorm_bwd(
                    s, &x[0], &x[1], &aux, &dy[0], &dc, &x[3], &inv, du, &mut dl, dg, 1, 4, mode,
                    1, 1, 0,
                )?;
                k.mhc2_proj_bwd(s, &x[0], &aux, &dl, dw, 1, 4, 1)?;
            }
            Case::Mhc(ortho) => {
                let (mut aux, mut dc, mut dl) = (temp(5)?, temp(3)?, temp(4)?);
                let mode = i32::from(ortho);
                unpack!(dx, du, dw, dd);
                k.mhc2_read_fwd(s, &x[0], &x[1], &mut y[0], &mut aux, 1, 4, mode)?;
                k.mhc2_write_fwd(s, &x[0], &x[2], &aux, &mut y[1], 1, 4, mode)?;
                k.mhc2_write_bwd(
                    s, &x[0], &x[2], &aux, &dy[1], du, dd, &mut dc, 1, 4, mode, 0,
                )?;
                k.mhc2_read_bwd(
                    s, &x[0], &x[1], &aux, &dy[0], &dc, du, &mut dl, 1, 4, mode, 1,
                )?;
                k.mhc2_proj_bwd(s, &x[0], &aux, &dl, dw, 1, 4, 1)?;
            }
            Case::Canon(d) => {
                let doc = self.upload(&DOC)?;
                let mut part = temp(8 * d)?;
                let d = d as i32;
                unpack!(dx, du, dw);
                k.canon4_fwd(s, &x[0], &x[1], &doc, &mut y[0], 8, 4, d)?;
                k.canon4_bwd(s, &x[0], &dy[0], &x[1], &doc, du, &mut part, 8, 4, d, 2)?;
                k.reduce_f32_partials(s, &part, dw, 2, 4 * d, 0)?;
            }
            Case::Rope => {
                let pos = self.upload(&[7])?;
                k.prope_bshd_fwd(s, &x[0], &pos, &mut y[0], 1, 1, 500_000.)?;
                k.prope_bshd_bwd(s, &dy[0], &pos, &mut dx[0], 1, 1, 500_000.)?;
            }
            Case::Gate => {
                unpack!(dx, du, dg);
                k.attn_gate_mul_fwd(s, &x[0], &x[1], &mut y[0], 1, 64)?;
                k.attn_gate_mul_bwd(s, &x[0], &x[1], &dy[0], du, dg, 1, 64)?;
            }
            Case::Value => {
                unpack!(dx, dv, da, dg, dl);
                k.v4_anchor_mix_fwd(s, &x[0], &x[1], &x[2], &x[3], &mut y[0], 1, 1, 3)?;
                k.v4_anchor_mix_bwd(
                    s, &x[0], &x[1], &x[2], &x[3], &dy[0], dv, da, dg, dl, 1, 1, 3,
                )?;
            }
            Case::Route => {
                let mut saved = temp(6)?;
                unpack!(dx, du, da, dq, did);
                k.depth_route_fwd(
                    s, &x[0], &x[1], &x[2], &x[3], &mut y[0], &mut saved, 1, 4, 4,
                )?;
                k.depth_route_bwd(
                    s, &x[0], &x[1], &x[2], &saved, &dy[0], du, da, dq, did, 1, 4, 4,
                )?;
            }
            Case::Backout => {
                unpack!(dx, du, da, db, dl);
                k.depth_backout_fwd(s, &x[0], &x[1], &x[2], &x[3], &mut y[0], 1, 4, 4)?;
                k.depth_backout_bwd(
                    s, &x[0], &x[1], &x[2], &x[3], &dy[0], du, da, db, dl, 1, 4, 4,
                )?;
            }
            Case::Cue => {
                unpack!(dx, du, dc);
                k.loop_cue_add_fwd(s, &x[0], &x[1], &mut y[0], 2, 4, 1, 1.)?;
                k.loop_cue_add_bwd(s, &dy[0], du, dc, 2, 4, 1, 1.)?;
            }
            Case::Lookup => {
                let ids = self.upload(&IDS)?;
                let rel = self.upload(&REL)?;
                let keep = self.upload(&[1f32])?;
                let emb = self.upload(
                    &inputs[0]
                        .iter()
                        .map(|&v| bf16(v as f32))
                        .collect::<Vec<_>>(),
                )?;
                let (mut keys, mut first, mut next) = (
                    self.hip.alloc(45)?,
                    self.hip.alloc(35)?,
                    self.hip.alloc(45)?,
                );
                unpack!(y, streams, mem);
                for buf in &mut dx {
                    buf.zero_async(s)?;
                }
                unpack!(dx, de, dt0, dt1);
                k.embed_engram_fwd(
                    s, &ids, &rel, &emb, &x[1], &x[2], &keep, streams, mem, &mut keys, 5, 5, 4, 3,
                    3, 5, 1,
                )?;
                k.embed_engram_bwd(
                    s, &keys, &mut first, &mut next, &dy[0], &dy[1], &keep, de, dt0, dt1, 5, 5, 4,
                    3, 3, 5, 1,
                )?;
            }
            Case::Band => {
                let rho = self.upload(&[0.5f32])?;
                let mut aux = temp(3)?;
                unpack!(dx, du, dm, dw, db, dgm);
                k.engram_gate_fwd(
                    s, &x[0], &x[1], &x[2], &x[3], &x[4], &rho, &mut y[0], &mut aux, 1, 4, 1,
                )?;
                k.engram_gate_bwd(
                    s, &x[0], &x[1], &x[2], &x[4], &rho, &aux, &dy[0], du, dm, dw, db, dgm, 1, 4, 1,
                )?;
            }
            Case::Write => {
                let rho = self.upload(&[0.75f32])?;
                let mut rms = temp(2)?;
                unpack!(dx, du, dp, ds);
                k.engram_write_fwd(s, &x[0], &x[1], &x[2], &rho, &mut y[0], &mut rms, 1, 4)?;
                k.engram_write_bwd(s, &x[1], &x[2], &rho, &rms, &dy[0], du, dp, ds, 1, 4)?;
            }
        }
        let mut worst = 0f64;
        for (i, (b, target)) in y
            .iter()
            .chain(&dx)
            .zip(outputs.iter().chain(&reference))
            .enumerate()
        {
            for (j, (v, r)) in self.read(b)?.into_iter().zip(target).enumerate() {
                let diff = (f64::from(v) - r).abs();
                if !v.is_finite() || diff > 5e-5 * (1. + r.abs()) {
                    return Err(format!(
                        "{case:?} buffer {i} index {j}: got {v}, expected {r}"
                    ));
                }
                worst = worst.max(diff);
            }
        }
        Ok(worst)
    }

    // Compare against the actual split model kernels, including the reduction
    // order of gain_vec and the short final group. The core-only f64 oracle
    // independently checks the composed VJP, including projection gradients.
    fn fused_read(&self, compiler: &HiprtcCompiler, arch: &str) -> ResultOf<()> {
        let target = format!("--offload-arch={arch}");
        let code = compiler.compile_cached(
            Path::new(".hip_cache"),
            "lean_model.hip",
            &[
                CORE_HIP,
                "\n#define MODEL_BF16 1\n",
                crate::model::MODEL_HIP,
            ]
            .concat(),
            &[&target, "-O3", "-std=c++17"],
        )?;
        let module = self.hip.load_module_data(&code)?;
        let (k, s) = (self.kernels, self.stream);
        for (d, grouped) in [(64, 0), (256, 1), (512, 0), (512, 1), (768, 1), (1024, 0)] {
            let gain = module.function(if grouped == 1 { "gain_vec" } else { "gain" })?;
            let m = 5i32;
            let n = (m * d) as usize;
            let parts = if grouped == 1 { 2 } else { 5 };
            let data = |len, seed| {
                sample(len, seed)
                    .into_iter()
                    .map(|x| x as f32)
                    .collect::<Vec<_>>()
            };
            let x = self.upload(&data(2 * n, 1))?;
            let proj = self.upload(
                &data(8 * d as usize, 2)
                    .into_iter()
                    .map(|v| v * 0.013)
                    .collect::<Vec<_>>(),
            )?;
            let w = self.upload(&data(d as usize, 3))?;
            let buf = |len| self.hip.alloc::<f32>(len);
            let (mut h, mut aux, mut y, mut dh) = (buf(n)?, buf(25)?, buf(n)?, buf(n)?);
            let (mut dg, mut dl, mut dx) = (buf(parts * d as usize)?, buf(20)?, buf(2 * n)?);
            let (mut aux2, mut inv, mut out) = (buf(25)?, buf(5)?, buf(n)?);
            let (mut dg2, mut dl2, mut dx2) = (buf(parts * d as usize)?, buf(20)?, buf(2 * n)?);
            let mut out16 = self.hip.alloc::<u16>(n)?;
            // Exercise both the two-pass VJP and large-gradient replay.
            // Power-of-two scaling preserves the exact BF16 fixtures.
            for (ortho, zc) in [(0, 0), (1, 1), (0, 1), (1, 0)] {
                let scale = if ortho == zc { 1. } else { 1. / 4096. };
                let g: Vec<_> = data(n, 4).into_iter().map(|x| x * scale).collect();
                let dy = self.upload(&g)?;
                let dy16 = self.upload(&g.iter().copied().map(bf16).collect::<Vec<_>>())?;
                let dc = self.upload(
                    &data(15, 5)
                        .into_iter()
                        .map(|x| x * scale)
                        .collect::<Vec<_>>(),
                )?;
                k.mhc2_read_fwd(s, &x, &proj, &mut h, &mut aux, m, d, ortho)?;
                for back in [false, true] {
                    let grad = if back { dy.as_ptr() } else { std::ptr::null() };
                    let rows = if grouped == 1 { m } else { d };
                    let grid = if grouped == 1 { 1 } else { m as u32 };
                    let (hp, wp, yp) = (h.as_ptr(), w.as_ptr(), y.as_mut_ptr());
                    let (dhp, dgp) = (dh.as_mut_ptr(), dg.as_mut_ptr());
                    let mut args = [
                        argument(&hp),
                        argument(&wp),
                        argument(&yp),
                        argument(&grad),
                        argument(&dhp),
                        argument(&dgp),
                        argument(&d),
                        argument(&rows),
                        argument(&zc),
                    ];
                    // SAFETY: gain and gain_vec share this pointer ABI. Buffers
                    // cover five rows or two grouped partials and outlive sync.
                    unsafe {
                        gain.launch([grid, 1, 1], [256, 1, 1], 0, s, &mut args)?;
                    }
                }
                k.mhc2_read_bwd(
                    s, &x, &proj, &aux, &dh, &dc, &mut dx, &mut dl, m, d, ortho, 0,
                )?;
                for packed in [false, true] {
                    if packed {
                        k.mhc2_read_zc_rmsnorm_fwd(
                            s, &x, &proj, &w, &mut out16, &mut aux2, &mut inv, m, d, ortho, zc,
                            grouped,
                        )?;
                        k.mhc2_read_zc_rmsnorm_bwd(
                            s, &x, &proj, &aux2, &dy16, &dc, &w, &inv, &mut dx2, &mut dl2,
                            &mut dg2, m, d, ortho, 0, zc, grouped,
                        )?;
                        if self.read(&out16)?
                            != self.read(&y)?.into_iter().map(bf16).collect::<Vec<_>>()
                        {
                            return Err(format!("fused BF16 output mismatch D={d}"));
                        }
                    } else {
                        k.mhc2_read_zc_rmsnorm_fwd(
                            s, &x, &proj, &w, &mut out, &mut aux2, &mut inv, m, d, ortho, zc,
                            grouped,
                        )?;
                        k.mhc2_read_zc_rmsnorm_bwd(
                            s, &x, &proj, &aux2, &dy, &dc, &w, &inv, &mut dx2, &mut dl2, &mut dg2,
                            m, d, ortho, 0, zc, grouped,
                        )?;
                    }
                    for (name, got, expected) in [
                        ("aux", &aux2, &aux),
                        ("dx", &dx2, &dx),
                        ("dl", &dl2, &dl),
                        ("dg", &dg2, &dg),
                        ("y", &out, &y),
                    ] {
                        if packed && name == "y" {
                            continue;
                        }
                        for (i, (a, b)) in self
                            .read(got)?
                            .into_iter()
                            .zip(self.read(expected)?)
                            .enumerate()
                        {
                            let tol = 1e-6 * (1.0 + b.abs());
                            if !a.is_finite() || (a - b).abs() > tol {
                                return Err(format!(
                                    "fused read {name}[{i}] D={d} packed={packed}: {a} vs {b}"
                                ));
                            }
                        }
                    }
                }
                if grouped == 1 {
                    // With five tokens, mode 2 exposes the individual gain
                    // derivatives. Fold them in the reference groups of four.
                    let mut per_row = buf(n)?;
                    k.mhc2_read_zc_rmsnorm_bwd(
                        s,
                        &x,
                        &proj,
                        &aux2,
                        &dy,
                        &dc,
                        &w,
                        &inv,
                        &mut dx2,
                        &mut dl2,
                        &mut per_row,
                        m,
                        d,
                        ortho,
                        0,
                        zc,
                        2,
                    )?;
                    let close = |got: Vec<f32>, expected: Vec<f32>| {
                        got.len() == expected.len()
                            && got.into_iter().zip(expected).all(|(a, b)| {
                                a.is_finite() && (a - b).abs() <= 1e-6 * (1.0 + b.abs())
                            })
                    };
                    if !close(self.read(&dx2)?, self.read(&dx)?)
                        || !close(self.read(&dl2)?, self.read(&dl)?)
                    {
                        return Err(format!("capped read VJP mismatch D={d}"));
                    }
                    let rows = self.read(&per_row)?;
                    let width = d as usize;
                    for (i, expected) in self.read(&dg)?.into_iter().enumerate() {
                        let start = (i / width) * 4 * width + i % width;
                        let got: f32 = rows[start..].iter().step_by(width).take(4).sum();
                        if !got.is_finite() || (expected - got).abs() > 1e-6 * (1. + expected.abs())
                        {
                            return Err(format!("capped gain gradient mismatch D={d} at {i}"));
                        }
                    }
                }
                k.mhc2_write_fwd(s, &x, &dy, &aux, &mut dx, m, d, ortho)?;
                k.mhc2_write_fwd(s, &x, &dy16, &aux, &mut dx2, m, d, ortho)?;
                if self.read(&dx)? != self.read(&dx2)? {
                    return Err(format!("packed write output mismatch D={d}"));
                }
                // Compare all saved outputs against the actual warp split,
                // including the model's BF16 delta / FP32 Canon4 input.
                let (mut next, mut next_inv) = (buf(25)?, buf(5)?);
                k.mhc2_read_zc_rmsnorm_fwd(
                    s, &dx, &proj, &w, &mut out, &mut aux2, &mut inv, m, d, ortho, zc, 1,
                )?;
                for (packed, packed_out) in [(false, false), (true, false), (true, true)] {
                    if packed_out {
                        k.mhc2_write_read_zc_rmsnorm_fwd(
                            s,
                            &x,
                            &dy16,
                            &aux,
                            &mut dx2,
                            &proj,
                            &w,
                            &mut out16,
                            &mut next,
                            &mut next_inv,
                            m,
                            d,
                            ortho,
                            zc,
                        )?;
                        if self.read(&out16)?
                            != self.read(&out)?.into_iter().map(bf16).collect::<Vec<_>>()
                        {
                            return Err(format!("write/read BF16 mismatch D={d} ortho={ortho}"));
                        }
                    } else if packed {
                        k.mhc2_write_read_zc_rmsnorm_fwd(
                            s,
                            &x,
                            &dy16,
                            &aux,
                            &mut dx2,
                            &proj,
                            &w,
                            &mut h,
                            &mut next,
                            &mut next_inv,
                            m,
                            d,
                            ortho,
                            zc,
                        )?;
                    } else {
                        k.mhc2_write_read_zc_rmsnorm_fwd(
                            s,
                            &x,
                            &dy,
                            &aux,
                            &mut dx2,
                            &proj,
                            &w,
                            &mut h,
                            &mut next,
                            &mut next_inv,
                            m,
                            d,
                            ortho,
                            zc,
                        )?;
                    }
                    for (name, got, expected) in [
                        ("residual", &dx2, &dx),
                        ("aux", &next, &aux2),
                        ("inv", &next_inv, &inv),
                        ("pre", &h, &out),
                    ] {
                        if packed_out && name == "pre" {
                            continue;
                        }
                        for (i, (a, b)) in self
                            .read(got)?
                            .into_iter()
                            .zip(self.read(expected)?)
                            .enumerate()
                        {
                            if !a.is_finite()
                                || !b.is_finite()
                                || (a - b).abs() > 1e-6 * (1. + b.abs())
                            {
                                return Err(format!(
                                    "write/read {name}[{i}] D={d} ortho={ortho} packed={packed}: {a} vs {b}"
                                ));
                            }
                        }
                    }
                }
                k.mhc2_write_bwd(
                    s, &x, &dy, &aux, &x, &mut dx, &mut h, &mut dl, m, d, ortho, 0,
                )?;
                k.mhc2_write_bwd_bf16(
                    s, &x, &dy16, &aux, &x, &mut dx2, &mut out16, &mut dl2, m, d, ortho, 0,
                )?;
                if self.read(&out16)? != self.read(&h)?.into_iter().map(bf16).collect::<Vec<_>>()
                    || self.read(&dx)? != self.read(&dx2)?
                    || self.read(&dl)?[..15] != self.read(&dl2)?[..15]
                {
                    return Err(format!("packed write VJP mismatch D={d}"));
                }
            }
        }
        Ok(())
    }

    fn segments(&self) -> ResultOf<()> {
        for m in SEGMENT_ROWS {
            let (keys, heads, links) = segment_fixture(m);
            let input = self.upload(&keys)?;
            let mut first = self.hip.alloc::<i32>(heads.len())?;
            let mut next = self.upload(&vec![-1i32; links.len()])?;
            let width = SEGMENT_WIDTH as i32;
            self.kernels
                .segment_init(self.stream, &mut first, heads.len() as i32)?;
            self.kernels.segment_build(
                self.stream,
                &input,
                &mut first,
                &mut next,
                m as i32,
                width,
                width,
                width,
            )?;
            if self.read(&first)? != heads || self.read(&next)? != links {
                return Err(format!("ordered segment mismatch at M={m}"));
            }
        }
        Ok(())
    }

    fn precision(&self) -> ResultOf<()> {
        let k = self.kernels;
        let s = self.stream;
        let mut data: Vec<_> = sample(2053, 3).iter().map(|&x| x as f32).collect();
        data[..7].copy_from_slice(&[
            0.,
            -0.,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x3f80_8000),
            f32::from_bits(0x3f81_8000),
        ]);
        // Exercise both halves of each packed word and the scalar tail.
        data[7] = f32::from_bits(0xff80_0001);
        *data.last_mut().unwrap() = f32::from_bits(0x7f80_0001);
        let n = data.len() as i32;
        let src = self.upload(&data)?;
        let mut b = self.hip.alloc(data.len())?;
        let mut f = self.hip.alloc(data.len())?;
        k.f32_to_bf16(s, &src, &mut b, n)?;
        k.bf16_to_f32(s, &b, &mut f, n)?;
        let expected: Vec<_> = data.iter().copied().map(bf16).collect();
        if self.read(&b)? != expected
            || self
                .read(&f)?
                .iter()
                .zip(&expected)
                .any(|(x, &w)| x.to_bits() != widen(w).to_bits())
        {
            return Err("BF16 RNE or expansion mismatch".into());
        }
        let x = self.upload(&vec![2f32; data.len()])?;
        let u = self.upload(&vec![bf16(2.); data.len()])?;
        k.zero_f32(s, &mut f, n)?;
        k.zero_bf16(s, &mut b, n)?;
        k.add_f32(s, &x, &mut f, n, 0.5)?;
        k.scale_f32(s, &mut f, n, 3.)?;
        k.add_bf16_to_bf16(s, &u, &mut b, n)?;
        k.reduce_f32_partials(s, &x, &mut f, 1, n, 1)?;
        if self.read(&f)?.iter().any(|&v| v != 5.) || self.read(&b)?.iter().any(|&v| v != bf16(2.))
        {
            return Err("vector arithmetic mismatch".into());
        }
        // Distinct dyadic inputs catch swapped columns and missing rows with
        // exact sums, including the unrolled loop, its tail and a partial wave.
        let partials: Vec<_> = sample(16_389, 7).iter().map(|&x| x as f32).collect();
        let input = self.upload(&partials)?;
        for cols in [1, 2, 3, 4, 5, 8, 11, 16, 19, 31, 32, 33, 64, 65, 512] {
            let rows = partials.len() / cols;
            k.reduce_f32_partials(s, &input, &mut f, rows as i32, cols as i32, 0)?;
            let got = self.read(&f)?;
            let mut mid = self.hip.alloc(7 * cols)?;
            k.reduce_f32_split(s, &input, &mut mid, rows as i32, cols as i32, 7)?;
            k.reduce_f32_partials(s, &mid, &mut f, 7, cols as i32, 1)?;
            let twice = self.read(&f)?;
            for (c, &v) in got[..cols].iter().enumerate() {
                let want: f32 = partials.chunks_exact(cols).map(|row| row[c]).sum();
                if v != want || twice[c] != 2. * want {
                    return Err(format!(
                        "partial reduction mismatch at width {cols}, column {c}"
                    ));
                }
            }
        }
        let values = [-1., 0., 1., 2., 3., 5., 6., 7., 16., 17.];
        let h = self.upload(&values.map(bf16))?;
        for cap in [0., 6., 16.] {
            k.relu2_bf16_fwd(s, &h, &mut b, 10, cap)?;
            let mut dx = self.hip.alloc(10)?;
            k.relu2_bf16_bwd(s, &h, &u, &mut dx, 10, cap)?;
            let got = self.read(&b)?;
            let grad = self.read(&dx)?;
            for (j, &v) in values.iter().enumerate() {
                let (y, g) = relu_reference(v, 2., cap);
                if got[j] != bf16(y) || grad[j] != bf16(g) {
                    return Err("ReLU2 mismatch".into());
                }
            }
        }
        for d in [7, 64, 512] {
            let host: Vec<_> = sample(d, 2).into_iter().map(|x| x as f32).collect();
            let input = self.upload(&host)?;
            let h = self.upload(&host.iter().copied().map(bf16).collect::<Vec<_>>())?;
            let mut inv = self.hip.alloc(1)?;
            let mut dg = self.hip.alloc(d)?;
            for zc in [0, 1] {
                let (target, gx, gw) = norm_reference(&host, zc);
                for float_input in [false, true] {
                    let cols = d as i32;
                    if float_input {
                        k.rmsnorm_fwd_f32_in_bf16_out(
                            s, &input, &input, &mut b, &mut inv, 1, cols, 1e-5, zc,
                        )?;
                        k.rmsnorm_bwd_bf16(
                            s, &input, &u, &input, &inv, &mut f, &mut dg, 1, cols, zc, 0,
                        )?;
                    } else {
                        k.rmsnorm_fwd_bf16(s, &h, &input, &mut b, &mut inv, 1, cols, 1e-5, zc)?;
                        k.rmsnorm_bwd_bf16(
                            s, &h, &u, &input, &inv, &mut f, &mut dg, 1, cols, zc, 0,
                        )?;
                    }
                    let y = self.read(&b)?;
                    let dx = self.read(&f)?;
                    let dw = self.read(&dg)?;
                    for j in 0..d {
                        let close =
                            |v: f32, r: f32| v.is_finite() && (v - r).abs() < 2e-5 * (1. + r.abs());
                        if y[j] != bf16(target[j]) || !close(dx[j], gx[j]) || !close(dw[j], gw[j]) {
                            return Err(format!("RMSNorm mismatch at {j}, width {d}, zc={zc}"));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
fn relu_reference(x: f32, dy: f32, cap: f32) -> (f32, f32) {
    let u = x.max(0.);
    if cap > 0. && u > cap {
        (cap * cap, 0.)
    } else {
        (u * u, 2. * u * dy)
    }
}
// The precision fixture uses w=x and dy=2. Treat w as independent when differentiating.
fn norm_reference(x: &[f32], zc: i32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let u: Vec<_> = x.iter().map(|&v| f64::from(v)).collect();
    let r = rms(&u);
    let g: Vec<_> = u.iter().map(|&v| v + f64::from(zc)).collect();
    let k = dot(&g, &u) / (u.len() as f64 * r * r);
    let y = u.iter().zip(&g).map(|(x, w)| (x * w / r) as f32).collect();
    let dx = u
        .iter()
        .zip(&g)
        .map(|(x, w)| (2. * (w - k * x) / r) as f32)
        .collect();
    let dw = u.iter().map(|x| (2. * x / r) as f32).collect();
    (y, dx, dw)
}

/// Explicit, synchronous verification on an already selected device.
/// Run outside graph capture. No device discovery or implicit training launch.
pub fn verify_core_kernels_gpu(
    hip: &Arc<HipRuntime>,
    compiler: &HiprtcCompiler,
    stream: &HipStream,
    arch: &str,
) -> Result<String, String> {
    let kernels = CoreKernels::compile(hip, compiler, arch)?;
    let audit = Audit {
        hip,
        stream,
        kernels: &kernels,
    };
    audit.precision()?;
    audit.fused_read(compiler, arch)?;
    audit.segments()?;
    let mut worst = 0f64;
    for case in CASES {
        worst = worst.max(audit.case(case)?);
    }
    Ok(format!(
        "Core HIP parity passed: precision + {} forward/gradient cases, max_abs={worst:.3e}",
        CASES.len()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn near(a: f64, b: f64) {
        assert!((a - b).abs() < 2e-8 * (1. + b.abs()), "{a} versus {b}");
    }

    #[test]
    fn exact_hip_signatures_and_reduction_sanity() {
        let sigs = signatures();
        assert_eq!(sigs.len(), CORE_HIP.matches("KERNEL void ").count());
        for (name, args) in sigs {
            let cpp = args
                .iter()
                .map(|&(mode, ty, arg)| {
                    let base = match (ty, mode) {
                        ("T" | "U", "") | ("i32", _) => "int",
                        ("T" | "U", _) => "void",
                        ("u16", _) => "B",
                        ("f32", _) => "float",
                        _ => panic!("unknown type {ty}"),
                    };
                    match mode {
                        "read" => format!("const {base}* {arg}"),
                        "write" => format!("{base}* {arg}"),
                        _ => format!("{base} {arg}"),
                    }
                })
                .collect::<Vec<_>>()
                .join(",");
            let decl = format!("KERNEL void {name}({cpp}) {{");
            assert_eq!(CORE_HIP.matches(&decl).count(), 1, "{decl}");
        }
        let mut stack = vec![];
        for line in CORE_HIP.lines() {
            for c in line.split("//").next().unwrap().chars() {
                match c {
                    '(' => stack.push(')'),
                    '{' => stack.push('}'),
                    '[' => stack.push(']'),
                    ')' | '}' | ']' => assert_eq!(stack.pop(), Some(c)),
                    _ => (),
                }
            }
        }
        assert!(stack.is_empty());
        assert!(!CORE_HIP.contains("atomicAdd"));
        assert!(CORE_HIP.contains("__shfl_xor(x,k,32)"));
        assert!(CORE_HIP.is_ascii());
    }
    #[test]
    fn bf16_ties_nans_and_roundtrip() {
        for n in 0..=u16::MAX {
            let v = widen(n);
            assert_eq!(bf16(v), if v.is_nan() { 0x7fc0 } else { n });
        }
        assert_eq!(bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0xbf81_8000)), 0xbf82);
        assert_eq!(bf16(f32::from_bits(0x7f80_0001)), 0x7fc0);
        assert_eq!(bf16(f32::MAX), 0x7f80);
    }
    #[test]
    fn rms_and_relu_boundaries() {
        assert_eq!(relu_reference(-1., 1., 0.), (0., 0.));
        assert_eq!(relu_reference(6., 2., 6.), (36., 24.));
        assert_eq!(relu_reference(7., 2., 6.), (36., 0.));
        assert_eq!(relu_reference(17., 1., 0.), (289., 34.));
        for zc in [0, 1] {
            let (y, dx, dw) = norm_reference(&[1., -1.], zc);
            let r = 1.00001f32.sqrt();
            assert!((y[0] - (1. + zc as f32) / r).abs() < 1e-6);
            assert!((dx[0] - 2. * (1. + zc as f32 - 1. / (r * r)) / r).abs() < 1e-6);
            assert!((dw[1] + 2. / r).abs() < 1e-6);
        }
    }
    #[test]
    fn qk_silu_l2_and_gates() {
        let mut x = Case::Head(false).inputs();
        x[1].fill(0.);
        let y = Case::Head(false).eval(&x);
        near(y[0][0], x[0][0] / rms(&x[0]));
        let q = Case::Head(true).eval(&x);
        near(dot(&q[0], &q[0]), 1.);
        x[0].fill(0.);
        assert_eq!(Case::Head(true).eval(&x)[0], vec![0.; 64]);
        let g = Case::Gates.eval(&[vec![0.; 64], vec![0.; 64], vec![0.]]);
        near(g[0][3], 0.5);
        near(g[1][0], 0.5);
        let y = Case::Gate.eval(&[vec![2.; 64], vec![0.]]);
        assert_eq!(y[0], vec![1.; 64]);
    }
    #[test]
    fn striped_segments_match_serial_links() {
        for m in SEGMENT_ROWS {
            let (keys, heads, links) = segment_fixture(m);
            let mut first = vec![-1; heads.len()];
            let mut next = vec![-1; links.len()];
            let stripes = m.div_ceil(1024).min(32);
            for j in 0..9 {
                for base in (0..m).step_by(256).rev() {
                    let end = (base + 256).min(m);
                    // Each bit corresponds to a candidate lane. The device
                    // builds equivalent masks with five ballots per wave.
                    let mut masks = vec![[0u32; 8]; stripes * 16];
                    let bucket = |id: i32| {
                        let h = (id as u32).wrapping_mul(2654435761) as usize;
                        (((h >> 16) * stripes) >> 16) * 16 + (h & 15)
                    };
                    for t in 0..end - base {
                        let id = keys[9 * (base + t) + j];
                        if id >= 0 {
                            masks[bucket(id)][t / 32] |= 1 << (t % 32);
                        }
                    }
                    let mut updates = vec![];
                    for t in 0..end - base {
                        let i = 9 * (base + t) + j;
                        let id = keys[i];
                        if id < 0 {
                            continue;
                        }
                        let mut head = true;
                        next[i] = first[id as usize];
                        'waves: for (w, mut mask) in masks[bucket(id)].into_iter().enumerate() {
                            while mask != 0 {
                                let other = w * 32 + mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                if keys[9 * (base + other) + j] != id {
                                    continue;
                                }
                                if other < t {
                                    head = false;
                                }
                                if other > t {
                                    next[i] = (base + other) as i32;
                                    break 'waves;
                                }
                            }
                        }
                        if head {
                            updates.push((id as usize, (base + t) as i32));
                        }
                    }
                    for (id, r) in updates {
                        first[id] = r;
                    }
                }
            }
            assert_eq!(first, heads, "heads M={m}");
            assert_eq!(next, links, "links M={m}");
        }
    }

    #[test]
    fn striped_read_wave_matches_block_sum() {
        fn butterfly(mut x: [f32; 32]) -> f32 {
            for step in [16, 8, 4, 2, 1] {
                for lane in 0..step {
                    x[lane] += x[lane + step];
                }
            }
            x[0]
        }
        for d in [4usize, 64, 256, 512, 768, 804, 1024] {
            let x: Vec<_> = sample(2 * d, 3)
                .into_iter()
                .map(|v| v as f32 * 0.013)
                .collect();
            let mut block = [0f32; 256];
            for (i, &v) in x.iter().enumerate() {
                let lane = (i / 4) % 256;
                block[lane] = v.mul_add(v, block[lane]);
            }
            let mut reference = [0f32; 32];
            for (j, chunk) in block.as_chunks::<32>().0.iter().enumerate() {
                reference[j] = butterfly(*chunk);
            }
            let mut row = [0f32; 32];
            for (lane, value) in row.iter_mut().enumerate() {
                for c in (4 * lane..2 * d).step_by(128) {
                    for &v in &x[c..c + 4] {
                        *value = v.mul_add(v, *value);
                    }
                }
            }
            assert!((butterfly(row) - butterfly(reference)).abs() < 1e-6);
        }
    }

    #[test]
    fn fused_mhc_norm_matches_split_vjp() {
        for ortho in [false, true] {
            let fused = Case::MhcNorm(ortho);
            let split = Case::Mhc(ortho);
            let x = fused.inputs();
            let raw = split.eval(&x);
            let y = fused.eval(&x);
            let g = sample(4, 7);
            let upstream = sample(8, 9);
            let r = 1. / rms(&raw[0]);
            let scaled: Vec<_> = g.iter().zip(&x[3]).map(|(a, w)| a * (1. + w)).collect();
            let q = dot(&scaled, &raw[0]) * r * r / 4.;
            let dh = scaled
                .iter()
                .zip(&raw[0])
                .map(|(a, v)| r * (a - q * v))
                .collect();
            let mut reference = split.gradients(&x[..3].to_vec(), &vec![dh, upstream.clone()]);
            reference.push(g.iter().zip(&raw[0]).map(|(a, v)| a * r * v).collect());
            let got = fused.gradients(&x, &vec![g, upstream]);
            for (a, b) in got.iter().flatten().zip(reference.iter().flatten()) {
                near(*a, *b);
            }
            for ((a, v), w) in y[0].iter().zip(&raw[0]).zip(&x[3]) {
                let b = v * r * (1. + w);
                near(*a, b);
                assert_eq!(bf16(*a as f32), bf16(b as f32));
            }
        }
    }

    #[test]
    fn mhc_priors_and_rotation() {
        for ortho in [false, true] {
            let case = Case::Mhc(ortho);
            let mut x = case.inputs();
            x[1].fill(0.);
            let y = case.eval(&x);
            near(y[0][0], (x[0][0] + x[0][4]) / 2.);
            let p = if ortho { 1. } else { sigmoid(3.) };
            near(
                y[1][0],
                p * x[0][0] + (1. - p) * x[0][4] + 2. * sigmoid(0.2) * x[2][0],
            );
            near(
                y[1][4],
                (1. - p) * x[0][0] + p * x[0][4] + 2. * sigmoid(-0.2) * x[2][0],
            );
        }
        let case = Case::Mhc(true);
        let mut x = case.inputs();
        x[2].fill(0.);
        let y = case.eval(&x);
        near(dot(&y[1], &y[1]), dot(&x[0], &x[0]));
    }
    #[test]
    fn canon_batch_and_document_resets() {
        let y = Case::Canon(3).eval(&[vec![1.; 24], vec![1.; 12]]);
        assert_eq!(
            y[0].iter().step_by(3).copied().collect::<Vec<_>>(),
            [1., 2., 3., 4., 1., 2., 1., 2.]
        );
    }
    #[test]
    fn split_half_rotation() {
        let x = Case::Rope.inputs();
        let y = Case::Rope.eval(&x);
        near(dot(&x[0], &x[0]), dot(&y[0], &y[0]));
        assert_eq!(x[0][16..32], y[0][16..32]);
        assert_eq!(x[0][48..], y[0][48..]);
        near(y[0][0], x[0][0] * 7f64.cos() - x[0][32] * 7f64.sin());
    }
    #[test]
    fn convex_value_and_depth_controls() {
        let mut x = Case::Value.inputs();
        x[2][0] = 0.;
        x[3].fill(0.);
        let y = Case::Value.eval(&x);
        near(
            y[0][0],
            x[0][0] * 0.5 + (x[1][0] + x[1][64] + x[1][128]) / 6.,
        );
        let mut x = Case::Route.inputs();
        x[1].fill(0.);
        x[3][0] = 0.;
        let y = Case::Route.eval(&x);
        near(y[0][0], x[0][0] - 0.5 * (0.6 * x[0][0] + 0.4 * x[0][4]));
        near(y[0][4] - y[0][0], x[0][4] - x[0][0]);
        let mut x = Case::Backout.inputs();
        x[2][0] = 1.;
        x[3] = vec![0., 1., 0.];
        let y = Case::Backout.eval(&x);
        near(y[0][1], x[0][1] - rms(&x[0][..4]) * x[1][9]);
        let x = Case::Cue.inputs();
        let y = Case::Cue.eval(&x);
        for i in 0..16 {
            near(y[0][i] - x[0][i], x[1][i % 4]);
        }
    }
    #[test]
    fn v3_ids_collisions_and_embedding_seed() {
        assert_eq!(
            hash_rows(3185, 16279, 32767, 1021, 509),
            [196, 1423, 2299, 4050, 37, 649, 1511, 1547]
        );
        let x = Case::Lookup.inputs();
        let y = Case::Lookup.eval(&x);
        assert_eq!(y[1][..16], y[1][24..40]);
        near(y[0][0], x[0][4] + 0.05 * x[0][6]);
        near(y[0][4], x[0][4] - 0.05 * x[0][6]);
        let g = Case::Lookup.gradients(&x, &vec![vec![1.; 40], vec![1.; 40]]);
        near(g[0][4], 6.);
        near(g[1].iter().sum(), 20.);
        near(g[2].iter().sum(), 20.);
    }
    #[test]
    fn v3_band_split_and_detached_scales() {
        let mut x = Case::Band.inputs();
        x[2].fill(0.);
        x[3].fill(0.);
        x[4].fill(0.);
        x[4][4] = 1.;
        let y = Case::Band.eval(&x);
        near(y[0][0], 2. * x[1][0] * sigmoid(2. * x[1][4]));
        near(y[0][5], x[1][5]);
        let x = Case::Write.inputs();
        let y = Case::Write.eval(&x);
        near(
            y[0][0],
            x[0][0] + 0.8 * sigmoid(x[2][0]) * rms(&x[0][..4]) * x[1][0],
        );
        let g = Case::Write.gradients(&x, &vec![vec![1.; 8]]);
        for v in &g[0] {
            near(*v, 1.);
        }
    }
    #[test]
    fn all_oracles_directional_derivatives() {
        for case in CASES {
            let x = case.inputs();
            let y = case.eval(&x);
            let dy: Values = y
                .iter()
                .enumerate()
                .map(|(i, v)| sample(v.len(), 11 + i))
                .collect();
            let grad = case.gradients(&x, &dy);
            let direction: Values = x
                .iter()
                .enumerate()
                .map(|(i, v)| sample(v.len(), 29 + i))
                .collect();
            let expected: f64 = grad.iter().zip(&direction).map(|(g, d)| dot(g, d)).sum();
            let perturb = |step: f64| {
                let point: Values = x
                    .iter()
                    .zip(&direction)
                    .map(|(a, b)| a.iter().zip(b).map(|(v, d)| v + step * d).collect())
                    .collect();
                case.loss(&point, &dy)
            };
            let actual = (perturb(2e-6) - perturb(-2e-6)) / 4e-6;
            assert!(
                (actual - expected).abs() < 2e-7,
                "{case:?}: {actual} versus {expected}"
            );
        }
    }
}
