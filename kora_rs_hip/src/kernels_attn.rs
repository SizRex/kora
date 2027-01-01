//! Native BSHD attention for RDNA3 and CUDA SM80+. Compile once before stream capture.
//! All training launches borrow device storage. Keep the module and every
//! allocation alive through the last replay. Only the verifier allocates.
//! Flash uses the input dtype for O and dO, FP32 for all other outputs.
//! KDA defaults to FP32. Opt-in CUDA kernels round MMA inputs to TF32.
//! Document IDs are contiguous i32 per batch row.

use crate::hip::{HipBuffer, HipFunction, HipModule, HipRuntime, HipStream};
use crate::hiprtc::HiprtcCompiler;
use std::{ffi::c_void, path::Path, sync::Arc};

const HIP: &str = r#"
#define KERNEL extern "C" __global__
#define DEV __device__ __forceinline__
using U16 = unsigned short;
using I64 = long long;
#ifndef __CUDACC__
using A16 = short __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
#endif
DEV float fp(U16 x) { return __uint_as_float(unsigned(x) << 16); }
DEV float fp(float x) { return x; }
DEV U16 bf(float x) {
    unsigned a = __float_as_uint(x);
    return (a & 0x7fffffffu) > 0x7f800000u ? 0x7fc0u :
        (a + 0x7fffu + ((a >> 16) & 1u)) >> 16;
}
DEV float wave(float x) {
    #pragma unroll
    for (int d=16; d; d>>=1) x += __shfl_xor(x,d,32);
    return x;
}
DEV float weight(float x) { return __builtin_amdgcn_exp2f(x*1.4426950408889634f); }
DEV int smaller(int a,int b) { return a<b?a:b; }
struct Shape { int B,T,H,G; };
struct Flash {
    const void *q,*k,*v;
    const int *doc;
    void *out;
    float *lse;
};
struct Back {
    const void *go;
    float *delta,*dq,*dk,*dv;
};
DEV I64 row(int t,int h,int H) { return (I64(t)*H+h)*64; }
template<class T> DEV void prepare(Shape s,Flash x,Back y) {
    int lane=threadIdx.x%32, i=blockIdx.x*4+threadIdx.x/32;
    if (i>=s.T) return;
    int b=blockIdx.z,h=blockIdx.y;
    I64 a=row(b*s.T+i,h,s.H)+lane;
    const T *o=(const T*)x.out,*go=(const T*)y.go;
    float z=wave(fp(o[a])*fp(go[a])+fp(o[a+32])*fp(go[a+32]));
    if (!lane) y.delta[(b*s.H+h)*s.T+i]=z;
}
KERNEL void flash_gqa_bshd_bwd_prep(Shape s,Flash x,Back y,int bf16) {
    if (bf16) prepare<U16>(s,x,y); else prepare<float>(s,x,y);
}

enum Mode { Fwd, Dq, Dkv };
// Each wave owns a query or a KV row, including the complete GQA reduction.
template<Mode M> DEV void exact(Shape s,Flash x,Back y,int add) {
    int b=blockIdx.z,base=b*s.T,h=blockIdx.y,lane=threadIdx.x%32;
    int pos=blockIdx.x*4+threadIdx.x/32;
    if (pos>=s.T) return;
    int group=s.H/s.G,g=M==Dkv?h:h/group;
    int first=M==Dkv?g*group:h,last=M==Dkv?first+group:first+1;
    const float *q=(const float*)x.q,*k=(const float*)x.k,*v=(const float*)x.v;
    const float *go=(const float*)y.go;
    float a=0,bv=0,c=0,d=0,m=0,z=0;
    for (int head=first;head<last;++head) {
        // Scan away from the diagonal. IDs are monotone within a batch.
        int stop=M==Dkv?s.T:-1;
        for (int t=pos;t!=stop;t+=M==Dkv?1:-1) {
            if (x.doc[base+t]!=x.doc[base+pos]) break;
            int i=M==Dkv?t:pos,j=M==Dkv?pos:t;
            I64 u=row(base+i,head,s.H)+lane,r=row(base+j,g,s.G)+lane;
            float score=0.125f*wave(q[u]*k[r]+q[u+32]*k[r+32]);
            if constexpr(M==Fwd) {
                float next=z==0?score:fmaxf(m,score);
                float carry=z==0?0:weight(m-next),p=weight(score-next);
                a=a*carry+p*v[r]; bv=bv*carry+p*v[r+32];
                z=z*carry+p; m=next;
            } else {
                int l=(b*s.H+head)*s.T+i;
                float p=weight(score-x.lse[l]);
                float dp=wave(go[u]*v[r]+go[u+32]*v[r+32]);
                float ds=0.125f*p*(dp-y.delta[l]);
                if constexpr(M==Dq) {
                    a+=ds*k[r]; bv+=ds*k[r+32];
                } else {
                    a+=ds*q[u]; bv+=ds*q[u+32];
                    c+=p*go[u]; d+=p*go[u+32];
                }
            }
        }
    }
    I64 idx=row(base+pos,h,M==Dkv?s.G:s.H)+lane;
    if constexpr(M==Fwd) {
        ((float*)x.out)[idx]=a/z; ((float*)x.out)[idx+32]=bv/z;
        if(!lane) x.lse[(b*s.H+h)*s.T+pos]=m+logf(z);
    } else if constexpr(M==Dq) {
        y.dq[idx]=a; y.dq[idx+32]=bv;
    } else {
        y.dk[idx]=a+(add?y.dk[idx]:0); y.dk[idx+32]=bv+(add?y.dk[idx+32]:0);
        y.dv[idx]=c+(add?y.dv[idx]:0); y.dv[idx+32]=d+(add?y.dv[idx+32]:0);
    }
}
KERNEL void flash_gqa_bshd_fwd_f32(Shape s,Flash x) { exact<Fwd>(s,x,Back{},0); }
KERNEL void flash_gqa_bshd_bwd_dq_f32(Shape s,Flash x,Back y) { exact<Dq>(s,x,y,0); }
KERNEL void flash_gqa_bshd_bwd_dkdv_f32(Shape s,Flash x,Back y,int add) { exact<Dkv>(s,x,y,add); }

#ifndef __CUDACC__
// Wave32 WMMA: the two half-waves replicate A row and B column lane%16.
// Component i of C is (2*i + lane/16, lane%16). Each half-wave therefore
// reduces 16 columns of the same eight rows. LDS converts C back to A.
DEV Acc mma(A16 a,A16 b,Acc c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,c);
}
DEV A16 load16(const U16 *p) {
    A16 a;
    __builtin_memcpy(&a,p,sizeof(a));
    return a;
}
#endif
// The public buffers need only scalar alignment. Copy a full vector
// without imposing a stricter alignment or aliasing contract on callers.
template<class Vec,class T> DEV void stage(T *dst,const T *src) {
#ifdef __CUDACC__
    static_assert(sizeof(Vec)==16 && alignof(Vec)==16,"Expected a 128-bit CUDA vector");
    if(((reinterpret_cast<unsigned long long>(dst) | reinterpret_cast<unsigned long long>(src))
        & (alignof(Vec)-1))==0) {
        *reinterpret_cast<Vec *>(dst)=*reinterpret_cast<const Vec *>(src);
    } else {
        #pragma unroll
        for(int i=0;i<int(sizeof(Vec)/sizeof(T));++i) dst[i]=src[i];
    }
#else
    Vec v;
    __builtin_memcpy(&v,src,sizeof(v));
    __builtin_memcpy(dst,&v,sizeof(v));
#endif
}
#ifdef __CUDACC__
// One warp owns 16 rows. Within each four-lane group, lane t owns
// columns 2*t and 2*t+1 in both rows g and g+8 of each 16x8 result.
struct FragA { unsigned a0,a1,a2,a3; };
struct FragB { unsigned b0,b1; };
struct FragC { float d[4]; };
DEV unsigned pair16(U16 lo,U16 hi) { return unsigned(lo)|(unsigned(hi)<<16); }
DEV unsigned pair16(const U16 *p) { return pair16(p[0],p[1]); }
DEV FragA left(const U16 *a,const U16 *b) {
    return {pair16(a),pair16(b),pair16(a+8),pair16(b+8)};
}
DEV void mma(FragC &c,FragA a,FragB b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c.d[0]), "+f"(c.d[1]), "+f"(c.d[2]), "+f"(c.d[3])
                 : "r"(a.a0), "r"(a.a1), "r"(a.a2), "r"(a.a3),
                   "r"(b.b0), "r"(b.b1));
}
template<Mode M> struct alignas(16) FlashTile {
    U16 key[32][72],val[32][72];
    int doc[32];
    float lse[M==Dkv?32:1],delta[M==Dkv?32:1];
    unsigned bad[2][4];
};
static_assert(sizeof(FlashTile<Dkv>)<=12*1024,"Flash shared memory");
DEV FragB column(const U16 panel[][72],int d,int k,unsigned mask) {
    // Drop unrelated rows before the multiply, even for Inf/NaN payloads.
    return {pair16((mask>>k)&1?panel[k][d]:0,(mask>>(k+1))&1?panel[k+1][d]:0),
            pair16((mask>>(k+8))&1?panel[k+8][d]:0,(mask>>(k+9))&1?panel[k+9][d]:0)};
}
template<bool Mixed> DEV void product(FragC (&acc)[8],const U16 (&a)[2][4],const U16 panel[][72],
                 int g,int k,unsigned mask,const int (&ids)[2],int doc) {
    FragA w={pair16(a[0]),pair16(a[1]),pair16(a[0]+2),pair16(a[1]+2)};
    #pragma unroll
    for(int f=0;f<8;++f) {
        FragB b=column(panel,f*8+g,k,mask);
        if constexpr(Mixed) {
            FragC tmp={};
            mma(tmp,w,b);
            #pragma unroll
            for(int j=0;j<4;++j)
                if(ids[j/2]==doc) acc[f].d[j]+=tmp.d[j];
        } else mma(acc[f],w,b);
    }
}
// A mixed owner tile may need a different mask for every row. Broadcast
// each weight within its four lanes and skip illegal terms altogether.
template<Mode M> DEV void masked_product(FragC (&acc)[8],const U16 (&a)[2][4],
        const U16 panel[][72],const int *docs,int pos,const int (&ids)[2],int tile,int len,int k) {
    #pragma unroll 1
    for(int j=0;j<16;++j) {
        #pragma unroll
        for(int r=0;r<2;++r) {
            // Select packed registers, avoiding a dynamically indexed local array.
            unsigned packed=j>=8?pair16(a[r]+2):pair16(a[r]);
            unsigned pair=__shfl_sync(0xffffffffu,packed,(j/2)%4,4);
            int i=pos+r*8,u=tile+j;
            if(i>=len || u>=len || (M==Dkv?i>u:i<u) || ids[r]!=docs[j]) continue;
            float w=fp(U16(pair>>(16*(j&1))));
            #pragma unroll
            for(int f=0;f<8;++f) {
                #pragma unroll
                for(int c=0;c<2;++c) acc[f].d[2*r+c]+=w*fp(panel[j][8*f+k+c]);
            }
        }
    }
}
template<Mode M> DEV void tiled(Shape s,Flash x,Back y,int add,FlashTile<M> &sm) {
    int tid=threadIdx.x,lane=tid%32,g=lane/4,k=2*(lane%4);
    int b=blockIdx.z,base=b*s.T,head=blockIdx.y,lo=blockIdx.x*64;
    int own=lo+16*(tid/32),hi=smaller(lo+63,s.T-1),pos=own+g;
    int group=s.H/s.G,kv=M==Dkv?head:head/group;
    int first=M==Dkv?head*group:head,last=M==Dkv?first+group:first+1;
    const int *doc=x.doc+base;
    const U16 *lhs=(const U16*)(M==Dkv?x.k:x.q);
    const U16 *lhs2=(const U16*)(M==Dkv?x.v:y.go);
    const U16 *rhs=(const U16*)(M==Dkv?x.q:x.k);
    const U16 *rhs2=(const U16*)(M==Dkv?y.go:x.v);
    int begin_doc=doc[smaller(own,hi)],end_doc=doc[smaller(own+15,hi)];
    int ids[2]={doc[smaller(pos,hi)],doc[smaller(pos+8,hi)]};
    I64 a=row(base+smaller(pos,hi),head,M==Dkv?s.G:s.H)+k;
    I64 a8=row(base+smaller(pos+8,hi),head,M==Dkv?s.G:s.H)+k;
    FragA l[4],l2[4];
    #pragma unroll
    for(int f=0;f<4;++f) {
        l[f]=left(lhs+a+16*f,lhs+a8+16*f);
        if constexpr(M!=Fwd) l2[f]=left(lhs2+a+16*f,lhs2+a8+16*f);
    }
    FragC acc[8]={},dv[8]={};
    float mx[2]={},den[2]={},lse[2]={},delta[2]={};
    if constexpr(M==Dq) {
        #pragma unroll
        for(int r=0;r<2;++r) {
            int idx=(b*s.H+head)*s.T+smaller(pos+r*8,hi);
            lse[r]=x.lse[idx]; delta[r]=y.delta[idx];
        }
    }
    for(int h=first;h<last;++h) {
        int limit=M==Dkv?s.T-1:hi;
        for(int base_tile=M==Dkv?lo:0;base_tile<=limit;base_tile+=32) {
            int end=smaller(base_tile+31,limit);
            if(doc[end]<doc[lo]) continue;
            if(doc[base_tile]>doc[hi]) break;
            if(tid<32) {
                int u=smaller(base_tile+tid,end);
                sm.doc[tid]=doc[u];
                if constexpr(M==Dkv) {
                    int idx=(b*s.H+h)*s.T+u;
                    sm.lse[tid]=x.lse[idx]; sm.delta[tid]=y.delta[idx];
                }
            }
            #pragma unroll
            for(int r=0;r<2;++r) {
                int start=base_tile+r*16;
                if(start>limit) break;
                int n=tid/8+r*16,d=(tid%8)*8;
                I64 src=row(base+smaller(base_tile+n,end),M==Dkv?h:kv,M==Dkv?s.H:s.G)+d;
                stage<uint4>(sm.key[n]+d,rhs+src);
                stage<uint4>(sm.val[n]+d,rhs2+src);
                // Only diagonal panels can have masked future values in the same document.
                // Publish one vote per warp and half with the panel's existing barrier.
                if(start>=lo && start<=hi) {
                    bool bad=false;
                    #pragma unroll
                    for(int j=0;j<8;++j)
                        bad|=(sm.key[n][d+j]&0x7f80)==0x7f80 || (sm.val[n][d+j]&0x7f80)==0x7f80;
                    unsigned bits=__ballot(bad);
                    if(!lane) sm.bad[r][tid/32]=bits;
                }
            }
            __syncthreads();
            // Keep the MMA body single and carry the online softmax across both halves.
            #pragma unroll 1
            for(int sub=0;sub<2;++sub) {
                int off=sub*16,tile=base_tile+off;
                if(tile>limit) break;
                const int *docs=sm.doc+off;
                // All predicates controlling warp collectives are uniform within the warp.
                if(own>=s.T || (M==Dkv?tile<own:tile>own) ||
                   docs[15]<begin_doc || docs[0]>end_doc) continue;
                const auto *key=sm.key+off,*val=sm.val+off;
                FragC score[2]={},dp[2]={};
                #pragma unroll
                for(int j=0;j<2;++j) {
                    #pragma unroll
                    for(int f=0;f<4;++f) {
                        const U16 *p=key[j*8+g]+16*f+k;
                        mma(score[j],l[f],{pair16(p),pair16(p+8)});
                        if constexpr(M!=Fwd) {
                            p=val[j*8+g]+16*f+k;
                            mma(dp[j],l2[f],{pair16(p),pair16(p+8)});
                        }
                    }
                }
                U16 w[2][4],prob[2][4];
                #pragma unroll
                for(int r=0;r<2;++r) {
                    int i=pos+r*8;
                    bool live[4];
                    float z[4],top=-__uint_as_float(0x7f800000u);
                    #pragma unroll
                    for(int j=0;j<4;++j) {
                        int c=8*(j/2)+k+j%2,u=tile+c;
                        live[j]=i<s.T && u<s.T && (M==Dkv?i<=u:i>=u) && ids[r]==docs[c];
                        z[j]=0.125f*score[j/2].d[2*r+j%2];
                        if(live[j]) top=fmaxf(top,z[j]);
                    }
                    if constexpr(M==Fwd) {
                        top=fmaxf(top,__shfl_xor(top,2,4));
                        top=fmaxf(top,__shfl_xor(top,1,4));
                        float next=den[r]?fmaxf(mx[r],top):(top==-__uint_as_float(0x7f800000u)?0.f:top);
                        float carry=den[r]?weight(mx[r]-next):0.f,sum=0.f;
                        #pragma unroll
                        for(int j=0;j<4;++j) {
                            float p=live[j]?weight(z[j]-next):0.f;
                            w[r][j]=bf(p); sum+=p;
                        }
                        sum+=__shfl_xor(sum,2,4);
                        sum+=__shfl_xor(sum,1,4);
                        den[r]=den[r]*carry+sum; mx[r]=next;
                        #pragma unroll
                        for(int f=0;f<8;++f) {
                            acc[f].d[2*r]*=carry; acc[f].d[2*r+1]*=carry;
                        }
                    } else {
                        #pragma unroll
                        for(int j=0;j<4;++j) {
                            int c=8*(j/2)+k+j%2;
                            float norm=M==Dkv?sm.lse[off+c]:lse[r],bias=M==Dkv?sm.delta[off+c]:delta[r];
                            float p=live[j]?weight(z[j]-norm):0.f;
                            w[r][j]=live[j]?bf(0.125f*p*(dp[j/2].d[2*r+j%2]-bias)):0;
                            if constexpr(M==Dkv) prob[r][j]=bf(p);
                        }
                    }
                }
                bool mixed=begin_doc!=end_doc;
                bool nonfinite=tile==own && (sm.bad[sub][0]|sm.bad[sub][1]|
                                              sm.bad[sub][2]|sm.bad[sub][3]);
                bool scalar=(mixed && docs[0]!=docs[15]) || nonfinite;
                if(scalar) {
                    masked_product<M>(acc,w,M==Fwd?val:key,docs,pos,ids,tile,s.T,k);
                    if constexpr(M==Dkv) masked_product<M>(dv,prob,val,docs,pos,ids,tile,s.T,k);
                } else if(mixed) {
                    unsigned mask=__ballot(lane<16 && tile+lane<s.T);
                    product<true>(acc,w,M==Fwd?val:key,g,k,mask,ids,docs[0]);
                    if constexpr(M==Dkv) product<true>(dv,prob,val,g,k,mask,ids,docs[0]);
                } else {
                    unsigned mask=__ballot(lane<16 && tile+lane<s.T && docs[lane]==begin_doc);
                    product<false>(acc,w,M==Fwd?val:key,g,k,mask,ids,begin_doc);
                    if constexpr(M==Dkv) product<false>(dv,prob,val,g,k,mask,ids,begin_doc);
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for(int r=0;r<2;++r) {
        int i=pos+r*8;
        if(i>=s.T) continue;
        I64 dest=row(base+i,head,M==Dkv?s.G:s.H)+k;
        if constexpr(M==Fwd) if(!k) x.lse[(b*s.H+head)*s.T+i]=mx[r]+logf(den[r]);
        #pragma unroll
        for(int f=0;f<8;++f) {
            #pragma unroll
            for(int c=0;c<2;++c) {
                I64 idx=dest+8*f+c;
                float z=acc[f].d[2*r+c];
                if constexpr(M==Fwd) ((U16*)x.out)[idx]=bf(z/den[r]);
                else if constexpr(M==Dq) y.dq[idx]=z;
                else {
                    y.dk[idx]=z+(add?y.dk[idx]:0.f);
                    y.dv[idx]=dv[f].d[2*r+c]+(add?y.dv[idx]:0.f);
                }
            }
        }
    }
}
#else
template<Mode M> struct alignas(16) FlashTile {
    // Shift consecutive rows by four LDS banks while keeping vector alignment.
    U16 key[32][72],val[32][72],weights[M==Dkv?2:1][64][32];
    int doc[32];
};
static_assert(sizeof(FlashTile<Dq>)==13440 && sizeof(FlashTile<Dkv>)==17536,"Flash LDS");
template<bool Mixed> DEV void product(A16 a,const U16 panel[][72],int col,
        unsigned valid,unsigned rows,Acc (&acc)[4]) {
    #pragma unroll
    for(int f=0;f<4;++f) {
        A16 b;
        #pragma unroll
        for(int i=0;i<16;++i)
            b[i]=panel[i][f*16+col] & -int((valid>>i)&1);
        if constexpr(Mixed) {
            Acc tmp=mma(a,b,Acc{});
            #pragma unroll
            for(int r=0;r<8;++r) if((rows>>(2*r))&1) acc[f][r]+=tmp[r];
        } else {
            acc[f]=mma(a,b,acc[f]);
        }
    }
}
template<Mode M,bool Mixed> DEV void accumulate(FlashTile<M> &sm,int owner,int col,
        int off,unsigned valid,unsigned rows,Acc (&acc)[4],Acc (&dv)[4]) {
    product<Mixed>(load16(sm.weights[0][owner]+off),(M==Fwd?sm.val:sm.key)+off,
                   col,valid,rows,acc);
    if constexpr(M==Dkv)
        product<Mixed>(load16(sm.weights[1][owner]+off),sm.val+off,col,valid,rows,dv);
}
template<Mode M> DEV void tiled(Shape s,Flash x,Back y,int add,FlashTile<M> &sm) {
    int tid=threadIdx.x,w=tid/32,col=tid%16,odd=(tid/16)&1;
    int b=blockIdx.z,head=blockIdx.y,base=b*s.T,lo=blockIdx.x*64;
    int hi=smaller(lo+63,s.T-1),own=lo+w*16;
    int group=s.H/s.G,g=M==Dkv?head:head/group;
    int first=M==Dkv?head*group:head,last=M==Dkv?first+group:first+1;
    const int *doc=x.doc+base;
    const U16 *q=(const U16*)x.q,*k=(const U16*)x.k,*v=(const U16*)x.v;
    const U16 *go=(const U16*)y.go;

    Acc acc[4]={},dv[4]={},mx={},den={};
    I64 orig=row(base+smaller(own+col,s.T-1),head,M==Dkv?s.G:s.H);
    int doc_lo=doc[lo],doc_hi=doc[hi];
    int d_own=doc[smaller(own,hi)],d_end=doc[smaller(own+15,hi)];
    bool uniform=own<s.T && d_own==d_end;
    int d_col=doc[smaller(own+col,hi)];
    A16 left1[4],left2[4];
    #pragma unroll
    for(int f=0;f<4;++f) {
        left1[f]=load16((M==Dkv?k:q)+orig+16*f);
        if constexpr(M!=Fwd) left2[f]=load16((M==Dkv?v:go)+orig+16*f);
    }
    Acc lse={},delta={};
    if constexpr(M==Dq) {
        #pragma unroll
        for(int r=0;r<8;++r) {
            int l=(b*s.H+head)*s.T+smaller(own+2*r+odd,hi);
            lse[r]=x.lse[l]; delta[r]=y.delta[l];
        }
    }
    // A wave stages four rows per half. Publish one flag per wave and
    // half, avoiding a block-wide atomic reduction on the diagonal.
    __shared__ unsigned bad[2][4];
    __shared__ float s_lse[M==Dkv?32:1],s_delta[M==Dkv?32:1];
    for(int h=first;h<last;++h) {
        for(int tile=M==Dkv?lo:0;tile<=(M==Dkv?s.T-1:hi);tile+=32) {
            int end=smaller(tile+31,s.T-1);
            if(doc[end]<doc_lo) continue;
            if(doc[tile]>doc_hi) break;
            // Entire block participates, even the inactive waves of a tail.
            if(tid<32) {
                int pos=smaller(tile+tid,end);
                sm.doc[tid]=doc[pos];
                if constexpr(M==Dkv) {
                    int l=(b*s.H+h)*s.T+pos;
                    s_lse[tid]=x.lse[l]; s_delta[tid]=y.delta[l];
                }
            }
            #pragma unroll
            for(int n=tid;n<256;n+=128) {
                int pos=smaller(tile+n/8,end),f=(n%8)*8;
                I64 src=row(base+pos,M==Dkv?h:g,M==Dkv?s.H:s.G)+f;
                stage<uint4>(sm.key[n/8]+f,(M==Dkv?q:k)+src);
                stage<uint4>(sm.val[n/8]+f,(M==Dkv?go:v)+src);
                if(tile>=lo && tile<=hi) {
                    bool poison=false;
                    #pragma unroll
                    for(int j=0;j<8;++j)
                        poison|=(sm.key[n/8][f+j]&0x7f80)==0x7f80 ||
                                (sm.val[n/8][f+j]&0x7f80)==0x7f80;
                    unsigned bits=__ballot(poison);
                    if(!(tid%32)) bad[n/128][w]=bits;
                }
            }
            __syncthreads();
            bool active=own<s.T && (M==Dkv?end>=own:tile<=own+15)
                        && sm.doc[31]>=d_own && sm.doc[0]<=d_end;
            if(active) {
                // dK/dV carries two accumulator banks. Retire one half of
                // the score tile at a time to keep both left operands live.
                constexpr int width=M==Dkv?1:2;
                #pragma unroll 1
                for(int start=0;start<2;start+=width) {
                    Acc score[width]={},dp[width]={};
                    #pragma unroll
                    for(int j=0;j<width;++j) {
                        #pragma unroll
                        for(int f=0;f<4;++f) {
                            score[j]=mma(left1[f],load16(sm.key[(start+j)*16+col]+f*16),score[j]);
                            if constexpr(M!=Fwd)
                                dp[j]=mma(left2[f],load16(sm.val[(start+j)*16+col]+f*16),dp[j]);
                        }
                    }
                    int docs[2]={sm.doc[col],sm.doc[16+col]};
                    #pragma unroll
                    for(int r=0;r<8;++r) {
                        int a=2*r+odd,t=own+a,idx=w*16+a;
                        int d_t=__shfl(d_col,a,32);
                        float scores[2];
                        bool live[2];
                        #pragma unroll
                        for(int j=0;j<width;++j) {
                            int u=tile+(start+j)*16+col;
                            live[j]=t<s.T && u<s.T && (M==Dkv?t<=u:u<=t) && d_t==docs[start+j];
                            scores[j]=live[j]?0.125f*score[j][r]:-__builtin_inff();
                        }
                        if constexpr(M==Fwd) {
                            float top=fmaxf(scores[0],scores[1]);
                            #pragma unroll
                            for(int step=8;step;step>>=1) top=fmaxf(top,__shfl_xor(top,step,32));
                            // Empty rows stay at zero until their first legal key.
                            float next=den[r]?fmaxf(mx[r],top):(top==-__builtin_inff()?0.f:top);
                            float carry=den[r]?weight(mx[r]-next):0.f,sum=0.f;
                            #pragma unroll
                            for(int j=0;j<width;++j) {
                                float p=live[j]?weight(scores[j]-next):0.f;
                                sm.weights[0][idx][(start+j)*16+col]=bf(p); sum+=p;
                            }
                            #pragma unroll
                            for(int step=8;step;step>>=1) sum+=__shfl_xor(sum,step,32);
                            den[r]=den[r]*carry+sum; mx[r]=next;
                            #pragma unroll
                            for(int f=0;f<4;++f) acc[f][r]*=carry;
                        } else {
                            #pragma unroll
                            for(int j=0;j<width;++j) {
                                int u=(start+j)*16+col;
                                float norm=M==Dkv?s_lse[u]:lse[r],z=M==Dkv?s_delta[u]:delta[r];
                                float p=live[j]?weight(scores[j]-norm):0.f;
                                float ds=live[j]?0.125f*p*(dp[j][r]-z):0.f;
                                sm.weights[0][idx][u]=bf(ds);
                                if constexpr(M==Dkv) sm.weights[1][idx][u]=bf(p);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if(active) {
                #pragma unroll 1
                for(int j=0;j<2;++j) {
                    int off=j*16;
                    if(tile+off>end || (M==Dkv?tile+off<own:tile+off>own)) continue;
                    bool diagonal_bad=tile+off==own &&
                        (bad[j][0]|bad[j][1]|bad[j][2]|bad[j][3]);
                    int d_tile=sm.doc[off],d_last=sm.doc[smaller(off+15,end-tile)];
                    if(d_last<d_own || d_tile>d_end) continue;
                    bool tile_uniform=d_tile==d_last;
                    if(uniform && !diagonal_bad) {
                        unsigned valid=__ballot(tile+off+col<s.T && sm.doc[off+col]==d_own);
                        accumulate<M,false>(sm,w*16+col,col,off,valid,0,acc,dv);
                    } else if(tile_uniform && !diagonal_bad) {
                        // Each half-wave contributes alternating rows. Only
                        // matching rows accept this single-document product.
                        unsigned valid=__ballot(tile+off+col<s.T);
                        unsigned rows=unsigned(__ballot(own+col<s.T && d_col==d_tile))>>odd;
                        accumulate<M,true>(sm,w*16+col,col,off,valid,rows,acc,dv);
                    } else {
                        // Mixed/mixed or nonfinite diagonal. Exclude masked
                        // pairs before the MAC, even within a document.
                        #pragma unroll 1
                        for(int i=0;i<16 && tile+off+i<s.T;++i) {
                            int src=tile+off+i,dst=own+col;
                            unsigned rows=unsigned(__ballot(dst<s.T && (M==Dkv?dst<=src:dst>=src)
                                              && d_col==sm.doc[off+i]))>>odd;
                            #pragma unroll
                            for(int r=0;r<8;++r) {
                                int a=2*r+odd,row_idx=w*16+a;
                                if(!((rows>>(2*r))&1)) continue;
                                float av = fp(sm.weights[0][row_idx][off+i]);
                                float pv = 0.f;
                                if constexpr(M==Dkv) pv = fp(sm.weights[1][row_idx][off+i]);
                                #pragma unroll
                                for(int f=0;f<4;++f) {
                                    acc[f][r] += av * fp((M==Fwd?sm.val:sm.key)[off+i][f*16+col]);
                                    if constexpr(M==Dkv) dv[f][r] += pv * fp(sm.val[off+i][f*16+col]);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for(int r=0;r<8;++r) {
        int t=own+2*r+odd;
        if(t>=s.T) continue;
        I64 dest=row(base+t,head,M==Dkv?s.G:s.H)+col;
        if constexpr(M==Fwd) {
            if(!col) x.lse[(b*s.H+head)*s.T+t]=mx[r]+logf(den[r]);
        }
        #pragma unroll
        for(int f=0;f<4;++f) {
            I64 i=dest+16*f;
            if constexpr(M==Fwd) ((U16*)x.out)[i]=bf(acc[f][r]/den[r]);
            else if constexpr(M==Dq) y.dq[i]=acc[f][r];
            else {
                y.dk[i]=acc[f][r]+(add?y.dk[i]:0.f);
                y.dv[i]=dv[f][r]+(add?y.dv[i]:0.f);
            }
        }
    }
}
#endif
KERNEL __launch_bounds__(128) void flash_gqa_bshd_fwd_bf16(Shape s,Flash x) {
    __shared__ FlashTile<Fwd> sm;
    tiled<Fwd>(s,x,Back{},0,sm);
}
KERNEL __launch_bounds__(128) void flash_gqa_bshd_bwd_dq(Shape s,Flash x,Back y) {
    __shared__ FlashTile<Dq> sm;
    tiled<Dq>(s,x,y,0,sm);
}
KERNEL __launch_bounds__(128) void flash_gqa_bshd_bwd_dkdv(Shape s,Flash x,Back y,int add) {
    __shared__ FlashTile<Dkv> sm;
    tiled<Dkv>(s,x,y,add,sm);
}


// Per (batch, group, chunk) followed by H/G packed read triangles.
// W and U0 become Y and Z0 in backward. Sin and Fs are [key,value].
struct KdaTile {
    float p[2048],r[2048],sin[4096],u[2048],l[496];
    float w[2048],u0[2048],fs[4096],z[2048];
};
static_assert(sizeof(KdaTile)==20976*4,"KDA workspace ABI");
struct Kda {
    const float *q,*k,*v,*alpha,*beta;
    const int *doc;
    float *out;
};
struct Grad {
    const float *go;
    float *dq,*dk,*dv,*da,*db;
};
struct Chunk {
    int t,n,doc_base,base,m,G,H;
    KdaTile *a;
    float *read;
    DEV Chunk(Shape s,float *buf,int c) {
        t=c*32; n=smaller(32,s.T-t); G=s.G; H=s.H; m=H/G;
        doc_base=blockIdx.z*s.T+t;
        base=doc_base*G+blockIdx.y;
        I64 job=(I64(blockIdx.z)*G+blockIdx.y)*((s.T+31)/32)+c;
        a=(KdaTile*)(buf+job*(20976+I64(m)*528));
        read=(float*)(a+1);
    }
    DEV int kv(int i) const { return base+i*G; }
    DEV int qh(int i,int h) const { return kv(i)*m+h; }
    DEV bool bos(Kda x,int i) const {
        int j=doc_base+i;
        return t+i==0 || x.doc[j]!=x.doc[j-1];
    }
    DEV float &L(int i,int j) const { return a->l[i*(i-1)/2+j]; }
    DEV float &A(int h,int i,int j) const {
        return read[I64(h)*528+i*(i+1)/2+j];
    }
};

// A bit records an adjacent ID change, even if a later document reuses
// the same ID. Every participating wave computes the same mask.
struct Segments {
    unsigned starts;
    DEV Segments(Chunk c,Kda x) {
        int i=threadIdx.x%32;
        starts=__ballot(i<c.n && c.bos(x,i));
    }
    DEV bool no_internal_bos() const { return !(starts&~1u); }
    DEV int first(int i) const {
        return 31-__clz((starts|1u)&(0xffffffffu>>(31-i)));
    }
    // Only [0,prefix) receives the incoming state. Only [suffix,n)
    // contributes to the outgoing state.
    DEV int prefix(int n) const { return starts?__ffs(starts)-1:n; }
    DEV int suffix() const { return 31-__clz(starts|1u); }
};

// Only the prefix can use Sin or produce the preceding dS. Only the
// suffix can produce the next S or use Fs. Walking backward, the next
// chunk's bit zero is already known, including at the end of a sequence.
struct ScanBounds {
    bool reset,carry;
    int prefix,suffix;
    DEV ScanBounds(Chunk c,Kda x,bool rev,bool &next_bos) {
        Segments seg(c,x);
        reset=rev?next_bos:bool(seg.starts&1u);
        next_bos=seg.starts&1u;
        carry=!seg.starts && !reset;
        prefix=seg.prefix(c.n);
        suffix=rev && reset?c.n:seg.suffix();
    }
};

#ifdef __CUDACC__
DEV float kda_sum(float x) { return wave(x); }
#else
// Same XOR reduction tree as wave(). After exchanging lanes 16 and 8,
// the two half-rows agree, so rotating by four also pairs lane ^ 4.
// DPP keeps these reductions off the LDS permute path on gfx1100.
template<int Ctrl> DEV float move_lane(float x) {
    return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x),Ctrl,15,15,false));
}
DEV float kda_sum(float x) {
    x+=__uint_as_float(__builtin_amdgcn_permlanex16(0,__float_as_uint(x),
                                                   0x76543210,0xfedcba98,false,false));
    x+=move_lane<0x128>(x);
    x+=move_lane<0x124>(x);
    x+=move_lane<0x4e>(x);
    x+=move_lane<0xb1>(x);
    return x;
}
#endif

// One wave per source j. The directional product multiplies K_j on
// (j,i] inside the dot. Raw products are safe even for an exact zero.
// An adjacent ID change kills the whole interval, including repeated IDs.
KERNEL void kda_pairs(Shape s,Kda x,float *buf) {
    int part=blockIdx.x%4;
    Chunk c(s,buf,blockIdx.x/4);
    int j=8*part+threadIdx.x/32,l=threadIdx.x%32;
    if(j>=c.n) return;
    I64 src=I64(c.kv(j))*64+l;
    float k0=x.k[src],k1=x.k[src+32],p0=1,p1=1,r0=1,r1=1;
    Segments seg(c,x);
    bool incoming=!(seg.starts&1u);
    // Stop at the next adjacent ID change, even for repeated IDs.
    unsigned later=seg.starts&(~1u<<j);
    int end=later?__ffs(later)-1:c.n;
    for(int i=j;i<end;++i) {
        I64 u=I64(c.kv(i))*64+l;
        float a0=x.alpha[u],a1=x.alpha[u+32];
        if(!j) {
            p0=incoming?p0*a0:0.f; p1=incoming?p1*a1:0.f;
            c.a->p[i*64+l]=p0; c.a->p[i*64+l+32]=p1;
        }
        if(i>j) { r0*=a0; r1*=a1; }
        float d0=r0*k0,d1=r1*k1;
        // All heads in the group share this directional key product.
        for(int h0=0;h0<c.m;h0+=4) {
            #pragma unroll
            for(int r=0;r<4;++r) {
                int h=h0+r;
                if(h>=c.m) continue;
                I64 v=I64(c.qh(i,h))*64+l;
                float read=kda_sum(x.q[v]*d0+x.q[v+32]*d1);
                if(!l) c.A(h,i,j)=read;
            }
        }
        if(i>j) {
            float lower=kda_sum(x.k[u]*d0+x.k[u+32]*d1);
            if(!l) c.L(i,j)=lower;
        }
    }
    // Clear the rest of the packed column without touching other documents.
    for(int i=end;i<c.n;++i) {
        if(!j) c.a->p[i*64+l]=c.a->p[i*64+l+32]=0.f;
        if(!l) {
            c.L(i,j)=0.f;
            for(int h=0;h<c.m;++h) c.A(h,i,j)=0.f;
        }
    }
    c.a->r[j*64+l]=later?0.f:r0*k0;
    c.a->r[j*64+l+32]=later?0.f:r1*k1;
}

// Solve M [W,U0] = diag(beta) [P*K,V] or
// M^T [Y,Z0] = [R,sum_h A_h^T dO_h], M = I + diag(beta) L.
// One thread per RHS column. Keep each partial sum in head-major,
// ascending source order, including for a short final chunk.
template<bool Mixed> DEV void read_adjoint(Chunk c,Grad y,float *packed,float *rhs,Segments seg) {
    int d=threadIdx.x;
    float sums[32]={};
    __syncthreads(); // Both waves must finish the Y solve before repacking RHS.
    for(int h=0;h<c.m;++h) {
        int n=c.n*(c.n+1)/2;
        for(int p=d;p<n;p+=64) packed[p]=c.read[I64(h)*528+p];
        // Y is already stored. Its RHS panel can stage this head's dO
        // before receiving the final sums for the second solve.
        #pragma unroll
        for(int p=d*4;p<2048;p+=64*4)
            if(p<c.n*64) stage<float4>(rhs+p,y.go+I64(c.qh(p/64,h))*64+p%64);
        __syncthreads();
        #pragma unroll 1
        for(int j=0;j<c.n;++j) {
            float go=rhs[j*64+d];
            int lo=Mixed?seg.first(j):0;
            #pragma unroll
            for(int i=0;i<32;++i)
                if(i<=j && i>=lo) sums[i]+=packed[j*(j+1)/2+i]*go;
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<32;++i) rhs[i*64+d]=sums[i];
}

// Solve eight adjacent rows together. Each previously solved RHS
// element feeds up to eight FMAs, in the same descending order as
// scalar back substitution. The diagonal block stays in registers.
template<bool Mixed> DEV void solve_adjoint(Chunk c,int d,float *tri,float *rhs,bool second,Segments seg) {
    #pragma unroll 1
    for(int base=24;base>=0;base-=8) {
        if(base>=c.n) continue;
        float v[8]={};
        #pragma unroll
        for(int i=0;i<8;++i) {
            int off=(base+i)*64+d;
            if(base+i<c.n) v[i]=second?rhs[off]:c.a->r[off];
        }
        #pragma unroll 1
        for(int j=c.n-1;j>=base+8;--j) {
            float t=rhs[j*64+d];
            int lo=Mixed?seg.first(j):0;
            #pragma unroll
            for(int i=0;i<8;++i) if(base+i>=lo) v[i]-=tri[j*(j-1)/2+base+i]*t;
        }
        #pragma unroll
        for(int j=7;j>=0;--j) {
            if(base+j>=c.n) continue;
            int off=(base+j)*64+d;
            int lo=Mixed?seg.first(base+j):0;
            rhs[off]=v[j];
            (second?c.a->u0:c.a->w)[off]=v[j];
            #pragma unroll
            for(int i=0;i<j;++i) if(base+i>=lo) v[i]-=tri[(base+j)*(base+j-1)/2+base+i]*v[j];
        }
    }
}

// Reverse uses two packed triangles, together the size of one dense tile.
template<bool Rev> DEV void solve(Shape s,Kda x,float *buf,Grad y,
                                   float *tri,float *rhs,float *packed) {
    Chunk c(s,buf,blockIdx.x);
    int d=threadIdx.x;
    Segments seg(c,x);
    bool simple=seg.no_internal_bos();
    for(int r=d;r<c.n*32;r+=64) {
        int i=r/32,j=r%32;
        if(j<i) tri[Rev?i*(i-1)/2+j:r]=(simple || j>=seg.first(i))?
                                        x.beta[c.kv(i)]*c.L(i,j):0.f;
    }
    __syncthreads();
    #pragma unroll
    for(int half=0;half<2;++half) {
        // Each thread owns its RHS column through the in-place solve.
        if constexpr(Rev) {
            if(simple) {
                if(half) read_adjoint<false>(c,y,packed,rhs,seg);
                solve_adjoint<false>(c,d,tri,rhs,half,seg);
            } else {
                if(half) read_adjoint<true>(c,y,packed,rhs,seg);
                solve_adjoint<true>(c,d,tri,rhs,half,seg);
            }
            continue;
        }
        for(int i=0;i<c.n;++i) {
            int off=i*64+d;
            I64 dst=I64(c.kv(i))*64+d;
            float v=0.f;
            if(half || i<seg.prefix(c.n)) {
                v=x.beta[c.kv(i)]*(half?x.v[dst]:c.a->p[off]*x.k[dst]);
                int lo=simple?0:seg.first(i);
                #pragma unroll 4
                for(int j=lo;j<i;++j) v-=tri[i*32+j]*rhs[j*64+d];
            }
            rhs[off]=v;
            (half?c.a->u0:c.a->w)[off]=v;
        }
    }
}
KERNEL void kda_solve(Shape s,Kda x,float *buf) {
    __shared__ float tri[1024],rhs[2048];
    solve<false>(s,x,buf,Grad{},tri,rhs,nullptr);
}
KERNEL void kda_du_solve(Shape s,Kda x,float *buf,Grad y) {
    __shared__ float tri[496],rhs[2048],packed[528];
    solve<true>(s,x,buf,y,tri,rhs,packed);
}

#ifndef __CUDACC__
// Two 32x64 panels per workgroup. Each thread copies complete vectors,
// including on the last chunk where only the first n rows exist.
struct alignas(16) ScanTile {
    float w[2048],pr[2048];
    template<bool Rev,bool Full> DEV void load(Chunk c) {
        const float *panel=Rev?c.a->p:c.a->r;
        #pragma unroll
        for(int i=threadIdx.x*4;i<2048;i+=128*4) {
            if(!Full && i>=c.n*64) continue;
            stage<float4>(w+i,c.a->w+i);
            stage<float4>(pr+i,panel+i);
        }
        __syncthreads();
    }
};
static_assert(sizeof(ScanTile)==16384,"KDA scan LDS");

// Reduce independent rows together so the wave can overlap DPP chains.
// A lane owns one token, including on a partial final panel.
template<bool Rev> DEV float scan_dots(const float *w,int lane,int base,int first,int end,
                                       float s0,float s1,float rhs) {
    int i=first;
    #pragma unroll 1
    for(;i+4<=end;i+=4) {
        #pragma unroll
        for(int j=0;j<4;++j) {
            int a=(i+j-base)*64+lane;
            float dot=kda_sum(w[a]*s0+w[a+32]*s1);
            if(lane==i+j) rhs+=Rev?dot:-dot;
        }
    }
    #pragma unroll 1
    for(;i<end;++i) {
        int a=(i-base)*64+lane;
        float dot=kda_sum(w[a]*s0+w[a+32]*s1);
        if(lane==i) rhs+=Rev?dot:-dot;
    }
    return rhs;
}

// The only serial dependence between chunks is the state scan. Each wave
// holds one value row. U=U0-W Sin^T, Z=Z0+Y Fs^T. Save incoming states
// before applying the exit prefix and the low-rank updates.
template<bool Rev,bool Full> DEV void scan(Shape s,Kda x,float *buf,Grad y,ScanTile &sm) {
    int lane=threadIdx.x%32,f=blockIdx.x*4+threadIdx.x/32;
    int count=(s.T+31)/32;
    float s0=0,s1=0;
    bool next_bos=true;
    for(int step=0;step<count;++step) {
        Chunk c(s,buf,Rev?count-1-step:step);
        ScanBounds span(c,x,Rev,next_bos);
        if(span.reset) s0=s1=0.f;
        sm.load<Rev,Full>(c);
        float *saved=Rev?c.a->fs:c.a->sin;
        saved[lane*64+f]=s0; saved[(lane+32)*64+f]=s1;
        int end=(Full?31:c.n-1)*64+lane;
        const float *p=Rev?sm.pr:c.a->p;
        float next0=span.carry?p[end]*s0:0.f,next1=span.carry?p[end+32]*s1:0.f;
        // Each lane owns one token and broadcasts its final value.
        bool live=Full || lane<c.n;
        float rhs=live?c.a->u0[lane*64+f]:0.f;
        float beta=Rev && live?x.beta[c.kv(lane)]:0.f;
        // A BOS splits the scan into independent input and output ranges.
        int n=Full?32:c.n;
        rhs=scan_dots<Rev>(sm.w,lane,0,Rev?span.suffix:0,Rev?n:span.prefix,s0,s1,rhs);
        float value=Rev?beta*rhs:rhs;
        #pragma unroll 1
        for(int i=Rev?0:span.suffix;i<(Rev?span.prefix:n);++i) {
            int a=i*64+lane;
            float u=__shfl(value,i,32);
            float p0=sm.pr[a],p1=sm.pr[a+32];
            if constexpr(Rev) {
                I64 kv=I64(c.kv(i))*64;
                I64 first=I64(c.qh(i,0))*64;
                float t0=-u*x.k[kv+lane],t1=-u*x.k[kv+lane+32];
                #pragma unroll 1
                for(int h=0;h<c.m;++h) {
                    I64 q=first+I64(h)*64;
                    float go=y.go[q+f];
                    t0+=go*x.q[q+lane]; t1+=go*x.q[q+lane+32];
                }
                next0+=p0*t0; next1+=p1*t1;
            } else {
                next0+=p0*u; next1+=p1*u;
            }
        }
        if(live) {
            (Rev?c.a->z:c.a->u)[lane*64+f]=rhs;
            if constexpr(Rev) y.dv[I64(c.kv(lane))*64+f]=value;
        }
        s0=next0; s1=next1;
        __syncthreads(); // All four waves must finish before the next load.
    }
}
// The host launches 128 threads. On gfx1100 the 128-thread launch bound
// inflates the descriptor to 169 VGPRs even when the code uses far fewer.
KERNEL void kda_forward_scan(Shape s,Kda x,float *buf) {
    __shared__ ScanTile sm;
    if(s.T%32==0) scan<false,true>(s,x,buf,Grad{},sm);
    else scan<false,false>(s,x,buf,Grad{},sm);
}

// Stage eight tokens of Y, P, K and all queries together. Each thread
// loads four adjacent channels. Four waves then reuse the same panels.
// dO stays in a separate tile for the entire chunk.
struct alignas(16) ReverseTile {
    float panel[7][512],go[4][128];
};
static_assert(sizeof(ReverseTile)==16384,"KDA reverse LDS");
template<int Heads> DEV void reverse_full(Shape s,Kda x,float *buf,Grad y,ReverseTile &sm) {
    int tid=threadIdx.x,lane=tid%32,w=tid/32,f=blockIdx.x*4+w;
    float s0=0,s1=0;
    bool next_bos=true;
    for(int chunk=s.T/32-1;chunk>=0;--chunk) {
        Chunk c(s,buf,chunk);
        ScanBounds span(c,x,true,next_bos);
        if(span.reset) s0=s1=0.f;
        c.a->fs[lane*64+f]=s0; c.a->fs[(lane+32)*64+f]=s1;
        float next0=span.carry?c.a->p[31*64+lane]*s0:0.f;
        float next1=span.carry?c.a->p[31*64+lane+32]*s1:0.f;
        float rhs=c.a->u0[lane*64+f],beta=x.beta[c.kv(lane)];
        int t=tid/4,v=tid%4;
        #pragma unroll
        for(int h=0;h<Heads;++h)
            if(t<span.prefix) sm.go[h][tid]=y.go[(I64(c.kv(t))*Heads+h)*64+blockIdx.x*4+v];
        #pragma unroll 1
        for(int base=0;base<32;base+=8) {
            if(base+8<=span.suffix && base>=span.prefix) continue;
            int i=base+tid/16,d=(tid%16)*4;
            int off=base*64+tid*4;
            if(base+8>span.suffix) stage<float4>(sm.panel[0]+tid*4,c.a->w+off);
            if(base<span.prefix) {
                stage<float4>(sm.panel[1]+tid*4,c.a->p+off);
                I64 kv=I64(c.kv(i))*64;
                stage<float4>(sm.panel[2]+tid*4,x.k+kv+d);
                #pragma unroll
                for(int h=0;h<Heads;++h)
                    stage<float4>(sm.panel[3+h]+tid*4,x.q+kv*Heads+h*64+d);
            }
            __syncthreads();
            int first=span.suffix>base?span.suffix:base;
            rhs=scan_dots<true>(sm.panel[0],lane,base,first,base+8,s0,s1,rhs);
            float local_dv=beta*rhs;
            #pragma unroll 1
            for(int r=base;r<smaller(base+8,span.prefix);++r) {
                int a=(r-base)*64+lane;
                float dv=__shfl(local_dv,r,32);
                float t0=-dv*sm.panel[2][a],t1=-dv*sm.panel[2][a+32];
                #pragma unroll
                for(int h=0;h<Heads;++h) {
                    float go=sm.go[h][r*4+w];
                    t0+=go*sm.panel[3+h][a]; t1+=go*sm.panel[3+h][a+32];
                }
                next0+=sm.panel[1][a]*t0; next1+=sm.panel[1][a+32]*t1;
            }
            __syncthreads();
        }
        c.a->z[lane*64+f]=rhs;
        y.dv[I64(c.kv(lane))*64+f]=beta*rhs;
        s0=next0; s1=next1;
    }
}
KERNEL void kda_reverse_scan(Shape s,Kda x,float *buf,Grad y) {
    __shared__ union { ScanTile tail; ReverseTile full; } sm;
    if(s.T%32==0 && s.H==2*s.G) reverse_full<2>(s,x,buf,y,sm.full);
    else if(s.T%32==0 && s.H==3*s.G) reverse_full<3>(s,x,buf,y,sm.full);
    else if(s.T%32==0 && s.H==4*s.G) reverse_full<4>(s,x,buf,y,sm.full);
    else scan<true,false>(s,x,buf,y,sm.tail);
}

#else
// Eight adjacent values per block fill a memory sector. Warp w owns
// value w and lane l holds keys l and l+32. The XOR makes both the
// 4x8 global copy and the 32x1 warp access conflict-free in shared memory.
DEV int scan_slot(int i,int v) { return i*8+(v^(i>>2)); }
template<bool Rev> struct alignas(16) CudaScanTile {
    float panel[Rev?7:2][Rev?1024:2048];
    float saved[2][256],rhs[256];
    float go[Rev?4:1][Rev?256:1],dv[Rev?256:1];
};
static_assert(sizeof(CudaScanTile<true>)<=36*1024,"KDA CUDA reverse shared memory");
static_assert(sizeof(CudaScanTile<false>)<=20*1024,"KDA CUDA forward shared memory");

// Interleave four independent XOR trees without reordering any sum.
// Both bounds are uniform across the warp, even on a short final panel.
template<bool Rev> DEV float cuda_dots(const float *panel,int lane,int base,
                                       int i,int end,float s0,float s1,float rhs) {
    #pragma unroll 1
    for(;i+4<=end;i+=4) {
        float dots[4];
        #pragma unroll
        for(int j=0;j<4;++j) {
            int a=(i+j-base)*64+lane;
            dots[j]=panel[a]*s0+panel[a+32]*s1;
        }
        #pragma unroll
        for(int delta=16;delta;delta>>=1) {
            #pragma unroll
            for(int j=0;j<4;++j) dots[j]+=__shfl_xor(dots[j],delta,32);
        }
        #pragma unroll
        for(int j=0;j<4;++j) if(lane==i+j) rhs+=Rev?dots[j]:-dots[j];
    }
    for(;i<end;++i) {
        int a=(i-base)*64+lane;
        float dot=wave(panel[a]*s0+panel[a+32]*s1);
        if(lane==i) rhs+=Rev?dot:-dot;
    }
    return rhs;
}

// Forward stages the entire chunk. Reverse uses two panels so Y, P,
// K and four Q heads fit alongside the chunk-wide transposes and dO.
// Heads=0 handles tails and arbitrary head counts, staging up to four.
template<bool Rev,bool Full,int Heads>
DEV void cuda_scan(Shape s,Kda x,float *buf,Grad y,CudaScanTile<Rev> &sm) {
    constexpr int Rows=Rev?16:32;
    int tid=threadIdx.x,lane=tid%32,w=tid/32,f0=blockIdx.x*8;
    int t=tid/8,v=tid%8,slot=scan_slot(t,v),own=scan_slot(lane,w);
    int count=(s.T+31)/32;
    float s0=0.f,s1=0.f;
    bool next_bos=true;
    for(int step=0;step<count;++step) {
        Chunk c(s,buf,Rev?count-1-step:step);
        ScanBounds span(c,x,Rev,next_bos);
        int n=Full?32:c.n;
        if(span.reset) s0=s1=0.f;
        sm.saved[0][own]=s0; sm.saved[1][own]=s1;
        if(t<n) sm.rhs[slot]=c.a->u0[t*64+f0+v];
        if constexpr(Rev) {
            if(t<span.prefix) {
                #pragma unroll
                for(int h=0;h<(Heads?Heads:4);++h)
                    if(Heads || h<c.m)
                        sm.go[h][tid]=y.go[I64(c.qh(t,h))*64+f0+v];
            }
        }
        // Carry precedes all low-rank updates, including in reverse.
        int last=(n-1)*64+lane;
        float next0=span.carry?c.a->p[last]*s0:0.f;
        float next1=span.carry?c.a->p[last+32]*s1:0.f;
        float rhs=0.f,beta=0.f;
        #pragma unroll 1
        for(int base=0;base<32;base+=Rows) {
            #pragma unroll
            for(int part=0;part<Rows/16;++part) {
                int j=part*1024+tid*4;
                int i=base+j/64,d=j%64;
                if(Rev?(i>=span.suffix && i<n):i<span.prefix)
                    stage<float4>(sm.panel[0]+j,c.a->w+i*64+d);
                if constexpr(Rev) {
                    if(i<span.prefix) {
                        stage<float4>(sm.panel[1]+j,c.a->p+i*64+d);
                        stage<float4>(sm.panel[2]+j,x.k+I64(c.kv(i))*64+d);
                        #pragma unroll
                        for(int h=0;h<(Heads?Heads:4);++h)
                            if(Heads || h<c.m)
                                stage<float4>(sm.panel[3+h]+j,x.q+I64(c.qh(i,h))*64+d);
                    }
                } else if(i>=span.suffix && i<n) {
                    stage<float4>(sm.panel[1]+j,c.a->r+i*64+d);
                }
            }
            __syncthreads();
            if(!base) {
                float *saved=Rev?c.a->fs:c.a->sin;
                saved[t*64+f0+v]=sm.saved[0][slot];
                saved[(t+32)*64+f0+v]=sm.saved[1][slot];
                if(lane<n) {
                    rhs=sm.rhs[own];
                    if constexpr(Rev) beta=x.beta[c.kv(lane)];
                }
            }
            int first=Rev && span.suffix>base?span.suffix:base;
            int end=smaller(base+Rows,Rev?n:span.prefix);
            rhs=cuda_dots<Rev>(sm.panel[0],lane,base,first,end,s0,s1,rhs);
            float value=Rev?beta*rhs:rhs;
            int stop=smaller(base+Rows,Rev?span.prefix:n);
            #pragma unroll 1
            for(int start=Rev?base:span.suffix;start<stop;start+=4) {
                #pragma unroll
                for(int r=0;r<4;++r) {
                    int i=start+r;
                    if(i>=stop) break;
                    int a=(i-base)*64+lane;
                    float u=__shfl(value,i,32);
                    float t0=u,t1=u;
                    if constexpr(Rev) {
                        t0=-u*sm.panel[2][a]; t1=-u*sm.panel[2][a+32];
                        #pragma unroll
                        for(int h=0;h<(Heads?Heads:4);++h) {
                            if(!Heads && h>=c.m) continue;
                            float go=sm.go[h][i*8+w];
                            t0+=go*sm.panel[3+h][a]; t1+=go*sm.panel[3+h][a+32];
                        }
                        if constexpr(!Heads) {
                            for(int h=4;h<c.m;++h) {
                                I64 q=I64(c.qh(i,h))*64;
                                float go=y.go[q+f0+w];
                                t0+=go*x.q[q+lane]; t1+=go*x.q[q+lane+32];
                            }
                        }
                    }
                    next0+=sm.panel[1][a]*t0; next1+=sm.panel[1][a+32]*t1;
                }
            }
            if(base+Rows==32) {
                sm.rhs[own]=rhs;
                if constexpr(Rev) sm.dv[own]=value;
            }
            __syncthreads();
        }
        // Each reader is also the next writer of this RHS cell.
        // The next dV write follows the next panel's load barrier.
        if(t<n) {
            float z=sm.rhs[slot];
            (Rev?c.a->z:c.a->u)[t*64+f0+v]=z;
            if constexpr(Rev) y.dv[I64(c.kv(t))*64+f0+v]=sm.dv[slot];
        }
        s0=next0; s1=next1;
    }
}
KERNEL __launch_bounds__(256) void kda_forward_scan(Shape s,Kda x,float *buf) {
    __shared__ CudaScanTile<false> sm;
    if(s.T%32==0) cuda_scan<false,true,0>(s,x,buf,Grad{},sm);
    else cuda_scan<false,false,0>(s,x,buf,Grad{},sm);
}
KERNEL __launch_bounds__(256) void kda_reverse_scan(Shape s,Kda x,float *buf,Grad y) {
    __shared__ CudaScanTile<true> sm;
    if(s.T%32==0 && s.H==s.G) cuda_scan<true,true,1>(s,x,buf,y,sm);
    else if(s.T%32==0 && s.H==2*s.G) cuda_scan<true,true,2>(s,x,buf,y,sm);
    else if(s.T%32==0 && s.H==3*s.G) cuda_scan<true,true,3>(s,x,buf,y,sm);
    else if(s.T%32==0 && s.H==4*s.G) cuda_scan<true,true,4>(s,x,buf,y,sm);
    else cuda_scan<true,false,0>(s,x,buf,y,sm);
}

// A 2x2 warp grid covers [32 tokens,16 values] for the solve correction
// and two [32 keys,16 values] slabs for the recurrent state. Alternate
// two pages so each barrier both publishes one and retires the other.
struct alignas(16) TcScanTile {
    float mat[32*64],b[64*16];
    // XOR within each row preserves aligned float4 copies. A warp reads
    // either 8 rows x 4 keys or 4 rows x 8 keys (transposed update).
    DEV static int a_slot(int i,int d,bool transpose) {
        return i*64+(d^(transpose?(i%4)*8:(i%8)*4));
    }
    DEV static int b_slot(int i,int v) { return i*16+(v^((i&2)*4)); }
};
static_assert(sizeof(TcScanTile[2])==24*1024,"KDA CUDA TC scan shared memory");

DEV float4 tc_load(const float *p) {
    if(!(reinterpret_cast<unsigned long long>(p)&15))
        return *reinterpret_cast<const float4 *>(p);
    return {p[0],p[1],p[2],p[3]};
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
DEV unsigned tc_round(float x) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
DEV void tc_mma(FragC &c,FragA a,FragB b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c.d[0]), "+f"(c.d[1]), "+f"(c.d[2]), "+f"(c.d[3])
                 : "r"(a.a0), "r"(a.a1), "r"(a.a2), "r"(a.a3),
                   "r"(b.b0), "r"(b.b1));
}
#endif

template<bool Update> DEV float tc_a(const TcScanTile &sm,int row,int k) {
    return sm.mat[Update?sm.a_slot(k,row,true):sm.a_slot(row,k,false)];
}

// Only full live RHS tiles may multiply a potentially nonfinite state.
// On a straddling warp, predicate each scalar dot instead: even a zero
// row of W must never multiply another document's NaN. For the transposed
// update both operands are zeroed along the reduction axis before MMA.
template<bool Update> DEV void tc_product(const TcScanTile &sm,FragC &acc,
                                         int row,int v,int lo,int hi) {
    constexpr int K=Update?32:64;
    int g=(threadIdx.x%32)/4,t=threadIdx.x%4;
    if(hi<=row || lo>=row+16) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if(Update || (lo<=row && row+16<=hi)) {
        #pragma unroll
        for(int k=0;k<K;k+=8) {
            FragA a={tc_round(tc_a<Update>(sm,row+g,k+t)),
                     tc_round(tc_a<Update>(sm,row+g+8,k+t)),
                     tc_round(tc_a<Update>(sm,row+g,k+t+4)),
                     tc_round(tc_a<Update>(sm,row+g+8,k+t+4))};
            FragB b={tc_round(sm.b[sm.b_slot(k+t,v+g)]),
                     tc_round(sm.b[sm.b_slot(k+t+4,v+g)])};
            tc_mma(acc,a,b);
        }
        return;
    }
#endif
    #pragma unroll
    for(int j=0;j<4;++j) {
        int i=row+g+8*(j/2);
        if(i>=lo && i<hi) {
            #pragma unroll 4
            for(int k=0;k<K;++k)
                acc.d[j]+=tc_a<Update>(sm,i,k)*sm.b[sm.b_slot(k,v+2*t+j%2)];
        }
    }
}

// Adjacent C registers cover two consecutive values. Public pointers may
// be scalar-aligned, so only use vector instructions for aligned slices.
DEV float2 tc_pair_load(const float *p) {
    if(!(reinterpret_cast<unsigned long long>(p)&7))
        return *reinterpret_cast<const float2 *>(p);
    return {p[0],p[1]};
}
DEV void tc_pair_store(float *p,float2 z) {
    if(!(reinterpret_cast<unsigned long long>(p)&7))
        *reinterpret_cast<float2 *>(p)=z;
    else { p[0]=z.x; p[1]=z.y; }
}

DEV void tc_stage_query(TcScanTile &dst,int i,int d,float4 p,float4 a) {
    *reinterpret_cast<float4 *>(dst.mat+dst.a_slot(i,d,true))=
        float4{p.x*a.x,p.y*a.y,p.z*a.z,p.w*a.w};
}

// For small grids each warp owns a single 16x8 state fragment. The first
// two warps compute the RHS and all four cooperate on staging and updates.
// Keep 16 values per block for larger grids to amortize P/Q/W traffic.
template<bool Rev,bool Narrow> DEV void tc_scan(Shape s,Kda x,float *buf,Grad y,TcScanTile (&pages)[2]) {
    TcScanTile &sm=pages[0];
    int tid=threadIdx.x,warp=tid/32,g=(tid%32)/4,t=tid%4;
    constexpr int Width=Narrow?8:16,Slabs=Width/8;
    int row=16*(warp/Slabs),v=8*(warp%Slabs),f0=blockIdx.x*Width;
    int col=v+2*t,d=(tid%16)*4,count=(s.T+31)/32;
    FragC state[Slabs]={};
    bool next_bos=true;
    for(int step=0;step<count;++step) {
        Chunk c(s,buf,Rev?count-1-step:step);
        ScanBounds span(c,x,Rev,next_bos);
        int lo=Rev?span.suffix:0,hi=Rev?c.n:span.prefix;
        float *saved=Rev?c.a->fs:c.a->sin;
        #pragma unroll
        for(int slab=0;slab<Slabs;++slab) {
            #pragma unroll
            for(int r=0;r<2;++r) {
                int key=row+g+8*r+32*slab;
                float carry=span.carry?c.a->p[(c.n-1)*64+key]:0.f;
                float2 z=span.reset?float2{}:float2{state[slab].d[2*r],state[slab].d[2*r+1]};
                tc_pair_store(saved+key*64+f0+col,z);
                *reinterpret_cast<float2 *>(sm.b+sm.b_slot(key,col))=z;
                state[slab].d[2*r]=span.carry?carry*z.x:0.f;
                state[slab].d[2*r+1]=span.carry?carry*z.y:0.f;
            }
        }
        // Prefetch the first update panel while the state product runs.
        float4 p[4],panel[4];
        #pragma unroll
        for(int r=0;r<4;++r) {
            int i=tid/16+8*r,off=i*64+d;
            float4 w=i>=lo && i<hi?tc_load(c.a->w+off):float4{};
            *reinterpret_cast<float4 *>(sm.mat+sm.a_slot(i,d,false))=w;
            if constexpr(Rev) {
                p[r]=i<span.prefix?tc_load(c.a->p+off):float4{};
                panel[r]=i<span.prefix?tc_load(x.k+I64(c.kv(i))*64+d):float4{};
            } else panel[r]=i>=span.suffix && i<c.n?tc_load(c.a->r+off):float4{};
        }
        FragC rhs={};
        float beta[2]={};
        #pragma unroll
        for(int r=0;r<2;++r) {
            int i=row+g+8*r;
            if(i<c.n) {
                if constexpr(Rev) beta[r]=x.beta[c.kv(i)];
                float2 z=tc_pair_load(c.a->u0+i*64+f0+col);
                rhs.d[2*r]=z.x; rhs.d[2*r+1]=z.y;
            }
        }
        // Page 0 holds the RHS. The first barrier also retires page 1
        // from the preceding chunk. Load two query heads ahead on the
        // common four-head path, and fetch all their dO vectors here.
        int token=tid/(Width/4),f=(tid%(Width/4))*4;
        float4 go[4],query[2][4];
        if constexpr(Rev) if(c.m==4) {
            #pragma unroll
            for(int h=0;h<4;++h) {
                go[h]=token<span.prefix?tc_load(y.go+I64(c.qh(token,h))*64+f0+f):float4{};
                if(h<2) {
                    #pragma unroll
                    for(int r=0;r<4;++r) {
                        int i=tid/16+8*r;
                        query[h][r]=i<span.prefix?tc_load(x.q+I64(c.qh(i,h))*64+d):float4{};
                    }
                }
            }
        }
        __syncthreads();
        FragC correction={};
        tc_product<false>(sm,correction,row,v,lo,hi);
        #pragma unroll
        for(int r=0;r<4;++r) {
            int i=tid/16+8*r;
            float4 a=panel[r];
            if constexpr(Rev) {
                float4 scale=p[r];
                a={-scale.x*a.x,-scale.y*a.y,-scale.z*a.z,-scale.w*a.w};
            }
            *reinterpret_cast<float4 *>(pages[1].mat+sm.a_slot(i,d,true))=a;
        }
        #pragma unroll
        for(int r=0;r<2;++r) {
            int i=row+g+8*r;
            float2 val={};
            if(i<c.n) {
                int j=2*r;
                float2 z={rhs.d[j]+(Rev?correction.d[j]:-correction.d[j]),
                          rhs.d[j+1]+(Rev?correction.d[j+1]:-correction.d[j+1])};
                tc_pair_store((Rev?c.a->z:c.a->u)+i*64+f0+col,z);
                if constexpr(Rev) {
                    float2 dv={beta[r]*z.x,beta[r]*z.y};
                    tc_pair_store(y.dv+I64(c.kv(i))*64+f0+col,dv);
                    if(i<span.prefix) val=dv;
                } else if(i>=span.suffix) val=z;
            }
            if(i<32) *reinterpret_cast<float2 *>(pages[1].b+sm.b_slot(i,col))=val;
        }
        __syncthreads();
        // Page 1 is ready and page 0 is free, even when BOS kills dS.
        if(Rev && !span.prefix) continue;
        #pragma unroll
        for(int slab=0;slab<Slabs;++slab)
            tc_product<true>(pages[1],state[slab],row+32*slab,v,0,64);
        if constexpr(Rev) {
            if(c.m==4) {
                #pragma unroll
                for(int h=0;h<4;++h) {
                    TcScanTile &dst=pages[h%2];
                    #pragma unroll
                    for(int r=0;r<4;++r) {
                        int i=tid/16+8*r;
                        float4 a=query[h%2][r];
                        if(h<2) query[h%2][r]=i<span.prefix?
                            tc_load(x.q+I64(c.qh(i,h+2))*64+d):float4{};
                        tc_stage_query(dst,i,d,p[r],a);
                    }
                    if(token<32) *reinterpret_cast<float4 *>(dst.b+sm.b_slot(token,f))=go[h];
                    __syncthreads();
                    #pragma unroll
                    for(int slab=0;slab<Slabs;++slab)
                        tc_product<true>(dst,state[slab],row+32*slab,v,0,64);
                }
            } else {
                for(int h=0;h<c.m;++h) {
                    TcScanTile &dst=pages[h%2];
                    #pragma unroll
                    for(int r=0;r<4;++r) {
                        int i=tid/16+8*r;
                        float4 a=i<span.prefix?tc_load(x.q+I64(c.qh(i,h))*64+d):float4{};
                        tc_stage_query(dst,i,d,p[r],a);
                    }
                    if(token<32) *reinterpret_cast<float4 *>(dst.b+sm.b_slot(token,f))=
                        token<span.prefix?tc_load(y.go+I64(c.qh(token,h))*64+f0+f):float4{};
                    __syncthreads();
                    #pragma unroll
                    for(int slab=0;slab<Slabs;++slab)
                        tc_product<true>(dst,state[slab],row+32*slab,v,0,64);
                }
                // An odd tail still reads page 0, the next RHS destination.
                if(c.m&1) __syncthreads();
            }
        }
    }
}
KERNEL __launch_bounds__(128) void kda_forward_scan_tc(Shape s,Kda x,float *buf) {
    __shared__ TcScanTile sm[2];
    if(gridDim.x==8) tc_scan<false,true>(s,x,buf,Grad{},sm);
    else tc_scan<false,false>(s,x,buf,Grad{},sm);
}
KERNEL __launch_bounds__(128) void kda_reverse_scan_tc(Shape s,Kda x,float *buf,Grad y) {
    __shared__ TcScanTile sm[2];
    if(gridDim.x==8) tc_scan<true,true>(s,x,buf,y,sm);
    else tc_scan<true,false>(s,x,buf,y,sm);
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// Each warp forms 16 directional keys for one destination. Walk gates
// backwards in FP32, stopping at BOS. No prefix quotient, even at alpha=0.
// The four warp-private panels double as the initial broadcast of K.
struct alignas(16) TcPairsTile {
    float alpha[2048],panel[4][1024];
};
static_assert(sizeof(TcPairsTile)<=24*1024,"KDA TC pairs shared memory");

KERNEL __launch_bounds__(128) void kda_pairs_tc(Shape s,Kda x,float *buf) {
    __shared__ TcPairsTile sm;
    Chunk c(s,buf,blockIdx.x/2);
    int base=16*(blockIdx.x%2),tid=threadIdx.x,l=tid%32,w=tid/32;
    if(base>=c.n) return;
    Segments seg(c,x);
    int g=l/4,t=l%4;
    #pragma unroll
    for(int r=0;r<4;++r) {
        int i=tid/16+8*r,d=4*(tid%16);
        if(i>=base && i<c.n)
            stage<float4>(sm.alpha+i*64+d,x.alpha+I64(c.kv(i))*64+d);
        if(r<2) {
            float4 k=base+i<c.n?tc_load(x.k+I64(c.kv(base+i))*64+d):float4{};
            *reinterpret_cast<float4 *>(sm.panel[0]+i*64+d)=k;
        }
    }
    __syncthreads();
    float key[16][2];
    #pragma unroll
    for(int j=0;j<16;++j) {
        key[j][0]=sm.panel[0][j*64+l];
        key[j][1]=sm.panel[0][j*64+l+32];
    }
    __syncthreads();
    if(!base && !w) {
        float a=1,b=1;
        for(int i=0;i<c.n;++i) {
            a=i<seg.prefix(c.n)?a*sm.alpha[i*64+l]:0.f;
            b=i<seg.prefix(c.n)?b*sm.alpha[i*64+l+32]:0.f;
            c.a->p[i*64+l]=a; c.a->p[i*64+l+32]=b;
        }
    }
    float *panel=sm.panel[w];
    for(int i=base+w;i<c.n;i+=4) {
        int lo=seg.first(i);
        float a=1,b=1;
        for(int j=i;j>=base+16 && j>lo;--j) {
            a*=sm.alpha[j*64+l]; b*=sm.alpha[j*64+l+32];
        }
        #pragma unroll
        for(int j=15;j>=0;--j) {
            int p=base+j;
            bool live=p>=lo && p<=i;
            float ka=live?a*key[j][0]:0.f,kb=live?b*key[j][1]:0.f;
            int off=TcScanTile::a_slot(j,l,false);
            panel[off]=ka; panel[off+32]=kb;
            if(p>lo && p<=i) {
                a*=sm.alpha[p*64+l]; b*=sm.alpha[p*64+l+32];
            }
        }
        __syncwarp();
        if(i==c.n-1) {
            #pragma unroll
            for(int j=0;j<16;++j) {
                int p=base+j,off=TcScanTile::a_slot(j,l,false);
                if(p<c.n) {
                    c.a->r[p*64+l]=panel[off]; c.a->r[p*64+l+32]=panel[off+32];
                }
            }
        }
        // One column per query and one for the lower triangle.
        for(int h=0;h<c.m;h+=7) {
            const float *rhs=g==7?x.k+I64(c.kv(i))*64:
                (h+g<c.m?x.q+I64(c.qh(i,h+g))*64:nullptr);
            FragC sums={};
            #pragma unroll
            for(int d=0;d<64;d+=8) {
                int off=TcScanTile::a_slot(g,d+t,false);
                FragA lhs={tc_round(panel[off]),tc_round(panel[off+512]),
                           tc_round(panel[off^4]),tc_round(panel[(off^4)+512])};
                FragB col={rhs?tc_round(rhs[d+t]):0u,rhs?tc_round(rhs[d+t+4]):0u};
                tc_mma(sums,lhs,col);
            }
            #pragma unroll
            for(int j=0;j<4;++j) {
                int p=base+g+8*(j/2),head=2*t+j%2;
                if(p>i) continue;
                float z=p>=lo?sums.d[j]:0.f;
                if(head==7) {
                    if(!h && p<i) c.L(i,p)=z;
                } else if(h+head<c.m) c.A(h+head,i,p)=z;
            }
        }
        __syncwarp();
    }
}

DEV bool nonfinite(float x) { return (__float_as_uint(x)&0x7fffffffu)>=0x7f800000u; }

struct alignas(16) TcReadTile {
    union {
        struct { float sin[4096],u[2048]; } rhs;
        struct { float qp[2048],a[1024],out[2048]; } head;
    };
    DEV static int slot(int i,int v) { return i*64+(v^((i%4)*8)); }
};
static_assert(sizeof(TcReadTile)<=24*1024,"KDA TC read shared memory");

// A warp owns all 32 rows of eight values. Keep its Sin and U fragments
// in registers for every head, so the shared tile can be reused for QP/A.
KERNEL __launch_bounds__(256) void kda_read_tc(Shape s,Kda x,float *buf) {
    __shared__ TcReadTile sm;
    Chunk c(s,buf,blockIdx.x);
    Segments seg(c,x);
    int prefix=seg.prefix(c.n),tid=threadIdx.x,w=tid/32,g=(tid%32)/4,t=tid%4;
    int d=(tid%16)*4;
    bool bad=false;
    float4 scale[2];
    #pragma unroll
    for(int r=0;r<4;++r) {
        int i=tid/16+r*16,off=sm.slot(i,d);
        float4 a=prefix?tc_load(c.a->sin+i*64+d):float4{};
        *reinterpret_cast<float4 *>(sm.rhs.sin+off)=a;
        if(r<2) {
            scale[r]=i<prefix?tc_load(c.a->p+i*64+d):float4{};
            float4 b=i<c.n?tc_load(c.a->u+i*64+d):float4{};
            *reinterpret_cast<float4 *>(sm.rhs.u+off)=b;
            bad|=nonfinite(b.x)||nonfinite(b.y)||nonfinite(b.z)||nonfinite(b.w);
        }
    }
    // A masked zero times NaN still poisons a dot. Keep the same path on
    // both sides of any internal BOS, even when only one side is poisoned.
    if(__syncthreads_or(bad || !seg.no_internal_bos())) {
        for(int i=w;i<c.n;i+=8) {
            int lo=seg.first(i);
            for(int h=0;h<c.m;++h) {
                I64 q=I64(c.qh(i,h))*64;
                float a=0,b=0;
                if(i<prefix) {
                    #pragma unroll 4
                    for(int k=0;k<64;++k) {
                        float z=x.q[q+k]*c.a->p[i*64+k];
                        int off=sm.slot(k,tid%32);
                        a+=z*sm.rhs.sin[off]; b+=z*sm.rhs.sin[off+32];
                    }
                }
                for(int j=lo;j<=i;++j) {
                    float z=c.A(h,i,j);
                    int off=sm.slot(j,tid%32);
                    a+=z*sm.rhs.u[off]; b+=z*sm.rhs.u[off+32];
                }
                x.out[q+tid%32]=a; x.out[q+tid%32+32]=b;
            }
        }
        return;
    }
    FragB b[12];
    #pragma unroll
    for(int k=0;k<12;++k) {
        const float *p=k<8?sm.rhs.sin:sm.rhs.u;
        int off=sm.slot((k%8)*8+t,w*8+g);
        b[k]={tc_round(p[off]),tc_round(p[off+4*64])};
    }
    __syncthreads();
    for(int h=0;h<c.m;++h) {
        #pragma unroll
        for(int r=0;r<2;++r) {
            int i=tid/16+16*r;
            float4 q=i<prefix?tc_load(x.q+I64(c.qh(i,h))*64+d):float4{};
            float4 p=scale[r];
            *reinterpret_cast<float4 *>(sm.head.qp+TcScanTile::a_slot(i,d,false))=
                float4{q.x*p.x,q.y*p.y,q.z*p.z,q.w*p.w};
        }
        #pragma unroll
        for(int r=0;r<4;++r) {
            int i=w+8*r,j=tid%32;
            sm.head.a[i*32+(j^((i%8)*4))]=i<c.n && j<=i?c.A(h,i,j):0.f;
        }
        __syncthreads();
        #pragma unroll
        for(int r=0;r<2;++r) {
            FragC acc={};
            #pragma unroll
            for(int k=0;k<12;++k) {
                int stride=k<8?64:32;
                const float *p=k<8?sm.head.qp:sm.head.a;
                int off=(16*r+g)*stride+(((k%8)*8+t)^(g*4));
                FragA a={tc_round(p[off]),tc_round(p[off+8*stride]),
                         tc_round(p[off^4]),tc_round(p[(off^4)+8*stride])};
                tc_mma(acc,a,b[k]);
            }
            #pragma unroll
            for(int j=0;j<4;++j) {
                int i=16*r+g+8*(j/2),v=w*8+2*t+j%2;
                sm.head.out[i*64+(v^(g*4))]=acc.d[j];
            }
        }
        __syncthreads();
        #pragma unroll
        for(int r=0;r<2;++r) {
            int i=tid/16+16*r;
            if(i<c.n) stage<float4>(x.out+I64(c.qh(i,h))*64+d,
                                    sm.head.out+TcScanTile::a_slot(i,d,false));
        }
        // The next head writes disjoint QP/A storage until its barrier.
    }
}

// Two groups of four warps share the same dV and dO. Within a group
// each warp owns 16 values and 16 keys. Checkpoint every eight tokens,
// replay four at a time, and recycle the initial panels for reductions.
template<int N> struct alignas(16) TcReplay {
    float u[N*64],key[N*32],gate[N*32];

    DEV void load(Chunk c,Kda x,int base,int d0,unsigned resets) {
        int tid=threadIdx.x;
        #pragma unroll
        for(int j=tid;j<N*32;j+=256) {
            int i=base+j/32;
            I64 k=i<c.n?I64(c.kv(i))*64+d0+j%32:0;
            key[j]=i<c.n?x.k[k]:0.f;
            gate[j]=i<c.n && !((resets>>i)&1u)?x.alpha[k]:0.f;
        }
        #pragma unroll
        for(int j=tid;j<N*16;j+=256) {
            int i=base+j/16;
            *reinterpret_cast<float4 *>(u+4*j)=i<c.n?
                tc_load(c.a->u+i*64+4*(j%16)):float4{};
        }
    }
};

struct alignas(16) TcColumnTile {
    TcReplay<8> replay;
    float dv[256],go[4][256],q[4][128];
    // The first strip's input barrier retires the initial checkpoints'
    // source panels before any warp writes its partials.
    union {
        TcReplay<24> initial;
        float partial[4][4][6][32];
    };
};
static_assert(sizeof(TcColumnTile)==23*1024,"KDA TC columns shared memory");

struct TcRows { float x[2][4]; };
template<int N> DEV TcRows tc_advance(TcRows prev,const TcReplay<N> &sm,
                                     int p,int g,int v,bool reset) {
    TcRows next;
    #pragma unroll
    for(int r=0;r<2;++r) {
        int k=p*32+g+8*r;
        #pragma unroll
        for(int j=0;j<4;++j) {
            float old=reset?0.f:prev.x[r][j]*sm.gate[k];
            next.x[r][j]=old+sm.key[k]*sm.u[p*64+v+4*j];
        }
    }
    return next;
}

KERNEL __launch_bounds__(256,2) void kda_columns_tc(Shape s,Kda x,float *buf,Grad y) {
    __shared__ TcColumnTile sm;
    Chunk c(s,buf,blockIdx.x/2);
    int d0=32*(blockIdx.x%2),tid=threadIdx.x,w=tid/32%4,g=(tid%32)/4,t=tid%4;
    int key0=16*(tid/128)+g,v=16*w+t;
    unsigned resets=Segments(c,x).starts;
    sm.initial.load(c,x,0,d0,resets);
    TcRows state,ds;
    #pragma unroll
    for(int r=0;r<2;++r) {
        #pragma unroll
        for(int j=0;j<4;++j) {
            int k=(d0+key0+8*r)*64+v+4*j;
            state.x[r][j]=c.a->sin[k]; ds.x[r][j]=c.a->fs[k];
        }
    }
    __syncthreads();
    TcRows start[4];
    #pragma unroll
    for(int p=0;p<24;++p) {
        if(p%8==0) start[p/8]=state;
        state=tc_advance(state,sm.initial,p,key0,v,(resets>>p)&1u);
    }
    start[3]=state;
    #pragma unroll 1
    for(int base=28;base>=0;base-=4) {
        if(base>=c.n) continue;
        int offset=base%8;
        // A short final group may begin directly with its lower half.
        if(offset || base+4>=c.n) sm.replay.load(c,x,base-offset,d0,resets);
        int h=tid/64,i=base+(tid%64)/16,d=tid%16;
        bool live=h<c.m && i<c.n;
        I64 q=live?I64(c.qh(i,h))*64:0;
        if(!h && i<c.n)
            stage<float4>(sm.dv+4*(tid%64),y.dv+I64(c.kv(i))*64+4*d);
        float4 go=live?tc_load(y.go+q+4*d):float4{};
        *reinterpret_cast<float4 *>(sm.go[h]+(4*(tid%64)^(h*8)))=go;
        // XOR each head into a separate bank group for the A fragment.
        float2 query=live?tc_pair_load(x.q+q+d0+2*d):float2{};
        *reinterpret_cast<float2 *>(sm.q[h]+(2*(tid%64)^(h*8)))=query;
        TcRows rows[5];
        #pragma unroll
        for(int r=0;r<4;++r) if(base/8==r) rows[0]=start[r];
        __syncthreads();
        if(offset) {
            #pragma unroll
            for(int j=0;j<4;++j)
                rows[0]=tc_advance(rows[0],sm.replay,j,key0,v,(resets>>(base-4+j))&1u);
        }
        #pragma unroll
        for(int j=0;j<4;++j)
            rows[j+1]=tc_advance(rows[j],sm.replay,offset+j,key0,v,(resets>>(base+j))&1u);
        #pragma unroll
        for(int j=3;j>=0;--j) {
            int p=base+j;
            if(p>=c.n) continue;
            bool reset=(resets>>p)&1u;
            int qidx=(j*32+key0)^(t*8);
            FragA q={tc_round(sm.q[t][qidx]),tc_round(sm.q[t][qidx^8]),0,0};
            FragC dq={};
            #pragma unroll
            for(int tile=0;tile<2;++tile) {
                int a=2*tile;
                int col=j*64+16*w+8*tile;
                FragC grad={{ds.x[0][a],ds.x[0][a+1],ds.x[1][a],ds.x[1][a+1]}};
                int f=col+g/2+4*(g%2);
                tc_mma(grad,q,FragB{tc_round(sm.go[t][f^(t*8)]),0});
                #pragma unroll
                for(int r=0;r<2;++r) {
                    ds.x[r][a]=grad.d[2*r]; ds.x[r][a+1]=grad.d[2*r+1];
                }
                const TcRows &z=rows[j+1];
                FragA lhs={tc_round(z.x[0][a]),tc_round(z.x[1][a]),
                           tc_round(z.x[0][a+1]),tc_round(z.x[1][a+1])};
                int off=(col+t)^((g%4)*8);
                FragB rhs={g<4?tc_round(sm.go[g%4][off]):0u,
                           g<4?tc_round(sm.go[g%4][off+4]):0u};
                tc_mma(dq,lhs,rhs);
            }
            #pragma unroll
            for(int r=0;r<2;++r) {
                int key=key0+8*r,k=(offset+j)*32+key;
                if(t<2) {
                    int dst=key^(t*8);
                    sm.partial[w][j][2*t][dst]=dq.d[2*r];
                    sm.partial[w][j][2*t+1][dst]=dq.d[2*r+1];
                }
                // Independent dot chains avoid alternating dependent
                // add/sub instructions. Never consume a prior doc at BOS.
                float gate=sm.replay.gate[k],weight=sm.replay.key[k];
                float du=0,dp=0,da=0;
                #pragma unroll
                for(int a=0;a<4;++a) {
                    int f=v+4*a;
                    float &grad=ds.x[r][a];
                    du+=grad*sm.replay.u[(offset+j)*64+f];
                    if(reset) grad=0.f;
                    else {
                        float dv=sm.dv[j*64+f],prev=rows[j].x[r][a];
                        dp+=dv*prev;
                        grad-=weight*dv;
                        da+=grad*prev;
                        grad*=gate;
                    }
                }
                float dk=du-gate*dp;
                #pragma unroll
                for(int mask=2;mask;mask/=2) {
                    dk+=__shfl_xor(dk,mask,4); da+=__shfl_xor(da,mask,4);
                }
                if(!t) {
                    sm.partial[w][j][4][key]=dk;
                    sm.partial[w][j][5][key]=da;
                }
            }
        }
        __syncthreads();
        // One warp per gradient, eight vector stores per token. The next
        // strip only writes partials after its input barrier.
        int field=tid/32,j=(tid%32)/8,col=4*(tid%8),pos=base+j;
        if(field<6 && pos<c.n && (field>=4 || field<c.m)) {
            int src=col^((field&2)*4);
            float4 sum={};
            #pragma unroll
            for(int a=0;a<4;++a) {
                float4 z=*reinterpret_cast<const float4 *>(sm.partial[a][j][field]+src);
                sum.x+=z.x; sum.y+=z.y; sum.z+=z.z; sum.w+=z.w;
            }
            float *out=field<4?y.dq+I64(c.qh(pos,field))*64:
                (field==4?y.dk:y.da)+I64(c.kv(pos))*64;
            out+=d0+col;
            if(!(reinterpret_cast<unsigned long long>(out)&15))
                *reinterpret_cast<float4 *>(out)=sum;
            else { out[0]=sum.x; out[1]=sum.y; out[2]=sum.z; out[3]=sum.w; }
        }
    }
}
#endif
#endif

struct alignas(16) ReadTile {
    float sin[4096],u[2048];
    DEV void load(Chunk c) {
        #pragma unroll
        for(int i=threadIdx.x*4;i<4096;i+=1024)
            stage<float4>(sin+i,c.a->sin+i);
        for(int i=threadIdx.x*4;i<c.n*64;i+=1024)
            stage<float4>(u+i,c.a->u+i);
        __syncthreads();
    }
};
static_assert(sizeof(ReadTile)==24576,"KDA read LDS");

KERNEL void kda_read(Shape s,Kda x,float *buf) {
    __shared__ ReadTile sm;
    Chunk c(s,buf,blockIdx.x);
    sm.load(c);
    Segments seg(c,x);
    int lane=threadIdx.x%32;
    for(int i=threadIdx.x/32;i<c.n;i+=8) {
        int lo=seg.no_internal_bos()?0:seg.first(i);
        for(int h=0;h<c.m;++h) {
            I64 q=I64(c.qh(i,h))*64;
            float a=0,b=0;
            if(i<seg.prefix(c.n)) {
                #pragma unroll 8
                for(int d=0;d<64;++d) {
                    float v=x.q[q+d]*c.a->p[64*i+d];
                    a+=v*sm.sin[d*64+lane]; b+=v*sm.sin[d*64+lane+32];
                }
            }
            #pragma unroll 4
            for(int j=lo;j<=i;++j) {
                float v=c.A(h,i,j);
                a+=v*sm.u[j*64+lane]; b+=v*sm.u[j*64+lane+32];
            }
            x.out[q+lane]=a; x.out[q+lane+32]=b;
        }
    }
}

// Z is the adjoint of the triangular RHS. Recover v-prediction using
// saved L, P, Sin and U. This also handles a zero write strength.
KERNEL void kda_beta(Shape s,Kda x,float *buf,Grad y) {
    __shared__ ReadTile sm;
    Chunk c(s,buf,blockIdx.x);
    sm.load(c);
    Segments seg(c,x);
    int lane=threadIdx.x%32;
    for(int i=threadIdx.x/32;i<c.n;i+=8) {
        int lo=seg.no_internal_bos()?0:seg.first(i);
        I64 kv=I64(c.kv(i))*64;
        float a=x.v[kv+lane],b=x.v[kv+lane+32];
        if(i<seg.prefix(c.n)) {
            #pragma unroll 8
            for(int d=0;d<64;++d) {
                float v=c.a->p[i*64+d]*x.k[kv+d];
                a-=v*sm.sin[d*64+lane]; b-=v*sm.sin[d*64+lane+32];
            }
        }
        #pragma unroll 4
        for(int j=lo;j<i;++j) {
            float v=c.L(i,j);
            a-=v*sm.u[j*64+lane]; b-=v*sm.u[j*64+lane+32];
        }
        float db=kda_sum(a*c.a->z[i*64+lane]+b*c.a->z[i*64+lane+32]);
        if(!lane) y.db[c.kv(i)]=db;
    }
}

// Each wave owns one key channel. Keep just the incoming state of
// each four-token strip and replay its four states when walking back.
// The workgroup shares dO across key channels and both dQ and dS.
struct alignas(16) ColumnTile {
    float u[2048],dv[4*64],go[4*4*64],q[4*4*8];
};
static_assert(sizeof(ColumnTile)==13824,"KDA column LDS");

#ifdef __CUDACC__
// Warp w owns key d0+w. The CTA transposes the narrow [token,8]
// slices on both input and output, so that a sector has a single writer.
// U, K and alpha survive all eight strips. dO is shared by all eight keys.
struct alignas(16) CudaColumnTile {
    float u[2048],key[256],gate[256];
    float dv[256],go[4][256],q[4][32];
    float dk[256],da[256],dq[4][256];
};
static_assert(sizeof(CudaColumnTile)<=22*1024,"KDA CUDA column shared memory");

template<int Heads> DEV void cuda_columns(Chunk c,Kda x,Grad y,CudaColumnTile &sm) {
    struct Pair { float a,b; };
    int tid=threadIdx.x,l=tid%32,w=tid/32,d0=(blockIdx.x%8)*8,d=d0+w;
    int t=tid/8,v=tid%8;
    unsigned resets=__ballot(c.bos(x,l));
    I64 kv=I64(c.kv(t))*64+d0+v;
    sm.key[tid]=x.k[kv];
    sm.gate[tid]=(resets>>t)&1u?0.f:x.alpha[kv];
    stage<float4>(sm.u+tid*4,c.a->u+tid*4);
    stage<float4>(sm.u+1024+tid*4,c.a->u+1024+tid*4);
    float a=c.a->sin[d*64+l],b=c.a->sin[d*64+l+32];
    float fa=c.a->fs[d*64+l],fb=c.a->fs[d*64+l+32];
    __syncthreads();
    Pair start[8];
    #pragma unroll
    for(int i=0;i<28;++i) {
        if(i%4==0) start[i/4]={a,b};
        if((resets>>i)&1u) a=b=0.f;
        float gate=sm.gate[i*8+w],key=sm.key[i*8+w];
        a=a*gate+key*sm.u[i*64+l];
        b=b*gate+key*sm.u[i*64+l+32];
    }
    start[7]={a,b};
    #pragma unroll 1
    for(int base=28;base>=0;base-=4) {
        int r=tid%64,i=base+r/16,h=tid/64;
        if(!h) stage<float4>(sm.dv+r*4,y.dv+I64(c.kv(i))*64+(r%16)*4);
        if(h<Heads) stage<float4>(sm.go[h]+r*4,y.go+I64(c.qh(i,h))*64+(r%16)*4);
        if(tid<Heads*32)
            sm.q[tid/32][tid%32]=x.q[I64(c.qh(base+t%4,tid/32))*64+d0+v];
        Pair rows[5];
        #pragma unroll
        for(int j=0;j<8;++j) if(base==4*j) rows[0]=start[j];
        #pragma unroll
        for(int j=0;j<4;++j) {
            int p=base+j;
            bool reset=(resets>>p)&1u;
            float gate=sm.gate[p*8+w],key=sm.key[p*8+w];
            rows[j+1].a=(reset?0.f:rows[j].a)*gate+key*sm.u[p*64+l];
            rows[j+1].b=(reset?0.f:rows[j].b)*gate+key*sm.u[p*64+l+32];
        }
        __syncthreads();
        #pragma unroll
        for(int j=3;j>=0;--j) {
            int p=base+j,off=p*8+w;
            #pragma unroll
            for(int head=0;head<Heads;++head) {
                float gl=sm.go[head][j*64+l],gh=sm.go[head][j*64+l+32];
                float query=sm.q[head][j*8+w];
                fa+=query*gl; fb+=query*gh;
                float dq=kda_sum(rows[j+1].a*gl+rows[j+1].b*gh);
                if(!l) sm.dq[head][off]=dq;
            }
            float dk=fa*sm.u[p*64+l]+fb*sm.u[p*64+l+32],da=0.f;
            if((resets>>p)&1u) {
                fa=fb=0.f;
            } else {
                float gate=sm.gate[off],key=sm.key[off];
                float va=sm.dv[j*64+l],vb=sm.dv[j*64+l+32];
                float pa=rows[j].a,pb=rows[j].b;
                dk-=gate*(va*pa+vb*pb);
                fa-=key*va; fb-=key*vb;
                da=kda_sum(fa*pa+fb*pb);
                fa*=gate; fb*=gate;
            }
            dk=kda_sum(dk);
            if(!l) { sm.dk[off]=dk; sm.da[off]=da; }
        }
        __syncthreads();
    }
    y.dk[kv]=sm.dk[tid]; y.da[kv]=sm.da[tid];
    #pragma unroll
    for(int h=0;h<Heads;++h) y.dq[I64(c.qh(t,h))*64+d0+v]=sm.dq[h][tid];
}
#endif

KERNEL __launch_bounds__(256) void kda_columns(Shape s,Kda x,float *buf,Grad y) {
    struct Pair { float a,b; };
#ifdef __CUDACC__
    __shared__ union { CudaColumnTile full; ColumnTile tail; } tiles;
    Chunk c(s,buf,blockIdx.x/8);
    if(c.n==32) {
        if(c.m==4) return cuda_columns<4>(c,x,y,tiles.full);
        if(c.m==3) return cuda_columns<3>(c,x,y,tiles.full);
        if(c.m==2) return cuda_columns<2>(c,x,y,tiles.full);
        if(c.m==1) return cuda_columns<1>(c,x,y,tiles.full);
    }
    ColumnTile &sm=tiles.tail;
#else
    __shared__ ColumnTile sm;
    Chunk c(s,buf,blockIdx.x/8);
#endif
    int tid=threadIdx.x,l=tid%32,w=tid/32,d0=(blockIdx.x%8)*8,d=d0+w;
    #pragma unroll
    for(int i=tid*4;i<2048;i+=256*4)
        if(i<c.n*64) stage<float4>(sm.u+i,c.a->u+i);
    bool live=l<c.n;
    I64 token=live?I64(c.kv(l))*64+d:0;
    bool bos=live && c.bos(x,l);
    unsigned resets=__ballot(bos);
    float alpha=live && !bos?x.alpha[token]:0.f;
    float k=live?x.k[token]:0.f;
    Pair start[8];
    float a=c.a->sin[d*64+l],b=c.a->sin[d*64+l+32];
    float fa=c.a->fs[d*64+l],fb=c.a->fs[d*64+l+32];
    __syncthreads();
    #pragma unroll
    for(int i=0;i<32;++i) {
        if(i%4==0) start[i/4]={a,b};
        if(i>=28 || i>=c.n) continue;
        if((resets>>i)&1) a=b=0;
        float gate=__shfl(alpha,i,32),key=__shfl(k,i,32);
        a=a*gate+key*sm.u[i*64+l];
        b=b*gate+key*sm.u[i*64+l+32];
    }
    #pragma unroll 1
    for(int base=28;base>=0;base-=4) {
        if(base>=c.n) continue;
        int t=base+tid/64,h=(tid/16)%4;
        if(t<c.n) {
            sm.dv[tid]=y.dv[I64(c.kv(t))*64+tid%64];
            if(h<c.m) stage<float4>(sm.go+tid*4,y.go+I64(c.qh(t,h))*64+(tid%16)*4);
        }
        int tq=base+tid/32,hq=(tid/8)%4;
        if(tid<128 && tq<c.n && hq<c.m)
            sm.q[tid]=x.q[I64(c.qh(tq,hq))*64+d0+tid%8];
        Pair rows[5]={};
        #pragma unroll
        for(int p=0;p<8;++p) if(4*p==base) rows[0]=start[p];
        #pragma unroll
        for(int r=0;r<4;++r) {
            int i=base+r;
            if(i>=c.n) continue;
            bool reset=(resets>>i)&1;
            float gate=__shfl(alpha,i,32),key=__shfl(k,i,32);
            rows[r+1].a=(reset?0.f:rows[r].a)*gate+key*sm.u[i*64+l];
            rows[r+1].b=(reset?0.f:rows[r].b)*gate+key*sm.u[i*64+l+32];
        }
        __syncthreads();
        #pragma unroll
        for(int r=3;r>=0;--r) {
            int i=base+r;
            if(i>=c.n) continue;
            I64 src=I64(c.kv(i))*64;
            bool reset=(resets>>i)&1;
            float gate=__shfl(alpha,i,32),key=__shfl(k,i,32);
            I64 first=I64(c.qh(i,0))*64;
            #pragma unroll
            for(int j=0;j<4;++j) {
                if(j>=c.m) continue;
                int off=(r*4+j)*64+l;
                float gl=sm.go[off],gh=sm.go[off+32],query=sm.q[(r*4+j)*8+w];
                fa+=query*gl; fb+=query*gh;
                float dq=kda_sum(rows[r+1].a*gl+rows[r+1].b*gh);
                if(!l) y.dq[first+j*64+d]=dq;
            }
            for(int j=4;j<c.m;++j) {
                I64 q=first+I64(j)*64;
                float gl=y.go[q+l],gh=y.go[q+l+32],query=x.q[q+d];
                fa+=query*gl; fb+=query*gh;
                float dq=kda_sum(rows[r+1].a*gl+rows[r+1].b*gh);
                if(!l) y.dq[q+d]=dq;
            }
            float va=sm.dv[r*64+l],vb=sm.dv[r*64+l+32];
            float dk=fa*sm.u[i*64+l]+fb*sm.u[i*64+l+32],da=0.f;
            if(reset) {
                fa=fb=0.f;
            } else {
                float pa=rows[r].a,pb=rows[r].b;
                dk-=gate*(va*pa+vb*pb);
                fa-=key*va; fb-=key*vb;
                da=kda_sum(fa*pa+fb*pb);
                fa*=gate; fb*=gate;
            }
            dk=kda_sum(dk);
            if(!l) { y.dk[src+d]=dk; y.da[src+d]=da; }
        }
        __syncthreads();
    }
}
"#;

/// Batches, tokens per batch, query heads and KV groups. HD is fixed at 64.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct AttnShape {
    b: i32,
    t: i32,
    h: i32,
    g: i32,
}

impl AttnShape {
    pub fn new(b: usize, t: usize, h: usize, g: usize) -> Result<Self, String> {
        if b == 0
            || b > 65535
            || t == 0
            || h == 0
            || h > 65535
            || g == 0
            || !h.is_multiple_of(g)
            || t > (i32::MAX as usize - 64) / (b * h)
        {
            return Err("invalid B,T,H,G or overflowing attention grid".into());
        }
        Ok(Self {
            b: b as i32,
            t: t as i32,
            h: h as i32,
            g: g as i32,
        })
    }
    fn grid(self, x: u32, query: bool) -> [u32; 3] {
        [x, if query { self.h } else { self.g } as u32, self.b as u32]
    }
    fn chunks(self) -> u32 {
        (self.t as u32).div_ceil(32)
    }
}

/// Q and O are [B,T,H,64], K and V are [B,T,G,64]. LSE is [B,H,T].
/// IDs must be monotonically nondecreasing within each batch row.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct FlashInputs {
    pub q: *const c_void,
    pub k: *const c_void,
    pub v: *const c_void,
    pub doc_id: *const i32,
    pub out: *mut c_void,
    pub lse: *mut f32,
}

/// dO uses the forward dtype. Delta has LSE shape. All VJPs are FP32.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct FlashGrads {
    pub dout: *const c_void,
    pub delta: *mut f32,
    pub dq: *mut f32,
    pub dk: *mut f32,
    pub dv: *mut f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashDtype {
    F32,
    Bf16,
}

/// Alpha has K shape, beta is [B,T,G]. Adjacent ID changes reset state.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct KdaInputs {
    pub q: *const f32,
    pub k: *const f32,
    pub v: *const f32,
    pub alpha: *const f32,
    pub beta: *const f32,
    pub doc_id: *const i32,
    pub out: *mut f32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct KdaGrads {
    pub dout: *const f32,
    pub dq: *mut f32,
    pub dk: *mut f32,
    pub dv: *mut f32,
    pub d_alpha: *mut f32,
    pub d_beta: *mut f32,
}

/// Includes forward and backward scratch. Zero indicates an invalid shape.
/// Per chunk and group: six 32x64 panels, two 64x64 states, packed L,
/// and one packed A per query head. No padding between records.
pub fn kda_workspace_bytes(b: usize, t: usize, h: usize, g: usize) -> usize {
    if AttnShape::new(b, t, h, g).is_err() {
        return 0;
    }
    b * t.div_ceil(32) * (g * (6 * 2048 + 2 * 4096 + 496) + h * 528) * size_of::<f32>()
}

/// Non-owning forward record. Backward reuses both solve scratch panels.
pub struct KdaForwardCache {
    shape: AttnShape,
    x: KdaInputs,
    buf: *mut f32,
}

struct KdaPlan {
    pairs: HipFunction,
    read: HipFunction,
    cols: HipFunction,
    fwd: HipFunction,
    rev: HipFunction,
    blocks: u32,
    threads: u32,
    tensor_cores: bool,
}

impl KdaPlan {
    fn tc_column_grid(s: AttnShape) -> [u32; 3] {
        s.grid(s.chunks() * 2, false)
    }

    fn scan_grid(&self, s: AttnShape) -> [u32; 3] {
        let narrow = self.tensor_cores && s.b * s.g <= 32;
        s.grid(if narrow { 8 } else { self.blocks }, false)
    }

    fn pair_grid(&self, s: AttnShape) -> ([u32; 3], u32) {
        let (blocks, threads) = if self.tensor_cores {
            (2, 128)
        } else {
            (4, 256)
        };
        (s.grid(s.chunks() * blocks, false), threads)
    }
}

pub struct AttnKernels {
    fwd: [HipFunction; 2],
    prep: HipFunction,
    dq: [HipFunction; 2],
    dkv: [HipFunction; 2],
    solve: HipFunction,
    scans: KdaPlan,
    tc: Option<KdaPlan>,
    du: HipFunction,
    beta: HipFunction,
    _module: HipModule,
}

// HIP copies each by-value C argument while submitting the kernel.
macro_rules! launch {
    ($f:expr,$grid:expr,$threads:expr,$stream:expr,$($arg:ident),+) => {
        $f.launch($grid,[$threads,1,1],0,$stream,
            &mut [$((&raw const $arg).cast_mut().cast::<c_void>()),+])
    };
}

impl AttnKernels {
    pub fn compile(
        hip: &Arc<HipRuntime>,
        hiprtc: &HiprtcCompiler,
        arch: &str,
    ) -> Result<Self, String> {
        let cuda = hip.backend() == crate::dynlib::GpuBackend::Cuda;
        let target = format!("--offload-arch={arch}");
        let image = hiprtc.compile_cached(
            Path::new(".hip_cache"),
            "attn.hip",
            HIP,
            &[&target, "-O3", "-std=c++17"],
        )?;
        let module = hip.load_module_data(&image)?;
        let get = |name: &str| module.function(name);
        Ok(Self {
            fwd: [
                get("flash_gqa_bshd_fwd_f32")?,
                get("flash_gqa_bshd_fwd_bf16")?,
            ],
            prep: get("flash_gqa_bshd_bwd_prep")?,
            dq: [
                get("flash_gqa_bshd_bwd_dq_f32")?,
                get("flash_gqa_bshd_bwd_dq")?,
            ],
            dkv: [
                get("flash_gqa_bshd_bwd_dkdv_f32")?,
                get("flash_gqa_bshd_bwd_dkdv")?,
            ],
            solve: get("kda_solve")?,
            scans: KdaPlan {
                tensor_cores: false,
                cols: get("kda_columns")?,
                read: get("kda_read")?,
                pairs: get("kda_pairs")?,
                fwd: get("kda_forward_scan")?,
                rev: get("kda_reverse_scan")?,
                blocks: if cuda { 8 } else { 16 },
                threads: if cuda { 256 } else { 128 },
            },
            tc: if cuda {
                Some(KdaPlan {
                    tensor_cores: true,
                    cols: get("kda_columns_tc")?,
                    read: get("kda_read_tc")?,
                    pairs: get("kda_pairs_tc")?,
                    fwd: get("kda_forward_scan_tc")?,
                    rev: get("kda_reverse_scan_tc")?,
                    blocks: 4,
                    threads: 128,
                })
            } else {
                None
            },
            du: get("kda_du_solve")?,
            beta: get("kda_beta")?,
            _module: module,
        })
    }

    /// # Safety
    /// All pointers must address live device tensors of the specified shapes
    /// and dtype on this device. Outputs must be exclusive through completion.
    pub unsafe fn flash_gqa_bshd_fwd(
        &self,
        stream: &HipStream,
        s: AttnShape,
        dtype: FlashDtype,
        x: FlashInputs,
    ) -> Result<(), String> {
        let bf = dtype == FlashDtype::Bf16;
        let blocks = (s.t as u32).div_ceil(if bf { 64 } else { 4 });
        unsafe {
            launch!(
                self.fwd[bf as usize],
                s.grid(blocks, true),
                128,
                stream,
                s,
                x
            )
        }
    }

    /// Computes delta, dQ and grouped dK/dV in stream order.
    /// # Safety
    /// Use the same live inputs, outputs and dtype as forward. Gradients must
    /// be disjoint device tensors. With accum_kv=1 initialize dK and dV first
    /// and serialize shared KV writers on the stream.
    pub unsafe fn flash_gqa_bshd_bwd(
        &self,
        stream: &HipStream,
        s: AttnShape,
        dtype: FlashDtype,
        x: FlashInputs,
        y: FlashGrads,
        accum_kv: i32,
    ) -> Result<(), String> {
        if !matches!(accum_kv, 0 | 1) {
            return Err("accum_kv must be 0 or 1".into());
        }
        let bf = i32::from(dtype == FlashDtype::Bf16);
        let blocks = (s.t as u32).div_ceil(if bf != 0 { 64 } else { 4 });
        unsafe {
            launch!(
                self.prep,
                s.grid((s.t as u32).div_ceil(4), true),
                128,
                stream,
                s,
                x,
                y,
                bf
            )?;
            launch!(
                self.dq[bf as usize],
                s.grid(blocks, true),
                128,
                stream,
                s,
                x,
                y
            )?;
            launch!(
                self.dkv[bf as usize],
                s.grid(blocks, false),
                128,
                stream,
                s,
                x,
                y,
                accum_kv
            )
        }
    }

    /// Pass the pointer and byte count of a GpuArena allocation.
    /// # Safety
    /// All tensors must be valid FP32 device arrays (i32 for IDs). Keep the
    /// inputs and exclusive workspace intact until backward completes.
    pub unsafe fn kda_fwd(
        &self,
        stream: &HipStream,
        s: AttnShape,
        x: KdaInputs,
        workspace: *mut c_void,
        bytes: usize,
    ) -> Result<KdaForwardCache, String> {
        unsafe { self.kda_fwd_with(stream, s, x, workspace, bytes, &self.scans) }
    }

    /// Use TF32 matrix products on SM80+ with FP32 state and accumulation.
    /// HIP delegates to [`Self::kda_fwd`].
    /// # Safety
    /// The requirements of [`Self::kda_fwd`] apply.
    pub unsafe fn kda_fwd_tc(
        &self,
        stream: &HipStream,
        s: AttnShape,
        x: KdaInputs,
        workspace: *mut c_void,
        bytes: usize,
    ) -> Result<KdaForwardCache, String> {
        unsafe {
            match &self.tc {
                Some(scans) => self.kda_fwd_with(stream, s, x, workspace, bytes, scans),
                None => self.kda_fwd(stream, s, x, workspace, bytes),
            }
        }
    }

    unsafe fn kda_fwd_with(
        &self,
        stream: &HipStream,
        s: AttnShape,
        x: KdaInputs,
        workspace: *mut c_void,
        bytes: usize,
        scans: &KdaPlan,
    ) -> Result<KdaForwardCache, String> {
        let needed = kda_workspace_bytes(s.b as usize, s.t as usize, s.h as usize, s.g as usize);
        let buf = workspace.cast::<f32>();
        if bytes < needed || buf.is_null() || !buf.is_aligned() {
            return Err(format!(
                "KDA requires {needed} bytes of aligned device workspace"
            ));
        }
        let n = s.chunks();
        unsafe {
            let (grid, threads) = scans.pair_grid(s);
            launch!(scans.pairs, grid, threads, stream, s, x, buf)?;
            launch!(self.solve, s.grid(n, false), 64, stream, s, x, buf)?;
            launch!(
                scans.fwd,
                scans.scan_grid(s),
                scans.threads,
                stream,
                s,
                x,
                buf
            )?;
            launch!(scans.read, s.grid(n, false), 256, stream, s, x, buf)?;
        }
        Ok(KdaForwardCache { shape: s, x, buf })
    }

    /// # Safety
    /// The cache must refer to the completed or stream-ordered forward.
    /// Supply disjoint gradient buffers matching the forward tensors.
    pub unsafe fn kda_bwd(
        &self,
        stream: &HipStream,
        cache: &mut KdaForwardCache,
        y: KdaGrads,
    ) -> Result<(), String> {
        unsafe { self.kda_bwd_with(stream, cache, y, &self.scans) }
    }

    /// Use TF32 matrix products on SM80+ with FP32 state and accumulation.
    /// HIP delegates to [`Self::kda_bwd`].
    /// # Safety
    /// The requirements of [`Self::kda_bwd`] apply.
    pub unsafe fn kda_bwd_tc(
        &self,
        stream: &HipStream,
        cache: &mut KdaForwardCache,
        y: KdaGrads,
    ) -> Result<(), String> {
        unsafe {
            match &self.tc {
                Some(scans) => self.kda_bwd_with(stream, cache, y, scans),
                None => self.kda_bwd(stream, cache, y),
            }
        }
    }

    unsafe fn kda_bwd_with(
        &self,
        stream: &HipStream,
        cache: &mut KdaForwardCache,
        y: KdaGrads,
        scans: &KdaPlan,
    ) -> Result<(), String> {
        let (s, x, buf) = (cache.shape, cache.x, cache.buf);
        let n = s.chunks();
        unsafe {
            launch!(self.du, s.grid(n, false), 64, stream, s, x, buf, y)?;
            launch!(
                scans.rev,
                scans.scan_grid(s),
                scans.threads,
                stream,
                s,
                x,
                buf,
                y
            )?;
            launch!(self.beta, s.grid(n, false), 256, stream, s, x, buf, y)?;
            if scans.tensor_cores && s.h / s.g <= 4 {
                launch!(
                    scans.cols,
                    KdaPlan::tc_column_grid(s),
                    256,
                    stream,
                    s,
                    x,
                    buf,
                    y
                )
            } else {
                launch!(
                    self.scans.cols,
                    s.grid(n * 8, false),
                    256,
                    stream,
                    s,
                    x,
                    buf,
                    y
                )
            }
        }
    }
}

// Independent host oracles: dense softmax and literal recurrent state.
// Keep these available outside cfg(test) for the opt-in device verifier.
#[derive(Clone)]
struct Case {
    b: usize,
    t: usize,
    h: usize,
    g: usize,
    doc: Vec<i32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    go: Vec<f32>,
}

fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        0x7fc0
    } else {
        (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }
}
fn widen(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

impl Case {
    fn new(b: usize, t: usize, h: usize, g: usize) -> Self {
        let mut seed = 17u32;
        let mut values = |n: usize, amp: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 8) as f32 / 8388608.0 - 1.0) * amp
                })
                .collect()
        };
        let nq = b * t * h * 64;
        let nk = b * t * g * 64;
        let q = values(nq, 0.2);
        let k = values(nk, 0.2);
        let v = values(nk, 0.3);
        let go = values(nq, 0.08);
        let alpha = values(nk, 0.08)
            .into_iter()
            .enumerate()
            .map(|(i, a)| match i % 67 {
                0 => 0.,
                1 => 1.,
                _ => 0.91 + a,
            })
            .collect();
        let beta = values(nk / 64, 0.95).into_iter().map(|v| 1. + v).collect();
        let doc = (0..b * t)
            .map(|i| {
                let cuts = if (i / t).is_multiple_of(2) {
                    [2, 5, 39, 40]
                } else {
                    [15, 31, 32, 65]
                };
                cuts.iter().filter(|&&k| k <= i % t).count() as i32
            })
            .collect();
        Self {
            b,
            t,
            h,
            g,
            doc,
            q,
            k,
            v,
            alpha,
            beta,
            go,
        }
    }
    fn round_inputs(&mut self) {
        for data in [&mut self.q, &mut self.k, &mut self.v, &mut self.go] {
            for x in data {
                *x = widen(bf16(*x));
            }
        }
    }
    fn reset(&self, i: usize) -> bool {
        i.is_multiple_of(self.t) || self.doc[i] != self.doc[i - 1]
    }
    fn isolated(&self, cut: usize, boundaries: &[usize]) -> (Self, Self) {
        assert!(boundaries.contains(&cut));
        let mut a = self.clone();
        for b in 0..self.b {
            let start = b * self.t;
            for (t, id) in a.doc[start..start + self.t].iter_mut().enumerate() {
                *id = boundaries.partition_point(|&edge| edge <= t) as i32;
            }
            a.go[start * self.h * 64..(start + cut) * self.h * 64].fill(0.);
        }
        let mut z = a.clone();
        for b in 0..self.b {
            let lo = b * self.t;
            for (arr, width) in [
                (&mut z.q, self.h * 64),
                (&mut z.k, self.g * 64),
                (&mut z.v, self.g * 64),
            ] {
                for x in &mut arr[lo * width..(lo + cut) * width] {
                    *x = -*x;
                }
            }
            z.alpha[lo * self.g * 64..(lo + cut) * self.g * 64].fill(0.);
            for x in &mut z.beta[lo * self.g..(lo + cut) * self.g] {
                *x = 2. - *x;
            }
        }
        (a, z)
    }
}

// Keep every other boundary intact when perturbing a packed prefix.
fn isolation_cases() -> impl Iterator<Item = (Case, Case, usize)> {
    let single = Case::new(2, 99, 2, 1);
    let packed = Case::new(1, 73, 4, 1);
    let cuts = [7, 19, 41];
    [1, 15, 31, 32, 33, 65]
        .into_iter()
        .map(move |cut| {
            let (a, b) = single.isolated(cut, &[cut]);
            (a, b, cut)
        })
        .chain(cuts.into_iter().map(move |cut| {
            let (a, b) = packed.isolated(cut, &cuts);
            (a, b, cut)
        }))
}

#[derive(Clone)]
struct ResultSet {
    out: Vec<f32>,
    dq: Vec<f32>,
    dk: Vec<f32>,
    dv: Vec<f32>,
    da: Vec<f32>,
    db: Vec<f32>,
    lse: Vec<f32>,
    delta: Vec<f32>,
}
impl ResultSet {
    fn zeros(x: &Case, kda: bool) -> Self {
        let nq = x.q.len();
        let nk = x.k.len();
        let gates = if kda { nk } else { 0 };
        let stats = if kda { 0 } else { nq / 64 };
        Self {
            out: vec![0.; nq],
            dq: vec![0.; nq],
            dk: vec![0.; nk],
            dv: vec![0.; nk],
            da: vec![0.; gates],
            db: vec![0.; gates / 64],
            lse: vec![0.; stats],
            delta: vec![0.; stats],
        }
    }
    fn fields(&self) -> [(&'static str, &[f32]); 8] {
        [
            ("out", &self.out),
            ("dq", &self.dq),
            ("dk", &self.dk),
            ("dv", &self.dv),
            ("d_alpha", &self.da),
            ("d_beta", &self.db),
            ("lse", &self.lse),
            ("delta", &self.delta),
        ]
    }
    fn compare(&self, want: &Self, tol: f32) -> Result<f32, String> {
        let mut max = 0f32;
        for ((name, a), (_, b)) in self.fields().into_iter().zip(want.fields()) {
            if a.len() != b.len() {
                return Err(format!("{name} length mismatch"));
            }
            for (i, (&v, &w)) in a.iter().zip(b).enumerate() {
                let diff = (v - w).abs();
                if !diff.is_finite() || diff >= tol {
                    return Err(format!("{name}[{i}] got {v}, expected {w}, error {diff:e}"));
                }
                max = max.max(diff);
            }
        }
        Ok(max)
    }
    fn isolation(&self, other: &Self, x: &Case, cut: usize) -> Result<(), String> {
        for ((name, a), (_, b)) in self.fields().into_iter().zip(other.fields()) {
            let stat = matches!(name, "lse" | "delta");
            let width = a.len() / (x.b * x.t);
            for (i, (&v, &w)) in a.iter().zip(b).enumerate() {
                let t = if stat { i % x.t } else { i / width % x.t };
                if !v.is_finite()
                    || !w.is_finite()
                    || (t >= cut && v != w)
                    || (t < cut && !matches!(name, "out" | "lse") && (v != 0. || w != 0.))
                {
                    return Err(format!("{name}[{i}] cross-BOS leak at {cut}: {v}, {w}"));
                }
            }
        }
        Ok(())
    }
}

// Poison only one side at a time. Compare all unaffected rows against
// the clean execution, including the transposed [B,H,T] Flash statistics.
fn check_rows(
    x: &Case,
    clean: &ResultSet,
    poisoned: &ResultSet,
    keep: impl Fn(&str, usize) -> bool,
    tol: f32,
) -> Result<(), String> {
    for ((name, a), (_, b)) in clean.fields().into_iter().zip(poisoned.fields()) {
        if a.len() != b.len() {
            return Err(format!("{name} length mismatch"));
        }
        let width = a.len() / (x.b * x.t);
        for (i, (&v, &w)) in a.iter().zip(b).enumerate() {
            let t = if matches!(name, "lse" | "delta") {
                i % x.t
            } else {
                i / width % x.t
            };
            if keep(name, t) && (!v.is_finite() || !w.is_finite() || (v - w).abs() > tol) {
                return Err(format!("{name}[{i}] at token {t}: clean {v}, poisoned {w}"));
            }
        }
    }
    Ok(())
}

fn poison_shapes() -> impl Iterator<Item = (usize, usize)> {
    // Aligned and partial scans, including a document spanning chunks
    // before and after the cut. The final case has multiple internal BOS.
    [
        (2, 1),
        (69, 15),
        (96, 16),
        (96, 31),
        (96, 32),
        (69, 63),
        (96, 64),
        (73, 41),
    ]
    .into_iter()
}

fn packed_case(t: usize, cut: usize, heads: usize) -> Case {
    let mut x = Case::new(1, t, heads, 1);
    let edges: &[usize] = if cut == 41 {
        &[7, 19, 41, 46, 65]
    } else {
        std::slice::from_ref(&cut)
    };
    for (i, id) in x.doc.iter_mut().enumerate() {
        *id = edges.partition_point(|&edge| edge <= i) as i32;
    }
    x
}

fn poison_cases() -> impl Iterator<Item = (Case, usize)> {
    poison_shapes().map(|(t, cut)| {
        let mut x = packed_case(t, cut, 2);
        x.round_inputs();
        (x, cut)
    })
}

// Run the same full-width parity and nonfinite cases in software and on CUDA.
fn verify_tc(run: impl Fn(&Case) -> Result<ResultSet, String>) -> Result<f32, String> {
    let mut worst = 0f32;
    for m in [1, 2, 3, 4, 6] {
        for t in [17, 32, 64, 97, 128] {
            let mut x = Case::new(1, t, m, 1);
            // Exercise carry through full chunks and the one-token tail.
            x.doc.fill(0);
            worst = worst.max(run(&x)?.compare(&kda_reference(&x), 2.5e-3)?);
            // Long runs of tiny and zero gates force products to underflow.
            for (i, a) in x.alpha.iter_mut().enumerate() {
                if i % 64 < 32 {
                    *a = if i % 64 < 16 { 0. } else { 1e-4 };
                }
            }
            worst = worst.max(run(&x)?.compare(&kda_reference(&x), 2.5e-3)?);
        }
        for (t, cut) in
            poison_shapes().chain([(17, 15), (32, 16), (64, 31), (97, 32), (128, 63), (128, 64)])
        {
            let mut packed = packed_case(t, cut, m);
            worst = worst.max(run(&packed)?.compare(&kda_reference(&packed), 2.5e-3)?);
            check_poison(&packed, cut, &run)?;
            for (i, a) in packed.alpha.iter_mut().enumerate() {
                if i % 64 < 8 {
                    *a = if i % 64 < 4 { 0. } else { 1e-4 };
                }
            }
            worst = worst.max(run(&packed)?.compare(&kda_reference(&packed), 2.5e-3)?);
            check_poison(&packed, cut, &run)?;
        }
    }
    Ok(worst)
}

fn check_poison(
    x: &Case,
    cut: usize,
    run: impl Fn(&Case) -> Result<ResultSet, String>,
) -> Result<(), String> {
    let clean = run(x)?;
    for prefix in [true, false] {
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut z = x.clone();
            for (data, width) in [
                (&mut z.q, x.h * 64),
                (&mut z.k, x.g * 64),
                (&mut z.v, x.g * 64),
                (&mut z.go, x.h * 64),
                (&mut z.alpha, x.g * 64),
                (&mut z.beta, x.g),
            ] {
                for batch in data.chunks_exact_mut(x.t * width) {
                    let (left, right) = batch.split_at_mut(cut * width);
                    if prefix { left } else { right }.fill(poison);
                }
            }
            check_rows(x, &clean, &run(&z)?, |_, t| (t < cut) != prefix, 0.)
                .map_err(|e| format!("BOS {cut}, prefix={prefix}, {poison}: {e}"))?;
        }
    }
    Ok(())
}

// A future K/V cannot affect earlier queries, while a past dO cannot
// affect later KV gradients. Test both uniform and mixed diagonal tiles.
fn check_causal_poison(run: impl Fn(&Case) -> Result<ResultSet, String>) -> Result<(), String> {
    let mut x = Case::new(1, 69, 2, 1);
    x.doc.fill(0);
    x.doc[37..].fill(1);
    x.round_inputs();
    let clean = run(&x)?;
    for cut in [7, 15, 16, 31, 32, 43, 63, 64] {
        let mut future = x.clone();
        future.v[cut * 64] = f32::INFINITY;
        future.k[cut * 64 + 1] = f32::NAN;
        check_rows(
            &x,
            &clean,
            &run(&future)?,
            |name, t| t < cut && matches!(name, "out" | "lse" | "delta" | "dq"),
            1e-5,
        )
        .map_err(|e| format!("future KV {cut}: {e}"))?;
        let mut past = x.clone();
        past.go[(cut - 1) * x.h * 64] = f32::INFINITY;
        past.q[(cut - 1) * x.h * 64 + 1] = f32::NAN;
        check_rows(
            &x,
            &clean,
            &run(&past)?,
            |name, t| t >= cut && matches!(name, "dk" | "dv"),
            1e-5,
        )
        .map_err(|e| format!("past query {cut}: {e}"))?;
    }
    Ok(())
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x[..64].iter().zip(y).map(|(a, b)| a * b).sum()
}

fn flash_reference(x: &Case, prior: Option<&ResultSet>) -> ResultSet {
    let mut y = ResultSet::zeros(x, false);
    if let Some(old) = prior {
        y.dk.copy_from_slice(&old.dk);
        y.dv.copy_from_slice(&old.dv);
    }
    let mut p = vec![0.; x.t];
    let mut base = 0;
    for i in 0..x.b * x.t {
        if x.reset(i) {
            base = i;
        }
        // Every score, value and gradient MAC uses this same causal
        // segment. A zero probability cannot mask a nonfinite operand.
        for h in 0..x.h {
            let q = (i * x.h + h) * 64;
            let stat = (i / x.t * x.h + h) * x.t + i % x.t;
            let kv = |j: usize| (j * x.g + h / (x.h / x.g)) * 64;
            let mut max = f32::NEG_INFINITY;
            for j in base..=i {
                let s = 0.125 * dot(&x.q[q..], &x.k[kv(j)..]);
                p[j - base] = s;
                max = max.max(s);
            }
            let mut sum = 0.;
            for s in &mut p[..=i - base] {
                *s = (*s - max).exp();
                sum += *s
            }
            y.lse[stat] = max + sum.ln();
            for j in base..=i {
                p[j - base] /= sum;
                let k = kv(j);
                for d in 0..64 {
                    y.out[q + d] += p[j - base] * x.v[k + d]
                }
            }
            let delta = dot(&x.go[q..], &y.out[q..]);
            y.delta[stat] = delta;
            for j in base..=i {
                let k = kv(j);
                let prob = p[j - base];
                let ds = 0.125 * prob * (dot(&x.go[q..], &x.v[k..]) - delta);
                for d in 0..64 {
                    y.dq[q + d] += ds * x.k[k + d];
                    y.dk[k + d] += ds * x.q[q + d];
                    y.dv[k + d] += prob * x.go[q + d];
                }
            }
        }
    }
    y
}

// State [value,key]. Save each step explicitly, independent of the WY cache.
fn kda_reference(x: &Case) -> ResultSet {
    let mut y = ResultSet::zeros(x, true);
    let mut history = vec![0.; (x.t + 1) * 4096];
    let mut ds = vec![0.; 4096];
    let mut err = vec![0.; x.t * 64];
    let m = x.h / x.g;
    for b in 0..x.b {
        for g in 0..x.g {
            ds.fill(0.);
            for t in 0..x.t {
                let i = b * x.t + t;
                let k = (i * x.g + g) * 64;
                let reset = x.reset(i);
                let (past, cur) = history.split_at_mut((t + 1) * 4096);
                let prev = &past[t * 4096..];
                for f in 0..64 {
                    let a = f * 64;
                    for d in 0..64 {
                        cur[a + d] = if reset {
                            0.
                        } else {
                            prev[a + d] * x.alpha[k + d]
                        };
                    }
                    let e = x.v[k + f] - dot(&cur[a..], &x.k[k..]);
                    err[t * 64 + f] = e;
                    let u = x.beta[k / 64] * e;
                    for d in 0..64 {
                        cur[a + d] += u * x.k[k + d]
                    }
                    for head in 0..m {
                        let q = k * m + head * 64;
                        y.out[q + f] = dot(&cur[a..], &x.q[q..]);
                    }
                }
            }
            for t in (0..x.t).rev() {
                let i = b * x.t + t;
                let k = (i * x.g + g) * 64;
                let reset = x.reset(i);
                let prev = &history[t * 4096..];
                let cur = &prev[4096..];
                for f in 0..64 {
                    let a = f * 64;
                    for head in 0..m {
                        let q = k * m + head * 64;
                        let go = x.go[q + f];
                        for d in 0..64 {
                            y.dq[q + d] += cur[a + d] * go;
                            ds[a + d] += x.q[q + d] * go;
                        }
                    }
                    let du = dot(&ds[a..], &x.k[k..]);
                    let e = err[t * 64 + f];
                    let u = x.beta[k / 64] * e;
                    y.db[k / 64] += e * du;
                    let dv = du * x.beta[k / 64];
                    y.dv[k + f] = dv;
                    for d in 0..64 {
                        if reset {
                            y.dk[k + d] += ds[a + d] * u;
                            ds[a + d] = 0.;
                        } else {
                            let old = prev[a + d];
                            y.dk[k + d] += ds[a + d] * u - dv * old * x.alpha[k + d];
                            let dp = ds[a + d] - dv * x.k[k + d];
                            y.da[k + d] += dp * old;
                            ds[a + d] = dp * x.alpha[k + d];
                        }
                    }
                }
            }
        }
    }
    y
}

fn upload<T: Copy>(hip: &Arc<HipRuntime>, data: &[T]) -> Result<HipBuffer<T>, String> {
    let mut device = hip.alloc(data.len())?;
    device.copy_from_host(data)?;
    Ok(device)
}
fn download<T: Copy + Default>(device: &HipBuffer<T>) -> Result<Vec<T>, String> {
    let mut data = vec![T::default(); device.len()];
    device.copy_to_host(&mut data)?;
    Ok(data)
}

trait Storage: Copy + Default {
    const DTYPE: FlashDtype;
    fn pack(x: f32) -> Self;
    fn unpack(self) -> f32;
}
impl Storage for f32 {
    const DTYPE: FlashDtype = FlashDtype::F32;
    fn pack(x: f32) -> Self {
        x
    }
    fn unpack(self) -> f32 {
        self
    }
}
impl Storage for u16 {
    const DTYPE: FlashDtype = FlashDtype::Bf16;
    fn pack(x: f32) -> Self {
        bf16(x)
    }
    fn unpack(self) -> f32 {
        widen(self)
    }
}

struct Verifier<'a> {
    hip: &'a Arc<HipRuntime>,
    stream: &'a HipStream,
    kernels: AttnKernels,
}

impl Verifier<'_> {
    fn flash<T: Storage>(&self, c: &Case, check_add: bool) -> Result<(ResultSet, f32), String> {
        self.run_flash::<T>(c, check_add, true)
    }

    fn run_flash<T: Storage>(
        &self,
        c: &Case,
        check_add: bool,
        validate_all: bool,
    ) -> Result<(ResultSet, f32), String> {
        let s = AttnShape::new(c.b, c.t, c.h, c.g)?;
        let hip = self.hip;
        let send =
            |data: &[f32]| upload(hip, &data.iter().copied().map(T::pack).collect::<Vec<_>>());
        let q = send(&c.q)?;
        let k = send(&c.k)?;
        let v = send(&c.v)?;
        let go = send(&c.go)?;
        let doc = upload(hip, &c.doc)?;
        let blank = |len| upload(hip, &vec![f32::NAN; len]);
        let mut out = send(&vec![f32::NAN; c.q.len()])?;
        let mut lse = blank(c.q.len() / 64)?;
        let mut delta = blank(c.q.len() / 64)?;
        let mut dq = blank(c.q.len())?;
        let mut dk = blank(c.k.len())?;
        let mut dv = blank(c.v.len())?;
        let x = FlashInputs {
            q: q.as_void_ptr(),
            k: k.as_void_ptr(),
            v: v.as_void_ptr(),
            doc_id: doc.as_ptr(),
            out: out.as_mut_void_ptr(),
            lse: lse.as_mut_ptr(),
        };
        let y = FlashGrads {
            dout: go.as_void_ptr(),
            delta: delta.as_mut_ptr(),
            dq: dq.as_mut_ptr(),
            dk: dk.as_mut_ptr(),
            dv: dv.as_mut_ptr(),
        };
        // SAFETY: all allocations above are disjoint, shaped by this case
        // and kept alive across the launches and stream synchronization.
        unsafe {
            self.kernels
                .flash_gqa_bshd_fwd(self.stream, s, T::DTYPE, x)?;
            self.kernels
                .flash_gqa_bshd_bwd(self.stream, s, T::DTYPE, x, y, 0)?;
        }
        self.stream.synchronize()?;
        let got = ResultSet {
            out: download(&out)?.into_iter().map(T::unpack).collect(),
            dq: download(&dq)?,
            dk: download(&dk)?,
            dv: download(&dv)?,
            da: vec![],
            db: vec![],
            lse: download(&lse)?,
            delta: download(&delta)?,
        };
        if !validate_all {
            return Ok((got, 0.));
        }
        let tol = if T::DTYPE == FlashDtype::F32 {
            1e-5
        } else {
            5e-3
        };
        let want = flash_reference(c, None);
        let mut max = got.compare(&want, tol)?;
        if check_add {
            // A second consumer must preserve previous KV contributions.
            unsafe {
                self.kernels
                    .flash_gqa_bshd_bwd(self.stream, s, T::DTYPE, x, y, 1)?;
            }
            self.stream.synchronize()?;
            let mut sum = got.clone();
            sum.dk = download(&dk)?;
            sum.dv = download(&dv)?;
            sum.dq = download(&dq)?;
            max = max.max(sum.compare(&flash_reference(c, Some(&want)), tol)?);
        }
        Ok((got, max))
    }

    fn kda(&self, c: &Case) -> Result<(ResultSet, f32), String> {
        let got = self.run_kda(c, false)?;
        let max = got.compare(&kda_reference(c), 1e-6)?;
        Ok((got, max))
    }

    fn run_kda(&self, c: &Case, tc: bool) -> Result<ResultSet, String> {
        let s = AttnShape::new(c.b, c.t, c.h, c.g)?;
        let hip = self.hip;
        let q = upload(hip, &c.q)?;
        let k = upload(hip, &c.k)?;
        let v = upload(hip, &c.v)?;
        let alpha = upload(hip, &c.alpha)?;
        let beta = upload(hip, &c.beta)?;
        let go = upload(hip, &c.go)?;
        let doc = upload(hip, &c.doc)?;
        let blank = |len| upload(hip, &vec![f32::NAN; len]);
        let mut out = blank(c.q.len())?;
        let mut dq = blank(c.q.len())?;
        let mut dk = blank(c.k.len())?;
        let mut dv = blank(c.v.len())?;
        let mut da = blank(c.alpha.len())?;
        let mut db = blank(c.beta.len())?;
        let mut storage = hip.alloc::<u8>(kda_workspace_bytes(c.b, c.t, c.h, c.g))?;
        let x = KdaInputs {
            q: q.as_ptr(),
            k: k.as_ptr(),
            v: v.as_ptr(),
            doc_id: doc.as_ptr(),
            alpha: alpha.as_ptr(),
            beta: beta.as_ptr(),
            out: out.as_mut_ptr(),
        };
        let y = KdaGrads {
            dout: go.as_ptr(),
            dq: dq.as_mut_ptr(),
            dk: dk.as_mut_ptr(),
            dv: dv.as_mut_ptr(),
            d_alpha: da.as_mut_ptr(),
            d_beta: db.as_mut_ptr(),
        };
        // SAFETY: the arena substitute and all tensors are distinct live buffers.
        unsafe {
            let buf = storage.as_mut_void_ptr();
            let bytes = storage.nbytes();
            if tc {
                let mut cache = self.kernels.kda_fwd_tc(self.stream, s, x, buf, bytes)?;
                self.kernels.kda_bwd_tc(self.stream, &mut cache, y)?;
            } else {
                let mut cache = self.kernels.kda_fwd(self.stream, s, x, buf, bytes)?;
                self.kernels.kda_bwd(self.stream, &mut cache, y)?;
            }
        }
        self.stream.synchronize()?;
        let got = ResultSet {
            out: download(&out)?,
            dq: download(&dq)?,
            dk: download(&dk)?,
            dv: download(&dv)?,
            da: download(&da)?,
            db: download(&db)?,
            lse: vec![],
            delta: vec![],
        };
        for i in 0..c.b * c.t {
            if c.reset(i)
                && got.da[i * c.g * 64..(i + 1) * c.g * 64]
                    .iter()
                    .any(|&a| a != 0.)
            {
                return Err(format!("nonzero BOS gate gradient at {i}"));
            }
        }
        Ok(got)
    }
}

/// Opt-in live qualification outside graph capture. Returns worst absolute
/// errors. BF16 is compared with FP32 math on the exact stored inputs.
pub fn verify_attn_kernels_gpu(
    hip: &Arc<HipRuntime>,
    hiprtc: &HiprtcCompiler,
    stream: &HipStream,
    arch: &str,
) -> Result<String, String> {
    let test = Verifier {
        hip,
        stream,
        kernels: AttnKernels::compile(hip, hiprtc, arch)?,
    };
    let (mut fp, mut bf, mut kd) = (0f32, 0f32, 0f32);
    // Exercise every specialized reverse scan across a chunk boundary.
    for (h, g) in [(4, 2), (12, 4)] {
        kd = kd.max(test.kda(&Case::new(2, 64, h, g))?.1);
    }
    // Include four-head scans and a group spanning two head tiles.
    for (t, h, g) in [
        (1, 2, 1),
        (32, 4, 2),
        (35, 5, 1),
        (64, 8, 2),
        (67, 8, 2),
        (73, 12, 4),
    ] {
        let mut x = Case::new(2, t, h, g);
        fp = fp.max(test.flash::<f32>(&x, true)?.1);
        // A recurrent ID still starts a fresh segment in KDA.
        let mut recurrent = x.clone();
        for id in &mut recurrent.doc {
            *id %= 2;
        }
        kd = kd.max(test.kda(&recurrent)?.1);
        x.round_inputs();
        bf = bf.max(test.flash::<u16>(&x, true)?.1);
    }
    for (mut a, mut b, cut) in isolation_cases() {
        let check = |left: (ResultSet, f32),
                     right: (ResultSet, f32),
                     case: &Case,
                     max: &mut f32|
         -> Result<(), String> {
            *max = max.max(left.1).max(right.1);
            left.0.isolation(&right.0, case, cut)
        };
        check(
            test.flash::<f32>(&a, false)?,
            test.flash::<f32>(&b, false)?,
            &a,
            &mut fp,
        )
        .map_err(|e| format!("flash_f32: {e}"))?;
        check(test.kda(&a)?, test.kda(&b)?, &a, &mut kd).map_err(|e| format!("kda: {e}"))?;
        a.round_inputs();
        b.round_inputs();
        check(
            test.flash::<u16>(&a, false)?,
            test.flash::<u16>(&b, false)?,
            &a,
            &mut bf,
        )
        .map_err(|e| format!("flash_bf16: {e}"))?;
    }
    let f32_run = |x: &Case| test.run_flash::<f32>(x, false, false).map(|p| p.0);
    let bf16_run = |x: &Case| test.run_flash::<u16>(x, false, false).map(|p| p.0);
    for (x, cut) in poison_cases() {
        check_poison(&x, cut, f32_run).map_err(|e| format!("flash_f32: {e}"))?;
        check_poison(&x, cut, bf16_run).map_err(|e| format!("flash_bf16: {e}"))?;
        check_poison(&x, cut, |z| test.run_kda(z, false)).map_err(|e| format!("kda: {e}"))?;
    }
    check_causal_poison(f32_run)?;
    check_causal_poison(bf16_run)?;
    let tc = if test.kernels.tc.is_some() {
        let mut max = verify_tc(|x| test.run_kda(x, true)).map_err(|e| format!("kda_tc: {e}"))?;
        // Also check batch/group strides and recurrent IDs in the device code.
        let mut x = Case::new(2, 97, 8, 2);
        for id in &mut x.doc {
            *id %= 2;
        }
        max = max.max(
            test.run_kda(&x, true)?
                .compare(&kda_reference(&x), 2.5e-3)?,
        );
        // B*G > 32 selects the 16-value scan grid.
        let mut wide = Case::new(17, 65, 8, 2);
        wide.doc.fill(0);
        max = max.max(
            test.run_kda(&wide, true)?
                .compare(&kda_reference(&wide), 2.5e-3)?,
        );
        // The odd last head reads page zero just before the next RHS.
        // Exercise that handoff on the wide grid and skip a BOS update.
        let mut odd = Case::new(17, 101, 6, 2);
        for row in odd.doc.chunks_exact_mut(odd.t) {
            row[..32].fill(0);
            row[32..].fill(1);
        }
        max = max.max(
            test.run_kda(&odd, true)?
                .compare(&kda_reference(&odd), 2.5e-3)?,
        );
        format!(", KDA TF32 {max:.3e}")
    } else {
        String::new()
    };
    Ok(format!(
        "FlashGQA FP32 {fp:.3e}, BF16 {bf:.3e}, KDA FP32 {kd:.3e}{tc}, Shared KV passed, cross-BOS leak 0.00e0"
    ))
}

/// Time every individual FlashGQA (BF16) and Kimi KDA sub-kernel at Kora-150M 4K (B=16 CUDA, B=2 HIP, H=8, G=2).
pub fn profile_attn_150m(
    hip: &Arc<HipRuntime>,
    hiprtc: &HiprtcCompiler,
    stream: &HipStream,
    arch: &str,
) -> Result<String, String> {
    let k = AttnKernels::compile(hip, hiprtc, arch)?;
    let (b, t, h, g) = if hip.backend() == crate::dynlib::GpuBackend::Cuda {
        (16usize, 4096usize, 8usize, 2usize)
    } else {
        (2usize, 4096usize, 8usize, 2usize)
    };
    let s = AttnShape::new(b, t, h, g)?;
    let m = b * t;
    let nq = m * h * 64;
    let nk = m * g * 64;
    let mut doc_cpu = vec![0i32; m];
    for bi in 0..b {
        for ti in 0..t {
            // Realistic ~1024-token documents packed into 4096 context
            doc_cpu[bi * t + ti] = (ti / 1024) as i32;
        }
    }
    let mut doc = hip.alloc::<i32>(m)?;
    doc.copy_from_host(&doc_cpu)?;
    let mut q_bf = hip.alloc::<u16>(nq)?;
    let mut k_bf = hip.alloc::<u16>(nk)?;
    let mut v_bf = hip.alloc::<u16>(nk)?;
    let mut o_bf = hip.alloc::<u16>(nq)?;
    let mut go_bf = hip.alloc::<u16>(nq)?;
    q_bf.zero_async(stream)?;
    k_bf.zero_async(stream)?;
    v_bf.zero_async(stream)?;
    o_bf.zero_async(stream)?;
    go_bf.zero_async(stream)?;
    let mut lse = hip.alloc::<f32>(m * h)?;
    let mut delta = hip.alloc::<f32>(m * h)?;
    let mut dq = hip.alloc::<f32>(nq)?;
    let mut dk = hip.alloc::<f32>(nk)?;
    let mut dv = hip.alloc::<f32>(nk)?;
    lse.zero_async(stream)?;
    delta.zero_async(stream)?;

    let flash_x = FlashInputs {
        q: q_bf.as_void_ptr(),
        k: k_bf.as_void_ptr(),
        v: v_bf.as_void_ptr(),
        doc_id: doc.as_ptr(),
        out: o_bf.as_mut_void_ptr(),
        lse: lse.as_mut_ptr(),
    };
    let flash_y = FlashGrads {
        dout: go_bf.as_void_ptr(),
        delta: delta.as_mut_ptr(),
        dq: dq.as_mut_ptr(),
        dk: dk.as_mut_ptr(),
        dv: dv.as_mut_ptr(),
    };

    let e0 = hip.create_event()?;
    let e1 = hip.create_event()?;
    fn time_it(
        stream: &HipStream,
        e0: &crate::hip::HipEvent,
        e1: &crate::hip::HipEvent,
        mut f: impl FnMut() -> Result<(), String>,
    ) -> Result<f32, String> {
        f()?;
        stream.synchronize()?;
        e0.record(stream)?;
        for _ in 0..5 {
            f()?;
        }
        e1.record(stream)?;
        e1.synchronize()?;
        Ok(e1.elapsed_ms_since(e0)? / 5.0)
    }

    let bf = 1i32;
    let blocks = (s.t as u32).div_ceil(64);
    let t_ffwd = time_it(stream, &e0, &e1, || unsafe {
        launch!(k.fwd[1], s.grid(blocks, true), 128, stream, s, flash_x)
    })?;
    let t_fprep = time_it(stream, &e0, &e1, || unsafe {
        launch!(
            k.prep,
            s.grid((s.t as u32).div_ceil(4), true),
            128,
            stream,
            s,
            flash_x,
            flash_y,
            bf
        )
    })?;
    let t_fdq = time_it(stream, &e0, &e1, || unsafe {
        launch!(
            k.dq[1],
            s.grid(blocks, true),
            128,
            stream,
            s,
            flash_x,
            flash_y
        )
    })?;
    let add = 0i32;
    let t_fdkv = time_it(stream, &e0, &e1, || unsafe {
        launch!(
            k.dkv[1],
            s.grid(blocks, false),
            128,
            stream,
            s,
            flash_x,
            flash_y,
            add
        )
    })?;

    // KDA sub-kernels
    let mut q_f = hip.alloc::<f32>(nq)?;
    let mut k_f = hip.alloc::<f32>(nk)?;
    let mut v_f = hip.alloc::<f32>(nk)?;
    let mut a_f = hip.alloc::<f32>(nk)?;
    let mut b_f = hip.alloc::<f32>(m * g)?;
    let mut o_f = hip.alloc::<f32>(nq)?;
    let mut go_f = hip.alloc::<f32>(nq)?;
    let mut da = hip.alloc::<f32>(nk)?;
    let mut db = hip.alloc::<f32>(m * g)?;
    for buf in [
        &mut q_f, &mut k_f, &mut v_f, &mut a_f, &mut b_f, &mut o_f, &mut go_f,
    ] {
        buf.zero_async(stream)?;
    }
    let ws_bytes = kda_workspace_bytes(b, t, h, g);
    let mut ws = hip.alloc::<u8>(ws_bytes)?;
    ws.zero_async(stream)?;
    let kx = KdaInputs {
        q: q_f.as_ptr(),
        k: k_f.as_ptr(),
        v: v_f.as_ptr(),
        alpha: a_f.as_ptr(),
        beta: b_f.as_ptr(),
        doc_id: doc.as_ptr(),
        out: o_f.as_mut_ptr(),
    };
    let ky = KdaGrads {
        dout: go_f.as_ptr(),
        dq: dq.as_mut_ptr(),
        dk: dk.as_mut_ptr(),
        dv: dv.as_mut_ptr(),
        d_alpha: da.as_mut_ptr(),
        d_beta: db.as_mut_ptr(),
    };
    let buf_p = ws.as_mut_ptr().cast::<f32>();
    let n = s.chunks();
    let t_kpairs = time_it(stream, &e0, &e1, || unsafe {
        launch!(
            k.scans.pairs,
            s.grid(n * 4, false),
            256,
            stream,
            s,
            kx,
            buf_p
        )
    })?;
    let t_ksolve = time_it(stream, &e0, &e1, || unsafe {
        launch!(k.solve, s.grid(n, false), 64, stream, s, kx, buf_p)
    })?;
    let t_kfscan = time_it(stream, &e0, &e1, || unsafe {
        launch!(
            k.scans.fwd,
            s.grid(k.scans.blocks, false),
            k.scans.threads,
            stream,
            s,
            kx,
            buf_p
        )
    })?;
    let t_kread = time_it(stream, &e0, &e1, || unsafe {
        launch!(k.scans.read, s.grid(n, false), 256, stream, s, kx, buf_p)
    })?;
    let t_kdu = time_it(stream, &e0, &e1, || unsafe {
        launch!(k.du, s.grid(n, false), 64, stream, s, kx, buf_p, ky)
    })?;
    let t_krscan = time_it(stream, &e0, &e1, || unsafe {
        launch!(
            k.scans.rev,
            s.grid(k.scans.blocks, false),
            k.scans.threads,
            stream,
            s,
            kx,
            buf_p,
            ky
        )
    })?;
    let t_kbeta = time_it(stream, &e0, &e1, || unsafe {
        launch!(k.beta, s.grid(n, false), 256, stream, s, kx, buf_p, ky)
    })?;
    let t_kcols = time_it(stream, &e0, &e1, || unsafe {
        launch!(
            k.scans.cols,
            s.grid(n * 8, false),
            256,
            stream,
            s,
            kx,
            buf_p,
            ky
        )
    })?;
    let tc_lines = if let Some(tc) = &k.tc {
        let (grid, threads) = tc.pair_grid(s);
        let t_p = time_it(stream, &e0, &e1, || unsafe {
            launch!(tc.pairs, grid, threads, stream, s, kx, buf_p)
        })?;
        // The adjoint solve overwrites W and U0. Rebuild the forward cache.
        unsafe {
            launch!(k.solve, s.grid(n, false), 64, stream, s, kx, buf_p)?;
        }
        let t_f = time_it(stream, &e0, &e1, || unsafe {
            launch!(tc.fwd, tc.scan_grid(s), tc.threads, stream, s, kx, buf_p)
        })?;
        let t_read = time_it(stream, &e0, &e1, || unsafe {
            launch!(tc.read, s.grid(n, false), 256, stream, s, kx, buf_p)
        })?;
        unsafe {
            launch!(k.du, s.grid(n, false), 64, stream, s, kx, buf_p, ky)?;
        }
        let t_r = time_it(stream, &e0, &e1, || unsafe {
            launch!(
                tc.rev,
                tc.scan_grid(s),
                tc.threads,
                stream,
                s,
                kx,
                buf_p,
                ky
            )
        })?;
        let t_cols = time_it(stream, &e0, &e1, || unsafe {
            launch!(
                tc.cols,
                KdaPlan::tc_column_grid(s),
                256,
                stream,
                s,
                kx,
                buf_p,
                ky
            )
        })?;
        format!(
            "\n           pairs_tc = {t_p:6.3} ms (x13 = {:6.2} ms)\n\
               fwd_tc   = {t_f:6.3} ms (x13 = {:6.2} ms)\n\
               read_tc  = {t_read:6.3} ms (x13 = {:6.2} ms)\n\
               rev_tc   = {t_r:6.3} ms (x13 = {:6.2} ms)\n\
               columns_tc = {t_cols:6.3} ms (x13 = {:6.2} ms)",
            t_p * 13.0,
            t_f * 13.0,
            t_read * 13.0,
            t_r * 13.0,
            t_cols * 13.0,
        )
    } else {
        String::new()
    };

    Ok(format!(
        "=== Attn Sub-Kernel Profile (B={b}, T={t}, H={h}, G={g}, 1K docs) ===\n\
         FlashGQA (per call, x5/mb):\n\
           fwd_bf16 = {t_ffwd:6.3} ms (x5 = {:6.2} ms)\n\
           bwd_prep = {t_fprep:6.3} ms (x5 = {:6.2} ms)\n\
           bwd_dq   = {t_fdq:6.3} ms (x5 = {:6.2} ms)\n\
           bwd_dkdv = {t_fdkv:6.3} ms (x5 = {:6.2} ms)\n\
         Kimi KDA (per call, x13/mb):\n\
           pairs    = {t_kpairs:6.3} ms (x13 = {:6.2} ms)\n\
           solve    = {t_ksolve:6.3} ms (x13 = {:6.2} ms)\n\
           fwd_scan = {t_kfscan:6.3} ms (x13 = {:6.2} ms)\n\
           read     = {t_kread:6.3} ms (x13 = {:6.2} ms)\n\
           du_solve = {t_kdu:6.3} ms (x13 = {:6.2} ms)\n\
           rev_scan = {t_krscan:6.3} ms (x13 = {:6.2} ms)\n\
           beta     = {t_kbeta:6.3} ms (x13 = {:6.2} ms)\n\
           columns  = {t_kcols:6.3} ms (x13 = {:6.2} ms){tc_lines}",
        t_ffwd * 5.0,
        t_fprep * 5.0,
        t_fdq * 5.0,
        t_fdkv * 5.0,
        t_kpairs * 13.0,
        t_ksolve * 13.0,
        t_kfscan * 13.0,
        t_kread * 13.0,
        t_kdu * 13.0,
        t_krscan * 13.0,
        t_kbeta * 13.0,
        t_kcols * 13.0,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Software warp. The input closures address logical matrices, including
    // the transposed panel in the second product. Never read them in the MAC
    // loop: every operand must travel through its packed register and lane.
    mod sm80 {
        use super::*;

        type Tile = [[f32; 64]; 16];
        type Weights = [[f32; 16]; 16];

        fn mma(
            a: impl Fn(usize, usize) -> f32,
            b: impl Fn(usize, usize) -> f32,
            c: &mut Tile,
            col: usize,
        ) {
            let pack = |x, y| u32::from(bf16(x)) | (u32::from(bf16(y)) << 16);
            let mut ar = [[0u32; 4]; 32];
            let mut br = [[0u32; 2]; 32];
            for lane in 0..32 {
                let (g, k) = (lane >> 2, 2 * (lane & 3));
                let ap = |i, p| pack(a(i, p), a(i, p + 1));
                let bp = |p| pack(b(p, g), b(p + 1, g));
                ar[lane] = [ap(g, k), ap(g + 8, k), ap(g, k + 8), ap(g + 8, k + 8)];
                br[lane] = [bp(k), bp(k + 8)];
            }
            for lane in 0..32 {
                let (g, t) = (lane >> 2, lane & 3);
                for d in 0..4 {
                    let i = g + 8 * (d / 2);
                    let j = 2 * t + d % 2;
                    let mut acc = c[i][col + j];
                    for k in 0..16 {
                        let pair = (k % 8) / 2;
                        let unpack = |reg: u32| widen((reg >> (16 * (k % 2))) as u16);
                        let x = unpack(ar[4 * (i % 8) + pair][2 * (k / 8) + i / 8]);
                        let y = unpack(br[4 * j + pair][k / 8]);
                        acc = x.mul_add(y, acc);
                    }
                    c[i][col + j] = acc;
                }
            }
        }

        fn scores(a: &Tile, b: &Tile) -> Tile {
            let mut z = [[0.; 64]; 16];
            for col in [0, 8] {
                for f in (0..64).step_by(16) {
                    mma(|i, k| a[i][f + k], |k, j| b[col + j][f + k], &mut z, col);
                }
            }
            z
        }

        fn product(
            acc: &mut Tile,
            w: &Weights,
            panel: &Tile,
            scalar: bool,
            mixed: bool,
            valid: impl Fn(usize, usize) -> bool,
            keep: impl Fn(usize) -> bool,
        ) {
            if scalar {
                for (i, dst) in acc.iter_mut().enumerate() {
                    for (j, src) in panel.iter().enumerate() {
                        if valid(i, j) {
                            for (v, &x) in dst.iter_mut().zip(src) {
                                *v = w[i][j].mul_add(x, *v);
                            }
                        }
                    }
                }
            } else {
                let mut tmp = [[0.; 64]; 16];
                for col in (0..64).step_by(8) {
                    mma(
                        |i, k| w[i][k],
                        |k, j| if keep(k) { panel[k][col + j] } else { 0. },
                        if mixed { &mut tmp } else { acc },
                        col,
                    );
                }
                if mixed {
                    for (r, row) in acc.iter_mut().enumerate() {
                        // Off-diagonal, uniform source. The first column
                        // determines whether this owner accepts the MMA.
                        if valid(r, 0) {
                            for (v, t) in row.iter_mut().zip(tmp[r]) {
                                *v += t;
                            }
                        }
                    }
                }
            }
        }

        #[derive(Clone, Copy, PartialEq)]
        enum Mode {
            Fwd,
            Dq,
            Dkv,
        }

        fn tiled(x: &Case, prior: Option<&ResultSet>) -> ResultSet {
            use Mode::*;
            let mut y = ResultSet::zeros(x, false);
            let round = |z| widen(bf16(z));
            let exp = |z: f32| (z * std::f32::consts::LOG2_E).exp2();
            let group = x.h / x.g;
            for mode in [Fwd, Dq, Dkv] {
                let rev = mode == Dkv;
                let heads = if rev { x.g } else { x.h };
                for b in 0..x.b {
                    let base = b * x.t;
                    let doc = |i: usize| x.doc[base + i.min(x.t - 1)];
                    let stat = |i, h| (b * x.h + h) * x.t + i;
                    let load = |src: &[f32], start: usize, h: usize, count: usize| -> Tile {
                        std::array::from_fn(|r| {
                            let i = ((base + (start + r).min(x.t - 1)) * count + h) * 64;
                            src[i..i + 64].try_into().unwrap()
                        })
                    };
                    for head in 0..heads {
                        let kv = if rev { head } else { head / group };
                        let range = if rev {
                            head * group..(head + 1) * group
                        } else {
                            head..head + 1
                        };
                        // Four consecutive warps form one 64-row block.
                        for own in (0..x.t).step_by(16) {
                            let left = load(if rev { &x.k } else { &x.q }, own, head, heads);
                            let left2 = load(if rev { &x.v } else { &x.go }, own, head, heads);
                            let mut acc = [[0.; 64]; 16];
                            let mut dv = [[0.; 64]; 16];
                            let mut mx = [0f32; 16];
                            let mut den = [0f32; 16];
                            for h in range.clone() {
                                let lo = own / 64 * 64;
                                let hi = (lo + 63).min(x.t - 1);
                                let tiles = if rev { lo..x.t } else { 0..hi + 1 };
                                let limit = tiles.end;
                                for tile in tiles
                                    .step_by(32)
                                    .filter(|&t| doc(t + 31) >= doc(lo) && doc(t) <= doc(hi))
                                    .flat_map(|t| [t, t + 16])
                                {
                                    if tile >= limit
                                        || (if rev { tile < own } else { tile > own })
                                        || doc(tile + 15) < doc(own)
                                        || doc(tile) > doc(own + 15)
                                    {
                                        continue;
                                    }
                                    let panel = |q: &[f32], k: &[f32]| {
                                        if rev {
                                            load(q, tile, h, x.h)
                                        } else {
                                            load(k, tile, kv, x.g)
                                        }
                                    };
                                    let key = panel(&x.q, &x.k);
                                    let val = panel(&x.go, &x.v);
                                    let score = scores(&left, &key);
                                    let dp = if mode == Fwd {
                                        [[0.; 64]; 16]
                                    } else {
                                        scores(&left2, &val)
                                    };
                                    let mut w = [[0.; 16]; 16];
                                    let mut prob = [[0.; 16]; 16];
                                    let live = |r: usize, j: usize| {
                                        let (i, u) = (own + r, tile + j);
                                        i < x.t
                                            && u < x.t
                                            && (if rev { i <= u } else { i >= u })
                                            && doc(i) == doc(u)
                                    };
                                    for r in 0..16.min(x.t - own) {
                                        let z = |j: usize| score[r][j] * 0.125;
                                        if mode == Fwd {
                                            let top = (0..16)
                                                .filter(|&j| live(r, j))
                                                .map(z)
                                                .fold(f32::NEG_INFINITY, f32::max);
                                            let next = if den[r] != 0. {
                                                mx[r].max(top)
                                            } else if top == f32::NEG_INFINITY {
                                                0.
                                            } else {
                                                top
                                            };
                                            let carry =
                                                if den[r] != 0. { exp(mx[r] - next) } else { 0. };
                                            let mut sums = [0.; 4];
                                            for j in 0..16 {
                                                if live(r, j) {
                                                    let p = exp(z(j) - next);
                                                    w[r][j] = round(p);
                                                    sums[(j % 8) / 2] += p;
                                                }
                                            }
                                            let sum = (sums[0] + sums[2]) + (sums[1] + sums[3]);
                                            den[r] = den[r] * carry + sum;
                                            mx[r] = next;
                                            for a in &mut acc[r] {
                                                *a *= carry;
                                            }
                                        } else {
                                            for j in 0..16 {
                                                if !live(r, j) {
                                                    continue;
                                                }
                                                let idx =
                                                    stat(if rev { tile + j } else { own + r }, h);
                                                let p = exp(z(j) - y.lse[idx]);
                                                w[r][j] =
                                                    round(0.125 * p * (dp[r][j] - y.delta[idx]));
                                                prob[r][j] = round(p);
                                            }
                                        }
                                    }
                                    let mixed = doc(own) != doc(own + 15);
                                    let scalar = (mixed && doc(tile) != doc(tile + 15))
                                        || (tile == own
                                            && key
                                                .iter()
                                                .chain(&val)
                                                .flatten()
                                                .any(|a| !a.is_finite()));
                                    let keep =
                                        |j| tile + j < x.t && (mixed || doc(tile + j) == doc(own));
                                    product(
                                        &mut acc,
                                        &w,
                                        if mode == Fwd { &val } else { &key },
                                        scalar,
                                        mixed,
                                        live,
                                        keep,
                                    );
                                    if rev {
                                        product(&mut dv, &prob, &val, scalar, mixed, live, keep);
                                    }
                                }
                            }
                            for r in 0..16.min(x.t - own) {
                                let i = own + r;
                                let dst = ((base + i) * heads + head) * 64;
                                for f in 0..64 {
                                    let n = dst + f;
                                    match mode {
                                        Fwd => y.out[n] = round(acc[r][f] / den[r]),
                                        Dq => y.dq[n] = acc[r][f],
                                        Dkv => {
                                            y.dk[n] = acc[r][f] + prior.map_or(0., |p| p.dk[n]);
                                            y.dv[n] = dv[r][f] + prior.map_or(0., |p| p.dv[n]);
                                        }
                                    }
                                }
                                if mode == Fwd {
                                    let idx = stat(i, head);
                                    y.lse[idx] = mx[r] + den[r].ln();
                                    let term = |j: usize| y.out[dst + j] * x.go[dst + j];
                                    let mut delta: [f32; 32] =
                                        std::array::from_fn(|j| term(j) + term(j + 32));
                                    for d in [16, 8, 4, 2, 1] {
                                        for j in 0..d {
                                            delta[j] += delta[j + d];
                                        }
                                    }
                                    y.delta[idx] = delta[0];
                                }
                            }
                        }
                    }
                }
            }
            y
        }

        #[test]
        fn flash_bf16_panel_edges() {
            let mut max_err = 0f32;
            for t in [1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 97, 127] {
                let mut x = Case::new(1, t, 2, 1);
                x.doc.fill(0);
                x.round_inputs();
                let mut prior = ResultSet::zeros(&x, false);
                prior.dk.fill(0.25);
                prior.dv.fill(-0.125);
                for old in [None, Some(&prior)] {
                    let got = tiled(&x, old);
                    max_err = max_err.max(got.compare(&flash_reference(&x, old), 2e-3).unwrap());
                }
            }
            eprintln!("BF16 panel edges max error {max_err:.3e}");
            for cut in [15, 16, 17, 31, 32, 33, 47, 48, 63, 64] {
                let mut x = Case::new(1, 97, 2, 1);
                x.doc.fill(0);
                x.doc[cut..].fill(1);
                x.round_inputs();
                check_poison(&x, cut, |z| Ok(tiled(z, None))).unwrap();
            }
        }

        #[test]
        fn flash_bf16_nonfinite_boundaries() {
            for (x, cut) in poison_cases() {
                tiled(&x, None)
                    .compare(&flash_reference(&x, None), 2e-3)
                    .unwrap();
                check_poison(&x, cut, |z| Ok(tiled(z, None))).unwrap();
            }
        }

        #[test]
        fn flash_bf16_nonfinite_causal_panels() {
            check_causal_poison(|x| Ok(tiled(x, None))).unwrap();
        }

        #[test]
        fn flash_bf16_grouped_parity_and_isolation() {
            let mut x = Case::new(2, 69, 4, 2);
            x.round_inputs();
            let mut prior = ResultSet::zeros(&x, false);
            prior.dk.fill(0.25);
            prior.dv.fill(-0.125);
            for add in [false, true] {
                let old = add.then_some(&prior);
                let got = tiled(&x, old);
                let err = got.compare(&flash_reference(&x, old), 2e-3).unwrap();
                // Exercise mixed/mixed, mixed/uniform and partial final tiles.
                let mut leak = 0f32;
                for (batch, cut) in [(1, 15), (0, 5), (0, 39), (1, 65)] {
                    assert!(x.reset(batch * x.t + cut));
                    for prefix in [true, false] {
                        let changed =
                            |token: usize| token / x.t == batch && (token % x.t < cut) == prefix;
                        for poison in [false, true] {
                            let mut z = x.clone();
                            for (a, heads) in [
                                (&mut z.q, x.h),
                                (&mut z.k, x.g),
                                (&mut z.v, x.g),
                                (&mut z.go, x.h),
                            ] {
                                for (i, v) in a.iter_mut().enumerate() {
                                    let token = i / (heads * 64);
                                    if changed(token) {
                                        *v = if !poison {
                                            -*v
                                        } else if i % 2 == 0 {
                                            f32::NAN
                                        } else {
                                            f32::INFINITY
                                        };
                                    }
                                }
                            }
                            let other = tiled(&z, old);
                            for ((name, a), (_, b)) in got.fields().into_iter().zip(other.fields())
                            {
                                for (i, (&v, &w)) in a.iter().zip(b).enumerate() {
                                    let token = if matches!(name, "lse" | "delta") {
                                        i / (x.h * x.t) * x.t + i % x.t
                                    } else {
                                        i / (a.len() / (x.b * x.t))
                                    };
                                    if !changed(token) {
                                        leak = leak.max((v - w).abs());
                                        assert_eq!(v, w, "{name}[{i}] cross-BOS leak at {cut}");
                                    }
                                }
                            }
                        }
                    }
                }
                eprintln!(
                    "m16n8k16 accum_kv={} max_abs={err:.3e} cross-BOS={leak:.2e}",
                    u8::from(add)
                );
            }
        }
    }

    fn field(c: &mut Case, j: usize) -> &mut [f32] {
        match j {
            0 => &mut c.q,
            1 => &mut c.k,
            2 => &mut c.v,
            3 => &mut c.alpha,
            _ => &mut c.beta,
        }
    }

    fn derivatives(kda: bool) {
        let mut x = Case::new(1, 7, 6, 2);
        x.doc = vec![0, 0, 0, 1, 1, 2, 2];
        // Exercise both endpoints on live rows. The recurrence is polynomial
        // in the gates, so its derivative extends through the endpoints.
        x.alpha[128..192].fill(0.);
        x.alpha[192..256].fill(1.);
        let run = |x: &Case| {
            if kda {
                kda_reference(x)
            } else {
                flash_reference(x, None)
            }
        };
        let y = run(&x);
        let loss = |x: &Case| {
            run(x)
                .out
                .iter()
                .zip(&x.go)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum::<f64>()
        };
        for j in 0..if kda { 5 } else { 3 } {
            let mut plus = x.clone();
            let mut minus = x.clone();
            let grad = y.fields()[j + 1].1;
            let mut analytic = 0.;
            let eps = 0.002;
            for (i, &v) in grad.iter().enumerate() {
                let direction = ((i * 43 + 17) % 113) as f32 / 113. - 0.5;
                field(&mut plus, j)[i] += eps * direction;
                field(&mut minus, j)[i] -= eps * direction;
                analytic += v as f64 * direction as f64;
            }
            let numeric = (loss(&plus) - loss(&minus)) / (2. * eps as f64);
            assert!(
                (numeric - analytic).abs() < 4e-5,
                "input {j} numerical {numeric}, analytic {analytic}"
            );
        }
    }

    #[test]
    fn flash_grouped_vjp() {
        derivatives(false)
    }
    #[test]
    fn kda_five_vjps() {
        derivatives(true)
    }

    #[test]
    fn shared_kv_only_adds_to_k_and_v() {
        for (h, g) in [(2, 1), (4, 2), (8, 2), (12, 4), (3, 3)] {
            let x = Case::new(2, 9, h, g);
            let mut z = x.clone();
            z.go.reverse();
            let prior = flash_reference(&z, None);
            let mut want = flash_reference(&x, None);
            for (v, w) in want.dk.iter_mut().zip(&prior.dk) {
                *v += w
            }
            for (v, w) in want.dv.iter_mut().zip(&prior.dv) {
                *v += w
            }
            flash_reference(&x, Some(&prior))
                .compare(&want, 1e-6)
                .unwrap();
        }
    }

    #[test]
    fn nonfinite_references() {
        for (x, cut) in poison_cases() {
            check_poison(&x, cut, |z| Ok(flash_reference(z, None))).unwrap();
            check_poison(&x, cut, |z| Ok(kda_reference(z))).unwrap();
        }
        check_causal_poison(|x| Ok(flash_reference(x, None))).unwrap();
    }

    #[test]
    fn no_document_leak_in_either_direction() {
        for (a, b, cut) in isolation_cases() {
            flash_reference(&a, None)
                .isolation(&flash_reference(&b, None), &a, cut)
                .unwrap();
            kda_reference(&a)
                .isolation(&kda_reference(&b), &a, cut)
                .unwrap();
        }
    }

    #[test]
    fn kda_zero_gate_has_a_live_derivative_and_bos_does_not() {
        let mut x = Case::new(1, 4, 1, 1);
        x.doc = vec![4, 4, 8, 4];
        x.q.fill(0.);
        x.k.fill(0.);
        x.go.fill(0.);
        x.v.fill(0.);
        x.alpha.fill(1.);
        x.beta.fill(1.);
        x.k[0] = 1.;
        x.v[0] = 0.5;
        x.q[64] = 1.;
        x.go[64] = 1.;
        x.alpha[64] = 0.;
        let y = kda_reference(&x);
        assert_eq!(y.da[64], 0.5);
        assert_eq!(y.out[64], 0.);
        x.alpha[64] = 1.;
        x.q[128] = 1.;
        x.q[192] = 1.;
        let y = kda_reference(&x);
        assert_eq!(y.out[64], 0.5);
        assert_eq!(y.out[128], 0.);
        assert_eq!(y.out[192], 0.);
        for i in [0, 2, 3] {
            assert!(y.da[i * 64..i * 64 + 64].iter().all(|&v| v == 0.));
        }
    }

    #[test]
    fn causal_and_grouped_singletons() {
        let mut x = Case::new(2, 5, 6, 2);
        x.doc = (0..10).collect();
        let y = flash_reference(&x, None);
        for i in 0..10 {
            for h in 0..6 {
                let q = (i * 6 + h) * 64;
                let k = (i * 2 + h / 3) * 64;
                assert_eq!(&y.out[q..q + 64], &x.v[k..k + 64]);
                assert_eq!(
                    y.lse[(i / 5 * 6 + h) * 5 + i % 5],
                    dot(&x.q[q..], &x.k[k..]) * 0.125
                );
            }
        }
        assert!(y.dq.iter().chain(&y.dk).all(|&a| a == 0.));
    }

    // Check both chunk solves against the independent sequential oracle.
    // A single active value channel exercises the full 64-key state
    // and its adjoint with just one RHS per direction.
    #[test]
    fn wy_read_and_transpose_across_chunks() {
        let mut x = Case::new(1, 69, 3, 1);
        x.doc[..3].fill(7);
        x.doc[3..5].fill(9);
        x.doc[5..37].fill(7);
        x.doc[37..].fill(13);
        for row in
            x.v.as_chunks_mut::<64>()
                .0
                .iter_mut()
                .chain(x.go.as_chunks_mut::<64>().0.iter_mut())
        {
            row[1..].fill(0.);
        }
        wy(&x).compare(&kda_reference(&x), 1e-6).unwrap();
    }

    #[test]
    fn wy_nonfinite_boundaries_and_transpose() {
        for (mut x, cut) in poison_cases() {
            for row in
                x.v.as_chunks_mut::<64>()
                    .0
                    .iter_mut()
                    .chain(x.go.as_chunks_mut::<64>().0.iter_mut())
            {
                row[1..].fill(0.);
            }
            wy(&x).compare(&kda_reference(&x), 1e-6).unwrap();
            check_poison(&x, cut, |z| Ok(wy(z))).unwrap();
        }
    }

    #[test]
    fn wy_two_singletons() {
        let mut x = Case::new(1, 2, 1, 1);
        x.doc = vec![0, 1];
        x.q.fill(0.);
        x.k.fill(0.);
        x.v.fill(0.);
        x.beta.fill(1.);
        x.q[64] = 1.;
        x.k[64] = 1.;
        x.v[64] = 1.;
        for poison in [f32::NAN, f32::INFINITY] {
            x.v[0] = poison;
            x.alpha[64] = poison;
            let y = wy(&x);
            assert_eq!(y.out[64], 1.);
            assert_eq!(y.da[64], 0.);
            assert!(y.dk[64].is_finite());
        }
    }

    // PTX m16n8k8: model the actual registers of each lane. The MACs
    // use FP32 sums, not a model of hardware-internal reduction rounding.
    fn tf32(x: f32) -> f32 {
        if x.is_finite() {
            f32::from_bits((x.to_bits() + 0x1000) & !0x1fff)
        } else {
            x
        }
    }

    type TcFrag = [[f32; 8]; 16];

    // One warp's TF32 operands and C fragment, in PTX register order.
    fn tc_mma_tile(
        acc: &mut TcFrag,
        a: impl Fn(usize, usize) -> f32,
        b: impl Fn(usize, usize) -> f32,
    ) {
        let mut ar = [[0.; 4]; 32];
        let mut br = [[0.; 2]; 32];
        for lane in 0..32 {
            let (g, t) = (lane / 4, lane % 4);
            ar[lane] = [
                tf32(a(g, t)),
                tf32(a(g + 8, t)),
                tf32(a(g, t + 4)),
                tf32(a(g + 8, t + 4)),
            ];
            br[lane] = [tf32(b(t, g)), tf32(b(t + 4, g))];
        }
        for lane in 0..32 {
            for j in 0..4 {
                let i = lane / 4 + 8 * (j / 2);
                let v = 2 * (lane % 4) + j % 2;
                for k in 0..8 {
                    acc[i][v] +=
                        ar[4 * (i % 8) + k % 4][i / 8 + 2 * (k / 4)] * br[4 * v + k % 4][k / 4];
                }
            }
        }
    }

    // Reconstruct the two 16-source panels independently, including the
    // suffix product above the first panel and the unused columns of B.
    #[allow(clippy::too_many_arguments)]
    fn tc_pairs(
        x: &Case,
        start: usize,
        lo: &[usize],
        prefix_end: usize,
        prefix: &mut [[f32; 64]],
        exit: &mut [[f32; 64]],
        lower: &mut [Vec<f32>],
        read: &mut [Vec<f32>],
    ) {
        let n = prefix.len();
        let mut p = [1.; 64];
        for (i, slot) in prefix.iter_mut().enumerate().take(prefix_end) {
            for (d, acc) in p.iter_mut().enumerate() {
                *acc *= x.alpha[(start + i) * 64 + d];
            }
            *slot = p;
        }
        for base in (0..n).step_by(16) {
            for i in base..n {
                let mut gate = [1.; 64];
                let mut panel = [[0.; 64]; 16];
                for j in (base.max(lo[i])..=i).rev() {
                    for d in 0..64 {
                        let k = (start + j) * 64 + d;
                        if j < base + 16 {
                            panel[j - base][d] = gate[d] * x.k[k];
                            if i + 1 == n {
                                exit[j][d] = panel[j - base][d];
                            }
                        }
                        if j > lo[i] {
                            gate[d] *= x.alpha[k];
                        }
                    }
                }
                for head in (0..x.h).step_by(7) {
                    let mut acc = TcFrag::default();
                    for d in (0..64).step_by(8) {
                        tc_mma_tile(
                            &mut acc,
                            |r, k| panel[r][d + k],
                            |k, h| {
                                if h == 7 {
                                    x.k[(start + i) * 64 + d + k]
                                } else if head + h < x.h {
                                    x.q[((start + i) * x.h + head + h) * 64 + d + k]
                                } else {
                                    0.
                                }
                            },
                        );
                    }
                    for j in base.max(lo[i])..=i.min(base + 15) {
                        if j < i && head == 0 {
                            lower[i][j] = acc[j - base][7];
                        }
                        for h in head..(head + 7).min(x.h) {
                            read[i * x.h + h][j] = acc[j - base][h - head];
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn tc_read<const V: usize>(
        x: &Case,
        start: usize,
        prefix_end: usize,
        prefix: &[[f32; 64]],
        state: &[[f32; V]],
        read: &[Vec<f32>],
        u: &[[f32; V]],
        out: &mut [f32],
    ) {
        let n = u.len();
        for h in 0..x.h {
            let q = |i| ((start + i) * x.h + h) * 64;
            for row in (0..n).step_by(16) {
                for col in (0..64).step_by(8) {
                    let mut acc = TcFrag::default();
                    for d in (0..64).step_by(8) {
                        tc_mma_tile(
                            &mut acc,
                            |r, k| {
                                let i = row + r;
                                if i < prefix_end {
                                    x.q[q(i) + d + k] * prefix[i][d + k]
                                } else {
                                    0.
                                }
                            },
                            |k, v| {
                                if prefix_end > 0 {
                                    state[d + k][col + v]
                                } else {
                                    0.
                                }
                            },
                        );
                    }
                    for j in (0..32).step_by(8) {
                        tc_mma_tile(
                            &mut acc,
                            |r, k| {
                                let i = row + r;
                                if i < n && j + k <= i {
                                    read[i * x.h + h][j + k]
                                } else {
                                    0.
                                }
                            },
                            |k, v| if j + k < n { u[j + k][col + v] } else { 0. },
                        );
                    }
                    for i in row..n.min(row + 16) {
                        out[q(i) + col..q(i) + col + 8].copy_from_slice(&acc[i - row]);
                    }
                }
            }
        }
    }

    // Follow each warp's 16 values, including the C-to-A column permutation,
    // four-lane reductions and final CTA reduction. S and dS stay FP32.
    fn tc_columns<const V: usize>(
        x: &Case,
        start: usize,
        incoming: &[[f32; V]],
        adjoint: &[[f32; V]],
        u: &[[f32; V]],
        result: &mut ResultSet,
    ) {
        for block in [0, 32] {
            for warp in 0..8 {
                let d = block + 16 * (warp / 4);
                let v = 16 * (warp % 4);
                let mut state = [[0.; 16]; 16];
                let mut ds = [[0.; 16]; 16];
                for (r, (row0, ds_row)) in state.iter_mut().zip(&mut ds).enumerate() {
                    row0.copy_from_slice(&incoming[d + r][v..v + 16]);
                    ds_row.copy_from_slice(&adjoint[d + r][v..v + 16]);
                }
                let advance = |state: &mut [[f32; 16]; 16], i: usize| {
                    let t = start + i;
                    for (r, row) in state.iter_mut().enumerate() {
                        let k = t * 64 + d + r;
                        for (cell, &val) in row.iter_mut().zip(&u[i][v..]) {
                            let old = if x.reset(t) { 0. } else { *cell * x.alpha[k] };
                            *cell = old + x.k[k] * val;
                        }
                    }
                };
                let mut checkpoints = [state; 4];
                for i in 0..u.len().min(24) {
                    advance(&mut state, i);
                    if i % 8 == 7 {
                        checkpoints[i / 8 + 1] = state;
                    }
                }
                for base in (0..u.len()).step_by(4).rev() {
                    let mut rows = [checkpoints[base / 8]; 5];
                    for i in (base & !7)..base {
                        advance(&mut rows[0], i);
                    }
                    let n = 4.min(u.len() - base);
                    for j in 0..n {
                        rows[j + 1] = rows[j];
                        advance(&mut rows[j + 1], base + j);
                    }
                    for local in (0..n).rev() {
                        let i = base + local;
                        let t = start + i;
                        let q = |h| (t * x.h + h) * 64;
                        let mut dq = TcFrag::default();
                        for a in [0, 8] {
                            let perm = |g: usize| a + g / 2 + 4 * (g % 2);
                            let mut grad = TcFrag::default();
                            for r in 0..16 {
                                for g in 0..8 {
                                    grad[r][g] = ds[r][perm(g)];
                                }
                            }
                            tc_mma_tile(
                                &mut grad,
                                |r, h| if h < x.h { x.q[q(h) + d + r] } else { 0. },
                                |h, g| {
                                    if h < x.h {
                                        x.go[q(h) + v + perm(g)]
                                    } else {
                                        0.
                                    }
                                },
                            );
                            for r in 0..16 {
                                for g in 0..8 {
                                    ds[r][perm(g)] = grad[r][g];
                                }
                            }
                            tc_mma_tile(
                                &mut dq,
                                |r, k| rows[local + 1][r][a + k],
                                |k, h| if h < x.h { x.go[q(h) + v + a + k] } else { 0. },
                            );
                        }
                        for (r, dq_row) in dq.iter().enumerate() {
                            for (h, &val) in dq_row.iter().enumerate().take(x.h) {
                                result.dq[q(h) + d + r] += val;
                            }
                            let k = t * 64 + d + r;
                            let mut dk = [0.; 4];
                            let mut dp = [0.; 4];
                            let mut da = [0.; 4];
                            for f in 0..16 {
                                let grad = &mut ds[r][f];
                                dk[f % 4] += *grad * u[i][v + f];
                                if x.reset(t) {
                                    *grad = 0.;
                                } else {
                                    let dv = result.dv[t * 64 + v + f];
                                    dp[f % 4] += dv * rows[local][r][f];
                                    *grad -= x.k[k] * dv;
                                    da[f % 4] += *grad * rows[local][r][f];
                                    *grad *= x.alpha[k];
                                }
                            }
                            let quad = |a: [f32; 4]| (a[0] + a[2]) + (a[1] + a[3]);
                            let gate = if x.reset(t) { 0. } else { x.alpha[k] };
                            for (a, b) in dk.iter_mut().zip(dp) {
                                *a -= gate * b;
                            }
                            result.dk[k] += quad(dk);
                            result.da[k] += quad(da);
                        }
                    }
                }
            }
        }
    }

    fn tc_product<const V: usize, const SCAN: usize>(
        acc: &mut [[f32; V]],
        a: impl Fn(usize, usize) -> f32,
        b: impl Fn(usize, usize) -> f32,
        live: std::ops::Range<usize>,
    ) {
        let update = acc.len() == 64;
        let width = if update { 32 } else { 64 };
        assert_eq!(V, 64);
        let slabs = SCAN / 8;
        for block in 0..64 / SCAN {
            for warp in 0..4 {
                let col = block * SCAN + (warp % slabs) * 8;
                for slab in 0..if update { slabs } else { 1 } {
                    let row = slab * 32 + (warp / slabs) * 16;
                    if row >= live.end || row + 16 <= live.start {
                        continue;
                    }
                    if row < live.start || row + 16 > live.end {
                        // A partial RHS warp takes the predicated FP32 path.
                        let start = row.max(live.start);
                        let end = (row + 16).min(live.end);
                        for (i, acc_row) in acc.iter_mut().enumerate().take(end).skip(start) {
                            for (v, cell) in acc_row.iter_mut().enumerate().skip(col).take(8) {
                                for k in 0..width {
                                    *cell += a(i, k) * b(k, v);
                                }
                            }
                        }
                        continue;
                    }
                    let mut tile = TcFrag::default();
                    for i in 0..16 {
                        tile[i].copy_from_slice(&acc[row + i][col..col + 8]);
                    }
                    for base in (0..width).step_by(8) {
                        tc_mma_tile(
                            &mut tile,
                            |r, k| a(row + r, base + k),
                            |k, v| b(base + k, col + v),
                        );
                    }
                    for i in 0..16 {
                        acc[row + i][col..col + 8].copy_from_slice(&tile[i]);
                    }
                }
            }
        }
    }

    #[test]
    fn cuda_tc_scan_shared_layout() {
        let b_slot = |i: usize, v: usize| i * 16 + (v ^ ((i & 2) * 4));
        for slabs in [1, 2] {
            for update in [false, true] {
                let a_slot = |i: usize, d: usize| {
                    i * 64 + (d ^ if update { (i % 4) * 8 } else { (i % 8) * 4 })
                };
                let mut a = [usize::MAX; 2048];
                let mut b = [usize::MAX; 1024];
                for tid in 0..128 {
                    for r in 0..4 {
                        let i = tid / 16 + 8 * r;
                        let d = tid % 16 * 4;
                        for j in 0..4 {
                            a[a_slot(i, d) + j] = i * 64 + d + j;
                        }
                    }
                    let row = 16 * (tid / (32 * slabs)) + (tid % 32) / 4;
                    let col = 8 * ((tid / 32) % slabs) + 2 * (tid % 4);
                    for slab in 0..if update { 1 } else { slabs } {
                        for j in 0..4 {
                            let i = row + 32 * slab + 8 * (j / 2);
                            let v = col + j % 2;
                            if !update || i < 32 {
                                assert_eq!(b[b_slot(i, v)], usize::MAX);
                                b[b_slot(i, v)] = i * 16 + v;
                            }
                        }
                    }
                }
                if update {
                    // The ping-pong pages receive dV as pairs and dO as
                    // vectors of four. Both must present the same B tile.
                    let mut go = [usize::MAX; 1024];
                    for tid in 0..128 {
                        let i = tid / (2 * slabs);
                        let v = 4 * (tid % (2 * slabs));
                        if i < 32 {
                            for j in 0..4 {
                                go[b_slot(i, v) + j] = i * 16 + v + j;
                            }
                        }
                    }
                    assert_eq!(go, b);
                }
                // Each single-register fragment load spans all 32 banks.
                for row in (0..if update { 64 } else { 32 }).step_by(8) {
                    for k in (0..if update { 32 } else { 64 }).step_by(4) {
                        for v in (0..slabs * 8).step_by(8) {
                            let (mut banks_a, mut banks_b) = (0u32, 0u32);
                            for lane in 0..32 {
                                let (g, t) = (lane / 4, lane % 4);
                                let (i, d) = if update {
                                    (k + t, row + g)
                                } else {
                                    (row + g, k + t)
                                };
                                let (a_idx, b_idx) = (a_slot(i, d), b_slot(k + t, v + g));
                                assert_eq!(a[a_idx], i * 64 + d);
                                assert_eq!(b[b_idx], (k + t) * 16 + v + g);
                                banks_a |= 1 << (a_idx % 32);
                                banks_b |= 1 << (b_idx % 32);
                            }
                            assert_eq!((banks_a, banks_b), (u32::MAX, u32::MAX));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cuda_tc_panel_addresses() {
        // Verify vector writes and the scalar accesses that consume them.
        for stride in [32, 64] {
            let mut slot = [usize::MAX; 2048];
            for i in 0..32 {
                for d in (0..stride).step_by(4) {
                    let off = i * stride + (d ^ ((i % 8) * 4));
                    for j in 0..4 {
                        slot[off + j] = i * stride + d + j;
                    }
                }
            }
            for i in 0..32 {
                for d in (0..stride).step_by(8) {
                    for t in 0..4 {
                        let off = i * stride + ((d + t) ^ ((i % 8) * 4));
                        assert_eq!(slot[off], i * stride + d + t);
                        assert_eq!(slot[off ^ 4], i * stride + d + t + 4);
                    }
                }
            }
        }
        let mut go = [[usize::MAX; 256]; 4];
        for h in 0..4 {
            for idx in 0..64 {
                for a in 0..4 {
                    go[h][((4 * idx) ^ (h * 8)) + a] = 4 * idx + a;
                }
            }
        }
        for col in (0..256).step_by(8) {
            for lane in 0..32 {
                let (g, t) = (lane / 4, lane % 4);
                let f = col + g / 2 + 4 * (g % 2);
                assert_eq!(go[t][f ^ (t * 8)], f);
                if g < 4 {
                    let off = (col + t) ^ (g * 8);
                    assert_eq!(go[g][off], col + t);
                    assert_eq!(go[g][off + 4], col + t + 4);
                }
            }
        }
    }

    #[test]
    fn cuda_tc_column_strips() {
        for b in [16, 48] {
            let s = AttnShape::new(b, 4096, 8, 2).unwrap();
            assert_eq!(KdaPlan::tc_column_grid(s), [256, 2, b as u32]);
        }
        for n in 1..=32 {
            let mut loaded = None;
            let mut seen = [false; 32];
            for base in (0..n).step_by(4).rev() {
                let offset = base % 8;
                if offset != 0 || base + 4 >= n {
                    loaded = Some(base - offset);
                }
                assert_eq!(loaded, Some(base / 8 * 8));
                for j in 0..4.min(n - base) {
                    let i = loaded.unwrap() + offset + j;
                    assert!(!seen[i]);
                    seen[i] = true;
                }
            }
            assert!(seen[..n].iter().all(|&x| x));
        }

        let mut queries = [[usize::MAX; 128]; 4];
        let mut partial = [[[usize::MAX; 32]; 6]; 4];
        for tid in 0..256 {
            let (h, idx) = (tid / 64, 2 * (tid % 64));
            let dst = idx ^ (h * 8);
            queries[h][dst..dst + 2].copy_from_slice(&[idx, idx + 1]);
        }
        for warp in 0..8 {
            for row in [0, 8] {
                let mut banks = 0u32;
                for lane in 0..32 {
                    let t = lane % 4;
                    let key = 16 * (warp / 4) + lane / 4 + row;
                    for j in 0..4 {
                        let src = (j * 32 + key) ^ (t * 8);
                        assert_eq!(queries[t][src], j * 32 + key);
                        banks |= 1 << (src % 32);
                    }
                    let fields: &[usize] = match t {
                        0 => &[0, 1, 4, 5],
                        1 => &[2, 3],
                        _ => &[],
                    };
                    for &h in fields {
                        let cell = &mut partial[warp % 4][h][key ^ (t * 8)];
                        assert_eq!(*cell, usize::MAX);
                        *cell = key;
                    }
                }
                assert_eq!(banks, u32::MAX);
            }
        }
        for warp in &partial {
            for (field, row) in warp.iter().enumerate() {
                for col in (0..32).step_by(4) {
                    let src = col ^ ((field & 2) * 4);
                    assert_eq!(&row[src..src + 4], &[col, col + 1, col + 2, col + 3]);
                }
            }
        }
    }

    #[test]
    fn cuda_tc_full_parity_and_isolation() {
        let narrow = verify_tc(|x| Ok(wy_columns::<64, 8>(x))).unwrap();
        let max = verify_tc(|x| Ok(wy_columns::<64, 16>(x))).unwrap();
        assert_eq!(narrow, max);
        eprintln!("KDA m16n8k8 TF32 max_abs={max:e} cross-BOS=0.00e0");
    }

    // One active value column for the exact WY tests, all 64 for TF32.
    fn wy(x: &Case) -> ResultSet {
        wy_columns::<1, 16>(x)
    }

    fn wy_columns<const V: usize, const SCAN: usize>(x: &Case) -> ResultSet {
        assert_eq!((x.b, x.g), (1, 1));
        let mut result = ResultSet::zeros(x, true);
        let mut state = vec![[0f32; V]; 64];
        let mut adjoint = vec![[0f32; V]; 64];
        let mut cache = Vec::new();
        for start in (0..x.t).step_by(32) {
            let n = 32.min(x.t - start);
            let mut lo = [0; 32];
            let mut prefix_end = n;
            for i in 0..n {
                if x.reset(start + i) {
                    prefix_end = prefix_end.min(i);
                    lo[i] = i;
                } else if i > 0 {
                    lo[i] = lo[i - 1];
                }
            }
            let suffix = lo[n - 1];
            if prefix_end == 0 {
                state.fill([0.; V]);
            }
            let mut prefix = vec![[0.; 64]; n];
            let mut exit = vec![[0.; 64]; n];
            let mut lower = vec![vec![0.; n]; n];
            let mut read = vec![vec![0.; n]; n * x.h];
            let mut w = vec![[0.; 64]; n];
            let mut u = vec![[0.; V]; n];
            if V == 64 {
                tc_pairs(
                    x,
                    start,
                    &lo,
                    prefix_end,
                    &mut prefix,
                    &mut exit,
                    &mut lower,
                    &mut read,
                );
            } else {
                for j in 0..n {
                    let mut source = [0.; 64];
                    source.copy_from_slice(&x.k[(start + j) * 64..(start + j + 1) * 64]);
                    for i in j..n {
                        let t = start + i;
                        if j < lo[i] {
                            break;
                        }
                        for d in 0..64 {
                            let gate = x.alpha[t * 64 + d];
                            if j == 0 && i < prefix_end {
                                prefix[i][d] = gate * if i == 0 { 1. } else { prefix[i - 1][d] };
                            }
                            if i != j {
                                source[d] *= gate;
                            }
                        }
                        if i > j {
                            lower[i][j] = dot(&source, &x.k[t * 64..]);
                        }
                        for h in 0..x.h {
                            read[i * x.h + h][j] = dot(&source, &x.q[(t * x.h + h) * 64..]);
                        }
                    }
                    if j >= suffix {
                        exit[j] = source;
                    }
                }
            }
            for i in 0..n {
                let t = start + i;
                for (v, cell) in u[i].iter_mut().enumerate() {
                    *cell = x.beta[t] * x.v[t * 64 + v];
                }
                if i < prefix_end {
                    for d in 0..64 {
                        w[i][d] = x.beta[t] * prefix[i][d] * x.k[t * 64 + d];
                    }
                }
                for j in lo[i]..i {
                    let (u_head, u_tail) = u.split_at_mut(i);
                    for (dst, &src) in u_tail[0].iter_mut().zip(&u_head[j]) {
                        *dst -= x.beta[t] * lower[i][j] * src;
                    }
                    let (w_head, w_tail) = w.split_at_mut(i);
                    for (dst, src) in w_tail[0].iter_mut().zip(&w_head[j]) {
                        if i < prefix_end {
                            *dst -= x.beta[t] * lower[i][j] * *src;
                        }
                    }
                }
            }
            let mut correction = vec![[0.; V]; 32];
            if V == 64 {
                tc_product::<V, SCAN>(
                    &mut correction,
                    |i, d| w[i][d],
                    |d, v| state[d][v],
                    0..prefix_end,
                );
            }
            for i in 0..n {
                for v in 0..V {
                    if i < prefix_end {
                        if V == 1 {
                            for d in 0..64 {
                                correction[i][v] += w[i][d] * state[d][v];
                            }
                        }
                        u[i][v] -= correction[i][v];
                    }
                }
            }
            if V == 64 && suffix == 0 && u.iter().flatten().all(|v| v.is_finite()) {
                tc_read(
                    x,
                    start,
                    prefix_end,
                    &prefix,
                    &state,
                    &read,
                    &u,
                    &mut result.out,
                );
            } else {
                for i in 0..n {
                    for v in 0..V {
                        for h in 0..x.h {
                            let q = ((start + i) * x.h + h) * 64;
                            let mut out = 0.;
                            if i < prefix_end {
                                for d in 0..64 {
                                    out += (x.q[q + d] * prefix[i][d]) * state[d][v];
                                }
                            }
                            for j in lo[i]..=i {
                                out += read[i * x.h + h][j] * u[j][v];
                            }
                            result.out[q + v] = out;
                        }
                    }
                }
            }
            let incoming = state;
            state = vec![[0.; V]; 64];
            if prefix_end == n {
                for d in 0..64 {
                    for v in 0..V {
                        state[d][v] = incoming[d][v] * prefix[n - 1][d];
                    }
                }
            }
            if V == 64 {
                tc_product::<V, SCAN>(
                    &mut state,
                    |d, i| {
                        if (suffix..n).contains(&i) {
                            exit[i][d]
                        } else {
                            0.
                        }
                    },
                    |i, v| {
                        if (suffix..n).contains(&i) {
                            u[i][v]
                        } else {
                            0.
                        }
                    },
                    0..64,
                );
            } else {
                for d in 0..64 {
                    for i in suffix..n {
                        state[d][0] += exit[i][d] * u[i][0];
                    }
                }
            }
            cache.push((
                start, n, prefix, exit, lower, read, incoming, u, lo, prefix_end, suffix,
            ));
        }
        for (start, n, prefix, mut y, lower, read, incoming, u, lo, prefix_end, suffix) in
            cache.into_iter().rev()
        {
            let reset = start + n == x.t || x.reset(start + n);
            if reset {
                adjoint.fill([0.; V]);
            }
            let mut z = vec![[0.; V]; n];
            for i in (0..n).rev() {
                for h in 0..x.h {
                    for j in i..n {
                        if i < lo[j] {
                            break;
                        }
                        for (v, cell) in z[i].iter_mut().enumerate() {
                            *cell += read[j * x.h + h][i] * x.go[((start + j) * x.h + h) * 64 + v];
                        }
                    }
                }
                for j in (i + 1..n).rev() {
                    if i < lo[j] {
                        continue;
                    }
                    let (z_head, z_tail) = z.split_at_mut(j);
                    for (dst, &src) in z_head[i].iter_mut().zip(&z_tail[0]) {
                        *dst -= x.beta[start + j] * lower[j][i] * src;
                    }
                    let (y_head, y_tail) = y.split_at_mut(j);
                    for (dst, src) in y_head[i].iter_mut().zip(&y_tail[0]) {
                        *dst -= x.beta[start + j] * lower[j][i] * *src;
                    }
                }
            }
            let mut next = vec![[0.; V]; 64];
            if !reset && prefix_end == n {
                for d in 0..64 {
                    for v in 0..V {
                        next[d][v] = prefix[n - 1][d] * adjoint[d][v];
                    }
                }
            }
            let mut correction = vec![[0.; V]; 32];
            if !reset && V == 64 {
                tc_product::<V, SCAN>(
                    &mut correction,
                    |i, d| y[i][d],
                    |d, v| adjoint[d][v],
                    suffix..n,
                );
            }
            for i in 0..n {
                let t = start + i;
                for v in 0..V {
                    if !reset && i >= suffix {
                        if V == 1 {
                            for d in 0..64 {
                                correction[i][v] += y[i][d] * adjoint[d][v];
                            }
                        }
                        z[i][v] += correction[i][v];
                    }
                    let dv = x.beta[t] * z[i][v];
                    result.dv[t * 64 + v] = dv;
                    let mut err = x.v[t * 64 + v];
                    if i < prefix_end {
                        for d in 0..64 {
                            err -= prefix[i][d] * x.k[t * 64 + d] * incoming[d][v];
                        }
                    }
                    for j in lo[i]..i {
                        err -= lower[i][j] * u[j][v];
                    }
                    result.db[t] += err * z[i][v];
                    if V == 1 && i < prefix_end {
                        for d in 0..64 {
                            let mut ds = -dv * x.k[t * 64 + d];
                            for h in 0..x.h {
                                let q = (t * x.h + h) * 64;
                                ds += x.q[q + d] * x.go[q + v];
                            }
                            next[d][v] += prefix[i][d] * ds;
                        }
                    }
                }
            }
            if V == 64 {
                tc_product::<V, SCAN>(
                    &mut next,
                    |d, i| {
                        if i < prefix_end {
                            -prefix[i][d] * x.k[(start + i) * 64 + d]
                        } else {
                            0.
                        }
                    },
                    |i, v| {
                        if i < prefix_end {
                            result.dv[(start + i) * 64 + v]
                        } else {
                            0.
                        }
                    },
                    0..64,
                );
                for h in 0..x.h {
                    let q = |i| ((start + i) * x.h + h) * 64;
                    tc_product::<V, SCAN>(
                        &mut next,
                        |d, i| {
                            if i < prefix_end {
                                prefix[i][d] * x.q[q(i) + d]
                            } else {
                                0.
                            }
                        },
                        |i, v| if i < prefix_end { x.go[q(i) + v] } else { 0. },
                        0..64,
                    );
                }
            }
            if V == 64 && x.h <= 4 {
                tc_columns(x, start, &incoming, &adjoint, &u, &mut result);
                adjoint = next;
                continue;
            }
            for v in 0..V {
                for d in 0..64 {
                    let mut rows = [0.; 33];
                    rows[0] = incoming[d][v];
                    for i in 0..n {
                        let k = (start + i) * 64 + d;
                        let old = if x.reset(start + i) {
                            0.
                        } else {
                            rows[i] * x.alpha[k]
                        };
                        rows[i + 1] = old + x.k[k] * u[i][v];
                    }
                    let mut ds = adjoint[d][v];
                    for i in (0..n).rev() {
                        let t = start + i;
                        let k = t * 64 + d;
                        for h in 0..x.h {
                            let q = (t * x.h + h) * 64;
                            ds += x.q[q + d] * x.go[q + v];
                            result.dq[q + d] += rows[i + 1] * x.go[q + v];
                        }
                        let dv = result.dv[t * 64 + v];
                        result.dk[k] += ds * u[i][v];
                        if x.reset(t) {
                            ds = 0.;
                        } else {
                            result.dk[k] -= dv * rows[i] * x.alpha[k];
                            ds -= dv * x.k[k];
                            result.da[k] += ds * rows[i];
                            ds *= x.alpha[k];
                        }
                    }
                }
            }
            adjoint = next;
        }
        result
    }

    #[test]
    fn cuda_scan_vector_ranges() {
        for rows in [16, 32] {
            for begin in 0..=32 {
                for end in begin..=32 {
                    let mut writes = [[0u8; 64]; 32];
                    for base in (0..32).step_by(rows) {
                        for tid in 0..256 {
                            for part in 0..rows / 16 {
                                let j = part * 1024 + tid * 4;
                                let i = base + j / 64;
                                if (begin..end).contains(&i) {
                                    let d = j % 64;
                                    for cell in &mut writes[i][d..d + 4] {
                                        *cell += 1;
                                    }
                                }
                            }
                        }
                    }
                    for (i, row) in writes.iter().enumerate() {
                        assert_eq!(*row, [u8::from((begin..end).contains(&i)); 64]);
                    }
                }
            }
        }
    }

    #[test]
    fn cuda_scan_transpose_roundtrip() {
        let slot = |i: usize, v: usize| i * 8 + (v ^ (i >> 2));
        for n in 1..=32 {
            let mut out = [[usize::MAX; 64]; 32];
            for block in 0..8 {
                let mut io = [usize::MAX; 256];
                for warp in 0..8 {
                    let mut banks = 0u32;
                    for lane in 0..32 {
                        let tid = warp * 32 + lane;
                        let (t, v) = (tid / 8, tid % 8);
                        banks |= 1 << (slot(t, v) % 32);
                        if t < n {
                            io[slot(t, v)] = t * 64 + block * 8 + v;
                        }
                    }
                    assert_eq!(banks, u32::MAX);
                }
                for warp in 0..8 {
                    let mut banks = 0u32;
                    for lane in 0..32 {
                        banks |= 1 << (slot(lane, warp) % 32);
                        if lane < n {
                            let cell = &mut io[slot(lane, warp)];
                            assert_eq!(*cell, lane * 64 + block * 8 + warp);
                            *cell += 1;
                        }
                    }
                    assert_eq!(banks, u32::MAX);
                }
                for tid in 0..n * 8 {
                    let (t, v) = (tid / 8, tid % 8);
                    out[t][block * 8 + v] = io[slot(t, v)];
                }
            }
            for (i, &value) in out.iter().flatten().enumerate() {
                assert_eq!(value, if i < n * 64 { i + 1 } else { usize::MAX });
            }
        }
    }

    #[test]
    fn cache_and_abi() {
        assert_eq!(size_of::<AttnShape>(), 16);
        assert_eq!(size_of::<FlashInputs>(), 6 * size_of::<usize>());
        assert_eq!(size_of::<FlashGrads>(), 5 * size_of::<usize>());
        assert_eq!(size_of::<KdaInputs>(), 7 * size_of::<usize>());
        assert_eq!(size_of::<KdaGrads>(), 6 * size_of::<usize>());
        assert_eq!(
            kda_workspace_bytes(2, 33, 12, 4),
            2 * 2 * 4 * (20976 + 3 * 528) * 4
        );
        assert_eq!(
            kda_workspace_bytes(1, 32, 2, 1),
            kda_workspace_bytes(1, 1, 2, 1)
        );
        for dims in [
            [1, 1, 3, 2],
            [0, 2, 1, 1],
            [1, 1, 1, 0],
            [1, usize::MAX, 1, 1],
        ] {
            let [b, t, h, g] = dims;
            assert_eq!(kda_workspace_bytes(b, t, h, g), 0);
        }
    }
}
