//! Native BSHD attention for gfx1100. Compile once before stream capture.
//! All training launches borrow device storage. Keep the module and every
//! allocation alive through the last replay. Only the verifier allocates.
//! Flash uses the input dtype for O and dO, FP32 for all other outputs.
//! KDA is FP32 throughout. Document IDs are contiguous i32 per batch row.

use crate::hip::{HipBuffer, HipFunction, HipModule, HipRuntime, HipStream};
use crate::hiprtc::HiprtcCompiler;
use std::{ffi::c_void, path::Path, sync::Arc};

const HIP: &str = r#"
#define KERNEL extern "C" __global__
#define DEV __device__ __forceinline__
using U16 = unsigned short;
using I64 = long long;
using A16 = short __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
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
// The public buffers need only scalar alignment. Copy a full vector
// without imposing a stricter alignment or aliasing contract on callers.
template<class Vec,class T> DEV void stage(T *dst,const T *src) {
    Vec v;
    __builtin_memcpy(&v,src,sizeof(v));
    __builtin_memcpy(dst,&v,sizeof(v));
}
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
                    if(tile+off>end) continue;
                    int d_tile=sm.doc[off],d_last=sm.doc[smaller(off+15,end-tile)];
                    if(d_last<d_own || d_tile>d_end) continue;
                    bool tile_uniform=d_tile==d_last;
                    if(uniform) {
                        unsigned valid=__ballot(tile+off+col<s.T && sm.doc[off+col]==d_own);
                        accumulate<M,false>(sm,w*16+col,col,off,valid,0,acc,dv);
                    } else if(tile_uniform) {
                        // Each half-wave contributes alternating rows. Only
                        // matching rows accept this single-document product.
                        unsigned valid=__ballot(tile+off+col<s.T);
                        unsigned rows=unsigned(__ballot(own+col<s.T && d_col==d_tile))>>odd;
                        accumulate<M,true>(sm,w*16+col,col,off,valid,rows,acc,dv);
                    } else {
                        // Both sides cross a boundary. Constant row indices
                        // let the scalar fallback update registers directly.
                        #pragma unroll 1
                        for(int i=0;i<16 && tile+off+i<s.T;++i) {
                            unsigned rows=unsigned(__ballot(own+col<s.T && d_col==sm.doc[off+i]))>>odd;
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
    int t,n,base,m,G,H;
    KdaTile *a;
    float *read;
    DEV Chunk(Shape s,float *buf,int c) {
        t=c*32; n=smaller(32,s.T-t); G=s.G; H=s.H; m=H/G;
        base=(blockIdx.z*s.T+t)*G+blockIdx.y;
        I64 job=(I64(blockIdx.z)*G+blockIdx.y)*((s.T+31)/32)+c;
        a=(KdaTile*)(buf+job*(20976+I64(m)*528));
        read=(float*)(a+1);
    }
    DEV int kv(int i) const { return base+i*G; }
    DEV int qh(int i,int h) const { return kv(i)*m+h; }
    DEV bool bos(Kda x,int i) const {
        int j=base/G+i;
        return t+i==0 || x.doc[j]!=x.doc[j-1];
    }
    DEV float &L(int i,int j) const { return a->l[i*(i-1)/2+j]; }
    DEV float &A(int h,int i,int j) const {
        return read[I64(h)*528+i*(i+1)/2+j];
    }
};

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
    for(int i=j;i<c.n;++i) {
        I64 u=I64(c.kv(i))*64+l;
        bool reset=c.bos(x,i);
        float a0=reset?0.f:x.alpha[u],a1=reset?0.f:x.alpha[u+32];
        if(!j) {
            p0*=a0; p1*=a1;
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
                float read=wave(x.q[v]*d0+x.q[v+32]*d1);
                if(!l) c.A(h,i,j)=read;
            }
        }
        if(i>j) {
            float lower=wave(x.k[u]*d0+x.k[u+32]*d1);
            if(!l) c.L(i,j)=lower;
        }
    }
    c.a->r[j*64+l]=r0*k0; c.a->r[j*64+l+32]=r1*k1;
}

// Solve M [W,U0] = diag(beta) [P*K,V] or
// M^T [Y,Z0] = [R,sum_h A_h^T dO_h], M = I + diag(beta) L.
// One thread per RHS column. Keep each partial sum in head-major,
// ascending source order, including for a short final chunk.
DEV void read_adjoint(Chunk c,Grad y,float *packed,float *rhs) {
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
            #pragma unroll
            for(int i=0;i<32;++i)
                if(i<=j) sums[i]+=packed[j*(j+1)/2+i]*go;
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<32;++i) rhs[i*64+d]=sums[i];
}

// Solve eight adjacent rows together. Each previously solved RHS
// element feeds up to eight FMAs, in the same descending order as
// scalar back substitution. The diagonal block stays in registers.
DEV void solve_adjoint(Chunk c,int d,float *tri,float *rhs,bool second) {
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
            #pragma unroll
            for(int i=0;i<8;++i) v[i]-=tri[j*(j-1)/2+base+i]*t;
        }
        #pragma unroll
        for(int j=7;j>=0;--j) {
            if(base+j>=c.n) continue;
            int off=(base+j)*64+d;
            rhs[off]=v[j];
            (second?c.a->u0:c.a->w)[off]=v[j];
            #pragma unroll
            for(int i=0;i<j;++i) v[i]-=tri[(base+j)*(base+j-1)/2+base+i]*v[j];
        }
    }
}

// Reverse uses two packed triangles, together the size of one dense tile.
template<bool Rev> DEV void solve(Shape s,Kda x,float *buf,Grad y,
                                   float *tri,float *rhs,float *packed) {
    Chunk c(s,buf,blockIdx.x);
    int d=threadIdx.x;
    for(int r=d;r<c.n*32;r+=64) {
        int i=r/32,j=r%32;
        if(j<i) tri[Rev?i*(i-1)/2+j:r]=x.beta[c.kv(i)]*c.L(i,j);
    }
    __syncthreads();
    #pragma unroll
    for(int half=0;half<2;++half) {
        // Each thread owns its RHS column through the in-place solve.
        if constexpr(Rev) {
            if(half) read_adjoint(c,y,packed,rhs);
            solve_adjoint(c,d,tri,rhs,half);
            continue;
        }
        for(int i=0;i<c.n;++i) {
            int off=i*64+d;
            I64 dst=I64(c.kv(i))*64+d;
            float v=x.beta[c.kv(i)]*(half?x.v[dst]:c.a->p[off]*x.k[dst]);
            #pragma unroll 4
            for(int j=0;j<i;++j) v-=tri[i*32+j]*rhs[j*64+d];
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

// The only serial dependence between chunks is the state scan. Each wave
// holds one value row. U=U0-W Sin^T, Z=Z0+Y Fs^T. Save incoming states
// before applying the exit prefix and the low-rank updates.
template<bool Rev,bool Full> DEV void scan(Shape s,Kda x,float *buf,Grad y,ScanTile &sm) {
    int lane=threadIdx.x%32,f=blockIdx.x*4+threadIdx.x/32;
    int count=(s.T+31)/32;
    float s0=0,s1=0;
    for(int step=0;step<count;++step) {
        Chunk c(s,buf,Rev?count-1-step:step);
        sm.load<Rev,Full>(c);
        float *saved=Rev?c.a->fs:c.a->sin;
        saved[lane*64+f]=s0; saved[(lane+32)*64+f]=s1;
        int end=(Full?31:c.n-1)*64+lane;
        const float *prefix=Rev?sm.pr:c.a->p;
        float next0=prefix[end]*s0,next1=prefix[end+32]*s1;
        // A lane prefetches one token for its whole wave.
        bool live=Full || lane<c.n;
        float rhs=live?c.a->u0[lane*64+f]:0.f;
        float beta=Rev && live?x.beta[c.kv(lane)]:0.f;
        float result=0.f;
        constexpr int Unroll=Rev?1:4;
        #pragma unroll Unroll
        for(int i=0;i<32;++i) {
            if(!Full && i>=c.n) continue;
            int a=i*64+lane;
            float w0=sm.w[a],w1=sm.w[a+32],base=__shfl(rhs,i,32);
            float p0=sm.pr[a],p1=sm.pr[a+32];
            float dot=Rev?kda_sum(w0*s0+w1*s1):wave(w0*s0+w1*s1);
            float u=base+(Rev?dot:-dot);
            if(lane==i) result=u;
            if constexpr(Rev) {
                I64 kv=I64(c.kv(i))*64;
                I64 first=I64(c.qh(i,0))*64;
                float dv=__shfl(beta,i,32)*u;
                float t0=-dv*x.k[kv+lane],t1=-dv*x.k[kv+lane+32];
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
            (Rev?c.a->z:c.a->u)[lane*64+f]=result;
            if constexpr(Rev) y.dv[I64(c.kv(lane))*64+f]=beta*result;
        }
        s0=next0; s1=next1;
        __syncthreads(); // All four waves must finish before the next load.
    }
}
KERNEL __launch_bounds__(128) void kda_forward_scan(Shape s,Kda x,float *buf) {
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
    for(int chunk=s.T/32-1;chunk>=0;--chunk) {
        Chunk c(s,buf,chunk);
        c.a->fs[lane*64+f]=s0; c.a->fs[(lane+32)*64+f]=s1;
        float next0=c.a->p[31*64+lane]*s0,next1=c.a->p[31*64+lane+32]*s1;
        float rhs=c.a->u0[lane*64+f],beta=x.beta[c.kv(lane)],result=0;
        int t=tid/4,v=tid%4;
        #pragma unroll
        for(int h=0;h<Heads;++h)
            sm.go[h][tid]=y.go[(I64(c.kv(t))*Heads+h)*64+blockIdx.x*4+v];
        #pragma unroll 1
        for(int base=0;base<32;base+=8) {
            int i=base+tid/16,d=(tid%16)*4;
            int off=base*64+tid*4;
            stage<float4>(sm.panel[0]+tid*4,c.a->w+off);
            stage<float4>(sm.panel[1]+tid*4,c.a->p+off);
            I64 kv=I64(c.kv(i))*64;
            stage<float4>(sm.panel[2]+tid*4,x.k+kv+d);
            #pragma unroll
            for(int h=0;h<Heads;++h)
                stage<float4>(sm.panel[3+h]+tid*4,x.q+kv*Heads+h*64+d);
            __syncthreads();
            constexpr int Unroll=Heads==4?1:2;
            #pragma unroll Unroll
            for(int j=0;j<8;++j) {
                int a=j*64+lane,r=base+j;
                float z=__shfl(rhs,r,32)+kda_sum(sm.panel[0][a]*s0+sm.panel[0][a+32]*s1);
                if(lane==r) result=z;
                float dv=__shfl(beta,r,32)*z;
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
        c.a->z[lane*64+f]=result;
        y.dv[I64(c.kv(lane))*64+f]=beta*result;
        s0=next0; s1=next1;
    }
}
KERNEL __launch_bounds__(128) void kda_reverse_scan(Shape s,Kda x,float *buf,Grad y) {
    __shared__ union { ScanTile tail; ReverseTile full; } sm;
    if(s.T%32==0 && s.H==2*s.G) reverse_full<2>(s,x,buf,y,sm.full);
    else if(s.T%32==0 && s.H==3*s.G) reverse_full<3>(s,x,buf,y,sm.full);
    else if(s.T%32==0 && s.H==4*s.G) reverse_full<4>(s,x,buf,y,sm.full);
    else scan<true,false>(s,x,buf,y,sm.tail);
}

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
    int lane=threadIdx.x%32;
    for(int i=threadIdx.x/32;i<c.n;i+=8) {
        for(int h=0;h<c.m;++h) {
            I64 q=I64(c.qh(i,h))*64;
            float a=0,b=0;
            #pragma unroll 8
            for(int d=0;d<64;++d) {
                float v=x.q[q+d]*c.a->p[64*i+d];
                a+=v*sm.sin[d*64+lane]; b+=v*sm.sin[d*64+lane+32];
            }
            #pragma unroll 4
            for(int j=0;j<=i;++j) {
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
    int lane=threadIdx.x%32;
    for(int i=threadIdx.x/32;i<c.n;i+=8) {
        I64 kv=I64(c.kv(i))*64;
        float a=x.v[kv+lane],b=x.v[kv+lane+32];
        #pragma unroll 8
        for(int d=0;d<64;++d) {
            float v=c.a->p[i*64+d]*x.k[kv+d];
            a-=v*sm.sin[d*64+lane]; b-=v*sm.sin[d*64+lane+32];
        }
        #pragma unroll 4
        for(int j=0;j<i;++j) {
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

KERNEL __launch_bounds__(256) void kda_columns(Shape s,Kda x,float *buf,Grad y) {
    struct Pair { float a,b; };
    __shared__ ColumnTile sm;
    Chunk c(s,buf,blockIdx.x/8);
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
            float pa=reset?0.f:rows[r].a,pb=reset?0.f:rows[r].b;
            float dk=kda_sum(fa*sm.u[i*64+l]+fb*sm.u[i*64+l+32]-gate*(va*pa+vb*pb));
            fa-=key*va; fb-=key*vb;
            float da=kda_sum(fa*pa+fb*pb);
            if(!l) { y.dk[src+d]=dk; y.da[src+d]=reset?0.f:da; }
            fa=reset?0.f:fa*gate; fb=reset?0.f:fb*gate;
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

pub struct AttnKernels {
    fwd: [HipFunction; 2],
    prep: HipFunction,
    dq: [HipFunction; 2],
    dkv: [HipFunction; 2],
    pairs: HipFunction,
    solve: HipFunction,
    scan: HipFunction,
    read: HipFunction,
    du: HipFunction,
    rev: HipFunction,
    beta: HipFunction,
    cols: HipFunction,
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
            pairs: get("kda_pairs")?,
            solve: get("kda_solve")?,
            scan: get("kda_forward_scan")?,
            read: get("kda_read")?,
            du: get("kda_du_solve")?,
            rev: get("kda_reverse_scan")?,
            beta: get("kda_beta")?,
            cols: get("kda_columns")?,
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
        let needed = kda_workspace_bytes(s.b as usize, s.t as usize, s.h as usize, s.g as usize);
        let buf = workspace.cast::<f32>();
        if bytes < needed || buf.is_null() || !buf.is_aligned() {
            return Err(format!(
                "KDA requires {needed} bytes of aligned device workspace"
            ));
        }
        let n = s.chunks();
        unsafe {
            launch!(self.pairs, s.grid(n * 4, false), 256, stream, s, x, buf)?;
            launch!(self.solve, s.grid(n, false), 64, stream, s, x, buf)?;
            launch!(self.scan, s.grid(16, false), 128, stream, s, x, buf)?;
            launch!(self.read, s.grid(n, false), 256, stream, s, x, buf)?;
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
        let (s, x, buf) = (cache.shape, cache.x, cache.buf);
        let n = s.chunks();
        unsafe {
            launch!(self.du, s.grid(n, false), 64, stream, s, x, buf, y)?;
            launch!(self.rev, s.grid(16, false), 128, stream, s, x, buf, y)?;
            launch!(self.beta, s.grid(n, false), 256, stream, s, x, buf, y)?;
            launch!(self.cols, s.grid(n * 8, false), 256, stream, s, x, buf, y)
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
    for i in 0..x.b * x.t {
        let base = i / x.t * x.t;
        for h in 0..x.h {
            let q = (i * x.h + h) * 64;
            let stat = (i / x.t * x.h + h) * x.t + i % x.t;
            let kv = |j: usize| (j * x.g + h / (x.h / x.g)) * 64;
            let mut max = f32::NEG_INFINITY;
            for j in base..=i {
                let s = if x.doc[j] == x.doc[i] {
                    0.125 * dot(&x.q[q..], &x.k[kv(j)..])
                } else {
                    f32::NEG_INFINITY
                };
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
                        let old = if reset { 0. } else { prev[a + d] };
                        y.dk[k + d] += ds[a + d] * u - dv * old * x.alpha[k + d];
                        let dp = ds[a + d] - dv * x.k[k + d];
                        y.da[k + d] += dp * old;
                        ds[a + d] = if reset { 0. } else { dp * x.alpha[k + d] };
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
            let mut cache = self.kernels.kda_fwd(
                self.stream,
                s,
                x,
                storage.as_mut_void_ptr(),
                storage.nbytes(),
            )?;
            self.kernels.kda_bwd(self.stream, &mut cache, y)?;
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
        let max = got.compare(&kda_reference(c), 1e-6)?;
        Ok((got, max))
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
    Ok(format!(
        "FlashGQA FP32 {fp:.3e}, BF16 {bf:.3e}, KDA FP32 {kd:.3e}, Shared KV passed, cross-BOS leak 0.00e0"
    ))
}

/// Time every individual FlashGQA (BF16) and Kimi KDA sub-kernel at Kora-150M 4K (B=2, T=4096, H=8, G=2).
pub fn profile_attn_150m(
    hip: &Arc<HipRuntime>,
    hiprtc: &HiprtcCompiler,
    stream: &HipStream,
    arch: &str,
) -> Result<String, String> {
    let k = AttnKernels::compile(hip, hiprtc, arch)?;
    let (b, t, h, g) = (2usize, 4096usize, 8usize, 2usize);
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
        launch!(k.pairs, s.grid(n * 4, false), 256, stream, s, kx, buf_p)
    })?;
    let t_ksolve = time_it(stream, &e0, &e1, || unsafe {
        launch!(k.solve, s.grid(n, false), 64, stream, s, kx, buf_p)
    })?;
    let t_kfscan = time_it(stream, &e0, &e1, || unsafe {
        launch!(k.scan, s.grid(16, false), 128, stream, s, kx, buf_p)
    })?;
    let t_kread = time_it(stream, &e0, &e1, || unsafe {
        launch!(k.read, s.grid(n, false), 256, stream, s, kx, buf_p)
    })?;
    let t_kdu = time_it(stream, &e0, &e1, || unsafe {
        launch!(k.du, s.grid(n, false), 64, stream, s, kx, buf_p, ky)
    })?;
    let t_krscan = time_it(stream, &e0, &e1, || unsafe {
        launch!(k.rev, s.grid(16, false), 128, stream, s, kx, buf_p, ky)
    })?;
    let t_kbeta = time_it(stream, &e0, &e1, || unsafe {
        launch!(k.beta, s.grid(n, false), 256, stream, s, kx, buf_p, ky)
    })?;
    let t_kcols = time_it(stream, &e0, &e1, || unsafe {
        launch!(k.cols, s.grid(n * 8, false), 256, stream, s, kx, buf_p, ky)
    })?;

    Ok(format!(
        "=== Attn Sub-Kernel Profile (B=2, T=4096, H=8, G=2, 1K docs) ===\n\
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
           columns  = {t_kcols:6.3} ms (x13 = {:6.2} ms)",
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
        let reference = kda_reference(&x);
        let mut state = [0f32; 64];
        let mut adjoint = [0f32; 64];
        let mut cache = Vec::new();
        for start in (0..x.t).step_by(32) {
            let n = 32.min(x.t - start);
            let mut prefix = vec![[0.; 64]; n];
            let mut exit = vec![[0.; 64]; n];
            let mut lower = vec![vec![0.; n]; n];
            let mut read = vec![vec![0.; n]; n * x.h];
            let mut w = vec![[0.; 64]; n];
            let mut u = vec![0.; n];
            for j in 0..n {
                let mut source = [0.; 64];
                source.copy_from_slice(&x.k[(start + j) * 64..(start + j + 1) * 64]);
                for i in j..n {
                    let t = start + i;
                    for d in 0..64 {
                        let gate = if x.reset(t) { 0. } else { x.alpha[t * 64 + d] };
                        if j == 0 {
                            prefix[i][d] = gate * if i == 0 { 1. } else { prefix[i - 1][d] };
                        }
                        if i != j {
                            source[d] *= gate;
                        }
                    }
                    if i > j {
                        lower[i][j] = x.beta[t] * dot(&source, &x.k[t * 64..]);
                    }
                    for h in 0..x.h {
                        read[i * x.h + h][j] = dot(&source, &x.q[(t * x.h + h) * 64..]);
                    }
                }
                exit[j] = source;
            }
            for i in 0..n {
                let t = start + i;
                u[i] = x.beta[t] * x.v[t * 64];
                for d in 0..64 {
                    w[i][d] = x.beta[t] * prefix[i][d] * x.k[t * 64 + d];
                }
                for j in 0..i {
                    u[i] -= lower[i][j] * u[j];
                    let (w_head, w_tail) = w.split_at_mut(i);
                    for (dst, src) in w_tail[0].iter_mut().zip(&w_head[j]) {
                        *dst -= lower[i][j] * *src;
                    }
                }
            }
            for i in 0..n {
                u[i] -= dot(&w[i], &state);
                for h in 0..x.h {
                    let q = ((start + i) * x.h + h) * 64;
                    let mut out = 0.;
                    for d in 0..64 {
                        out += state[d] * prefix[i][d] * x.q[q + d];
                    }
                    for j in 0..=i {
                        out += read[i * x.h + h][j] * u[j];
                    }
                    assert!((out - reference.out[q]).abs() < 1e-6);
                }
            }
            for d in 0..64 {
                state[d] *= prefix[n - 1][d];
                for i in 0..n {
                    state[d] += exit[i][d] * u[i];
                }
            }
            cache.push((start, n, prefix, exit, lower, read));
        }
        for (start, n, prefix, mut y, lower, read) in cache.into_iter().rev() {
            let mut z = vec![0.; n];
            for i in (0..n).rev() {
                for h in 0..x.h {
                    for j in i..n {
                        z[i] += read[j * x.h + h][i] * x.go[((start + j) * x.h + h) * 64];
                    }
                }
                for j in (i + 1..n).rev() {
                    z[i] -= lower[j][i] * z[j];
                    let (y_head, y_tail) = y.split_at_mut(j);
                    for (dst, src) in y_head[i].iter_mut().zip(&y_tail[0]) {
                        *dst -= lower[j][i] * *src;
                    }
                }
            }
            let mut next = [0.; 64];
            for d in 0..64 {
                next[d] = prefix[n - 1][d] * adjoint[d];
            }
            for i in 0..n {
                let t = start + i;
                let dv = x.beta[t] * (z[i] + dot(&y[i], &adjoint));
                assert!((dv - reference.dv[t * 64]).abs() < 1e-6);
                for d in 0..64 {
                    let mut ds = -dv * x.k[t * 64 + d];
                    for h in 0..x.h {
                        let q = (t * x.h + h) * 64;
                        ds += x.q[q + d] * x.go[q];
                    }
                    next[d] += prefix[i][d] * ds;
                }
            }
            adjoint = next;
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
