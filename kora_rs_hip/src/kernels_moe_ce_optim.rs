//! Wave32 sparse dispatch, document copy, loss and Optim510M. All arrays are contiguous,
//! row-major device storage. Build once before capture and keep the module alive through
//! replay. Bind a warmed host-pointer-mode rocBLAS handle to the same stream first.
//! Launches use stack argument storage. Calls and graph replays sharing the same
//! workspace (4 MiB for Sinkhorn, 192 KiB for routing) must run on one stream
//! or be externally synchronized, including across optimizer views.
//!
//! Safety for all unsafe entry points: provide the documented extents, positive dimensions
//! with products fitting i32, distinct writable regions unless explicitly allowed, and
//! stable addresses until all stream work and graph replays have finished.

#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use crate::hip::{HipBuffer, HipFunction, HipModule, HipRuntime, HipStream};
use crate::hiprtc::HiprtcCompiler;
use crate::rocblas::{RocblasDatatype, RocblasHandle};
use std::{ffi::c_void, path::Path, sync::Arc};

pub fn moe_tile_geometry(m: usize, e: usize) -> (usize, usize) {
    assert!(m > 0 && (2..=64).contains(&e));
    let n = 2 * m;
    let width = n.div_ceil(4 * e).max(64).next_multiple_of(64);
    (n.div_ceil(width) + e - 1, width)
}

const SOURCE: &str = r#"
#define K extern "C" __global__ void
#define D __device__ __forceinline__
using BF = unsigned short;
D float fp(BF x){return __uint_as_float(unsigned(x)<<16);}
D BF bf(float x){
    unsigned u=__float_as_uint(x);
    return (u&0x7fffffffu)>0x7f800000u ? 0x7fc0u : (u+0x7fffu+((u>>16)&1u))>>16;
}
D float roundbf(float x){return fp(bf(x));}
D int tid(){return threadIdx.x;}
D int idx(){return blockIdx.x*blockDim.x+tid();}
D int lane(){return tid()&31;}
D float wave(float x){
    for(int s=16;s;s>>=1) x+=__shfl_xor(x,s,32);
    return x;
}
// Exactly eight waves. The last barrier protects scratch on subsequent calls.
D float sum256(float x){
    __shared__ float part[8];
    x=wave(x);
    if(!lane()) part[tid()/32]=x;
    __syncthreads();
    float y=wave(lane()<8 ? part[lane()] : 0.f);
    __syncthreads();
    return y;
}
// One call per block. A word per wave avoids the LDS atomic OR emitted by
// the HIP block vote, while retaining the barrier for other staged data.
D bool any256(bool pred){
    __shared__ unsigned votes[8];
    unsigned mask=(unsigned)__ballot(pred);
    if(!lane())votes[tid()/32]=mask;
    __syncthreads();
    unsigned any=0;
    #pragma unroll
    for(int j=0;j<8;j++)any|=votes[j];
    return any!=0;
}
D float sig(float x){
    float z=expf(-fabsf(x));
    return (x<0 ? z:1.f)/(1.f+z);
}
D float logsig(float x){return fminf(x,0.f)-log1pf(expf(-fabsf(x)));}
D float clip(float x,float a,float b){return fminf(b,fmaxf(a,x));}

struct Routes { int *ids,*inv,*packed,*owner; float *prob,*counts; };
K route(const float *x,const float *bias,Routes r,int m,int e){
    int i=int(blockIdx.x)*8+(tid()>>5), l=lane();
    if(i>=m)return;
    x+=i*e;
    int prev=-1;
    for(int k=0;k<2;k++){
        const float empty=-__uint_as_float(0x7f800000u);
        int id=64; float best=empty;
        for(int j=l;j<e;j+=32) if(j!=prev){
            float v=x[j]+bias[j];
            if(isnan(v))v=empty;
            if(v>best || (v==best && j<id)){best=v;id=j;}
        }
        for(int s=16;s;s>>=1){
            float v=__shfl_xor(best,s,32); int j=__shfl_xor(id,s,32);
            if(v>best || (v==best && j<id)){best=v;id=j;}
        }
        // E >= 2. Even a real -Inf beats the sentinel on the ID tie-break.
        id=__shfl(id,0,32);
        if(!l){
            r.ids[i*2+k]=id;
            if(k){
                float a=x[prev],b=x[id];
                if(isfinite(a) && isfinite(b)){
                    float t=fmaxf(a,b);
                    a=expf(a-t); b=expf(b-t);
                    r.prob[2*i]=a/(a+b); r.prob[2*i+1]=b/(a+b);
                }else{
                    float first=isfinite(a)||isfinite(b)?1.f:.5f;
                    r.prob[2*i]=first;r.prob[2*i+1]=1.f-first;
                }
            }
        }
        prev=id;
    }
}
// Expert-major scratch makes scans over consecutive input tiles coalesced.
struct RouteTiles {int *count; float *valid; int *offset; int parts;};
struct RouteRange {
    int start,end;
    D RouteRange(int n,int parts){
        int b=blockIdx.x,q=n/parts,rem=n%parts;
        start=b*q+min(b,rem);
        end=start+q+(b<rem);
    }
};
K moe_tile_hist(Routes r,const float *valid,int n,int e,RouteTiles a){
    __shared__ unsigned char id_buf[2][256];
    __shared__ float weight_buf[2][256],vcnt[64];
    __shared__ int cnt[64];
    RouteRange range(n,a.parts);
    if(tid()<e){cnt[tid()]=0;vcnt[tid()]=0;}
    for(int s=range.start;s<range.end;s+=256){
        // Alternating buffers keep the next load disjoint from slower waves'
        // reads. The load barrier also retires reads of the previous slice.
        int buf=((s-range.start)/256)&1;
        unsigned char *ids=id_buf[buf];
        float *weight=weight_buf[buf];
        int j=s+tid();
        ids[tid()]=j<range.end?r.ids[j]:64;
        weight[tid()]=j<range.end?valid[j/2]:0.f;
        __syncthreads();
        // One wave owns each expert for the entire input tile.
        for(int h=tid()/32;h<e;h+=8){
            int c=0;float v=0;
            #pragma unroll
            for(int k=0;k<8;k++){
                int l=32*k+lane();
                bool hit=ids[l]==h;
                c+=hit;v+=hit?weight[l]:0.f;
            }
            float total=wave(float(c)),sum=wave(v);
            if(!lane()){cnt[h]+=int(total);vcnt[h]+=sum;}
        }
    }
    __syncthreads();
    if(tid()<e){
        int at=tid()*a.parts+blockIdx.x;
        a.count[at]=cnt[tid()];a.valid[at]=vcnt[tid()];
    }
}
K moe_tile_scan_layout(Routes r,int e,int tiles,int width,RouteTiles a){
    __shared__ int ends[64];
    for(int h=tid()/32;h<e;h+=8){
        int total=0;float v=0;
        for(int b=lane();b<a.parts;b+=32){
            int at=h*a.parts+b;
            total+=a.count[at];v+=a.valid[at];
        }
        for(int s=16;s;s>>=1)total+=__shfl_xor(total,s,32);
        v=wave(v);
        if(!lane()){ends[h]=(total+width-1)/width;r.counts[h]=v;}
    }
    __syncthreads();
    if(!tid())for(int h=1;h<e;h++)ends[h]+=ends[h-1];
    __syncthreads();
    for(int h=tid()/32;h<e;h+=8){
        int base=h?ends[h-1]*width:0;
        for(int first=0;first<a.parts;first+=32){
            int b=first+lane(),at=h*a.parts+b;
            int c=b<a.parts?a.count[at]:0,prefix=c;
            #pragma unroll
            for(int s=1;s<32;s*=2){
                int left=__shfl_up(prefix,s,32);
                if(lane()>=s)prefix+=left;
            }
            if(b<a.parts)a.offset[at]=base+prefix-c;
            base+=__shfl(prefix,31,32);
        }
    }
    // The last expert owns every unused reservation, even when it is empty.
    for(int i=tid();i<tiles;i+=256){
        int h=0;
        while(h+1<e && i>=ends[h])h++;
        r.owner[i]=h;
    }
}
K moe_tile_pack(Routes r,int n,int e,RouteTiles a){
    __shared__ unsigned char id_buf[2][256];
    __shared__ int pos[64];
    RouteRange range(n,a.parts);
    if(tid()<e)pos[tid()]=a.offset[tid()*a.parts+blockIdx.x];
    for(int s=range.start;s<range.end;s+=256){
        unsigned char *ids=id_buf[((s-range.start)/256)&1];
        int j=s+tid();
        ids[tid()]=j<range.end?r.ids[j]:64;
        __syncthreads();
        for(int h=tid()/32;h<e;h+=8){
            int cur=__shfl(!lane()?pos[h]:0,0,32);
            #pragma unroll
            for(int k=0;k<8;k++){
                int l=32*k+lane();
                bool hit=ids[l]==h;
                unsigned mask=(unsigned)__ballot(hit);
                if(hit){
                    int out=cur+__popc(mask&((1u<<lane())-1u));
                    r.inv[s+l]=out;r.packed[out]=(s+l)/2;
                }
                cur+=__popc(mask);
            }
            if(!lane())pos[h]=cur;
        }
    }
}
K moe_pad_tail(Routes r,int m,int e,int slots,RouteTiles a){
    int h=blockIdx.x,last=(h+1)*a.parts-1;
    int start=a.offset[last]+a.count[last];
    int end=h+1<e?a.offset[last+1]:slots;
    for(int j=start+tid();j<end;j+=256)r.packed[j]=m;
}
K gather_fwd(Routes r,const BF *x,BF *out,int n,int m,int d){
    int i=idx(); if(i<n){int row=r.packed[i/d];out[i]=row>=0&&row<m ? x[row*d+i%d] : 0;}
}
K gather_bwd(Routes r,const BF *g,float *out,int n,int d){
    int i=idx(); if(i<n){int j=i/d*2,c=i%d;out[i]=fp(g[r.inv[j]*d+c])+fp(g[r.inv[j+1]*d+c]);}
}
K combine_fwd(Routes r,const BF *x,float *out,int n,int d,float scale){
    int i=idx(); if(i<n){
        int j=i/d*2,c=i%d;
        out[i]=scale*(r.prob[j]*fp(x[r.inv[j]*d+c])+r.prob[j+1]*fp(x[r.inv[j+1]*d+c]));
    }
}
K clear_pad(Routes r,BF *dy,int n,int m,int d){
    int i=idx(); if(i<n && (unsigned)r.packed[i/d]>=(unsigned)m)dy[i]=0;
}
K combine_bwd(Routes r,const BF *y,const float *g,BF *dy,float *dp,float *dl,int d,int e,float scale){
    int i=blockIdx.x,j=2*i; float a=0,b=0,p=r.prob[j],q=r.prob[j+1];
    for(int c=tid();c<d;c+=256){
        int u=r.inv[j]*d+c,v=r.inv[j+1]*d+c; float z=g[i*d+c];
        a+=z*fp(y[u]); b+=z*fp(y[v]);
        dy[u]=bf(z*scale*p);dy[v]=bf(z*scale*q);
    }
    a=sum256(a)*scale;b=sum256(b)*scale;
    if(!tid()){dp[j]=a;dp[j+1]=b;}
    if(tid()<e){
        float dot=p*a+q*b;
        dl[i*e+tid()]=tid()==r.ids[j]?p*(a-dot):tid()==r.ids[j+1]?q*(b-dot):0.f;
    }
}
// One tile per grid row. The launch chooses aligned 16-byte transfers
// whenever the stride and both base pointers permit them.
K select_w(const int *owner,const BF *__restrict__ bank,BF *__restrict__ out,int rc,int pack){
    int t=blockIdx.y;
    const BF *src=bank+owner[t]*rc;
    BF *dst=out+t*rc;
    if(pack==8){
        // Two coalesced stripes per block. Issue both reads before either store.
        int stride=blockDim.x,j=2*blockIdx.x*stride+tid(),n=rc/8;
        const uint4 *in4=(const uint4*)src;
        uint4 *out4=(uint4*)dst;
        if(j+stride<n){
            uint4 a=in4[j],b=in4[j+stride];
            out4[j]=a;
            out4[j+stride]=b;
        }else if(j<n)out4[j]=in4[j];
    }else if(idx()<rc)dst[idx()]=src[idx()];
}
K reduce_dw(const int *owner,const float *tiles_grad,float *bank,int tiles,int rc,int accum,int pack){
    int h=blockIdx.y,c=idx()*pack;
    // Sorted owners: two ballots per 32 tiles find both endpoints without
    // serial binary searches. All lanes participate, even in the last wave.
    int start=0,end=0;
    for(int base=0;base<tiles;base+=32){
        int t=base+lane();
        int id=t<tiles?owner[t]:64;
        start+=__popc((unsigned)__ballot(id<h));
        end+=__popc((unsigned)__ballot(id<=h));
    }
    if(c>=rc || (accum && start==end))return;
    float *dst=bank+h*rc+c;
    if(pack==4){
        float4 v={0,0,0,0};
        for(int t=start;t<end;t++){
            float4 a=*(const float4*)(tiles_grad+t*rc+c);
            v.x+=a.x;v.y+=a.y;v.z+=a.z;v.w+=a.w;
        }
        if(accum){
            float4 a=*(const float4*)dst;
            v.x+=a.x;v.y+=a.y;v.z+=a.z;v.w+=a.w;
        }
        *(float4*)dst=v;
    }else{
        float v=0;
        for(int t=start;t<end;t++)v+=tiles_grad[t*rc+c];
        if(accum)*dst+=v;else *dst=v;
    }
}

// Eight wave32 rows per block, 32 columns per tile. The diagonal Witness
// reads a previous or next pair, so tiles also carry a one-row halo.
// Only linear state crosses launches. K is unshifted: source s reads key s-1.
struct State {
    float ctx[32],dc[32];
    float l0,count,peak,den,hits,rs,mass,inv,phi,pi;
    float dpeak,dsharp,dlift,dm,dphi,dot,ties,corr;
};
static_assert(sizeof(State)==82*4,"state layout");
struct Weights {
    float scale[2],beta1[2],beta2[2],credit[2],trust[2],sharp[2],cmp[3];
    float gate[64],peak,ver[64],agr[32],vg[2],vm[2],va;
};
struct Copy {
    const float *q0,*k0,*q1,*k1,*v,*ctrl,*valid,*keep;
    const int *x,*y,*doc;
    const Weights *w;
    State *st;
    float *gate,*mass,*enabled;
    int t,bos,missing;
};
struct CopyGrad {const float *dg,*dm;float *dq0,*dk0,*dq1,*dk1,*dv;};
constexpr int BQ=8,BK=32;
struct CopyBlock {
    int h,base,end,first,last,row;
    D CopyBlock(const Copy& p){
        int group=blockIdx.x/2,groups=(p.t+BQ-1)/BQ;
        h=blockIdx.x%2;base=(group/groups)*p.t;end=base+p.t;
        first=base+BQ*(group%groups);last=min(first+BQ-1,end-1);
        // Keep the row and its scalar loads uniform across the wave.
        row=first+__builtin_amdgcn_readfirstlane(tid()/32);
    }
};
D float copy_exp(float x){return __builtin_amdgcn_exp2f(x*1.4426950408889634f);}
D float distance_log(int d){return __logf(1.f+float(d));}
D float local_credit(float ratio){return fminf(3.f,log1pf(ratio)-0.6931471805599453f);}
D float peak(const State& a){return clip(a.peak,-1e4f,1e4f);}
D float sharp(const State& a){return a.count?logf(fmaxf(1.f/a.den,1e-6f)):0.f;}
D float lift(const State& a){return clip(log1pf(a.rs)-log1pf(a.hits),-3.f,3.f);}
D float gate_part(const Weights& w,const State& a,int h){
    return w.peak*peak(a)+w.trust[h]*lift(a)+w.vg[h]*a.phi;
}
K copy_mix(Copy p){
    int i=blockIdx.x,l=lane();
    State &a=p.st[2*i],&b=p.st[2*i+1];const Weights& w=*p.w;
    float dot=wave(a.ctx[l]*w.gate[l]+b.ctx[l]*w.gate[l+32]);
    float psi=wave((a.ctx[l]*a.inv)*(b.ctx[l]*b.inv)*w.agr[l])*0.1767766952966369f;
    if(!l){
        float pi=sig(p.ctrl[6*i+1]+w.cmp[0]*(peak(a)-peak(b))+w.cmp[1]*(sharp(a)-sharp(b))
            +w.cmp[2]*(lift(a)-lift(b))+a.phi*w.vm[0]-b.phi*w.vm[1]);
        a.pi=pi;b.pi=1.f-pi;
        p.gate[i]=p.ctrl[6*i]+dot+a.pi*gate_part(w,a,0)+b.pi*gate_part(w,b,1)
            +sharp(a)*w.sharp[0]+sharp(b)*w.sharp[1]+psi*w.va;
        p.mass[i]=a.pi*a.mass+b.pi*b.mass;
        p.enabled[i]=a.count?(p.keep?p.keep[i]:1.f):0.f;
    }
}

struct QueryRow {
    int x,prev,doc,y;
    float rec,self,l0,count;
};
struct Adjoint {
    float peak,den,dm,dot,ties,dpeak,dsharp,corr,dr;
};
struct SourceRow {
    int x,prev,older,doc;
};
template<bool Stats=true> D QueryRow query_row(const Copy& p,const CopyBlock& b,int i){
    const State& a=p.st[2*i+b.h];
    return {p.x[i],i>b.base?p.x[i-1]:p.missing,p.doc[i],p.y[i],
            p.ctrl[6*i+2+b.h],p.ctrl[6*i+4+b.h],Stats?a.l0:0.f,Stats?a.count:0.f};
}
template<bool WithCorr=true> D Adjoint adjoint(const State& a){
    float dr=fabsf(log1pf(a.rs)-log1pf(a.hits))<=3.f?a.dlift/(1.f+a.rs):0.f;
    return {a.peak,a.den,a.dm,a.dot,WithCorr?a.ties:0.f,a.dpeak,a.dsharp,WithCorr?a.corr:0.f,dr};
}
D bool legal(const Copy& p,const QueryRow& q,const SourceRow& k){
    return q.x!=p.bos && k.doc==q.doc && k.x!=p.bos && k.x!=p.missing && k.prev!=p.missing;
}
D bool confirm(const Copy& p,const QueryRow& q,const SourceRow& k){
    return q.x==k.prev && k.prev!=p.bos && k.older!=p.missing;
}
// The fixed row is broadcast within a wave. The other operand has a
// 33-float stride so both the column and row traversals use all 32 banks.
template<int Width> struct alignas(16) Broadcast {float v[Width];};
using Channels=Broadcast<32>;
struct Padded {float v[33];};
D void load4(Padded& row,const float *src,int c){
    // Neither the padded row nor the 82-float State requires 16-byte alignment.
#ifdef __CUDACC__
    #pragma unroll
    for(int j=0;j<4;++j) row.v[c+j]=src[c+j];
#else
    float4 vec;
    __builtin_memcpy(&vec,src+c,sizeof(vec));
    __builtin_memcpy(row.v+c,&vec,sizeof(vec));
#endif
}
// Preserve the old XOR(16,8,4,2,1) FP32 reduction tree, including for
// near-ties recomputed by the parameter-gradient kernel in the model.
#ifdef __CUDACC__
// CUDA float4 has no indexing or arithmetic operators.
struct alignas(16) Vec4 {
    float x,y,z,w;
    D float& operator[](int i) { return i==0?x:i==1?y:i==2?z:w; }
};
D Vec4 operator+(Vec4 a,Vec4 b) { return {a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w}; }
D Vec4 operator-(Vec4 a,Vec4 b) { return {a.x-b.x,a.y-b.y,a.z-b.z,a.w-b.w}; }
D Vec4 operator*(Vec4 a,Vec4 b) { return {a.x*b.x,a.y*b.y,a.z*b.z,a.w*b.w}; }
D Vec4 operator*(Vec4 a,float s) { return {a.x*s,a.y*s,a.z*s,a.w*s}; }
D Vec4 operator*(float s,Vec4 a) { return a*s; }
D Vec4& operator+=(Vec4& a,Vec4 b) { return a=a+b; }
#else
using Vec4 = float __attribute__((ext_vector_type(4)));
#endif
template<int Step=4> D Vec4 part_dot(const float *a,const float *b,int c=0){
#ifndef __CUDACC__
    #pragma clang fp contract(off)
#endif
    if constexpr(Step==32){
#ifdef __CUDACC__
        // The padded rows have only scalar alignment. Round before adding
        // so copy and pointer gradients agree on exact peak ties.
        return {__fmul_rn(a[c],b[c]),__fmul_rn(a[c+1],b[c+1]),
                __fmul_rn(a[c+2],b[c+2]),__fmul_rn(a[c+3],b[c+3])};
#else
        Vec4 va,vb;
        __builtin_memcpy(&va,a+c,sizeof(va));
        __builtin_memcpy(&vb,b+c,sizeof(vb));
        return va*vb;
#endif
    }else return part_dot<Step*2>(a,b,c)+part_dot<Step*2>(a,b,c+Step);
}
D float pair_dot(const float *a,const float *b){
    Vec4 u=part_dot(a,b);
    return (u.x+u.z)+(u.y+u.w);
}
struct Head {
    float scale,beta1,beta2,credit;
    D Head(const Weights& w,int h):scale(w.scale[h]),beta1(w.beta1[h]),
                                      beta2(w.beta2[h]),credit(w.credit[h]){}
};
D float base_score(const Copy& p,const Head& head,const QueryRow& q,const float *qi,
                   const SourceRow& k,const float *ki,int dist){
    float z=pair_dot(qi,ki)*head.scale;
    if(q.x==k.prev && k.prev!=p.bos){
        z+=head.beta1;
        if(k.older!=p.missing && q.prev==k.older)z+=head.beta2;
    }
    return z+q.rec*distance_log(dist)+(dist==0?q.self:0.f);
}
// A confirmed pair guarantees the lagged source is legal in this document.
D float ratio_at(const Copy& p,const Head& head,const QueryRow& q,const float *qi,
                 const SourceRow& k,const float *ki,int dist){
    return q.x!=p.bos?copy_exp(base_score(p,head,q,qi,k,ki,dist)-q.l0)*q.count:0.f;
}
D bool winner(float z,float mx){return fabsf(z-mx)<=2e-7f*(1.f+fabsf(mx));}
D float final_grad(const QueryRow& q,const Adjoint& a,const float *dc,const SourceRow& k,
                   const float *v,float z,float tie,float& prob){
    prob=copy_exp(z-a.peak)/a.den;
    float dv=pair_dot(dc,v)+(k.x==q.y?a.dm:0.f);
    float ds=prob*(dv-a.dot);
    if(fabsf(a.peak)<=1e4f)ds+=a.dpeak*tie;
    if(1.f/a.den>=1e-6f)ds+=a.dsharp*(tie-prob);
    return ds;
}
D float score_grad(const QueryRow& q,const Adjoint& a,const float *dc,const SourceRow& k,
                   const float *v,float z,float& prob){
    return final_grad(q,a,dc,k,v,z,winner(z,a.peak)?1.f/a.ties:0.f,prob);
}
D float successor(const Copy& p,const Head& head,const QueryRow& q,const float *qi,const Adjoint& a,
                  const float *dc,const SourceRow& k,const float *ki,const float *v,
                  int dist,float n,float p0){
    float ratio=n*p0,raw=log1pf(ratio)-0.6931471805599453f,dr=a.dr;
    if(raw<=3.f){
        float tmp,z=base_score(p,head,q,qi,k,ki,dist)+head.credit*raw;
        dr+=score_grad(q,a,dc,k,v,z,tmp)*head.credit/(1.f+ratio);
    }
    return n*dr;
}

D float wave_max(float x){
    for(int s=16;s;s>>=1)x=fmaxf(x,__shfl_xor(x,s,32));
    return x;
}
// Each wave publishes 32 weights, then becomes 32 independent channels.
// The block barrier at the end of the tile protects all subsequent writes.
template<bool Reverse> D float accumulate(float acc,const Channels& weights,const Padded *rows){
    #pragma unroll
    for(int j=0;j<BK;j++){
        int r=Reverse?BK-1-j:j;
        float w=weights.v[r];
        if(w!=0.f)acc+=w*rows[r].v[lane()];
    }
    return acc;
}

// Reuse a quarter-wave of LDS for the dQ weights. All 32 lanes own
// one score, and eight lanes publish their scores at a time.
using Stripe=Broadcast<8>;
D float query_sum(float acc,float ds,Stripe& stripe,const Padded *rows){
    #pragma unroll
    for(int base=BK-8;base>=0;base-=8){
        if((lane()&~7)==base)stripe.v[lane()&7]=ds;
        __syncwarp();
        #pragma unroll
        for(int j=7;j>=0;j--){
            float w=stripe.v[j];
            if(w!=0.f)acc+=w*rows[base+j].v[lane()];
        }
        __syncwarp();
    }
    return acc;
}
enum Pass {First,Final,Corr,Query};
template<Pass P> struct KeyTile {
    Padded k[BK+2],v[P==First?1:BK+2];
    int x[BK+4],doc[BK+4];
    // Q needs both neighbors. DC needs only the successor.
    Channels q[BQ+2],dc[P==Corr || P==Query?BQ+1:1];
    Broadcast<P==Query?8:32> weight[P==Final || P==Query?BQ:1];
    D void stage(const Copy& p,const CopyBlock& b,int lo){
        // Metadata spans [lo-3, lo+BK] for the bigram on the previous pair.
        if(tid()<BK+4){
            int j=lo+tid()-3;
            bool ok=j>=b.base && j<b.end;
            x[tid()]=ok?p.x[j]:p.missing;
            doc[tid()]=ok?p.doc[j]:0;
        }
        int c=(tid()%8)*4;
        #pragma unroll
        for(int r=tid()/8;r<BK+2;r+=BQ*4){
            int s=max(b.base+1,min(lo+r-1,b.end-1));
            load4(k[r],(b.h?p.k1:p.k0)+32*(s-1),c);
            if constexpr(P!=First)load4(v[r],p.v+64*s+32*b.h,c);
        }
    }
    D SourceRow get(const Copy& p,int r) const {
        int j=r+2,d=doc[j];
        return {x[j],doc[j-1]==d?x[j-1]:p.missing,doc[j-2]==d?x[j-2]:p.missing,d};
    }
};
static_assert(sizeof(KeyTile<Query>)<=12*1024 && sizeof(KeyTile<Corr>)<=12*1024 &&
              sizeof(KeyTile<Final>)<=12*1024,"key tile LDS budget");

// Compute the row-local adjoints before the single fused ties/correction scan.
K copy_adj(Copy p,CopyGrad g){
    int i=blockIdx.x/2,h=blockIdx.x%2,l=lane(),c=h*32+l;
    State& a=p.st[2*i+h];
    const State& other=p.st[2*i+1-h];
    const Weights& w=*p.w;
    float qi=(h?p.q1:p.q0)[32*i+l],dg=g.dg[i],dm=g.dm[i];
    float cmp=a.pi*other.pi*(dm*(a.mass-other.mass)+dg*(gate_part(w,a,h)-gate_part(w,other,1-h)));
    float dphi=(dg*a.pi*w.vg[h]+cmp*w.vm[h])*0.1767766952966369f;
    float dh=dphi*qi*w.ver[c]+dg*w.va*0.1767766952966369f*other.ctx[l]*other.inv*w.agr[l];
    float hat=a.ctx[l]*a.inv;
    float dc=dg*w.gate[c]+a.inv*(dh-hat*(wave(dh*hat)/32.f));
    float dot=wave(dc*a.ctx[l])+dm*a.pi*a.mass;
    a.dc[l]=dc;
    if(!l){
        a.dpeak=dg*a.pi*w.peak+cmp*w.cmp[0];
        a.dsharp=dg*w.sharp[h]+cmp*w.cmp[1];
        a.dlift=dg*a.pi*w.trust[h]+cmp*w.cmp[2];
        a.dm=dm*a.pi;a.dphi=dphi;a.dot=dot;a.corr=0.f;
    }
}

template<Pass P> D void scan_keys(const Copy& p,const CopyGrad& g){
    __shared__ KeyTile<P> tile;
    CopyBlock b(p);
    Head head(*p.w,b.h);
    int h=b.h,l=lane(),c=h*32+l,i=min(b.row,b.last),wrow=b.row-b.first+1;
    const float *qvec=h?p.q1:p.q0;
    State& a=p.st[2*i+h];
    const Weights& w=*p.w;
    QueryRow q=query_row<P!=First>(p,b,i);
    float qi=qvec[32*i+l];
    tile.q[wrow].v[l]=qi;
    // Validity masks CE targets only. Ignored rows can still supply Witness.
    bool active=b.row<=b.last && q.x!=p.bos && i>b.base;
    if constexpr(P!=First)active=active && q.count!=0;
    int prev=max(i-1,b.base),next=min(i+1,b.end-1);
    QueryRow before{},after{};
    Adjoint cur{},succ{};
    bool has_next=false;
    if constexpr(P!=First){
        before=query_row(p,b,prev);
        if(wrow==1)tile.q[0].v[l]=qvec[32*prev+l];
    }
    if constexpr(P==Corr || P==Query){
        tile.dc[wrow-1].v[l]=a.dc[l];
        cur=adjoint<P==Query>(a);
    }
    if constexpr(P==Query){
        after=query_row(p,b,next);
        has_next=next!=i && after.doc==q.doc && after.x!=p.bos;
        const State& n=p.st[2*next+h];
        succ=adjoint(n);
        if(wrow==BQ){
            tile.q[BQ+1].v[l]=qvec[32*next+l];
            tile.dc[BQ].v[l]=n.dc[l];
        }
    }
#ifdef __CUDACC__
    const float empty=-__uint_as_float(0x7f800000u);
#else
    const float empty=-__builtin_inff();
#endif
    float mx=empty,den=0,count=0,ctx=0,mass=0,rs=0,hits=0,ties=0,sum=0,tied=0;
    // Inactive waves still stage the tile and participate in both barriers.
    const int min_q_doc=p.doc[b.first];
    for(int hi=any256(active)?b.last:b.base;hi>b.base;hi-=BK){
        int lo=hi-BK+1;
        tile.stage(p,b,lo);
        __syncthreads();
        // The next tile ends at source lo-1, whose lagged key is lo-2.
        // Even a BOS at lo-1 cannot match. Read the shared halo before reuse.
        const bool done=tile.doc[1]<min_q_doc;
        if(active){
            int s=lo+l,r=l+1,dist=i-s;
            SourceRow k=tile.get(p,r);
            bool ok=s>b.base && dist>=0 && legal(p,q,k);
            float z=empty,ds=0;
            if(ok){
                z=base_score(p,head,q,tile.q[wrow].v,k,tile.k[r].v,dist);
                if constexpr(P==First){
                    // Independent online softmax per lane, merged once per row.
                    float top=fmaxf(mx,z);
                    den=den*copy_exp(mx-top)+copy_exp(z-top);
                    mx=top;count++;
                }else{
                    float raw=z,ratio=0,credit=0;
                    bool match=confirm(p,q,k);
                    if(match){
                        ratio=ratio_at(p,head,before,tile.q[wrow-1].v,tile.get(p,r-1),tile.k[r-1].v,dist);
                        hits++;rs+=ratio;
                        credit=log1pf(ratio)-0.6931471805599453f;
                        z+=head.credit*fminf(3.f,credit);
                    }
                    if constexpr(P==Corr){
                        bool win=winner(z,cur.peak);
                        ties+=win;
                        // This row uniquely owns the previous row's correction.
                        // Factor out the unknown reciprocal tie count until the
                        // end of the scan. Saturated credit still affects lift.
                        if(match && ratio!=0.f && credit<=3.f){
                            float tmp,coeff=ratio*head.credit/(1.f+ratio);
                            sum+=coeff*final_grad(q,cur,tile.dc[wrow-1].v,k,tile.v[r].v,z,0.f,tmp);
                            if(win)tied+=coeff;
                        }
                    }
                    if constexpr(P==Query){
                        float p0=copy_exp(raw-q.l0),extra=0,prob;
                        if(has_next && after.x==k.x){
                            SourceRow kn=tile.get(p,r+1);
                            if(kn.doc==q.doc && kn.x!=p.bos && kn.x!=p.missing)
                                extra=successor(p,head,after,tile.q[wrow+1].v,succ,tile.dc[wrow].v,
                                    kn,tile.k[r+1].v,tile.v[r+1].v,dist,q.count,p0);
                        }
                        ds=score_grad(q,cur,tile.dc[wrow-1].v,k,tile.v[r].v,z,prob)+p0*(extra-cur.corr);
                    }
                }
            }
            if constexpr(P==Final){
                float top=wave_max(fmaxf(mx,z));
                if(top!=empty){
                    float old=copy_exp(mx-top),add=copy_exp(z-top);
                    mx=top;den=den*old+add;
                    mass=mass*old+(k.x==q.y?add:0.f);
                    Channels& weights=tile.weight[wrow-1];
                    weights.v[l]=add;
                    __syncwarp();
                    ctx=accumulate<true>(old==0.f?0.f:ctx*old,weights,tile.v+1);
                }
            }
            if constexpr(P==Query){
                sum=query_sum(sum,ds==0.f?0.f:ds*head.scale,tile.weight[wrow-1],tile.k+1);
            }
        }
        __syncthreads();
        if(done)break;
    }
    if(b.row>b.last)return;
    if constexpr(P==First){
        float top=wave_max(mx);
        den=wave(den?den*copy_exp(mx-top):0.f);
        count=wave(count);
        if(!l){a.l0=count?top+logf(den):0.f;a.count=count;}
    }else if constexpr(P==Final){
        den=wave(den);mass=wave(mass);hits=wave(hits);rs=wave(rs);
        ctx=den?ctx/den:0.f;
        float inv=1.f/sqrtf(wave(ctx*ctx)/32.f+1e-5f);
        float phi=wave(qi*(ctx*inv)*w.ver[c])*0.1767766952966369f;
        a.ctx[l]=ctx;
        if(!l){
            a.peak=den?mx:0.f;a.den=den;a.hits=hits;a.rs=rs;a.mass=den?mass/den:0.f;a.inv=inv;a.phi=phi;
        }
    }else if constexpr(P==Corr){
        ties=fmaxf(wave(ties),1.f);
        sum=wave(sum);tied=wave(tied);
        if(!l){
            a.ties=ties;
            if(active){
                float slope=(fabsf(cur.peak)<=1e4f?cur.dpeak:0.f)+(1.f/cur.den>=1e-6f?cur.dsharp:0.f);
                p.st[2*prev+h].corr=a.rs*cur.dr+sum+tied*slope/ties;
            }
        }
    }else{
        (h?g.dq1:g.dq0)[32*i+l]=sum+a.dphi*a.ctx[l]*a.inv*w.ver[c];
    }
}
K copy_first(Copy p){scan_keys<First>(p,{});}
K copy_final(Copy p){scan_keys<Final>(p,{});}
K copy_corr(Copy p){scan_keys<Corr>(p,{});}
K copy_query(Copy p,CopyGrad g){scan_keys<Query>(p,g);}

// Transpose the same mapping for dK/dV. Every lane scores one query,
// then accumulates its channel from the wave's two weight vectors.
struct QueryTile {
    Padded q[BK+2],dc[BK+2];
    struct Meta {QueryRow q;int pad;};
    Meta meta[BK+2];
    Adjoint adj[BK+2];
    Channels k[BQ+2],v[BQ+2],ds[BQ],prob[BQ];
    D void stage(const Copy& p,const CopyBlock& b,int lo){
        if(tid()<BK+2){
            int i=max(b.base,min(lo+tid()-1,b.end-1));
            meta[tid()].q=query_row(p,b,i);
            adj[tid()]=adjoint(p.st[2*i+b.h]);
        }
        int c=(tid()%8)*4;
        #pragma unroll
        for(int r=tid()/8;r<BK+2;r+=BQ*4){
            int i=max(b.base,min(lo+r-1,b.end-1));
            load4(q[r],(b.h?p.q1:p.q0)+32*i,c);
            load4(dc[r],p.st[2*i+b.h].dc,c);
        }
    }
    D void fixed(const Copy& p,const CopyBlock& b,int row,int s){
        s=max(b.base,min(s,b.end-1));
        k[row].v[lane()]=(b.h?p.k1:p.k0)[32*max(b.base,s-1)+lane()];
        v[row].v[lane()]=p.v[64*s+32*b.h+lane()];
    }
};
static_assert(sizeof(QueryTile)<=16384,"query tile LDS budget");
D SourceRow source_row(const Copy& p,const CopyBlock& b,int s){
    s=max(b.base,min(s,b.end-1));
    int d=p.doc[s];
    return {p.x[s],s>b.base && p.doc[s-1]==d?p.x[s-1]:p.missing,
            s>b.base+1 && p.doc[s-2]==d?p.x[s-2]:p.missing,d};
}
K copy_kv(Copy p,CopyGrad g){
    __shared__ QueryTile tile;
    CopyBlock b(p);
    Head head(*p.w,b.h);
    int h=b.h,l=lane(),s=b.row,wrow=s-b.first+1;
    tile.fixed(p,b,wrow,s);
    if(wrow==1)tile.fixed(p,b,0,s-1);
    if(wrow==BQ)tile.fixed(p,b,BQ+1,s+1);
    SourceRow k=source_row(p,b,s),kp=source_row(p,b,s-1),kn=source_row(p,b,s+1);
    bool active=s<=b.last && k.x!=p.missing && k.x!=p.bos && k.prev!=p.missing;
    bool has_next=s+1<b.end && kn.doc==k.doc && kn.x!=p.bos && kn.x!=p.missing;
    float dk=0,dv=0;
    const int max_k_doc=p.doc[b.last];
    for(int lo=any256(active)?b.first:b.end;lo<b.end;lo+=BK){
        tile.stage(p,b,lo);
        __syncthreads();
        // The successor halo is the first query of the next tile.
        const bool done=tile.meta[BK+1].q.doc>max_k_doc;
        if(active){
            int i=lo+l,r=l+1,dist=i-s;
            const QueryRow& q=tile.meta[r].q;
            float ds=0,prob=0;
            if(dist>=0 && i<b.end && q.doc==k.doc && q.x!=p.bos){
                const Adjoint& a=tile.adj[r];
                float z=base_score(p,head,q,tile.q[r].v,k,tile.k[wrow].v,dist),p0=copy_exp(z-q.l0);
                if(confirm(p,q,k)){
                    float ratio=ratio_at(p,head,tile.meta[r-1].q,tile.q[r-1].v,kp,tile.k[wrow-1].v,dist);
                    z+=head.credit*local_credit(ratio);
                }
                float extra=0;
                if(has_next && i+1<b.end){
                    const QueryRow& next=tile.meta[r+1].q;
                    if(next.doc==q.doc && next.x==k.x)
                        extra=successor(p,head,next,tile.q[r+1].v,tile.adj[r+1],tile.dc[r+1].v,
                                        kn,tile.k[wrow+1].v,tile.v[wrow+1].v,dist,q.count,p0);
                }
                ds=score_grad(q,a,tile.dc[r].v,k,tile.v[wrow].v,z,prob)+p0*(extra-a.corr);
            }
            Channels &grad=tile.ds[wrow-1],&weight=tile.prob[wrow-1];
            grad.v[l]=ds==0.f?0.f:ds*head.scale;weight.v[l]=prob;
            __syncwarp();
            dk=accumulate<false>(dk,grad,tile.q+1);
            dv=accumulate<false>(dv,weight,tile.dc+1);
        }
        __syncthreads();
        if(done)break;
    }
    if(s>b.last)return;
    // Source zero owns the otherwise unused last key in each batch.
    int key_row=s>b.base?s-1:b.end-1;
    (h?g.dk1:g.dk0)[32*key_row+l]=dk;
    g.dv[64*s+32*h+l]=dv;
}

struct Ce {
    const void *logits;
    const int *y; const float *valid,*gate,*mass,*enabled,*guard,*scale;
    void *dl;
    float *mix,*base,*z,*dg,*dm,*dw;
    int vocab,in32,out32;
    float zloss,anchor,logit_scale;
};
D float logit(const Ce& p,int j){
    return (p.in32?((const float*)p.logits)[j]:fp(((const BF*)p.logits)[j]))*p.logit_scale;
}
// Called only for nonpositive differences. Both intrinsics map -Inf to zero.
D float fast_exp(float x){
#ifdef __CUDACC__
    return __expf(x);
#else
    // Use DualCopyDoc's native exp2. Plain exp2f also emits a denormal fixup.
    return copy_exp(x);
#endif
}
D unsigned ce_pair(float lo,float hi){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned pair;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(hi), "f"(lo));
    return pair;
#else
    return unsigned(bf(lo))|(unsigned(bf(hi))<<16);
#endif
}
template<int N> D void ce_load(const Ce& p,int at,float (&x)[N]){
    if constexpr(N==8){
        uint4 u=*(const uint4*)((const BF*)p.logits+at);
        unsigned word[4]={u.x,u.y,u.z,u.w};
        #pragma unroll
        for(int k=0;k<4;k++){
            x[2*k]=__uint_as_float(word[k]<<16)*p.logit_scale;
            x[2*k+1]=__uint_as_float(word[k]&0xffff0000u)*p.logit_scale;
        }
    }else if constexpr(N==4){
        float4 v=*(const float4*)((const float*)p.logits+at);
        x[0]=v.x*p.logit_scale;x[1]=v.y*p.logit_scale;
        x[2]=v.z*p.logit_scale;x[3]=v.w*p.logit_scale;
    }else x[0]=logit(p,at);
}
template<int N> D void ce_stats(const Ce& p,int start,float& mx,float& den,bool& bad){
    const float inf=__uint_as_float(0x7f800000u);
    for(int j=tid()*N;j<p.vocab;j+=256*N){
        float x[N],bm=-inf;
        ce_load(p,start+j,x);
        #pragma unroll
        for(int k=0;k<N;k++){
            bad|=isnan(x[k]);
            bm=fmaxf(bm,x[k]);
        }
        if(bm==-inf)continue;
        if(den==0 || bm>mx){
            den=den==0?0.f:den*fast_exp(mx-bm);
            mx=bm;
        }
        // A +Inf peak discards all finite mass. Count ties without Inf - Inf.
        float sum=0;
        if(mx==inf){
            #pragma unroll
            for(int k=0;k<N;k++)sum+=float(x[k]==inf);
        }else{
            #pragma unroll
            for(int k=0;k<N;k++)sum+=fast_exp(x[k]-mx);
        }
        den+=sum;
    }
}
template<int N> D void ce_grad(const Ce& p,int i,int start,const float *coeff){
    const float inf=__uint_as_float(0x7f800000u);
    float mx=coeff[0],scale=coeff[1],target=coeff[2];
    int y=mx==-inf?-1:p.y[i];
    for(int j=tid()*N;j<p.vocab;j+=256*N){
        float d[N]={};
        if(mx!=-inf){
            float x[N];
            ce_load(p,start+j,x);
            #pragma unroll
            for(int k=0;k<N;k++){
                float prob=mx==inf?float(x[k]==inf):fast_exp(x[k]-mx);
                d[k]=prob*scale-(j+k==y?target:0.f);
            }
        }
        int at=start+j;
        if constexpr(N==8){
            *(uint4*)((BF*)p.dl+at)=uint4{ce_pair(d[0],d[1]),ce_pair(d[2],d[3]),
                                         ce_pair(d[4],d[5]),ce_pair(d[6],d[7])};
        }else if constexpr(N==4){
            *(float4*)((float*)p.dl+at)=float4{d[0],d[1],d[2],d[3]};
        }else if(p.out32)((float*)p.dl)[at]=d[0];
        else ((BF*)p.dl)[at]=bf(d[0]);
    }
}
D void merge(float& mx,float& den,float other,float w){
    if(w==0)return;
    if(den==0){mx=other;den=w;return;}
    if(mx==other)den+=w; // Equal +Inf maxima share probability uniformly.
    else if(mx>other)den+=w*fast_exp(other-mx);
    else {den=den*fast_exp(mx-other)+w;mx=other;}
}
D void online_wave(float& mx,float& den){
    for(int s=16;s;s>>=1){
        float v=__shfl_xor(mx,s,32),w=__shfl_xor(den,s,32);
        merge(mx,den,v,w);
    }
}
K copy_ce(Ce p,const float *base_anchor_dev){
    __shared__ float maxima[8],sums[8],coeff[3];
    int i=blockIdx.x,start=i*p.vocab;
    const float inf=__uint_as_float(0x7f800000u);
    float v=p.valid[i],mx=0,den=0;
    bool bad=false;
    bool aligned=((size_t(p.logits)|size_t(p.dl))&15)==0;
    bool vec8=aligned && !p.in32 && !p.out32 && p.vocab%8==0;
    bool vec4=aligned && p.in32 && p.out32 && p.vocab%4==0;
    if(v!=0){
        if(vec8)ce_stats<8>(p,start,mx,den,bad);
        else if(vec4)ce_stats<4>(p,start,mx,den,bad);
        else ce_stats<1>(p,start,mx,den,bad);
    }
    online_wave(mx,den);
    if(!lane()){maxima[tid()/32]=mx;sums[tid()/32]=den;}
    bool invalid=any256(bad);
    if(tid()<32){
        mx=tid()<8?maxima[tid()]:0.f;den=tid()<8?sums[tid()]:0.f;
        online_wave(mx,den);
        if(!tid()){
            float base=0,mix=0,z=0,dg=0,dm=0,guard=0,w=v,dlse=0;
            bool active=v!=0 && !invalid && den>0;
            if(active){
                float ld=logf(den),lse=mx+ld,target=logit(p,start+p.y[i]);
                float lp=mx==inf?(target==inf?-ld:-inf):(target-mx)-ld;
                base=mix=-lp;
                if(p.gate){
                    guard=(clip(-ld,-12.f,0.f)+3.f)/3.f;
                    float en=p.enabled[i];
                    if(en!=0){
                        float g=p.gate[i]+guard*p.guard[0],mass=p.mass[i];
                        float lb=logsig(-g)+lp,loss=-lb,wb=v*en,wc=0;
                        // A closed gate leaves no copy branch, even for
                        // a zero-mass target with lb == -Inf.
                        if(mass>0 && g!=-inf){
                            float lc=logsig(g)+logf(fmaxf(mass,1e-30f)),t=fmaxf(lb,lc);
                            float a=expf(lb-t),b=expf(lc-t),q=wb/(a+b);
                            wb=q*a;wc=q*b;loss=-(logf(a+b)+t);
                        }
                        mix=en==1.f?loss:loss*en+base*(1.f-en);
                        dg=wb*sig(g)-wc*sig(-g);
                        if(mass>=1e-30f)dm=-wc/mass;
                        w=wb+v*(1.f-en);
                    }
                    float anchor=base_anchor_dev?base_anchor_dev[0]:p.anchor;
                    if(anchor>0)w+=v*anchor;
                }
                dlse=w;
                if(p.zloss>0){
                    z=lse*lse*p.zloss*v;
                    if(isfinite(lse))dlse+=v*p.zloss*2.f*lse;
                }
            }else if(v!=0){
                // No distribution exists. Surface the invalid loss without
                // poisoning adjacent gradients or touching a masked label.
                base=mix=inf;
            }
            p.mix[i]=mix*v;p.base[i]=base*v;p.z[i]=z;p.dg[i]=dg;p.dm[i]=dm;p.dw[i]=dg*guard;
            coeff[0]=active?mx:-inf;coeff[1]=active?dlse*p.scale[0]/den:0.f;
            coeff[2]=active?w*p.scale[0]:0.f;
        }
    }
    __syncthreads();
    if(vec8)ce_grad<8>(p,i,start,coeff);
    else if(vec4)ce_grad<4>(p,i,start,coeff);
    else ce_grad<1>(p,i,start,coeff);
}
K sum_rows(const float *x,float *out,int n,int add){
    float z=0;for(int j=tid();j<n;j+=256)z+=x[j];
    z=sum256(z);if(!tid())*out=add?*out+z:z;
}
// The host checks both the extent and the alignment of every packed operand.
// Vec4 is a native four-float vector. The BF16 shadow uses one 64-bit store.
#ifdef __CUDACC__
struct alignas(8) BF4 {
    BF v[4];
    D BF operator[](int i) const { return v[i]; }
};
#else
using BF4 = BF __attribute__((ext_vector_type(4)));
#endif
D Vec4 read4(const float *p){return *reinterpret_cast<const Vec4*>(p);}
D void write4(float *p,Vec4 v){*reinterpret_cast<Vec4*>(p)=v;}
D void shadow4(BF *p,Vec4 v){
    *reinterpret_cast<BF4*>(p)=BF4{bf(v.x),bf(v.y),bf(v.z),bf(v.w)};
}
D float total4(Vec4 v){return (v.x+v.z)+(v.y+v.w);}
K sq_norm(const float *x,float *part,int n,int pack){
    float z=0;
    if(pack==4){
        Vec4 acc={};
        for(int j=idx();j<n/4;j+=gridDim.x*256){
            Vec4 v=read4(x+4*j);acc+=v*v;
        }
        z=total4(acc);
    }else{
        for(unsigned i=idx();i<unsigned(n);i+=gridDim.x*256)z+=x[i]*x[i];
    }
    z=sum256(z);if(!tid())part[blockIdx.x]=z;
}
K check_f32_finite(const float *x,int n,unsigned *flag){
    int i=idx();
    if(i<n && !isfinite(x[i]))flag[0]=1u;
}
D bool skip_update(const unsigned *flag){return flag && flag[0]!=0u;}
struct ClipState {float sq[4],mu[4],m2[4],fires[4],norm[4],scale[4];int steps[4];};
K zclip(ClipState *p,int mask,unsigned *flag){
    const float caps[]={.85f,.65f,.90f,.55f};
    // Validate the entire step before changing any bucket's EMA or counter.
    bool bad=skip_update(flag);
    for(int i=0;i<4;i++)if((mask&(1<<i)) && !isfinite(p->sq[i]))bad=true;
    if(bad){
        if(flag)flag[0]=1u;
        for(int i=0;i<4;i++){p->scale[i]=0.f;p->norm[i]=0.f;}
        return;
    }
    for(int i=0;i<4;i++){
        p->scale[i]=1;p->norm[i]=0;
        if(!(mask&(1<<i)))continue;
        float n=sqrtf(fmaxf(0.f,p->sq[i])),threshold=p->mu[i]+2.f*sqrtf(fmaxf(p->m2[i],1e-12f));
        int step=++p->steps[i];float hard=1.35f*caps[i];
        float ceil=step>=20?clip(threshold,caps[i],hard):hard;
        p->norm[i]=n;p->scale[i]=fminf(1.f,ceil/fmaxf(n,1e-6f));
        if(p->scale[i]<1)p->fires[i]++;
        float x=step>=20?fminf(n,threshold):n;
        p->mu[i]=step==1?x:.97f*p->mu[i]+(1.f-.97f)*x;
        float d=x-p->mu[i];
        p->m2[i]=step==1?0.f:.97f*p->m2[i]+(1.f-.97f)*d*d;
    }
}
struct Adam {float lr,wd,b1,b2,eps,bc1,bc2;};
D float adam_value(float w,float m,float v,const Adam& a,float decay){
    float wi=decay>0?w*(1.f-a.lr*decay):w;
    return wi-(m/a.bc1/(sqrtf(fmaxf(0.f,v/a.bc2))+a.eps))*a.lr;
}
K adam(float *w,const float *g,float *m,float *v,BF *out,const float *scale,int bucket,
       int n,int cols,const Adam *rate,const float *snr,int pack,const unsigned *flag){
    int i=idx()*pack;if(i>=n || skip_update(flag))return;
    Adam a=*rate;float f=snr?snr[i/cols]:1.f,s=scale?scale[bucket]:1.f;
    float decay=a.wd*(snr?1.f-.85f*f:1.f);
    if(pack==4){
        Vec4 grad=read4(g+i)*s*f;
        Vec4 mn=read4(m+i)*a.b1+grad*(1.f-a.b1);
        Vec4 vn=read4(v+i)*a.b2+grad*grad*(1.f-a.b2);
        Vec4 next=read4(w+i);
        #pragma unroll
        for(int j=0;j<4;j++)next[j]=adam_value(next[j],mn[j],vn[j],a,decay);
        write4(m+i,mn);write4(v+i,vn);write4(w+i,next);
        if(out)shadow4(out+i,next);
    }else{
        float grad=g[i]*s*f;
        float mn=m[i]*a.b1+grad*(1.f-a.b1),vn=v[i]*a.b2+grad*grad*(1.f-a.b2);
        float next=adam_value(w[i],mn,vn,a,decay);
        m[i]=mn;v[i]=vn;w[i]=next;if(out)out[i]=bf(next);
    }
}
K identity_logit_softcap(float *w,const float *ctrl,int n,const unsigned *flag){
    int i=idx();
    if(i<n && !skip_update(flag) && w[i]>2.5f)
        w[i]-=(w[i]-2.5f)*(.004f*ctrl[0]);
}
K mhc_rownorm_softcap(float *w,const float *ctrl,int cols,const unsigned *flag){
    if(skip_update(flag) || ctrl[0]<=0.f)return;
    w+=blockIdx.x*cols;
    float sq=0.f;
    for(unsigned j=tid();j<unsigned(cols);j+=256)sq+=w[j]*w[j];
    float nr=fmaxf(sqrtf(sum256(sq)),1e-8f);
    if(nr>.50f){
        float shrink=fmaxf(0.f,1.f-(1.f/nr)*.50f),alpha=.005f*ctrl[0];
        for(unsigned j=tid();j<unsigned(cols);j+=256)w[j]-=w[j]*shrink*alpha;
    }
}
D int orient(int i,int r,int c,bool tr){
    return tr?(i/(r*c))*(r*c)+(i%c)*r+(i/c)%r:i;
}
template<class T> D T nesterov(T& m,T z,float beta,bool ema,float alpha){
    // Burn interpolates twice, preserving its separately rounded EMA weight.
    m=ema?m+(z-m)*alpha:beta*m+z;
    return ema?m+(z-m)*(1.f-beta):z+beta*m;
}
K lookahead(float *m,const float *g,float *u,BF *cast,const float *scale,int bucket,
            int n,int r,int c,float beta,int ema,int tr,float prescale,const float *snr,int pack,
            float alpha,const unsigned *flag){
    int i=idx()*pack;if(i>=n)return;
    if(skip_update(flag)){
        for(int j=0;j<pack;j++){
            int k=orient(i+j,r,c,tr);u[k]=0.f;if(cast)cast[k]=0;
        }
        return;
    }
    float s=scale?scale[bucket]:1.f,f=snr?snr[i/c]:1.f;
    if(pack==4){
        Vec4 a=read4(m+i),b=nesterov(a,read4(g+i)*s*f,beta,ema,alpha);
        write4(m+i,a);write4(u+i,b);
        if(cast)shadow4(cast+i,b*prescale);
    }else{
        float a=m[i],b=nesterov(a,g[i]*s*f,beta,ema,alpha);
        m[i]=a;int j=orient(i,r,c,tr);u[j]=b;if(cast)cast[j]=bf(b*prescale);
    }
}
K polar_norm(const float *x,const BF *square,float *sc,int n,float init){
    int base=blockIdx.x*n;float z=0;
    for(int j=tid();j<n;j+=256){
        float v=square?fp(square[base+j]):x[base+j];z+=v*v;
    }
    z=sqrtf(sum256(z));
    if(!tid())sc[blockIdx.x]=square?.97f*powf(fmaxf(z,1e-12f),-.25f):init/fmaxf(z,1e-7f);
}
K polar_cast(const float *u,BF *x,const float *sc,int n,int r,int c,int pack){
    int i=idx()*pack;if(i>=n)return;
    float s=sc[i/(r*c)];
    if(pack==4)shadow4(x+i,read4(u+i)*s);
    else x[orient(i,r,c,r>c)]=bf(u[i]*s);
}
K polar_poly(BF *gram,const BF *sq,const float *sc,int n,int size,float b,float c){
    int i=idx();if(i>=n)return;
    float s=sc?sc[i/size]:1.f,t=s*s;
    gram[i]=bf(roundbf(fp(gram[i])*roundbf(t*b))+roundbf(fp(sq[i])*roundbf(t*t*c)));
}
K polar_axpy(BF *x,const BF *y,const float *sc,int n,int size,float a){
    int i=idx();if(i>=n)return;
    float s=sc?sc[i/size]:1.f;
    x[i]=bf(roundbf(fp(x[i])*roundbf(s*a))+roundbf(fp(y[i])*roundbf(s)));
}
K polar_rows(const BF *x,float *ema,float *energy,int r,int c,const unsigned *flag){
    int row=blockIdx.x;float z=0;
    if(skip_update(flag)){if(!tid())energy[row]=0.f;return;}
    for(int j=tid();j<c;j+=256){
        float v=fp(x[orient(row*c+j,r,c,r>c)]);z+=v*v;
    }
    z=sum256(z)/c;
    if(!tid()){energy[row]=z;ema[row]+=(z-ema[row])*.05f;}
}
D float rms_inv(float x){return 1.f/(sqrtf(fmaxf(x,0.f))+1e-8f);}
K polar_ratio(const float *ema,const float *energy,float *sc,int r){
    float a=0,b=0;
    for(int j=tid();j<r;j+=256){
        int k=blockIdx.x*r+j;float f=rms_inv(ema[k]);a+=energy[k];b+=energy[k]*(f*f);
    }
    a=sum256(a);b=sum256(b);
    if(!tid())sc[blockIdx.x]=sqrtf(a/fmaxf(b,1e-30f));
}
D float cautious_value(float v,float u,float lr,float wd){
    return v-(u*v>0?v:0.f)*(lr*wd)-lr*u;
}
K cautious(float *w,BF *out,const BF *x,const float *ema,const float *sc,int n,int r,int c,
           const float *rate,float mult,float wd,int tr,int pack,const unsigned *flag){
    int i=idx()*pack;if(i>=n || skip_update(flag))return;
    float f=rms_inv(ema[i/c])*sc[i/(r*c)],lr=rate[0]*mult;
    if(pack==4){
        BF4 dir=*reinterpret_cast<const BF4*>(x+i);
        Vec4 v=read4(w+i);
        #pragma unroll
        for(int j=0;j<4;j++)v[j]=cautious_value(v[j],fp(dir[j])*f,lr,wd);
        write4(w+i,v);if(out)shadow4(out+i,v);
    }else{
        float u=fp(x[orient(i,r,c,r>c)])*f;
        int j=orient(i,r,c,tr);float v=cautious_value(w[j],u,lr,wd);
        w[j]=v;if(out)out[j]=bf(v);
    }
}

struct Table {
    const float *g;float *mom,*a,*b,*snr,*w;
    BF *shadow;const float *rate,*scale;
    int rows,cols,bos,bucket;float wd;
};
// Reconstruct lookahead from updated momentum. Pure balancing only reads g.
template<class T> D T direction(T m,T g){return m+(g-m)*(1.f-.95f);}
template<bool momentum> D float look(const Table& p,int i,int r,float scale){
    if constexpr(!momentum)return p.g[i];
    return direction(p.mom[i],p.g[i]*scale*p.snr[r]);
}
enum RowOp { Rho, Init, Balance };
template<RowOp op,class T> D T row_value(const Table& p,int r,int j,float scale,float snr,
                                        float a,float inv){
    int i=r*p.cols+j;
    T v=*reinterpret_cast<const T*>(p.g+i);
    if constexpr(op==Rho)return v*scale;
    if(p.mom){
        T g=v*scale*snr;
        T m=*reinterpret_cast<const T*>(p.mom+i);
        if constexpr(op==Init){
            m+=(g-m)*.05f;
            *reinterpret_cast<T*>(p.mom+i)=m;
        }
        v=direction(m,g);
    }
    if constexpr(op==Balance)v=(v*a)*(*reinterpret_cast<const T*>(p.b+j)*inv);
    return v;
}
template<RowOp op,bool narrow> D void table_row(Table p,float inv=1.f){
    int r=narrow?(int(blockIdx.x)*8+(tid()>>5)):int(blockIdx.x);
    if(r>=p.rows)return;
    float scale=(op==Rho || p.mom) && p.scale?p.scale[p.bucket]:1.f;
    float snr=op!=Rho && p.mom?p.snr[r]:1.f;
    float a=op==Balance?p.a[r]:1.f,z=0;
    int first=narrow?lane():tid();
    // A whole wave owns a short row, so no workgroup barrier is needed.
    if(!narrow && !(p.cols&3) && !((size_t(p.g)|size_t(p.mom)|
                                   (op==Balance?size_t(p.b):0))&15)){
        Vec4 acc={};
        for(int j=first;j<p.cols/4;j+=256){
            Vec4 v=row_value<op,Vec4>(p,r,4*j,scale,snr,a,inv);
            acc+=v*v;
        }
        z=total4(acc);
    }else{
        for(int j=first;j<p.cols;j+=narrow?32:256){
            float v=row_value<op,float>(p,r,j,scale,snr,a,inv);
            z+=v*v;
        }
    }
    z=narrow?wave(z):sum256(z);
    if(!first){
        if constexpr(op==Rho)p.snr[r]=sqrtf(z);
        else if constexpr(op==Init)p.a[r]=sqrtf(z);
        else p.a[r]=z>0?a*inv/(sqrtf(z)+1e-20f):0.f;
    }
}
K row_rho(Table p){table_row<Rho,false>(p);}
K row_rho_wave(Table p){table_row<Rho,true>(p);}
K sink_init(Table p,const unsigned *flag){
    if(skip_update(flag))p.mom=nullptr;
    table_row<Init,false>(p);
}
K sink_init_wave(Table p,const unsigned *flag){
    if(skip_update(flag))p.mom=nullptr;
    table_row<Init,true>(p);
}
K sink_row(Table p,float inv){table_row<Balance,false>(p,inv);}
K sink_row_wave(Table p,float inv){table_row<Balance,true>(p,inv);}

// One independent block per slice. Both passes traverse adjacent row norms.
K row_snr(Table p){
    int len=p.rows/gridDim.x,base=blockIdx.x*len;
    float sum=0,count=0;
    float *rho=p.snr+base;
    bool packed=!(len&3) && !(size_t(rho)&15);
    if(packed){
        for(int j=tid();j<len/4;j+=256){
            Vec4 v=read4(rho+4*j);
            #pragma unroll
            for(int k=0;k<4;k++)if(base+4*j+k!=p.bos){
                sum+=v[k];count+=p.bos>=0 || v[k]>0;
            }
        }
    }else{
        for(int j=tid();j<len;j+=256)if(base+j!=p.bos){
            float v=rho[j];sum+=v;count+=p.bos>=0 || v>0;
        }
    }
    sum=sum256(sum);count=sum256(count);
    float tau=.25f*fmaxf(sum/fmaxf(1.f,count),1e-8f);
    if(packed){
        for(int j=tid();j<len/4;j+=256){
            Vec4 v=read4(rho+4*j);
            #pragma unroll
            for(int k=0;k<4;k++)v[k]=base+4*j+k==p.bos?1.f:v[k]/(v[k]+tau);
            write4(rho+4*j,v);
        }
    }else{
        for(int j=tid();j<len;j+=256){
            float v=rho[j];rho[j]=base+j==p.bos?1.f:v/(v+tau);
        }
    }
}
K sink_mask(Table p){
    float z=0;for(int j=tid();j<p.rows;j+=256)z+=p.a[j];
    float thresh=sum256(z)/p.rows*1e-3f;
    for(int j=tid();j<p.rows;j+=256)p.a[j]=p.a[j]>thresh?1.f/(p.a[j]+1e-20f):0.f;
    for(int j=tid();j<p.cols;j+=256)p.b[j]=1.f;
}
// Specialize outside the loop so the compiler can issue independent loads
// for multiple rows before waiting on any one momentum reconstruction.
template<bool center,bool momentum>
D void stripe(const Table& p,int c,unsigned start,unsigned end,float& x,float& y){
    float scale=momentum && p.scale?p.scale[p.bucket]:1.f;
    float b=p.b[c];
    if constexpr(center)b*=sqrtf(float(p.cols));
    #pragma unroll 4
    for(unsigned r=start;r<end;r+=8){
        int i=r*p.cols+c;
        float u=(look<momentum>(p,i,r,scale)*p.a[r])*b;
        if constexpr(center){
            float old=p.w[i],next=old-(*p.rate)*u;
            x+=r==unsigned(p.bos)?0.f:old;
            y+=r==unsigned(p.bos)?0.f:next;
        }else x+=u*u;
    }
}
// A wave reads 32 adjacent columns. Eight waves split the rows of one
// stripe, then the first wave reduces each column down the LDS tile.
template<bool center,bool finish>
D void columns(Table p,float *part,int first,int width,int stripes,float gamma){
    __shared__ float sm[center?2:1][8][32];
    int l=lane(),w=tid()/32,j=blockIdx.x*32+l,c=first+j;
    constexpr int planes=center?2:1;
    float x=0,y=0;
    if(j<width){
        if constexpr(finish){
            for(int k=w;k<stripes;k+=8){
                int off=k*planes*width+j;
                x+=part[off];
                if constexpr(center)y+=part[off+width];
            }
        }else{
            unsigned span=(p.rows-1)/gridDim.y+1,lo=blockIdx.y*span;
            unsigned hi=lo+span < unsigned(p.rows) ? lo+span : unsigned(p.rows);
            if(center || p.mom)stripe<center,true>(p,c,lo+w,hi,x,y);
            else stripe<false,false>(p,c,lo+w,hi,x,y);
        }
    }
    sm[0][w][l]=x;
    if constexpr(center)sm[1][w][l]=y;
    __syncthreads();
    if(w || j>=width)return;
    #pragma unroll
    for(int k=1;k<8;k++){
        x+=sm[0][k][l];
        if constexpr(center)y+=sm[1][k][l];
    }
    if constexpr(!finish){
        int off=blockIdx.y*planes*width+j;
        part[off]=x;
        if constexpr(center)part[off+width]=y;
    }else if constexpr(center){
        // Reuse stripe zero only after all eight waves read their inputs.
        float old=x/(p.rows-1),next=y/(p.rows-1);
        part[j]=next-old;
        part[width+j]=old*(.1f*(*p.rate));
    }else p.b[c]=x>0?p.b[c]/(sqrtf(x)+1e-20f)*gamma:0.f;
}
K sink_col(Table p,float *part,int first,int width){
    columns<false,false>(p,part,first,width,0,0);
}
K sink_col_finish(Table p,float *part,int first,int width,int stripes,float gamma){
    columns<false,true>(p,part,first,width,stripes,gamma);
}
K sink_center(Table p,float *part,int first,int width){
    columns<true,false>(p,part,first,width,0,0);
}
K sink_center_finish(Table p,float *part,int first,int width,int stripes,float gamma){
    columns<true,true>(p,part,first,width,stripes,gamma);
}
template<bool momentum> D float balanced(const Table& p,int i,int r,int c){
    float scale=momentum && p.scale?p.scale[p.bucket]:1.f;
    return (look<momentum>(p,i,r,scale)*p.a[r])*(p.b[c]*sqrtf(float(p.cols)));
}
K sink_out(Table p,float *out){
    int i=idx();if(i<p.rows*p.cols)out[i]=balanced<false>(p,i,i/p.cols,i%p.cols);
}
K sink_update(Table p,const float *part,int first,int width,const unsigned *flag){
    int flat=idx();if(flat>=p.rows*width || skip_update(flag))return;
    int r=flat/width,j=flat%width,c=first+j;
    int i=width==p.cols?flat:r*p.cols+c;
    float lr=*p.rate,u=balanced<true>(p,i,r,c),z;
    if(p.bos>=0){
        z=p.w[i]-lr*u;
        if(r!=p.bos)z=z-part[j]-part[width+j];
    }else{
        float f=p.snr[r];
        z=p.w[i]*(1.f-lr*p.wd*(1.f-.85f*f))-lr*(f>0?u:0.f);
    }
    p.w[i]=z;if(p.shadow)p.shadow[i]=bf(z);
}
static_assert(sizeof(Routes)==48 && sizeof(Weights)==724 && sizeof(Copy)==144 &&
    sizeof(CopyGrad)==56 && sizeof(Ce)==144 && sizeof(ClipState)==112 &&
    sizeof(Adam)==28 && sizeof(Table)==96,"unexpected kernel ABI");
"#;

/// IDs, inverse and probabilities are [M,2], counts [E], owners [tiles],
/// packed [tiles,width] with M as the padding sentinel.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeRoutes {
    pub ids: *mut i32,
    pub inv: *mut i32,
    pub packed: *mut i32,
    pub owner: *mut i32,
    pub prob: *mut f32,
    pub counts: *mut f32,
}

/// Head scales include the clamped exponential and inverse square root of 32.
/// Zero the last three weighting fields to disable V5.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CopyWeights {
    pub scale: [f32; 2],
    pub beta1: [f32; 2],
    pub beta2: [f32; 2],
    pub credit: [f32; 2],
    pub trust: [f32; 2],
    pub sharp: [f32; 2],
    pub cmp: [f32; 3],
    pub gate: [f32; 64],
    pub peak: f32,
    pub ver: [f32; 64],
    pub agr: [f32; 32],
    pub vg: [f32; 2],
    pub vm: [f32; 2],
    pub va: f32,
}
pub const COPY_SCRATCH_F32_PER_TOKEN: usize = 2 * 82;

/// Q/K are RMS-normalized [M,32] per head before the key lag. V is [M,2,32].
/// ctrl [M,6] holds gate projection including bias, mix, two recency and two
/// self biases (already tanh-scaled). IDs are contiguous document runs within
/// each batch. Validity masks CE targets only, so ignored tokens remain sources.
/// keep is a nullable [M] dropout mask. All other vectors are [M].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CopyDoc {
    pub q0: *const f32,
    pub k0: *const f32,
    pub q1: *const f32,
    pub k1: *const f32,
    pub v: *const f32,
    pub ctrl: *const f32,
    pub valid: *const f32,
    pub keep: *const f32,
    pub x: *const i32,
    pub y: *const i32,
    pub doc: *const i32,
    pub w: *const CopyWeights,
    pub scratch: *mut f32,
    pub gate: *mut f32,
    pub mass: *mut f32,
    pub enabled: *mut f32,
    pub t: i32,
    pub bos: i32,
    pub missing: i32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CopyGrad {
    pub dg: *const f32,
    pub dm: *const f32,
    pub dq0: *mut f32,
    pub dk0: *mut f32,
    pub dq1: *mut f32,
    pub dk1: *mut f32,
    pub dv: *mut f32,
}

/// Logits and dl are [rows,vocab], with independent 0=BF16, 1=FP32 flags.
/// Gate, mass, enabled and guard must all be present or all null. Guard and
/// scale are device scalars. All six output vectors are unscaled [rows].
/// A NaN or all -Inf row reports infinite base/mix loss and zero gradients.
/// Tied +Inf logits share mass. Their Z-loss is infinite when enabled and
/// contributes no derivative. A zero valid mask always zeros every output.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CopyCe {
    pub logits: *const c_void,
    pub y: *const i32,
    pub valid: *const f32,
    pub gate: *const f32,
    pub mass: *const f32,
    pub enabled: *const f32,
    pub guard: *const f32,
    pub scale: *const f32,
    pub dl: *mut c_void,
    pub mix: *mut f32,
    pub base: *mut f32,
    pub z: *mut f32,
    pub dg: *mut f32,
    pub dm: *mut f32,
    pub dw: *mut f32,
    pub vocab: i32,
    pub in32: i32,
    pub out32: i32,
    pub zloss: f32,
    pub anchor: f32,
    /// Forward multiplier before softmax. dl is dL/d(scaled logits) times
    /// scale[0]. Include this multiplier in the caller's chain rule exactly
    /// once when propagating dl to the original, unscaled logits.
    pub logit_scale: f32,
}

#[derive(Default, Copy, Clone)]
#[repr(C)]
pub struct ZClip4 {
    pub sq: [f32; 4],
    pub mu: [f32; 4],
    pub m2: [f32; 4],
    pub fires: [f32; 4],
    pub norm: [f32; 4],
    pub scale: [f32; 4],
    pub steps: [i32; 4],
}
/// Bias correction divisors are 1-beta^step. Update this device record between replays.
#[derive(Copy, Clone)]
#[repr(C)]
pub struct AdamRate {
    pub lr: f32,
    pub wd: f32,
    pub b1: f32,
    pub b2: f32,
    pub eps: f32,
    pub bc1: f32,
    pub bc2: f32,
}
/// For N matrices of shape [R,C], allocate BF16 x and product [N,R*C],
/// gram and square [N,min(R,C)^2], FP32 scale [N], energy [N,R].
#[derive(Copy, Clone)]
pub struct PolarBuffers {
    pub x: *mut u16,
    pub product: *mut u16,
    pub gram: *mut u16,
    pub square: *mut u16,
    pub scale: *mut f32,
    pub energy: *mut f32,
}
/// a and snr have length rows, b has length cols. Momentum and weights are
/// persistent [rows,cols]. A negative BOS selects four equal HashGuard slices.
/// Shadow and bucket-scale pointers are optional. Rate is a device scalar.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SinkhornTable {
    pub g: *const f32,
    pub mom: *mut f32,
    pub a: *mut f32,
    pub b: *mut f32,
    pub snr: *mut f32,
    pub w: *mut f32,
    pub shadow: *mut u16,
    pub rate: *const f32,
    pub scale: *const f32,
    pub rows: i32,
    pub cols: i32,
    pub bos: i32,
    pub bucket: i32,
    pub wd: f32,
}
const _: () = {
    assert!(size_of::<RouteTiles>() == 32);
    assert!(size_of::<MoeRoutes>() == 48 && size_of::<CopyWeights>() == 724);
    assert!(size_of::<CopyDoc>() == 144 && size_of::<CopyGrad>() == 56);
    assert!(size_of::<CopyCe>() == 144 && size_of::<ZClip4>() == 112);
    assert!(size_of::<AdamRate>() == 28 && size_of::<SinkhornTable>() == 96);
};

const POLAR: [[f64; 3]; 4] = [
    [8.2987034914, -24.4304981482, 18.0903041931],
    [3.9152209605, -2.9211302322, 0.5592232598],
    [3.1746036571, -2.3804328339, 0.4978263935],
    [2.1894628398, -1.5672206835, 0.4078871580],
];

struct SinkPartials(HipBuffer<f32>);

const ROUTE_PARTS: u32 = 256;
const ROUTE_CAPACITY: usize = ROUTE_PARTS as usize * 64;
struct RouteWorkspace {
    count: HipBuffer<i32>,
    valid: HipBuffer<f32>,
    offset: HipBuffer<i32>,
}

#[repr(C)]
struct RouteTiles {
    count: *mut i32,
    valid: *mut f32,
    offset: *mut i32,
    parts: i32,
}

// SAFETY: only passed by value to launches. The owner orders writes before replay
// and keeps the device scalar alive for the lifetime of the captured graph.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct UpdateFlag(*mut u32);
unsafe impl Send for UpdateFlag {}
unsafe impl Sync for UpdateFlag {}

// SAFETY: this allocation owns only device memory and is never dereferenced
// on the host. The unsafe launch contract requires serialized workspace use
// through the last graph replay, including when an Arc crosses threads.
unsafe impl Send for SinkPartials {}
unsafe impl Sync for SinkPartials {}
// SAFETY: the same device-only storage and serialization contract applies to routing.
unsafe impl Send for RouteWorkspace {}
unsafe impl Sync for RouteWorkspace {}

macro_rules! module {
    ($($name:ident),+ $(,)?)=>{
        pub struct MoeCeOptimKernels{
            $($name:HipFunction,)+
            sink_partials:Arc<SinkPartials>,
            route_workspace:Arc<RouteWorkspace>,
            update_flag:UpdateFlag,
            _module:Arc<HipModule>,
        }
        impl MoeCeOptimKernels{
            pub fn new(hip:&Arc<HipRuntime>,hiprtc:&HiprtcCompiler,arch:&str)->Result<Self,String>{
                let target=format!("--offload-arch={arch}");
                let code=hiprtc.compile_cached(Path::new(".hip_cache"),"moe_ce_optim.hip",SOURCE,&[&target,"-O3","-std=c++17"])?;
                let m=hip.load_module_data(&code)?;
                Ok(Self {
                    $($name:m.function(stringify!($name))?,)+
                    sink_partials: Arc::new(SinkPartials(hip.alloc(2 * SINK_PLANE as usize)?)),
                    route_workspace: Arc::new(RouteWorkspace {
                        count:hip.alloc(ROUTE_CAPACITY)?,
                        valid:hip.alloc(ROUTE_CAPACITY)?,
                        offset:hip.alloc(ROUTE_CAPACITY)?,
                    }),
                    update_flag:UpdateFlag(std::ptr::null_mut()),
                    _module: Arc::new(m),
                })
            }
            /// Create an optimizer view before capture. The model's shared instance
            /// is unchanged. Both views share the Sinkhorn and routing workspaces.
            /// A non-null device u32 guards all weight and moment writes in this
            /// module, including NorMuon and both softcaps. Clear once per step,
            /// enqueue all checks and checked ZClip, then update. Guard external
            /// optimizer kernels separately with the same flag.
            pub unsafe fn with_update_nonfinite_flag(&self,flag:*mut u32)->Self{
                Self {
                    $($name:self.$name.clone(),)+
                    sink_partials:Arc::clone(&self.sink_partials),
                    route_workspace:Arc::clone(&self.route_workspace),
                    update_flag:UpdateFlag(flag),
                    _module:Arc::clone(&self._module),
                }
            }
        }
    }
}
module!(
    route,
    moe_tile_hist,
    moe_tile_scan_layout,
    moe_tile_pack,
    moe_pad_tail,
    gather_fwd,
    gather_bwd,
    combine_fwd,
    clear_pad,
    combine_bwd,
    select_w,
    reduce_dw,
    copy_first,
    copy_final,
    copy_mix,
    copy_adj,
    copy_corr,
    copy_query,
    copy_kv,
    copy_ce,
    sum_rows,
    sq_norm,
    check_f32_finite,
    zclip,
    adam,
    identity_logit_softcap,
    mhc_rownorm_softcap,
    lookahead,
    polar_norm,
    polar_cast,
    polar_poly,
    polar_axpy,
    polar_rows,
    polar_ratio,
    cautious,
    row_rho,
    row_rho_wave,
    row_snr,
    sink_init,
    sink_init_wave,
    sink_mask,
    sink_col,
    sink_col_finish,
    sink_center,
    sink_center_finish,
    sink_row,
    sink_row_wave,
    sink_out,
    sink_update
);

fn arg<T>(v: &T) -> *mut c_void {
    std::ptr::from_ref(v).cast_mut().cast()
}
fn blocks(n: i32) -> u32 {
    (n as u32).div_ceil(256)
}
// Four FP32 values and their four BF16 shadows must each fit one aligned load.
// Null optional operands contribute zero to the address masks.
fn optim_pack(span: i32, fp32: usize, bf16: usize) -> i32 {
    if span % 4 == 0 && fp32 & 15 == 0 && bf16 & 7 == 0 {
        4
    } else {
        1
    }
}

const SINK_PLANE: i32 = 64 * 8192;
fn sink_stripes(rows: i32, width: i32) -> i32 {
    (blocks(rows) as i32).min(64).min(SINK_PLANE / width)
}
fn sink_narrow(rows: i32, cols: i32) -> bool {
    cols <= 64 && rows <= 67_108_864
}
fn sink_rows(rows: i32, cols: i32) -> u32 {
    if sink_narrow(rows, cols) {
        (rows as u32).div_ceil(8)
    } else {
        rows as u32
    }
}

fn packed_grid<T>(src: *const T, dst: *mut T, rc: i32, rows: i32) -> ([u32; 3], i32) {
    let width = (16 / size_of::<T>()) as i32;
    let pack = if rc % width == 0 && (src.addr() | dst.addr()) & 15 == 0 {
        width
    } else {
        1
    };
    (
        [(rc as u32 / pack as u32).div_ceil(128), rows as u32, 1],
        pack,
    )
}

fn select_grid(src: *const u16, dst: *mut u16, rc: i32, tiles: i32) -> ([u32; 3], i32) {
    let (mut grid, pack) = packed_grid(src, dst, rc, tiles);
    if pack == 8 {
        grid[0] = grid[0].div_ceil(2);
    }
    (grid, pack)
}

const COPY_WAVES: u32 = 8;
const COPY_THREADS: u32 = 32 * COPY_WAVES;
fn copy_blocks(m: i32, t: i32) -> u32 {
    2 * (m / t) as u32 * (t as u32).div_ceil(COPY_WAVES)
}
macro_rules! run {
    ($f:expr,$st:expr,$grid:expr,$threads:expr,$($arg:expr),+ $(,)?)=>{
        unsafe{$f.launch([$grid as u32,1,1],[$threads,1,1],0,$st,&mut [$(arg(&$arg)),+])}
    }
}
type Launch = Result<(), String>;
impl MoeCeOptimKernels {
    /// Serialize routing and replays using this instance or its optimizer views.
    pub unsafe fn moe_route_and_pack(
        &self,
        s: &HipStream,
        m: i32,
        e: i32,
        x: *const f32,
        bias: *const f32,
        valid: *const f32,
        r: MoeRoutes,
    ) -> Launch {
        if m <= 0 || !(2..=64).contains(&e) || m > i32::MAX / e {
            return Err("invalid top-2 routing dimensions".into());
        }
        let (t, w) = moe_tile_geometry(m as usize, e as usize);
        let slots = i32::try_from(t * w).map_err(|_| "too many padded routing slots")?;
        let (t, w, n) = (t as i32, w as i32, 2 * m);
        let parts = (n as u32).div_ceil(1024).clamp(1, ROUTE_PARTS);
        let workspace = &self.route_workspace;
        let a = RouteTiles {
            count: workspace.count.as_ptr().cast_mut(),
            valid: workspace.valid.as_ptr().cast_mut(),
            offset: workspace.offset.as_ptr().cast_mut(),
            parts: parts as i32,
        };
        run!(self.route, s, (m as u32).div_ceil(8), 256, x, bias, r, m, e)?;
        run!(self.moe_tile_hist, s, parts, 256, r, valid, n, e, a)?;
        run!(self.moe_tile_scan_layout, s, 1, 256, r, e, t, w, a)?;
        run!(self.moe_tile_pack, s, parts, 256, r, n, e, a)?;
        run!(self.moe_pad_tail, s, e, 256, r, m, e, slots, a)
    }
    /// slots = tiles * width.
    pub unsafe fn moe_gather_bf16_fwd(
        &self,
        s: &HipStream,
        r: MoeRoutes,
        x: *const u16,
        out: *mut u16,
        m: i32,
        d: i32,
        slots: i32,
    ) -> Launch {
        run!(
            self.gather_fwd,
            s,
            blocks(slots * d),
            256,
            r,
            x,
            out,
            slots * d,
            m,
            d
        )
    }
    pub unsafe fn moe_gather_bf16_bwd(
        &self,
        s: &HipStream,
        r: MoeRoutes,
        g: *const u16,
        dx: *mut f32,
        m: i32,
        d: i32,
    ) -> Launch {
        run!(self.gather_bwd, s, blocks(m * d), 256, r, g, dx, m * d, d)
    }
    pub unsafe fn moe_combine_bf16_fwd(
        &self,
        s: &HipStream,
        r: MoeRoutes,
        y: *const u16,
        out: *mut f32,
        m: i32,
        d: i32,
        scale: f32,
    ) -> Launch {
        run!(
            self.combine_fwd,
            s,
            blocks(m * d),
            256,
            r,
            y,
            out,
            m * d,
            d,
            scale
        )
    }
    pub unsafe fn moe_combine_bf16_bwd(
        &self,
        s: &HipStream,
        r: MoeRoutes,
        y: *const u16,
        g: *const f32,
        dy: *mut u16,
        dp: *mut f32,
        dl: *mut f32,
        m: i32,
        d: i32,
        e: i32,
        scale: f32,
    ) -> Launch {
        let (t, w) = moe_tile_geometry(m as usize, e as usize);
        let n = (t * w) as i32 * d;
        run!(self.clear_pad, s, blocks(n), 256, r, dy, n, m, d)?;
        run!(
            self.combine_bwd,
            s,
            m,
            256,
            r,
            y,
            g,
            dy,
            dp,
            dl,
            d,
            e,
            scale
        )
    }
    pub unsafe fn moe_select_weight_bf16(
        &self,
        s: &HipStream,
        owner: *const i32,
        bank: *const u16,
        out: *mut u16,
        tiles: i32,
        rc: i32,
    ) -> Launch {
        let (grid, pack) = select_grid(bank, out, rc, tiles);
        unsafe {
            self.select_w.launch(
                grid,
                [128, 1, 1],
                0,
                s,
                &mut [arg(&owner), arg(&bank), arg(&out), arg(&rc), arg(&pack)],
            )
        }
    }
    /// A single GEMM dispatch for [tiles,width,k] by [tiles,k,n].
    pub unsafe fn moe_gemm_bf16(
        &self,
        blas: &RocblasHandle,
        tiles: i32,
        width: i32,
        k: i32,
        n: i32,
        x: *const u16,
        w: *const u16,
        out: *mut u16,
    ) -> Launch {
        unsafe {
            blas.gemm_strided_batched_row_major(
                tiles,
                width,
                n,
                k,
                false,
                false,
                1.,
                x.cast(),
                (width * k) as i64,
                w.cast(),
                (k * n) as i64,
                0.,
                out.cast(),
                (width * n) as i64,
                out.cast(),
                (width * n) as i64,
                RocblasDatatype::Bf16,
            )
        }
    }
    pub unsafe fn moe_reduce_dw_segmented_f32(
        &self,
        s: &HipStream,
        owner: *const i32,
        dw_tiles: *const f32,
        dw: *mut f32,
        tiles: i32,
        rc: i32,
        e: i32,
        accum: i32,
    ) -> Launch {
        let (grid, pack) = packed_grid(dw_tiles, dw, rc, e);
        unsafe {
            self.reduce_dw.launch(
                grid,
                [128, 1, 1],
                0,
                s,
                &mut [
                    arg(&owner),
                    arg(&dw_tiles),
                    arg(&dw),
                    arg(&tiles),
                    arg(&rc),
                    arg(&accum),
                    arg(&pack),
                ],
            )
        }
    }
    pub unsafe fn dual_copy_doc_fwd(&self, s: &HipStream, m: i32, p: CopyDoc) -> Launch {
        let blocks = copy_blocks(m, p.t);
        run!(self.copy_first, s, blocks, COPY_THREADS, p)?;
        run!(self.copy_final, s, blocks, COPY_THREADS, p)?;
        run!(self.copy_mix, s, m, 32, p)
    }
    pub unsafe fn dual_copy_doc_bwd(
        &self,
        s: &HipStream,
        m: i32,
        p: CopyDoc,
        g: CopyGrad,
    ) -> Launch {
        let blocks = copy_blocks(m, p.t);
        run!(self.copy_adj, s, 2 * m, 32, p, g)?;
        run!(self.copy_corr, s, blocks, COPY_THREADS, p)?;
        run!(self.copy_query, s, blocks, COPY_THREADS, p, g)?;
        run!(self.copy_kv, s, blocks, COPY_THREADS, p, g)
    }
    pub unsafe fn fused_copy_ce_chunk_scaled(&self, s: &HipStream, rows: i32, p: CopyCe) -> Launch {
        unsafe { self.copy_ce_fwd_bwd_dynamic(s, rows, p, std::ptr::null()) }
    }
    /// A non-null device scalar overrides CopyCe::anchor on each graph replay.
    /// Keep its address stable and order writes before this launch on the stream.
    pub unsafe fn copy_ce_fwd_bwd_dynamic(
        &self,
        s: &HipStream,
        rows: i32,
        p: CopyCe,
        base_anchor_dev: *const f32,
    ) -> Launch {
        run!(self.copy_ce, s, rows, 256, p, base_anchor_dev)
    }
    pub unsafe fn sum_reduce_f32(
        &self,
        s: &HipStream,
        x: *const f32,
        out: *mut f32,
        n: i32,
        accum: i32,
    ) -> Launch {
        run!(self.sum_rows, s, 1, 256, x, out, n, accum)
    }
    /// Supply min(ceil(n/256),1024) FP32 partials. Clear bucket sums once per step.
    pub unsafe fn sq_norm_accumulate_f32(
        &self,
        s: &HipStream,
        x: *const f32,
        n: i32,
        part: *mut f32,
        bucket_sq: *mut f32,
        bucket: usize,
    ) -> Launch {
        let pack = optim_pack(n, x.addr(), 0);
        let count = blocks(n / pack).min(1024);
        run!(self.sq_norm, s, count, 256, x, part, n, pack)?;
        unsafe { self.sum_reduce_f32(s, part, bucket_sq.add(bucket), count as i32, 1) }
    }
    /// Accumulate into a sticky device flag. x may hold gradients or squared norms.
    pub unsafe fn check_grad_finite_u32(
        &self,
        s: &HipStream,
        x: *const f32,
        n: i32,
        nonfinite_flag_u32: *mut u32,
    ) -> Launch {
        run!(
            self.check_f32_finite,
            s,
            blocks(n),
            256,
            x,
            n,
            nonfinite_flag_u32
        )
    }
    /// Presence is independent of whether the norm itself is zero.
    pub unsafe fn zclip4_compute_scales(
        &self,
        s: &HipStream,
        state: *mut ZClip4,
        present_mask: i32,
    ) -> Launch {
        unsafe { self.zclip4_update_checked(s, state, present_mask, self.update_flag.0) }
    }
    /// Any prior flag or invalid present sum rejects the entire step before
    /// updating the EMAs. Use `with_update_nonfinite_flag` with the same flag
    /// to suppress subsequent optimizer writes even for unbucketed parameters.
    pub unsafe fn zclip4_update_checked(
        &self,
        s: &HipStream,
        state: *mut ZClip4,
        present_mask: i32,
        nonfinite_flag_u32: *mut u32,
    ) -> Launch {
        run!(self.zclip, s, 1, 1, state, present_mask, nonfinite_flag_u32)
    }
    /// Post-AdamW on the FP32 master before refreshing any BF16 shadow.
    /// ctrl_ptr[0] is the current device control learning rate.
    pub unsafe fn identity_logit_softcap(
        &self,
        s: &HipStream,
        w: *mut f32,
        ctrl_ptr: *const f32,
        n: i32,
    ) -> Launch {
        run!(
            self.identity_logit_softcap,
            s,
            blocks(n),
            256,
            w,
            ctrl_ptr,
            n,
            self.update_flag
        )
    }
    /// Post-AdamW on the FP32 master before refreshing any BF16 shadow.
    /// HIP [4, 2*d] output rows correspond to Burn [2*d, 4] summed over dim 0.
    /// ctrl_ptr[0] is the current device control learning rate.
    pub unsafe fn mhc_rownorm_softcap(
        &self,
        s: &HipStream,
        w: *mut f32,
        ctrl_ptr: *const f32,
        rows: i32,
        cols: i32,
    ) -> Launch {
        run!(
            self.mhc_rownorm_softcap,
            s,
            rows,
            256,
            w,
            ctrl_ptr,
            cols,
            self.update_flag
        )
    }
    /// snr may be null or a row vector from hashguard_snr. scale and shadow are optional.
    pub unsafe fn adamw_bf16_sync(
        &self,
        s: &HipStream,
        w: *mut f32,
        g: *const f32,
        m: *mut f32,
        v: *mut f32,
        shadow: *mut u16,
        scale: *const f32,
        bucket: i32,
        n: i32,
        cols: i32,
        rate: *const AdamRate,
        snr: *const f32,
    ) -> Launch {
        let pack = optim_pack(
            if snr.is_null() { n } else { n | cols },
            w.addr() | g.addr() | m.addr() | v.addr(),
            shadow.addr(),
        );
        run!(
            self.adam,
            s,
            blocks(n / pack),
            256,
            w,
            g,
            m,
            v,
            shadow,
            scale,
            bucket,
            n,
            cols,
            rate,
            snr,
            pack,
            self.update_flag
        )
    }
    /// In EMA mode pass the interpolation weight (0.05 in Burn). Otherwise beta
    /// is classical momentum. Transposition affects the two lookahead outputs only.
    pub unsafe fn nesterov_lookahead_f32(
        &self,
        s: &HipStream,
        m: *mut f32,
        g: *const f32,
        u: *mut f32,
        cast: *mut u16,
        scale: *const f32,
        bucket: i32,
        batch: i32,
        r: i32,
        c: i32,
        beta: f32,
        ema: bool,
        tr: bool,
        prescale: f32,
        snr: *const f32,
    ) -> Launch {
        let momentum = if ema { 1.0 - beta } else { beta };
        unsafe {
            self.launch_nesterov(
                s, m, g, u, cast, scale, bucket, batch, r, c, momentum, ema, tr, prescale, snr,
                beta,
            )
        }
    }
    /// beta is momentum in both modes. EMA uses m' = beta*m + (1-beta)*g,
    /// u = beta*m' + (1-beta)*g. Classical mode uses m' = beta*m + g.
    pub unsafe fn nesterov_momentum(
        &self,
        s: &HipStream,
        m: *mut f32,
        g: *const f32,
        u: *mut f32,
        cast: *mut u16,
        scale: *const f32,
        bucket: i32,
        batch: i32,
        r: i32,
        c: i32,
        beta: f32,
        ema: bool,
        tr: bool,
        prescale: f32,
        snr: *const f32,
    ) -> Launch {
        let alpha = if beta == 0.95 { 0.05 } else { 1.0 - beta };
        unsafe {
            self.launch_nesterov(
                s, m, g, u, cast, scale, bucket, batch, r, c, beta, ema, tr, prescale, snr, alpha,
            )
        }
    }
    unsafe fn launch_nesterov(
        &self,
        s: &HipStream,
        m: *mut f32,
        g: *const f32,
        u: *mut f32,
        cast: *mut u16,
        scale: *const f32,
        bucket: i32,
        batch: i32,
        r: i32,
        c: i32,
        beta: f32,
        ema: bool,
        tr: bool,
        prescale: f32,
        snr: *const f32,
        alpha: f32,
    ) -> Launch {
        let n = batch * r * c;
        let pack = if tr {
            1
        } else {
            optim_pack(
                if snr.is_null() { n } else { c },
                m.addr() | g.addr() | u.addr(),
                cast.addr(),
            )
        };
        run!(
            self.lookahead,
            s,
            blocks(n / pack),
            256,
            m,
            g,
            u,
            cast,
            scale,
            bucket,
            n,
            r,
            c,
            beta,
            ema as i32,
            tr as i32,
            prescale,
            snr,
            pack,
            alpha,
            self.update_flag
        )
    }

    /// The output remains in short-by-long orientation in p.x for the fused update.
    pub unsafe fn polar_express4_gpu(
        &self,
        s: &HipStream,
        blas: &RocblasHandle,
        u: *const f32,
        batch: i32,
        r: i32,
        c: i32,
        p: PolarBuffers,
    ) -> Launch {
        let k = r.min(c);
        run!(
            self.polar_norm,
            s,
            batch,
            256,
            u,
            std::ptr::null::<u16>(),
            p.scale,
            r * c,
            (k as f32).sqrt()
        )?;
        let pack = if r > c {
            1
        } else {
            optim_pack(r * c, u.addr(), p.x.addr())
        };
        run!(
            self.polar_cast,
            s,
            blocks(batch * r * c / pack),
            256,
            u,
            p.x,
            p.scale,
            batch * r * c,
            r,
            c,
            pack
        )?;
        unsafe { self.polar_express4_rocblas(s, blas, batch, k, r.max(c), p) }
    }
    /// Run on pre-normalized BF16 x (Frobenius norm sqrt(short) per matrix).
    pub unsafe fn polar_express4_rocblas(
        &self,
        s: &HipStream,
        blas: &RocblasHandle,
        batch: i32,
        k: i32,
        long: i32,
        p: PolarBuffers,
    ) -> Launch {
        let gemm = |n: i32, inner: i32, tr: bool, x: *mut u16, y: *mut u16, z: *mut u16| unsafe {
            blas.gemm_strided_batched_row_major(
                batch,
                k,
                n,
                inner,
                false,
                tr,
                1.,
                x.cast(),
                (k * inner) as i64,
                y.cast(),
                (inner * n) as i64,
                0.,
                z.cast(),
                (k * n) as i64,
                z.cast(),
                (k * n) as i64,
                RocblasDatatype::Bf16,
            )
        };
        let sq = k * k;
        let size = k * long;
        for (i, [a, b, c]) in POLAR.into_iter().enumerate() {
            gemm(k, long, true, p.x, p.x, p.gram)?;
            gemm(k, k, false, p.gram, p.gram, p.square)?;
            let sc = if i == 0 {
                run!(
                    self.polar_norm,
                    s,
                    batch,
                    256,
                    std::ptr::null::<f32>(),
                    p.square,
                    p.scale,
                    sq,
                    0f32
                )?;
                p.scale
            } else {
                std::ptr::null_mut()
            };
            run!(
                self.polar_poly,
                s,
                blocks(batch * sq),
                256,
                p.gram,
                p.square,
                sc,
                batch * sq,
                sq,
                b as f32,
                c as f32
            )?;
            gemm(long, k, false, p.gram, p.x, p.product)?;
            run!(
                self.polar_axpy,
                s,
                blocks(batch * size),
                256,
                p.x,
                p.product,
                sc,
                batch * size,
                size,
                a as f32
            )?;
        }
        Ok(())
    }
    /// rate is the device Muon rate before aspect scaling (50 times the Adam
    /// base rate in pretraining). tr selects [batch,C,R] parameter storage.
    pub unsafe fn cautious_muon_update_bf16_sync(
        &self,
        s: &HipStream,
        w: *mut f32,
        shadow: *mut u16,
        ema: *mut f32,
        rate: *const f32,
        wd: f32,
        batch: i32,
        r: i32,
        c: i32,
        tr: bool,
        p: PolarBuffers,
    ) -> Launch {
        let mult = (r as f32 / c as f32).max(1.).sqrt();
        run!(
            self.polar_rows,
            s,
            batch * r,
            256,
            p.x,
            ema,
            p.energy,
            r,
            c,
            self.update_flag
        )?;
        run!(self.polar_ratio, s, batch, 256, ema, p.energy, p.scale, r)?;
        let pack = if tr || r > c {
            1
        } else {
            optim_pack(c, w.addr(), shadow.addr() | p.x.addr())
        };
        run!(
            self.cautious,
            s,
            blocks(batch * r * c / pack),
            256,
            w,
            shadow,
            p.x,
            ema,
            p.scale,
            batch * r * c,
            r,
            c,
            rate,
            mult,
            wd,
            tr as i32,
            pack,
            self.update_flag
        )
    }
    unsafe fn table_rho(&self, s: &HipStream, p: SinkhornTable) -> Launch {
        let rho = if sink_narrow(p.rows, p.cols) {
            &self.row_rho_wave
        } else {
            &self.row_rho
        };
        run!(rho, s, sink_rows(p.rows, p.cols), 256, p)
    }
    pub unsafe fn hashguard_snr(&self, s: &HipStream, p: SinkhornTable) -> Launch {
        assert!(p.bos < 0 && p.rows % 4 == 0);
        unsafe {
            self.table_rho(s, p)?;
        }
        run!(self.row_snr, s, 4, 256, p)
    }
    // A single scratch allocation serves every iteration in stream order.
    // Split only exceptionally wide matrices to keep the workspace bounded.
    unsafe fn table_columns(
        &self,
        s: &HipStream,
        p: SinkhornTable,
        gamma: f32,
        center: bool,
    ) -> Launch {
        let (partial, finish) = if center {
            (&self.sink_center, &self.sink_center_finish)
        } else {
            (&self.sink_col, &self.sink_col_finish)
        };
        let part = self.sink_partials.0.as_ptr().cast_mut();
        let mut first = 0;
        while first < p.cols {
            let width = (p.cols - first).min(SINK_PLANE);
            let stripes = sink_stripes(p.rows, width);
            let tiles = (width as u32).div_ceil(32);
            unsafe {
                partial.launch(
                    [tiles, stripes as u32, 1],
                    [256, 1, 1],
                    0,
                    s,
                    &mut [arg(&p), arg(&part), arg(&first), arg(&width)],
                )?;
            }
            run!(finish, s, tiles, 256, p, part, first, width, stripes, gamma)?;
            if center {
                run!(
                    self.sink_update,
                    s,
                    blocks(p.rows * width),
                    256,
                    p,
                    part,
                    first,
                    width,
                    self.update_flag
                )?;
            }
            first += width;
        }
        Ok(())
    }
    unsafe fn balance(&self, s: &HipStream, p: SinkhornTable) -> Launch {
        let gamma = 2f32.powi(
            (p.rows as f64 / p.cols as f64)
                .sqrt()
                .log2()
                .round()
                .clamp(-30., 30.) as i32,
        );
        let rows = sink_rows(p.rows, p.cols);
        let (init, row) = if sink_narrow(p.rows, p.cols) {
            (&self.sink_init_wave, &self.sink_row_wave)
        } else {
            (&self.sink_init, &self.sink_row)
        };
        run!(init, s, rows, 256, p, self.update_flag)?;
        run!(self.sink_mask, s, 1, 256, p)?;
        for _ in 0..5 {
            unsafe {
                self.table_columns(s, p, gamma, false)?;
            }
            run!(row, s, rows, 256, p, gamma.recip())?;
        }
        Ok(())
    }
    /// Pure balance_direction_2d. Only g (lookahead), a, b and shape are used.
    pub unsafe fn balance_direction_2d(
        &self,
        s: &HipStream,
        mut p: SinkhornTable,
        out: *mut f32,
    ) -> Launch {
        p.mom = std::ptr::null_mut();
        unsafe {
            self.balance(s, p)?;
        }
        run!(self.sink_out, s, blocks(p.rows * p.cols), 256, p, out)
    }
    /// Full Optim510M table step. BOS participates in balancing but is excluded
    /// from SNR and centering. Engram uses per-slice active means instead.
    pub unsafe fn sinkhorn_vocab_11_gpu(&self, s: &HipStream, p: SinkhornTable) -> Launch {
        assert!(!p.mom.is_null());
        if p.bos < 0 {
            unsafe {
                self.hashguard_snr(s, p)?;
            }
        } else {
            assert!(p.rows > 1 && p.bos < p.rows);
            unsafe {
                self.table_rho(s, p)?;
            }
            run!(self.row_snr, s, 1, 256, p)?;
        }
        unsafe {
            self.balance(s, p)?;
        }
        if p.bos >= 0 {
            unsafe { self.table_columns(s, p, 0., true) }
        } else {
            run!(
                self.sink_update,
                s,
                blocks(p.rows * p.cols),
                256,
                p,
                std::ptr::null::<f32>(),
                0i32,
                p.cols,
                self.update_flag
            )
        }
    }
}

// Independent host references. These also supply expected values to the explicit
// live verifier, outside all model launch paths.
mod oracle {
    use super::*;

    pub fn bf(x: f32) -> u16 {
        let u = x.to_bits();
        if u & 0x7fff_ffff > 0x7f80_0000 {
            0x7fc0
        } else {
            ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
        }
    }
    pub fn fp(x: u16) -> f32 {
        f32::from_bits((x as u32) << 16)
    }
    fn rounded(x: f32) -> f32 {
        fp(bf(x))
    }

    pub struct Routes {
        pub ids: Vec<i32>,
        pub inv: Vec<i32>,
        pub packed: Vec<i32>,
        pub owner: Vec<i32>,
        pub prob: Vec<f32>,
        pub counts: Vec<f32>,
    }
    pub fn route(x: &[f32], bias: &[f32], valid: &[f32]) -> Routes {
        let (m, e) = (valid.len(), bias.len());
        let (t, w) = moe_tile_geometry(m, e);
        let mut r = Routes {
            ids: vec![],
            inv: vec![0; 2 * m],
            packed: vec![m as i32; t * w],
            owner: vec![(e - 1) as i32; t],
            prob: vec![],
            counts: vec![0.; e],
        };
        let mut lists = vec![vec![]; e];
        for (i, row) in x.chunks_exact(e).enumerate() {
            let mut order: Vec<_> = (0..e).collect();
            let score = |j: usize| (row[j] + bias[j]).max(f32::NEG_INFINITY);
            order.sort_by(|&a, &b| score(b).partial_cmp(&score(a)).unwrap());
            let (a, b) = (row[order[0]], row[order[1]]);
            let weights = match (a.is_finite(), b.is_finite()) {
                (true, true) => {
                    let mx = a.max(b);
                    let (u, v) = ((a - mx).exp(), (b - mx).exp());
                    [u / (u + v), v / (u + v)]
                }
                (false, false) => [0.5, 0.5],
                _ => [1., 0.],
            };
            for (&h, prob) in order.iter().zip(weights) {
                lists[h].push(r.ids.len());
                r.ids.push(h as i32);
                r.counts[h] += valid[i];
                r.prob.push(prob);
            }
        }
        let mut start = 0;
        for (h, list) in lists.iter().enumerate() {
            for (off, &j) in list.iter().enumerate() {
                let slot = start * w + off;
                r.inv[j] = slot as i32;
                r.packed[slot] = (j / 2) as i32;
                r.owner[slot / w] = h as i32;
            }
            start += list.len().div_ceil(w);
        }
        r
    }
    impl Routes {
        pub fn gather(&self, x: &[f32], d: usize) -> Vec<f32> {
            self.packed
                .iter()
                .flat_map(|&i| {
                    (0..d).map(move |c| x.get(i as usize * d + c).copied().unwrap_or(0.))
                })
                .collect()
        }
        pub fn combine(&self, y: &[f32], d: usize, scale: f32) -> Vec<f32> {
            let mut out = vec![0.; self.ids.len() / 2 * d];
            for (i, &j) in self.inv.iter().enumerate() {
                for c in 0..d {
                    out[i / 2 * d + c] += scale * self.prob[i] * y[j as usize * d + c];
                }
            }
            out
        }
        pub fn reduce(&self, x: &[f32], rc: usize) -> Vec<f32> {
            let mut dw = vec![0.; self.counts.len() * rc];
            for (&h, row) in self.owner.iter().zip(x.chunks_exact(rc)) {
                for (j, &v) in row.iter().enumerate() {
                    dw[h as usize * rc + j] += v;
                }
            }
            dw
        }
    }

    pub struct Doc {
        pub w: CopyWeights,
        pub qk: [Vec<f32>; 4],
        pub v: Vec<f32>,
        pub x: Vec<i32>,
        pub y: Vec<i32>,
        pub doc: Vec<i32>,
        pub ctrl: Vec<f32>,
        pub t: usize,
    }
    impl Doc {
        pub fn fixture() -> Self {
            let x = vec![0, 1, 2, 1, 2, 1, 2, 0, 1, 2];
            let m = x.len();
            let data =
                |n: usize, k: usize| (0..n).map(|i| ((i * k % 59) as f32 - 29.) / 31.).collect();
            Self {
                w: CopyWeights {
                    scale: [0.18, 0.12],
                    beta1: [1.5, 0.25],
                    beta2: [2., 0.25],
                    credit: [0.6, 0.2],
                    trust: [0.35, 0.15],
                    sharp: [0.05, -0.1],
                    cmp: [0.2, 0.1, -0.3],
                    gate: std::array::from_fn(|i| (i as f32 - 28.) / 900.),
                    peak: 0.11,
                    ver: [1.; 64],
                    agr: [0.8; 32],
                    vg: [0.1, -0.2],
                    vm: [-0.09, 0.13],
                    va: 0.14,
                },
                qk: std::array::from_fn(|i| data(m * 32, 7 + i * 2)),
                v: data(m * 64, 19),
                x,
                y: vec![1, 2, 1, 2, 1, 2, 0, 1, 2, 1],
                doc: vec![0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
                ctrl: data(m * 6, 5),
                t: m,
            }
        }
        // Dense f64 attention for small fixtures, independent of the streaming recurrence.
        pub fn forward(&self) -> Vec<[f64; 3]> {
            let n = self.x.len();
            let w = &self.w;
            let mut out = vec![[0.; 3]; n];
            let mut prev = [vec![0.; n], vec![0.; n]];
            let mut prev_n = 0;
            for (i, row) in out.iter_mut().enumerate() {
                let start = (i - i % self.t..i)
                    .rev()
                    .find(|&j| self.doc[j] != self.doc[i])
                    .map_or(i - i % self.t, |j| j + 1);
                let legal: Vec<_> = (start + 1..=i)
                    .filter(|&j| {
                        self.x[i] != 0 && self.x[j] != 0 && self.x[j] != -1 && self.x[j - 1] != -1
                    })
                    .collect();
                let ctrl = &self.ctrl[6 * i..];
                row[0] = ctrl[0] as f64;
                if legal.is_empty() {
                    prev_n = 0;
                    continue;
                }
                row[2] = 1.;
                let mut stats = [[0.; 5]; 2];
                let mut hats = [[0.; 32]; 2];
                for h in 0..2 {
                    let q = &self.qk[2 * h][32 * i..];
                    let mut hits = 0.;
                    let mut sum = 0.;
                    let mut raw = vec![];
                    let mut scores = vec![];
                    for &j in &legal {
                        let same = self.x[i] == self.x[j - 1] && self.x[j - 1] != 0;
                        let conf = same && j >= start + 2 && self.x[j - 2] != -1;
                        let k = &self.qk[2 * h + 1][32 * (j - 1)..];
                        let mut z = (0..32).map(|c| q[c] as f64 * k[c] as f64).sum::<f64>()
                            * w.scale[h] as f64;
                        if same {
                            z += w.beta1[h] as f64;
                        }
                        if conf && self.x[i - 1] == self.x[j - 2] {
                            z += w.beta2[h] as f64;
                        }
                        z += ctrl[2 + h] as f64 * ((i - j) as f64).ln_1p();
                        if i == j {
                            z += ctrl[4 + h] as f64;
                        }
                        raw.push(z);
                        if conf {
                            hits += 1.;
                            let r = prev[h][j - 1] * prev_n as f64;
                            sum += r;
                            z += w.credit[h] as f64 * (r.ln_1p() - std::f64::consts::LN_2).min(3.);
                        }
                        scores.push(z);
                    }
                    let soft = |x: &[f64]| {
                        let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let den = x.iter().map(|&z| (z - max).exp()).sum::<f64>();
                        x.iter().map(|&z| (z - max).exp() / den).collect::<Vec<_>>()
                    };
                    prev[h].fill(0.);
                    for (&j, p) in legal.iter().zip(soft(&raw)) {
                        prev[h][j] = p;
                    }
                    let att = soft(&scores);
                    let mut ctx = [0.; 32];
                    let mut mass = 0.;
                    for (&j, &p) in legal.iter().zip(&att) {
                        if self.x[j] == self.y[i] {
                            mass += p;
                        }
                        for (c, v) in ctx.iter_mut().enumerate() {
                            *v += p * self.v[64 * j + 32 * h + c] as f64;
                        }
                    }
                    let rms = (ctx.iter().map(|x| x * x).sum::<f64>() / 32. + 1e-5).sqrt();
                    let mut phi = 0.;
                    for c in 0..32 {
                        hats[h][c] = ctx[c] / rms;
                        phi += q[c] as f64 * hats[h][c] * w.ver[h * 32 + c] as f64;
                        row[0] += ctx[c] * w.gate[h * 32 + c] as f64;
                    }
                    let peak = scores
                        .into_iter()
                        .fold(f64::NEG_INFINITY, f64::max)
                        .clamp(-1e4, 1e4);
                    let sharp = att.into_iter().fold(1e-6, f64::max).ln();
                    stats[h] = [
                        peak,
                        sharp,
                        (sum.ln_1p() - f64::ln_1p(hits)).clamp(-3., 3.),
                        mass,
                        phi / 32f64.sqrt(),
                    ];
                }
                prev_n = legal.len();
                let mut mix = ctrl[1] as f64;
                for (k, &cmp_k) in w.cmp.iter().enumerate() {
                    mix += cmp_k as f64 * (stats[0][k] - stats[1][k]);
                }
                mix += stats[0][4] * w.vm[0] as f64 - stats[1][4] * w.vm[1] as f64;
                let a = 1. / (1. + (-mix).exp());
                for (h, p) in [a, 1. - a].into_iter().enumerate() {
                    let [peak, sharp, lift, mass, phi] = stats[h];
                    row[1] += p * mass;
                    row[0] += p
                        * (peak * w.peak as f64 + lift * w.trust[h] as f64 + phi * w.vg[h] as f64)
                        + sharp * w.sharp[h] as f64;
                }
                row[0] += (0..32)
                    .map(|c| hats[0][c] * hats[1][c] * w.agr[c] as f64)
                    .sum::<f64>()
                    * w.va as f64
                    / 32f64.sqrt();
            }
            out
        }
        pub fn derivative(&mut self, which: usize, j: usize, dg: &[f32], dm: &[f32]) -> f32 {
            let objective = |p: &Self| {
                p.forward()
                    .iter()
                    .enumerate()
                    .map(|(i, row)| row[0] * dg[i] as f64 + row[1] * dm[i] as f64)
                    .sum::<f64>()
            };
            let mut eval = |delta: f32| {
                let x = if which == 4 {
                    &mut self.v[j]
                } else {
                    &mut self.qk[which][j]
                };
                let old = *x;
                *x += delta;
                let actual = *x as f64;
                let val = objective(self);
                if which == 4 {
                    self.v[j] = old;
                } else {
                    self.qk[which][j] = old;
                }
                (val, actual)
            };
            let (a, x) = eval(0.0005);
            let (b, y) = eval(-0.0005);
            ((a - b) / (x - y)) as f32
        }
    }

    /// Returns the six stats and scaled gradient. The detached confidence feature
    /// can be frozen for finite differences.
    pub fn ce(
        x: &[f64],
        y: usize,
        valid: f64,
        ptr: Option<[f64; 4]>,
        z: f64,
        anchor: f64,
        scale: f64,
        frozen: Option<f64>,
    ) -> ([f64; 6], Vec<f64>) {
        if valid == 0. {
            return ([0.; 6], vec![0.; x.len()]);
        }
        let peak = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if peak == f64::NEG_INFINITY || x.iter().any(|v| v.is_nan()) {
            return (
                [f64::INFINITY, f64::INFINITY, 0., 0., 0., 0.],
                vec![0.; x.len()],
            );
        }
        let shift = |a: f64| if a == peak { 0. } else { a - peak };
        let den = x.iter().map(|&a| shift(a).exp()).sum::<f64>();
        let ld = den.ln();
        let lse = peak + ld;
        let base = ld - shift(x[y]);
        let feature = frozen.unwrap_or(((-ld).clamp(-12., 0.) + 3.) / 3.);
        let (mut mix, mut dg, mut dm, mut w) = (base, 0., 0., 1.);
        if let Some([gate, mass, en, guard]) = ptr {
            if en != 0. {
                let g = gate + guard * feature;
                let softplus = |a: f64| a.max(0.) + (-a.abs()).exp().ln_1p();
                let lb = -base - softplus(g);
                let lc = if mass > 0. {
                    mass.max(1e-30).ln() - softplus(-g)
                } else {
                    f64::NEG_INFINITY
                };
                let t = lb.max(lc);
                let (total, copy) = if t == f64::NEG_INFINITY {
                    (t, 0.)
                } else {
                    let total = t + ((lb - t).exp() + (lc - t).exp()).ln();
                    (total, (lc - total).exp())
                };
                mix = if en == 1. {
                    -total
                } else {
                    base * (1. - en) - en * total
                };
                dg = en * (1. / (1. + (-g).exp()) - copy);
                if mass >= 1e-30 {
                    dm = -en * copy / mass;
                }
                w = 1. - en * copy;
            }
            w += anchor.max(0.);
        }
        let z = z.max(0.);
        let dz = if lse.is_finite() { 2. * z * lse } else { 0. };
        let zloss = if z > 0. { z * lse * lse } else { 0. };
        let dl = x
            .iter()
            .enumerate()
            .map(|(j, &a)| {
                valid * scale * (shift(a).exp() / den * (w + dz) - if j == y { w } else { 0. })
            })
            .collect();
        (
            [mix, base, zloss, dg, dm, dg * feature].map(|v| v * valid),
            dl,
        )
    }
    pub fn clip_step(p: &mut ZClip4, mask: u8) {
        if (0..4).any(|i| mask & (1 << i) != 0 && !p.sq[i].is_finite()) {
            p.scale = [0.; 4];
            p.norm = [0.; 4];
            return;
        }
        for (i, cap) in [0.85f32, 0.65, 0.90, 0.55].into_iter().enumerate() {
            p.scale[i] = 1.;
            p.norm[i] = 0.;
            if mask & (1 << i) == 0 {
                continue;
            }
            p.steps[i] += 1;
            let n = p.sq[i].max(0.).sqrt();
            p.norm[i] = n;
            let edge = p.mu[i] + 2. * p.m2[i].max(1e-12).sqrt();
            let lim = if p.steps[i] >= 20 {
                edge.clamp(cap, 1.35 * cap)
            } else {
                1.35 * cap
            };
            p.scale[i] = (lim / n.max(1e-6)).min(1.);
            if p.scale[i] < 1. {
                p.fires[i] += 1.;
            }
            let value = if p.steps[i] >= 20 { n.min(edge) } else { n };
            if p.steps[i] == 1 {
                p.mu[i] = value;
                p.m2[i] = 0.;
            } else {
                p.mu[i] = 0.97 * p.mu[i] + (1. - 0.97) * value;
                p.m2[i] = 0.97 * p.m2[i] + (1. - 0.97) * (value - p.mu[i]).powi(2);
            }
        }
    }
    pub fn adam(w: f32, g: f32, m: f32, v: f32, a: AdamRate, snr: Option<f32>) -> [f32; 3] {
        let g = g * snr.unwrap_or(1.);
        let m = a.b1 * m + (1. - a.b1) * g;
        let v = a.b2 * v + (1. - a.b2) * g * g;
        let wd = a.wd.max(0.) * (1. - 0.85 * snr.unwrap_or(0.));
        [
            w * (1. - a.lr * wd) - a.lr * (m / a.bc1) / ((v / a.bc2).max(0.).sqrt() + a.eps),
            m,
            v,
        ]
    }
    pub fn polar(g: &[f32], r: usize, c: usize) -> Vec<f32> {
        let k = r.min(c);
        let l = r.max(c);
        let orient = |i: usize| if r > c { i % c * r + i / c } else { i };
        let norm = |x: &[f32]| x.iter().map(|z| z * z).sum::<f32>().sqrt();
        let mut x = vec![0.; g.len()];
        let sc = (k as f32).sqrt() / norm(g).max(1e-7);
        for (i, &v) in g.iter().enumerate() {
            x[orient(i)] = rounded(v * sc);
        }
        let product = |a: &[f32], b: &[f32], m: usize, n: usize, d: usize, tr: bool| {
            (0..m * n)
                .map(|i| {
                    rounded(
                        (0..d)
                            .map(|j| {
                                a[i / n * d + j] * b[if tr { i % n * d + j } else { j * n + i % n }]
                            })
                            .sum(),
                    )
                })
                .collect::<Vec<_>>()
        };
        for (step, abc) in POLAR.iter().enumerate() {
            let [a, b, c] = abc.map(|z| z as f32);
            let gram = product(&x, &x, k, k, l, true);
            let square = product(&gram, &gram, k, k, k, false);
            let s = if step == 0 {
                0.97 * norm(&square).max(1e-12).powf(-0.25)
            } else {
                1.
            };
            let t = s * s;
            let corr: Vec<_> = gram
                .iter()
                .zip(square)
                .map(|(&g, v)| {
                    rounded(rounded(g * rounded(b * t)) + rounded(v * rounded(c * (t * t))))
                })
                .collect();
            let y = product(&corr, &x, k, l, k, false);
            for (v, u) in x.iter_mut().zip(y) {
                *v = rounded(rounded(*v * rounded(s * a)) + rounded(u * rounded(s)));
            }
        }
        (0..g.len()).map(|i| x[orient(i)]).collect()
    }
    pub fn cautious(w: &mut [f32], u: &[f32], ema: &mut [f32], lr: f32, wd: f32) {
        let r = ema.len();
        let c = w.len() / r;
        let lr = lr * (r as f32 / c as f32).max(1.).sqrt();
        let mut energy = 0.;
        let mut denom = 0.;
        let mut inv = vec![];
        for (j, row) in u.chunks_exact(c).enumerate() {
            let e = row.iter().map(|x| x * x).sum::<f32>() / c as f32;
            ema[j] += 0.05 * (e - ema[j]);
            let f = 1. / (ema[j].max(0.).sqrt() + 1e-8);
            energy += e;
            denom += e * f * f;
            inv.push(f);
        }
        let ratio = (energy / denom.max(1e-30)).sqrt();
        for (j, v) in w.iter_mut().enumerate() {
            let dir = u[j] * inv[j / c] * ratio;
            if *v * dir > 0. {
                *v -= *v * (lr * wd);
            }
            *v -= lr * dir;
        }
    }
    // Independent dense first step with zero momentum.
    pub fn table_step(
        w: &[f32],
        grad: &[f32],
        c: usize,
        bos: Option<usize>,
        lr: f32,
        wd: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let rows = w.len() / c;
        let group = if bos.is_some() { rows } else { rows / 4 };
        let mut snr: Vec<_> = grad
            .chunks_exact(c)
            .map(|row| row.iter().map(|z| z * z).sum::<f32>().sqrt())
            .collect();
        for (i, slice) in snr.chunks_exact_mut(group).enumerate() {
            let mut count = 0usize;
            let mut sum = 0.;
            for (j, &norm) in slice.iter().enumerate() {
                if Some(i * group + j) != bos && (bos.is_some() || norm > 0.) {
                    count += 1;
                    sum += norm;
                }
            }
            let tau = 0.25 * (sum / count.max(1) as f32).max(1e-8);
            for (j, x) in slice.iter_mut().enumerate() {
                *x = if Some(i * group + j) == bos {
                    1.
                } else {
                    *x / (*x + tau)
                };
            }
        }
        let look: Vec<_> = grad
            .iter()
            .enumerate()
            .map(|(i, g)| {
                let z = g * snr[i / c];
                let m = z * 0.05;
                m + (z - m) * (1. - 0.95)
            })
            .collect();
        let u = sinkhorn(&look, c);
        let mut next: Vec<_> = w
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if bos.is_some() {
                    v - lr * u[i]
                } else {
                    let f = snr[i / c];
                    v * (1. - lr * wd * (1. - 0.85 * f)) - if f > 0. { lr * u[i] } else { 0. }
                }
            })
            .collect();
        if let Some(bos) = bos {
            for j in 0..c {
                let mean = |x: &[f32]| {
                    (0..rows)
                        .filter(|&r| r != bos)
                        .map(|r| x[r * c + j])
                        .sum::<f32>()
                        / (rows - 1) as f32
                };
                let prev = mean(w);
                let shift = mean(&next) - prev;
                for r in 0..rows {
                    if r != bos {
                        next[r * c + j] -= shift + prev * (0.1 * lr);
                    }
                }
            }
        }
        (next, snr)
    }
    pub fn sinkhorn(input: &[f32], c: usize) -> Vec<f32> {
        let r = input.len() / c;
        let mut x = input.to_vec();
        let norm = |row: &[f32]| row.iter().map(|z| z * z).sum::<f32>().sqrt();
        let thresh = x.chunks_exact(c).map(norm).sum::<f32>() / r as f32 * 1e-3;
        for row in x.chunks_exact_mut(c) {
            if norm(row) <= thresh {
                row.fill(0.);
            }
        }
        for step in 0..11 {
            let (size, stride) = if step % 2 == 0 { (r, 1) } else { (c, c) };
            for j in 0..size {
                let base = if stride == 1 && step % 2 == 0 {
                    j * c
                } else {
                    j
                };
                let len = if step % 2 == 0 { c } else { r };
                let v = (0..len)
                    .map(|i| x[base + i * stride].powi(2))
                    .sum::<f32>()
                    .sqrt()
                    + 1e-20;
                for i in 0..len {
                    x[base + i * stride] /= v;
                }
            }
        }
        x.iter_mut().for_each(|v| *v *= (c as f32).sqrt());
        x
    }
}

/// Live diagnostics only. Allocations, downloads and synchronization are confined
/// to this routine. No device discovery or implicit verification on model creation.
pub fn verify_moe_ce_optim_gpu(
    hip: &Arc<HipRuntime>,
    hiprtc: &HiprtcCompiler,
    blas: &RocblasHandle,
    stream: &HipStream,
    arch: &str,
) -> Result<String, String> {
    use oracle::{bf, fp};
    use std::ptr::{null, null_mut};
    fn upload<T: Copy>(hip: &Arc<HipRuntime>, v: &[T]) -> Result<HipBuffer<T>, String> {
        let mut d = hip.alloc(v.len())?;
        d.copy_from_host(v)?;
        Ok(d)
    }
    fn read<T: Copy + Default>(b: &HipBuffer<T>) -> Result<Vec<T>, String> {
        let mut v = vec![T::default(); b.len()];
        b.copy_to_host(&mut v)?;
        Ok(v)
    }
    fn check(name: &str, a: &[f32], b: &[f32], tol: f32) -> Launch {
        if a.len() != b.len() {
            return Err(format!("{name} length mismatch"));
        }
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            if !x.is_finite() || !y.is_finite() || (x - y).abs() > tol * (1. + y.abs()) {
                return Err(format!("{name}[{i}] got {x}, expected {y}"));
            }
        }
        Ok(())
    }
    let k = MoeCeOptimKernels::new(hip, hiprtc, arch)?;
    blas.set_stream(stream)?;
    let s = stream;
    let data = |n: usize| {
        (0..n)
            .map(|i| ((i * 17 % 43) as f32 - 21.) / 16.)
            .collect::<Vec<_>>()
    };
    // Cover scalar tails, aligned transfers and uneven multi-block routes.
    for (m, d) in [(137, 7), (1025, 16)] {
        let e = 12;
        let (t, width) = moe_tile_geometry(m, e);
        let slots = t * width;
        let logits = vec![0.; m * e];
        let mut bias = vec![0.; e];
        bias[5] = 0.5;
        let valid: Vec<f32> = (0..m).map(|i| (i % 3 != 0) as u8 as f32).collect();
        let routes = oracle::route(&logits, &bias, &valid);
        let x = data(m * d);
        let mut y = data(slots * d);
        for (j, &i) in routes.packed.iter().enumerate() {
            if i as usize == m {
                y[j * d..(j + 1) * d].fill(f32::NAN);
            }
        }
        let dy = data(m * d);
        let l = upload(hip, &logits)?;
        let b = upload(hip, &bias)?;
        let v = upload(hip, &valid)?;
        let xb = upload(hip, &x.iter().copied().map(bf).collect::<Vec<_>>())?;
        let yb = upload(hip, &y.iter().copied().map(bf).collect::<Vec<_>>())?;
        let gb = upload(hip, &dy)?;
        let mut ids = hip.alloc(2 * m)?;
        let mut inv = hip.alloc(2 * m)?;
        let mut packed = hip.alloc(slots)?;
        let mut owner = hip.alloc(t)?;
        let mut prob = hip.alloc(2 * m)?;
        let mut counts = hip.alloc(e)?;
        let r = MoeRoutes {
            ids: ids.as_mut_ptr(),
            inv: inv.as_mut_ptr(),
            packed: packed.as_mut_ptr(),
            owner: owner.as_mut_ptr(),
            prob: prob.as_mut_ptr(),
            counts: counts.as_mut_ptr(),
        };
        let mut xp = hip.alloc(slots * d)?;
        let mut dx = hip.alloc(m * d)?;
        let mut out = hip.alloc(m * d)?;
        let mut grad = hip.alloc(slots * d)?;
        let mut dp = hip.alloc(m * 2)?;
        let mut dl = hip.alloc(m * e)?;
        let bank: Vec<_> = data(e * d).into_iter().map(bf).collect();
        let wb = upload(hip, &bank)?;
        let mut wt = hip.alloc(t * d)?;
        let wt_grad = data(t * d);
        let dt = upload(hip, &wt_grad)?;
        let mut dw = hip.alloc(e * d)?;
        unsafe {
            let (m, e, d) = (m as i32, e as i32, d as i32);
            k.moe_route_and_pack(s, m, e, l.as_ptr(), b.as_ptr(), v.as_ptr(), r)?;
            k.moe_gather_bf16_fwd(s, r, xb.as_ptr(), xp.as_mut_ptr(), m, d, slots as i32)?;
            k.moe_gather_bf16_bwd(s, r, yb.as_ptr(), dx.as_mut_ptr(), m, d)?;
            k.moe_combine_bf16_fwd(s, r, yb.as_ptr(), out.as_mut_ptr(), m, d, 2.)?;
            k.moe_combine_bf16_bwd(
                s,
                r,
                yb.as_ptr(),
                gb.as_ptr(),
                grad.as_mut_ptr(),
                dp.as_mut_ptr(),
                dl.as_mut_ptr(),
                m,
                d,
                e,
                2.,
            )?;
            k.moe_select_weight_bf16(s, r.owner, wb.as_ptr(), wt.as_mut_ptr(), t as i32, d)?;
            k.moe_reduce_dw_segmented_f32(
                s,
                r.owner,
                dt.as_ptr(),
                dw.as_mut_ptr(),
                t as i32,
                d,
                e,
                0,
            )?;
        }
        s.synchronize()?;
        if read(&ids)? != routes.ids
            || read(&inv)? != routes.inv
            || read(&packed)? != routes.packed
            || read(&owner)? != routes.owner
        {
            return Err("MoE packing mismatch".into());
        }
        check("prob", &read(&prob)?, &routes.prob, 1e-6)?;
        check("counts", &read(&counts)?, &routes.counts, 0.)?;
        check(
            "gather",
            &read(&xp)?.into_iter().map(fp).collect::<Vec<_>>(),
            &routes.gather(&x, d),
            0.,
        )?;
        check("combine", &read(&out)?, &routes.combine(&y, d, 2.), 1e-6)?;
        check(
            "gather adjoint",
            &read(&dx)?,
            &routes.combine(&y, d, 2.),
            1e-6,
        )?;
        check(
            "combine adjoint",
            &read(&grad)?.into_iter().map(fp).collect::<Vec<_>>(),
            &routes.gather(&dy, d),
            0.,
        )?;
        let mut expected = vec![0.; 2 * m];
        let mut router = vec![0.; e * m];
        for (j, z) in expected.iter_mut().enumerate() {
            *z = 2.
                * (0..d)
                    .map(|c| dy[j / 2 * d + c] * y[routes.inv[j] as usize * d + c])
                    .sum::<f32>();
        }
        for j in 0..2 * m {
            router[j / 2 * e + routes.ids[j] as usize] = 0.25 * (expected[j] - expected[j ^ 1]);
        }
        check("dprob", &read(&dp)?, &expected, 1e-6)?;
        check("dlogits", &read(&dl)?, &router, 1e-6)?;
        let selected = read(&wt)?;
        for (i, &h) in routes.owner.iter().enumerate() {
            let j = h as usize * d;
            if selected[i * d..(i + 1) * d] != bank[j..j + d] {
                return Err("weight gather mismatch".into());
            }
        }
        check("segmented dW", &read(&dw)?, &routes.reduce(&wt_grad, d), 0.)?;
    }
    {
        let mut doc = oracle::Doc::fixture();
        let m = doc.x.len();
        let qk = doc
            .qk
            .iter()
            .map(|x| upload(hip, x))
            .collect::<Result<Vec<_>, _>>()?;
        let v = upload(hip, &doc.v)?;
        let w = upload(hip, &[doc.w])?;
        let ctrl = upload(hip, &doc.ctrl)?;
        let x = upload(hip, &doc.x)?;
        let y = upload(hip, &doc.y)?;
        let docs = upload(hip, &doc.doc)?;
        let valid = upload(hip, &vec![1f32; m])?;
        let mut state = hip.alloc(m * COPY_SCRATCH_F32_PER_TOKEN)?;
        let mut gate = hip.alloc(m)?;
        let mut mass = hip.alloc(m)?;
        let mut enabled = hip.alloc(m)?;
        let p = CopyDoc {
            q0: qk[0].as_ptr(),
            k0: qk[1].as_ptr(),
            q1: qk[2].as_ptr(),
            k1: qk[3].as_ptr(),
            v: v.as_ptr(),
            ctrl: ctrl.as_ptr(),
            valid: valid.as_ptr(),
            keep: null(),
            x: x.as_ptr(),
            y: y.as_ptr(),
            doc: docs.as_ptr(),
            w: w.as_ptr(),
            scratch: state.as_mut_ptr(),
            gate: gate.as_mut_ptr(),
            mass: mass.as_mut_ptr(),
            enabled: enabled.as_mut_ptr(),
            t: doc.t as i32,
            bos: 0,
            missing: -1,
        };
        let dg = data(m);
        let dm = vec![0.8f32; m];
        let gg = upload(hip, &dg)?;
        let gm = upload(hip, &dm)?;
        let mut grads = (0..5)
            .map(|i| hip.alloc(if i == 4 { m * 64 } else { m * 32 }))
            .collect::<Result<Vec<_>, _>>()?;
        let g = CopyGrad {
            dg: gg.as_ptr(),
            dm: gm.as_ptr(),
            dq0: grads[0].as_mut_ptr(),
            dk0: grads[1].as_mut_ptr(),
            dq1: grads[2].as_mut_ptr(),
            dk1: grads[3].as_mut_ptr(),
            dv: grads[4].as_mut_ptr(),
        };
        unsafe {
            k.dual_copy_doc_fwd(s, m as i32, p)?;
            k.dual_copy_doc_bwd(s, m as i32, p, g)?;
        }
        s.synchronize()?;
        let reference = doc.forward();
        for (i, buf) in [&gate, &mass, &enabled].into_iter().enumerate() {
            check(
                "CopyDoc",
                &read(buf)?,
                &reference
                    .iter()
                    .map(|row| row[i] as f32)
                    .collect::<Vec<_>>(),
                2e-5,
            )?;
        }
        for (i, buf) in grads.iter().enumerate() {
            let actual = read(buf)?;
            let expected: Vec<_> = (0..actual.len())
                .map(|j| doc.derivative(i, j, &dg, &dm))
                .collect();
            check(&format!("CopyDoc derivative {i}"), &actual, &expected, 5e-5)?;
        }
    }
    // Exercise both the scalar tail and repeated vector loads per thread.
    for (f32_mode, n) in [(0, 333), (1, 333), (0, 4096), (1, 4096)] {
        let m = 4;
        let x = data(m * n);
        let xb = upload(hip, &x.iter().copied().map(bf).collect::<Vec<_>>())?;
        let xf = upload(hip, &x)?;
        let mut db = hip.alloc::<u16>(m * n)?;
        let mut df = hip.alloc::<f32>(m * n)?;
        let y = [4, 321, 7, -1];
        let valid = [1f32, 1., 1., 0.];
        let mass = [0.1f32, 0., 0.2, 0.];
        let en = [1f32, 1., 0., 0.];
        let gate = [-1.25f32, 1., 0., 0.];
        let yy = upload(hip, &y)?;
        let vv = upload(hip, &valid)?;
        let tm = upload(hip, &mass)?;
        let enabled = upload(hip, &en)?;
        let pg = upload(hip, &gate)?;
        let gw = upload(hip, &[-0.35f32])?;
        let scale = upload(hip, &[0.5f32])?;
        let mut rows = (0..6)
            .map(|_| hip.alloc(m))
            .collect::<Result<Vec<_>, _>>()?;
        let p = CopyCe {
            logits: if f32_mode == 1 {
                xf.as_void_ptr()
            } else {
                xb.as_void_ptr()
            },
            y: yy.as_ptr(),
            valid: vv.as_ptr(),
            gate: pg.as_ptr(),
            mass: tm.as_ptr(),
            enabled: enabled.as_ptr(),
            guard: gw.as_ptr(),
            scale: scale.as_ptr(),
            dl: if f32_mode == 1 {
                df.as_mut_void_ptr()
            } else {
                db.as_mut_void_ptr()
            },
            mix: rows[0].as_mut_ptr(),
            base: rows[1].as_mut_ptr(),
            z: rows[2].as_mut_ptr(),
            dg: rows[3].as_mut_ptr(),
            dm: rows[4].as_mut_ptr(),
            dw: rows[5].as_mut_ptr(),
            vocab: n as i32,
            in32: f32_mode,
            out32: f32_mode,
            zloss: 1e-4,
            anchor: 0.1,
            logit_scale: 0.75,
        };
        let mut total = hip.alloc(1)?;
        unsafe {
            k.fused_copy_ce_chunk_scaled(s, m as i32, p)?;
            k.sum_reduce_f32(s, p.mix, total.as_mut_ptr(), m as i32, 0)?;
        }
        s.synchronize()?;
        let dl = if f32_mode == 1 {
            read(&df)?
        } else {
            read(&db)?.into_iter().map(fp).collect()
        };
        let stats = rows.iter().map(read).collect::<Result<Vec<_>, _>>()?;
        for i in 0..m {
            let x: Vec<_> = x[i * n..(i + 1) * n]
                .iter()
                .map(|&v| v as f64 * 0.75)
                .collect();
            let (row, grad) = oracle::ce(
                &x,
                y[i] as usize,
                valid[i] as f64,
                Some([gate[i] as f64, mass[i] as f64, en[i] as f64, -0.35]),
                1e-4,
                0.1,
                0.5,
                None,
            );
            check(
                "CE stats",
                &stats.iter().map(|v| v[i]).collect::<Vec<_>>(),
                &row.map(|x| x as f32),
                3e-6,
            )?;
            check(
                "CE logits",
                &dl[i * n..(i + 1) * n],
                &grad
                    .iter()
                    .map(|&v| {
                        if f32_mode == 1 {
                            v as f32
                        } else {
                            fp(bf(v as f32))
                        }
                    })
                    .collect::<Vec<_>>(),
                3e-6,
            )?;
        }
        check("row sum", &read(&total)?, &[stats[0].iter().sum()], 2e-6)?;
    }

    {
        let grad = data(512);
        let g = upload(hip, &grad)?;
        let mut clip = upload(hip, &[ZClip4::default()])?;
        let mut part = hip.alloc(2)?;
        let ptr = clip.as_mut_ptr();
        let a = AdamRate {
            lr: 0.01,
            wd: 0.1,
            b1: 0.9,
            b2: 0.98,
            eps: 1e-8,
            bc1: 1. - 0.9,
            bc2: 1. - 0.98,
        };
        let rate = upload(hip, &[a])?;
        let mut w = upload(hip, &[1f32; 512])?;
        let mut m = upload(hip, &[0f32; 512])?;
        let mut v = upload(hip, &[0f32; 512])?;
        let mut shadow = hip.alloc(512)?;
        let mut mom = upload(hip, &[0f32; 512])?;
        let mut u = hip.alloc(512)?;
        unsafe {
            k.sq_norm_accumulate_f32(
                s,
                g.as_ptr(),
                512,
                part.as_mut_ptr(),
                std::ptr::addr_of_mut!((*ptr).sq).cast(),
                0,
            )?;
            k.zclip4_compute_scales(s, ptr, 1)?;
            k.adamw_bf16_sync(
                s,
                w.as_mut_ptr(),
                g.as_ptr(),
                m.as_mut_ptr(),
                v.as_mut_ptr(),
                shadow.as_mut_ptr(),
                std::ptr::addr_of!((*ptr).scale).cast(),
                0,
                512,
                32,
                rate.as_ptr(),
                null(),
            )?;
            k.nesterov_lookahead_f32(
                s,
                mom.as_mut_ptr(),
                g.as_ptr(),
                u.as_mut_ptr(),
                null_mut(),
                null(),
                0,
                2,
                16,
                16,
                0.05,
                true,
                false,
                1.,
                null(),
            )?;
        }
        s.synchronize()?;
        let mut reference = ZClip4::default();
        reference.sq[0] = grad.iter().map(|z| z * z).sum::<f32>();
        oracle::clip_step(&mut reference, 1);
        let scale = reference.scale[0];
        let info = read(&clip)?[0];
        check("ZClip", &info.scale, &reference.scale, 1e-6)?;
        check("ZClip mean", &info.mu, &reference.mu, 1e-6)?;
        let expected: Vec<_> = grad
            .iter()
            .map(|&z| oracle::adam(1., z * scale, 0., 0., a, None))
            .collect();
        for (i, d) in [&w, &m, &v].into_iter().enumerate() {
            check(
                "AdamW",
                &read(d)?,
                &expected.iter().map(|e| e[i]).collect::<Vec<_>>(),
                2e-6,
            )?;
        }
        if read(&shadow)? != read(&w)?.into_iter().map(bf).collect::<Vec<_>>() {
            return Err("AdamW shadow mismatch".into());
        }
        let look: Vec<_> = grad
            .iter()
            .map(|z| 0.05 * z + (z - 0.05 * z) * (1. - 0.95))
            .collect();
        check("Nesterov", &read(&u)?, &look, 1e-6)?;
        let mut x = hip.alloc(512)?;
        let mut y = hip.alloc(512)?;
        let mut gram = hip.alloc(512)?;
        let mut sq = hip.alloc(512)?;
        let mut sc = hip.alloc(2)?;
        let mut energy = hip.alloc(32)?;
        let mut ema = upload(hip, &[0f32; 32])?;
        let mut weights = upload(hip, &grad)?;
        let lr = upload(hip, &[0.02f32])?;
        let p = PolarBuffers {
            x: x.as_mut_ptr(),
            product: y.as_mut_ptr(),
            gram: gram.as_mut_ptr(),
            square: sq.as_mut_ptr(),
            scale: sc.as_mut_ptr(),
            energy: energy.as_mut_ptr(),
        };
        unsafe {
            k.polar_express4_gpu(s, blas, u.as_ptr(), 2, 16, 16, p)?;
        }
        // Warm the rocBLAS solutions once, then verify the actual captured path.
        s.synchronize()?;
        s.begin_capture(crate::hip::HipStreamCaptureMode::ThreadLocal)?;
        let captured = (|| unsafe {
            k.polar_express4_gpu(s, blas, u.as_ptr(), 2, 16, 16, p)?;
            k.cautious_muon_update_bf16_sync(
                s,
                weights.as_mut_ptr(),
                shadow.as_mut_ptr(),
                ema.as_mut_ptr(),
                lr.as_ptr(),
                0.1,
                2,
                16,
                16,
                false,
                p,
            )
        })();
        let graph = s.end_capture();
        captured?;
        let graph = graph?;
        let exec = graph.instantiate()?;
        exec.launch(s)?;
        s.synchronize()?;
        let mut want = grad.clone();
        let mut pol = vec![];
        for (w, look) in want.chunks_mut(256).zip(look.chunks(256)) {
            let polar = oracle::polar(look, 16, 16);
            oracle::cautious(w, &polar, &mut [0.; 16], 0.02, 0.1);
            pol.extend(polar);
        }
        check(
            "Polar Express",
            &read(&x)?.into_iter().map(fp).collect::<Vec<_>>(),
            &pol,
            0.025,
        )?;
        check("NorMuon", &read(&weights)?, &want, 0.001)?;
        if read(&shadow)? != read(&weights)?.into_iter().map(bf).collect::<Vec<_>>() {
            return Err("Muon shadow mismatch".into());
        }
        let mut a = hip.alloc(32)?;
        let mut b = hip.alloc(16)?;
        let mut snr = hip.alloc(32)?;
        let mut table = upload(hip, &grad)?;
        let mut table_m = upload(hip, &[0f32; 512])?;
        let tab = SinkhornTable {
            g: g.as_ptr(),
            mom: table_m.as_mut_ptr(),
            a: a.as_mut_ptr(),
            b: b.as_mut_ptr(),
            snr: snr.as_mut_ptr(),
            w: table.as_mut_ptr(),
            shadow: shadow.as_mut_ptr(),
            rate: lr.as_ptr(),
            scale: null(),
            rows: 32,
            cols: 16,
            bos: 0,
            bucket: 0,
            wd: 0.,
        };
        unsafe {
            k.balance_direction_2d(s, tab, u.as_mut_ptr())?;
            k.sinkhorn_vocab_11_gpu(s, tab)?;
        }
        s.synchronize()?;
        check("Sinkhorn", &read(&u)?, &oracle::sinkhorn(&grad, 16), 2e-5)?;
        let result = read(&table)?;
        let (want, snr_ref) = oracle::table_step(&grad, &grad, 16, Some(0), 0.02, 0.);
        check("vocab step", &result, &want, 3e-6)?;
        check("vocab SNR", &read(&snr)?, &snr_ref, 2e-6)?;
        for j in 0..16 {
            let mean = |x: &[f32]| (1..32).map(|r| x[r * 16 + j]).sum::<f32>() / 31.;
            check(
                "soft centering",
                &[mean(&result)],
                &[mean(&grad) * (1. - 0.1 * 0.02)],
                2e-6,
            )?;
        }
        let mut sparse = grad.clone();
        sparse[..16].fill(0.);
        sparse[128..256].fill(0.);
        let sparse_gpu = upload(hip, &sparse)?;
        table.copy_from_host(&grad)?;
        table_m.zero_async(s)?;
        let hash = SinkhornTable {
            g: sparse_gpu.as_ptr(),
            bos: -1,
            wd: 0.015,
            ..tab
        };
        unsafe {
            k.sinkhorn_vocab_11_gpu(s, hash)?;
        }
        s.synchronize()?;
        let (want, snr_ref) = oracle::table_step(&grad, &sparse, 16, None, 0.02, 0.015);
        check("HashGuard step", &read(&table)?, &want, 3e-6)?;
        check("HashGuard SNR", &read(&snr)?, &snr_ref, 2e-6)?;
    }
    Ok(format!(
        "{arch} MoE, V5 + Witness gradients, BF16/F32 Copy-CE, ZClip, AdamW, Polar Express, NorMuon and Sinkhorn passed"
    ))
}

#[cfg(test)]
mod tests {
    use super::{oracle::*, *};
    fn near(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol * (1. + b.abs()), "{a} vs {b}");
    }
    #[test]
    fn kernel_module_remains_shareable() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MoeCeOptimKernels>();
    }

    #[test]
    fn optimizer_vector_alignment_and_tails() {
        assert_eq!(optim_pack(768, 16 | 32, 8), 4);
        assert_eq!(optim_pack(64, 16, 0), 4);
        assert_eq!(optim_pack(64, 16 | 36, 8), 1);
        assert_eq!(optim_pack(64, 16, 8 | 18), 1);
        for tail in 1..=3 {
            assert_eq!(optim_pack(1024 + tail, 16, 8), 1);
        }
    }

    #[test]
    fn table_row_wave_grid_includes_partial_blocks() {
        assert_eq!(sink_rows(67_108_864, 1), 8_388_608);
        assert_eq!(sink_rows(67_108_865, 1), 67_108_865);
        assert!(!sink_narrow(i32::MAX, 1));
        assert_eq!(sink_rows(262144, 64), 32768);
        assert_eq!(sink_rows(32768, 768), 32768);
        for rows in 1..=17 {
            for cols in [1, 31, 32, 63, 64, 65, 68] {
                let per_block = if cols <= 64 { 8 } else { 1 };
                let launched = sink_rows(rows, cols) as i32 * per_block;
                assert!((rows..rows + per_block).contains(&launched));
            }
        }
    }

    #[test]
    fn stripes_cover_each_row_once_and_fit_both_center_planes() {
        assert_eq!(sink_stripes(262144, 64), 64);
        assert_eq!(sink_stripes(32768, 768), 64);
        for (rows, width) in [
            (1, 1),
            (255, 31),
            (257, 33),
            (2049, 64),
            (32768, 768),
            (131072, 64),
            (262144, 64),
            (32768, 8193),
            (4095, SINK_PLANE),
        ] {
            let stripes = sink_stripes(rows, width);
            assert!((1..=64).contains(&stripes));
            assert!(2 * stripes * width <= 2 * SINK_PLANE);
            let span = (rows - 1) / stripes + 1;
            let mut visits = vec![0u8; rows as usize];
            for stripe in 0..stripes {
                let lo = stripe * span;
                for wave in 0..8 {
                    for row in (lo + wave..rows.min(lo + span)).step_by(8) {
                        visits[row as usize] += 1;
                    }
                }
            }
            assert!(visits.iter().all(|&n| n == 1));
        }
    }

    #[test]
    fn packed_moe_grids_and_alignment() {
        let src = std::ptr::without_provenance::<u16>(16);
        let dst = std::ptr::without_provenance_mut::<u16>(32);
        let rc = 512 * 640;
        assert_eq!(packed_grid(src, dst, rc, 79), ([320, 79, 1], 8));
        assert_eq!(
            packed_grid(src.cast::<f32>(), dst.cast(), rc, 16),
            ([640, 16, 1], 4)
        );
        assert_eq!(packed_grid(src, dst, 1032, 1), ([2, 1, 1], 8));
        assert_eq!(packed_grid(src, dst, 129, 1), ([2, 1, 1], 1));
        assert_eq!(packed_grid(src.wrapping_add(1), dst, 256, 1).1, 1);
        assert_eq!(packed_grid(src, dst.wrapping_add(1), 256, 1).1, 1);
    }

    #[test]
    fn select_weight_stripes_cover_each_bf16_once() {
        let src = std::ptr::without_provenance::<u16>(16);
        let dst = std::ptr::without_provenance_mut::<u16>(32);
        for rc in [1, 8, 129, 1016, 1024, 1032, 2040, 2048, 2056, 512 * 640] {
            for (a, b) in [
                (src, dst),
                (src.wrapping_add(1), dst),
                (src, dst.wrapping_add(1)),
            ] {
                let ([blocks, rows, z], pack) = select_grid(a, b, rc, 79);
                let vector = a == src && b == dst && rc % 8 == 0;
                assert_eq!((rows, z, pack), (79, 1, if vector { 8 } else { 1 }));
                let stripes = if vector { 2 } else { 1 };
                let mut visits = vec![0u8; rc as usize];
                for block in 0..blocks as i32 {
                    for lane in 0..128 {
                        for stripe in 0..stripes {
                            let j = (block * stripes + stripe) * 128 + lane;
                            if j < rc / pack {
                                for c in j * pack..(j + 1) * pack {
                                    visits[c as usize] += 1;
                                }
                            }
                        }
                    }
                }
                assert!(visits.iter().all(|&n| n == 1));
            }
        }
    }

    #[test]
    fn copy_doc_halos_preserve_order_and_mask_nonfinite_neighbors() {
        // All five query-owned passes share the same descending source order.
        // The transposed pass owns sources and visits queries in ascending order.
        for (t, bos) in [
            (1, vec![0]),
            (4096, vec![0]),
            (4096, vec![0, 1013, 2026, 3039]),
            (4096, (0..4096).step_by(256).collect()),
            (139, vec![0, 31, 32, 63, 64, 65, 98, 137, 138]),
            (171, vec![7, 8, 39, 72, 103, 104, 136, 169]),
        ] {
            let doc: Vec<_> = (0..t).map(|i| bos.partition_point(|&b| b <= i)).collect();
            let is_bos = |i| bos.binary_search(&i).is_ok();
            let source = |s: usize| s > 0 && doc[s - 1] == doc[s] && !is_bos(s);
            for kv in [false, true] {
                let mut skipped = 0;
                for first in (0..t).step_by(COPY_WAVES as usize) {
                    let last = (first + COPY_WAVES as usize - 1).min(t - 1);
                    let tiles = if kv { t - first } else { last }.div_ceil(32);
                    let mut keep = tiles;
                    for tile in 1..tiles {
                        // The read comes from the previous tile's staged halo.
                        let done = if kv {
                            doc[first + 32 * tile] > doc[last]
                        } else {
                            doc[last - 32 * tile - 1] < doc[first]
                        };
                        if done {
                            keep = tile;
                            break;
                        }
                    }
                    skipped += tiles - keep;
                    for row in first..=last {
                        // Poison only foreign documents, including in mixed tiles.
                        let value = |i: usize| {
                            if doc[i] == doc[row] {
                                ((i * 17 % 97) as f32 - 48.) / 31.
                            } else {
                                [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][i % 3]
                            }
                        };
                        let scan = |n: usize| {
                            let mut pairs = Vec::new();
                            // One channel of online softmax or the transposed
                            // weighted sum. Stage even the masked NaN/Inf rows.
                            let mut peak = if kv { 0.0 } else { f32::NEG_INFINITY };
                            let (mut den, mut sum) = (0.0f32, 0.0f32);
                            for tile in 0..n {
                                let mut scores = [f32::NEG_INFINITY; 32];
                                let mut values = [0.0f32; 32];
                                let mut top = peak;
                                for j in 0..32 {
                                    let offset = tile * 32 + j;
                                    let (q, s) = if kv {
                                        (first + offset, row)
                                    } else {
                                        (row, last.saturating_sub(offset))
                                    };
                                    if q >= t {
                                        break;
                                    }
                                    values[j] = value(if kv { q } else { s });
                                    if s <= q && doc[s] == doc[q] && !is_bos(q) && source(s) {
                                        pairs.push((q, s));
                                        scores[j] = value(q) * value(s - 1);
                                        top = top.max(scores[j]);
                                    }
                                }
                                if !top.is_finite() {
                                    continue;
                                }
                                if !kv {
                                    let old = (peak - top).exp();
                                    sum *= old;
                                    den *= old;
                                    peak = top;
                                }
                                for (score, v) in scores.into_iter().zip(values) {
                                    let w = (score - peak).exp();
                                    if w != 0.0 {
                                        sum += w * v;
                                        den += w;
                                    }
                                }
                            }
                            assert!(sum.is_finite() && den.is_finite());
                            (pairs, sum.to_bits(), den.to_bits(), peak.to_bits())
                        };
                        assert_eq!(scan(keep), scan(tiles), "t={t} kv={kv} row={row}");
                    }
                }
                assert_eq!(skipped > 0, bos.len() > 1);
            }
        }
    }

    #[test]
    fn copy_wave_ownership_and_lagged_key_tails() {
        assert_eq!(copy_blocks(8192, 4096), 2048);
        let waves = COPY_WAVES as usize;
        for t in [1, 2, 3, 4, 5, 7, 8, 9, 10, 31, 32, 33, 65] {
            let m = 3 * t;
            let mut rows = vec![0; 2 * m];
            let mut keys = rows.clone();
            let groups = t.div_ceil(waves);
            for block in 0..copy_blocks(m as i32, t as i32) as usize {
                let base = block / 2 / groups * t;
                let first = base + (block / 2 % groups) * waves;
                for s in first..(first + waves).min(base + t) {
                    let k = if s == base { base + t - 1 } else { s - 1 };
                    rows[2 * s + block % 2] += 1;
                    keys[2 * k + block % 2] += 1;
                }
            }
            assert!(rows.iter().chain(&keys).all(|&n| n == 1));
        }
    }

    #[test]
    fn witness_correction_factors_ties_after_reduction() {
        // Include a winner without a Witness, a near tie, and saturated credit.
        let scores = [1.0_f32, 1.0, 0.9999997, 0.9999994, -2.0];
        let ratios = [0.0_f32, 1.25, 2.0, 0.5, 48.0];
        let wins = scores.map(|z| (z - 1.).abs() <= 4e-7);
        assert_eq!(wins, [true, true, true, false, false]);
        let ties = wins.iter().filter(|&&w| w).count() as f32;
        let den = scores.map(|z| (z - 1.).exp()).iter().sum::<f32>();
        let (dpeak, dsharp, dr, credit) = (0.25, -0.07, 0.013, 0.6);
        let (mut direct, mut sum, mut tied) = (0., 0., 0.);
        for (i, ratio) in ratios.into_iter().enumerate() {
            let prob = (scores[i] - 1.).exp() / den;
            let tie = if wins[i] { 1. / ties } else { 0. };
            let base = prob * (i as f32 - 1.7);
            let grad = base + dpeak * tie + dsharp * (tie - prob);
            direct += ratio * dr;
            if ratio.ln_1p() - std::f32::consts::LN_2 <= 3. {
                direct += ratio * (grad * credit / (1. + ratio));
                let coeff = ratio * credit / (1. + ratio);
                sum += coeff * (base - dsharp * prob);
                if wins[i] {
                    tied += coeff;
                }
            }
        }
        let fused = ratios.iter().sum::<f32>() * dr + sum + tied * (dpeak + dsharp) / ties;
        near(fused as f64, direct as f64, 1e-6);
    }

    #[test]
    fn route_ties_unbiased_probabilities_and_mask() {
        let r = route(
            &[1., 2., 3., 1., 0., 0., 0., 0.],
            &[3., 2., 0., 0.],
            &[0., 1.],
        );
        assert_eq!(r.ids, [0, 1, 0, 1]);
        assert_eq!(r.counts, [1., 1., 0., 0.]);
        near(r.prob[0] as f64, 1. / (1. + 1f64.exp()), 1e-7);
        assert_eq!(r.prob[2], 0.5);
        assert_eq!(moe_tile_geometry(16384, 24), (109, 384));
        assert_eq!(moe_tile_geometry(8192, 16), (79, 256));
    }
    #[test]
    fn route_wave_nonfinite_and_ties_match_stable_pack() {
        const INF: f32 = f32::INFINITY;
        const NAN: f32 = f32::NAN;
        const NEG: f32 = f32::NEG_INFINITY;
        // Emulate all 32 lanes, including inactive lanes and the second
        // candidate in each lane when E > 32. Compare to the stable sort.
        fn wave(x: &[f32], bias: &[f32]) -> ([usize; 2], [f32; 2]) {
            let better = |a: (f32, usize), b: (f32, usize)| {
                if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) {
                    b
                } else {
                    a
                }
            };
            let mut ids = [64; 2];
            for k in 0..2 {
                let mut lanes = [(NEG, 64); 32];
                for j in 0..x.len() {
                    if j == ids[0] {
                        continue;
                    }
                    let v = x[j] + bias[j];
                    lanes[j % 32] = better(lanes[j % 32], (if v.is_nan() { NEG } else { v }, j));
                }
                for delta in [16, 8, 4, 2, 1] {
                    let prev = lanes;
                    lanes = std::array::from_fn(|l| better(prev[l], prev[l ^ delta]));
                }
                ids[k] = lanes[0].1;
                assert!(ids[k] < x.len() && lanes.iter().all(|v| v.1 == ids[k]));
            }
            let [a, b] = ids.map(|j| x[j]);
            let prob = if a.is_finite() && b.is_finite() {
                let t = a.max(b);
                let u = (a - t).exp();
                let v = (b - t).exp();
                [u / (u + v), v / (u + v)]
            } else if a.is_finite() || b.is_finite() {
                [1., 0.]
            } else {
                [0.5, 0.5]
            };
            (ids, prob)
        }
        for e in [2, 4, 12, 16, 24, 32, 33, 64] {
            let mut bias = vec![0.; e];
            let mut rows = vec![vec![NAN; e], vec![NEG; e], vec![INF; e], vec![1.; e]];
            for j in 0..e {
                let mut partial = vec![NAN; e];
                partial[j] = 3.;
                rows.push(partial.clone());
                partial[(j + 1) % e] = 2.;
                rows.push(partial.clone());
                partial[j] = INF;
                rows.push(partial);
            }
            for pass in 0..2 {
                if pass == 1 {
                    bias[0] = NEG;
                    bias[e - 1] = NAN;
                }
                let packed = route(&rows.concat(), &bias, &vec![1.; rows.len()]);
                for (i, x) in rows.iter().enumerate() {
                    let (ids, p) = wave(x, &bias);
                    assert_ne!(ids[0], ids[1]);
                    assert_eq!(ids.map(|id| id as i32), packed.ids[i * 2..i * 2 + 2]);
                    assert_eq!(p, packed.prob[i * 2..i * 2 + 2]);
                    assert!(p.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
                    near((p[0] + p[1]) as f64, 1., 1e-7);
                    for j in i * 2..i * 2 + 2 {
                        assert_eq!(packed.packed[packed.inv[j] as usize], i as i32);
                    }
                    if pass == 0 && i < 4 {
                        assert_eq!((ids, p), ([0, 1], [0.5, 0.5]));
                    }
                }
            }
        }
    }
    #[test]
    fn stable_skewed_pack_pads_and_segmented_dw() {
        let m = 1025;
        let e = 64;
        let r = route(&vec![0.; m * e], &vec![0.; e], &vec![1.; m]);
        let (t, w) = moe_tile_geometry(m, e);
        let mut seen = vec![false; t * w];
        for (i, &j) in r.inv.iter().enumerate() {
            let j = j as usize;
            assert!(!seen[j]);
            seen[j] = true;
            assert_eq!(r.packed[j], (i / 2) as i32);
            assert_eq!(r.owner[j / w], r.ids[i]);
            if i >= 2 {
                assert!(r.inv[i - 2] < j as i32);
            }
        }
        let x: Vec<_> = (0..m * 3).map(|i| i as f32).collect();
        let mut y = r.gather(&x, 3);
        for (j, &live) in seen.iter().enumerate() {
            if !live {
                assert_eq!(y[3 * j..3 * j + 3], [0.; 3]);
                y[3 * j..3 * j + 3].fill(f32::NAN);
            }
        }
        assert_eq!(r.combine(&y, 3, 1.), x);
        let dw = r.reduce(&vec![1.; t * 2], 2);
        assert_eq!(dw[0], m.div_ceil(w) as f32);
        assert_eq!(dw[4], 0.);
        assert_eq!(dw.iter().sum::<f32>(), (t * 2) as f32);
    }
    #[test]
    fn combine_router_and_gather_adjoint() {
        let x = [0.6, 0.2, -1.];
        let b = [0.; 3];
        let r = route(&x, &b, &[1.]);
        let mut y = r.gather(&[3., -4.], 2);
        let j = r.inv[1] as usize * 2;
        y[j] = -2.;
        let loss = |z: &[f32]| route(z, &b, &[1.]).combine(&y, 2, 2.)[0];
        let mut hi = x;
        hi[0] += 0.001;
        let mut lo = x;
        lo[0] -= 0.001;
        near(
            ((loss(&hi) - loss(&lo)) / 0.002) as f64,
            (10. * r.prob[0] * r.prob[1]) as f64,
            2e-4,
        );
        let adjoint = y
            .as_chunks::<2>()
            .0
            .iter()
            .zip(&r.packed)
            .filter(|(_, t)| **t == 0)
            .map(|(row, _)| row[0])
            .sum::<f32>();
        assert_eq!(adjoint, 1.);
    }
    #[test]
    fn copy_doc_boundary_causality_and_self() {
        let mut d = Doc::fixture();
        let a = d.forward();
        assert_eq!(a[0][2], 0.);
        near(a[1][1], 0., 0.);
        assert!(a[2][1] > 0. && a[2][1] < 1.);
        assert_eq!(a[7][2], 0.);
        d.v[..7 * 64].fill(42.);
        d.qk[1][..7 * 32].fill(-19.);
        assert_eq!(a[7..], d.forward()[7..]);
        let mut d = Doc::fixture();
        d.v[4 * 64..].fill(-42.);
        assert_eq!(a[..4], d.forward()[..4]);
        d.y[1] = d.x[1];
        near(d.forward()[1][1], 1., 1e-12);
        d.t = 5;
        assert_eq!(d.forward()[5][2], 0.);
    }
    #[test]
    fn witness_previous_alignment_and_v5_gradients() {
        let mut d = Doc::fixture();
        let zero = [0.; 10];
        let mut dg = zero;
        dg[5] = 1.;
        let deriv = d.derivative(0, 4 * 32 + 2, &dg, &zero);
        assert!(deriv.abs() > 1e-6);
        for h in 0..5 {
            let row = if h % 2 == 1 { 2 } else { 5 };
            let j = row * if h == 4 { 64 } else { 32 } + 4;
            assert!(d.derivative(h, j, &dg, &zero).abs() > 1e-7);
        }
        d.w.credit = [0.; 2];
        d.w.trust = [0.; 2];
        d.w.cmp[2] = 0.;
        assert_eq!(d.derivative(0, 4 * 32 + 2, &dg, &zero), 0.);
        let v = d.forward();
        d.w.va = 0.;
        d.w.vg = [0.; 2];
        d.w.vm = [0.; 2];
        assert_ne!(d.forward()[5], v[5]);
    }
    #[test]
    fn ce_gradients_with_detached_guard() {
        let x = [1.2, -1., 0.7, 0.3];
        let p = [-0.9, 0.38, 0.8, -0.35];
        let feat = (3. - x.iter().map(|&v| f64::exp(v - 1.2)).sum::<f64>().ln()) / 3.;
        let eval = |x: &[f64], p| ce(x, 2, 0.9, Some(p), 0.002, 0.1, 0.5, Some(feat));
        let loss = |x: &[f64], p| {
            let row = eval(x, p).0;
            row[0] + 0.1 * row[1] + row[2]
        };
        let (row, dl) = eval(&x, p);
        let h = 1e-5;
        for i in 0..4 {
            let mut a = x;
            let mut b = x;
            a[i] += h;
            b[i] -= h;
            near(dl[i], 0.5 * (loss(&a, p) - loss(&b, p)) / (2. * h), 1e-8);
        }
        for (j, k) in [(0, 3), (1, 4), (3, 5)] {
            let mut a = p;
            let mut b = p;
            a[j] += h;
            b[j] -= h;
            near(row[k], (loss(&x, a) - loss(&x, b)) / (2. * h), 1e-8);
        }
    }
    #[test]
    fn ce_clamp_zero_and_disabled() {
        let x = [1000., -1000.];
        for mass in [0., 1e-35] {
            let (r, dl) = ce(&x, 1, 1., Some([0., mass, 1., 0.]), 0., 0., 1., None);
            assert_eq!(r[4], 0.);
            assert!(r.iter().chain(&dl).all(|v| v.is_finite()));
        }
        let plain = ce(&x, 1, 1., None, 0., 0.5, 1., None);
        assert_eq!(plain.1, [1., -1.]);
        assert_eq!(
            ce(&x, 1, 1., Some([f64::NAN, 0., 0., 0.]), 0., 0., 1., None),
            plain
        );
        assert_eq!(ce(&x, usize::MAX, 0., None, 0., 0., 1., None).0, [0.; 6]);
    }
    #[test]
    fn ce_extremes_masking_and_dynamic_anchor() {
        const INF: f64 = f64::INFINITY;
        const NAN: f64 = f64::NAN;
        const NEG: f64 = f64::NEG_INFINITY;
        for x in [[NEG, NEG], [1., NAN], [NAN, INF]] {
            let (loss, grad) = ce(&x, 0, 1., None, 0., 0., 1., None);
            assert_eq!(loss, [INF, INF, 0., 0., 0., 0.]);
            assert_eq!(grad, [0.; 2]);
            assert_eq!(ce(&x, usize::MAX, 0., None, 0., 0., 1., None).0, [0.; 6]);
        }
        let (loss, grad) = ce(&[INF, NEG, INF], 0, 1., None, 0., 0., 1., None);
        near(loss[0], 2f64.ln(), 1e-12);
        assert_eq!(grad, [-0.5, 0., 0.5]);
        let ptr = Some([0., 0.5, 1., 0.]);
        let (loss, grad) = ce(&[NEG, 1., NEG], 0, 1., ptr, 0., 0., 1., None);
        near(loss[0], 4f64.ln(), 1e-12);
        assert_eq!(loss[1], INF);
        assert_eq!(grad, [0.; 3]);
        let eval = |bias, anchor| ce(&[bias, bias, NEG], 0, 1., ptr, 0., anchor, 1., None);
        let (row, early) = eval(1e8, 0.08);
        let (same, late) = eval(1e8, 0.01);
        assert_eq!(row, same);
        assert_eq!((row, early.clone()), eval(0., 0.08));
        near(row[1], 2f64.ln(), 1e-12);
        near(early[0] - late[0], -0.035, 1e-12);
        near(early[1] - late[1], 0.035, 1e-12);
        assert_eq!(early[2], 0.);
        // Adding log(den) to mx before subtracting the target loses every
        // bit of the normalization term in FP32 for this tied pair.
        let mx = 1e8f32;
        let ld = 2f32.ln();
        assert_eq!(mx + ld, mx);
        near(f64::from(ld), row[1], 1e-7);
    }
    #[test]
    fn zclip_rejects_bad_step_before_any_ema_write() {
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut p = ZClip4 {
                sq: [1., 2., 3., 4.],
                ..Default::default()
            };
            clip_step(&mut p, 15);
            let saved = (p.mu, p.m2, p.fires, p.steps);
            p.sq[3] = invalid;
            clip_step(&mut p, 15);
            assert_eq!((p.mu, p.m2, p.fires, p.steps), saved);
            assert_eq!(p.scale, [0.; 4]);
            clip_step(&mut p, 7);
            assert_eq!(p.steps, [2, 2, 2, 1]);
        }
    }
    #[test]
    fn zclip_independent_warmup_and_winsorization() {
        let mut p = ZClip4 {
            sq: [0.04, 0., 0., 0.],
            ..Default::default()
        };
        for _ in 0..19 {
            clip_step(&mut p, 1);
        }
        p.sq = [100., 100., 0., 100.];
        clip_step(&mut p, 7);
        assert_eq!(p.steps, [20, 1, 1, 0]);
        near(p.scale[0] as f64, 0.085, 1e-6);
        near(p.scale[1] as f64, 1.35 * 0.65 / 10., 1e-6);
        near(p.mu[0] as f64, 0.2, 1e-6);
        assert_eq!(p.mu[1], 10.);
        assert_eq!(p.fires, [1., 1., 0., 0.]);
        assert_eq!(p.scale[2..], [1., 1.]);
    }
    #[test]
    fn adam_bias_correction_hashguard_and_bf16_ties() {
        let a = AdamRate {
            lr: 0.01,
            wd: 0.1,
            b1: 0.9,
            b2: 0.99,
            eps: 1e-8,
            bc1: 1. - 0.9,
            bc2: 1. - 0.99,
        };
        let [w, m, v] = adam(2., -3., 0., 0., a, None);
        near(w as f64, 2.008, 1e-6);
        near(m as f64, -0.3, 1e-6);
        near(v as f64, 0.09, 1e-6);
        near(adam(2., -3., 0., 0., a, Some(0.))[0] as f64, 1.998, 1e-6);
        near(adam(2., -3., 0., 0., a, Some(1.))[0] as f64, 2.0097, 1e-6);
        assert_eq!(bf(1. + 1. / 256.), bf(1.));
        assert_eq!(bf(1. + 3. / 256.), bf(1.) + 2);
    }
    #[test]
    fn polar_schatten_scale_transpose_and_zero() {
        let x = [1., 2., 0., 0., -1., 3.];
        let y = polar(&x, 2, 3);
        let tr = polar(&[1., 0., 2., -1., 0., 3.], 3, 2);
        for i in 0..6 {
            assert_eq!(y[i], tr[i % 3 * 2 + i / 3]);
        }
        assert_eq!(y, polar(&x.map(|v| v * 16.), 2, 3));
        assert_eq!(polar(&[0.; 6], 3, 2), [0.; 6]);
        let v = polar(&[1., 0., 0., 1.], 2, 2);
        assert!(v[0] > 0.75 && v[0] < 1.25);
        assert_eq!(v[0], v[3]);
        assert_eq!(v[1], 0.);
    }
    #[test]
    fn cautious_decay_and_norm_preservation() {
        let mut w = [1., -1.];
        let mut ema = [0.; 2];
        cautious(&mut w, &[1., 2.], &mut ema, 0.1, 0.2);
        assert_eq!(ema, [0.05, 0.2]);
        let lr = 0.1 * 2f64.sqrt();
        let a = (1. - w[0] as f64) / lr - 0.2;
        let b = (-1. - w[1] as f64) / lr;
        near(a, b, 1e-6);
        near(a * a + b * b, 5., 1e-6);
    }
    #[test]
    fn hashguard_slice_hits_and_bos_safe_centering() {
        let g = [0., 2., 0., 0., 1., 3., 5., 5.];
        let (w, snr) = table_step(&[1.; 8], &g, 1, None, 0.1, 0.015);
        assert_eq!(snr[0..4], [0., 0.8, 0., 0.]);
        near(snr[4] as f64, 1. / 1.5, 1e-6);
        near(w[0] as f64, 1. - 0.1 * 0.015, 1e-6);
        let (w, snr) = table_step(&[1.; 8], &g, 1, Some(7), 0.1, 0.);
        near((w[..7].iter().sum::<f32>() / 7.) as f64, 0.99, 1e-6);
        assert_eq!(snr[7], 1.);
        near(w[7] as f64, 0.9, 1e-6);
    }
    #[test]
    fn sinkhorn_active_rows_zero_columns_and_eleven_steps() {
        let out = sinkhorn(&[1., 3., 0., 4., 2., 0., 1e-7, 0., 0.], 3);
        for row in out[..6].chunks(3) {
            near(row.iter().map(|&x| (x as f64).powi(2)).sum(), 3., 1e-6);
            assert_eq!(row[2], 0.);
        }
        assert_eq!(out[6..], [0.; 3]);
        assert_eq!(sinkhorn(&[0.; 8], 2), [0.; 8]);
        near(out[0] as f64, 0.65078144062135, 1e-6);
    }
}
