// Pass 3 for gfx1100. All grid dimensions and type signatures are verified
// before execution. One writer per output. There are no cross-block waits.
#include <hip/hip_runtime.h>
#define KERNEL extern "C" __global__
using U16 = unsigned short;
using I64 = long long;
using B8 = U16 __attribute__((ext_vector_type(8)));
using F4 = float __attribute__((ext_vector_type(4)));
using F2 = float __attribute__((ext_vector_type(2)));
constexpr int V = 16384, BOS = V, Missing = V + 1;
#define DEVICE __device__ __forceinline__

DEVICE float fp(U16 x) { return __uint_as_float(static_cast<unsigned>(x)<<16); }
DEVICE U16 bf(float x) {
    unsigned a = __float_as_uint(x);
    return (a&0x7fffffffu)>0x7f800000u ? 0x7fc0u : (a+0x7fffu+((a>>16)&1u))>>16;
}
DEVICE float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }

// Use native cross-row and quad swizzles for XOR butterflies. Masks are
// permutations of 0..15 and both half-waves participate in every shuffle.
template<int I> DEVICE float swap_lane(float x) {
    unsigned v=__float_as_uint(x),r;
    if constexpr(I==16) r=__builtin_amdgcn_permlanex16(0u,v,0x76543210u,0xfedcba98u,false,false);
    else if constexpr(I==8) r=__builtin_amdgcn_permlane16(0u,v,0xfedcba98u,0x76543210u,false,false);
    else if constexpr(I==4) r=__builtin_amdgcn_permlane16(0u,v,0x32107654u,0xba98fedcu,false,false);
    else if constexpr(I==2) r=__builtin_amdgcn_mov_dpp(v,0x4e,15,15,false);
    else r=__builtin_amdgcn_mov_dpp(v,0xb1,15,15,false);
    return __uint_as_float(r);
}
template<int I,bool Max> DEVICE float butterfly(float x) {
    const float y=swap_lane<I>(x);
    const float v=Max?fmaxf(x,y):x+y;
    if constexpr(I==1) return v;
    else return butterfly<I/2,Max>(v);
}

// A fresh scratch slice per expression. Lane zero publishes the subtotal
// of each wave. All waves read the same eight values after the barrier.
template<bool Max=false> DEVICE float reduce(float x, float* s) {
    const int lane=threadIdx.x&31, w=threadIdx.x>>5;
    x=butterfly<16,Max>(x);
    if (!lane) s[w]=x;
    __syncthreads();
    return butterfly<4,Max>(s[lane&7]);
}

// Split the query dimension into fixed-size stripes. The leading row of the
// GEMM is a read-only halo for the previous alignment. Backward also includes
// one following row to carry its Witness derivative to the last query.
// Metadata rows are (current, previous, previous2, local_position, label).
struct Token {int x, p, a, rel, y;};
static_assert(sizeof(Token)==20, "token ABI");
struct Scores {
    float s, raw;
    bool valid, hit, target;
};
DEVICE float score(float dot, F4 par, F2 ctrl, int dist, bool one, bool two, bool dual) {
    float v=dot*par[0]+(one?par[1]:0.f)+(two?par[2]:0.f);
    if(dual) v=v+ctrl[0]*log1pf(float(dist))+(dist==0?ctrl[1]:0.f);
    return v;
}

DEVICE Scores scores(const U16* qk, const Token* tokens, const F2* controls,
                     F4 par, int i, int j, int T, bool dual, bool need_raw) {
    Scores r={-INFINITY,-INFINITY,false,false,false};
    Token q=tokens[i];
    // The first position in each packed lane has missing history. BOS itself
    // cannot be copied. Thus the legal range has exactly rel positions.
    if(j<=i-q.rel || j>i || q.x==BOS) return r;
    Token k=tokens[j];
    bool one=q.x==k.p && k.p!=BOS && k.p!=Missing;
    bool two=one && q.p==k.a && k.a!=Missing;
    r.valid=true;
    r.hit=one && k.a!=Missing;
    r.target=q.y==k.x;
    r.s=score(fp(qk[j]),par,controls[i],i-j,one,two,dual);
    if(need_raw && j>i-q.rel+1) {
        Token q0=tokens[i-1], k0=tokens[j-1];
        bool a=q0.x==k0.p && k0.p!=BOS && k0.p!=Missing;
        bool b=a && q0.p==k0.a && k0.a!=Missing;
        r.raw=score(fp(qk[j-1-T]),par,controls[i-1],i-j,a,b,dual);
    }
    return r;
}

// Saved rows = (previous raw maximum, inverse previous denominator, peak,
// inverse final denominator, tied maxima, inverse lift denominator, lift, mass).
// The eight scalars survive between forward and backward. No T x T matrix does.
KERNEL __launch_bounds__(256) void copy_forward(U16* alpha, float* stats, const U16* qk,
        const Token* meta, const F4* par, const F2* ctrl, int T, int H, int lo, int start, int pitch) {
    __shared__ float buf[8][8];
    const int b=blockIdx.y, h=b%H, u=blockIdx.x, i=lo+u, t=threadIdx.x;
    const Token* tok=meta+(b/H)*T;
    const F2* c=ctrl+b*T;
    qk+=(b*pitch+i-start)*T;
    alpha+=(b*gridDim.x+u)*T;
    float* st=stats+(b*T+i)*8;
    const int rel=tok[i].rel;
    const float count=float(max(0,rel-1));
    const F4 p=par[h];
    Scores a[4];
    float high=-INFINITY;
    #pragma unroll
    for(int k=0;k<4;++k) {
        int j=t+256*k;
        a[k]=scores(qk,tok,c,p,i,j,T,H==2,true);
        high=fmaxf(high,a[k].raw);
    }
    high=reduce<true>(high,buf[0]);
    if(rel<=1) high=0.f;
    float denom=0.f;
    #pragma unroll
    for(int k=0;k<4;++k) {
        a[k].raw=expf(a[k].raw-high);
        denom+=a[k].raw;
    }
    float inv=1.f/fmaxf(1.f,reduce(denom,buf[1]));
    float peak=-INFINITY, sum=0.f, hits=0.f;
    #pragma unroll
    for(int k=0;k<4;++k) {
        if(a[k].hit) {
            float ratio=count*(a[k].raw*inv);
            a[k].s+=p[3]*fminf(3.f,log1pf(ratio)-.6931471805599453f);
            hits+=1.f;
            sum+=ratio;
        }
        peak=fmaxf(peak,a[k].s);
    }
    peak=reduce<true>(peak,buf[2]);
    if(!rel) peak=0.f;
    float ss=0.f, ties=0.f;
    #pragma unroll
    for(int k=0;k<4;++k) {
        ties+=a[k].s==peak ? 1.f : 0.f;
        a[k].s=expf(a[k].s-peak);
        ss+=a[k].s;
    }
    float norm=1.f/fmaxf(1.f,reduce(ss,buf[3]));
    float mass=0.f;
    #pragma unroll
    for(int k=0;k<4;++k) {
        int j=t+k*256;
        float v=a[k].s*norm;
        if(j<T) alpha[j]=bf(v);
        mass+=a[k].target?v:0.f;
    }
    sum=reduce(sum,buf[4]);
    hits=reduce(hits,buf[5]);
    ties=reduce(ties,buf[6]);
    mass=reduce(mass,buf[7]);
    if(!t) {
        float raw=log1pf(sum)-log1pf(hits);
        st[0]=high; st[1]=inv; st[2]=peak; st[3]=norm;
        st[4]=fmaxf(1.f,ties); st[5]=fabsf(raw)<=3.f?1.f/(1.f+sum):0.f;
        st[6]=fmaxf(-3.f,fminf(3.f,raw)); st[7]=mass;
    }
}

// One extra query in this stripe supplies the indirect derivative to its
// predecessor. ds contains two independent contributions per pair before
// rounding. A separate consumption kernel is the workgroup boundary.
KERNEL __launch_bounds__(256) void copy_adjoint(U16* alpha, F2* ds, float* dc,
        const U16* qk, const U16* da, const Token* meta, const F4* par, const F2* ctrl,
        const float* stats, const F4* upstream, int T, int H, int lo, int start, int pitch, int rows) {
    __shared__ float buf[3][8];
    const int b=blockIdx.y, h=b%H, u=blockIdx.x, i=lo+u, t=threadIdx.x;
    const Token* tok=meta+(b/H)*T;
    const F2* c=ctrl+b*T;
    qk+=(b*pitch+i-start)*T;
    da+=(b*gridDim.x+u)*T;
    ds+=(b*gridDim.x+u)*T;
    const float* st=stats+(b*T+i)*8;
    F4 p=par[h], g=upstream[b*T+i]; // peak, sharpness, lift, mass
    const int rel=tok[i].rel;
    const float count=float(max(0,rel-1));
    float ag[4], a[4], r[4], local[4], dpeak[4];
    bool hit[4];
    float mean=0.f;
    #pragma unroll
    for(int k=0;k<4;++k) {
        const int j=t+256*k;
        Scores s=scores(qk,tok,c,p,i,j,T,H==2,true);
        hit[k]=s.hit;
        a[k]=0.f; ag[k]=0.f; r[k]=0.f; local[k]=0.f; dpeak[k]=0.f;
        if(s.valid) {
            r[k]=expf(s.raw-st[0])*st[1];
            if(s.hit) {
                local[k]=log1pf(count*r[k])-.6931471805599453f;
                s.s+=p[3]*fminf(3.f,local[k]);
            }
            a[k]=expf(s.s-st[2])*st[3];
            ag[k]=fp(da[j])+(s.target?g[3]:0.f);
            mean+=a[k]*ag[k];
            dpeak[k]=s.s==st[2] ? (g[0]+g[1])/st[4] : 0.f;
        }
        if(u<rows && j<T) alpha[(b*rows+u)*T+j]=bf(a[k]);
    }
    mean=reduce(mean,buf[0]);
    float credit=0.f, mean0=0.f, d1[4], dr[4];
    #pragma unroll
    for(int k=0;k<4;++k) {
        d1[k]=a[k]*((ag[k]-mean)-g[1])+dpeak[k];
        dr[k]=0.f;
        if(hit[k]) {
            credit+=d1[k]*fminf(3.f,local[k]);
            dr[k]=count*((local[k]<=3.f?d1[k]*p[3]/(1.f+count*r[k]):0.f)+g[2]*st[5]);
            mean0+=r[k]*dr[k];
        }
    }
    mean0=reduce(mean0,buf[1]);
    credit=reduce(credit,buf[2]);
    if(!t && u<rows) dc[b*T+i]=credit;
    #pragma unroll
    for(int k=0;k<4;++k) {
        int j=t+256*k;
        if(j<T) ds[j]=F2{d1[k],r[k]*(dr[k]-mean0)};
    }
}

// Shift the previous-row derivative diagonally, add the direct term, apply
// scale, then round exactly once to the BF16 matrix-adjoint input.
KERNEL __launch_bounds__(256) void copy_combine(U16* dot_grad, F4* parts, F2* controls,
        const F2* ds, const U16* qk, const Token* meta, const F4* par,
        int T, int H, int lo, int start, int pitch, int work) {
    __shared__ float buf[5][8];
    const int b=blockIdx.y, h=b%H, u=blockIdx.x, i=lo+u, t=threadIdx.x;
    const Token* tok=meta+(b/H)*T;
    const Token q=tok[i];
    qk+=(b*pitch+i-start)*T;
    ds+=(b*work+u)*T;
    dot_grad+=(b*gridDim.x+u)*T;
    const bool next=u+1<work && i+1<T && tok[i+1].rel>0;
    float scale=0.f, b1=0.f, b2=0.f, rec=0.f, self=0.f;
    #pragma unroll
    for(int k=0;k<4;++k) {
        const int j=t+k*256;
        if(j>=T) continue;
        float g=ds[j][0]+(next && j+1<T?ds[j+T+1][1]:0.f);
        if(j>i-q.rel && j<=i) {
            Token src=tok[j];
            bool one=q.x==src.p && src.p!=BOS && src.p!=Missing;
            bool two=one && q.p==src.a && src.a!=Missing;
            scale+=fp(qk[j])*g;
            b1+=one?g:0.f;
            b2+=two?g:0.f;
            if(H==2) {
                rec+=log1pf(float(i-j))*g;
                self+=i==j?g:0.f;
            }
        }
        dot_grad[j]=bf(g*par[h][0]);
    }
    scale=reduce(scale,buf[0]);
    b1=reduce(b1,buf[1]);
    b2=reduce(b2,buf[2]);
    if(H==2) {
        rec=reduce(rec,buf[3]);
        self=reduce(self,buf[4]);
    }
    if(!t) {
        parts[b*T+i]=F4{scale,b1,b2,0.f};
        controls[b*T+i]=F2{rec,self};
    }
}

// One block owns the entire vocab row. Inputs are overwritten with dlogits
// after the target, maximum, and partition have all been read. Logits and
// their adjoint alias the SAME bounded stripe. All reductions are in FP32.
KERNEL __launch_bounds__(256) void copy_ce(B8* scratch, F4* loss, F4* source, F2* output,
        const I64* labels, const float* pre, const float* mass, const bool* enabled,
        const float* guard, const float* anchor, const float* inverse, float z) {
    __shared__ float buf[2][8];
    __shared__ float coeff[3];
    int i=blockIdx.x, t=threadIdx.x;
    scratch+=i*(V/8);
    B8 data[8];
    float high=-INFINITY;
    #pragma unroll
    for(int j=0;j<8;++j) {
        data[j]=scratch[t+256*j];
        #pragma unroll
        for(int k=0;k<8;++k) high=fmaxf(high,fp(data[j][k]));
    }
    high=reduce<true>(high,buf[0]);
    float s[8]={};
    #pragma unroll
    for(int j=0;j<8;++j)
        #pragma unroll
        for(int k=0;k<8;++k) s[k]+=expf(fp(data[j][k])-high);
    float tot=((s[0]+s[2])+(s[1]+s[3]))+((s[4]+s[6])+(s[5]+s[7]));
    float l=logf(reduce(tot,buf[1]));
    I64 y=labels[i];
    bool ok=y>=0 && y<V;
    if(!t) {
        const float lse=high+l;
        const float base=ok?(high-fp(reinterpret_cast<U16*>(scratch)[y]))+l:0.f;
        const float feat=(fmaxf(-12.f,fminf(0.f,-l))+3.f)/3.f;
        const float g=pre[i]+guard[0]*feat;
        const bool en=enabled[i], nz=en && mass[i]>0.f;
        const float sp=log1pf(expf(-fabsf(g)));
        const float neg=fminf(-g,0.f)-sp, pos=fminf(g,0.f)-sp;
        const float a=-base+(en?neg:0.f);
        const float b=nz?pos+logf(mass[i]):-INFINITY;
        const float joint=nz?fmaxf(a,b)+log1pf(expf(-fabsf(a-b))):a;
        const float post=nz?sigmoid(b-a):0.f;
        const float lam=en?sigmoid(g):0.f;
        const float dg=ok && en ? (lam-post)*inverse[0] : 0.f;
        const float dm=ok && nz ? -expf(pos-joint)*inverse[0] : 0.f;
        loss[i]=F4{ok?-joint:0.f,base,ok?(lse*lse)*z:0.f,-l};
        source[i]=F4{dg,dm,dg*feat,0.f};
        output[i]=F2{g,lam};
        coeff[0]=lse;
        coeff[1]=ok?((nz?sigmoid(a-b):1.f)+anchor[0])*inverse[0]:0.f;
        coeff[2]=ok?(2.f*lse)*(z*inverse[0]):0.f;
    }
    __syncthreads();
    float lse=coeff[0], a=coeff[1], b=coeff[2];
    #pragma unroll
    for(int j=0;j<8;++j) {
        B8 v;
        #pragma unroll
        for(int k=0;k<8;++k) {
            float p=expf(fp(data[j][k])-lse);
            v[k]=bf((a*p-(8*(t+256*j)+k==y?a:0.f))+b*p);
        }
        scratch[t+256*j]=v;
    }
}

// Hash addresses only. EmbeddingBackward in PyTorch retains its sorted,
// deterministic aggregation and the real parameter layout for both tables.
DEVICE unsigned residue(unsigned long long x) {
    // All values are <2^63. Two folds modulo (2^31 - 1) and one subtract.
    constexpr unsigned long long m=2147483647ull;
    x=(x&m)+(x>>31);
    x=(x&m)+(x>>31);
    return unsigned(x>=m?x-m:x);
}
DEVICE unsigned address(unsigned x, unsigned y, unsigned z, unsigned salt,
                        unsigned mult, unsigned mix, bool tri) {
    unsigned long long h=x^salt;
    h=residue(h*mult+y+9176);
    if(tri) h=residue(h*mult+z+18352);
    h=residue((h^(h>>16))*mix);
    return (h^(h>>13))&65535;
}
KERNEL __launch_bounds__(256) void engram(I64* left, I64* right, const I64* a,
        const I64* b, const I64* x, int n, int dual) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n) return;
    unsigned u=a[i], t=b[i], z=x[i];
    if(!dual) {
        left[i]=address(t,z,0,7639,1000003,2246822519u,false);
        right[i]=address(u,t,z,9157,1000003,2246822519u,true);
        return;
    }
    left[4*i]=address(t,z,0,7639,1000003,2000000011u,false);
    left[4*i+1]=65536+address(t,z,0,29717,1000033,2000000033u,false);
    left[4*i+2]=131072+address(t,z,0,53411,1000037,2000000063u,false);
    left[4*i+3]=196608+address(u,z,0,79193,1000039,2000000087u,false);
    right[4*i]=address(u,t,z,9157,1000003,2000000089u,true);
    right[4*i+1]=65536+address(u,t,z,41611,1000033,2000000099u,true);
    right[4*i+2]=131072+address(u,t,z,67801,1000037,2000000137u,true);
    right[4*i+3]=196608+address(u,z,0,95203,1000081,2000000141u,false);
}

// Same 64-byte, round-trip-verified per-matrix descriptors as Pass 2. Only
// shape fields are read here. Padded rows do not belong in the trace divisor.
struct Matrix {
    const float* g; float *momentum, *weight, *ema; U16* shadow;
    int rows, cols;
    float lr, decay, mu, one_minus_mu;
};
static_assert(sizeof(Matrix)==64, "matrix ABI");
KERNEL __launch_bounds__(256) void true_trace(float* coeff, const U16* gram,
                                              const Matrix* desc, int padded) {
    __shared__ float buf[8];
    const int m=blockIdx.x, n=gridDim.x;
    const int r=min(desc[m].rows,desc[m].cols);
    float v=0.f;
    for(int j=threadIdx.x;j<r;j+=256) v+=fp(gram[m*padded*padded+j*(padded+1)]);
    v=reduce(v,buf);
    if(!threadIdx.x) {
        float p=fminf(1.f,fmaxf(0.f,(.8f-v/r)/.3f));
        coeff[m]=1.875f+1.5695f*p;
        coeff[n+m]=-1.25f-3.525f*p;
        coeff[2*n+m]=.375f+1.6565f*p;
    }
}

// BalancedNesterov. Consecutive subwaves own complete physical rows. The
// three production widths are 16 (N2), 64 (F0), and 512 (tied vocabulary).
template<int W> DEVICE float rowsum(float x) {
    return butterfly<W/2,false>(x);
}

template<int N> DEVICE void balance_start(float* rho, F4* u, F4* momentum,
                                          const F4* grad, int rows, float beta, float mix) {
    constexpr int W=N==512 ? 32 : N/4, R=256/W, L=N/(4*W);
    int t=threadIdx.x, i=blockIdx.x*R+t/W, lane=t%W;
    if(i>=rows) return;
    float s=0.f;
    #pragma unroll
    for(int k=0;k<L;++k) {
        int p=i*(N/4)+k*W+lane;
        F4 g=grad[p], m=momentum[p], z;
        #pragma unroll
        for(int j=0;j<4;++j) {
            m[j]=__builtin_fmaf(mix,g[j]-m[j],m[j]);
            z[j]=__builtin_fmaf(beta-1.f,m[j]-g[j],m[j]);
            s+=z[j]*z[j];
        }
        momentum[p]=m;
        u[p]=z;
    }
    s=rowsum<W>(s);
    if(!lane) rho[i]=sqrtf(s);
}

KERNEL __launch_bounds__(256) void balance_momentum(float* rho, F4* u, F4* momentum,
        const F4* grad, int rows, int cols, float beta, float mix) {
    if(cols==512) balance_start<512>(rho,u,momentum,grad,rows,beta,mix);
    else if(cols==64) balance_start<64>(rho,u,momentum,grad,rows,beta,mix);
    else balance_start<16>(rho,u,momentum,grad,rows,beta,mix);
}

// Iteration 0 = active-row gate + first normalization. Iterations 1..5 fuse
// a column division with the next row normalization. Accumulate column
// squares for the next pass while the normalized vector is still in VGPRs.
template<int N> DEVICE void balance_rows(F4* u, F4* weight, float* part, const float* rho,
        const float* threshold, const F4* col, int rows, int phase, float rate, F4* partial) {
    constexpr int W=N==512?32:N/4, R=256/W, L=N/(4*W), I=8/L;
    const int t=threadIdx.x, lane=t%W, wave=t/32;
    F4 acc[L]={}, divisor[L];
    #pragma unroll
    for(int k=0;k<L;++k) divisor[k]=col[k*W+lane];
    const int row0=blockIdx.x*(I*R)+t/W;
    #pragma unroll 2
    for(int z=0;z<I;++z) {
        const int row=row0+z*R;
        const int p=row*(N/4)+lane;
        F4 x[L]={};
        float e=0.f;
        #pragma unroll
        for(int k=0;k<L;++k) {
            F4 v={};
            if(row<rows) v=u[p+k*W];
            if(phase) v/=divisor[k];
            x[k]=v;
            #pragma unroll
            for(int j=0;j<4;++j) e+=v[j]*v[j];
        }
        float length=0.f;
        if(!phase) {
            if(row<rows) length=rho[row];
        } else length=sqrtf(rowsum<W>(e));
        bool active=phase || length>threshold[0];
        #pragma unroll
        for(int k=0;k<L;++k) {
            int idx=p+k*W;
            F4 v=active ? x[k]/(length+1.e-20f) : F4{};
            if(phase==5) {
                if(row<rows) {
                    F4 w=weight[idx];
                    #pragma unroll
                    for(int j=0;j<4;++j) w[j]=__builtin_fmaf(-rate,v[j]*sqrtf(float(N)),w[j]);
                    weight[idx]=w;
                }
            } else {
                if(row<rows) u[idx]=v;
                acc[k]+=v*v;
            }
        }
    }
    if(phase==5) return;
    #pragma unroll
    for(int k=0;k<L;++k) {
        F4 a=acc[k];
        #pragma unroll
        for(int q=W;q<32;q*=2)
            #pragma unroll
            for(int j=0;j<4;++j) a[j]+=__shfl_xor(a[j],q,32);
        if(t%32<W) partial[wave*(N/4)+k*W+lane]=a;
    }
    __syncthreads();
    if(t<N/4) {
        F4 sum={};
        #pragma unroll
        for(int j=0;j<8;++j) sum+=partial[j*(N/4)+t];
        #pragma unroll
        for(int j=0;j<4;++j) part[(4*t+j)*gridDim.x+blockIdx.x]=sum[j];
    }
}

KERNEL __launch_bounds__(256) void balance_sweep(F4* u, F4* weight, float* part, const float* rho,
        const float* threshold, const F4* col, int rows, int cols, int phase, float rate) {
    __shared__ F4 scratch[8*128];
    if(cols==512) balance_rows<512>(u,weight,part,rho,threshold,col,rows,phase,rate,scratch);
    else if(cols==64) balance_rows<64>(u,weight,part,rho,threshold,col,rows,phase,rate,scratch);
    else balance_rows<16>(u,weight,part,rho,threshold,col,rows,phase,rate,scratch);
}

KERNEL __launch_bounds__(256) void balance_columns(float* norm, const float* part, int tiles) {
    __shared__ float scratch[8];
    const int j=blockIdx.x;
    float s=0.f;
    for(int i=threadIdx.x;i<tiles;i+=256) s+=part[j*tiles+i];
    s=reduce(s,scratch);
    if(!threadIdx.x) norm[j]=sqrtf(s)+1.e-20f;
}

// Triangle-only Gram-square with a fused polynomial epilogue. Every WMMA
// lane owns one column and eight interleaved rows. Replicate A and B in
// lanes 16..31. One block owns the output tile AND its off-diagonal mirror.
using A16 = short __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
struct alignas(16) Slab { B8 x[64][5]; };

DEVICE A16 frag(const Slab& s, int row, int bank) {
    B8 a=s.x[row][2*bank],b=s.x[row][2*bank+1];
    return __builtin_bit_cast(A16,__builtin_shufflevector(a,b,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
}
DEVICE Acc mma(A16 a,A16 b,Acc c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,c);
}
DEVICE void pair_load(B8 (&v)[2],const U16* src,int ld,int k) {
    int t=threadIdx.x, pos=(t/4)*ld+k+(t%4)*8;
    v[0]=*reinterpret_cast<const B8*>(src+pos);
    v[1]=*reinterpret_cast<const B8*>(src+pos+32*ld);
}
DEVICE void pair_stage(Slab& s,const B8 (&v)[2]) {
    int t=threadIdx.x;
    s.x[t/4][t%4]=v[0];
    s.x[t/4+32][t%4]=v[1];
}
DEVICE void tile_product(Acc (&c)[2][2], const U16* a, const U16* b, int K, Slab (&lds)[2][2]) {
    const int t=threadIdx.x, w=t/32, row=(w/2)*32+(t%16), col=(w%2)*32+(t%16);
    B8 u[2],v[2];
    pair_load(u,a,K,0); pair_load(v,b,K,0);
    pair_stage(lds[0][0],u); pair_stage(lds[0][1],v);
    #pragma unroll 1
    for(int k=0;k<K;k+=32) {
        const int buf=(k/32)&1;
        if(k+32<K) {
            pair_load(u,a,K,k+32);
            pair_load(v,b,K,k+32);
        }
        __syncthreads();
        #pragma unroll
        for(int p=0;p<2;++p) {
            A16 aa[2],bb[2];
            #pragma unroll
            for(int j=0;j<2;++j) {
                aa[j]=frag(lds[buf][0],row+16*j,p);
                bb[j]=frag(lds[buf][1],col+16*j,p);
            }
            #pragma unroll
            for(int i=0;i<2;++i)
                #pragma unroll
                for(int j=0;j<2;++j) c[i][j]=mma(aa[i],bb[j],c[i][j]);
        }
        if(k+32<K) {
            pair_stage(lds[buf^1][0],u);
            pair_stage(lds[buf^1][1],v);
        }
    }
}

KERNEL __launch_bounds__(128,4) void gram_poly(U16* out, const U16* g, const float* coeff, int adaptive) {
    __shared__ Slab lds[2][2];
    const int t=threadIdx.x, wave=t/32, m=blockIdx.y, n=gridDim.y;
    int a=0, b=blockIdx.x;
    while(b>a) { b-=a+1; ++a; }
    g+=m*512*512;
    out+=m*512*512;
    Acc c[2][2]={};
    tile_product(c,g+a*64*512,g+b*64*512,512,lds);
    float beta=adaptive?coeff[n+m]:-4.775f;
    float alpha=adaptive?coeff[2*n+m]:2.0315f;
    int row=a*64+(wave/2)*32+(t%32)/16, col=b*64+(wave%2)*32+(t%16);
    #pragma unroll
    for(int i=0;i<2;++i)
        #pragma unroll
        for(int j=0;j<2;++j)
            #pragma unroll
            for(int k=0;k<8;++k) {
                int r=row+16*i+2*k, p=col+16*j;
                float v=c[i][j][k], old=fp(g[r*512+p]);
                // Iterations 3/4 round the square before the adaptive blend.
                U16 z=bf(adaptive ? old*beta+fp(bf(v))*alpha : __builtin_fmaf(v,alpha,old*beta));
                out[r*512+p]=z;
                if(a!=b) out[p*512+r]=z;
            }
}

// Causal 8:4 grouped-query attention. Pairs of waves share natural K rows
// and transposed V in LDS. In K*Q^T a column (lane % 16) is a query.
// The two half-waves hold even/odd keys, so a row statistic needs only
// one inter-half shuffle. Queries and keys have width 64, in BF16.
using B2 = U16 __attribute__((ext_vector_type(2)));
struct alignas(16) Rows { B8 x[32][9]; };
struct Input2 { B8 a[2], b[2]; };
struct ForwardTile { Rows key; Slab vt; };
struct QueryTile { Rows key,val; Slab kt; };
struct KeyTile { Rows q,dy; Slab qt,dyt; };
static_assert(sizeof(ForwardTile)==9728 && sizeof(QueryTile)==14336 && sizeof(KeyTile)==19456,
              "attention LDS layout");

template<int Heads> DEVICE Input2 read2(const U16* a, const U16* b, int start, int h) {
    Input2 u;
    int t=threadIdx.x, idx=((start+2*(t/8))*Heads+h)*8+t%8;
    #pragma unroll
    for(int k=0;k<2;++k) {
        u.a[k]=reinterpret_cast<const B8*>(a)[idx+k*Heads*8];
        u.b[k]=reinterpret_cast<const B8*>(b)[idx+k*Heads*8];
    }
    return u;
}
DEVICE void stage_natural(Rows& dst,const B8 (&v)[2]) {
    const int t=threadIdx.x;
    dst.x[2*(t/8)][t%8]=v[0];
    dst.x[2*(t/8)+1][t%8]=v[1];
}
DEVICE void stage_transpose(Slab& dst,const B8 (&v)[2]) {
    const int t=threadIdx.x, row=(t%8)*8, col=(t/8)^((t&3)*4);
    #pragma unroll
    for(int j=0;j<8;++j)
        reinterpret_cast<B2*>(&dst)[(row+j)*20+col]=B2{v[0][j],v[1][j]};
}
DEVICE A16 transposed_frag(const Slab& s,int row,int p) {
    const int perm=(row>>3)&3;
    B8 a=s.x[row][(2*p)^perm],b=s.x[row][(2*p+1)^perm];
    return __builtin_bit_cast(A16,__builtin_shufflevector(a,b,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
}
DEVICE A16 natural_frag(const Rows& s,int row,int p) {
    B8 a=s.x[row][2*p],b=s.x[row][2*p+1];
    return __builtin_bit_cast(A16,__builtin_shufflevector(a,b,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
}
DEVICE Acc score16(const Rows& s,const A16 (&q)[4],int r) {
    Acc v={};
    #pragma unroll
    for(int j=0;j<4;++j) v=mma(natural_frag(s,r,j),q[j],v);
    return v;
}
DEVICE A16 interleave(Acc x) {
    using U8x = unsigned __attribute__((ext_vector_type(8)));
    U8x pack;
    const unsigned lanes=(threadIdx.x&16)?0x03020706u:0x07060302u;
    #pragma unroll
    for(int j=0;j<8;++j) {
        unsigned a=__float_as_uint(x[j]);
        const unsigned e=a&0x7fffffffu;
        unsigned r=e>0x7f800000u?0x7fc00000u:a+0x7fffu+((a>>16)&1u);
        unsigned other=__builtin_amdgcn_permlanex16(0u,r,0x76543210u,0xfedcba98u,false,false);
        pack[j]=__builtin_amdgcn_perm(other,r,lanes);
    }
    return __builtin_bit_cast(A16,pack);
}
DEVICE void store64(U16* dst,Acc (&x)[4],float scale) {
    #pragma unroll
    for(int j=0;j<4;++j) {
        A16 a=interleave(x[j]*scale);
        if(!(threadIdx.x&16)) reinterpret_cast<A16*>(dst)[j]=a;
    }
}
DEVICE void read64(A16 (&x)[4],const U16* src) {
    #pragma unroll
    for(int j=0;j<4;++j) x[j]=reinterpret_cast<const A16*>(src)[j];
}
DEVICE void value16(Acc (&y)[4],const Slab& v,int row,int bank,A16 p) {
    #pragma unroll
    for(int k=0;k<4;++k) y[k]=mma(transposed_frag(v,16*k+row,bank),p,y[k]);
}
constexpr float ScaleLog2 = .125f * 1.4426950408889634f;
DEVICE float exp2_hw(float x) { return __builtin_amdgcn_exp2f(x); }

KERNEL __launch_bounds__(128) void gqa_forward(U16* out, float* lse, const U16* q,
        const U16* k, const U16* v, const int2* span, U16* gated, const U16* prob, int use_gate) {
    __shared__ ForwardTile sm[2];
    const int t=threadIdx.x, wave=t/32, lane=t%16, odd=(t>>4)&1;
    const int base=32*blockIdx.x, kv=blockIdx.y, h=2*kv+(wave&1);
    const int i=base+(wave/2)*16+lane, limit=span[i].x;
    const int first=min(base,max(0,span[base].x))&~31;
    const int idx=i*8+h;
    A16 query[4];
    read64(query,q+idx*64);
    Acc result[4]={};
    float high=-1.e30f, total=0.f;
    Input2 data=read2<4>(k,v,first,kv);
    stage_natural(sm[0].key,data.a);
    stage_transpose(sm[0].vt,data.b);
    #pragma unroll 1
    for(int j=first;j<=base;j+=32) {
        const int buf=((j-first)/32)&1;
        if(j<base) data=read2<4>(k,v,j+32,kv);
        __syncthreads();
        Acc a[2];
        float mx=high;
        #pragma unroll
        for(int p=0;p<2;++p) {
            a[p]=score16(sm[buf].key,query,p*16+lane);
            #pragma unroll
            for(int r=0;r<8;++r) {
                int col=j+16*p+2*r+odd;
                a[p][r]=col>=limit && col<=i ? a[p][r]*ScaleLog2 : -INFINITY;
                mx=fmaxf(mx,a[p][r]);
            }
        }
        mx=fmaxf(mx,swap_lane<16>(mx));
        const float adjust=exp2_hw(high-mx);
        high=mx;
        #pragma unroll
        for(int r=0;r<4;++r) result[r]*=adjust;
        float sum=0.f;
        #pragma unroll
        for(int p=0;p<2;++p) {
            #pragma unroll
            for(int r=0;r<8;++r) {
                a[p][r]=exp2_hw(a[p][r]-mx);
                sum+=a[p][r];
            }
            value16(result,sm[buf].vt,lane,p,interleave(a[p]));
        }
        total=__builtin_fmaf(total,adjust,sum+swap_lane<16>(sum));
        if(j<base) {
            stage_natural(sm[buf^1].key,data.a);
            stage_transpose(sm[buf^1].vt,data.b);
        }
    }
    const float inv=1.f/total;
    const float gate=use_gate?fp(prob[idx]):1.f;
    #pragma unroll
    for(int p=0;p<4;++p) {
        A16 a=interleave(result[p]*inv);
        if(!odd) {
            reinterpret_cast<A16*>(out)[idx*4+p]=a;
            if(use_gate) {
                #pragma unroll
                for(int l=0;l<16;++l) a[l]=bf(fp(a[l])*gate);
                reinterpret_cast<A16*>(gated)[idx*4+p]=a;
            }
        }
    }
    if(!odd) lse[idx]=high+log2f(total);
}

// Delta is a fixed-order sum over the 64 features of a single query.
KERNEL __launch_bounds__(256) void gqa_delta(float* delta, const B2* out, const B2* dy,
        B2* datt, U16* dg, const U16* prob, int use_gate) {
    int t=threadIdx.x, i=blockIdx.x*256+t;
    B2 a=out[i], g=dy[i];
    if(use_gate) {
        float p=fp(prob[i/32]), d=0.f;
        #pragma unroll
        for(int j=0;j<2;++j) {
            d+=fp(bf(fp(a[j])*fp(g[j])));
            g[j]=bf(p*fp(g[j]));
        }
        d=rowsum<32>(d);
        if(!(t&31)) dg[i/32]=bf(d);
        datt[i]=g;
    }
    float v=rowsum<32>(fp(a[0])*fp(g[0])+fp(a[1])*fp(g[1]));
    if(!(t&31)) delta[i/32]=v;
}

KERNEL __launch_bounds__(128) void gqa_dq(U16* dq, const U16* q, const U16* k,
        const U16* v, const U16* dy, const float* lse, const float* delta, const int2* span) {
    __shared__ QueryTile sm[2];
    const int t=threadIdx.x, wave=t/32, lane=t%16, odd=(t>>4)&1;
    const int base=32*blockIdx.x, kv=blockIdx.y, h=2*kv+(wave&1);
    const int i=base+(wave/2)*16+lane, limit=span[i].x;
    const int first=min(base,max(0,span[base].x))&~31;
    const int idx=i*8+h;
    A16 query[4],dout[4];
    read64(query,q+idx*64);
    read64(dout,dy+idx*64);
    const float l=lse[idx], d=delta[idx];
    Acc result[4]={};
    Input2 data=read2<4>(k,v,first,kv);
    stage_natural(sm[0].key,data.a);
    stage_natural(sm[0].val,data.b);
    stage_transpose(sm[0].kt,data.a);
    #pragma unroll 1
    for(int j=first;j<=base;j+=32) {
        const int buf=((j-first)/32)&1;
        if(j<base) data=read2<4>(k,v,j+32,kv);
        __syncthreads();
        #pragma unroll
        for(int p=0;p<2;++p) {
            Acc a=score16(sm[buf].key,query,p*16+lane);
            Acc g=score16(sm[buf].val,dout,p*16+lane);
            #pragma unroll
            for(int r=0;r<8;++r) {
                int col=j+16*p+2*r+odd;
                float z=col>=limit && col<=i ? exp2_hw(a[r]*ScaleLog2-l) : 0.f;
                g[r]=z*(g[r]-d);
            }
            value16(result,sm[buf].kt,lane,p,interleave(g));
        }
        if(j<base) {
            stage_natural(sm[buf^1].key,data.a);
            stage_natural(sm[buf^1].val,data.b);
            stage_transpose(sm[buf^1].kt,data.a);
        }
    }
    store64(dq+idx*64,result,.125f);
}

// A block owns 64 keys of one KV head. Both query heads are accumulated
// in FP32 before casting dK and dV. All waves visit exactly the same tiles.
KERNEL __launch_bounds__(128) void gqa_dkv(U16* dk, U16* dv, const U16* q, const U16* k,
        const U16* v, const U16* dy, const float* lse, const float* delta, const int2* span) {
    __shared__ KeyTile sm;
    const int t=threadIdx.x, w=t/32, lane=t%16, odd=(t>>4)&1;
    const int base=64*blockIdx.x, kv=blockIdx.y;
    const int i=base+16*w+lane, end=span[i].y, last=min(int(gridDim.x)*64,span[base+63].y);
    const int idx=i*4+kv;
    A16 key[4],val[4];
    read64(key,k+idx*64);
    read64(val,v+idx*64);
    Acc ak[4]={},av[4]={};
    #pragma unroll 1
    for(int head=0;head<2;++head) {
        const int h=2*kv+head;
        Input2 data=read2<8>(q,dy,base,h);
        #pragma unroll 1
        for(int j=base;j<last;j+=32) {
            __syncthreads();
            stage_natural(sm.q,data.a);
            stage_natural(sm.dy,data.b);
            stage_transpose(sm.qt,data.a);
            stage_transpose(sm.dyt,data.b);
            if(j+32<last) data=read2<8>(q,dy,j+32,h);
            __syncthreads();
            #pragma unroll 1
            for(int p=0;p<2;++p) {
                Acc a=score16(sm.q,key,p*16+lane);
                Acc g=score16(sm.dy,val,p*16+lane);
                #pragma unroll
                for(int r=0;r<8;++r) {
                    const int col=j+16*p+2*r+odd, id=col*8+h;
                    a[r]=col>=i && col<end ? exp2_hw(a[r]*ScaleLog2-lse[id]) : 0.f;
                    g[r]=a[r]*(g[r]-delta[id]);
                }
                value16(ak,sm.qt,lane,p,interleave(g));
                value16(av,sm.dyt,lane,p,interleave(a));
            }
        }
    }
    store64(dk+idx*64,ak,.125f);
    store64(dv+idx*64,av,1.f);
}

// ReLU^2 in the up-product epilogue. Retain the rounded preactivation for
// the chain rule, including tiny nonzero BF16 values that square to zero.
// The temporary square dies immediately after down projection. The original
// weight-adjoint consumes the preactivation and replays the square in LDS.
template<int K,int N,bool Up> DEVICE void expert_forward(U16* result, U16* pre,
        const U16* x, const U16* weight, const int4* tiles, Slab (&lds)[2][2]) {
    const int4 tile=tiles[blockIdx.x];
    if(!tile.z) return;
    const int t=threadIdx.x, w=t/32, n=blockIdx.y*64;
    const int row=w/2*32+t%32/16, col=w%2*32+t%16;
    Acc a[2][2]={};
    tile_product(a,x+tile.y*K,weight+(tile.x*N+n)*K,K,lds);
    #pragma unroll
    for(int r=0;r<2;++r)
        #pragma unroll
        for(int p=0;p<2;++p)
            #pragma unroll
            for(int j=0;j<8;++j) {
                int i=row+16*r+2*j, idx=(tile.y+i)*N+n+col+16*p;
                U16 v=i<tile.z ? bf(a[r][p][j]) : 0;
                if(Up) {
                    pre[idx]=v;
                    float z=fp(v);
                    v=z<=0.f?0:bf(z*z);
                }
                result[idx]=v;
            }
}
KERNEL __launch_bounds__(128,4) void up_squared(U16* act, U16* pre, const U16* x,
        const U16* w, const int4* tiles) {
    __shared__ Slab lds[2][2];
    expert_forward<512,576,true>(act,pre,x,w,tiles,lds);
}
KERNEL __launch_bounds__(128,4) void down_squared(U16* y, const U16* act,
        const U16* w, const int4* tiles) {
    __shared__ Slab lds[2][2];
    expert_forward<576,512,false>(y,nullptr,act,w,tiles,lds);
}
KERNEL __launch_bounds__(256) void relu_square(B8* out, const B8* x, const B8* grad, int n, int backward) {
    int t=blockIdx.x*256+threadIdx.x;
    if(t>=n) return;
    B8 v=x[t], g=backward?grad[t]:v;
    #pragma unroll
    for(int j=0;j<8;++j) {
        float a=fp(v[j]);
        v[j]=a<=0.f?0:bf(backward?(2.f*a)*fp(g[j]):a*a);
    }
    out[t]=v;
}

// Two-stream entry with the residual handoff, sublayer RMS gain and the
// four-lag Canon in one operation. Mode 0 applies the inter-layer correction.
// Mode 1 consumes the preceding write. Every output row has a unique owner.
template<int N> DEVICE void all_sums(float (&v)[N], float (&s)[N][8]) {
    const int lane=threadIdx.x%32, w=threadIdx.x/32;
    #pragma unroll
    for(int k=0;k<N;++k) {
        v[k]=rowsum<32>(v[k]);
        if(!lane) s[k][w]=v[k];
    }
    __syncthreads();
    #pragma unroll
    for(int k=0;k<N;++k) v[k]=rowsum<8>(s[k][lane&7]);
}
DEVICE float rnd(float f) {return fp(bf(f));}
DEVICE float dot2(F2 a,F2 b) {return a[0]*b[0]+a[1]*b[1];}
DEVICE F2 widen(B2 a) {return F2{fp(a[0]),fp(a[1])};}

KERNEL __launch_bounds__(256) void hc_canon(F2* out, float* ctrl, float* inv, F2* mid,
        const F2* src, const B2* proj, const float* prev, const B2* delta, const F2* change,
        const F2* gain, const F2* taps, const I64* rel, int rows, int strip, int write) {
    __shared__ float buf0[8], buf1[4][8], buf2[8];
    const int t=threadIdx.x, first=blockIdx.x*strip, end=min(rows,first+strip);
    const F2 w0=taps[t], w1=taps[256+t], w2=taps[512+t], w3=taps[768+t], norm=gain[t];
    B2 weight[4][2];
    #pragma unroll
    for(int j=0;j<4;++j)
        #pragma unroll
        for(int p=0;p<2;++p) weight[j][p]=proj[j*512+p*256+t];
    F2 h1={},h2={},h3={};
    const int start=max(0,first-3);
    F2 next0=src[start*512+t], next1=src[start*512+256+t];
    #pragma unroll 1
    for(int i=start;i<end;++i) {
        int base=i*512+t, z=i*256+t;
        F2 a=next0,b=next1;
        if(i+1<end) {
            next0=src[base+512];
            next1=src[base+768];
        }
        F2 u,v;
        if(write) {
            F2 d=widen(delta[z]);
            const float p=prev[i], q=1.f-p;
            u=p*a+q*b+prev[2*rows+i]*d;
            v=q*a+p*b+prev[3*rows+i]*d;
        } else {
            F2 diff=change[z]-(.6f*a+.4f*b);
            u=a+diff;
            v=b+diff;
        }
        const float sq=reduce(dot2(u,u)+dot2(v,v),buf0);
        const float f=rsqrtf(sq/1024.f+1.e-5f);
        float logits[4]={};
        #pragma unroll
        for(int p=0;p<2;++p) {
            F2 x=p?v:u;
            #pragma unroll
            for(int j=0;j<2;++j) {
                float val=rnd(x[j]*f);
                #pragma unroll
                for(int k=0;k<4;++k) logits[k]+=val*fp(weight[k][p][j]);
            }
        }
        all_sums(logits,buf1);
        const float mix=sigmoid(rnd(logits[1]));
        const F2 h=mix*u+(1.f-mix)*v;
        float denom=reduce(dot2(h,h),buf2);
        float g=rsqrtf(denom/512.f+1.e-5f);
        F2 h0=(h*g)*norm;
        if(i>=first) {
            mid[base]=u;
            mid[base+256]=v;
            if(!t) {
                inv[i]=f; inv[rows+i]=g;
                ctrl[i]=sigmoid(rnd(logits[0])+3.f);
                ctrl[rows+i]=mix;
                ctrl[2*rows+i]=2.f*sigmoid(rnd(logits[2])+.2f);
                ctrl[3*rows+i]=2.f*sigmoid(rnd(logits[3])-.2f);
            }
            I64 r=rel[i];
            F2 res=h0*w0;
            if(r>=1) res+=h1*w1;
            if(r>=2) res+=h2*w2;
            if(r>=3) res+=h3*w3;
            out[z]=res;
        }
        h3=h2; h2=h1; h1=h0;
    }
}

// Read the next three incoming gradients. Each source row contributes
// to the four tap gradients in its own strip, including across strip edges.
// The correction derivatives have independent differentiable graph edges.
KERNEL __launch_bounds__(256) void hc_canon_grad(F2* dx, F2* dw, F2* parts, float* dprev, B2* dd,
        F2* dchange, F2* dbefore, const F2* grad, const float* dc, const F2* hand, const F2* src,
        const B2* proj, const float* ctrl, const float* inv, const float* prev, const B2* delta,
        const F2* gain, const F2* taps, const I64* rel, int rows, int strip, int write) {
    __shared__ float buf0[8], buf1[2][8], buf2[8], buf3[6][8];
    const int t=threadIdx.x, first=blockIdx.x*strip, end=min(rows,first+strip);
    const F2 w0=taps[t], w1=taps[256+t], w2=taps[512+t], w3=taps[768+t], norm=gain[t];
    B2 weight[4][2];
    F2 acc[4][2]={};
    #pragma unroll
    for(int j=0;j<4;++j)
        #pragma unroll
        for(int p=0;p<2;++p) weight[j][p]=proj[j*512+p*256+t];
    F2 dt0={}, dt1={}, dt2={}, dt3={}, dn={};
    F2 g0=grad[first*256+t],g1=first+1<rows?grad[(first+1)*256+t]:F2{};
    F2 g2=first+2<rows?grad[(first+2)*256+t]:F2{};
    I64 r1=first+1<rows?rel[first+1]:0, r2=first+2<rows?rel[first+2]:0;
    #pragma unroll 1
    for(int i=first;i<end;++i) {
        int base=i*512+t, z=i*256+t;
        F2 a=src[base],b=src[base+256],u=a,v=b,d={};
        const float mix=ctrl[rows+i], f=inv[i], g=inv[rows+i];
        float p=0.f,q=0.f,w=0.f,y=0.f;
        if(write) {
            p=prev[i]; q=1.f-p; w=prev[2*rows+i]; y=prev[3*rows+i];
            d=widen(delta[z]);
            u=p*a+q*b+w*d;
            v=q*a+p*b+y*d;
        }
        F2 h=mix*u+(1.f-mix)*v, hn=h*g;
        F2 g3=i+3<rows?grad[z+768]:F2{};
        I64 r3=i+3<rows?rel[i+3]:0;
        F2 input=hn*norm, grad_norm={};
        if(r3>=3) {grad_norm+=g3*w3; dt3+=g3*input;}
        if(r2>=2) {grad_norm+=g2*w2; dt2+=g2*input;}
        if(r1>=1) {grad_norm+=g1*w1; dt1+=g1*input;}
        grad_norm+=g0*w0;
        dt0+=g0*input;
        dn+=grad_norm*hn;
        g0=g1; g1=g2; g2=g3; r1=r2; r2=r3;
        F2 gu=grad_norm*norm;
        float gh=reduce(dot2(gu,hn),buf0)/512.f;
        F2 dr=g*(gu-hn*gh);
        float dm[2]={dot2(dr,u),dot2(dr,v)};
        all_sums(dm,buf1);
        float dl[4];
        #pragma unroll
        for(int k=0;k<4;++k) {
            float prob=ctrl[k*rows+i]*(k<2?1.f:.5f);
            float dv=k==1?dm[0]-dm[1]:dc[k*rows+i]*(k<2?1.f:2.f);
            dl[k]=rnd(dv*(1.f-prob)*prob);
        }
        F2 gz[2]={};
        float dot=0.f;
        #pragma unroll
        for(int l=0;l<2;++l) {
            F2 h0=l?v:u;
            #pragma unroll
            for(int j=0;j<2;++j) {
                const float nh=rnd(h0[j]*f);
                #pragma unroll
                for(int k=0;k<4;++k) {
                    acc[k][l][j]+=dl[k]*nh;
                    gz[l][j]+=dl[k]*fp(weight[k][l][j]);
                }
                gz[l][j]=rnd(gz[l][j]);
                dot+=gz[l][j]*h0[j];
            }
        }
        float s=reduce(dot,buf2)*f*f/1024.f;
        F2 left=hand[base]+(mix*dr+f*(gz[0]-u*s));
        F2 right=hand[base+256]+((1.f-mix)*dr+f*(gz[1]-v*s));
        if(write) {
            dx[base]=p*left+q*right;
            dx[base+256]=q*left+p*right;
            B2 dz;
            #pragma unroll
            for(int j=0;j<2;++j) dz[j]=bf(rnd(left[j]*w)+rnd(right[j]*y));
            dd[z]=dz;
            float values[6]={dot2(left,a),dot2(right,b),dot2(left,b),dot2(right,a),
                             dot2(left,d),dot2(right,d)};
            all_sums(values,buf3);
            if(!t) {
                dprev[i]=(values[0]+values[1])-(values[2]+values[3]);
                dprev[i+rows]=0.f;
                dprev[i+2*rows]=values[4];
                dprev[i+3*rows]=values[5];
            }
        } else {
            dx[base]=left; dx[base+256]=right;
            dchange[z]=left+right;
            dbefore[z]=-(left+right);
        }
    }
    #pragma unroll
    for(int k=0;k<4;++k)
        #pragma unroll
        for(int j=0;j<2;++j) dw[blockIdx.x*2048+k*512+j*256+t]=acc[k][j];
    int row=blockIdx.x*1280+t;
    parts[row]=dn; parts[row+256]=dt0; parts[row+512]=dt1;
    parts[row+768]=dt2; parts[row+1024]=dt3;
}

// SharedSemBank. Each wave selects eight marginal candidates, then eight
// additive pairs, then four after the Latin-XOR bonus. Bias affects only
// the discrete choice. The differentiable four scores are bias-free.
struct Best { float value; int index; };
DEVICE float warp_max(float x) {
    return butterfly<16,true>(x);
}
template<int K> DEVICE Best top(float low,float high) {
    const int lane=threadIdx.x%32;
    float x=low, y=high, score=-INFINITY, last=INFINITY;
    int id=-1;
    bool tied=false;
    #pragma unroll 1
    for(int i=0;i<K;++i) {
        float m=warp_max(fmaxf(x,y));
        unsigned left=__ballot(x==m),right=__ballot(y==m);
        int winner=left ? __ffs(left)-1 : 31+__ffs(right);
        if(lane==i) { score=m; id=winner; }
        if(lane==winner) x=-INFINITY;
        if(lane+32==winner) y=-INFINITY;
        tied|=m==last;
        last=m;
    }
    // The target wheel orders small top-k slices first by value and
    // input index, then runs a padded 32-lane bitonic sort. The second
    // sort is observable only for equal scores.
    if(tied) {
        #pragma unroll
        for(int size=2;size<=32;size*=2) {
            #pragma unroll
            for(int gap=size/2;gap;gap>>=1) {
                int other=__shfl_xor(id,gap,32);
                float v=__shfl_xor(score,gap,32);
                bool second_half=(lane&gap)!=0;
                bool earlier=second_half ? ((v>score && other>=0)||id<0)
                                         : ((score>v && id>=0)||other<0);
                bool swap=earlier==((lane&size)!=0);
                if(swap) {score=v;id=other;}
            }
        }
    }
    return {score,id};
}

KERNEL __launch_bounds__(128) void semantic_select(I64* ids, float* raw, const float* left,
        const float* right, const float* term, const float* b1, const float* b2, int n) {
    const int lane=threadIdx.x%32, i=blockIdx.x*4+threadIdx.x/32, h=blockIdx.y;
    if(i>=n) return;
    const int row=h*n+i;
    left+=row*64; right+=row*64; term+=row*64;
    b1+=h*64; b2+=h*64;
    Best a=top<8>(left[lane]+b1[lane],left[lane+32]+b1[lane+32]);
    Best b=top<8>(right[lane]+b2[lane],right[lane+32]+b2[lane+32]);
    float l0=__shfl(a.value,lane/8,32),l1=__shfl(a.value,4+lane/8,32);
    float r=__shfl(b.value,lane%8,32);
    Best pair=top<8>(l0+r,l1+r);
    int pi=__shfl(a.index,(pair.index&63)/8,32);
    int pj=__shfl(b.index,pair.index&7,32);
    // Clamp only the sentinel lanes. A valid input row has eight finite
    // winners. The explicit masks also keep nonfinite inputs memory-safe.
    pi&=63; pj&=63;
    float bonus=.5f*term[pi^pj];
    float logits=left[pi]+right[pj]+bonus;
    Best chosen=top<4>(lane<8?pair.value+bonus:-INFINITY,-INFINITY);
    int addr=__shfl(pi*64+pj,chosen.index&7,32);
    float v=__shfl(logits,chosen.index&7,32);
    if(lane<4) {
        ids[row*4+lane]=addr;
        raw[row*4+lane]=v;
    }
}

KERNEL __launch_bounds__(256) void semantic_grad(float* dl,float* dr,float* dt,
        const I64* ids, const F4* grad, int rows) {
    int t=threadIdx.x, row=blockIdx.x*4+t/64, c=t%64;
    if(row>=rows) return;
    F4 g=grad[row];
    float l=0.f,r=0.f,v=0.f;
    #pragma unroll
    for(int j=0;j<4;++j) {
        const int addr=ids[4*row+j], a=addr/64,b=addr%64;
        l+=a==c?g[j]:0.f;
        r+=b==c?g[j]:0.f;
        v+=(a^b)==c?.5f*g[j]:0.f;
    }
    dl[row*64+c]=l;
    dr[row*64+c]=r;
    dt[row*64+c]=v;
}

// Avoid the expanded [B,T,4,4,64] forward read and its product. Prob and
// index are head-major, read and dRead are token-major. The value adjoint
// below is reduced by the same sorted PyTorch embedding operator as eager.
KERNEL __launch_bounds__(256) void sem_read(F2* out,const F2* table,const I64* ids,
        const F4* prob,int n) {
    int row=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if(row>=4*n) return;
    int h=row/n,i=row%n;
    F4 p=prob[row];
    F2 acc={};
    #pragma unroll
    for(int k=0;k<4;++k) {
        int idx=h*4096+(int(ids[row*4+k])&4095);
        acc+=table[idx*32+lane]*p[k];
    }
    out[(i*4+h)*32+lane]=acc;
}
KERNEL __launch_bounds__(256) void sem_read_grad(F2* values,F4* dp,const F2* dy,
        const F2* table,const I64* ids,const F4* prob,int n) {
    int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    if(row>=4*n) return;
    int h=row/n,i=row%n;
    F4 p=prob[row],g;
    F2 d=dy[(i*4+h)*32+lane];
    #pragma unroll
    for(int k=0;k<4;++k) {
        int idx=h*4096+(int(ids[row*4+k])&4095);
        g[k]=rowsum<32>(dot2(d,table[idx*32+lane]));
        values[((i*4+h)*4+k)*32+lane]=d*p[k];
    }
    if(!lane) dp[row]=g;
}

// Accumulate the running adjoint of the depth bank in the same pass that
// computes this layer's contribution. Incoming gradients are read-only.
// The eight-row strip and the order of the four reductions match Pass 2.
template<int K> DEVICE void depth_backward(float* dx, float* dbank, float* dquery, float* did,
        const float* grad, const float* bank_grad, const float* x, const float* bank,
        const float* query, const float* prob, const float* inv, int rows, int incoming) {
    __shared__ float buf[K+1][8];
    const int t=threadIdx.x, first=blockIdx.x*8, end=min(first+8,rows);
    float sum[2]={}, identity=0.f;
    float q[2]={query[t],query[t+256]};
    #pragma unroll 1
    for(int r=first;r<end;++r) {
        const int base=512*r+t;
        const float* p=prob+(K+1)*r;
        const float scale=inv[r];
        float g[2],h[2],a[2][K],dw[K+1]={};
        #pragma unroll
        for(int j=0;j<2;++j) {
            g[j]=grad[base+256*j];
            h[j]=x[base+256*j];
            dw[0]+=g[j]*h[j];
            #pragma unroll
            for(int k=0;k<K;++k) {
                a[j][k]=bank[(r*K+k)*512+t+256*j];
                dw[k+1]+=g[j]*a[j][k];
            }
        }
        all_sums(dw,buf);
        float de=0.f;
        #pragma unroll
        for(int k=0;k<K;++k) de+=p[k+1]*dw[k+1];
        const float dr=de/(512.f*scale);
        const float dot=p[0]*dw[0]+scale*de;
        identity+=p[0]*(dw[0]-dot);
        float coeff[K];
        #pragma unroll
        for(int k=0;k<K;++k) coeff[k]=p[k+1]*(scale*dw[k+1]-dot);
        #pragma unroll
        for(int j=0;j<2;++j) {
            dx[base+256*j]=g[j]*p[0]+dr*h[j];
            float val=0.f;
            #pragma unroll
            for(int k=0;k<K;++k) {
                const int idx=(r*K+k)*512+t+256*j;
                float z=scale*g[j]*p[k+1]+coeff[k]*q[j];
                dbank[idx]=incoming?bank_grad[idx]+z:z;
                val+=coeff[k]*a[j][k];
            }
            sum[j]+=val;
        }
        // Every reader of buf must finish before the next row reuses it.
        __syncthreads();
    }
    dquery[blockIdx.x*512+t]=sum[0];
    dquery[blockIdx.x*512+256+t]=sum[1];
    if(!t) did[blockIdx.x]=identity;
}
KERNEL __launch_bounds__(256) void bank_adjoint(float* dx, float* dbank, float* dquery, float* did,
        const float* grad, const float* bank_grad, const float* x, const float* bank,
        const float* query, const float* prob, const float* inv, int n, int k, int add) {
    if(k==1) depth_backward<1>(dx,dbank,dquery,did,grad,bank_grad,x,bank,query,prob,inv,n,add);
    if(k==2) depth_backward<2>(dx,dbank,dquery,did,grad,bank_grad,x,bank,query,prob,inv,n,add);
    if(k==3) depth_backward<3>(dx,dbank,dquery,did,grad,bank_grad,x,bank,query,prob,inv,n,add);
    if(k==4) depth_backward<4>(dx,dbank,dquery,did,grad,bank_grad,x,bank,query,prob,inv,n,add);
}

// A thread owns a row of 12 FP32 router logits. Never inject the detached
// load bias into the differentiable two-class softmax.
KERNEL __launch_bounds__(256) void router_choices(I64* ids, float* margin,
        const F4* logits, const F4* bias, int rows) {
    int r=blockIdx.x*256+threadIdx.x;
    if(r>=rows) return;
    float hi=-INFINITY, next=-INFINITY, third=-INFINITY;
    int a=0,b=1;
    #pragma unroll
    for(int i=0;i<3;++i) {
        F4 z=logits[3*r+i]+bias[i];
        #pragma unroll
        for(int j=0;j<4;++j) {
            int k=4*i+j;
            float v=z[j];
            if(v>hi) {third=next;next=hi;hi=v;b=a;a=k;}
            else if(v>next) {third=next;next=v;b=k;}
            else third=fmaxf(third,v);
        }
    }
    ids[2*r]=a;
    ids[2*r+1]=b;
    margin[r]=next-third;
}
