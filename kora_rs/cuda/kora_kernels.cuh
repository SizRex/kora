#pragma once
#include "kora_abi.h"
#include <cmath>
#include <cfloat>
#include <cstddef>
#include <cstring>

// Every loop over a CTA uses blockDim.x. The test target substitutes one
// logical worker, including for reductions, without calling the CUDA runtime.
#ifdef KORA_CPU_AUDIT
#define DEVICE inline
#define GLOBAL static
#define SHARED
#define SYNC() ((void)0)
struct KrIndex { int x; };
static thread_local KrIndex blockIdx{0};
static constexpr KrIndex threadIdx{0},blockDim{1};
#else
#define DEVICE __device__ __forceinline__
#define GLOBAL __global__
#define SHARED __shared__
#define SYNC() __syncthreads()
#endif

constexpr int THREADS=128, MAX_T=4096, MAX_SIDE=256;
constexpr int SPEC=1, GRAPH=2, BAYES=4;
constexpr int MISSING=32768;

struct Shape {
    int v,d,l,h,k,f,t,head,width,batch,cap,depth,stride,sh,n,key,value,mem,bi,tri,flags;
};
struct Row { int lane,pos,start,id,prev,active; };
struct State {
    int pos,start,next,done,offered,accepted,calls,commit,fence;
    float evidence[4];
};
struct Work {
    Shape s;
    Row* rows;
    State* state;
    KrRequest* req;
    int *ids,*cuts,*schedule,*finished;
    uint8_t *stops,*fences;
    float *rope,*last,*last_raw,*cache,*copy;
    float *x,*z,*q,*kv,*a,*v0,*up,*tmp,*anchors,*mem,*sem,*read,*read_norm;
    float *hidden,*draft,*fuse,*lm,*base,*ptr_q,*ptr_k,*ptr_v,*raw,*score,*gate;
};

DEVICE int tid() {return int(threadIdx.x);}
DEVICE int bid() {return int(blockIdx.x);}
DEVICE int step() {return int(blockDim.x);}
DEVICE float sigmoid_k(float x) {return 1.f/(1.f+expf(-x));}
DEVICE float clip_k(float x,float low,float high) {return fminf(high,fmaxf(low,x));}
DEVICE size_t kv_index(const Shape& s,int layer,int lane,int pos) {
    return (((size_t)layer*s.batch+lane)*s.t+pos)*(2*s.width);
}
DEVICE float reduce_sum(float part) {
#ifdef KORA_CPU_AUDIT
    return part;
#else
    __shared__ float sums[THREADS];
    sums[tid()]=part;
    SYNC();
    for (int n=step()/2;n;n>>=1) {
        if (tid()<n) sums[tid()]+=sums[tid()+n];
        SYNC();
    }
    const float result=sums[0]; SYNC(); return result;
#endif
}
DEVICE float reduce_max(float part) {
#ifdef KORA_CPU_AUDIT
    return part;
#else
    __shared__ float peaks[THREADS];
    peaks[tid()]=part;
    SYNC();
    for (int n=step()/2;n;n>>=1) {
        if (tid()<n) peaks[tid()]=fmaxf(peaks[tid()],peaks[tid()+n]);
        SYNC();
    }
    const float result=peaks[0]; SYNC(); return result;
#endif
}
DEVICE int max_index(const float* a,int n) {
    float peak=-FLT_MAX;
    for (int i=tid();i<n;i+=step()) peak=fmaxf(peak,a[i]);
    peak=reduce_max(peak);
    int idx=n;
    for (int i=tid();i<n;i+=step()) if (a[i]==peak) {idx=i;break;}
    const int first=int(-reduce_max(-float(idx)));
    return first<n?first:0;
}
DEVICE float rms_inv(const float* x,int n) {
    float q=0.f;
    for (int j=tid();j<n;j+=step()) q+=x[j]*x[j];
    return 1.f/sqrtf(reduce_sum(q)/n+1e-5f);
}
DEVICE float dot_k(const float* x,const float* y,int n) {
    float sum=0.f;
    for (int j=tid();j<n;j+=step()) sum+=x[j]*y[j];
    return reduce_sum(sum);
}
// Masked locations are excluded from [start,end); an empty pointer is zero.
DEVICE float softmax_k(float* x,int start,int end) {
    if (start>=end) return 0.f;
    float peak=-FLT_MAX;
    for (int j=start+tid();j<end;j+=step()) peak=fmaxf(peak,x[j]);
    peak=reduce_max(peak);
    float sum=0.f;
    for (int j=start+tid();j<end;j+=step()) {x[j]=expf(x[j]-peak);sum+=x[j];}
    float inv=1.f/reduce_sum(sum);
    for (int j=start+tid();j<end;j+=step()) x[j]*=inv;
    SYNC();
    return peak;
}
GLOBAL void init_rope(Shape s,float theta,float* dst) {
    const int p=bid(),half=s.head/2;
    for (int j=tid();j<half;j+=step()) {
        float a=float(p)*powf(theta,-float(2*j)/s.head);
        dst[p*s.head+j]=cosf(a);dst[p*s.head+j+half]=sinf(a);
    }
}
GLOBAL void init_lanes(Work w) {
    const int b=bid(),off=b*w.s.t;
    if (tid()==0) {
        int start=0;
        for (int j=0;j<w.req[b].len;++j) {
            if (w.ids[off+j]==0) start=j;
            w.cuts[off+j]=start;
        }
        w.state[b]=State{};
        if (!b) *w.finished=0;
    }
    for (int i=tid();i<w.s.d;i+=step()) w.last[b*w.s.d+i]=0.f;
    for (int i=tid();i<w.s.t;i+=step()) w.last_raw[off+i]=0.f;
}
GLOBAL void prefill_rows(Work w,int off) {
    const int r=bid(),loc=w.schedule[off+r],b=loc/w.s.t,p=loc%w.s.t;
    w.rows[r]=Row{b,p,w.cuts[loc],w.ids[loc],p && r?r-1:-1,1};
}
GLOBAL void current_rows(Work w) {
    const int b=bid();
    const State st=w.state[b];
    if (st.done) {w.rows[b]=Row{b,0,0,0,-1,0};return;}
    const int loc=b*w.s.t+st.pos;
    const int start=st.next==0?st.pos:st.start;
    w.ids[loc]=st.next; w.cuts[loc]=start;
    w.rows[b]=Row{b,st.pos,start,st.next,-1,1};
}
GLOBAL void trial_rows(Work w) {
    const int b=bid(),r=w.s.batch+b;
    const Row cur=w.rows[b];
    if (!cur.active || cur.pos+1>=w.req[b].len+w.req[b].max_tokens || w.stops[b*w.s.v+cur.id]) {
        if (!tid()) w.rows[r]=Row{b,0,0,0,-1,0};
        return;
    }
    int id=max_index(w.lm+b*w.s.v,w.s.v);
    if (!tid()) {
        int loc=b*w.s.t+cur.pos+1;
        int start=id==0?cur.pos+1:cur.start;
        w.ids[loc]=id; w.cuts[loc]=start;
        w.rows[r]=Row{b,cur.pos+1,start,id,b,1};
    }
}
GLOBAL void lookup(Work w,const float* emb) {
    int r=bid(),d=w.s.d;
    for (int j=tid();j<d;j+=step()) w.x[r*d+j]=emb[w.rows[r].id*d+j];
}
GLOBAL void rmsnorm(const float* x,const float* weight,float* y,int d) {
    int off=bid()*d;
    float inv=rms_inv(x+off,d);
    for (int j=tid();j<d;j+=step()) y[off+j]=(x[off+j]*inv)*(weight?weight[j]:1.f);
}
GLOBAL void residual(float* x,const float* branch,int d) {
    int off=bid()*d;
    for (int j=tid();j<d;j+=step()) x[off+j]+=branch[off+j];
}
GLOBAL void swiglu(Work w) {
    const int f=w.s.f,off=bid()*2*f;
    for (int j=tid();j<f;j+=step()) {
        float g=w.up[off+j];
        w.tmp[bid()*f+j]=g*sigmoid_k(g)*w.up[off+f+j];
    }
}
GLOBAL void depth_route(Work w,const float* query,const float* identity,int count) {
    int d=w.s.d,r=bid(),stride=w.s.cap*d;
    float* x=w.x+r*d;
    SHARED float sc[65];
    if (!tid()) sc[0]=*identity+logf(float(count));
    for (int a=0;a<count;++a) {
        float dot=dot_k(w.anchors+a*stride+r*d,query,d);
        if (!tid()) sc[a+1]=dot;
    }
    SYNC();
    softmax_k(sc,0,count+1);
    float scale=1.f/rms_inv(x,d);
    for (int j=tid();j<d;j+=step()) {
        float v=0.f;
        for (int a=0;a<count;++a) v+=sc[a+1]*w.anchors[a*stride+r*d+j];
        x[j]=x[j]*sc[0]+scale*v;
    }
}
DEVICE int hash_k(int x,int y,int z,int mod,uint64_t salt) {
    uint64_t h=uint64_t(x)^salt;
    h=(h*1000003u+y+9176u)%2147483647u;
    if (z>=0) h=(h*1000003u+z+18352u)%2147483647u;
    h=((h^(h>>16))*2246822519ull)%2147483647u;
    return int((h^(h>>13))%uint64_t(mod));
}
GLOBAL void static_lookup(Work w,const float* bi,const float* tri) {
    const Row a=w.rows[bid()];
    const int pos=a.lane*w.s.t+a.pos,m=w.s.mem;
    const int prev=(!a.id || a.pos==0)?MISSING:w.ids[pos-1];
    const int prev2=(!prev || prev==MISSING || a.pos<2)?MISSING:w.ids[pos-2];
    int p=hash_k(prev,a.id,-1,w.s.bi,7639);
    int q=hash_k(prev2,prev,a.id,w.s.tri,9157);
    for (int j=tid();j<m;j+=step()) {
        w.mem[bid()*2*m+j]=bi[size_t(p)*m+j];
        w.mem[bid()*2*m+m+j]=tri[size_t(q)*m+j];
    }
}
GLOBAL void static_engram(Work w,const float* gate,const float* bias) {
    const int r=bid(),d=w.s.d,m=w.s.mem*2;
    float* x=w.x+r*d;
    float g=dot_k(x,gate,d);
    g+=dot_k(w.mem+r*m,gate+d,m);
    const float a=sigmoid_k(g+*bias);
    for (int j=tid();j<d;j+=step()) x[j]+=a*w.a[r*d+j];
}

// Query and key normalization, split-half RoPE, V0 interpolation, and KV store.
// Each head owns both halves of each rotated pair. The store kernel finishes
// before any attention block can see a token in the current tile.
GLOBAL void rope(Work w,int layer,const float* qn,const float* kn,const float* mix,int only_kv) {
    const Shape s=w.s;
    int heads=only_kv?s.k:s.h+s.k;
    int r=bid()/heads,a=bid()%heads;
    const Row row=w.rows[r];
    if (!row.active) return;
    bool key=only_kv || a>=s.h;
    int jhead=only_kv?a:(key?a-s.h:a);
    int n=s.head,half=n/2;
    const float* phase=w.rope+(row.pos-row.start)*n;
    float* raw=key?w.kv+r*2*s.width+jhead*n:w.q+r*s.d+jhead*n;
    const float* norm=key?kn:qn;
    float* dst=key?w.cache+kv_index(s,layer,row.lane,row.pos)+jhead*n:raw;
    float inv=rms_inv(raw,n);
    for (int j=tid();j<half;j+=step()) {
        float lo=raw[j]*inv*norm[j],hi=raw[half+j]*inv*norm[half+j];
        dst[j]=lo*phase[j]-hi*phase[j+half];
        dst[j+half]=hi*phase[j]+lo*phase[j+half];
    }
    if (key) {
        float a0=mix?sigmoid_k(mix[jhead]):0.f;
        for (int j=tid();j<n;j+=step()) {
            float v=raw[s.width+j];
            int idx=r*s.width+jhead*n+j;
            if (layer==0 && s.depth) w.v0[idx]=v;
            if (mix) {
                float v0=w.v0[idx];
                v=a0<.5f?fmaf(v0-v,a0,v):fmaf(v0-v,a0-1.f,v0);
            }
            dst[s.width+j]=v;
        }
    }
}
GLOBAL void gqa_decode_attn(Work w,int layer) {
    const Shape s=w.s;
    const int r=bid()/s.h,h=bid()%s.h,off=h/(s.h/s.k)*s.head;
    const Row row=w.rows[r];
    float* out=w.a+r*s.d+h*s.head;
    if (!row.active) {
        for (int j=tid();j<s.head;j+=step()) out[j]=0.f;
        return;
    }
    const float* q=w.q+r*s.d+h*s.head;
    const float* kv=w.cache+kv_index(s,layer,row.lane,row.start)+off;
    int count=row.pos-row.start+1;
    SHARED float sc[MAX_T];
    for (int t=tid();t<count;t+=step()) {
        float v=0.f;
        for (int j=0;j<s.head;++j) v+=q[j]*kv[t*2*s.width+j];
        sc[t]=v/sqrtf(float(s.head));
    }
    SYNC();
    softmax_k(sc,0,count);
    for (int j=tid();j<s.head;j+=step()) {
        float a=0.f;
        for (int t=0;t<count;++t) a+=sc[t]*kv[t*2*s.width+s.width+j];
        out[j]=a;
    }
}

DEVICE void insert4(float* vals,int* ids,float v,int id) {
    if (v<=vals[3]) return;
    int j=3;
    while (j>0 && v>vals[j-1]) {vals[j]=vals[j-1];ids[j]=ids[j-1];--j;}
    vals[j]=v;ids[j]=id;
}
GLOBAL void shared_sem_bank(Work w,const float* k1,const float* k2,const float* b1,
                            const float* b2,const float* log_tau,const float* values) {
    const Shape s=w.s;
    int r=bid()/s.sh,h=bid()%s.sh;
    int n=s.n,k=s.key,v=s.value;
    const float* q=w.sem+(r*s.sh+h)*2*k;
    SHARED float left[MAX_SIDE],right[MAX_SIDE],weight[4];
    SHARED int slot[4];
    float sum1=0.f,sum2=0.f;
    for (int j=tid();j<k;j+=step()) {sum1+=q[j]*q[j];sum2+=q[k+j]*q[k+j];}
    float norm1=fmaxf(sqrtf(reduce_sum(sum1)),1e-8f);
    float norm2=fmaxf(sqrtf(reduce_sum(sum2)),1e-8f);
    float tau=expf(clip_k(log_tau[h],logf(2.f),logf(32.f)));
    for (int i=tid();i<n;i+=step()) {
        float a=0.f,b=0.f;
        for (int j=0;j<k;++j) {
            a+=(q[j]/norm1)*k1[(h*n+i)*k+j];
            b+=(q[k+j]/norm2)*k2[(h*n+i)*k+j];
        }
        left[i]=a*tau;right[i]=b*tau;
    }
    SYNC();
    // Always use the canonical 4x4 cross product. Bias affects addresses
    // but is excluded from softmax credit, as in Semantic.select.
    if (!tid()) {
        float a[4],b[4],ab[4];
        int ai[4],bi[4];
        for (int j=0;j<4;++j) {a[j]=b[j]=ab[j]=-FLT_MAX;ai[j]=bi[j]=slot[j]=0;}
        for (int j=0;j<n;++j) {
            insert4(a,ai,left[j]+b1[h*n+j],j);
            insert4(b,bi,right[j]+b2[h*n+j],j);
        }
        for (int i=0;i<4;++i) for (int j=0;j<4;++j) insert4(ab,slot,a[i]+b[j],ai[i]*n+bi[j]);
        for (int i=0;i<4;++i) weight[i]=left[slot[i]/n]+right[slot[i]%n];
    }
    SYNC();
    softmax_k(weight,0,4);
    for (int j=tid();j<v;j+=step()) {
        float y=0.f;
        for (int a=0;a<4;++a) y+=values[(size_t(h)*n*n+slot[a])*v+j]*weight[a];
        w.read[(r*s.sh+h)*v+j]=y;
    }
}
GLOBAL void semantic_add(Work w,const float* gate,const float* bias) {
    const int d=w.s.d,r=bid(),v=w.s.sh*w.s.value;
    float v1=dot_k(w.z+r*d,gate,d);
    float v2=dot_k(w.read_norm+r*v,gate+d,v);
    float g=sigmoid_k(v1+v2+*bias);
    for (int j=tid();j<d;j+=step()) w.x[r*d+j]+=g*w.a[r*d+j];
}

// MTP consumes a confirmed previous hidden row. A BOS always zeros this
// channel. r.prev refers to a main row in this tile or to the committed tail.
GLOBAL void mtp_draft(Work w,const float* hn,const float* en,const float* emb) {
    int r=bid(),d=w.s.d;
    Row row=w.rows[r];
    const float* h=row.prev<0?w.last+row.lane*d:w.hidden+row.prev*d;
    const float* e=emb+row.id*d;
    float hi=rms_inv(h,d),ei=rms_inv(e,d);
    for (int j=tid();j<d;j+=step()) {
        w.fuse[2*r*d+j]=row.id==0?0.f:h[j]*hi*hn[j];
        w.fuse[2*r*d+d+j]=e[j]*ei*en[j];
    }
}
GLOBAL void copy_store(Work w,const float* qn,const float* kn) {
    int r=bid();
    const Row row=w.rows[r];
    if (!row.active) return;
    float* dest=w.copy+(size_t(row.lane)*w.s.t+row.pos)*128;
    float* q=w.ptr_q+r*64;
    const float* k=w.ptr_k+r*64;
    float qi=rms_inv(q,64),ki=rms_inv(k,64);
    for (int j=tid();j<64;j+=step()) {
        q[j]=q[j]*qi*qn[j];
        dest[j]=k[j]*ki*kn[j];
        dest[64+j]=w.ptr_v[r*64+j];
    }
}
DEVICE int first_source(Row row) {
    // At pos 0 a previous symbol is missing. Otherwise the only excluded
    // source in the current document is its leading BOS.
    return row.start+1;
}
GLOBAL void copy_raw(Work w,const float* log_scale,const float* beta1,const float* beta2) {
    const int r=bid(),t=w.s.t;
    const Row row=w.rows[r];
    if (!row.active) return;
    const int* ids=w.ids+row.lane*t;
    const float* keys=w.copy+size_t(row.lane)*t*128;
    float* raw=w.raw+r*t;
    const int start=first_source(row);
    float scale=expf(clip_k(*log_scale,logf(.125f),logf(4.f)))/8.f;
    for (int j=tid();j<=row.pos;j+=step()) {
        if (j<start) {raw[j]=0.f; continue;}
        float a=0.f;
        for (int k=0;k<64;++k) a+=w.ptr_q[64*r+k]*keys[(j-1)*128+k];
        const bool same=ids[j-1]!=0 && ids[j-1]==row.id;
        const bool two=same && j>=2 && ids[j-2]==ids[row.pos-1];
        float score=a*scale+(same?*beta1:0.f)+(two?*beta2:0.f);
        raw[j]=score;w.score[r*t+j]=score;
    }
    SYNC();
    softmax_k(raw,start,row.pos+1);
}
GLOBAL void copydoc_pointer(Work w,const float* credit,const float* trust,
                            const float* gate,const float* bias) {
    const int r=bid(),t=w.s.t,d=w.s.d;
    const Row row=w.rows[r];
    int first=first_source(row);
    if (!row.active || row.pos<first) {
        if (!tid()) w.gate[r]=0.f;
        return;
    }
    const int* ids=w.ids+row.lane*t;
    const float* prev=row.prev<0?w.last_raw+row.lane*t:w.raw+row.prev*t;
    const float* vals=w.copy+size_t(row.lane)*t*128;
    float* scores=w.score+r*t;
    float hits=0.f,matched=0.f;
    const float prev_count=float(row.pos-first);
    if (credit) {
        for (int j=first+tid();j<=row.pos;j+=step()) {
            if (j>=2 && ids[j-1]!=0 && ids[j-1]==row.id) {
                float ratio=prev_count*prev[j-1];
                scores[j]+=*credit*fminf(3.f,log1pf(ratio)-logf(2.f));
                matched+=ratio;hits+=1.f;
            }
        }
    }
    matched=reduce_sum(matched);
    hits=reduce_sum(hits);
    float lift=clip_k(log1pf(matched)-log1pf(hits),-3.f,3.f);
    float peak=softmax_k(scores,first,row.pos+1);
    float ctx=0.f;
    for (int j=tid();j<64;j+=step()) {
        float read=0.f;
        for (int i=first;i<=row.pos;++i) read+=scores[i]*vals[i*128+64+j];
        ctx+=read*gate[d+j];
    }
    ctx=reduce_sum(ctx);
    float proj=dot_k(w.hidden+r*d,gate,d);
    if (!tid()) w.gate[r]=proj+ctx+gate[d+64]*peak+*bias+(trust?*trust*lift:0.f);
}
GLOBAL void confidence_guard(Work w,const float* confidence,int use_pointer) {
    const int r=bid();
    const Row row=w.rows[r];
    if (!row.active) return;
    float* lm=w.lm+r*w.s.v;
    if (!use_pointer) {
        if (!tid()) w.gate[r]=0.f;
        return;
    }
    softmax_k(lm,0,w.s.v);
    float peak=0.f;
    for (int j=tid();j<w.s.v;j+=step()) peak=fmaxf(peak,lm[j]);
    peak=reduce_max(peak);
    if (!tid()) {
        float g=w.gate[r];
        if (confidence) g+=*confidence*((clip_k(logf(fmaxf(peak,1e-30f)),-12.f,0.f)+3.f)/3.f);
        w.gate[r]=row.pos>=first_source(row)?sigmoid_k(g):0.f;
    }
}

DEVICE int gate_class(float g) { return int(g>=.05f)+int(g>=.15f)+int(g>=.35f); }
DEVICE float bayes_weight(const State& st,float g) {
    double z=0.;
    for (int i=0;i<4;++i) {
        double x=double(st.evidence[i]);
        z+=fmin(x,0.)-log1p(exp(-fabs(x)))+0.69314718055994530942;
    }
    double rho=1./(1.+exp(-z));
    return float(rho+(1.-rho)/(1.+exp(-double(st.evidence[gate_class(g)]))));
}
DEVICE float echo_weight(Work w,Row row,State& st) {
    int b=row.lane,limit=w.req[b].echo_limit,len=w.req[b].len;
    if (limit<=0) return 1.f;
    st.fence=(st.fence&8)^w.fences[row.id*5+(st.fence&7)];
    if ((st.fence&8) || row.pos+1-len<limit) return 1.f;
    const int* ids=w.ids+b*w.s.t;
    int start=-1;
    for (int p=0;p<len;++p) {
        if (ids[p]==3) start=p+1;
        else if (ids[p]==5 && start>=0) {
            for (int j=start;j+limit<=p;++j) {
                int k=0;
                for (;k<limit && ids[j+k]==ids[row.pos+1-limit+k];++k) {}
                if (k==limit) return .15f;
            }
            start=-1;
        }
    }
    return 1.f;
}

#include "kora_sampling.cuh"

// Each CTA owns a single request. A teacher token is known during prefill.
// During decode, observation of the chosen successor can be made immediately:
// a rejected proposal never becomes the successor and cannot update evidence.
DEVICE int choose(Work w,State& st,int r,int prefill,int pointer) {
    const Row row=w.rows[r];
    const int b=row.lane,t=w.s.t,v=w.s.v;
    const int* ids=w.ids+b*t;
    float* lm=w.lm+r*v;
    const KrRequest& req=w.req[b];
    int pos=row.pos+1-req.len;
    const bool sampling=req.temperature>0.f && pos>=0;
    const bool bayes=(w.s.flags&BAYES)!=0;
    if (!pointer) return sampling?sample_k(lm,v,req,pos,false):max_index(lm,v);
    float* mixed=w.base+r*v;
    const float* alpha=w.score+r*t;
    float g=w.gate[r];
    SHARED float lambda;
    if (!tid()) {
        if (bayes && row.id==0) for (int i=0;i<4;++i) st.evidence[i]=0.f;
        float echo=prefill?1.f:echo_weight(w,row,st);
        lambda=g*(bayes?bayes_weight(st,g):1.f)*echo;
    }
    SYNC();
    for (int j=tid();j<v;j+=step()) mixed[j]=lm[j]*(1.f-lambda);
    SYNC();
    // Stable source order also when many sources share the same token.
    if (!tid()) for (int j=first_source(row);j<=row.pos;++j) mixed[ids[j]]+=lambda*alpha[j];
    SYNC();
    int next=sampling?sample_k(mixed,v,req,pos,true):max_index(mixed,v);
    if (!tid() && bayes) {
        int target=(prefill && row.pos+1<w.req[b].len)?ids[row.pos+1]:next;
        float raw=lm[target],orig=raw*(1.f-g);
        for (int j=first_source(row);j<=row.pos;++j) if (ids[j]==target) orig+=g*alpha[j];
        st.evidence[gate_class(g)]+=logf(fmaxf(orig,FLT_MIN))-logf(fmaxf(raw,FLT_MIN));
    }
    SYNC();
    return next;
}
DEVICE void save_tail(Work w,int r,int pointer) {
    const Row row=w.rows[r];
    for (int j=tid();j<w.s.d;j+=step()) w.last[row.lane*w.s.d+j]=w.hidden[r*w.s.d+j];
    if (pointer) for (int j=tid();j<=row.pos;j+=step()) w.last_raw[row.lane*w.s.t+j]=w.raw[r*w.s.t+j];
}
GLOBAL void commit_prompt(Work w,int n,int pointer) {
    int r=bid();
    if (w.rows[r].prev>=0) return;
    const int b=w.rows[r].lane;
    SHARED State st;
    if (!tid()) st=w.state[b];
    SYNC();
    for (;;) {
        const Row row=w.rows[r];
        if ((w.s.flags&BAYES) || row.pos+1==w.req[b].len) {
            int chosen=choose(w,st,r,1,pointer);
            if (!tid()) st.next=chosen;
        }
        if (r+1==n || w.rows[r+1].lane!=b) break;
        ++r;
    }
    save_tail(w,r,pointer);
    if (!tid()) {
        st.pos=w.rows[r].pos+1;
        st.start=w.rows[r].start;
        w.state[b]=st;
    }
}
GLOBAL void commit_decode(Work w,int pointer) {
    int b=bid(),r=b;
    if (!w.rows[b].active) return;
    SHARED State st;
    if (!tid()) st=w.state[b];
    SYNC();
    int next=choose(w,st,b,0,pointer);
    int trial=b+w.s.batch;
    bool offered=(w.s.flags&SPEC) && w.rows[trial].active;
    bool accept=offered && next==w.rows[trial].id;
    if (accept) {
        r=trial;
        next=choose(w,st,r,0,pointer);
    }
    save_tail(w,r,pointer);
    if (!tid()) {
        const Row row=w.rows[r];
        st.commit=1+int(accept);
        st.accepted+=int(accept);st.offered+=int(offered);st.calls++;
        st.next=next;st.pos=row.pos+1;st.start=row.start;
        if (st.pos>=w.req[b].len+w.req[b].max_tokens || w.stops[b*w.s.v+row.id]) {
            st.done=1;
#ifdef KORA_CPU_AUDIT
            ++*w.finished;
#else
            atomicAdd(w.finished,1);
#endif
        }
        w.state[b]=st;
    }
}
// Only the accepted second row goes through the KV-only draft advance.
// Rejected KV, CopyDoc K/V, token and BOS cursor are scrubbed. The main tail
// and Witness alignment already came from the selected committed row.
GLOBAL void finish_pair(Work w,int pointer) {
    const int b=bid(),trial=w.s.batch+b;
    const Row row=w.rows[trial];
    const bool keep=row.active && w.state[b].commit==2;
    if (row.active && !keep) {
        int index=b*w.s.t+row.pos;
        if (!tid()) {w.ids[index]=MISSING;w.cuts[index]=0;}
        if (pointer) for (int j=tid();j<128;j+=step()) w.copy[size_t(index)*128+j]=0.f;
        for (int layer=0;layer<w.s.l;++layer) {
            float* dst=w.cache+kv_index(w.s,layer,b,row.pos);
            for (int j=tid();j<w.s.width*2;j+=step()) dst[j]=0.f;
        }
    }
    if (!tid()) w.rows[b]=keep?row:Row{b,0,0,0,-1,0};
}

GLOBAL void collect_results(Work w,KrResult* results) {
    const int b=bid();
    const State st=w.state[b];
    results[b]=KrResult{st.pos-w.req[b].len,st.accepted,st.offered,st.calls};
}
