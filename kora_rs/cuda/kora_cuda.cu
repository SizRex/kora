// GPU-resident Kora decoder. All allocation, weight conversion and host/device
// request transfers are outside the captured step. No CPU activation fallback.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifndef KORA_CPU_AUDIT
#include <cuda_runtime.h>
#include <cublas_v2.h>
#endif
#include "kora_kernels.cuh"

namespace {
using Clock=std::chrono::steady_clock;
using std::string;
using std::to_string;
thread_local string last_error;
void require(bool ok,const string& msg) { if (!ok) throw std::runtime_error(msg); }
#ifndef KORA_CPU_AUDIT
void checked(cudaError_t code,const char* call,int line) {
    if (code!=cudaSuccess) throw std::runtime_error(string(call)+" at "+to_string(line)+": "+cudaGetErrorString(code));
}
void checked(cublasStatus_t code,const char* call,int line) {
    if (code!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(string(call)+" at "+to_string(line)+": cuBLAS "+to_string(int(code)));
}
#define CK(call) checked((call),#call,__LINE__)
#define RUN(fn,blocks,threads,...) do { fn<<<(blocks),(threads),0,stream>>>(__VA_ARGS__); CK(cudaPeekAtLastError()); } while(0)
#else
#define RUN(fn,blocks,threads,...) do { for (int i_=0;i_<(blocks);++i_) {blockIdx.x=i_;fn(__VA_ARGS__);} } while(0)
#endif

struct Arena {
    std::vector<void*> allocations;
    void clear() noexcept {
        for (auto p:allocations) {
#ifdef KORA_CPU_AUDIT
            ::operator delete(p);
#else
            cudaFree(p);
#endif
        }
        allocations.clear();
    }
    ~Arena(){clear();}
    template<class T> T* make(size_t count) {
        require(count && count<=SIZE_MAX/sizeof(T),"invalid allocation");
        void* p=nullptr;
#ifdef KORA_CPU_AUDIT
        p=::operator new(count*sizeof(T));std::memset(p,0,count*sizeof(T));
#else
        CK(cudaMalloc(&p,count*sizeof(T)));
#endif
        allocations.push_back(p);
        return static_cast<T*>(p);
    }
};
struct Tensor {float* ptr;size_t len;};

struct Context {
    KrConfig cfg{};
    Arena persistent,scratch;
    std::unordered_map<string,Tensor> weights;
    Work w{};
    uint8_t* fence_table=nullptr;
    KrResult* results=nullptr;
    int allocated=0;
#ifndef KORA_CPU_AUDIT
    cudaStream_t stream=nullptr;
    cublasHandle_t blas=nullptr;
    cudaGraphExec_t executable=nullptr;
    int graph_batch=0,graph_flags=0;
#endif

    void init(const KrConfig& c) {
        require(c.vocab>=9 && c.vocab<=32768 && c.layers>0 && c.layers<=64 && c.context>=2 && c.context<=MAX_T,"CUDA model size");
        require(c.d>0 && c.d<=4096 && c.kv>0 && c.heads>0 && c.heads%c.kv==0 && c.d%c.heads==0 && (c.d/c.heads)%2==0,"CUDA GQA");
        require(c.ff>0 && c.ff<=32768 && c.stride>=1 && c.mem>0 && c.mem<=1024 && c.bi>0 && c.tri>0,"CUDA depth/engram");
        require(c.side>=4 && c.side<=MAX_SIDE && c.sem_heads>=1 && c.sem_heads<=32 && c.key>=1 && c.key<=512 &&
                c.value>=1 && c.value<=1024 && c.static_count>=0 && c.static_count<=c.layers,"CUDA semantic dimensions");
        require(c.pointer==0 || c.pointer==1,"only the single CopyDoc head is supported on CUDA");
        cfg=c;
#ifndef KORA_CPU_AUDIT
        CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        CK(cublasCreate(&blas));CK(cublasSetStream(blas,stream));
        CK(cublasSetMathMode(blas,CUBLAS_PEDANTIC_MATH));
        constexpr size_t workspace=32u<<20;
        CK(cublasSetWorkspace(blas,persistent.make<uint8_t>(workspace),workspace));
#endif
        fence_table=persistent.make<uint8_t>(size_t(c.vocab)*5);
    }
    void drop_graph() noexcept {
#ifndef KORA_CPU_AUDIT
        if (executable) {cudaGraphExecDestroy(executable);executable=nullptr;}
#endif
    }
    ~Context() {
#ifndef KORA_CPU_AUDIT
        if (stream) cudaStreamSynchronize(stream);
        drop_graph();
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
#endif
    }
    void sync() {
#ifndef KORA_CPU_AUDIT
        CK(cudaStreamSynchronize(stream));
#endif
    }
    template<class T> void upload(T* dst,const T* src,size_t count) {
#ifdef KORA_CPU_AUDIT
        std::memcpy(dst,src,count*sizeof(T));
#else
        CK(cudaMemcpyAsync(dst,src,count*sizeof(T),cudaMemcpyHostToDevice,stream));
#endif
    }
    template<class T> void download(T* dst,const T* src,size_t count) {
#ifdef KORA_CPU_AUDIT
        std::memcpy(dst,src,count*sizeof(T));
#else
        CK(cudaMemcpyAsync(dst,src,count*sizeof(T),cudaMemcpyDeviceToHost,stream));
#endif
    }
    void add_tensor(const char* name,const float* src,size_t n) {
        require(name && src && n && !allocated && weights.find(name)==weights.end(),"invalid or duplicate weight");
        float* data=persistent.make<float>(n);
        upload(data,src,n);sync();
        weights.emplace(name,Tensor{data,n});
    }
    bool has(const string& name) const {return weights.find(name)!=weights.end();}
    const float* get(const string& name,size_t count) const {
        auto it=weights.find(name);
        if (it==weights.end() || it->second.len!=count) throw std::runtime_error("invalid CUDA weight: "+name);
        return it->second.ptr;
    }

    void allocate(int b,int flags) {
        auto& c=cfg;
        if (allocated<b) {drop_graph();scratch.clear();allocated=0;w=Work{};}
        const int cap=128; // full 64-lane verifier or a packed prefill tile
        w.s=Shape{c.vocab,c.d,c.layers,c.heads,c.kv,c.ff,c.context,c.d/c.heads,c.kv*(c.d/c.heads),b,cap,
                  c.depth,c.stride,c.sem_heads,c.side,c.key,c.value,c.mem,c.bi,c.tri,flags};
        if (allocated) return;
        const auto s=w.s;
        const size_t slots=size_t(s.t)*b,dc=size_t(s.d)*cap;
        w.req=scratch.make<KrRequest>(b);w.state=scratch.make<State>(b);
        results=scratch.make<KrResult>(b);
        w.rows=scratch.make<Row>(cap);w.ids=scratch.make<int>(slots);w.cuts=scratch.make<int>(slots);
        w.schedule=scratch.make<int>(slots);w.finished=scratch.make<int>(1);
        w.stops=scratch.make<uint8_t>(size_t(s.v)*b);w.fences=fence_table;
        auto f=[this](size_t n){return scratch.make<float>(n);};
        w.rope=f(size_t(s.t)*s.head);
        w.last=f(b*s.d);w.last_raw=f(slots);
        w.cache=f((s.l+c.mtp)*slots*2*s.width);
        w.copy=f(c.pointer?slots*128:1);
        w.x=f(dc);w.z=f(dc);w.q=f(dc);w.kv=f(2*s.width*cap);w.a=f(dc);w.v0=f(s.width*cap);
        w.up=f(size_t(cap)*2*s.f);w.tmp=f(size_t(cap)*s.f);
        w.anchors=f(dc*(s.depth?((s.l-1)/s.stride+1):1));
        w.mem=f(size_t(cap)*2*s.mem);w.sem=f(size_t(cap)*2*s.sh*s.key);
        w.read=f(size_t(cap)*s.sh*s.value);w.read_norm=f(size_t(cap)*s.sh*s.value);
        w.hidden=f(dc);w.draft=f(dc);w.fuse=f(dc*2);
        w.lm=f(size_t(cap)*s.v);w.base=f(size_t(cap)*s.v);
        w.ptr_q=f(cap*64);w.ptr_k=f(cap*64);w.ptr_v=f(cap*64);
        w.raw=f(cap*s.t);w.score=f(cap*s.t);w.gate=f(cap);
        RUN(init_rope,s.t,THREADS,s,c.theta,w.rope);
        sync();allocated=b;
    }

    // Row-major X[n,in] and W[out,in] are the column-major views X^T, W^T.
    // FP32 inputs/outputs and pedantic accumulation explicitly exclude TF32.
    void linear(const float* x,const string& name,float* y,int n,int in,int out) {
        const float* a=get(name,size_t(in)*out);
#ifdef KORA_CPU_AUDIT
        for (int r=0;r<n;++r) for (int j=0;j<out;++j) {
            float v=0.f;
            for (int i=0;i<in;++i) v+=x[r*in+i]*a[size_t(j)*in+i];
            y[r*out+j]=v;
        }
#else
        const float one=1.f,zero=0.f;
        // The small draft head often has one active column. Its result is
        // advisory, never the main verifier's decision.
        if (n==1 && name.rfind("mtp.",0)==0) {
            CK(cublasSgemv(blas,CUBLAS_OP_T,in,out,&one,a,in,x,1,&zero,y,1));
            return;
        }
        CK(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,out,n,in,&one,a,CUDA_R_32F,in,
            x,CUDA_R_32F,in,&zero,y,CUDA_R_32F,out,CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
#endif
    }

    void block(const string& p,int layer,int n,float* x,const float* mix,bool kv_only) {
        const auto s=w.s;
        RUN(rmsnorm,n,THREADS,x,get(p+".pre.weight",s.d),w.z,s.d);
        if (!kv_only) linear(w.z,p+".q.weight",w.q,n,s.d,s.d);
        linear(w.z,p+".kv.weight",w.kv,n,s.d,s.width*2);
        RUN(rope,n*(kv_only?s.k:s.h+s.k),THREADS,w,layer,get(p+".qn.weight",s.head),
            get(p+".kn.weight",s.head),mix,int(kv_only));
        if (kv_only) return;
        RUN(gqa_decode_attn,n*s.h,THREADS,w,layer);
        linear(w.a,p+".out.weight",w.z,n,s.d,s.d);
        RUN(residual,n,THREADS,x,w.z,s.d);
        RUN(rmsnorm,n,THREADS,x,get(p+".post.weight",s.d),w.z,s.d);
        linear(w.z,p+".up.weight",w.up,n,s.d,s.f*2);
        RUN(swiglu,n,THREADS,w);
        linear(w.tmp,p+".down.weight",w.z,n,s.f,s.d);
        RUN(residual,n,THREADS,x,w.z,s.d);
    }

    void semantic(const string& p,int n) {
        const auto s=w.s;
        const string src=has("bank.k1")?"bank":p;
        const int nk=s.sh*s.n*s.key,v=s.sh*s.value;
        RUN(rmsnorm,n,THREADS,w.x,get(p+".pre.weight",s.d),w.z,s.d);
        linear(w.z,p+".query.weight",w.sem,n,s.d,2*s.sh*s.key);
        RUN(shared_sem_bank,n*s.sh,THREADS,w,get(src+".k1",nk),get(src+".k2",nk),
            get(p+".b1",s.sh*s.n),get(p+".b2",s.sh*s.n),get(p+".log_tau",s.sh),
            get(src+".values.weight",size_t(v)*s.n*s.n));
        RUN(rmsnorm,n,THREADS,w.read,get(p+".read.weight",v),w.read_norm,v);
        linear(w.read_norm,p+".out.weight",w.a,n,v,s.d);
        RUN(semantic_add,n,THREADS,w,get(p+".gate.weight",s.d+v),get(p+".gate.bias",1));
    }

    void main_model(int n) {
        const auto s=w.s;
        RUN(lookup,n,THREADS,w,get("emb.weight",size_t(s.v)*s.d));
        if (cfg.static_count) {
            RUN(static_lookup,n,THREADS,w,get("memory.tables.0.weight",size_t(s.bi)*s.mem),
                get("memory.tables.1.weight",size_t(s.tri)*s.mem));
        }
        int anchors=0,inj=0;
        for (int layer=0;layer<s.l;++layer) {
            const string i=to_string(layer);
            const float* mix=nullptr;
            if (s.depth) {
                if (layer%s.stride==0) {
                    RUN(rmsnorm,n,THREADS,w.x,nullptr,w.anchors+size_t(anchors)*s.cap*s.d,s.d);
                    ++anchors;
                }
                if (layer) {
                    const string p="depth."+i;
                    RUN(depth_route,n,THREADS,w,get(p+".query",s.d),get(p+".identity_logit",1),anchors);
                    mix=get(p+".value_logits",s.k);
                }
            }
            if (inj<cfg.static_count && cfg.static_layers[inj]==layer) {
                string a=to_string(inj++);
                linear(w.mem,"memory.out."+a+".weight",w.a,n,s.mem*2,s.d);
                RUN(static_engram,n,THREADS,w,get("memory.gates."+a+".weight",s.d+2*s.mem),
                    get("memory.gates."+a+".bias",1));
            }
            const string sem="semantic."+i;
            if (has(sem+".query.weight")) semantic(sem,n);
            block("layers."+i,layer,n,w.x,mix,false);
        }
        RUN(rmsnorm,n,THREADS,w.x,get("final.weight",s.d),w.hidden,s.d);
        if (cfg.pointer) {
            linear(w.hidden,"pointer.q.weight",w.ptr_q,n,s.d,64);
            linear(w.hidden,"pointer.k.weight",w.ptr_k,n,s.d,64);
            linear(w.hidden,"pointer.v.weight",w.ptr_v,n,s.d,64);
            RUN(copy_store,n,THREADS,w,get("pointer.qn.weight",64),get("pointer.kn.weight",64));
            RUN(copy_raw,n,THREADS,w,get("pointer.log_scale",1),get("pointer.beta1",1),get("pointer.beta2",1));
            RUN(copydoc_pointer,n,THREADS,w,cfg.witness?get("pointer.witness.credit",1):nullptr,
                cfg.witness?get("pointer.witness.trust",1):nullptr,get("pointer.gate.weight",s.d+65),get("pointer.gate.bias",1));
        }
        linear(w.hidden,"emb.weight",w.lm,n,s.d,s.v);
        RUN(confidence_guard,n,THREADS,w,cfg.confidence?get("pointer.confidence",1):nullptr,cfg.pointer);
    }

    void draft(int n,bool predict) {
        const auto s=w.s;
        RUN(mtp_draft,n,THREADS,w,get("mtp.hn.weight",s.d),get("mtp.en.weight",s.d),get("emb.weight",size_t(s.v)*s.d));
        linear(w.fuse,"mtp.fuse.weight",w.draft,n,2*s.d,s.d);
        block("mtp.block",s.l,n,w.draft,nullptr,!predict);
        if (predict) {
            RUN(rmsnorm,n,THREADS,w.draft,get("mtp.final.weight",s.d),w.z,s.d);
            linear(w.z,"emb.weight",w.lm,n,s.d,s.v);
        }
    }

    void decode() {
        const int b=w.s.batch;
        RUN(current_rows,b,1,w);
        if (w.s.flags&SPEC) {
            draft(b,true);
            RUN(trial_rows,b,THREADS,w);
        }
        main_model((w.s.flags&SPEC)?2*b:b);
        RUN(commit_decode,b,THREADS,w,cfg.pointer);
        if (w.s.flags&SPEC) {
            RUN(finish_pair,b,THREADS,w,cfg.pointer);
            draft(b,false);
        }
    }

    void capture() {
#ifndef KORA_CPU_AUDIT
        if (executable && graph_batch==w.s.batch && graph_flags==w.s.flags) return;
        drop_graph();
        cudaGraph_t graph=nullptr;
        CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        try {decode();}
        catch (...) {
            cudaStreamEndCapture(stream,&graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        CK(cudaStreamEndCapture(stream,&graph));
        auto status=cudaGraphInstantiate(&executable,graph,0ull);
        cudaGraphDestroy(graph);CK(status);
        graph_batch=w.s.batch;graph_flags=w.s.flags;
#else
        throw std::runtime_error("graph capture requires a CUDA device");
#endif
    }

    int prepare(int b,int flags,const KrRequest* req,const int* prompts,const uint8_t* stops) {
        require(b>0 && b<=64 && !(flags&~7) && (!(flags&SPEC) || cfg.mtp) &&
                (!(flags&BAYES) || cfg.pointer),"invalid batch, flags or checkpoint");
        require(req && prompts && stops,"null request buffer");
        allocate(b,flags);
        const auto s=w.s;
        std::vector<int> schedule;
        int max_steps=0;
        for (int i=0;i<b;++i) {
            require(req[i].len>0 && req[i].max_tokens>0 && req[i].max_tokens<s.t &&
                    req[i].len<=s.t-req[i].max_tokens,"prompt plus continuation overflow");
            require(std::isfinite(req[i].temperature) && req[i].temperature>=0.f &&
                    req[i].top_p>0.f && req[i].top_p<=1.f &&
                    (!(flags&BAYES) || req[i].temperature==0.f),"invalid sampling settings");
            max_steps=std::max(max_steps,int(req[i].max_tokens));
            for (int j=0;j<req[i].len;++j) {
                int loc=i*s.t+j;
                require(prompts[loc]>=0 && prompts[loc]<s.v,"prompt ID outside vocabulary");
                schedule.push_back(loc);
            }
        }
        upload(w.req,req,b);upload(w.ids,prompts,b*s.t);upload(w.stops,stops,b*s.v);
        upload(w.schedule,schedule.data(),schedule.size());
        RUN(init_lanes,b,THREADS,w);
        for (int off=0;off<int(schedule.size());off+=s.cap) {
            int n=std::min(s.cap,int(schedule.size())-off);
            RUN(prefill_rows,n,1,w,off);
            main_model(n);
            if (flags&SPEC) draft(n,false);
            RUN(commit_prompt,n,THREADS,w,n,cfg.pointer);
        }
        sync();
        if (flags&GRAPH) capture();
        return max_steps;
    }

    void advance() {
#ifndef KORA_CPU_AUDIT
        if (w.s.flags&GRAPH) {CK(cudaGraphLaunch(executable,stream));}
        else
#endif
        {decode();}
    }

    void stream_step(int offset,int capacity,int* ids,KrResult* out) {
        require(w.s.batch==1 && ids && out && capacity>0 && capacity<=2 &&
                offset>=0 && offset<=w.s.t-capacity,"invalid stream step");
        advance();
        // Keep the captured graph and all KV on device. Read only the ID
        // window and cumulative counters after the verifier has committed.
        RUN(collect_results,1,1,w,results);
        download(ids,w.ids+offset,capacity);
        download(out,results,1);
        sync();
    }

    void generate(int b,int flags,const KrRequest* req,const int* prompts,const uint8_t* stops,
                  int* ids,KrResult* host_results,KrTimes* times) {
        require(ids && host_results && times,"null result buffer");
        const auto begin=Clock::now();
        const int max_steps=prepare(b,flags,req,prompts,stops);
        const auto s=w.s;
        const auto prefilled=Clock::now();
        int finished=0;
        for (int i=0;i<max_steps;++i) {
            advance();
            // One scalar every eight steps. No hidden state, logits or KV leave the GPU.
            if ((i+1)%8==0 || i+1==max_steps) {
                download(&finished,w.finished,1);sync();
                if (finished==b) break;
            }
        }
        require(finished==b,"incomplete CUDA decode");
        RUN(collect_results,b,1,w,results);
        download(ids,w.ids,b*s.t);download(host_results,results,b);sync();
        constexpr double seconds_per_tick=double(Clock::period::num)/double(Clock::period::den);
        times->prefill_s=double((prefilled-begin).count())*seconds_per_tick;
        times->decode_s=double((Clock::now()-prefilled).count())*seconds_per_tick;
    }
};

template<class Fn> int boundary(Fn&& f) noexcept {
    try {f();return 0;}
    catch (const std::exception& e) {last_error=e.what();return -1;}
    catch (...) {last_error="native exception";return -1;}
}
Context& context(void* ctx) {
    require(ctx!=nullptr,"null context");
    return *static_cast<Context*>(ctx);
}
} // namespace

extern "C" const char* kr_error() {return last_error.c_str();}
extern "C" int kr_create(const KrConfig* cfg,void** ctx) {
    return boundary([&]{
        require(cfg && ctx,"null config");
        auto p=std::make_unique<Context>();p->init(*cfg);*ctx=p.release();
    });
}
extern "C" int kr_upload(void* ctx,const char* name,const float* values,size_t count) {
    return boundary([&]{context(ctx).add_tensor(name,values,count);});
}
extern "C" int kr_fences(void* ctx,const uint8_t* transitions,size_t bytes) {
    return boundary([&]{
        auto& c=context(ctx);
        require(transitions && bytes==size_t(c.cfg.vocab)*5,"invalid fence table");
        c.upload(c.fence_table,transitions,bytes);c.sync();
    });
}
extern "C" int kr_generate(void* ctx,int32_t batch,int32_t flags,const KrRequest* requests,
                           const int32_t* prompts,const uint8_t* stops,int32_t* ids,KrResult* results,KrTimes* times) {
    return boundary([&]{context(ctx).generate(batch,flags,requests,prompts,stops,ids,results,times);});
}
extern "C" int kr_stream_start(void* ctx,int32_t flags,const KrRequest* request,
                               const int32_t* prompt,const uint8_t* stops) {
    return boundary([&]{context(ctx).prepare(1,flags,request,prompt,stops);});
}
extern "C" int kr_stream_step(void* ctx,int32_t offset,int32_t capacity,int32_t* ids,KrResult* result) {
    return boundary([&]{context(ctx).stream_step(offset,capacity,ids,result);});
}
extern "C" void kr_destroy(void* ctx) {delete static_cast<Context*>(ctx);}
