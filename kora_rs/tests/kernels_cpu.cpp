// Deliberately separate CPU test target. Runs the very same kernels with one
// logical worker per block and a scalar GEMM. No CUDA runtime or GPU is touched.
#define KORA_CPU_AUDIT
#include "../cuda/kora_cuda.cu"

// Run the actual device sampler, including the radix tie boundary.
extern "C" int kr_test_sample(float* values,int n,KrRequest request,int pos,int probs) {
    return sample_k(values,n,request,pos,probs!=0);
}

// CPU-test-only diagnostic. The device build does not expose activation reads.
extern "C" int kr_test_prompt(void* ctx,const int32_t* tokens,int32_t n,
                              float* scores,float* drafts,float* gates) {
    return boundary([&]{
        auto& c=context(ctx);
        require(n>0 && n<=128 && n<c.cfg.context && tokens && scores && drafts && gates,"bad CPU kernel test tile");
        c.allocate(1,0);
        auto& w=c.w;
        int v=w.s.v;
        for (int i=0;i<n;++i) {
            require(tokens[i]>=0 && tokens[i]<v,"bad CPU test ID");
            w.schedule[i]=i; w.ids[i]=tokens[i];
        }
        w.req[0]=KrRequest{n,1,0,0.f,0,1.f,0};
        RUN(init_lanes,1,THREADS,w);
        RUN(prefill_rows,n,1,w,0);
        c.main_model(n);
        State st{};
        for (int r=0;r<n;++r) {
            choose(w,st,r,1,c.cfg.pointer);
            for (int j=0;j<v;++j) {
                int i=r*v+j;
                scores[i]=c.cfg.pointer?logf(fmaxf(w.base[i],FLT_MIN)):w.lm[i];
            }
            gates[r]=w.gate[r];
        }
        if (c.cfg.mtp) {
            c.draft(n,true);
            std::memcpy(drafts,w.lm,sizeof(float)*n*v);
        }
    });
}
