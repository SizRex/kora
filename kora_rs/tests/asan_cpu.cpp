// Standalone sanitizer harness. Exercise the exact CUDA-source indexing and
// C ABI using CPU-only allocations and synthetic matrices, including odd widths.
#include "kernels_cpu.cpp"
#include <iostream>

static void fill(Context& c) {
    KrConfig s=c.cfg;
    int d=s.d,h=d/s.heads,w=h*s.kv,n=s.side,k=s.key,v=s.value,sh=s.sem_heads;
    size_t index=9;
    auto put=[&](string name,size_t count,float initial=0.f) {
        std::vector<float> data(count);
        for (auto& x:data) {index=index*1664525u+1013904223u;x=initial+(float(index%997)/997.f-.5f)*.1f;}
        c.add_tensor(name.c_str(),data.data(),count);
    };
    put("emb.weight",s.vocab*d);
    put("final.weight",d,1.f);
    auto block=[&](const string& p) {
        put(p+".pre.weight",d,1.f);put(p+".post.weight",d,1.f);
        put(p+".qn.weight",h,1.f);put(p+".kn.weight",h,1.f);
        put(p+".q.weight",d*d);put(p+".kv.weight",2*w*d);put(p+".out.weight",d*d);
        put(p+".up.weight",2*s.ff*d);put(p+".down.weight",d*s.ff);
    };
    for (int i=0;i<s.layers;++i) {
        auto id=to_string(i);
        block("layers."+id);
        if (i) {
            put("depth."+id+".query",d);put("depth."+id+".identity_logit",1,3.5f);
            put("depth."+id+".value_logits",s.kv,-2.f);
        }
    }
    block("mtp.block");
    put("mtp.hn.weight",d,1.f);put("mtp.en.weight",d,1.f);
    put("mtp.final.weight",d,1.f);put("mtp.fuse.weight",d*2*d);
    put("memory.tables.0.weight",s.bi*s.mem);put("memory.tables.1.weight",s.tri*s.mem);
    put("memory.out.0.weight",d*2*s.mem);put("memory.gates.0.weight",d+2*s.mem);put("memory.gates.0.bias",1);
    put("bank.k1",sh*n*k);put("bank.k2",sh*n*k);put("bank.values.weight",sh*n*n*v);
    string p="semantic.1.";
    put(p+"pre.weight",d,1.f);put(p+"query.weight",sh*k*2*d);
    put(p+"b1",sh*n);put(p+"b2",sh*n);put(p+"log_tau",sh,2.f);
    put(p+"read.weight",sh*v,1.f);put(p+"out.weight",sh*v*d);put(p+"gate.weight",d+sh*v);put(p+"gate.bias",1);
    put("pointer.q.weight",64*d);put("pointer.k.weight",64*d);put("pointer.v.weight",64*d);
    put("pointer.qn.weight",64,1.f);put("pointer.kn.weight",64,1.f);
    put("pointer.log_scale",1);put("pointer.beta1",1);put("pointer.beta2",1);
    put("pointer.witness.credit",1);put("pointer.witness.trust",1);
    put("pointer.gate.weight",d+65);put("pointer.gate.bias",1,-2.f);put("pointer.confidence",1);
}
int main() {
    KrConfig s{97,36,3,6,2,53,131,41,31,7,2,5,5,14,2,1,1,1,1,1,50000.f,1,{1}};
    void* ctx=nullptr;
    require(kr_create(&s,&ctx)==0,"create");
    fill(context(ctx));
    std::vector<uint8_t> fences(s.vocab*5);
    require(!kr_fences(ctx,fences.data(),fences.size()),"fences");
    size_t checked=0,streamed=0;
    for (int b:{1,4,64,7,2,32,1}) {
        std::vector<KrRequest> requests(b);
        std::vector<KrResult> results(b);
        std::vector<int> input(b*s.context),real(b*s.context),serial(b*s.context);
        std::vector<uint8_t> stops(b*s.vocab);
        for (int i=0;i<b;++i) {
            int len=i%7==0?s.context-2:1+(i*19%57);
            requests[i]={len,i%7==0?2:6,3,0.f,0,1.f,0};
            for (int j=0;j<len;++j) input[i*s.context+j]=(i+j)%11==0?0:8+(i+j*5)%(s.vocab-8);
            if (i%5==1) std::fill_n(stops.begin()+i*s.vocab,s.vocab,uint8_t(1));
        }
        KrTimes times{};
        for (int flags:{0,BAYES}) {
            for (int i=0;i<b;++i) {
                requests[i].temperature=(!flags && i%3==0)?.8f:0.f;
                requests[i].seed=uint64_t(i)*0x9e3779b97f4a7c15ULL;
                requests[i].top_p=i%2==0?.95f:1.f;
            }
            for (int spec:{0,SPEC}) {
                int status=kr_generate(ctx,b,flags|spec,requests.data(),input.data(),stops.data(),
                                       real.data(),results.data(),&times);
                require(!status,kr_error());
                for (int i=0;i<b;++i) {
                    const auto& r=results[i];
                    require(r.count==(i%5==1?1:requests[i].max_tokens),"stop and length");
                    require(r.count==r.accepted+r.main_calls,"state counters");
                    if (spec) for (int j=0;j<r.count;++j) {
                        int loc=i*s.context+requests[i].len+j;
                        require(real[loc]==serial[loc],"MTP output mismatch");
                    }
                    ++checked;
                }
                if (!spec) serial=real;

                // Compare live commits with one lane of the preceding batch,
                // including a short context tail and a first-token stop.
                const int lane=std::min(b-1,2);
                const auto& request=requests[lane];
                require(!kr_stream_start(ctx,flags|spec,&request,input.data()+lane*s.context,
                                         stops.data()+lane*s.vocab),kr_error());
                KrResult progress{};
                int sent=0;
                while (sent<results[lane].count) {
                    const int cap=std::min(2,request.max_tokens-sent);
                    int window[2]={-1,-1};
                    require(!kr_stream_step(ctx,request.len+sent,cap,window,&progress),kr_error());
                    require(progress.count>sent && progress.count<=sent+cap,"stream window");
                    for (int j=0;j<progress.count-sent;++j) {
                        require(window[j]==real[lane*s.context+request.len+sent+j],"stream token");
                    }
                    sent=progress.count;
                }
                require(sent==results[lane].count && progress.accepted==results[lane].accepted &&
                        progress.offered==results[lane].offered &&
                        progress.main_calls==results[lane].main_calls,"stream counters");
                ++streamed;
            }
        }
        requests[0].top_p=0.f;
        require(kr_generate(ctx,b,0,requests.data(),input.data(),stops.data(),real.data(),results.data(),&times)!=0,
                "accepted invalid top-p");
        requests[0].top_p=1.f;
        requests[0].len=s.context;
        require(kr_generate(ctx,b,0,requests.data(),input.data(),stops.data(),real.data(),results.data(),&times)!=0,
                "accepted invalid length");
    }
    kr_destroy(ctx);
    std::cout<<"ASAN CPU checks "<<checked<<"\n"<<"ASAN stream checks "<<streamed<<"\n";
}
