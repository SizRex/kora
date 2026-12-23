#pragma once

// Counter-based SplitMix64. Token position is relative to the response,
// independent of the number of draft trials, graph replays or finished lanes.
using Mass = unsigned long long;
DEVICE double uniform_k(uint64_t seed,int pos) {
    uint64_t z=seed+0x9e3779b97f4a7c15ULL*(uint64_t(pos)+1);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return double((z^(z>>31))>>11)*(1./9007199254740992.);
}
DEVICE uint32_t float_key(float x) {
#ifdef KORA_CPU_AUDIT
    uint32_t bits;std::memcpy(&bits,&x,sizeof(x));return bits;
#else
    return __float_as_uint(x);
#endif
}
DEVICE Mass mass_k(float weight) {return Mass(weight*70368744177664.f);}

// A four-pass weighted radix selection finds the exact nucleus boundary
// without sorting V elements or transferring logits. Integer atomics keep the
// answer independent of warp scheduling. Equal weights use ascending token ID.
DEVICE int sample_k(float* x,int v,const KrRequest& req,int pos,bool probabilities) {
    SHARED Mass bins[256],sums[THREADS],need,at;
    SHARED int ties[THREADS],first_tie[THREADS],owner,answer;
    SHARED uint32_t key;
    float peak=-FLT_MAX;
    for (int j=tid();j<v;j+=step()) peak=fmaxf(peak,x[j]);
    peak=reduce_max(peak);
    Mass local=0;
    for (int j=tid();j<v;j+=step()) {
        float a=x[j];
        float w=a==peak?1.f:(probabilities?powf(a/peak,1.f/req.temperature):expf((a-peak)/req.temperature));
        x[j]=w;
        local+=mass_k(w);
    }
    sums[tid()]=local;
    SYNC();
    if (!tid()) {
        Mass total=0;
        for (int k=0;k<step();++k) total+=sums[k];
        need=Mass(ceil(double(total)*double(req.top_p)));
        if (!need) need=1;
        if (need>total) need=total;
        key=0;answer=0;owner=-1;
    }
    SYNC();
    if (req.top_p<1.f) {
        uint32_t mask=0;
        for (int shift=24;shift>=0;shift-=8) {
            for (int i=tid();i<256;i+=step()) bins[i]=0;
            SYNC();
            for (int j=tid();j<v;j+=step()) {
                const uint32_t bits=float_key(x[j]);
                if ((bits&mask)!=key) continue;
                Mass m=mass_k(x[j]);
                if (!m) continue;
                int bucket=(bits>>shift)&255;
#ifdef KORA_CPU_AUDIT
                bins[bucket]+=m;
#else
                atomicAdd(&bins[bucket],m);
#endif
            }
            SYNC();
            if (!tid()) {
                for (int k=255;k>=0;--k) {
                    if (bins[k]>=need) {
                        key|=uint32_t(k)<<shift;
                        break;
                    }
                    need-=bins[k];
                }
            }
            mask|=uint32_t(255)<<shift;
            SYNC();
        }
    }

    // Prefix sums of contiguous ID intervals give a deterministic inverse CDF.
    const int lo=v*tid()/step(),hi=v*(tid()+1)/step();
    int equal=0;
    local=0;
    for (int j=lo;j<hi;++j) {
        const uint32_t bits=float_key(x[j]);
        if (bits>key) local+=mass_k(x[j]);
        if (bits==key) ++equal;
    }
    sums[tid()]=local;ties[tid()]=equal;
    SYNC();
    if (!tid()) {
        Mass tie_mass=0;
        if (key) {
#ifdef KORA_CPU_AUDIT
            float threshold;std::memcpy(&threshold,&key,sizeof(key));
#else
            float threshold=__uint_as_float(key);
#endif
            tie_mass=mass_k(threshold);
        }
        int remaining=tie_mass?int((need-1)/tie_mass+1):0;
        Mass total=0;
        for (int k=0;k<step();++k) {
            int take=remaining<ties[k]?remaining:ties[k];
            remaining-=take;
            first_tie[k]=take;
            sums[k]+=tie_mass*take;
            total+=sums[k];
        }
        at=Mass(uniform_k(req.seed,pos)*double(total));
        if (at>=total && total) at=total-1;
        for (int k=0;k<step();++k) {
            if (at<sums[k]) {owner=k;break;}
            at-=sums[k];
        }
    }
    SYNC();
    if (tid()==owner) {
        int left=first_tie[tid()];
        Mass target=at;
        for (int j=lo;j<hi;++j) {
            uint32_t bits=float_key(x[j]);
            if (bits<key || (bits==key && left--<=0)) continue;
            Mass m=mass_k(x[j]);
            if (target<m) {answer=j;break;}
            target-=m;
        }
    }
    SYNC();
    int result=answer;
    SYNC();
    return result;
}

