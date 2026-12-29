//! Resident optimizer for row-major Kora parameters. Model storage, the bound
//! rocBLAS handle and stream must remain valid through the last queued operation.
//! Step numbers are one-based. A stream-ordered control write supplies the
//! schedule to the optimizer graph. Only scalar decay changes require recapture.

use crate::arena::GpuArena;
use crate::config::{KoraArch, KoraConfig};
use crate::hip::{
    HipFunction, HipGraphExec, HipMemcpyKind, HipModule, HipRuntime, HipStream,
    HipStreamCaptureMode,
};
use crate::hiprtc::HiprtcCompiler;
use crate::kbin::KbinFile;
use crate::kernels_core::CoreKernels;
use crate::kernels_moe_ce_optim::{
    AdamRate, MoeCeOptimKernels, PolarBuffers, SinkhornTable, ZClip4,
};
use crate::param_spec::{MoeRouterBiasEntry, ParamEntry, ParamRole, ZClipBucket};
use crate::rocblas::{RocblasDatatype, RocblasHandle, RocblasPointerMode};
use std::{
    collections::HashSet,
    ffi::c_void,
    mem::size_of_val,
    path::Path,
    ptr::{null, null_mut},
    sync::Arc,
};

const BASE_WD: f32 = 0.03;
const SINK_GAMMA: f64 = 0.98;
// Keep in sync with the device zclip kernel (bucket order is part of the ABI).
const ZCLIP_CAPS: [f32; 4] = [0.85, 0.65, 0.90, 0.55];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleKind {
    Cosine,
    Wsd,
    TailPolish,
}

#[derive(Clone, Debug)]
pub struct KoraSchedule {
    kind: ScheduleKind,
    total_steps: usize,
    warmup_steps: usize,
    peak_lr: f64,
    min_lr_ratio: f64,
    batch_tokens: usize,
}

fn cosine_remaining(x: f64) -> f64 {
    0.5 * (1.0 + (std::f64::consts::PI * x.clamp(0.0, 1.0)).cos())
}

impl KoraSchedule {
    pub fn default_warmup(steps: usize) -> usize {
        (((steps as f64) * 0.03).round().max(1.0) as usize).min(steps.saturating_sub(1).max(1))
    }

    /// Step zero is the pre-warmup boundary. Translate the legacy WSD default
    /// passed by older trainers without changing custom floors or J3.
    pub fn new(
        kind: ScheduleKind,
        total_steps: usize,
        warmup_steps: usize,
        peak_lr: f64,
        min_lr_ratio: f64,
    ) -> Self {
        assert!(peak_lr.is_finite() && peak_lr >= 0.0);
        assert!((0.0..=1.0).contains(&min_lr_ratio));
        let total_steps = total_steps.max(1);
        Self {
            kind,
            total_steps,
            warmup_steps: warmup_steps.min(total_steps),
            peak_lr,
            min_lr_ratio: if kind == ScheduleKind::Wsd && min_lr_ratio == 0.045 {
                0.020
            } else {
                min_lr_ratio
            },
            batch_tokens: 32_768,
        }
    }

    /// Arena D2 caps the taper at four billion tokens across the global batch.
    pub fn with_batch_tokens(mut self, tokens: usize) -> Self {
        self.batch_tokens = tokens.max(1);
        self
    }

    fn stable_end(&self) -> usize {
        ((0.85 * self.total_steps as f64).round_ties_even() as usize)
            .min(self.total_steps - 1)
            .max(self.warmup_steps)
    }

    pub fn lr_at(&self, step: usize) -> f64 {
        let t = step.min(self.total_steps);
        let warm = self.warmup_steps;
        if warm > 0 && t <= warm {
            return self.peak_lr * (t as f64 / warm as f64);
        }
        let start = if self.kind == ScheduleKind::Wsd {
            self.stable_end()
        } else {
            warm
        };
        let u = t.saturating_sub(start) as f64 / (self.total_steps - start).max(1) as f64;
        let floor = self.min_lr_ratio;
        let factor = if self.kind == ScheduleKind::TailPolish {
            let p = t as f64 / self.total_steps as f64;
            let base_floor = floor.max(0.10);
            let base = base_floor + (1.0 - base_floor) * cosine_remaining(u);
            let tail = ((p - 0.85) / 0.15).clamp(0.0, 1.0).powf(1.8);
            base * (1.0 - (1.0 - floor / base_floor) * (1.0 - cosine_remaining(tail)))
        } else {
            floor + (1.0 - floor) * cosine_remaining(u)
        };
        self.peak_lr * factor
    }

    /// Cosine regularizer cooldown matching Burn `optim_kora.rs::at` (`remaining`).
    pub fn remaining_at(&self, step: usize) -> f64 {
        let start = self.stable_end();
        let u = step.min(self.total_steps).saturating_sub(start) as f64
            / (self.total_steps - start).max(1) as f64;
        cosine_remaining(u)
    }

    pub fn base_anchor_at(&self, step: usize) -> f32 {
        (0.01 + 0.07 * self.remaining_at(step)) as f32
    }

    pub fn drop_scale_at(&self, step: usize) -> f32 {
        self.remaining_at(step) as f32
    }

    /// Burn leaves group WD constant. Its remaining-fraction cooldown applies
    /// to dropout, the anchor and E2. Decoupled shrink already tracks the LR.
    pub fn wd_mult_at(&self, _step: usize) -> f64 {
        1.0
    }

    pub fn control_taper_at(&self, step: usize) -> f64 {
        let t = step.min(self.total_steps) as f64;
        let u = if self.kind == ScheduleKind::Wsd {
            let stable = self.stable_end();
            let start = self
                .warmup_steps
                .max((0.15 * stable as f64).round_ties_even() as usize);
            let end = if stable > start {
                stable
            } else {
                self.total_steps
            };
            (t - start as f64) / (end - start).max(1) as f64
        } else {
            let batch = self.batch_tokens as f64;
            let end = (0.70 * self.total_steps as f64 * batch).min(4e9);
            let start = 0.15 * end;
            (t * batch - start) / (end - start).max(1.0)
        };
        1.0 - cosine_remaining(u)
    }

    /// Base loss-free MoE router bias update rate matching `kora_rs_burn/src/optim_kora.rs`.
    pub fn bias_base(&self) -> f32 {
        if self.kind != ScheduleKind::Wsd {
            return 0.025;
        }
        let total_tokens = (self.total_steps as f64) * (self.batch_tokens as f64);
        let scaled = 0.025 * (1_000_000_000.0 / total_tokens.max(1_000_000_000.0)).sqrt();
        scaled.clamp(0.003, 0.025) as f32
    }

    /// Step at which router biases freeze in the final WSD tail (matching Burn SWA freeze).
    pub fn bias_freeze_start(&self) -> usize {
        if self.kind != ScheduleKind::Wsd {
            return self.total_steps + 1;
        }
        let start = self.stable_end();
        let decay_steps = self.total_steps.saturating_sub(start);
        let w = ((self.total_steps as f64) * 0.03).round_ties_even() as usize;
        let swa_win = self.total_steps.min(w.clamp(128, 4096));
        if decay_steps > swa_win {
            let tail = swa_win.max(((0.03 * decay_steps as f64).round_ties_even()) as usize);
            (start + 1).max(self.total_steps + 1 - tail)
        } else {
            self.total_steps + 1
        }
    }

    /// Per-step MoE router bias learning rate (constant on plateau, cosine decay in WSD tail).
    pub fn bias_rate_at(&self, step: usize) -> f32 {
        let base_rate = self.bias_base();
        if self.kind != ScheduleKind::Wsd {
            return base_rate;
        }
        let start = self.stable_end();
        if step <= start {
            return base_rate;
        }
        let freeze_at = self.bias_freeze_start();
        if freeze_at <= self.total_steps {
            if step >= freeze_at {
                0.0
            } else {
                let v = (step - start) as f64 / (freeze_at - start).max(1) as f64;
                (f64::from(base_rate) * cosine_remaining(v)) as f32
            }
        } else {
            let u = step.saturating_sub(start) as f64 / (self.total_steps - start).max(1) as f64;
            (f64::from(base_rate) * cosine_remaining(u)) as f32
        }
    }
}

#[derive(Clone, Debug)]
pub struct Optim510MConfig {
    pub use_graph: bool,
    pub peak_lr: f64,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub muon_beta: f32,
    pub muon_row_beta: f32,
    pub polar_express: bool,
    pub enable_zclip4: bool,
    pub enable_d1_sinkhorn: bool,
    pub enable_e4_hashguard: bool,
    pub router_bias_gamma: f32,
    pub router_bias_clip: f32,
}

impl Default for Optim510MConfig {
    fn default() -> Self {
        Self {
            use_graph: true,
            peak_lr: 4e-4,
            weight_decay: BASE_WD,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            muon_beta: 0.95,
            muon_row_beta: 0.95,
            polar_express: true,
            enable_zclip4: true,
            enable_d1_sinkhorn: true,
            enable_e4_hashguard: true,
            router_bias_gamma: 0.025,
            router_bias_clip: 6.0,
        }
    }
}

impl Optim510MConfig {
    /// The registry supplies the full per-role multiplier and decay.
    pub fn default_for_config(_cfg: &KoraConfig) -> Self {
        Self::default()
    }

    pub fn set_use_graph(&mut self, enabled: bool) {
        self.use_graph = enabled;
    }

    fn validate(&self) -> Result<(), String> {
        if !self.peak_lr.is_finite()
            || self.peak_lr < 0.0
            || ![self.beta1, self.beta2, self.muon_beta, self.muon_row_beta]
                .into_iter()
                .all(|x| (0.0..1.0).contains(&x))
            || !self.eps.is_finite()
            || self.eps <= 0.0
            || ![
                self.weight_decay,
                self.router_bias_gamma,
                self.router_bias_clip,
            ]
            .into_iter()
            .all(|x| x.is_finite() && x >= 0.0)
        {
            return Err("Invalid optimizer hyperparameters".into());
        }
        Ok(())
    }
}

const ROUTER: &str = r#"
struct Rate { float lr,wd,b1,b2,eps,bc1,bc2; };
struct StepControl { double lr, taper; Rate common; float bias_rate; };
static_assert(sizeof(StepControl)==48,"router step control ABI");
struct Router { float *bias,*ema,*counts; int experts,pad; };
static_assert(sizeof(Router)==32,"router ABI");
extern "C" __global__ void moe_router_bias_update_kernel(
    const Router *routers,
    const StepControl *ctrl, float clip, const unsigned int *nonfinite_flag) {
    if (nonfinite_flag && nonfinite_flag[0] != 0u) return;
    Router p=routers[blockIdx.x];
    float *bias=p.bias,*ema=p.ema,*counts=p.counts;
    int experts=p.experts;
    __shared__ float s[64];
    int e = threadIdx.x;
    float c = e < experts ? counts[e] : 0.f;
    s[e] = c;
    __syncthreads();
    for (int d=32; d; d>>=1) {
        if (e<d) s[e] += s[e+d];
        __syncthreads();
    }
    float total = s[0];
    __syncthreads();
    if (e<experts) counts[e] = 0.f;
    if (total <= 0.f) return;

    float old_e = e < experts ? ema[e] : 0.f;
    float denom = fmaxf(total, 1.f);
    float rel = fminf(4.f, fmaxf(-1.f, c * static_cast<float>(experts) / denom - 1.f));
    float new_e = old_e + (rel - old_e) * 0.15f;
    if (e<experts) ema[e] = new_e;

    float rate = ctrl->bias_rate;
    if (rate <= 0.f) return;

    float upd = e < experts ? (bias[e] - tanhf(new_e * 2.f) * rate) : 0.f;
    s[e] = upd;
    __syncthreads();
    for (int d=32; d; d>>=1) {
        if (e<d) s[e] += s[e+d];
        __syncthreads();
    }
    if (e<experts) {
        float mean = s[0] / static_cast<float>(experts);
        float centered = upd - mean;
        bias[e] = fminf(clip, fmaxf(-clip, centered));
    }
}
"#;

// Materialize all device rate records in one launch. No pageable host writes,
// temporary host buffers or stream waits are needed to change LR each step.
const HELPERS: &str = r#"
#define K extern "C" __global__ void
#define D __device__ __forceinline__
struct Recipe { double start, end, wd; };
struct Rate { float lr,wd,b1,b2,eps,bc1,bc2; };
struct StepControl { double lr, taper; Rate common; float bias_rate; };
static_assert(sizeof(Recipe)==24 && sizeof(Rate)==28,"rate ABI");
static_assert(sizeof(StepControl)==48,"step control ABI");
K write_step_ctrl(StepControl *ctrl, double lr, double taper, Rate common, float bias_rate) {
    ctrl->lr=lr;
    ctrl->taper=taper;
    ctrl->common=common;
    ctrl->bias_rate=bias_rate;
}
K set_rates(const Recipe *recipes, Rate *rates, int n, const StepControl *ctrl) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Recipe r=recipes[i];
    Rate common=ctrl->common;
    common.lr=float(ctrl->lr*(r.start+ctrl->taper*(r.end-r.start)));
    common.wd*=float(r.wd);
    rates[i]=common;
}
// An explicit count is an activity mask. Burn's E4 then normalizes the
// gradient norm by the active mean within each salted slice.
K mask_engram(const float *grad,const float *hits,float *masked,int n,int cols){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)masked[i]=hits[i/cols]>0.f?grad[i]:0.f;
}
// Publish all ZClip words together only after the checked reduction succeeds.
K commit_zclip(unsigned *dst,const unsigned *src,const unsigned *flag){
    if(!flag[0])dst[threadIdx.x]=src[threadIdx.x];
}
using BF=unsigned short;
D BF bf(float x) {
    unsigned v=__float_as_uint(x);
    return (v&0x7fffffffu)>0x7f800000u ? 0x7fc0u : (v+0x7fffu+((v>>16)&1u))>>16;
}
// Match the wave32 reduction tree of sq_norm, sum_rows and mhc_rownorm_softcap.
D float wave_sum(float x){
    for(int s=16;s;s>>=1)x+=__shfl_xor(x,s,32);
    return x;
}
D float sum256(float x){
    __shared__ float part[8];
    int lane=threadIdx.x&31;
    x=wave_sum(x);
    if(!lane)part[threadIdx.x/32]=x;
    __syncthreads();
    float y=wave_sum(lane<8?part[lane]:0.f);
    __syncthreads();
    return y;
}
// All threads in a block select the same contiguous span.
template<class T> D T span(const T *table,int count){
    int lo=0,hi=count;
    while(lo+1<hi){
        int mid=lo+(hi-lo)/2;
        if(table[mid].first<=blockIdx.x)lo=mid;else hi=mid;
    }
    return table[lo];
}
struct GradSpan { const float *g; unsigned first,blocks,n; int bucket; };
struct Total { float value; int bucket; };
static_assert(sizeof(GradSpan)==24 && sizeof(Total)==8,"scan ABI");
struct alignas(16) Quad { float x,y,z,w; };
// Bucketed inputs already propagate NaN/Inf through their squared norms.
// For unbucketed inputs test only the exponent, so finite FLT_MAX is valid.
K check_many_grads_finite(const GradSpan *table,int count,float *part){
    GradSpan p=span(table,count);
    unsigned i=(blockIdx.x-p.first)*256+threadIdx.x,step=p.blocks*256;
    float z=0.f;
    bool packed=!(p.n&3u) && !(reinterpret_cast<unsigned long long>(p.g)&15u);
    if(p.bucket<0){
        unsigned bad=0;
        if(packed){
            for(;i<p.n/4;i+=step){
                Quad v=reinterpret_cast<const Quad*>(p.g)[i];
                bad|=!isfinite(v.x)|!isfinite(v.y)|!isfinite(v.z)|!isfinite(v.w);
            }
        }else for(;i<p.n;i+=step)bad|=!isfinite(p.g[i]);
        z=float(bad);
    }else if(packed){
        Quad a={};
        for(;i<p.n/4;i+=step){
            Quad v=reinterpret_cast<const Quad*>(p.g)[i];
            a.x+=v.x*v.x;a.y+=v.y*v.y;a.z+=v.z*v.z;a.w+=v.w*v.w;
        }
        z=(a.x+a.z)+(a.y+a.w);
    }else for(;i<p.n;i+=step)z+=p.g[i]*p.g[i];
    z=sum256(z);
    if(!threadIdx.x)part[blockIdx.x]=z;
}
K grad_totals(const GradSpan *table,const float *part,Total *totals){
    GradSpan p=table[blockIdx.x];
    float z=0.f;
    for(unsigned i=threadIdx.x;i<p.blocks;i+=256)z+=part[p.first+i];
    z=sum256(z);
    if(!threadIdx.x)totals[blockIdx.x]={z,p.bucket};
}
// One writer per bucket, in registry order. The fifth writer publishes
// the unbucketed flag. Checked ZClip then also rejects overflowing norms.
K prepare_clip(const Total *totals,unsigned count,unsigned *flag,
               const unsigned *clip,unsigned *work,int mask){
    __shared__ Total tile[256];
    unsigned t=threadIdx.x;
    if(mask && t>=4 && t<28)work[t]=clip[t];
    float z=0.f;
    for(unsigned base=0;base<count;base+=256){
        if(base+t<count)tile[t]=totals[base+t];
        __syncthreads();
        if(t<=4)for(unsigned j=0;j<256 && base+j<count;j++)
            if(tile[j].bucket==(t==4?-1:int(t)))z+=tile[j].value;
        __syncthreads();
    }
    if(t==4)*flag=z!=0.f;
    if(mask && t<4)reinterpret_cast<float*>(work)[t]=z;
}
struct AdamSpan {
    float *w; const float *g; BF *shadow; unsigned long long state;
    unsigned first,n,rate; int bucket;
};
struct CapSpan { float *w; BF *shadow; unsigned first; int cols; };
static_assert(sizeof(AdamSpan)==48 && sizeof(CapSpan)==24,"Adam ABI");
K adam_many(const AdamSpan *table,int count,float *base,const Rate *rates,
            const float *scale,const unsigned *flag){
    if(*flag)return;
    AdamSpan p=span(table,count);
    unsigned i=(blockIdx.x-p.first)*256+threadIdx.x;
    if(i>=p.n)return;
    float *m=base+p.state,*v=m+((p.n+63u)&~63u);
    Rate a=rates[p.rate];
    float grad=p.g[i]*(p.bucket<0?1.f:scale[p.bucket]);
    float mn=m[i]*a.b1+grad*(1.f-a.b1),vn=v[i]*a.b2+grad*grad*(1.f-a.b2);
    float w=p.w[i],wi=a.wd>0?w*(1.f-a.lr*a.wd):w;
    float next=wi-(mn/a.bc1/(sqrtf(fmaxf(0.f,vn/a.bc2))+a.eps))*a.lr;
    m[i]=mn;v[i]=vn;p.w[i]=next;
    if(p.shadow)p.shadow[i]=bf(next);
}
// Negative cols encodes an identity vector. Positive cols is one mHC row.
K cap_many(const CapSpan *table,int count,const StepControl *ctrl,const unsigned *flag){
    if(*flag)return;
    CapSpan p=span(table,count);
    float lr=ctrl->common.lr;
    unsigned row=blockIdx.x-p.first,t=threadIdx.x;
    if(p.cols<0){
        unsigned i=row*256+t;
        if(i>=unsigned(-p.cols))return;
        float w=p.w[i];
        if(w>2.5f)w-=(w-2.5f)*(.004f*lr);
        p.w[i]=w;
        if(p.shadow)p.shadow[i]=bf(w);
        return;
    }
    unsigned c=p.cols,base=row*c;
    float nr=0.f;
    if(lr>0.f){
        float sq=0.f;
        for(unsigned j=t;j<c;j+=256)sq+=p.w[base+j]*p.w[base+j];
        nr=fmaxf(sqrtf(sum256(sq)),1e-8f);
    }
    float shrink=nr>.50f?fmaxf(0.f,1.f-(1.f/nr)*.50f):0.f,alpha=.005f*lr;
    for(unsigned j=t;j<c;j+=256){
        float w=p.w[base+j];
        if(nr>.50f)w-=w*shrink*alpha;
        p.w[base+j]=w;
        if(p.shadow)p.shadow[base+j]=bf(w);
    }
}
"#;

#[repr(C)]
struct StepControl {
    lr: f64,
    taper: f64,
    common: AdamRate, // lr is the control LR, wd is the step's decay scale.
    bias_rate: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Recipe {
    start: f64,
    end: f64,
    wd: f64,
}

impl Recipe {
    fn new(group: &str, start: f64, wd: f32) -> Self {
        let end = match group {
            "canon" => 2.5,
            "control" | "control_vec" => 1.5,
            _ => start,
        };
        Self {
            start,
            end,
            wd: wd as f64,
        }
    }
}

// Only compiled when an option needs a variant absent from MoeCeOptimKernels.
const VARIANTS: &str = r#"
D float fp(BF x){return __uint_as_float(unsigned(x)<<16);}
D float reduce(float x){
    __shared__ float part[256];
    int t=threadIdx.x;
    part[t]=x;
    __syncthreads();
    for(int s=128;s;s>>=1){
        if(t<s)part[t]+=part[t+s];
        __syncthreads();
    }
    float total=part[0];
    __syncthreads();
    return total;
}
D int oriented(int i,int r,int c){return r>c?(i%c)*r+i/c:i;}

// Adaptive five-round quintic. Each block owns one matrix during reductions.
K polar_init5(const float *u,BF *x,int r,int c){
    int n=r*c, base=blockIdx.x*n;
    float sum=0;
    for(int i=threadIdx.x;i<n;i+=256)sum+=u[base+i]*u[base+i];
    float den=fmaxf(1e-7f,sqrtf(reduce(sum)));
    for(int i=threadIdx.x;i<n;i+=256)x[base+oriented(i,r,c)]=bf(u[base+i]/den);
}
K polar_poly5(BF *gram,const BF *square,BF *x,float *alpha,int k,int size,int step){
    int n=k*k, base=blockIdx.x*n;
    float scale=1.f, mix=1.f;
    if(step==0){
        float z=0;
        for(int i=threadIdx.x;i<n;i+=256){float v=fp(square[base+i]);z+=v*v;}
        scale=.97f*powf(fmaxf(sqrtf(reduce(z)),1e-12f),-.25f);
        for(int i=threadIdx.x;i<size;i+=256){
            int j=blockIdx.x*size+i;
            x[j]=bf(fp(x[j])*scale);
        }
    }else if(step>=3){
        float trace=0;
        for(int i=threadIdx.x;i<k;i+=256)trace+=fp(gram[base+i*(k+1)]);
        mix=fminf(1.f,fmaxf(0.f,(.80f-reduce(trace)/k)/.30f));
    }
    if(!threadIdx.x)alpha[blockIdx.x]=1.875f+mix*(3.4445f-1.875f);
    float s2=scale*scale;
    float b=s2*(-1.25f+mix*(-4.775f+1.25f));
    float c=s2*s2*(.375f+mix*(2.0315f-.375f));
    for(int i=threadIdx.x;i<n;i+=256){
        int j=base+i;
        gram[j]=bf(b*fp(gram[j])+c*fp(square[j]));
    }
}
K polar_add5(BF *x,const BF *y,const float *alpha,int size,int n){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n)x[i]=bf(alpha[i/size]*fp(x[i])+fp(y[i]));
}

// The standard fused op fixes row beta at .95. Support overrides without
// changing the public kernel module or introducing a master/shadow copy pass.
K custom_rows(float *w,BF *shadow,const BF *x,float *ema,float *inv,
                 int r,int c,float beta,const Rate *rate,float wd,const unsigned *flag){
    if(flag[0])return;
    float lr=rate->lr;
    int t=threadIdx.x, base=blockIdx.x*r*c;
    float a=0,b=0;
    for(int row=t;row<r;row+=256){
        int j=blockIdx.x*r+row;
        float z=0;
        for(int col=0;col<c;col++){
            float v=fp(x[base+oriented(row*c+col,r,c)]);
            z+=v*v;
        }
        z/=c;
        ema[j]+=(z-ema[j])*(1.f-beta);
        float f=1.f/(sqrtf(fmaxf(0.f,ema[j]))+1e-8f);
        inv[j]=f;
        a+=z;b+=z*(f*f);
    }
    a=reduce(a);b=reduce(b);
    float ratio=sqrtf(a/fmaxf(1e-30f,b));
    for(int i=t;i<r*c;i+=256){
        int j=base+i;
        float u=fp(x[base+oriented(i,r,c)])*(inv[j/c]*ratio);
        float v=w[j];
        v=v-(u*v>0?v:0.f)*(lr*wd)-lr*u;
        w[j]=v;
        if(shadow)shadow[j]=bf(v);
    }
}

// Generic table path for explicit hit counters, nonstandard slice counts,
// disabled D1/E4 or a nonstandard momentum coefficient.
struct Tab {
    const float *g;float *mom,*a,*b,*snr,*w;
    BF *shadow;const float *rate,*scale;
    int rows,cols,bos,bucket;float wd;
};
static_assert(sizeof(Tab)==96,"table ABI");
K table_rho(Tab p,const float *hits){
    int row=blockIdx.x;
    float z=0,scale=p.scale?p.scale[p.bucket]:1.f;
    for(int j=threadIdx.x;j<p.cols;j+=256){
        float x=p.g[row*p.cols+j]*scale;
        z+=x*x;
    }
    z=reduce(z);
    if(!threadIdx.x)p.snr[row]=hits && hits[row]<=0.f?0.f:sqrtf(z);
}
K table_snr(Tab p){
    int len=p.rows/gridDim.x,base=blockIdx.x*len;
    float sum=0,count=0;
    for(int j=threadIdx.x;j<len;j+=256){
        int i=base+j;
        if(i==p.bos)continue;
        float v=p.snr[i];
        sum+=v;count+=p.bos>=0 || v>0.f;
    }
    sum=reduce(sum);count=reduce(count);
    float tau=.25f*fmaxf(sum/fmaxf(1.f,count),1e-8f);
    for(int j=threadIdx.x;j<len;j+=256){
        int i=base+j;
        float v=p.snr[i];
        p.snr[i]=i==p.bos?1.f:v/(v+tau);
    }
}
K table_commit(Tab p,const float *u,int guarded,const unsigned *flag){
    if(flag[0])return;
    int col=blockIdx.x;
    float rate=*p.rate,center=0,relax=0;
    if(guarded && p.bos>=0){
        float old=0,next=0;
        for(int r=threadIdx.x;r<p.rows;r+=256)if(r!=p.bos){
            int i=r*p.cols+col;
            old+=p.w[i];next+=p.w[i]-rate*u[i];
        }
        old=reduce(old)/(p.rows-1);
        next=reduce(next)/(p.rows-1);
        center=next-old;relax=old*(.1f*rate);
    }
    for(int r=threadIdx.x;r<p.rows;r+=256){
        int i=r*p.cols+col;
        float z;
        if(guarded && p.bos<0){
            float f=p.snr[r];
            z=p.w[i]*(1.f-rate*p.wd*(1.f-.85f*f))-rate*(f>0?u[i]:0.f);
        }else{
            z=p.w[i]-rate*u[i];
            if(r!=p.bos)z=z-center-relax;
        }
        p.w[i]=z;
        if(p.shadow)p.shadow[i]=bf(z);
    }
}
"#;

fn compile(
    hip: &Arc<HipRuntime>,
    compiler: &HiprtcCompiler,
    arch: &str,
    name: &str,
    src: &str,
) -> Result<HipModule, String> {
    let target = format!("--offload-arch={arch}");
    let code = compiler.compile_cached(
        Path::new(".hip_cache"),
        name,
        src,
        &[&target, "-O3", "-std=c++17"],
    )?;
    hip.load_module_data(&code)
}

fn arg<T>(x: &T) -> *mut c_void {
    std::ptr::from_ref(x).cast_mut().cast()
}

macro_rules! launch {
    ($f:expr,$stream:expr,$grid:expr,$threads:expr,$($arg:expr),+ $(,)?)=>{
        $f.launch([$grid as u32,1,1],[$threads,1,1],0,$stream,&mut [$(arg(&$arg)),+])
    };
}

struct Variants {
    init: HipFunction,
    poly: HipFunction,
    add: HipFunction,
    rows: HipFunction,
    rho: HipFunction,
    snr: HipFunction,
    commit: HipFunction,
}

impl Variants {
    fn new(m: &HipModule) -> Result<Self, String> {
        Ok(Self {
            init: m.function("polar_init5")?,
            poly: m.function("polar_poly5")?,
            add: m.function("polar_add5")?,
            rows: m.function("custom_rows")?,
            rho: m.function("table_rho")?,
            snr: m.function("table_snr")?,
            commit: m.function("table_commit")?,
        })
    }

    fn polar5(
        &self,
        stream: &HipStream,
        blas: &RocblasHandle,
        tile: Tile,
        u: *const f32,
        p: PolarBuffers,
    ) -> Result<(), String> {
        let Tile {
            batch,
            rows: r,
            cols: c,
            ..
        } = tile;
        let k = r.min(c);
        let long = r.max(c);
        let size = r * c;
        let gemm = |n: i32, inner: i32, tr: bool, a: *mut u16, b: *mut u16, out: *mut u16| unsafe {
            blas.gemm_strided_batched_row_major(
                batch,
                k,
                n,
                inner,
                false,
                tr,
                1.0,
                a.cast(),
                (k * inner) as i64,
                b.cast(),
                (inner * n) as i64,
                0.0,
                out.cast(),
                (k * n) as i64,
                out.cast(),
                (k * n) as i64,
                RocblasDatatype::Bf16,
            )
        };
        // SAFETY: all strides refer to disjoint regions of this tile's workspace.
        unsafe {
            launch!(self.init, stream, batch, 256, u, p.x, r, c)?;
            for step in 0..5i32 {
                gemm(k, long, true, p.x, p.x, p.gram)?;
                gemm(k, k, false, p.gram, p.gram, p.square)?;
                launch!(
                    self.poly, stream, batch, 256, p.gram, p.square, p.x, p.scale, k, size, step
                )?;
                gemm(long, k, false, p.gram, p.x, p.product)?;
                launch!(
                    self.add,
                    stream,
                    ((batch * size) as u32).div_ceil(256),
                    256,
                    p.x,
                    p.product,
                    p.scale,
                    size,
                    batch * size
                )?;
            }
        }
        Ok(())
    }
}

// Byte offsets are computed before allocating the single arena. Scratch is
// reused in stream order, even when the largest tile and largest Gram differ.
fn aligned(n: usize) -> usize {
    n.next_multiple_of(256)
}

#[derive(Clone, Copy, Debug)]
struct Tile {
    batch: i32,
    rows: i32,
    cols: i32,
    row_offset: usize,
    rate: usize,
}

impl Tile {
    fn polar_shape(self) -> (i32, i32, i32) {
        (
            self.batch,
            self.rows.min(self.cols),
            self.rows.max(self.cols),
        )
    }

    fn workspace(self, base: *mut u8) -> (usize, *mut f32, PolarBuffers) {
        let (b, r, c) = (self.batch as usize, self.rows as usize, self.cols as usize);
        let mut bytes = 0;
        let mut take = |len| {
            let ptr = base.wrapping_add(bytes);
            bytes += aligned(len);
            ptr
        };
        let n = b * r * c;
        let sq = b * r.min(c).pow(2);
        // After the initial cast, U is dead. Reuse it for Gram and square.
        // Each polynomial consumes square before the product GEMM overwrites
        // that region. This holds for both polar variants, including tuning.
        let x = take(2 * n).cast();
        let u = take((aligned(2 * n) + aligned(2 * sq)).max(4 * n));
        let p = PolarBuffers {
            x,
            product: u.cast(),
            gram: u.wrapping_add(aligned(2 * n)).cast(),
            square: u.cast(),
            scale: take(4 * b).cast(),
            energy: take(4 * b * r).cast(),
        };
        (bytes, u.cast(), p)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Softcap {
    IdentityLogit,
    MhcRows { rows: i32, cols: i32 },
}

impl Softcap {
    fn for_adam(p: &ParamEntry) -> Result<Option<Self>, String> {
        let mut parts = p.name.split('.');
        match (parts.next(), parts.next(), parts.next()) {
            (Some("depth"), Some(_), Some("identity_logit")) if parts.next().is_none() => {
                Ok(Some(Self::IdentityLogit))
            }
            (Some("layers"), Some(_), Some("hc"))
                if parts.next().is_some() && parts.eq(["proj", "weight"]) =>
            {
                let &[rows, cols] = p.shape.as_slice() else {
                    return Err("Expected a matrix for mHC projection".into());
                };
                Ok(Some(Self::MhcRows {
                    rows: rows as i32,
                    cols: cols as i32,
                }))
            }
            _ => Ok(None),
        }
    }
}

enum Update {
    Adam {
        rate: usize,
        softcap: Option<Softcap>,
    },
    Muon {
        tiles: Vec<Tile>,
        wd: f32,
    },
    Table {
        rate: usize,
        rows: i32,
        cols: i32,
        bos: i32,
        slices: i32,
        wd: f32,
        guarded: bool,
        generic: bool,
        hits: *const f32,
    },
}

struct Group {
    w: *mut f32,
    shadow: *mut u16,
    grad: *const f32,
    n: i32,
    bucket: Option<ZClipBucket>,
    state: usize,
    update: Update,
}

const POLAR_BUDGET: usize = 128 << 20;

struct PolarBatch {
    shape: Tile,
    // Group index, original E5 tile, first matrix in the packed batch.
    members: Vec<(usize, Tile, usize)>,
}

fn polar_batches(groups: &[Group]) -> Vec<PolarBatch> {
    let mut batches: Vec<PolarBatch> = Vec::new();
    for (index, g) in groups.iter().enumerate() {
        let Update::Muon { tiles, .. } = &g.update else {
            continue;
        };
        for &tile in tiles {
            // Keep each bank intact. An oversized standalone bank still
            // works, but never grows beyond its original workspace.
            let slot = batches.iter_mut().rev().find(|b| {
                let t = b.shape;
                if (t.rows, t.cols) != (tile.rows, tile.cols) {
                    return false;
                }
                let Some(batch) = t.batch.checked_add(tile.batch) else {
                    return false;
                };
                (Tile { batch, ..t }).workspace(null_mut()).0 <= POLAR_BUDGET
            });
            if let Some(b) = slot {
                b.members.push((index, tile, b.shape.batch as usize));
                b.shape.batch += tile.batch;
            } else {
                batches.push(PolarBatch {
                    shape: tile,
                    members: vec![(index, tile, 0)],
                });
            }
        }
    }
    batches
}

fn unique_polar_tiles(batches: &[PolarBatch]) -> impl Iterator<Item = Tile> + '_ {
    let mut seen = HashSet::new();
    batches
        .iter()
        .map(|b| b.shape)
        .filter(move |tile| seen.insert(tile.polar_shape()))
}

#[repr(C)]
struct GradSpan {
    grad: *const f32,
    first: u32,
    blocks: u32,
    n: u32,
    bucket: i32,
}

#[repr(C)]
struct AdamSpan {
    w: *mut f32,
    grad: *const f32,
    shadow: *mut u16,
    state_words: u64,
    first: u32,
    n: u32,
    rate: u32,
    bucket: i32,
}

#[repr(C)]
struct CapSpan {
    w: *mut f32,
    shadow: *mut u16,
    first: u32,
    cols: i32,
}

#[repr(C)]
struct Router {
    bias: *mut c_void,
    ema: *mut c_void,
    counts: *mut c_void,
    experts: i32,
    pad: i32,
}

#[derive(Default)]
struct Grid {
    blocks: u32,
    count: i32,
}

impl Grid {
    fn append(&mut self, blocks: u32) -> Result<u32, String> {
        let first = self.blocks;
        self.blocks = first
            .checked_add(blocks)
            .filter(|&n| n <= i32::MAX as u32)
            .ok_or("Optimizer grid overflow")?;
        self.count += 1;
        Ok(first)
    }
}

#[derive(Default)]
struct Plan {
    groups: Vec<Group>,
    batches: Vec<PolarBatch>,
    grads: Vec<GradSpan>,
    adam: Vec<AdamSpan>,
    caps: Vec<CapSpan>,
    scan_grid: Grid,
    adam_grid: Grid,
    cap_grid: Grid,
    recipes: Vec<Recipe>,
    mask: i32,
    persistent: usize,
    scratch: usize,
    variants: bool,
}

impl Plan {
    fn build(
        cfg: &KoraConfig,
        opt: &Optim510MConfig,
        params: &[ParamEntry],
    ) -> Result<Self, String> {
        opt.validate()?;
        let mut plan = Self::default();
        for p in params {
            plan.push(p, cfg, opt)
                .map_err(|why| format!("{}: {why}", p.name))?;
        }
        if plan.recipes.len() > i32::MAX as usize {
            return Err("Too many optimizer groups".into());
        }
        plan.batches = polar_batches(&plan.groups);
        for b in &plan.batches {
            plan.scratch = plan.scratch.max(b.shape.workspace(null_mut()).0);
        }
        plan.build_grids()?;
        Ok(plan)
    }

    fn build_grids(&mut self) -> Result<(), String> {
        for g in &self.groups {
            let n = g.n as u32;
            let bucket = g.bucket.map_or(-1, |b| b as i32);
            let pack = if n.is_multiple_of(4) && g.grad.addr() & 15 == 0 {
                4
            } else {
                1
            };
            // Preserve the original sq_norm block count and grid stride.
            let blocks = (n / pack).div_ceil(256).min(1024);
            self.grads.push(GradSpan {
                grad: g.grad,
                first: self.scan_grid.append(blocks)?,
                blocks,
                n,
                bucket,
            });
            if let Update::Adam { rate, softcap } = g.update {
                self.adam.push(AdamSpan {
                    w: g.w,
                    grad: g.grad,
                    shadow: if softcap.is_some() {
                        null_mut()
                    } else {
                        g.shadow
                    },
                    state_words: (g.state / 4) as u64,
                    first: self.adam_grid.append(n.div_ceil(256))?,
                    n,
                    rate: rate as u32,
                    bucket,
                });
                if let Some(cap) = softcap {
                    let (blocks, cols) = match cap {
                        Softcap::IdentityLogit => (n.div_ceil(256), -g.n),
                        Softcap::MhcRows { rows, cols } => (rows as u32, cols),
                    };
                    self.caps.push(CapSpan {
                        w: g.w,
                        shadow: g.shadow,
                        first: self.cap_grid.append(blocks)?,
                        cols,
                    });
                }
            }
        }
        let partials = aligned(4 * self.scan_grid.blocks as usize);
        self.scratch = self.scratch.max(partials + aligned(8 * self.groups.len()));
        Ok(())
    }

    fn rate(&mut self, group: &str, mult: f64, wd: f32) -> Result<usize, String> {
        if !mult.is_finite() || mult < 0.0 || !wd.is_finite() || wd < 0.0 {
            return Err("Invalid group multiplier or decay".into());
        }
        let idx = self.recipes.len();
        self.recipes.push(Recipe::new(group, mult, wd));
        Ok(idx)
    }

    fn push(
        &mut self,
        p: &ParamEntry,
        cfg: &KoraConfig,
        opt: &Optim510MConfig,
    ) -> Result<(), String> {
        let n = p.numel;
        if n == 0
            || n > i32::MAX as usize - 262_144
            || p.shape.iter().try_fold(1usize, |x, &y| x.checked_mul(y)) != Some(n)
        {
            return Err("Invalid shape or HIP index overflow".into());
        }
        if p.fp32_ptr.is_null() || p.grad_ptr.is_null() || p.fp32_ptr == p.grad_ptr {
            return Err("Expected distinct master and gradient pointers".into());
        }
        let bucket = p.zclip_bucket.filter(|_| opt.enable_zclip4);
        if let Some(b) = bucket {
            self.mask |= 1 << (b as usize);
        }
        let mut extra = 0;
        let update = match &p.role {
            ParamRole::AdamW { group, mult, wd } => {
                extra = aligned(4 * n);
                Update::Adam {
                    rate: self.rate(group, *mult, *wd)?,
                    softcap: Softcap::for_adam(p)?,
                }
            }
            ParamRole::NorMuon2D {
                out_dim, in_dim, ..
            }
            | ParamRole::NorMuon3D {
                out_dim, in_dim, ..
            } => {
                let (banks, split, mult, wd) = match &p.role {
                    ParamRole::NorMuon2D {
                        split, mult, wd, ..
                    } if p.shape == [*out_dim, *in_dim] => (1, split.as_slice(), *mult, *wd),
                    ParamRole::NorMuon3D {
                        experts, mult, wd, ..
                    } if p.shape == [*experts, *out_dim, *in_dim] => {
                        (*experts, &[][..], *mult, *wd)
                    }
                    _ => return Err("NorMuon dimensions disagree with shape".into()),
                };
                let unsplit = [(banks, *out_dim, *in_dim)];
                let split = if split.is_empty() {
                    &unsplit[..]
                } else {
                    split
                };
                let total_rows = n / in_dim;
                let mut row_offset = 0;
                let mut tiles = Vec::with_capacity(split.len());
                for &(copies, r, c) in split {
                    if copies == 0
                        || r == 0
                        || c != *in_dim
                        || copies > (total_rows - row_offset) / r
                    {
                        return Err("Invalid E5 head split".into());
                    }
                    // Only the standard fused update adds a per-tile aspect
                    // factor. custom_rows takes the full group rate directly.
                    let tile_mult = if opt.muon_row_beta == 0.95 {
                        mult / f64::from((r as f32 / c as f32).max(1.0).sqrt())
                    } else {
                        mult
                    };
                    let rate = self.rate("muon", tile_mult, wd)?;
                    let tile = Tile {
                        batch: copies as i32,
                        rows: r as i32,
                        cols: c as i32,
                        row_offset,
                        rate,
                    };
                    tiles.push(tile);
                    row_offset += copies * r;
                }
                if row_offset != total_rows {
                    return Err("Incomplete E5 head split".into());
                }
                extra = aligned(4 * total_rows);
                self.variants |= !opt.polar_express || opt.muon_row_beta != 0.95;
                Update::Muon { tiles, wd }
            }
            ParamRole::Sinkhorn {
                is_vocab,
                e4_wd,
                mult,
            } => {
                let (rows, cols) = match *p.shape.as_slice() {
                    [r, c] => (r, c),
                    [s, r, c] if !is_vocab && (p.engram_slices == 0 || p.engram_slices == s) => {
                        (s * r, c)
                    }
                    _ => return Err("Invalid Sinkhorn table dimensions".into()),
                };
                let (bos, slices, guarded, hits) = if *is_vocab {
                    let bos = p.bos_row.unwrap_or(cfg.bos_id as usize);
                    if rows < 2 || bos >= rows {
                        return Err("Invalid vocabulary BOS row".into());
                    }
                    (bos as i32, 1, opt.enable_d1_sinkhorn, null::<f32>())
                } else {
                    let slices = if p.engram_slices != 0 {
                        p.engram_slices
                    } else if p.shape.len() == 3 {
                        p.shape[0]
                    } else {
                        4
                    };
                    if opt.enable_e4_hashguard && !rows.is_multiple_of(slices) {
                        return Err("Engram rows must divide into equal slices".into());
                    }
                    (
                        -1,
                        slices,
                        opt.enable_e4_hashguard,
                        p.engram_hits_ptr.cast(),
                    )
                };
                let generic = !guarded || opt.muon_beta != 0.95 || (!is_vocab && slices != 4);
                self.variants |= generic;
                // The normal four-slice path reconstructs the lookahead in
                // registers. Explicit hit counts need just one masked input.
                let matrices = if generic {
                    2
                } else {
                    usize::from(!hits.is_null())
                };
                let scratch = 2 * aligned(4 * rows) + aligned(4 * cols) + matrices * aligned(4 * n);
                self.scratch = self.scratch.max(scratch);
                Update::Table {
                    rate: self.rate("sink", *mult * SINK_GAMMA, *e4_wd)?,
                    rows: rows as i32,
                    cols: cols as i32,
                    bos,
                    slices: slices as i32,
                    wd: *e4_wd,
                    guarded,
                    generic,
                    hits,
                }
            }
        };
        let state = self.persistent;
        self.persistent = state
            .checked_add(aligned(4 * n) + extra)
            .ok_or("Optimizer arena overflow")?;
        self.groups.push(Group {
            w: p.fp32_ptr.cast(),
            shadow: p.bf16_ptr.cast(),
            grad: p.grad_ptr.cast(),
            n: n as i32,
            bucket,
            state,
            update,
        });
        Ok(())
    }

    fn layout(&self, routers: usize) -> Result<Layout, String> {
        if routers > i32::MAX as usize {
            return Err("Too many routers".into());
        }
        let mut bytes = self.persistent;
        let mut take = |n: usize| -> Result<usize, String> {
            let offset = bytes;
            bytes = bytes
                .checked_add(aligned(n))
                .ok_or("Optimizer layout overflow")?;
            Ok(offset)
        };
        let clip = take(if self.mask != 0 {
            size_of::<ZClip4>()
        } else {
            0
        })?;
        let nonfinite_flag = take(size_of::<u32>())?;
        let clip_work = take(if self.mask != 0 {
            size_of::<ZClip4>()
        } else {
            0
        })?;
        let scratch = take(self.scratch)?;
        let rates = take(self.recipes.len() * size_of::<AdamRate>())?;
        let recipes = take(self.recipes.len() * size_of::<Recipe>())?;
        let step_ctrl = take(size_of::<StepControl>())?;
        let grads = take(size_of_val(self.grads.as_slice()))?;
        let adam = take(size_of_val(self.adam.as_slice()))?;
        let caps = take(size_of_val(self.caps.as_slice()))?;
        let routers = take(routers * size_of::<Router>())?;
        Ok(Layout {
            grads,
            adam,
            caps,
            routers,
            step_ctrl,
            clip,
            nonfinite_flag,
            clip_work,
            scratch,
            rates,
            recipes,
            bytes: bytes.max(256),
        })
    }
}

struct Layout {
    grads: usize,
    adam: usize,
    caps: usize,
    routers: usize,
    step_ctrl: usize,
    clip: usize,
    nonfinite_flag: usize,
    clip_work: usize,
    scratch: usize,
    rates: usize,
    recipes: usize,
    bytes: usize,
}

pub struct Optim510MHip {
    // Drop the executable before its referenced modules and arena.
    opt_graph: Option<(u32, HipGraphExec)>,
    opt: Optim510MConfig,
    groups: Vec<Group>,
    batches: Vec<PolarBatch>,
    routers: *const Router,
    router_count: u32,
    grads: *const GradSpan,
    adam: *const AdamSpan,
    caps: *const CapSpan,
    scan_grid: Grid,
    adam_grid: Grid,
    cap_grid: Grid,
    mask: i32,
    hip: Arc<HipRuntime>,
    ops: MoeCeOptimKernels,
    blas: Arc<RocblasHandle>,
    stream: *mut c_void,
    arena: GpuArena,
    base: *mut u8,
    clip: *mut ZClip4,
    nonfinite_flag: *mut u32,
    clip_work: *mut ZClip4,
    scratch: *mut u8,
    rates: *mut AdamRate,
    recipes: *const Recipe,
    rate_count: i32,
    step_ctrl: *mut StepControl,
    write_step_ctrl: HipFunction,
    set_rates: HipFunction,
    mask_engram: HipFunction,
    commit_zclip: HipFunction,
    scan: HipFunction,
    totals: HipFunction,
    prepare_clip: HipFunction,
    adam_many: HipFunction,
    cap_many: HipFunction,
    variants: Option<Variants>,
    _helpers: HipModule,
    router: HipFunction,
    _router: HipModule,
    persistent_bytes: usize,
    state_signature: u64,
    completed: usize,
}

fn fnv1a_u64(acc: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *acc ^= u64::from(b);
        *acc = acc.wrapping_mul(0x100000001b3);
    }
}

fn compute_state_signature(
    cfg: &KoraConfig,
    opt: &Optim510MConfig,
    params: &[ParamEntry],
    mask: i32,
    routers: &[MoeRouterBiasEntry],
    persistent_bytes: usize,
) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    // Execution mode and allocation addresses do not affect checkpoint math.
    fnv1a_u64(&mut h, b"kora-optim-v2-ema-softcaps");
    fnv1a_u64(&mut h, &opt.peak_lr.to_le_bytes());
    fnv1a_u64(&mut h, &SINK_GAMMA.to_le_bytes());
    for x in [
        opt.weight_decay,
        opt.beta1,
        opt.beta2,
        opt.eps,
        opt.muon_beta,
        opt.muon_row_beta,
        opt.router_bias_gamma,
        opt.router_bias_clip,
    ]
    .into_iter()
    .chain(ZCLIP_CAPS)
    {
        fnv1a_u64(&mut h, &x.to_le_bytes());
    }
    fnv1a_u64(
        &mut h,
        &[
            opt.polar_express as u8,
            opt.enable_zclip4 as u8,
            opt.enable_d1_sinkhorn as u8,
            opt.enable_e4_hashguard as u8,
        ],
    );
    fnv1a_u64(&mut h, &(params.len() as u64).to_le_bytes());
    fnv1a_u64(&mut h, &mask.to_le_bytes());
    fnv1a_u64(&mut h, &(routers.len() as u64).to_le_bytes());
    fnv1a_u64(&mut h, &(persistent_bytes as u64).to_le_bytes());
    for router in routers {
        fnv1a_u64(&mut h, &(router.layer_idx as u64).to_le_bytes());
        fnv1a_u64(&mut h, &(router.experts as u64).to_le_bytes());
    }
    for p in params {
        fnv1a_u64(&mut h, &(p.name.len() as u64).to_le_bytes());
        fnv1a_u64(&mut h, p.name.as_bytes());
        fnv1a_u64(&mut h, &(p.numel as u64).to_le_bytes());
        fnv1a_u64(&mut h, &(p.shape.len() as u64).to_le_bytes());
        for &d in &p.shape {
            fnv1a_u64(&mut h, &(d as u64).to_le_bytes());
        }
        fnv1a_u64(&mut h, &[p.zclip_bucket.map_or(u8::MAX, |b| b as u8)]);
        // Matrix dimensions are already validated against the shape by Plan.
        let (mult, wd) = match &p.role {
            ParamRole::NorMuon2D {
                split, mult, wd, ..
            } => {
                fnv1a_u64(&mut h, &[1]);
                fnv1a_u64(&mut h, &(split.len() as u64).to_le_bytes());
                for &(copies, rows, cols) in split {
                    for dim in [copies, rows, cols] {
                        fnv1a_u64(&mut h, &(dim as u64).to_le_bytes());
                    }
                }
                (mult, wd)
            }
            ParamRole::NorMuon3D { mult, wd, .. } => {
                fnv1a_u64(&mut h, &[2]);
                (mult, wd)
            }
            ParamRole::Sinkhorn {
                is_vocab,
                mult,
                e4_wd,
            } => {
                fnv1a_u64(&mut h, &[3, *is_vocab as u8]);
                if *is_vocab {
                    let bos = p.bos_row.unwrap_or(cfg.bos_id as usize);
                    fnv1a_u64(&mut h, &(bos as u64).to_le_bytes());
                } else {
                    fnv1a_u64(&mut h, &(p.engram_slices as u64).to_le_bytes());
                    fnv1a_u64(&mut h, &[p.engram_hits_ptr.is_null() as u8]);
                }
                (mult, e4_wd)
            }
            ParamRole::AdamW { group, mult, wd } => {
                fnv1a_u64(&mut h, &[4]);
                fnv1a_u64(&mut h, &(group.len() as u64).to_le_bytes());
                fnv1a_u64(&mut h, group.as_bytes());
                (mult, wd)
            }
        };
        fnv1a_u64(&mut h, &mult.to_le_bytes());
        fnv1a_u64(&mut h, &wd.to_le_bytes());
    }
    h
}

impl Optim510MHip {
    /// The caller owns all model pointers and must keep them allocated, with
    /// non-overlapping writable regions, for the optimizer's full lifetime.
    /// Keep the shared rocBLAS handle bound to this stream in host scalar mode.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &KoraConfig,
        opt_cfg: Optim510MConfig,
        params: &[ParamEntry],
        moe_biases: &[MoeRouterBiasEntry],
        hip: Arc<HipRuntime>,
        hiprtc: &HiprtcCompiler,
        _core: Arc<CoreKernels>,
        ops: Arc<MoeCeOptimKernels>,
        blas: Arc<RocblasHandle>,
        stream: &HipStream,
        arch: &str,
    ) -> Result<Self, String> {
        let plan = Plan::build(cfg, &opt_cfg, params)?;
        let layout = plan.layout(moe_biases.len())?;
        let mut routers = Vec::with_capacity(moe_biases.len());
        for b in moe_biases {
            if !(1..=64).contains(&b.experts)
                || b.bias_ptr.is_null()
                || b.ema_ptr.is_null()
                || b.counts_ptr.is_null()
                || b.bias_ptr == b.counts_ptr
                || b.bias_ptr == b.ema_ptr
                || b.ema_ptr == b.counts_ptr
            {
                return Err(format!("Invalid MoE bias entry for layer {}", b.layer_idx));
            }
            routers.push(Router {
                bias: b.bias_ptr,
                ema: b.ema_ptr,
                counts: b.counts_ptr,
                experts: b.experts as i32,
                pad: 0,
            });
        }
        let router_module = compile(&hip, hiprtc, arch, "optim_router.hip", ROUTER)?;
        let router = router_module.function("moe_router_bias_update_kernel")?;
        let source = if plan.variants {
            [HELPERS, VARIANTS].concat()
        } else {
            HELPERS.to_owned()
        };
        let helpers = compile(&hip, hiprtc, arch, "optim_rates.hip", &source)?;
        let write_step_ctrl = helpers.function("write_step_ctrl")?;
        let set_rates = helpers.function("set_rates")?;
        let mask_engram = helpers.function("mask_engram")?;
        let commit_zclip = helpers.function("commit_zclip")?;
        let scan = helpers.function("check_many_grads_finite")?;
        let totals = helpers.function("grad_totals")?;
        let prepare_clip = helpers.function("prepare_clip")?;
        let adam_many = helpers.function("adam_many")?;
        let cap_many = helpers.function("cap_many")?;
        let variants = if plan.variants {
            Some(Variants::new(&helpers)?)
        } else {
            None
        };
        blas.set_stream(stream)?;
        blas.set_pointer_mode(RocblasPointerMode::Host)?;
        let mut arena = GpuArena::new(&hip, layout.bytes)?;
        let base = arena.alloc_bytes(layout.bytes)?.ptr.cast::<u8>();
        let nonfinite_flag = base.wrapping_add(layout.nonfinite_flag).cast::<u32>();
        // The private view shares compiled kernels and guards every optimizer commit.
        // Its flag remains allocated for the lifetime of the graph and this view.
        let ops = unsafe { ops.with_update_nonfinite_flag(nonfinite_flag) };
        let recipes = base.wrapping_add(layout.recipes).cast::<Recipe>();
        // Copy immutable group metadata once. Only persistent state and clip
        // history need clearing. Scratch and rates are overwritten before use.
        unsafe {
            for (offset, src, bytes) in [
                (
                    layout.recipes,
                    plan.recipes.as_ptr().cast(),
                    size_of_val(plan.recipes.as_slice()),
                ),
                (
                    layout.grads,
                    plan.grads.as_ptr().cast(),
                    size_of_val(plan.grads.as_slice()),
                ),
                (
                    layout.adam,
                    plan.adam.as_ptr().cast(),
                    size_of_val(plan.adam.as_slice()),
                ),
                (
                    layout.caps,
                    plan.caps.as_ptr().cast(),
                    size_of_val(plan.caps.as_slice()),
                ),
                (
                    layout.routers,
                    routers.as_ptr().cast(),
                    size_of_val(routers.as_slice()),
                ),
            ] {
                if bytes != 0 {
                    hip.memcpy_raw(
                        base.add(offset).cast(),
                        src,
                        bytes,
                        HipMemcpyKind::HostToDevice,
                    )?;
                }
            }
            hip.memset_async_raw(base.cast(), 0, layout.scratch, stream.raw())?;
        }
        let persistent_bytes = plan.persistent;
        let state_signature = compute_state_signature(
            cfg,
            &opt_cfg,
            params,
            plan.mask,
            moe_biases,
            persistent_bytes,
        );
        let optimizer = Self {
            opt_graph: None,
            opt: opt_cfg,
            groups: plan.groups,
            batches: plan.batches,
            routers: base.wrapping_add(layout.routers).cast(),
            router_count: routers.len() as u32,
            grads: base.wrapping_add(layout.grads).cast(),
            adam: base.wrapping_add(layout.adam).cast(),
            caps: base.wrapping_add(layout.caps).cast(),
            scan_grid: plan.scan_grid,
            adam_grid: plan.adam_grid,
            cap_grid: plan.cap_grid,
            mask: plan.mask,
            hip,
            ops,
            blas,
            stream: stream.raw(),
            arena,
            base,
            clip: base.wrapping_add(layout.clip).cast(),
            nonfinite_flag,
            clip_work: base.wrapping_add(layout.clip_work).cast(),
            scratch: base.wrapping_add(layout.scratch),
            rates: base.wrapping_add(layout.rates).cast(),
            recipes,
            rate_count: plan.recipes.len() as i32,
            step_ctrl: base.wrapping_add(layout.step_ctrl).cast(),
            write_step_ctrl,
            set_rates,
            mask_engram,
            commit_zclip,
            scan,
            totals,
            prepare_clip,
            adam_many,
            cap_many,
            variants,
            _helpers: helpers,
            router,
            _router: router_module,
            persistent_bytes,
            state_signature,
            completed: 0,
        };
        optimizer.tune_polar_gemms(stream)?;
        // Stream-free telemetry and checkpoint readers may run before step one.
        stream.synchronize()?;
        Ok(optimizer)
    }

    fn tune_polar_gemms(&self, stream: &HipStream) -> Result<(), String> {
        let ty = RocblasDatatype::Bf16;
        let mut cleared = 0;
        for tile in unique_polar_tiles(&self.batches) {
            let (batch, k, long) = tile.polar_shape();
            let (bytes, _, p) = tile.workspace(self.scratch);
            // Both polar variants use these packed strides and in-place C/D.
            for (n, inner, tb, a, b, out) in [
                (k, long, true, p.x, p.x, p.gram),
                (k, k, false, p.gram, p.gram, p.square),
                (long, k, false, p.gram, p.x, p.product),
            ] {
                if !self
                    .blas
                    .needs_bf16_tuning(Some(batch), k, n, inner, false, tb)
                {
                    continue;
                }
                let (sa, sb, sd) = (i64::from(k * inner), i64::from(inner * n), i64::from(k * n));
                // SAFETY: the plan reserved the largest tile. Inputs and output
                // are disjoint, and zero times zero with beta=0 stays zero as
                // later tiles reuse this scratch. Cache hits need no memset.
                unsafe {
                    if bytes > cleared {
                        self.hip.memset_async_raw(
                            self.scratch.add(cleared).cast(),
                            0,
                            bytes - cleared,
                            stream.raw(),
                        )?;
                        cleared = bytes;
                    }
                    self.blas.tune_gemm_strided_batched_row_major_ex(
                        &self.hip,
                        stream,
                        batch,
                        k,
                        n,
                        inner,
                        false,
                        tb,
                        1.0,
                        a.cast(),
                        ty,
                        sa,
                        b.cast(),
                        ty,
                        sb,
                        0.0,
                        out.cast(),
                        ty,
                        sd,
                        out.cast(),
                        ty,
                        sd,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub fn state_vram_bytes(&self) -> usize {
        self.arena.capacity()
    }
    pub fn step_count(&self) -> usize {
        self.completed
    }

    pub fn set_use_graph(&mut self, enabled: bool) {
        self.opt.set_use_graph(enabled);
        if !enabled {
            self.opt_graph = None;
        }
    }

    pub fn last_step_nonfinite(&self, stream: &HipStream) -> Result<bool, String> {
        if stream.raw() != self.stream {
            return Err("Optimizer stream changed".into());
        }
        stream.synchronize()?;
        let mut flag = 0u32;
        // SAFETY: the arena owns this word and the bound stream is idle.
        unsafe {
            self.hip.memcpy_raw(
                std::ptr::from_mut(&mut flag).cast(),
                self.nonfinite_flag.cast(),
                size_of::<u32>(),
                HipMemcpyKind::DeviceToHost,
            )?;
        }
        Ok(flag != 0)
    }

    /// The device ABI stores the cumulative fire counts as FP32 values.
    pub fn read_zclip_fires(&self) -> Result<[u32; 4], String> {
        if self.mask == 0 {
            return Ok([0; 4]);
        }
        let mut fires = [0.0f32; 4];
        // SAFETY: construction, restore and step all finish their state writes
        // before returning. ZClip4 is repr(C) and fires is four contiguous words.
        unsafe {
            self.hip.memcpy_raw(
                fires.as_mut_ptr().cast(),
                self.clip
                    .byte_add(std::mem::offset_of!(ZClip4, fires))
                    .cast(),
                size_of::<[f32; 4]>(),
                HipMemcpyKind::DeviceToHost,
            )?;
        }
        Ok(fires.map(|v| v as u32))
    }

    pub fn save_state_atomic_sha256(&self, path: &Path) -> Result<String, String> {
        self.state_kbin()?.write_atomic_and_sha256(path)
    }

    pub fn save_state(&self, path: &Path) -> Result<(), String> {
        self.state_kbin()?.save(path)
    }

    /// Save full GPU optimizer state (moments, row EMAs, ZClip-4 history, and step counter)
    /// into a self-verifying `KBIN0001` archive for bit-exact `--resume`.
    pub fn save_state_kbin(&self, stream: &HipStream) -> Result<KbinFile, String> {
        if stream.raw() != self.stream {
            return Err("Optimizer stream changed".into());
        }
        stream.synchronize()?;
        self.state_kbin()
    }

    fn state_kbin(&self) -> Result<KbinFile, String> {
        let mut kbin = KbinFile::new();
        let sig_lo = self.state_signature as u32 as i32;
        let sig_hi = (self.state_signature >> 32) as u32 as i32;
        kbin.insert_i32("meta:optim_format", vec![1], vec![1]);
        kbin.insert_i32("meta:completed_step", vec![1], vec![self.completed as i32]);
        kbin.insert_i32("meta:state_signature", vec![2], vec![sig_lo, sig_hi]);
        kbin.insert_i32("meta:zclip_mask", vec![1], vec![self.mask]);

        let moment_words = self.persistent_bytes / 4;
        if moment_words > 0 {
            let mut moments = vec![0.0f32; moment_words];
            // SAFETY: stream is synchronized and [0..persistent_bytes] holds FP32 state + zero pad.
            unsafe {
                self.hip.memcpy_raw(
                    moments.as_mut_ptr().cast(),
                    self.base.cast(),
                    self.persistent_bytes,
                    HipMemcpyKind::DeviceToHost,
                )?;
            }
            kbin.insert("opt:moments", vec![moment_words], moments);
        }
        if self.mask != 0 {
            let zwords = size_of::<ZClip4>() / 4;
            let mut zbuf = vec![0i32; zwords];
            // SAFETY: ZClip4 is 112 bytes (28 32-bit words); lossless raw word copy.
            unsafe {
                self.hip.memcpy_raw(
                    zbuf.as_mut_ptr().cast(),
                    self.clip.cast(),
                    size_of::<ZClip4>(),
                    HipMemcpyKind::DeviceToHost,
                )?;
            }
            kbin.insert_i32("opt:zclip4_words", vec![zwords], zbuf);
        }
        Ok(kbin)
    }

    /// Restore full GPU optimizer state from `save_state_kbin` and reset graph capture cleanly.
    pub fn load_state_kbin(
        &mut self,
        kbin: &KbinFile,
        stream: &HipStream,
    ) -> Result<usize, String> {
        if stream.raw() != self.stream {
            return Err("Optimizer stream changed".into());
        }
        let fmt = kbin
            .get_i32("meta:optim_format")
            .ok_or("missing meta:optim_format in optimizer checkpoint")?;
        if fmt != [1] {
            return Err(format!("unsupported optimizer checkpoint format {fmt:?}"));
        }
        let sig = kbin
            .get_i32("meta:state_signature")
            .ok_or("missing meta:state_signature in optimizer checkpoint")?;
        let sig_lo = self.state_signature as u32 as i32;
        let sig_hi = (self.state_signature >> 32) as u32 as i32;
        if sig != [sig_lo, sig_hi] {
            return Err(
                "optimizer checkpoint signature mismatch (different model/preset/policy)".into(),
            );
        }
        let mask = kbin
            .get_i32("meta:zclip_mask")
            .ok_or("missing meta:zclip_mask in optimizer checkpoint")?;
        if mask != [self.mask] {
            return Err("optimizer checkpoint zclip_mask mismatch".into());
        }
        let step_rec = kbin
            .get_i32("meta:completed_step")
            .ok_or("missing meta:completed_step in optimizer checkpoint")?;
        let &[completed_i32] = step_rec else {
            return Err("invalid meta:completed_step shape".into());
        };
        if completed_i32 < 0 {
            return Err(format!("invalid negative completed_step {completed_i32}"));
        }
        let moment_words = self.persistent_bytes / 4;
        let moments = if moment_words > 0 {
            let t = kbin
                .get("opt:moments")
                .ok_or("missing opt:moments in optimizer checkpoint")?;
            if t.data.len() != moment_words {
                return Err(format!(
                    "opt:moments length mismatch: got {}, expected {moment_words}",
                    t.data.len()
                ));
            }
            Some(t.data.as_slice())
        } else {
            None
        };
        let zwords = size_of::<ZClip4>() / 4;
        let zbuf = if self.mask != 0 {
            let z = kbin
                .get_i32("opt:zclip4_words")
                .ok_or("missing opt:zclip4_words in optimizer checkpoint")?;
            if z.len() != zwords {
                return Err(format!(
                    "opt:zclip4_words length mismatch: got {}, expected {zwords}",
                    z.len()
                ));
            }
            Some(z)
        } else {
            None
        };

        stream.synchronize()?;
        if let Some(m) = moments {
            // SAFETY: length validated above against self.persistent_bytes.
            unsafe {
                self.hip.memcpy_raw(
                    self.base.cast(),
                    m.as_ptr().cast(),
                    self.persistent_bytes,
                    HipMemcpyKind::HostToDevice,
                )?;
            }
        }
        if let Some(z) = zbuf {
            // SAFETY: length validated above against size_of::<ZClip4>().
            unsafe {
                self.hip.memcpy_raw(
                    self.clip.cast(),
                    z.as_ptr().cast(),
                    size_of::<ZClip4>(),
                    HipMemcpyKind::HostToDevice,
                )?;
            }
        }
        unsafe {
            self.hip.memset_async_raw(
                self.nonfinite_flag.cast(),
                0,
                size_of::<u32>(),
                stream.raw(),
            )?;
        }
        self.completed = completed_i32 as usize;
        self.opt_graph = None;
        stream.synchronize()?;
        Ok(self.completed)
    }

    /// Apply a complete update using the configured `router_bias_gamma`.
    pub fn step(
        &mut self,
        step_idx: usize,
        lr: f64,
        wd_mult: f64,
        taper: f64,
        stream: &HipStream,
    ) -> Result<(), String> {
        let bias_rate = self.opt.router_bias_gamma;
        self.step_with_bias_rate(step_idx, lr, wd_mult, taper, bias_rate, stream)
    }

    /// Legacy callers cannot handle a skipped step, so report it as an error.
    /// The caller must provide accumulated FP32 gradients and reset them before the next window.
    pub fn step_with_bias_rate(
        &mut self,
        step_idx: usize,
        lr: f64,
        wd_mult: f64,
        taper: f64,
        bias_rate: f32,
        stream: &HipStream,
    ) -> Result<(), String> {
        if self.step_with_bias_rate_checked(step_idx, lr, wd_mult, taper, bias_rate, stream)? {
            Ok(())
        } else {
            Err(format!(
                "Optimizer step {step_idx} skipped due to nonfinite gradients"
            ))
        }
    }

    /// Return false on a rejected gradient window. Retry the same one-based
    /// index after replacing gradients and resetting accumulated router counts.
    pub fn step_with_bias_rate_checked(
        &mut self,
        step_idx: usize,
        lr: f64,
        wd_mult: f64,
        taper: f64,
        bias_rate: f32,
        stream: &HipStream,
    ) -> Result<bool, String> {
        if stream.raw() != self.stream {
            return Err("Optimizer stream changed".into());
        }
        if step_idx != self.completed + 1 || step_idx > i32::MAX as usize {
            return Err(format!(
                "Expected optimizer step {}, got {step_idx}",
                self.completed + 1
            ));
        }
        let wd_scale = self.enqueue_control(step_idx, lr, wd_mult, taper, bias_rate, stream)?;
        let key = wd_scale.to_bits();
        let use_graph = self.opt.use_graph && (!self.groups.is_empty() || self.router_count != 0);
        if !use_graph || self.opt_graph.is_none() {
            // Warm up kernels and rocBLAS once before the first capture.
            self.step_body(wd_scale, stream)?;
        } else if let Some((old_key, graph)) = &self.opt_graph {
            if *old_key == key {
                graph.launch(stream)?;
            } else {
                // Muon and Sinkhorn accept decay by value.
                let graph = self.capture_step(wd_scale, stream)?;
                graph.launch(stream)?;
                self.opt_graph = Some((key, graph));
            }
        }
        if self.last_step_nonfinite(stream)? {
            return Ok(false);
        }
        self.completed = step_idx;
        if use_graph && self.opt_graph.is_none() {
            self.opt_graph = Some((key, self.capture_step(wd_scale, stream)?));
        }
        Ok(true)
    }

    fn enqueue_control(
        &self,
        step_idx: usize,
        lr: f64,
        wd_mult: f64,
        taper: f64,
        bias_rate: f32,
        stream: &HipStream,
    ) -> Result<f32, String> {
        let opt = &self.opt;
        // The registry holds absolute group decay coefficients, including zero.
        let wd_scale = (wd_mult * f64::from(opt.weight_decay) / f64::from(BASE_WD)) as f32;
        if !lr.is_finite()
            || lr < 0.0
            || !wd_scale.is_finite()
            || wd_mult < 0.0
            || !(0.0..=1.0).contains(&taper)
            || !bias_rate.is_finite()
            || bias_rate < 0.0
        {
            return Err("Invalid step rates or control taper".into());
        }
        let common = AdamRate {
            lr: (lr * (8.0 + taper * (1.5 - 8.0))) as f32,
            wd: wd_scale,
            b1: opt.beta1,
            b2: opt.beta2,
            eps: opt.eps,
            bc1: 1.0 - opt.beta1.powi(step_idx as i32),
            bc2: 1.0 - opt.beta2.powi(step_idx as i32),
        };
        // SAFETY: HIP copies launch arguments by value. The arena outlives
        // all reads and this stream orders each write after the prior replay.
        if self.rate_count != 0 || self.router_count != 0 {
            unsafe {
                launch!(
                    self.write_step_ctrl,
                    stream,
                    1,
                    1,
                    self.step_ctrl,
                    lr,
                    taper,
                    common,
                    bias_rate
                )?;
            }
        }
        Ok(wd_scale)
    }

    fn capture_step(&self, wd_scale: f32, stream: &HipStream) -> Result<HipGraphExec, String> {
        stream.begin_capture(HipStreamCaptureMode::ThreadLocal)?;
        let recorded = self.step_body(wd_scale, stream);
        let graph = stream.end_capture();
        recorded?;
        graph?.instantiate()
    }

    fn step_body(&self, wd_scale: f32, stream: &HipStream) -> Result<(), String> {
        let opt = &self.opt;
        // SAFETY: the plan checked every shape, split and optional pointer.
        // Work sharing scratch is serialized on the arena's original stream.
        unsafe {
            // Ordered reductions replace all per-parameter finite and norm
            // launches. No gradient masking or state writes precede this pass.
            let count = self.scan_grid.count;
            let totals = self
                .scratch
                .add(aligned(4 * self.scan_grid.blocks as usize));
            if count != 0 {
                launch!(
                    self.scan,
                    stream,
                    self.scan_grid.blocks,
                    256,
                    self.grads,
                    count,
                    self.scratch
                )?;
                launch!(
                    self.totals,
                    stream,
                    count,
                    256,
                    self.grads,
                    self.scratch,
                    totals
                )?;
            }
            launch!(
                self.prepare_clip,
                stream,
                1,
                256,
                totals,
                count,
                self.nonfinite_flag,
                self.clip,
                self.clip_work,
                self.mask
            )?;
            if self.mask != 0 {
                self.ops.zclip4_update_checked(
                    stream,
                    self.clip_work,
                    self.mask,
                    self.nonfinite_flag,
                )?;
                launch!(
                    self.commit_zclip,
                    stream,
                    1,
                    (size_of::<ZClip4>() / size_of::<u32>()) as u32,
                    self.clip,
                    self.clip_work,
                    self.nonfinite_flag
                )?;
            }
            if self.rate_count != 0 {
                launch!(
                    self.set_rates,
                    stream,
                    (self.rate_count as u32).div_ceil(256),
                    256,
                    self.recipes,
                    self.rates,
                    self.rate_count,
                    self.step_ctrl
                )?;
            }
            if self.adam_grid.count != 0 {
                launch!(
                    self.adam_many,
                    stream,
                    self.adam_grid.blocks,
                    256,
                    self.adam,
                    self.adam_grid.count,
                    self.base,
                    self.rates,
                    self.scale_ptr(),
                    self.nonfinite_flag
                )?;
            }
            if self.cap_grid.count != 0 {
                launch!(
                    self.cap_many,
                    stream,
                    self.cap_grid.blocks,
                    256,
                    self.caps,
                    self.cap_grid.count,
                    self.step_ctrl,
                    self.nonfinite_flag
                )?;
            }
            for batch in &self.batches {
                self.muon_batch(batch, wd_scale, stream)?;
            }
            for g in &self.groups {
                match &g.update {
                    Update::Adam { .. } | Update::Muon { .. } => continue,
                    &Update::Table {
                        rate,
                        rows,
                        cols,
                        bos,
                        slices,
                        wd,
                        guarded,
                        generic,
                        hits,
                    } => {
                        let (scale, bucket) = self.group_scale(g);
                        let mom = self.base.add(g.state).cast::<f32>();
                        let a = self.scratch.cast::<f32>();
                        let b = a.byte_add(aligned(4 * rows as usize));
                        let snr = b.byte_add(aligned(4 * cols as usize));
                        let grad = if !generic && !hits.is_null() {
                            let masked = snr.byte_add(aligned(4 * rows as usize));
                            launch!(
                                self.mask_engram,
                                stream,
                                (g.n as u32).div_ceil(256),
                                256,
                                g.grad,
                                hits,
                                masked,
                                g.n,
                                cols
                            )?;
                            masked.cast_const()
                        } else {
                            g.grad
                        };
                        let table = SinkhornTable {
                            g: grad,
                            mom,
                            a,
                            b,
                            snr,
                            w: g.w,
                            shadow: g.shadow,
                            rate: self.rates.add(rate).cast(),
                            scale,
                            rows,
                            cols,
                            bos,
                            bucket,
                            wd: wd * wd_scale,
                        };
                        if !generic {
                            self.ops.sinkhorn_vocab_11_gpu(stream, table)?;
                        } else {
                            self.table_variant(stream, table, guarded, slices, hits)?;
                        }
                    }
                }
            }
            if self.router_count != 0 {
                launch!(
                    self.router,
                    stream,
                    self.router_count,
                    64,
                    self.routers,
                    self.step_ctrl,
                    opt.router_bias_clip,
                    self.nonfinite_flag
                )?;
            }
        }
        Ok(())
    }

    fn scale_ptr(&self) -> *const f32 {
        if self.mask == 0 {
            return null();
        }
        self.clip
            .wrapping_byte_add(std::mem::offset_of!(ZClip4, scale))
            .cast()
    }

    fn group_scale(&self, g: &Group) -> (*const f32, i32) {
        g.bucket
            .map_or((null(), 0), |b| (self.scale_ptr(), b as i32))
    }

    fn muon_batch(
        &self,
        batch: &PolarBatch,
        wd_scale: f32,
        stream: &HipStream,
    ) -> Result<(), String> {
        let shape = batch.shape;
        let (r, c) = (shape.rows, shape.cols);
        let size = (r * c) as usize;
        let (_, u, p) = shape.workspace(self.scratch);
        // SAFETY: the batch planner packs whole tiles, with no gaps or
        // overlap. Each launch uses the original group's rate and history.
        unsafe {
            for &(index, tile, first) in &batch.members {
                let g = &self.groups[index];
                let offset = tile.row_offset * c as usize;
                let mom = self.base.add(g.state).cast::<f32>();
                let (scale, bucket) = self.group_scale(g);
                self.ops.nesterov_momentum(
                    stream,
                    mom.add(offset),
                    g.grad.add(offset),
                    u.add(first * size),
                    null_mut(),
                    scale,
                    bucket,
                    tile.batch,
                    r,
                    c,
                    self.opt.muon_beta,
                    true,
                    false,
                    1.0,
                    null(),
                )?;
            }
            if self.opt.polar_express {
                self.ops
                    .polar_express4_gpu(stream, &self.blas, u, shape.batch, r, c, p)?;
            } else {
                self.variants
                    .as_ref()
                    .unwrap()
                    .polar5(stream, &self.blas, shape, u, p)?;
            }
            for &(index, tile, first) in &batch.members {
                let g = &self.groups[index];
                let Update::Muon { wd, .. } = g.update else {
                    unreachable!()
                };
                let offset = tile.row_offset * c as usize;
                let w = g.w.add(offset);
                let shadow = if g.shadow.is_null() {
                    null_mut()
                } else {
                    g.shadow.add(offset)
                };
                let ema = self
                    .base
                    .add(g.state + aligned(4 * g.n as usize))
                    .cast::<f32>()
                    .add(tile.row_offset);
                let rate = self.rates.add(tile.rate);
                let decay = wd * wd_scale;
                let local = PolarBuffers {
                    x: p.x.add(first * size),
                    energy: p.energy.add(first * r as usize),
                    scale: p.scale.add(first),
                    ..p
                };
                if self.opt.muon_row_beta == 0.95 {
                    self.ops.cautious_muon_update_bf16_sync(
                        stream,
                        w,
                        shadow,
                        ema,
                        rate.cast(),
                        decay,
                        tile.batch,
                        r,
                        c,
                        false,
                        local,
                    )?;
                } else {
                    launch!(
                        self.variants.as_ref().unwrap().rows,
                        stream,
                        tile.batch,
                        256,
                        w,
                        shadow,
                        local.x,
                        ema,
                        local.energy,
                        r,
                        c,
                        self.opt.muon_row_beta,
                        rate,
                        decay,
                        self.nonfinite_flag
                    )?;
                }
            }
        }
        Ok(())
    }

    fn table_variant(
        &self,
        s: &HipStream,
        p: SinkhornTable,
        guarded: bool,
        slices: i32,
        hits: *const f32,
    ) -> Result<(), String> {
        let v = self.variants.as_ref().unwrap();
        // SAFETY: the variant layout appends two distinct arrays after snr.
        unsafe {
            let u = p.snr.byte_add(aligned(4 * p.rows as usize));
            let out = u.byte_add(aligned(4 * (p.rows * p.cols) as usize));
            if guarded {
                if p.bos < 0 && slices == 4 && hits.is_null() {
                    self.ops.hashguard_snr(s, p)?;
                } else {
                    launch!(v.rho, s, p.rows, 256, p, hits)?;
                    launch!(v.snr, s, slices, 256, p)?;
                }
            }
            let beta = if self.opt.muon_beta == 0.95 {
                0.05
            } else {
                1.0 - self.opt.muon_beta
            };
            self.ops.nesterov_lookahead_f32(
                s,
                p.mom,
                p.g,
                u,
                null_mut(),
                p.scale,
                p.bucket,
                1,
                p.rows,
                p.cols,
                beta,
                true,
                false,
                1.0,
                if guarded { p.snr } else { null() },
            )?;
            self.ops
                .balance_direction_2d(s, SinkhornTable { g: u, ..p }, out)?;
            launch!(
                v.commit,
                s,
                p.cols,
                256,
                p,
                out,
                guarded as i32,
                self.nonfinite_flag
            )
        }
    }
}

fn moe_router_bias_update(
    bias: &mut [f32],
    ema: &mut [f32],
    counts: &mut [f32],
    rate: f32,
    clip: f32,
) {
    let total: f32 = counts.iter().sum();
    for c in counts.iter_mut() {
        if total <= 0.0 {
            *c = 0.0;
        }
    }
    if total <= 0.0 {
        return;
    }
    let e = bias.len() as f32;
    let denom = total.max(1.0);
    for (em, c) in ema.iter_mut().zip(counts.iter_mut()) {
        let rel = (*c * e / denom - 1.0).clamp(-1.0, 4.0);
        *em += (rel - *em) * 0.15;
        *c = 0.0;
    }
    if rate <= 0.0 {
        return;
    }
    let mut updated: Vec<f32> = bias
        .iter()
        .zip(ema.iter())
        .map(|(&b, &em)| b - (em * 2.0).tanh() * rate)
        .collect();
    let mean = updated.iter().sum::<f32>() / e;
    for (b, u) in bias.iter_mut().zip(updated.drain(..)) {
        *b = (u - mean).clamp(-clip, clip);
    }
}

fn verification_params() -> Vec<ParamEntry> {
    use ParamRole::*;
    use ZClipBucket::*;
    let entry = |name: &str, shape: &[usize], role: ParamRole, bucket| ParamEntry {
        name: name.to_owned(),
        shape: shape.to_vec(),
        numel: shape.iter().product(),
        zclip_bucket: bucket,
        bos_row: matches!(role, Sinkhorn { is_vocab: true, .. }).then_some(0),
        engram_slices: if matches!(
            role,
            Sinkhorn {
                is_vocab: false,
                ..
            }
        ) {
            4
        } else {
            0
        },
        role,
        fp32_ptr: null_mut(),
        bf16_ptr: null_mut(),
        grad_ptr: null_mut(),
        engram_hits_ptr: null(),
    };
    vec![
        entry(
            "attn.kv.weight",
            &[128, 64],
            NorMuon2D {
                out_dim: 128,
                in_dim: 64,
                split: vec![(2, 32, 64), (1, 64, 64)],
                mult: 50.0 * 2f64.sqrt(),
                wd: BASE_WD,
            },
            None,
        ),
        entry(
            "experts.up",
            &[4, 96, 64],
            NorMuon3D {
                experts: 4,
                out_dim: 96,
                in_dim: 64,
                mult: 50.0 * 1.5f64.sqrt(),
                wd: BASE_WD,
            },
            None,
        ),
        entry(
            "emb.weight",
            &[128, 64],
            Sinkhorn {
                is_vocab: true,
                e4_wd: 0.0,
                mult: 1.0,
            },
            Some(Vocab),
        ),
        entry(
            "memory.tables.0.weight",
            &[128, 16],
            Sinkhorn {
                is_vocab: false,
                e4_wd: 0.004,
                mult: 5.0,
            },
            Some(TrunkAdam),
        ),
        entry(
            "canon.weight",
            &[4, 64],
            AdamW {
                group: "canon",
                mult: 10.0,
                wd: 0.0,
            },
            Some(PtrVec),
        ),
        entry(
            "router.weight",
            &[4, 64],
            AdamW {
                group: "matrix",
                mult: 1.0,
                wd: BASE_WD,
            },
            Some(HcRoute),
        ),
        entry(
            "depth.1.identity_logit",
            &[],
            AdamW {
                group: "control",
                mult: 8.0,
                wd: 0.0,
            },
            Some(HcRoute),
        ),
        entry(
            "layers.0.hc.1.proj.weight",
            &[4, 64],
            AdamW {
                group: "matrix",
                mult: 1.0,
                wd: BASE_WD,
            },
            Some(HcRoute),
        ),
    ]
}

/// Explicit live verification, including rejected windows and eager replay.
#[allow(clippy::arc_with_non_send_sync)]
pub fn verify_optim_gpu(
    hip: &Arc<HipRuntime>,
    hiprtc: &HiprtcCompiler,
    blas: &Arc<RocblasHandle>,
    stream: &HipStream,
    arch: &str,
) -> Result<String, String> {
    fn round_bf16(x: f32) -> u16 {
        let bits = x.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }
    let cfg = KoraConfig::mini(KoraArch::Full);
    let opt = Optim510MConfig::default_for_config(&cfg);
    let core = Arc::new(CoreKernels::compile(hip, hiprtc, arch)?);
    let ops = Arc::new(MoeCeOptimKernels::new(hip, hiprtc, arch)?);
    let mut params = verification_params();
    // Exercise second-member offsets for both an E5 split and an expert
    // bank in the graph, nonfinite retry and checkpoint comparisons below.
    for i in 0..2 {
        let mut extra = params[i].clone();
        extra.name = format!("second.{}", extra.name);
        params.push(extra);
    }
    let mut storage = Vec::new();
    let mut hits = hip.alloc::<f32>(128)?;
    let hit_counts: Vec<_> = (0..128).map(|r| (r % 5) as f32).collect();
    hits.copy_from_host(&hit_counts)?;
    let mut seed = 1234567u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 8388608.0 - 1.0
    };
    for p in &mut params {
        let n = p.numel;
        let mut master = hip.alloc::<f32>(n)?;
        let mut shadow = hip.alloc::<u16>(n)?;
        let mut grad = hip.alloc::<f32>(n)?;
        let mut initial: Vec<_> = (0..n).map(|_| 0.125 + 0.02 * random()).collect();
        let mut g: Vec<_> = (0..n).map(|_| 0.25 * random()).collect();
        if p.bos_row.is_some() {
            // The identical per-column direction balances to +/-1. The
            // deliberately different BOS row must receive no mean correction.
            initial[..64].fill(2.0);
            g.fill(0.1);
            g[..64].fill(-0.2);
        } else if p.engram_slices != 0 {
            // Leave nonzero gradients on inactive rows to test the hit mask.
            p.engram_hits_ptr = hits.as_void_ptr();
        } else if matches!(p.role, ParamRole::AdamW { .. }) {
            // Make the first Adam coordinate sensitive to both clipping and eps.
            g[0] = 1e-7;
            match Softcap::for_adam(p)? {
                Some(Softcap::IdentityLogit) => initial[0] = 4.0,
                Some(Softcap::MhcRows { cols, .. }) => {
                    // A uniform positive row has an analytically known shrink.
                    initial[..cols as usize].fill(1.0);
                    g[..cols as usize].fill(1e-7);
                }
                None => {}
            }
        }
        master.copy_from_host(&initial)?;
        grad.copy_from_host(&g)?;
        core.f32_to_bf16(stream, &master, &mut shadow, n as i32)?;
        p.fp32_ptr = master.as_mut_void_ptr();
        p.bf16_ptr = shadow.as_mut_void_ptr();
        p.grad_ptr = grad.as_mut_void_ptr();
        storage.push((master, shadow, grad, initial));
    }
    let mut bias = hip.alloc::<f32>(4)?;
    let mut ema = hip.alloc::<f32>(4)?;
    let mut counts = hip.alloc::<f32>(4)?;
    let mut expected_bias = [0.0; 4];
    let mut expected_ema = [0.0; 4];
    bias.copy_from_host(&expected_bias)?;
    ema.copy_from_host(&expected_ema)?;
    let router = MoeRouterBiasEntry {
        layer_idx: 2,
        experts: 4,
        bias_ptr: bias.as_mut_void_ptr(),
        ema_ptr: ema.as_mut_void_ptr(),
        counts_ptr: counts.as_mut_void_ptr(),
    };
    let mut optimizer = Optim510MHip::new(
        &cfg,
        opt.clone(),
        &params,
        &[router],
        hip.clone(),
        hiprtc,
        core.clone(),
        ops.clone(),
        blas.clone(),
        stream,
        arch,
    )?;
    // The gradients stay fixed for these steps. Compare the packed scan
    // against the original per-parameter tree, including bucket fold order.
    let mut reference_sq = [0.0f32; 4];
    {
        let mut sums = hip.alloc::<f32>(4)?;
        sums.copy_from_host(&reference_sq)?;
        for g in &optimizer.groups {
            if let Some(bucket) = g.bucket {
                // SAFETY: scan scratch fits all partials and is idle until step one.
                unsafe {
                    ops.sq_norm_accumulate_f32(
                        stream,
                        g.grad,
                        g.n,
                        optimizer.scratch.cast(),
                        sums.as_mut_ptr(),
                        bucket as usize,
                    )?;
                }
            }
        }
        stream.synchronize()?;
        sums.copy_to_host(&mut reference_sq)?;
    }
    for step in 1..=3 {
        let mut expected_counts = [0.0, 2.0, 3.0, 7.0];
        counts.copy_from_host(&expected_counts)?;
        moe_router_bias_update(
            &mut expected_bias,
            &mut expected_ema,
            &mut expected_counts,
            opt.router_bias_gamma,
            opt.router_bias_clip,
        );
        optimizer.step(step, opt.peak_lr, 1.0, (step - 1) as f64 / 2.0, stream)?;
        stream.synchronize()?;
        let mut actual = [0.0; 4];
        bias.copy_to_host(&mut actual)?;
        let max_b_err = actual
            .iter()
            .zip(expected_bias)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if max_b_err > 1e-6 {
            return Err(format!(
                "Router bias mismatch at step {step}: got {actual:?}, expected {expected_bias:?}"
            ));
        }
        let mut actual_ema = [0.0; 4];
        ema.copy_to_host(&mut actual_ema)?;
        let max_e_err = actual_ema
            .iter()
            .zip(expected_ema)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if max_e_err > 1e-6 {
            return Err(format!(
                "Router EMA mismatch at step {step}: got {actual_ema:?}, expected {expected_ema:?}"
            ));
        }
        counts.copy_to_host(&mut actual)?;
        if actual != expected_counts {
            return Err("Router counts were not reset".into());
        }
        let mut clip = ZClip4::default();
        unsafe {
            hip.memcpy_raw(
                std::ptr::from_mut(&mut clip).cast(),
                optimizer.clip.cast(),
                size_of::<ZClip4>(),
                HipMemcpyKind::DeviceToHost,
            )?;
        }
        if clip.sq.map(f32::to_bits) != reference_sq.map(f32::to_bits) {
            return Err(format!(
                "Packed ZClip sums differ at step {step}: {:?} vs {reference_sq:?}",
                clip.sq
            ));
        }
        if clip.steps != [step as i32; 4]
            || optimizer.read_zclip_fires()? != [step as u32; 4]
            || !clip.scale.iter().all(|&x| x > 0.0 && x < 1.0)
        {
            return Err(format!("ZClip-4 failed at step {step}: {:?}", clip.scale));
        }
        for ((p, (master, shadow, grad, prev)), group) in
            params.iter().zip(&mut storage).zip(&optimizer.groups)
        {
            if step == 1 && matches!(group.update, Update::Muon { .. }) {
                let mut gradients = vec![0.0f32; p.numel];
                let mut momentum = vec![0.0f32; p.numel];
                grad.copy_to_host(&mut gradients)?;
                // SAFETY: the synchronized group's first state array is its FP32 momentum.
                unsafe {
                    hip.memcpy_raw(
                        momentum.as_mut_ptr().cast(),
                        optimizer.base.add(group.state).cast(),
                        p.numel * size_of::<f32>(),
                        HipMemcpyKind::DeviceToHost,
                    )?;
                }
                if momentum.iter().zip(gradients).any(|(&m, g)| m != 0.05 * g) {
                    return Err(format!("{}: incorrect first NorMuon EMA", p.name));
                }
            }
            let mut next = vec![0.0f32; p.numel];
            let mut bits = vec![0u16; p.numel];
            master.copy_to_host(&mut next)?;
            shadow.copy_to_host(&mut bits)?;
            if next
                .iter()
                .zip(bits)
                .any(|(&x, b)| !x.is_finite() || round_bf16(x) != b)
            {
                return Err(format!(
                    "{}: non-finite master or BF16 mismatch at step {step}",
                    p.name
                ));
            }
            let tile = match p.role {
                ParamRole::NorMuon2D { .. } => 32 * 64,
                ParamRole::NorMuon3D {
                    out_dim, in_dim, ..
                } => out_dim * in_dim,
                _ => p.numel,
            };
            if next
                .chunks(tile)
                .zip(prev.chunks(tile))
                .any(|(x, y)| x == y)
            {
                return Err(format!("{}: missing update at step {step}", p.name));
            }
            if let ParamRole::AdamW { group, mult, wd } = p.role {
                // A constant gradient in the hard-cap warmup has corrected
                // moments g and g^2 at all three steps.
                let scaled = 1e-7 * clip.scale[p.zclip_bucket.unwrap() as usize];
                let control = [8.0, 4.75, 1.5][step - 1];
                let control_lr = (opt.peak_lr * control) as f32;
                let mult = match group {
                    "canon" => [10.0, 6.25, 2.5][step - 1],
                    "control" => control,
                    _ => mult,
                };
                let rate = (opt.peak_lr * mult) as f32;
                let mut expected = prev[0] * (1.0 - rate * wd) - rate * scaled / (scaled + opt.eps);
                match Softcap::for_adam(p)? {
                    Some(Softcap::IdentityLogit) => {
                        expected -= (expected - 2.5) * (0.004 * control_lr)
                    }
                    Some(Softcap::MhcRows { cols, .. }) => {
                        expected -= (expected - 0.5 / (cols as f32).sqrt()) * (0.005 * control_lr)
                    }
                    None => {}
                }
                if (next[0] - expected).abs() > 5e-8 + f32::EPSILON * expected.abs() {
                    return Err(format!(
                        "{}: AdamW rate or moment mismatch at step {step}",
                        p.name
                    ));
                }
            }
            if p.bos_row.is_some() {
                let rate = (opt.peak_lr * SINK_GAMMA) as f32;
                for col in 0..64 {
                    let mean = |xs: &[f32]| {
                        xs.as_chunks::<64>()
                            .0
                            .iter()
                            .skip(1)
                            .map(|row| row[col])
                            .sum::<f32>()
                            / 127.0
                    };
                    if (mean(&next) - mean(prev) * (1.0 - 0.1 * rate)).abs() > 2e-6
                        || (next[col] - (prev[col] + rate)).abs() > 2e-6
                    {
                        return Err(format!("D1 centering or BOS mismatch in column {col}"));
                    }
                }
            }
            if p.engram_slices != 0 {
                let rate = (opt.peak_lr * 5.0 * SINK_GAMMA) as f32;
                if (next[0] - prev[0] * (1.0 - rate * 0.004)).abs() > 3e-8 {
                    return Err("HashGuard inactive row decay mismatch".into());
                }
            }
            *prev = next;
        }
    }
    // Compare replay, recapture and replay again against eager execution from
    // identical state. Exclude scratch, immutable recipes and arena padding
    // after the rate table. The entire persistent prefix was zero-initialized.
    let mut regions = vec![
        (
            "moments and ZClip",
            optimizer.base.cast::<c_void>(),
            optimizer.nonfinite_flag.addr() - optimizer.base.addr(),
        ),
        (
            "rates",
            optimizer.rates.cast(),
            optimizer.rate_count as usize * size_of::<AdamRate>(),
        ),
        ("router bias", router.bias_ptr, bias.nbytes()),
        ("router ema", router.ema_ptr, ema.nbytes()),
        ("router counts", router.counts_ptr, counts.nbytes()),
    ];
    for p in &params {
        regions.push((p.name.as_str(), p.fp32_ptr, 4 * p.numel));
        regions.push((p.name.as_str(), p.bf16_ptr, 2 * p.numel));
    }
    let snapshot = || -> Result<Vec<Vec<u8>>, String> {
        regions
            .iter()
            .map(|&(_, ptr, len)| {
                let mut bytes = vec![0u8; len];
                // SAFETY: all regions remain allocated and the stream is idle.
                unsafe {
                    hip.memcpy_raw(
                        bytes.as_mut_ptr().cast(),
                        ptr,
                        len,
                        HipMemcpyKind::DeviceToHost,
                    )?;
                }
                Ok(bytes)
            })
            .collect()
    };
    for (step, wd_mult) in [(4, 1.0), (5, 0.5), (6, 0.5)] {
        let lr = opt.peak_lr * (7 - step) as f64 / 4.0;
        let taper = (6 - step) as f64 / 3.0;
        counts.copy_from_host(&[7.0, 3.0, 2.0, 0.0])?;
        let before = snapshot()?;
        optimizer.step(step, lr, wd_mult, taper, stream)?;
        stream.synchronize()?;
        let replay = snapshot()?;
        for (&(_, ptr, len), bytes) in regions.iter().zip(&before) {
            // SAFETY: restore exactly the bytes read at this address above.
            unsafe {
                hip.memcpy_raw(ptr, bytes.as_ptr().cast(), len, HipMemcpyKind::HostToDevice)?;
            }
        }
        let scale =
            optimizer.enqueue_control(step, lr, wd_mult, taper, opt.router_bias_gamma, stream)?;
        optimizer.step_body(scale, stream)?;
        stream.synchronize()?;
        if optimizer.opt_graph.as_ref().map(|g| g.0) != Some(scale.to_bits()) {
            return Err(format!("Missing optimizer graph for step {step}"));
        }
        for ((name, _, _), (expected, actual)) in
            regions.iter().zip(snapshot()?.iter().zip(&replay))
        {
            if let Some(i) = expected.iter().zip(actual).position(|(a, b)| a != b) {
                return Err(format!("Graph mismatch at step {step} in {name}, byte {i}"));
            }
        }
    }
    // Poison each role separately, including a masked E4 row and both NorMuon
    // shapes. The next valid window must reuse step 7 and clear the sticky flag.
    counts.copy_from_host(&[1.0, 5.0, 4.0, 2.0])?;
    let before_skip = snapshot()?;
    for (i, (p, (_, _, grad, _))) in params.iter().zip(&mut storage).enumerate() {
        let mut values = vec![0.0f32; p.numel];
        grad.copy_to_host(&mut values)?;
        let clean = values[0];
        values[0] = if i % 2 == 0 { f32::NAN } else { f32::INFINITY };
        grad.copy_from_host(&values)?;
        let applied =
            optimizer.step_with_bias_rate_checked(7, opt.peak_lr, 0.5, 0.75, 0.012, stream)?;
        values[0] = clean;
        grad.copy_from_host(&values)?;
        if applied || optimizer.step_count() != 6 || !optimizer.last_step_nonfinite(stream)? {
            return Err(format!("{}: nonfinite gradient accepted", p.name));
        }
        for ((name, _, _), (before, after)) in
            regions.iter().zip(before_skip.iter().zip(snapshot()?))
        {
            if *name != "rates" && *before != after {
                return Err(format!("{}: rejected step modified {name}", p.name));
            }
        }
    }

    // Compare a graph step with a fresh optimizer restored in eager mode.
    let saved_opt = optimizer.save_state_kbin(stream)?;
    counts.copy_from_host(&[1.0, 5.0, 4.0, 2.0])?;
    let before_resume = snapshot()?;
    optimizer.step_with_bias_rate(7, opt.peak_lr * 0.5, 1.0, 0.75, 0.012, stream)?;
    stream.synchronize()?;
    let continuous_step7 = snapshot()?;

    for (&(_, ptr, len), bytes) in regions.iter().zip(&before_resume) {
        unsafe {
            hip.memcpy_raw(ptr, bytes.as_ptr().cast(), len, HipMemcpyKind::HostToDevice)?;
        }
    }
    let mut resumed_opt = Optim510MHip::new(
        &cfg,
        Optim510MConfig {
            use_graph: false,
            ..opt.clone()
        },
        &params,
        &[router],
        hip.clone(),
        hiprtc,
        core,
        ops,
        blas.clone(),
        stream,
        arch,
    )?;
    let restored_step = resumed_opt.load_state_kbin(&saved_opt, stream)?;
    if restored_step != 6 {
        return Err(format!("Expected restored step 6, got {restored_step}"));
    }
    resumed_opt.step_with_bias_rate(7, opt.peak_lr * 0.5, 1.0, 0.75, 0.012, stream)?;
    if resumed_opt.opt_graph.is_some()
        || resumed_opt.step_count() != 7
        || optimizer.step_count() != 7
    {
        return Err("Eager optimizer captured a graph or lost the step count".into());
    }
    let mut resumed_snap = snapshot()?;
    // Refresh optimizer state region from resumed_opt's own arena to compare weights/bias/ema/counts.
    resumed_snap[0] = {
        let len = resumed_opt.nonfinite_flag.addr() - resumed_opt.base.addr();
        let mut bytes = vec![0u8; len];
        unsafe {
            hip.memcpy_raw(
                bytes.as_mut_ptr().cast(),
                resumed_opt.base.cast(),
                len,
                HipMemcpyKind::DeviceToHost,
            )?;
        }
        bytes
    };
    for (idx, ((name, _, _), (expected, actual))) in regions
        .iter()
        .zip(continuous_step7.iter().zip(&resumed_snap))
        .enumerate()
    {
        if idx == 1 {
            // Rate table is inside optimizer's own arena; weights/moments/ZClip/router verify all rates.
            continue;
        }
        if let Some(i) = expected.iter().zip(actual).position(|(a, b)| a != b) {
            return Err(format!("Resume mismatch at step 7 in {name}, byte {i}"));
        }
    }
    Ok(format!(
        "{arch}: {} steps, bit-exact graph/eager resume, nonfinite skip, E5, MoE commit_load_1d, D1, E4, AdamW softcaps, ZClip-4, BF16 passed ({} state bytes)",
        optimizer.step_count(),
        optimizer.state_vram_bytes()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ScheduleKind::*;

    fn close(x: f64, y: f64) {
        assert!((x - y).abs() < 1e-14, "{x} vs {y}");
    }

    #[test]
    fn wsd_defaults_and_cosine_regularizer_cooldown() {
        for (steps, expected) in [(0, 1), (1, 1), (2, 1), (50, 2), (150, 5), (1000, 30)] {
            assert_eq!(KoraSchedule::default_warmup(steps), expected);
        }
        let s = KoraSchedule::new(Wsd, 1000, 30, 1.0, 0.045);
        close(s.lr_at(1000), 0.020);
        close(KoraSchedule::new(Wsd, 1000, 30, 1.0, 0.1).lr_at(1000), 0.1);
        for (step, remaining) in [
            (0, 1.0),
            (15, 1.0),
            (30, 1.0),
            (850, 1.0),
            (880, cosine_remaining(0.2)),
            (925, 0.5),
            (970, cosine_remaining(0.8)),
            (1000, 0.0),
            (usize::MAX, 0.0),
        ] {
            close(s.remaining_at(step), remaining);
            assert_eq!(s.drop_scale_at(step), remaining as f32);
            assert_eq!(s.base_anchor_at(step), (0.01 + 0.07 * remaining) as f32);
        }
        close(KoraSchedule::new(Wsd, 1, 1, 1.0, 0.02).remaining_at(1), 1.0);
    }

    #[test]
    fn wsd_warmup_plateau_and_decay() {
        let s = KoraSchedule::new(Wsd, 1000, 30, 1.0, 0.02);
        for (t, x) in [
            (0, 0.0),
            (15, 0.5),
            (30, 1.0),
            (850, 1.0),
            (925, 0.51),
            (1000, 0.02),
            (1001, 0.02),
        ] {
            close(s.lr_at(t), x);
            close(s.wd_mult_at(t), 1.0);
        }
        assert_eq!(KoraSchedule::new(Wsd, 10, 1, 1.0, 0.02).stable_end(), 8);
        close(s.control_taper_at(128), 0.0);
        close(s.control_taper_at(489), 0.5);
        close(s.control_taper_at(850), 1.0);
    }

    #[test]
    fn cosine_and_short_schedules() {
        let s = KoraSchedule::new(Cosine, 1000, 50, 2.0, 0.1);
        close(s.lr_at(25), 1.0);
        close(s.lr_at(50), 2.0);
        close(s.lr_at(525), 1.1);
        close(s.lr_at(1000), 0.2);
        close(KoraSchedule::new(Cosine, 10, 0, 1.0, 0.0).lr_at(0), 1.0);
        close(KoraSchedule::new(Wsd, 1, 10, 1.0, 0.0).lr_at(1), 1.0);
    }

    #[test]
    fn d3_and_j3_are_monotone_and_share_parent_cosine() {
        let d3 = KoraSchedule::new(TailPolish, 8045, 241, 1.0, 0.02);
        let j3 = KoraSchedule::new(TailPolish, 8045, 241, 1.0, 0.045);
        for (t, x) in [
            (670, 0.9933060470286472),
            (4022, 0.5719108256683123),
            (6704, 0.16399302506428054),
            (7375, 0.10439135994865291),
        ] {
            close(d3.lr_at(t), x);
        }
        for t in 241..8045 {
            assert!(d3.lr_at(t + 1) <= d3.lr_at(t));
            assert!(j3.lr_at(t + 1) <= j3.lr_at(t));
            if t <= 6838 {
                close(j3.lr_at(t), d3.lr_at(t));
            }
        }
        close(d3.lr_at(8045), 0.02);
        close(j3.lr_at(8045), 0.045);
    }

    #[test]
    fn d2_taper_and_global_token_cap() {
        let s = KoraSchedule::new(TailPolish, 1000, 50, 1.0, 0.02);
        close(s.control_taper_at(105), 0.0);
        assert!(s.control_taper_at(106) > 0.0);
        close(s.control_taper_at(700), 1.0);
        let long = KoraSchedule::new(Cosine, 10000, 300, 1.0, 0.02).with_batch_tokens(1_000_000);
        close(long.control_taper_at(600), 0.0);
        close(long.control_taper_at(2300), 0.5);
        close(long.control_taper_at(4000), 1.0);
        for (group, start, end) in [
            ("canon", 10.0, 2.5),
            ("control", 8.0, 1.5),
            ("control_vec", 4.0, 1.5),
            ("matrix", 1.0, 1.0),
            ("control_scalar", 1.0, 1.0),
        ] {
            close(Recipe::new(group, start, 0.0).end, end);
        }
    }

    #[test]
    fn pretraining_defaults() {
        for cfg in [
            KoraConfig::arena_25m(KoraArch::Full, 1024),
            KoraConfig::kora_150m(KoraArch::Full, 4096),
            KoraConfig::flagship_510m(KoraArch::Full, 4096),
        ] {
            let o = Optim510MConfig::default_for_config(&cfg);
            o.validate().unwrap();
            assert!(o.use_graph && Optim510MConfig::default().use_graph);
            assert_eq!(o.peak_lr, 4e-4);
            assert_eq!(
                (o.weight_decay, o.beta1, o.beta2, o.eps),
                (0.03, 0.9, 0.95, 1e-8)
            );
            assert_eq!((o.muon_beta, o.muon_row_beta), (0.95, 0.95));
            assert!(
                o.polar_express && o.enable_zclip4 && o.enable_d1_sinkhorn && o.enable_e4_hashguard
            );
            assert_eq!((o.router_bias_gamma, o.router_bias_clip), (0.025, 6.0));
        }
    }

    #[test]
    fn bias_commit_load_1d_matches_burn_and_schedule() {
        let mut b = [0.0f32; 4];
        let mut ema = [0.0f32; 4];
        let mut n = [0.0, 2.0, 3.0, 7.0];
        moe_router_bias_update(&mut b, &mut ema, &mut n, 0.025, 6.0);
        assert_eq!(n, [0.0; 4]);
        // mean=3 -> rel=[-1, -1/3, 0, 4/3], ema = 0.15 * rel
        assert!((ema[0] - (-0.15)).abs() < 1e-6);
        assert!((ema[2] - 0.0).abs() < 1e-6);
        assert!((ema[3] - 0.20).abs() < 1e-6);
        // Zero-mean centered, starved expert boosted (+), overloaded reduced (-).
        assert!(b.iter().sum::<f32>().abs() < 1e-6);
        assert!(b[0] > 0.0 && b[3] < 0.0);
        // Zero-token batch is a strict no-op.
        let (pb, pe) = (b, ema);
        moe_router_bias_update(&mut b, &mut ema, &mut n, 0.025, 6.0);
        assert_eq!((b, ema), (pb, pe));
        // Rate=0 freezes bias while still updating EMA.
        let mut n2 = [12.0, 0.0, 0.0, 0.0];
        moe_router_bias_update(&mut b, &mut ema, &mut n2, 0.0, 6.0);
        assert_eq!(b, pb);
        assert!(ema[0] > pe[0]);
        // WSD bias schedule matches Burn's 1B scaling & tail freeze (1000 steps -> freeze at 873).
        let wsd_short = KoraSchedule::new(Wsd, 1000, 100, 4e-4, 0.045).with_batch_tokens(65_536);
        assert!((wsd_short.bias_rate_at(500) - 0.025).abs() < 1e-6);
        assert_eq!(wsd_short.bias_freeze_start(), 873);
        assert!(wsd_short.bias_rate_at(860) < 0.025 && wsd_short.bias_rate_at(860) > 0.0);
        assert_eq!(wsd_short.bias_rate_at(873), 0.0);
        assert_eq!(wsd_short.bias_rate_at(1000), 0.0);
        let wsd_long = KoraSchedule::new(Wsd, 50_000, 1000, 4e-4, 0.045).with_batch_tokens(65_536);
        assert!(wsd_long.bias_base() < 0.015 && wsd_long.bias_base() > 0.012);
    }

    // Only opaque addresses are needed for CPU layout validation.
    fn entries() -> Vec<ParamEntry> {
        let mut params = verification_params();
        for (i, p) in params.iter_mut().enumerate() {
            p.fp32_ptr = std::ptr::without_provenance_mut(0x100000 * (2 * i + 1));
            p.grad_ptr = std::ptr::without_provenance_mut(0x100000 * (2 * i + 2));
        }
        params
    }

    #[test]
    fn state_signature_tracks_math_and_assignments_but_not_graph_or_addresses() {
        let cfg = KoraConfig::mini(KoraArch::Full);
        let opt = Optim510MConfig::default();
        let params = entries();
        let signature = |o: &Optim510MConfig, ps: &[ParamEntry]| {
            let plan = Plan::build(&cfg, o, ps).unwrap();
            compute_state_signature(&cfg, o, ps, plan.mask, &[], plan.persistent)
        };
        let base = signature(&opt, &params);
        let mut eager = opt.clone();
        eager.set_use_graph(false);
        assert!(!eager.use_graph);
        let mut moved = params.clone();
        moved[0].grad_ptr = std::ptr::without_provenance_mut(0x5000000);
        assert_eq!(base, signature(&eager, &moved));
        for changed in [
            Optim510MConfig {
                peak_lr: 0.001,
                ..opt.clone()
            },
            Optim510MConfig {
                weight_decay: 0.02,
                ..opt.clone()
            },
            Optim510MConfig {
                polar_express: false,
                ..opt.clone()
            },
            Optim510MConfig {
                beta2: 0.98,
                ..opt.clone()
            },
            Optim510MConfig {
                muon_beta: 0.9,
                ..opt.clone()
            },
            Optim510MConfig {
                enable_d1_sinkhorn: false,
                ..opt.clone()
            },
            Optim510MConfig {
                enable_e4_hashguard: false,
                ..opt.clone()
            },
            Optim510MConfig {
                router_bias_clip: 4.0,
                ..opt.clone()
            },
        ] {
            assert_ne!(base, signature(&changed, &params));
        }
        let mut changed = params.clone();
        changed[5].zclip_bucket = Some(ZClipBucket::PtrVec);
        assert_ne!(base, signature(&opt, &changed));
        let mut changed = params.clone();
        if let ParamRole::AdamW { group, .. } = &mut changed[4].role {
            *group = "control";
        }
        assert_ne!(base, signature(&opt, &changed));
        let mut changed = params.clone();
        if let ParamRole::NorMuon2D { split, .. } = &mut changed[0].role {
            split.reverse();
        }
        assert_ne!(base, signature(&opt, &changed));
        let mut changed = params.clone();
        changed[2].bos_row = Some(3);
        assert_ne!(base, signature(&opt, &changed));
    }

    #[test]
    fn softcaps_match_only_the_intended_adam_entries() {
        let mut p = entries();
        assert_eq!(Softcap::for_adam(&p[4]).unwrap(), None);
        assert_eq!(
            Softcap::for_adam(&p[6]).unwrap(),
            Some(Softcap::IdentityLogit)
        );
        assert_eq!(
            Softcap::for_adam(&p[7]).unwrap(),
            Some(Softcap::MhcRows { rows: 4, cols: 64 })
        );
        p[7].shape = vec![256];
        assert!(Softcap::for_adam(&p[7]).is_err());
        p[7].name = "layers.0.hc.1.proj.bias".into();
        assert_eq!(Softcap::for_adam(&p[7]).unwrap(), None);
    }

    #[test]
    fn single_workspace_e5_offsets_and_rates() {
        let cfg = KoraConfig::mini(KoraArch::Full);
        let opt = Optim510MConfig::default_for_config(&cfg);
        let params = entries();
        let p = Plan::build(&cfg, &opt, &params).unwrap();
        assert_eq!(p.mask, 15);
        assert!(!p.variants);
        let Update::Muon { tiles, .. } = &p.groups[0].update else {
            panic!()
        };
        assert_eq!(tiles[1].row_offset, 64);
        close(p.recipes[tiles[1].rate].start, 50.0 * 2f64.sqrt());
        let Update::Muon { tiles, .. } = &p.groups[1].update else {
            panic!()
        };
        assert_eq!(tiles[0].batch, 4);
        close(
            p.recipes[tiles[0].rate].start * f64::from(1.5f32.sqrt()),
            50.0 * 1.5f64.sqrt(),
        );
        let layout = p.layout(0).unwrap();
        assert_eq!(p.scratch, 6 * 4 * 96 * 64 + 256 + 4 * 4 * 96);
        assert_eq!(layout.nonfinite_flag, p.persistent + 256);
        assert_eq!(layout.clip_work, layout.nonfinite_flag + 256);
        assert_eq!(layout.scratch, layout.clip_work + 256);
        assert_eq!(layout.step_ctrl, layout.scratch + p.scratch + 2 * 256);
        assert_eq!(layout.bytes, layout.step_ctrl + 4 * 256);
        assert_eq!(size_of::<StepControl>(), 48);
        assert_eq!(std::mem::offset_of!(StepControl, common), 16);
        assert_eq!(size_of::<Recipe>(), 24);
        assert_eq!(size_of::<AdamRate>(), 28);
        assert_eq!(size_of::<ZClip4>(), 112);
        assert_eq!(size_of::<GradSpan>(), 24);
        assert_eq!(size_of::<AdamSpan>(), 48);
        assert_eq!(size_of::<CapSpan>(), 24);
        assert_eq!(size_of::<Router>(), 32);
        assert_eq!(p.cap_grid.blocks, 5);
        assert_eq!(p.caps[0].cols, -1);
        assert_eq!(p.caps[1].first, 1);
        assert_eq!(p.caps[1].cols, 64);
        for a in &p.adam {
            let g = p.groups.iter().find(|g| g.w == a.w).unwrap();
            assert_eq!(a.state_words as usize * 4, g.state);
            assert_eq!(a.grad, g.grad);
            assert_eq!(a.n as i32, g.n);
        }
    }

    #[test]
    fn polar_tuning_deduplicates_transposes_and_stays_in_scratch() {
        let cfg = KoraConfig::mini(KoraArch::Full);
        let opt = Optim510MConfig::default_for_config(&cfg);
        let mut params = entries();
        let mut transposed = params[1].clone();
        transposed.shape.swap(1, 2);
        if let ParamRole::NorMuon3D {
            out_dim, in_dim, ..
        } = &mut transposed.role
        {
            std::mem::swap(out_dim, in_dim);
        }
        params.push(transposed);
        let plan = Plan::build(&cfg, &opt, &params).unwrap();
        let tiles: Vec<_> = unique_polar_tiles(&plan.batches).collect();
        assert_eq!(
            tiles.iter().map(|t| t.polar_shape()).collect::<Vec<_>>(),
            [(2, 32, 64), (1, 64, 64), (4, 64, 96)]
        );
        for tile in tiles {
            let (batch, k, long) = tile.polar_shape();
            let (bytes, u, p) = tile.workspace(null_mut());
            let rect = (batch * k * long) as usize * 2;
            let sq = (batch * k * k) as usize * 2;
            assert!(p.x.addr() + rect <= p.product.addr());
            assert_eq!(u.addr(), p.product.addr());
            assert!(u.addr() + 2 * rect <= p.scale.addr());
            assert!(p.product.addr() + rect <= p.gram.addr());
            assert_eq!(p.square, p.product);
            assert!(p.gram.addr() + sq <= p.scale.addr());
            assert!(p.square.addr() + sq <= p.gram.addr());
            assert!(p.scale.addr() + 4 * batch as usize <= p.energy.addr());
            assert!(
                p.energy.addr() + 4 * (batch * tile.rows) as usize <= bytes
                    && bytes <= plan.scratch
            );
        }
    }

    #[test]
    fn packed_e5_and_experts_cover_every_matrix_once() {
        let cfg = KoraConfig::mini(KoraArch::Full);
        let mut ps = entries();
        ps.extend_from_within(0..2);
        for polar_express in [true, false] {
            let p = Plan::build(
                &cfg,
                &Optim510MConfig {
                    polar_express,
                    ..Default::default()
                },
                &ps,
            )
            .unwrap();
            assert_eq!(
                p.batches
                    .iter()
                    .map(|b| b.shape.polar_shape())
                    .collect::<Vec<_>>(),
                [(4, 32, 64), (2, 64, 64), (8, 64, 96)]
            );
            let mut seen = HashSet::new();
            for b in &p.batches {
                let mut next = 0;
                for &(idx, t, first) in &b.members {
                    assert_eq!(first, next);
                    assert_eq!((t.rows, t.cols), (b.shape.rows, b.shape.cols));
                    next += t.batch as usize;
                    let Update::Muon { tiles, .. } = &p.groups[idx].update else {
                        panic!()
                    };
                    let orig = tiles.iter().find(|s| s.rate == t.rate).unwrap();
                    assert_eq!(orig.row_offset, t.row_offset);
                    assert!(seen.insert((idx, t.row_offset)));
                }
                assert_eq!(next, b.shape.batch as usize);
            }
            assert_eq!(seen.len(), 6);
        }
    }

    #[test]
    fn expert_banks_respect_polar_budget_and_stay_whole() {
        for (cfg, per_batch) in [
            (KoraConfig::kora_150m(KoraArch::Full, 4096), 4),
            (KoraConfig::flagship_510m(KoraArch::Full, 4096), 1),
        ] {
            let (experts, out_dim, in_dim) = (cfg.experts, cfg.expert_width, cfg.d);
            let mut bank = entries()[1].clone();
            bank.shape = vec![experts, out_dim, in_dim];
            bank.numel = experts * out_dim * in_dim;
            bank.role = ParamRole::NorMuon3D {
                experts,
                out_dim,
                in_dim,
                mult: 50.,
                wd: BASE_WD,
            };
            let n = cfg.routed_sites().len();
            let p = Plan::build(&cfg, &Optim510MConfig::default(), &vec![bank; n]).unwrap();
            assert_eq!(p.batches.len(), n.div_ceil(per_batch));
            assert!(p.scratch <= POLAR_BUDGET);
            for b in &p.batches {
                assert_eq!(b.shape.batch as usize, experts * b.members.len());
                assert!(b.shape.workspace(null_mut()).0 <= p.scratch);
            }
            assert!(p.layout(n).unwrap().bytes - p.persistent <= POLAR_BUDGET + 65536);
        }
    }

    #[test]
    fn scan_grid_matches_raw_buffers_with_tails_padding_and_disabled_clip() {
        let cfg = KoraConfig::mini(KoraArch::Full);
        let mut ps = entries();
        ps[4].shape = vec![1025];
        ps[4].numel = 1025;
        // Force a second grid-stride iteration and a misaligned scalar span.
        ps[5].shape = vec![262148];
        ps[5].numel = 262148;
        ps[5].grad_ptr = ps[5].grad_ptr.wrapping_byte_add(4);
        for enable_zclip4 in [true, false] {
            let p = Plan::build(
                &cfg,
                &Optim510MConfig {
                    enable_zclip4,
                    ..Default::default()
                },
                &ps,
            )
            .unwrap();
            let mut visited: Vec<_> = ps.iter().map(|q| vec![false; q.numel]).collect();
            for block in 0..p.scan_grid.blocks {
                let i = p.grads.partition_point(|g| g.first <= block) - 1;
                let g = &p.grads[i];
                assert_eq!(g.grad, ps[i].grad_ptr.cast_const().cast());
                assert_eq!(
                    g.bucket,
                    ps[i]
                        .zclip_bucket
                        .filter(|_| enable_zclip4)
                        .map_or(-1, |b| b as i32)
                );
                assert!(block - g.first < g.blocks);
                let pack = if g.n.is_multiple_of(4) && g.grad.addr() & 15 == 0 {
                    4
                } else {
                    1
                };
                for lane in 0..256 {
                    let mut j = (block - g.first) * 256 + lane;
                    while j < g.n / pack {
                        for k in j * pack..(j + 1) * pack {
                            assert!(!std::mem::replace(&mut visited[i][k as usize], true));
                        }
                        j += g.blocks * 256;
                    }
                }
            }
            assert!(visited.into_iter().flatten().all(|v| v));
            assert!(aligned(4 * p.scan_grid.blocks as usize) + 8 * ps.len() <= p.scratch);
            for (i, span) in p.grads.iter().enumerate() {
                for x in [
                    0.0f32,
                    0.125,
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::MAX,
                ] {
                    let reject = if span.bucket < 0 {
                        !x.is_finite()
                    } else {
                        !(x * x).is_finite()
                    };
                    let original = !x.is_finite()
                        || (enable_zclip4 && ps[i].zclip_bucket.is_some() && !(x * x).is_finite());
                    assert_eq!(reject, original);
                }
            }
        }
    }

    #[test]
    fn custom_rows_uses_full_group_multiplier() {
        let cfg = KoraConfig::mini(KoraArch::Full);
        let mut opt = Optim510MConfig::default_for_config(&cfg);
        opt.muon_row_beta = 0.9;
        let plan = Plan::build(&cfg, &opt, &entries()).unwrap();
        let Update::Muon { tiles, .. } = &plan.groups[1].update else {
            panic!()
        };
        let recipe = plan.recipes[tiles[0].rate];
        assert_eq!(recipe.start, 50.0 * 1.5f64.sqrt());
        assert_eq!(recipe.end, recipe.start);
    }

    #[test]
    fn four_salt_hit_mask_uses_one_shared_input() {
        let cfg = KoraConfig::mini(KoraArch::Full);
        let opt = Optim510MConfig::default_for_config(&cfg);
        let mut params = entries();
        params[3].engram_hits_ptr = std::ptr::without_provenance(0x1000000);
        let p = Plan::build(&cfg, &opt, &params[3..4]).unwrap();
        assert_eq!(p.scratch, 4 * 128 * 16 + 2 * 4 * 128 + 256);
        assert!(!p.variants);
        params[3].engram_slices = 3;
        assert!(Plan::build(&cfg, &opt, &params).is_err());
    }

    #[test]
    fn reject_invalid_splits_and_bos_before_allocating() {
        let cfg = KoraConfig::mini(KoraArch::Full);
        let opt = Optim510MConfig::default_for_config(&cfg);
        for split in [
            vec![(1, 32, 64)],
            vec![(0, 32, 64)],
            vec![(1, 128, 32)],
            vec![(usize::MAX, 32, 64)],
        ] {
            let mut params = entries();
            if let ParamRole::NorMuon2D { split: s, .. } = &mut params[0].role {
                *s = split;
            }
            assert!(Plan::build(&cfg, &opt, &params).is_err());
        }
        let mut params = entries();
        params[2].bos_row = Some(128);
        assert!(Plan::build(&cfg, &opt, &params).is_err());
    }

    #[test]
    fn optional_paths_preserve_registry_and_scratch_bounds() {
        let cfg = KoraConfig::mini(KoraArch::Full);
        let mut opt = Optim510MConfig::default_for_config(&cfg);
        let params = entries();
        opt.enable_zclip4 = false;
        opt.enable_d1_sinkhorn = false;
        opt.enable_e4_hashguard = false;
        opt.polar_express = false;
        let p = Plan::build(&cfg, &opt, &params).unwrap();
        assert!(p.variants);
        assert_eq!(p.mask, 0);
        assert!(p.groups.iter().all(|g| g.bucket.is_none()));
        assert!(matches!(
            p.groups[2].update,
            Update::Table {
                generic: true,
                guarded: false,
                ..
            }
        ));
        assert_eq!(p.layout(0).unwrap().nonfinite_flag, p.persistent);
        assert_eq!(p.layout(0).unwrap().scratch, p.persistent + 256);
        let t = Plan::build(&cfg, &opt, &params[2..3]).unwrap();
        assert_eq!(t.scratch, 2 * 4 * 128 * 64 + 2 * 4 * 128 + 4 * 64);
    }
}
