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
    path::Path,
    ptr::{null, null_mut},
    sync::Arc,
};

const BASE_WD: f32 = 0.03;
const SINK_GAMMA: f64 = 0.98;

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
    /// Pass a floor of 0.020 for D3 or 0.045 for J3. Step zero is the
    /// pre-warmup boundary. Values beyond the horizon hold the last rate.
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
            min_lr_ratio,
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

impl Optim510MConfig {
    /// All pretraining sizes share the Adam peak. The registry supplies the
    /// full per-role multiplier (including the Muon aspect ratio) and decay.
    pub fn default_for_config(_cfg: &KoraConfig) -> Self {
        Self {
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
extern "C" __global__ void moe_router_bias_update_kernel(
    float *bias, float *ema, float *counts, int experts,
    const StepControl *ctrl, float clip) {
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
"#;

#[repr(C)]
struct StepControl {
    lr: f64,
    taper: f64,
    common: AdamRate, // common.wd holds the step's decay scale.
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
using BF=unsigned short;
D BF bf(float x) {
    unsigned v=__float_as_uint(x);
    return (v&0x7fffffffu)>0x7f800000u ? 0x7fc0u : (v+0x7fffu+((v>>16)&1u))>>16;
}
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
                 int r,int c,float beta,const Rate *rate,float wd){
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
K table_commit(Tab p,const float *u,int guarded){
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
        let u = take(4 * n).cast();
        let p = PolarBuffers {
            x: take(2 * n).cast(),
            product: take(2 * n).cast(),
            gram: take(2 * sq).cast(),
            square: take(2 * sq).cast(),
            scale: take(4 * b).cast(),
            energy: take(4 * b * r).cast(),
        };
        (bytes, u, p)
    }
}

enum Update {
    Adam {
        rate: usize,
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

fn unique_polar_tiles(groups: &[Group]) -> impl Iterator<Item = Tile> + '_ {
    let mut seen = HashSet::new();
    groups
        .iter()
        .filter_map(|g| match &g.update {
            Update::Muon { tiles, .. } => Some(tiles),
            _ => None,
        })
        .flatten()
        .copied()
        .filter(move |tile| seen.insert(tile.polar_shape()))
}

#[derive(Default)]
struct Plan {
    groups: Vec<Group>,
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
        Ok(plan)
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
            self.scratch = self.scratch.max(aligned(4 * n.div_ceil(256).min(1024)));
        }
        let mut extra = 0;
        let update = match &p.role {
            ParamRole::AdamW { group, mult, wd } => {
                extra = aligned(4 * n);
                Update::Adam {
                    rate: self.rate(group, *mult, *wd)?,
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
                    self.scratch = self.scratch.max(tile.workspace(null_mut()).0);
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

    fn layout(&self) -> Result<Layout, String> {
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
        let scratch = take(self.scratch)?;
        let rates = take(self.recipes.len() * size_of::<AdamRate>())?;
        let recipes = take(self.recipes.len() * size_of::<Recipe>())?;
        let step_ctrl = take(size_of::<StepControl>())?;
        Ok(Layout {
            step_ctrl,
            clip,
            scratch,
            rates,
            recipes,
            bytes: bytes.max(256),
        })
    }
}

struct Layout {
    step_ctrl: usize,
    clip: usize,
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
    routers: Vec<MoeRouterBiasEntry>,
    mask: i32,
    hip: Arc<HipRuntime>,
    ops: Arc<MoeCeOptimKernels>,
    blas: Arc<RocblasHandle>,
    stream: *mut c_void,
    arena: GpuArena,
    base: *mut u8,
    clip: *mut ZClip4,
    scratch: *mut u8,
    rates: *mut AdamRate,
    recipes: *const Recipe,
    rate_count: i32,
    step_ctrl: *mut StepControl,
    write_step_ctrl: HipFunction,
    set_rates: HipFunction,
    mask_engram: HipFunction,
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
    params: &[ParamEntry],
    mask: i32,
    routers: &[MoeRouterBiasEntry],
    persistent_bytes: usize,
) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    fnv1a_u64(&mut h, &(params.len() as u64).to_le_bytes());
    fnv1a_u64(&mut h, &mask.to_le_bytes());
    fnv1a_u64(&mut h, &(routers.len() as u64).to_le_bytes());
    fnv1a_u64(&mut h, &(persistent_bytes as u64).to_le_bytes());
    for p in params {
        fnv1a_u64(&mut h, p.name.as_bytes());
        fnv1a_u64(&mut h, &(p.numel as u64).to_le_bytes());
        for &d in &p.shape {
            fnv1a_u64(&mut h, &(d as u64).to_le_bytes());
        }
        let role_tag: u8 = match p.role {
            ParamRole::NorMuon2D { .. } => 1,
            ParamRole::NorMuon3D { .. } => 2,
            ParamRole::Sinkhorn { .. } => 3,
            ParamRole::AdamW { .. } => 4,
        };
        fnv1a_u64(&mut h, &[role_tag]);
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
        let layout = plan.layout()?;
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
        let variants = if plan.variants {
            Some(Variants::new(&helpers)?)
        } else {
            None
        };
        blas.set_stream(stream)?;
        blas.set_pointer_mode(RocblasPointerMode::Host)?;
        let mut arena = GpuArena::new(&hip, layout.bytes)?;
        let base = arena.alloc_bytes(layout.bytes)?.ptr.cast::<u8>();
        let recipes = base.wrapping_add(layout.recipes).cast::<Recipe>();
        // Copy immutable group metadata once. Only persistent state and clip
        // history need clearing. Scratch and rates are overwritten before use.
        unsafe {
            hip.memcpy_raw(
                recipes.cast(),
                plan.recipes.as_ptr().cast(),
                std::mem::size_of_val(plan.recipes.as_slice()),
                HipMemcpyKind::HostToDevice,
            )?;
            hip.memset_async_raw(base.cast(), 0, layout.scratch, stream.raw())?;
        }
        let persistent_bytes = plan.persistent;
        let state_signature =
            compute_state_signature(params, plan.mask, moe_biases, persistent_bytes);
        let optimizer = Self {
            opt_graph: None,
            opt: opt_cfg,
            groups: plan.groups,
            routers: moe_biases.to_vec(),
            mask: plan.mask,
            hip,
            ops,
            blas,
            stream: stream.raw(),
            arena,
            base,
            clip: base.wrapping_add(layout.clip).cast(),
            scratch: base.wrapping_add(layout.scratch),
            rates: base.wrapping_add(layout.rates).cast(),
            recipes,
            rate_count: plan.recipes.len() as i32,
            step_ctrl: base.wrapping_add(layout.step_ctrl).cast(),
            write_step_ctrl,
            set_rates,
            mask_engram,
            variants,
            _helpers: helpers,
            router,
            _router: router_module,
            persistent_bytes,
            state_signature,
            completed: 0,
        };
        optimizer.tune_polar_gemms(stream)?;
        Ok(optimizer)
    }

    fn tune_polar_gemms(&self, stream: &HipStream) -> Result<(), String> {
        let ty = RocblasDatatype::Bf16;
        let mut cleared = 0;
        for tile in unique_polar_tiles(&self.groups) {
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

    /// Save full GPU optimizer state (moments, row EMAs, ZClip-4 history, and step counter)
    /// into a self-verifying `KBIN0001` archive for bit-exact `--resume`.
    pub fn save_state_kbin(&self, stream: &HipStream) -> Result<KbinFile, String> {
        if stream.raw() != self.stream {
            return Err("Optimizer stream changed".into());
        }
        stream.synchronize()?;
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
        self.completed = completed_i32 as usize;
        self.opt_graph = None;
        stream.synchronize()?;
        Ok(self.completed)
    }

    /// Enqueue a complete update using the configured `router_bias_gamma`.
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

    /// Enqueue a complete update with an explicit per-step MoE router bias rate.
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
        if self.opt_graph.is_none() {
            // Warm up every kernel and rocBLAS solution once (both cold start
            // and resumed start), then capture into a single hipGraphExec_t.
            self.step_body(wd_scale, stream)?;
            self.completed = step_idx;
            if !self.groups.is_empty() || !self.routers.is_empty() {
                self.opt_graph = Some((key, self.capture_step(wd_scale, stream)?));
            }
            return Ok(());
        }
        if let Some((old_key, graph)) = &self.opt_graph {
            if *old_key == key {
                graph.launch(stream)?;
            } else {
                // Muon and Sinkhorn accept decay by value.
                let graph = self.capture_step(wd_scale, stream)?;
                graph.launch(stream)?;
                self.opt_graph = Some((key, graph));
            }
        } else {
            self.step_body(wd_scale, stream)?;
        }
        self.completed = step_idx;
        Ok(())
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
            lr: 0.0,
            wd: wd_scale,
            b1: opt.beta1,
            b2: opt.beta2,
            eps: opt.eps,
            bc1: 1.0 - opt.beta1.powi(step_idx as i32),
            bc2: 1.0 - opt.beta2.powi(step_idx as i32),
        };
        // SAFETY: HIP copies launch arguments by value. The arena outlives
        // all reads and this stream orders each write after the prior replay.
        if self.rate_count != 0 || !self.routers.is_empty() {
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
            if self.mask != 0 {
                let sq = self
                    .clip
                    .byte_add(std::mem::offset_of!(ZClip4, sq))
                    .cast::<f32>();
                self.hip
                    .memset_async_raw(sq.cast(), 0, size_of::<[f32; 4]>(), stream.raw())?;
                for g in &self.groups {
                    if let Some(b) = g.bucket {
                        self.ops.sq_norm_accumulate_f32(
                            stream,
                            g.grad,
                            g.n,
                            self.scratch.cast(),
                            sq,
                            b as usize,
                        )?;
                    }
                }
                self.ops
                    .zclip4_compute_scales(stream, self.clip, self.mask)?;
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
            for g in &self.groups {
                let (scale, bucket) = match g.bucket {
                    Some(b) => (
                        self.clip
                            .byte_add(std::mem::offset_of!(ZClip4, scale))
                            .cast::<f32>()
                            .cast_const(),
                        b as i32,
                    ),
                    None => (null(), 0),
                };
                let mom = self.base.add(g.state).cast::<f32>();
                let aux = mom.byte_add(aligned(4 * g.n as usize));
                match &g.update {
                    Update::Adam { rate } => {
                        self.ops.adamw_bf16_sync(
                            stream,
                            g.w,
                            g.grad,
                            mom,
                            aux,
                            g.shadow,
                            scale,
                            bucket,
                            g.n,
                            1,
                            self.rates.add(*rate),
                            null(),
                        )?;
                    }
                    Update::Muon { tiles, wd } => {
                        for &tile in tiles {
                            let Tile {
                                batch,
                                rows: r,
                                cols: c,
                                row_offset,
                                rate,
                            } = tile;
                            let offset = row_offset * c as usize;
                            let w = g.w.add(offset);
                            let shadow = if g.shadow.is_null() {
                                null_mut()
                            } else {
                                g.shadow.add(offset)
                            };
                            let ema = aux.add(row_offset);
                            let (_, u, p) = tile.workspace(self.scratch);
                            self.ops.nesterov_lookahead_f32(
                                stream,
                                mom.add(offset),
                                g.grad.add(offset),
                                u,
                                null_mut(),
                                scale,
                                bucket,
                                batch,
                                r,
                                c,
                                opt.muon_beta,
                                false,
                                false,
                                1.0,
                                null(),
                            )?;
                            if opt.polar_express {
                                self.ops
                                    .polar_express4_gpu(stream, &self.blas, u, batch, r, c, p)?;
                            } else {
                                self.variants
                                    .as_ref()
                                    .unwrap()
                                    .polar5(stream, &self.blas, tile, u, p)?;
                            }
                            let decay = wd * wd_scale;
                            if opt.muon_row_beta == 0.95 {
                                self.ops.cautious_muon_update_bf16_sync(
                                    stream,
                                    w,
                                    shadow,
                                    ema,
                                    self.rates.add(rate).cast(),
                                    decay,
                                    batch,
                                    r,
                                    c,
                                    false,
                                    p,
                                )?;
                            } else {
                                launch!(
                                    self.variants.as_ref().unwrap().rows,
                                    stream,
                                    batch,
                                    256,
                                    w,
                                    shadow,
                                    p.x,
                                    ema,
                                    p.energy,
                                    r,
                                    c,
                                    opt.muon_row_beta,
                                    self.rates.add(rate),
                                    decay
                                )?;
                            }
                        }
                    }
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
            for b in &self.routers {
                launch!(
                    self.router,
                    stream,
                    1,
                    64,
                    b.bias_ptr,
                    b.ema_ptr,
                    b.counts_ptr,
                    b.experts as i32,
                    self.step_ctrl,
                    opt.router_bias_clip
                )?;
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
            launch!(v.commit, s, p.cols, 256, p, out, guarded as i32)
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
    ]
}

/// Explicit live verification. All readbacks and waits are outside step().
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
        if clip.steps != [step as i32; 4] || !clip.scale.iter().all(|&x| x > 0.0 && x < 1.0) {
            return Err(format!("ZClip-4 failed at step {step}: {:?}", clip.scale));
        }
        for (p, (master, shadow, _grad, prev)) in params.iter().zip(&mut storage) {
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
                let mult = if group == "canon" {
                    [10.0, 6.25, 2.5][step - 1]
                } else {
                    mult
                };
                let rate = (opt.peak_lr * mult) as f32;
                let expected = prev[0] * (1.0 - rate * wd) - rate * scaled / (scaled + opt.eps);
                if (next[0] - expected).abs() > 5e-8 {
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
            optimizer.scratch.addr() - optimizer.base.addr(),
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
    // Verify save_state_kbin -> fresh Optim510MHip::load_state_kbin -> bit-exact resumed step 7!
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
        opt.clone(),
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
    stream.synchronize()?;
    let mut resumed_snap = snapshot()?;
    // Refresh optimizer state region from resumed_opt's own arena to compare weights/bias/ema/counts.
    resumed_snap[0] = {
        let len = resumed_opt.scratch.addr() - resumed_opt.base.addr();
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
        "{arch}: {} steps, bit-exact graph + resume replay, E5, MoE commit_load_1d, D1, E4, AdamW, ZClip-4, BF16 passed ({} state bytes)",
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
        let layout = p.layout().unwrap();
        assert_eq!(
            p.scratch,
            8 * 4 * 96 * 64 + 4 * 4 * 64 * 64 + 256 + 4 * 4 * 96
        );
        assert_eq!(layout.scratch, p.persistent + 256);
        assert_eq!(layout.step_ctrl, p.persistent + p.scratch + 3 * 256);
        assert_eq!(layout.bytes, layout.step_ctrl + 256);
        assert_eq!(size_of::<StepControl>(), 48);
        assert_eq!(std::mem::offset_of!(StepControl, common), 16);
        assert_eq!(size_of::<Recipe>(), 24);
        assert_eq!(size_of::<AdamRate>(), 28);
        assert_eq!(size_of::<ZClip4>(), 112);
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
        let tiles: Vec<_> = unique_polar_tiles(&plan.groups).collect();
        assert_eq!(
            tiles.iter().map(|t| t.polar_shape()).collect::<Vec<_>>(),
            [(2, 32, 64), (1, 64, 64), (4, 64, 96)]
        );
        for tile in tiles {
            let (batch, k, long) = tile.polar_shape();
            let (bytes, _, p) = tile.workspace(null_mut());
            let rect = (batch * k * long) as usize * 2;
            let sq = (batch * k * k) as usize * 2;
            assert!(p.x.addr() + rect <= p.product.addr());
            assert!(p.product.addr() + rect <= p.gram.addr());
            assert!(p.gram.addr() + sq <= p.square.addr());
            assert!(p.square.addr() + sq <= bytes && bytes <= plan.scratch);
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
        assert_eq!(p.layout().unwrap().scratch, p.persistent);
        let t = Plan::build(&cfg, &opt, &params[2..3]).unwrap();
        assert_eq!(t.scratch, 2 * 4 * 128 * 64 + 2 * 4 * 128 + 4 * 64);
    }
}
