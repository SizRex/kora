//! Synchronous ownership boundary for the resident CUDA backend. The only
//! per-request host data are token IDs, stop masks, flags and counters.
use crate::format::Image;
use crate::generate::{
    Answer, BatchResult, Engine, Options, Request, Stats, StreamingEngine, TokenSink, validate,
};
use crate::math::l2;
use crate::tokenizer::Tokenizer;
use anyhow::{Result, bail, ensure};
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr::NonNull;
use std::time::Instant;

#[repr(C)]
struct Config {
    vocab: i32,
    d: i32,
    layers: i32,
    heads: i32,
    kv: i32,
    ff: i32,
    context: i32,
    bi: i32,
    tri: i32,
    mem: i32,
    sem_heads: i32,
    side: i32,
    key: i32,
    value: i32,
    stride: i32,
    depth: i32,
    mtp: i32,
    witness: i32,
    confidence: i32,
    pointer: i32,
    theta: f32,
    static_count: i32,
    static_layers: [i32; 64],
}
#[repr(C)]
struct Input {
    len: i32,
    max_tokens: i32,
    echo_limit: i32,
    temperature: f32,
    seed: u64,
    top_p: f32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Default)]
struct Output {
    count: i32,
    accepted: i32,
    offered: i32,
    main_calls: i32,
}
#[repr(C)]
#[derive(Default)]
struct Times {
    prefill_s: f64,
    decode_s: f64,
}
const _: () = assert!(
    size_of::<Config>() == 86 * 4
        && size_of::<Input>() == 32
        && size_of::<Output>() == 16
        && size_of::<Times>() == 16
);

unsafe extern "C" {
    fn kr_error() -> *const c_char;
    fn kr_create(cfg: *const Config, ctx: *mut *mut c_void) -> i32;
    fn kr_upload(ctx: *mut c_void, name: *const c_char, values: *const f32, count: usize) -> i32;
    fn kr_fences(ctx: *mut c_void, transitions: *const u8, bytes: usize) -> i32;
    fn kr_generate(
        ctx: *mut c_void,
        batch: i32,
        flags: i32,
        requests: *const Input,
        prompts: *const i32,
        stops: *const u8,
        ids: *mut i32,
        results: *mut Output,
        times: *mut Times,
    ) -> i32;
    fn kr_stream_start(
        ctx: *mut c_void,
        flags: i32,
        request: *const Input,
        prompt: *const i32,
        stops: *const u8,
    ) -> i32;
    fn kr_stream_step(
        ctx: *mut c_void,
        offset: i32,
        capacity: i32,
        ids: *mut i32,
        result: *mut Output,
    ) -> i32;
    fn kr_destroy(ctx: *mut c_void);
}
fn status(code: i32) -> Result<()> {
    if code != 0 {
        // SAFETY: the C++ thread-local error string lives until the next API call.
        let msg = unsafe { CStr::from_ptr(kr_error()) }.to_string_lossy();
        bail!("CUDA backend: {msg}");
    }
    Ok(())
}

pub struct Cuda<'a> {
    ctx: NonNull<c_void>,
    config: &'a crate::format::Config,
}
impl Drop for Cuda<'_> {
    fn drop(&mut self) {
        // SAFETY: the non-cloneable owner releases the context exactly once.
        unsafe { kr_destroy(self.ctx.as_ptr()) }
    }
}

// Five possible suffixes: empty, one/two backticks, one/two tildes.
// Bit 3 is the parity change for complete, non-overlapping fences inside a token.
fn transition(mut state: u8, text: &[u8]) -> u8 {
    let mut parity = 0;
    for &b in text {
        state = match (b, state) {
            (96, 1) => 2,
            (126, 3) => 4,
            (96, 2) | (126, 4) => {
                parity ^= 8;
                0
            }
            (96, _) => 1,
            (126, _) => 3,
            _ => 0,
        }
    }
    state | parity
}

impl<'a> Cuda<'a> {
    pub fn new(image: &'a Image, tok: &Tokenizer) -> Result<Self> {
        let c = image.config();
        ensure!(
            c.layers <= 64
                && c.pointer_heads() <= 1
                && c.bi <= i32::MAX as usize
                && c.tri <= i32::MAX as usize,
            "CUDA supports up to 64 layers and single/disabled CopyDoc"
        );
        let mut cfg = Config {
            vocab: c.vocab as i32,
            d: c.d as i32,
            layers: c.layers as i32,
            heads: c.heads as i32,
            kv: c.kv as i32,
            ff: c.ff as i32,
            context: c.context as i32,
            bi: c.bi as i32,
            tri: c.tri as i32,
            mem: c.mem as i32,
            sem_heads: c.sem_heads as i32,
            side: c.sem_side as i32,
            key: c.sem_key as i32,
            value: c.value() as i32,
            stride: c.depth_stride.min(c.layers) as i32,
            depth: c.depth_route as i32,
            mtp: c.mtp as i32,
            witness: c.witness as i32,
            confidence: c.confidence_guard as i32,
            pointer: c.pointer_heads() as i32,
            theta: c.theta,
            static_count: 0,
            static_layers: [0; 64],
        };
        if c.static_engram {
            cfg.static_count = c.static_layers.len() as i32;
            for (dst, &v) in cfg.static_layers.iter_mut().zip(&c.static_layers) {
                *dst = v as i32;
            }
        }
        let mut ptr = std::ptr::null_mut();
        // SAFETY: kr_create copies the repr(C) descriptor and returns an owned handle.
        status(unsafe { kr_create(&cfg, &mut ptr) })?;
        let ctx = NonNull::new(ptr).ok_or_else(|| anyhow::anyhow!("null CUDA context"))?;
        let device = Self { ctx, config: c };
        for name in image.header.tensors.keys() {
            if name == "frequency" {
                continue;
            }
            // Matrix::read expands Q4_0 and Q8 into the same FP32 upload
            // buffer as BF16, one tensor at a time. Device GEMMs are unchanged.
            let mut data = image.vec(name);
            if name.ends_with(".k1") || name.ends_with(".k2") {
                for key in data.chunks_exact_mut(c.sem_key) {
                    l2(key, 1e-12);
                }
            }
            let key = CString::new(name.as_str())?;
            // SAFETY: synchronous upload. The CUDA context owns a separate copy.
            status(unsafe { kr_upload(ptr, key.as_ptr(), data.as_ptr(), data.len()) })?;
        }
        let mut fences = Vec::with_capacity(c.vocab * 5);
        for id in 0..c.vocab {
            let text = tok.text(&[id as u32]);
            for i in 0..5 {
                fences.push(transition(i, text.as_bytes()));
            }
        }
        status(unsafe { kr_fences(ptr, fences.as_ptr(), fences.len()) })?;
        Ok(device)
    }
}
impl Engine for Cuda<'_> {
    fn generate(
        &mut self,
        _: &Tokenizer,
        requests: &[Request],
        opt: Options,
    ) -> Result<BatchResult> {
        self.run_cuda(requests, opt, None)
    }
}

impl StreamingEngine for Cuda<'_> {
    fn generate_stream(
        &mut self,
        _: &Tokenizer,
        request: &Request,
        opt: Options,
        emit: &mut TokenSink<'_>,
    ) -> Result<BatchResult> {
        self.run_cuda(std::slice::from_ref(request), opt, Some(emit))
    }
}

impl Cuda<'_> {
    fn run_cuda(
        &mut self,
        requests: &[Request],
        opt: Options,
        emit: Option<&mut TokenSink<'_>>,
    ) -> Result<BatchResult> {
        let c = self.config;
        validate(c, requests, opt)?;
        let b = requests.len();
        let mut inputs = Vec::with_capacity(b);
        let mut prompts = vec![0i32; b * c.context];
        let mut stops = vec![0u8; b * c.vocab];
        for (i, r) in requests.iter().enumerate() {
            inputs.push(Input {
                len: r.prompt.len() as i32,
                max_tokens: r.max_tokens as i32,
                echo_limit: r.echo_limit.min(c.context + 1) as i32,
                temperature: r.sampling.temperature,
                top_p: r.sampling.top_p,
                seed: r.sampling.seed,
                reserved: 0,
            });
            for (j, &v) in r.prompt.iter().enumerate() {
                prompts[i * c.context + j] = v as i32;
            }
            for &v in &r.stops {
                stops[i * c.vocab + v as usize] = 1;
            }
        }
        let mut ids = vec![0i32; b * c.context];
        let mut results = vec![Output::default(); b];
        let mut times = Times::default();
        let flags = (opt.spec as i32) | ((opt.graph as i32) << 1) | ((opt.bayes as i32) << 2);
        if let Some(sink) = emit {
            ensure!(b == 1, "streaming requires a single lane");
            let req = &requests[0];
            let start = Instant::now();
            // SAFETY: one validated request, a full context and a vocabulary
            // mask. The native prefill copies the inputs before returning.
            status(unsafe {
                kr_stream_start(
                    self.ctx.as_ptr(),
                    flags,
                    inputs.as_ptr(),
                    prompts.as_ptr(),
                    stops.as_ptr(),
                )
            })?;
            times.prefill_s = start.elapsed().as_secs_f64();
            let start = Instant::now();
            let r = &mut results[0];
            let mut sent = 0;
            'decode: while sent < req.max_tokens {
                let offset = req.prompt.len() + sent;
                let capacity = (req.max_tokens - sent).min(2);
                let window = &mut ids[offset..offset + capacity];
                // SAFETY: the synchronous step writes at most two IDs to the
                // checked slice, and a single cumulative result. No callbacks
                // or Rust references cross an asynchronous CUDA boundary.
                status(unsafe {
                    kr_stream_step(
                        self.ctx.as_ptr(),
                        offset as i32,
                        capacity as i32,
                        window.as_mut_ptr(),
                        r,
                    )
                })?;
                let count = r.count as usize;
                ensure!(
                    count > sent && count <= sent + capacity,
                    "invalid CUDA stream count"
                );
                for &id in &window[..count - sent] {
                    ensure!((0..c.vocab as i32).contains(&id), "invalid CUDA token");
                    sent += 1;
                    if !sink(id as u32)? || req.stops.contains(&(id as u32)) {
                        r.accepted -= (count - sent) as i32;
                        r.count = sent as i32;
                        break 'decode;
                    }
                }
            }
            times.decode_s = start.elapsed().as_secs_f64();
        } else {
            // SAFETY: inputs and results have B entries, ID buffers are B*T, stops
            // is B*V. The native call synchronizes before returning and stores no
            // pointer into a Rust allocation, including during graph replay.
            status(unsafe {
                kr_generate(
                    self.ctx.as_ptr(),
                    b as i32,
                    flags,
                    inputs.as_ptr(),
                    prompts.as_ptr(),
                    stops.as_ptr(),
                    ids.as_mut_ptr(),
                    results.as_mut_ptr(),
                    &mut times,
                )
            })?;
        }
        let mut answers = Vec::with_capacity(b);
        for (i, r) in results.into_iter().enumerate() {
            ensure!(
                r.count > 0
                    && r.count as usize <= requests[i].max_tokens
                    && r.accepted >= 0
                    && r.accepted <= r.offered
                    && r.offered <= r.main_calls
                    && r.main_calls + r.accepted == r.count,
                "invalid CUDA counters on lane {i}"
            );
            let start = i * c.context + requests[i].prompt.len();
            let tokens = &ids[start..start + r.count as usize];
            ensure!(
                tokens.iter().all(|&id| (0..c.vocab as i32).contains(&id)),
                "invalid CUDA token"
            );
            answers.push(Answer {
                ids: tokens.iter().map(|&id| id as u32).collect(),
                stats: Stats {
                    accepted: r.accepted as usize,
                    offered: r.offered as usize,
                    main_calls: r.main_calls as usize,
                },
            });
        }
        Ok(BatchResult {
            answers,
            prefill_s: times.prefill_s,
            decode_s: times.decode_s,
        })
    }
}

#[cfg(feature = "cuda-sim")]
impl Cuda<'_> {
    pub fn test_prompt(&mut self, ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        unsafe extern "C" {
            fn kr_test_prompt(
                ctx: *mut c_void,
                tokens: *const i32,
                n: i32,
                scores: *mut f32,
                drafts: *mut f32,
                gates: *mut f32,
            ) -> i32;
        }
        ensure!(
            !ids.is_empty() && ids.len() <= 128 && ids.len() < self.config.context,
            "unsupported test tile"
        );
        let mut logits = vec![0.; ids.len() * self.config.vocab];
        let mut draft = vec![0.; logits.len()];
        let mut gates = vec![0.; ids.len()];
        // SAFETY: the CPU-only harness checks n and the source IDs and writes
        // N*V logits and drafts and N gates without retaining any Rust pointer.
        status(unsafe {
            kr_test_prompt(
                self.ctx.as_ptr(),
                ids.as_ptr().cast(),
                ids.len() as i32,
                logits.as_mut_ptr(),
                draft.as_mut_ptr(),
                gates.as_mut_ptr(),
            )
        })?;
        Ok((logits, draft, gates))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "cuda-sim")]
    #[test]
    fn exact_nucleus_against_sorted_cpu() {
        use crate::sampling::{Sampling, mix64};
        unsafe extern "C" {
            fn kr_test_sample(values: *mut f32, n: i32, req: Input, pos: i32, probs: i32) -> i32;
        }
        for n in [9usize, 127, 512, 32768] {
            for probs in [false, true] {
                for (i, p) in [0.00001, 0.1, 0.5, 0.95, 1.0].into_iter().enumerate() {
                    let s = Sampling {
                        seed: mix64(n as u64 + i as u64),
                        temperature: [0.03, 0.5, 1., 0.8, 2.][i],
                        top_p: p,
                    };
                    let r = Input {
                        len: 1,
                        max_tokens: 32,
                        echo_limit: 0,
                        seed: s.seed,
                        temperature: s.temperature,
                        top_p: s.top_p,
                        reserved: 0,
                    };
                    // Many ties, long zero runs and a ragged vocabulary.
                    let mut v: Vec<f32> = (0..n)
                        .map(|t| {
                            if i == 2 {
                                return 1.;
                            }
                            let x = (mix64(t as u64) % 41) as f32;
                            if probs { x / 41. } else { x - 16. }
                        })
                        .collect();
                    let expected = s.draw(&v, probs, i);
                    // SAFETY: the single-worker simulator uses exactly n float slots synchronously.
                    let actual = unsafe {
                        kr_test_sample(v.as_mut_ptr(), n as i32, r, i as i32, probs as i32)
                    };
                    assert_eq!(expected, actual as u32, "vocab={n}, p={p}, probs={probs}");
                }
            }
        }
    }

    #[cfg(feature = "cuda-sim")]
    #[test]
    fn concurrent_nucleus_matches_serial_for_all_128_workers() {
        use crate::sampling::{Sampling, mix64};
        unsafe extern "C" {
            fn kr_test_sample_cta(
                values: *mut f32,
                n: i32,
                req: Input,
                pos: i32,
                probs: i32,
            ) -> i32;
        }
        for (n, p, probs, flat) in [
            (9, 0.5, true, true),
            (257, 0.99, false, false),
            (32768, 0.95, true, false),
            (32768, 0.55, true, true),
            (32768, 1., false, false),
        ] {
            let mut values: Vec<_> = (0..n)
                .map(|i| {
                    if flat {
                        1.
                    } else {
                        (mix64(i as u64) % 301) as f32 / 302.
                    }
                })
                .collect();
            let sampling = Sampling {
                temperature: 0.8,
                top_p: p,
                seed: mix64(n as u64),
            };
            let req = Input {
                len: 1,
                max_tokens: 18,
                echo_limit: 0,
                temperature: 0.8,
                seed: sampling.seed,
                top_p: p,
                reserved: 0,
            };
            let expected = sampling.draw(&values, probs, 8);
            // SAFETY: the harness joins every worker before returning and never owns the vector.
            let actual =
                unsafe { kr_test_sample_cta(values.as_mut_ptr(), n, req, 8, probs as i32) };
            assert_eq!(actual, expected as i32);
        }
    }

    #[test]
    fn fence_transition_across_boundaries() {
        let mut state = 0;
        for piece in ["a\x60", "\x60", "\x60\x60", "~", "~~x"] {
            state = (state & 8) ^ transition(state & 7, piece.as_bytes());
        }
        assert_eq!(state, 0);
    }
}
