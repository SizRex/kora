//! Resident native inference using wgpu compute. Only request data enters the
//! device after model loading. Normal decode reads one word per lane per cycle.
mod audit;
mod device;
mod kernels;
mod layout;
mod plan;
mod profile;
mod weights;

use crate::format::{Config, Image};
use crate::generate::{
    Answer, BatchResult, Engine, Options, Request, StreamingEngine, TokenSink, validate,
};
use crate::sampling::mix64;
use crate::tokenizer::Tokenizer;
use anyhow::{Result, ensure};
use device::{Batch, Runtime};
use layout::{BAYES, HEADER, LANES, Layout, PREFILL, SAMPLE, SPEC, TILE, lane_words};
use plan::Planner;
use std::time::Instant;
use weights::Weights;

/// Owns the device, pipelines and persistent model buffers. One owner may
/// serve many sequential requests, each with up to 64 independent lanes.
pub struct Gpu<'a> {
    c: &'a Config,
    runtime: Runtime,
    layout: Layout,
    weights: Weights,
    cache: Option<Batch>,
}

impl<'a> Gpu<'a> {
    /// With `vulkan` set, require Vulkan. Otherwise try Vulkan, DX12 and
    /// Metal in that order. Software rasterizers are excluded.
    pub fn new(image: &'a Image, tok: &Tokenizer, vulkan: bool) -> Result<Self> {
        let c = image.config();
        layout::supported(c)?;
        let layout = Layout::new(c);
        let mut weights = Weights::pack(image, tok)?;
        let runtime = Runtime::new(&image.header.mode, &layout, &weights, vulkan)?;
        // The schedule only needs offsets. Drop the temporary upload copy.
        weights.bytes = Vec::new();
        Ok(Self {
            c,
            runtime,
            layout,
            weights,
            cache: None,
        })
    }

    pub fn info(&self) -> serde_json::Value {
        self.runtime.info(self.cache.as_ref())
    }

    pub fn backend(&self) -> &'static str {
        match self.runtime.info.backend {
            wgpu::Backend::Vulkan => "vulkan",
            wgpu::Backend::Dx12 => "dx12",
            wgpu::Backend::Metal => "metal",
            _ => "gpu",
        }
    }

    fn initialize(&mut self, requests: &[Request], opt: Options) -> Result<u32> {
        validate(self.c, requests, opt)?;
        ensure!(!opt.graph, "--cuda-graph requires --device cuda");
        let batch = requests.len();
        let longest = requests.iter().map(|r| r.prompt.len()).max().unwrap();
        let capacity = requests
            .iter()
            .map(|r| r.prompt.len() + r.max_tokens)
            .max()
            .unwrap();
        let rows = batch * (TILE / batch).min(longest).max(2);
        let pitch = capacity.next_multiple_of(8).max(64).min(self.c.context);
        if !self
            .cache
            .as_ref()
            .is_some_and(|b| b.batch == batch && b.pitch >= pitch && b.rows >= rows)
        {
            self.cache = None;
            self.cache = Some(
                self.runtime
                    .allocate(self.c, &self.layout, batch, pitch, rows)?,
            );
        }
        let mut flags = if opt.spec { SPEC } else { 0 };
        if opt.bayes {
            flags |= BAYES;
        }
        let words = lane_words(self.c);
        let mut control = vec![0u32; LANES + batch * words];
        for (r, s) in requests
            .iter()
            .zip(control[LANES..].chunks_exact_mut(words))
        {
            if r.echo_limit != 0 {
                flags |= layout::ECHO;
            }
            s[0] = r.prompt.len() as u32;
            s[1] = r.max_tokens as u32;
            s[2] = r.sampling.temperature.to_bits();
            s[3] = r.sampling.top_p.to_bits();
            s[4] = r.echo_limit.min(self.c.context + 1) as u32;
            s[HEADER..HEADER + r.prompt.len()].copy_from_slice(&r.prompt);
            let stop = HEADER + self.c.context;
            for &id in &r.stops {
                s[stop + id as usize / 32] |= 1 << (id % 32);
            }
            let random = stop + self.c.vocab.div_ceil(32);
            let mut start = 0;
            for (i, &id) in r.prompt.iter().enumerate() {
                if id == 0 {
                    start = i as u32;
                }
                s[random + 2 * i] = start;
            }
            if r.sampling.temperature > 0. {
                flags |= SAMPLE;
                // The SplitMix64 stream is indexed by committed output position.
                // Precompute its 53-bit numerators once with the prompt. No RNG
                // state needs to be restored after rejecting an MTP proposal.
                for i in 0..r.max_tokens {
                    let z = r
                        .sampling
                        .seed
                        .wrapping_add(0x9e3779b97f4a7c15u64.wrapping_mul(i as u64 + 1));
                    let bits = mix64(z) >> 11;
                    let off = random + 2 * (r.prompt.len() + i);
                    s[off] = bits as u32;
                    s[off + 1] = (bits >> 32) as u32;
                }
            }
        }
        self.runtime
            .upload_request(self.cache.as_ref().unwrap(), &control);
        Ok(flags)
    }

    fn planner(&self) -> Planner<'_> {
        let b = self.cache.as_ref().unwrap();
        Planner {
            c: self.c,
            w: &self.weights,
            l: &self.layout,
            k: &self.runtime.kernels,
            batch: b.batch as u32,
            pitch: b.pitch as u32,
        }
    }

    fn run(
        &mut self,
        requests: &[Request],
        opt: Options,
        mut emit: Option<&mut TokenSink<'_>>,
    ) -> Result<BatchResult> {
        let start = Instant::now();
        let flags = self.initialize(requests, opt)?;
        let planner = self.planner();
        let b = self.cache.as_ref().unwrap();
        let max_prompt = requests.iter().map(|r| r.prompt.len()).max().unwrap();
        let chunk = TILE / b.batch;
        for offset in (0..max_prompt).step_by(chunk) {
            let count = chunk.min(max_prompt - offset);
            // A plain prefill only needs logits on the last row of each
            // lane. Bayesian inference needs every teacher distribution.
            let mut tile_flags = flags | PREFILL;
            if !opt.bayes {
                let end = offset + count;
                let mut endings = requests
                    .iter()
                    .map(|r| r.prompt.len())
                    .filter(|&n| n > offset && n <= end)
                    .peekable();
                if endings.peek().is_none() {
                    tile_flags |= layout::NO_LM;
                } else if endings.all(|n| n == end) {
                    tile_flags |= layout::LAST_ONLY;
                }
            }
            let plan = planner.tile(count as u32, tile_flags, offset as u32, None);
            self.runtime.execute(b, &plan, None)?;
        }
        let decode = planner.tile(if opt.spec { 2 } else { 1 }, flags, 0, None);
        let mut answers = vec![Answer::default(); b.batch];
        let mut output = vec![0u32; b.batch];
        let prefill_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut remaining = b.batch;
        let mut pending = None;
        let mut budget = requests.iter().map(|r| r.max_tokens).max().unwrap();
        'decode: while remaining > 0 {
            budget -= 1;
            self.runtime
                .replay(b, &decode, Some(&mut output), &mut pending, budget > 0)?;
            let mut progressed = false;
            for ((req, answer), &word) in requests.iter().zip(&mut answers).zip(&output) {
                if word == u32::MAX {
                    continue;
                }
                progressed = true;
                let id = word & 0xffff;
                let other = word >> 16;
                ensure!(
                    (id as usize) < self.c.vocab && answer.ids.len() < req.max_tokens,
                    "invalid GPU token or cursor"
                );
                let offered =
                    opt.spec && answer.ids.len() + 2 <= req.max_tokens && !req.stops.contains(&id);
                ensure!(
                    other == 0 || (offered && other as usize <= self.c.vocab),
                    "invalid speculative result"
                );
                answer.stats.main_calls += 1;
                answer.stats.offered += usize::from(offered);
                answer.ids.push(id);
                if let Some(sink) = &mut emit
                    && !sink(id)?
                {
                    break 'decode;
                }
                if other != 0 {
                    answer.stats.accepted += 1;
                    answer.ids.push(other - 1);
                    if let Some(sink) = &mut emit
                        && !sink(other - 1)?
                    {
                        break 'decode;
                    }
                }
                if answer.ids.len() == req.max_tokens
                    || req.stops.contains(answer.ids.last().unwrap())
                {
                    remaining -= 1;
                }
            }
            ensure!(progressed, "GPU stopped before completing the batch");
        }
        Ok(BatchResult {
            answers,
            prefill_s,
            decode_s: start.elapsed().as_secs_f64(),
        })
    }
}

impl Engine for Gpu<'_> {
    fn generate(
        &mut self,
        _: &Tokenizer,
        requests: &[Request],
        opt: Options,
    ) -> Result<BatchResult> {
        self.run(requests, opt, None)
    }
    fn gpu_info(&self) -> Option<serde_json::Value> {
        Some(self.info())
    }
}

impl StreamingEngine for Gpu<'_> {
    fn generate_stream(
        &mut self,
        _: &Tokenizer,
        request: &Request,
        opt: Options,
        emit: &mut TokenSink<'_>,
    ) -> Result<BatchResult> {
        self.run(std::slice::from_ref(request), opt, Some(emit))
    }
}
