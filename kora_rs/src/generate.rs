use crate::cache::{Cache, Row};
use crate::format::Config;
use crate::guard::{Bayes, EchoGuard};
use crate::math::argmax;
use crate::model::{Features, Model};
use crate::pointer::{Prediction, predict};
use crate::sampling::Sampling;
use crate::tokenizer::Tokenizer;
use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde::Serialize;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
    pub stops: Vec<u32>,
    pub echo_limit: usize,
    pub sampling: Sampling,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    pub spec: bool,
    pub bayes: bool,
    pub graph: bool,
}

pub fn validate(c: &Config, requests: &[Request], opt: Options) -> Result<()> {
    ensure!((1..=64).contains(&requests.len()), "batch must be in 1..64");
    ensure!(!opt.spec || c.mtp, "--spec requires an MTP head");
    ensure!(
        !opt.bayes || c.pointer_heads() > 0,
        "--bayes-guard requires CopyDoc"
    );
    for (i, r) in requests.iter().enumerate() {
        r.sampling.validate()?;
        ensure!(
            !opt.bayes || r.sampling.temperature == 0.,
            "sampling requires --bayes-guard off"
        );
        ensure!(
            !r.prompt.is_empty()
                && r.max_tokens > 0
                && r.max_tokens < c.context
                && r.prompt.len() <= c.context - r.max_tokens,
            "request {i}: prompt ({}) + max_tokens ({}) must fit context {}",
            r.prompt.len(),
            r.max_tokens,
            c.context
        );
        ensure!(
            r.prompt
                .iter()
                .chain(&r.stops)
                .all(|&id| (id as usize) < c.vocab),
            "request {i}: out-of-range token"
        );
    }
    Ok(())
}
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Stats {
    pub accepted: usize,
    pub offered: usize,
    pub main_calls: usize,
}
impl Stats {
    pub fn acceptance(&self) -> f64 {
        self.accepted as f64 / self.offered.max(1) as f64
    }
}
#[derive(Default, Debug, Clone, Serialize)]
pub struct Answer {
    pub ids: Vec<u32>,
    pub stats: Stats,
}
pub struct BatchResult {
    pub answers: Vec<Answer>,
    pub prefill_s: f64,
    pub decode_s: f64,
}

pub trait Engine {
    #[cfg(feature = "gpu")]
    fn gpu_info(&self) -> Option<serde_json::Value> {
        None
    }
    fn generate(
        &mut self,
        tok: &Tokenizer,
        requests: &[Request],
        opt: Options,
    ) -> Result<BatchResult>;
}

/// Called synchronously for committed IDs only. Returning false ends the
/// request, including in the middle of an accepted speculative pair.
pub type TokenSink<'a> = dyn FnMut(u32) -> Result<bool> + Send + 'a;

pub trait StreamingEngine: Engine {
    fn generate_stream(
        &mut self,
        tok: &Tokenizer,
        request: &Request,
        opt: Options,
        emit: &mut TokenSink<'_>,
    ) -> Result<BatchResult>;
}

pub struct Sequence {
    pub answer: Answer,
    pub pending: Prediction,
    pub last: Vec<f32>,
    pub posterior: Option<Bayes>,
    pub echo: EchoGuard,
}
impl Sequence {
    fn done(&self, req: &Request) -> bool {
        self.answer.ids.len() >= req.max_tokens
            || self
                .answer
                .ids
                .last()
                .is_some_and(|id| req.stops.contains(id))
    }
    fn observe(&mut self, token: u32) {
        if let Some(b) = &mut self.posterior {
            if token == 0 {
                *b = Bayes::default();
            } else {
                self.pending.observe(b);
            }
        }
    }
}

pub struct CpuBatch<'a, 'b> {
    pub model: &'a Model<'b>,
    pub tok: &'a Tokenizer,
    pub requests: &'a [Request],
    pub caches: Vec<Cache>,
    pub states: Vec<Sequence>,
    pub with_draft: bool,
}

impl<'a, 'b> CpuBatch<'a, 'b> {
    pub fn prefill(
        model: &'a Model<'b>,
        tok: &'a Tokenizer,
        requests: &'a [Request],
        opt: Options,
    ) -> Result<Self> {
        Self::prefill_cached(model, tok, requests, opt, None)
    }

    fn prefill_cached(
        model: &'a Model<'b>,
        tok: &'a Tokenizer,
        requests: &'a [Request],
        opt: Options,
        cache: Option<Cache>,
    ) -> Result<Self> {
        let c = model.c;
        validate(c, requests, opt)?;
        ensure!(!opt.graph, "--cuda-graph requires --device cuda");
        let mut batch = Self {
            model,
            tok,
            requests,
            caches: match cache {
                Some(mut previous) => {
                    debug_assert_eq!(requests.len(), 1);
                    previous.reset();
                    vec![previous]
                }
                None => requests.iter().map(|_| Cache::new(c)).collect(),
            },
            states: requests
                .iter()
                .map(|r| Sequence {
                    answer: Answer::default(),
                    pending: Prediction::default(),
                    last: vec![0.; c.d],
                    posterior: opt.bayes.then(Bayes::default),
                    echo: EchoGuard::new(&r.prompt, r.echo_limit),
                })
                .collect(),
            with_draft: opt.spec,
        };
        let mut rows = Vec::with_capacity(128);
        for (lane, r) in requests.iter().enumerate() {
            for &id in &r.prompt {
                rows.push(batch.caches[lane].append(c, lane, id, false)?);
                if rows.len() == 128 {
                    batch.prefill_tile(&rows)?;
                    rows.clear();
                }
            }
        }
        if !rows.is_empty() {
            batch.prefill_tile(&rows)?;
        }
        Ok(batch)
    }

    fn prefill_tile(&mut self, rows: &[Row]) -> Result<()> {
        let c = self.model.c;
        let f = self.model.features(&mut self.caches, rows);
        let mut previous = Vec::new();
        let mut indices = Vec::new();
        let mut selected = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            let state = &mut self.states[row.lane];
            if self.with_draft {
                previous.extend_from_slice(&state.last);
            }
            state.last.copy_from_slice(f.hidden(i, c.d));
            if state.posterior.is_some() || row.pos + 1 == self.requests[row.lane].prompt.len() {
                selected.extend_from_slice(&state.last);
                indices.push(i);
            }
        }
        if self.with_draft {
            self.model.draft(&mut self.caches, rows, &previous, false)?;
        }
        let mut scores = self.model.emb.project(&selected);
        for (i, logits) in indices.into_iter().zip(scores.chunks_exact_mut(c.vocab)) {
            let row = rows[i];
            let state = &mut self.states[row.lane];
            if state.posterior.is_some() {
                state.observe(row.id);
            }
            let teacher = self.requests[row.lane].prompt.get(row.pos + 1).copied();
            state.pending = predict(
                logits,
                f.pointer(i),
                &self.caches[row.lane].ids[..=row.pos],
                state.posterior.as_ref(),
                1.,
                teacher,
                false,
            );
            let sampling = self.requests[row.lane].sampling;
            if sampling.temperature > 0. && teacher.is_none() {
                state.pending.next = sampling.draw(logits, f.pointer(i).is_some(), 0);
            }
        }
        Ok(())
    }

    fn commit(
        &mut self,
        f: &Features,
        row: Row,
        i: usize,
        logits: &mut [f32],
        prepared: Option<Prediction>,
    ) {
        let state = &mut self.states[row.lane];
        state.observe(row.id);
        state.answer.ids.push(row.id);
        state.pending = prepared.unwrap_or_else(|| {
            let echo = state.echo.scale(self.tok, &state.answer.ids, &[]);
            predict(
                logits,
                f.pointer(i),
                &self.caches[row.lane].ids[..=row.pos],
                state.posterior.as_ref(),
                echo,
                None,
                false,
            )
        });
        let sampling = self.requests[row.lane].sampling;
        if sampling.temperature > 0. {
            state.pending.next =
                sampling.draw(logits, f.pointer(i).is_some(), state.answer.ids.len());
        }
        state.last.copy_from_slice(f.hidden(i, self.model.c.d));
    }

    /// The override exists only for offline branch tests. A forced proposal
    /// still runs through the actual two-row main verifier before acceptance.
    pub fn step(&mut self, spec: bool, proposal_override: Option<u32>) -> Result<bool> {
        let c = self.model.c;
        ensure!(!spec || self.with_draft, "no MTP cache");
        let mut first = Vec::new();
        let mut previous = Vec::new();
        let mut trials = Vec::new();
        for (lane, (state, r)) in self.states.iter().zip(self.requests).enumerate() {
            if state.done(r) {
                continue;
            }
            let current = state.pending.next;
            first.push(self.caches[lane].append(c, lane, current, false)?);
            if self.with_draft {
                previous.extend_from_slice(&state.last);
            }
            trials.push(
                spec && state.answer.ids.len() + 2 <= r.max_tokens && !r.stops.contains(&current),
            );
        }
        if first.is_empty() {
            return Ok(false);
        }
        let draft = if self.with_draft {
            self.model.draft(
                &mut self.caches,
                &first,
                &previous,
                trials.iter().any(|&v| v),
            )?
        } else {
            Vec::new()
        };
        let mut rows = Vec::with_capacity(first.len() * 2);
        for (i, &row) in first.iter().enumerate() {
            rows.push(row);
            if trials[i] {
                let proposed = proposal_override
                    .unwrap_or_else(|| argmax(&draft[i * c.vocab..(i + 1) * c.vocab]) as u32);
                rows.push(self.caches[row.lane].append(c, row.lane, proposed, true)?);
            }
        }
        let f = self.model.features(&mut self.caches, &rows);
        let mut scores = self.model.emb.project(&f.h);
        // With a frozen gate, each verifier row sees just its own prefix.
        // The online Bayesian path observes committed rows in strict order.
        let predictions: Vec<Prediction> = if scores.len() >= 65536
            && rows.len() >= 4
            && self.states[0].posterior.is_none()
            && rayon::current_num_threads() > 1
        {
            scores
                .par_chunks_exact_mut(c.vocab)
                .enumerate()
                .map(|(i, logits)| {
                    let row = rows[i];
                    let lane = &self.states[row.lane];
                    let ids = &self.caches[row.lane].ids[..=row.pos];
                    let suffix = &ids[row.pos - usize::from(row.trial)..];
                    let echo = lane.echo.scale(self.tok, &lane.answer.ids, suffix);
                    predict(logits, f.pointer(i), ids, None, echo, None, false)
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut accepted_rows = Vec::new();
        previous.clear();
        let mut i = 0;
        for (&row, trial) in first.iter().zip(trials) {
            self.commit(
                &f,
                row,
                i,
                &mut scores[i * c.vocab..(i + 1) * c.vocab],
                predictions.get(i).copied(),
            );
            let state = &mut self.states[row.lane];
            state.answer.stats.main_calls += 1;
            i += 1;
            if trial {
                let proposed = rows[i];
                let accept = state.pending.next == proposed.id;
                state.answer.stats.offered += 1;
                self.caches[row.lane].finish_pair(c, accept);
                if accept {
                    state.answer.stats.accepted += 1;
                    previous.extend_from_slice(&state.last);
                    accepted_rows.push(proposed);
                    self.commit(
                        &f,
                        proposed,
                        i,
                        &mut scores[i * c.vocab..(i + 1) * c.vocab],
                        predictions.get(i).copied(),
                    );
                }
                i += 1;
            }
        }
        if !accepted_rows.is_empty() {
            self.model
                .draft(&mut self.caches, &accepted_rows, &previous, false)?;
        }
        debug_assert!(
            self.caches
                .iter()
                .all(|cache| cache.valid(c, self.with_draft))
        );
        Ok(true)
    }
}

impl Engine for Model<'_> {
    fn generate(
        &mut self,
        tok: &Tokenizer,
        requests: &[Request],
        opt: Options,
    ) -> Result<BatchResult> {
        self.run_cpu(tok, requests, opt, None)
    }
}

impl StreamingEngine for Model<'_> {
    fn generate_stream(
        &mut self,
        tok: &Tokenizer,
        request: &Request,
        opt: Options,
        emit: &mut TokenSink<'_>,
    ) -> Result<BatchResult> {
        self.run_cpu(tok, std::slice::from_ref(request), opt, Some(emit))
    }
}

impl Model<'_> {
    fn run_cpu(
        &mut self,
        tok: &Tokenizer,
        requests: &[Request],
        opt: Options,
        mut emit: Option<&mut TokenSink<'_>>,
    ) -> Result<BatchResult> {
        // Stay on the Rayon pool across layers, avoiding a handoff for each projection.
        rayon::scope(|_| {
            let start = Instant::now();
            let cache = if emit.is_some() {
                self.stream_cache.take()
            } else {
                None
            };
            let mut b = CpuBatch::prefill_cached(self, tok, requests, opt, cache)?;
            let prefill_s = start.elapsed().as_secs_f64();
            let start = Instant::now();
            let mut sent = 0;
            'decode: while b.step(opt.spec, None)? {
                if let Some(sink) = &mut emit {
                    let answer = &mut b.states[0].answer;
                    while sent < answer.ids.len() {
                        let id = answer.ids[sent];
                        sent += 1;
                        if !sink(id)? {
                            // A textual stop can precede the second ID of an MTP pair.
                            answer.stats.accepted -= answer.ids.len() - sent;
                            answer.ids.truncate(sent);
                            break 'decode;
                        }
                    }
                }
            }
            let decode_s = start.elapsed().as_secs_f64();
            let answers = b.states.into_iter().map(|s| s.answer).collect();
            if emit.is_some() {
                self.stream_cache = b.caches.pop();
            }
            Ok(BatchResult {
                answers,
                prefill_s,
                decode_s,
            })
        })
    }
}
