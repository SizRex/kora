//! Synchronous B2..B32 decode. Every lane has distinct prompt content and a
//! private, independently resettable history. One clock interval covers all lanes.
use super::{Args, median};
use crate::metrics::{allocations, background_load, breakdown, cpu_times, peak_rss};
use anyhow::{Result, ensure};
use kora_rs_v27::{BatchSession, Model, Session, math::argmax};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::time::Instant;

fn lane_id(id: usize, lane: usize, vocab: usize, bos: usize) -> usize {
    if lane == 0 || id == bos {
        id
    } else {
        8 + (id + lane * 7919) % (vocab - 8)
    }
}

fn best(probabilities: &[f32], next: &mut [usize]) {
    let v = probabilities.len() / next.len();
    for (row, id) in probabilities.chunks_exact(v).zip(next) {
        *id = argmax(row);
    }
}

fn verify(
    model: &Model<'_>,
    session: &mut BatchSession<'_>,
    kernel: &str,
    batch: usize,
    len: usize,
) -> Result<Value> {
    let c = model.config();
    let mut ids = vec![0; batch * len];
    let mut digests = vec![Sha256::new(); batch];
    let mut single = Session::new(model, 1, kernel, false)?;
    for (i, row) in ids.chunks_exact_mut(batch).enumerate() {
        for (lane, id) in row.iter_mut().enumerate() {
            *id = if i == 0 || i == 3 + lane % 7 || (lane % 3 == 0 && i == 4) {
                c.bos_id
            } else {
                8 + (i % 11 * 197 + lane * 617) % (c.vocab_size - 8)
            };
        }
        let probs = session.advance(row, true)?;
        for (p, h) in probs.chunks_exact(c.vocab_size).zip(&mut digests) {
            h.update(bytemuck::cast_slice::<f32, u8>(p));
        }
        for (p, h) in session
            .logits()
            .chunks_exact(c.vocab_size)
            .zip(&mut digests)
        {
            h.update(bytemuck::cast_slice::<f32, u8>(p));
        }
    }
    for (lane, expected) in digests.into_iter().enumerate() {
        single.reset();
        let mut actual = Sha256::new();
        for row in ids.chunks_exact(batch) {
            let prediction = single.step(row[lane])?;
            actual.update(bytemuck::cast_slice::<f32, u8>(prediction.probabilities));
            actual.update(bytemuck::cast_slice::<f32, u8>(prediction.logits));
        }
        ensure!(
            actual.finalize() == expected.finalize(),
            "batch verification failed at lane {lane}"
        );
    }
    session.reset();
    Ok(json!({"lanes":batch,"rows_per_lane":len,"independent_bos":true,"bit_exact":true}))
}

pub fn bench(
    mut args: Args,
    model: &Model<'_>,
    threads: usize,
    kernel: &str,
    batch: usize,
) -> Result<Value> {
    let c = model.config();
    ensure!((2..=32).contains(&batch), "batch must be 1..=32");
    let runs = args.number("--runs", 3usize)?;
    let warmup = args.number("--warmup", 8usize)?;
    let verify_batch = args.take("--verify-batch").is_some();
    let continuation = args.ids("--continuation")?;
    let tokens = if let Some(y) = &continuation {
        y.len()
    } else {
        args.number("--tokens", 128usize)?
    };
    let ids = if let Some(x) = args.ids("--ids")? {
        x
    } else {
        let prompt = args.number("--prompt", 64usize)?;
        ensure!(prompt > 0 && prompt <= c.context, "invalid prompt length");
        (0..prompt)
            .map(|i| {
                if i == 0 {
                    c.bos_id
                } else {
                    8 + (i * 7919 + 71) % (c.vocab_size - 8)
                }
            })
            .collect()
    };
    args.finish()?;
    ensure!(
        (1..=100).contains(&runs)
            && tokens > 0
            && tokens.max(warmup) <= c.context
            && ids.len() <= c.context - tokens.max(warmup),
        "invalid batch benchmark shape"
    );
    ensure!(
        ids.iter()
            .chain(continuation.iter().flatten())
            .all(|&id| id < c.embedding_rows),
        "invalid token ID"
    );
    let capacity = ids.len() + tokens.max(warmup);
    let mut session = BatchSession::new(model, threads, kernel, batch, capacity)?;
    let verification = if verify_batch {
        verify(model, &mut session, kernel, batch, capacity.min(23))?
    } else {
        Value::Null
    };
    let mut prompt = vec![0; batch * ids.len()];
    for (row, &id) in prompt.chunks_exact_mut(batch).zip(&ids) {
        for (lane, tok) in row.iter_mut().enumerate() {
            *tok = lane_id(id, lane, c.vocab_size, c.bos_id);
        }
    }
    let mut next = vec![0; batch];
    let mut traces = vec![0u64; batch];
    let mut samples = Vec::with_capacity(runs);
    let mut decode = Vec::with_capacity(runs);
    let mut prefill = Vec::with_capacity(runs);
    for pass in 0..=runs {
        session.reset();
        traces.fill(0);
        let start = Instant::now();
        for (i, row) in prompt.chunks_exact(batch).enumerate() {
            let last = i + 1 == ids.len();
            let p = session.advance(row, last)?;
            if last {
                best(p, &mut next);
            }
        }
        let pre = start.elapsed().as_secs_f64();
        let pre_times = session.timings();
        session.clear_timings();
        let cpu = cpu_times();
        let before = allocations();
        let start = Instant::now();
        for step in 0..if pass == 0 { warmup } else { tokens } {
            if let Some(y) = &continuation {
                for (lane, tok) in next.iter_mut().enumerate() {
                    *tok = lane_id(y[step % tokens], lane, c.vocab_size, c.bos_id);
                }
            }
            let p = session.advance(&next, true)?;
            best(p, &mut next);
            for (trace, &id) in traces.iter_mut().zip(&next) {
                *trace = trace.wrapping_mul(65537).wrapping_add(id as u64);
            }
        }
        let duration = start.elapsed().as_secs_f64();
        let allocated = allocations() - before;
        let background = background_load(cpu, cpu_times());
        if pass == 0 {
            continue;
        }
        let t = session.timings();
        ensure!(
            allocated == 0,
            "{allocated} heap allocations in batch decode"
        );
        ensure!(
            t.expert_rows == 2 * tokens * batch * c.moe_layers.len(),
            "incorrect expert row count"
        );
        let p_rate = (ids.len() * batch) as f64 / pre;
        let d_rate = (tokens * batch) as f64 / duration;
        prefill.push(p_rate);
        decode.push(d_rate);
        samples.push(json!({"prefill_tps":p_rate,"decode_tps":d_rate,"prefill_seconds":pre,
            "decode_seconds":duration,"expert_rows":t.expert_rows,"trace":traces[0],"lane_traces":traces,
            "final_positions":session.positions(),"peak_rss_bytes":peak_rss(),"background_cpu_percent":background,
            "decode_allocations":cfg!(feature="allocation-check").then_some(allocated),
            "prefill_ms_per_token":breakdown(pre_times,ids.len()*batch),
            "decode_ms_per_token":breakdown(t,tokens*batch)}));
    }
    let rate = median(&mut decode);
    let rss = peak_rss();
    Ok(
        json!({"batch":batch,"runs":runs,"prompt_tokens":ids.len(),"decode_tokens":tokens,
        "decoded_per_run":tokens*batch,"input":if continuation.is_some() {"fixed"} else {"greedy"},
        "warmup_tokens":warmup,"samples":samples,"prefill_tps":median(&mut prefill),"decode_tps":rate,
        "per_lane_tps":rate/(batch as f64),"verification":verification,
        "peak_rss_bytes":rss,"peak_rss_mib":rss.map(|x|x as f64/1048576.)}),
    )
}
