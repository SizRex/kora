//! Independent, fail-closed checks against a PyTorch JSON dump. No weight
//! mutation or proposal shortcut is used by the verifier.
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gpu")]
pub use gpu::verify_gpu;

use crate::cache::Cache;
use crate::generate::{CpuBatch, Engine, Options, Request, validate};
use crate::guard::{Bayes, EchoGuard, factor};
use crate::math::argmax;
use crate::model::Model;
use crate::pointer::{Prediction, predict};
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

#[derive(Deserialize)]
struct Reference {
    prompt: Vec<u32>,
    logits: Vec<Vec<f32>>,
    lm_logits: Option<Vec<Vec<f32>>>,
    mtp_logits: Option<Vec<Vec<f32>>>,
    argmax: Vec<u32>,
    ids: Vec<u32>,
    slots: Option<Vec<u32>>,
    lambda: Option<Vec<f32>>,
    lift: Option<Vec<f32>>,
    #[serde(default)]
    tokenization: Vec<(String, Vec<u32>)>,
    #[serde(default)]
    echo: Vec<EchoCase>,
    bayes: Option<BayesCase>,
    #[serde(default)]
    rollback: bool,
    #[serde(default)]
    guarded: bool,
    #[serde(default)]
    echo_limit: usize,
    bayes_ids: Option<Vec<u32>>,
    #[serde(default)]
    snapshots: Vec<Snapshot>,
    spec_counts: Option<[usize; 2]>,
}
#[derive(Deserialize)]
struct Snapshot {
    turn: usize,
    ids: Vec<u32>,
    start: usize,
    next: u32,
    hidden: Vec<f32>,
    kv: Vec<Vec<f32>>,
    draft: Vec<f32>,
    copy: Vec<f32>,
    alignment: Vec<f32>,
}
#[derive(Deserialize)]
struct EchoCase {
    prompt: Vec<u32>,
    limit: usize,
    output: Vec<u32>,
    expected: f32,
}
#[derive(Deserialize)]
struct BayesCase {
    rows: Vec<[f64; 4]>,
    bits64: f64,
    bits16: f64,
    adjusted64: Vec<f64>,
    online32: Vec<f32>,
}

fn max_diff(a: &[f32], b: &[f32]) -> Result<f32> {
    ensure!(
        a.len() == b.len(),
        "reference length {} vs {}",
        a.len(),
        b.len()
    );
    let mut delta = 0f32;
    for (&x, &y) in a.iter().zip(b) {
        ensure!(x.is_finite() && y.is_finite(), "nonfinite logits");
        delta = delta.max((x - y).abs());
    }
    Ok(delta)
}

fn bayes_case(b: &BayesCase) -> Result<Value> {
    let (mut d, mut guard) = ([0f64; 4], Bayes::default());
    let (mut bits64, mut bits16, mut max_adjusted, mut max_online) = (0f64, 0f64, 0f64, 0f32);
    ensure!(
        b.rows.len() == b.adjusted64.len()
            && b.online32.len() == b.rows.len()
            && !b.rows.is_empty(),
        "bad Bayesian trace"
    );
    for (i, &[g, base, kora, bos]) in b.rows.iter().enumerate() {
        if bos != 0. {
            d = [0.; 4];
            guard = Bayes::default();
        }
        let weight = factor(d, g);
        let bits = |w: f64| {
            let m = base.max(kora);
            -(m + ((1. - w) * (base - m).exp() + w * (kora - m).exp()).ln())
                / std::f64::consts::LN_2
        };
        bits64 += bits(weight);
        bits16 += bits(guard.weight64(g));
        max_adjusted = max_adjusted.max((g * weight - b.adjusted64[i]).abs());
        max_online = max_online.max((guard.predict(g as f32) - b.online32[i]).abs());
        let j = [0.05, 0.15, 0.35].iter().filter(|&&c| g >= c).count();
        d[j] += kora - base;
        guard.observe(g as f32, base as f32, kora as f32);
    }
    let err64 = (bits64 - b.bits64).abs();
    let err16 = (bits16 - b.bits16).abs();
    ensure!(
        err64 < 1e-11 && err16 < 1e-11 && max_adjusted < 1e-12 && max_online < 2e-7,
        "Bayesian guard drift: {err64}, {err16}, {max_adjusted}, {max_online}"
    );
    Ok(
        json!({"rows":b.rows.len(),"state_bytes":std::mem::size_of::<Bayes>(),"fp64_error_bits":err64,
       "fp32_state_fp64_scoring_error_bits":err16,"fp64_adjusted_max_diff":max_adjusted,"online_fp32_max_diff":max_online}),
    )
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
fn pred_values(p: Prediction) -> [f32; 4] {
    [p.original_gate, p.lambda, p.log_base, p.log_kora]
}

fn compare_state(serial: &CpuBatch<'_, '_>, spec: &CpuBatch<'_, '_>) -> Result<()> {
    for (x, y) in serial.caches.iter().zip(&spec.caches) {
        ensure!(
            x.ids == y.ids && x.starts == y.starts,
            "IDs or BOS cursor diverged"
        );
        ensure!(
            x.valid(serial.model.c, true) && y.valid(spec.model.c, true),
            "cache length or dangling transaction"
        );
        for (i, (a, b)) in x.layers.iter().zip(&y.layers).enumerate() {
            ensure!(same(a, b), "KV mismatch at layer {i}");
        }
        ensure!(
            same(&x.pointer, &y.pointer) && same(&x.alignment, &y.alignment),
            "CopyDoc or Witness state mismatch"
        );
        ensure!(same(&x.draft, &y.draft), "MTP cache mismatch");
    }
    for (x, y) in serial.states.iter().zip(&spec.states) {
        ensure!(
            x.answer.ids == y.answer.ids && x.pending.next == y.pending.next,
            "speculative argmax mismatch"
        );
        ensure!(
            same(&x.last, &y.last) && same(&pred_values(x.pending), &pred_values(y.pending)),
            "speculative hidden, gate or evidence mismatch"
        );
        ensure!(
            same(
                &x.posterior.unwrap_or_default().0,
                &y.posterior.unwrap_or_default().0
            ),
            "posterior mismatch"
        );
    }
    Ok(())
}

fn snapshot_diff(actual: &CpuBatch<'_, '_>, expected: &Snapshot) -> Result<f32> {
    let cache = &actual.caches[0];
    let state = &actual.states[0];
    ensure!(
        cache.ids == expected.ids
            && cache.starts.last() == Some(&expected.start)
            && state.pending.next == expected.next,
        "PyTorch transaction cursor, IDs or pending token mismatch"
    );
    ensure!(
        cache.layers.len() == expected.kv.len(),
        "incorrect KV snapshot"
    );
    let mut error = max_diff(&state.last, &expected.hidden)?;
    for (x, y) in cache.layers.iter().zip(&expected.kv) {
        error = error.max(max_diff(x, y)?);
    }
    error = error.max(max_diff(&cache.draft, &expected.draft)?);
    error = error.max(max_diff(&cache.pointer, &expected.copy)?);
    error = error.max(max_diff(&cache.alignment, &expected.alignment)?);
    Ok(error)
}

fn rollback(
    model: &Model<'_>,
    tok: &Tokenizer,
    requests: &[Request],
    bayes: bool,
    snapshots: &[Snapshot],
    tol: f32,
) -> Result<Value> {
    let opt = Options {
        spec: true,
        bayes,
        graph: false,
    };
    let mut serial = CpuBatch::prefill(model, tok, requests, opt)?;
    let mut trial = CpuBatch::prefill(model, tok, requests, opt)?;
    let mut actual_snapshots = 0;
    let mut snapshot_max = 0f32;
    let mut turns = 0;
    let mut bos_rejected = 0;
    while serial.step(false, None)? {
        let target = serial.states[0].pending.next;
        let proposal = if turns % 2 == 0 {
            target
        } else if target != 0 {
            0
        } else {
            1
        };
        let before = trial.states[0].answer.ids.len();
        ensure!(
            trial.step(true, Some(proposal))?,
            "premature end of verification"
        );
        let delta = trial.states[0].answer.ids.len() - before;
        if delta == 2 {
            ensure!(serial.step(false, None)?, "extra proposal");
        } else if proposal == 0 && target != 0 && before + 2 <= requests[0].max_tokens {
            bos_rejected += 1;
        }
        compare_state(&serial, &trial).with_context(|| format!("after turn {turns}"))?;
        for reference in snapshots.iter().filter(|s| s.turn == turns) {
            snapshot_max = snapshot_max.max(snapshot_diff(&trial, reference)?);
            actual_snapshots += 1;
        }
        turns += 1;
    }
    ensure!(
        actual_snapshots == snapshots.len() && snapshot_max < tol,
        "invalid PyTorch snapshot or cache diff {snapshot_max}"
    );
    let stats = &trial.states[0].answer.stats;
    ensure!(
        stats.accepted > 0 && stats.offered > stats.accepted,
        "both branches required in rollback test"
    );
    Ok(
        json!({"accepted":stats.accepted,"rejected":stats.offered-stats.accepted,
        "pytorch_snapshots":actual_snapshots,"snapshot_max_abs_diff":snapshot_max,"rejected_bos":bos_rejected,"state_comparisons":turns,"bit_exact":true,"bayes":bayes}),
    )
}

pub fn verify(model: &mut Model<'_>, tok: &Tokenizer, mode: &str, path: &Path) -> Result<Value> {
    let r: Reference = serde_json::from_slice(&std::fs::read(path)?)?;
    let c = model.c;
    let req = [Request {
        prompt: r.prompt.clone(),
        max_tokens: r.ids.len(),
        stops: vec![],
        echo_limit: r.echo_limit,
        sampling: Default::default(),
    }];
    validate(c, &req, Options::default())?;
    ensure!(
        r.logits.len() == r.prompt.len() && r.argmax.len() == r.prompt.len(),
        "need one logits row and argmax per prompt token"
    );
    let tol = if mode == "fp32" { 1e-4 } else { 2e-2 };
    let mut caches = [Cache::new(c)];
    let rows = r
        .prompt
        .iter()
        .map(|&id| caches[0].append(c, 0, id, false))
        .collect::<Result<Vec<_>>>()?;
    let f = model.features(&mut caches, &rows);
    if let Some(slots) = &r.slots {
        ensure!(slots == &f.addresses.slots, "semantic slots differ");
    }
    let mut scores = model.emb.project(&f.h);
    let (mut raw_diff, mut log_diff, mut mtp_diff, mut lambda_diff, mut lift_diff) =
        (0f32, 0f32, 0f32, 0f32, 0f32);
    let mut ids = Vec::new();
    for (i, logits) in scores.chunks_exact_mut(c.vocab).enumerate() {
        if let Some(raw) = &r.lm_logits {
            raw_diff = raw_diff.max(max_diff(logits, raw.get(i).context("missing LM row")?)?);
        }
        let pred = predict(logits, f.pointer(i), &r.prompt[..=i], None, 1., None, true);
        ids.push(pred.next);
        log_diff = log_diff.max(max_diff(logits, &r.logits[i])?);
        if let Some(lam) = &r.lambda {
            lambda_diff =
                lambda_diff.max((pred.lambda - lam.get(i).context("missing lambda")?).abs());
        }
        if let Some(lift) = &r.lift {
            lift_diff = lift_diff.max(
                (f.pointer(i).context("missing Pointer")?.lift
                    - lift.get(i).context("missing lift")?)
                .abs(),
            );
        }
    }
    ensure!(
        ids == r.argmax,
        "prefill argmax mismatch: {ids:?} vs {:?}",
        r.argmax
    );
    ensure!(
        raw_diff < tol && log_diff < tol && lambda_diff < tol && lift_diff < tol,
        "prefill: LM {raw_diff} mixed {log_diff} lambda {lambda_diff} lift {lift_diff}, limit {tol}"
    );
    if let Some(reference) = &r.mtp_logits {
        ensure!(reference.len() == rows.len(), "incomplete MTP dump");
        let mut previous = vec![0.; f.h.len()];
        previous[c.d..].copy_from_slice(&f.h[..f.h.len() - c.d]);
        let draft = model.draft(&mut caches, &rows, &previous, true)?;
        for (actual, expected) in draft.chunks_exact(c.vocab).zip(reference) {
            mtp_diff = mtp_diff.max(max_diff(actual, expected)?);
            ensure!(argmax(actual) == argmax(expected), "MTP argmax mismatch");
        }
        ensure!(mtp_diff < tol, "MTP logits drift {mtp_diff} >= {tol}");
    }
    let plain = model
        .generate(tok, &req, Options::default())?
        .answers
        .remove(0);
    ensure!(
        plain.ids == r.ids,
        "decode mismatch: {:?} vs {:?}",
        plain.ids,
        r.ids
    );
    let mut spec_stats = None;
    if c.mtp {
        let spec = model
            .generate(
                tok,
                &req,
                Options {
                    spec: true,
                    ..Default::default()
                },
            )?
            .answers
            .remove(0);
        ensure!(spec.ids == r.ids, "speculative IDs diverged");
        if let Some(expected) = r.spec_counts {
            ensure!(
                [spec.stats.accepted, spec.stats.offered] == expected,
                "MTP accept/offer counts differ"
            );
        }
        spec_stats = Some(spec.stats);
    }
    if let Some(want) = &r.bayes_ids {
        for spec in [false, c.mtp] {
            let actual = model
                .generate(
                    tok,
                    &req,
                    Options {
                        spec,
                        bayes: true,
                        graph: false,
                    },
                )?
                .answers
                .remove(0);
            ensure!(
                actual.ids == *want,
                "Bayesian decode mismatch: {:?} vs {want:?}",
                actual.ids
            );
        }
    }
    let guarded_rollback = if r.rollback && r.guarded {
        Some(rollback(model, tok, &req, true, &[], tol)?)
    } else {
        None
    };
    let rollback = if r.rollback {
        Some(rollback(model, tok, &req, false, &r.snapshots, tol)?)
    } else {
        None
    };
    for (s, want) in &r.tokenization {
        let ids = tok.plain(s, false)?;
        ensure!(&ids == want, "BPE mismatch for {s:?}: {ids:?} vs {want:?}");
        ensure!(&tok.text(&ids) == s, "tokenizer roundtrip failed for {s:?}");
    }
    for e in &r.echo {
        ensure!(
            e.output.iter().all(|&id| (id as usize) < c.vocab),
            "invalid EchoGuard reference id"
        );
        let guard = EchoGuard::new(&e.prompt, e.limit);
        for n in 0..=e.output.len().min(2) {
            let (out, suffix) = e.output.split_at(e.output.len() - n);
            ensure!(
                guard.scale(tok, out, suffix).to_bits() == e.expected.to_bits(),
                "EchoGuard mismatch"
            );
        }
    }
    let bayes = r.bayes.as_ref().map(bayes_case).transpose()?;
    Ok(
        json!({"pass":true,"mode":mode,"max_abs_diff":log_diff,"lm_max_abs_diff":raw_diff,
        "mtp_max_abs_diff":mtp_diff,"lambda_max_abs_diff":lambda_diff,"lift_max_abs_diff":lift_diff,
        "tolerance":tol,"prefill_rows":rows.len(),"argmax_exact":true,"semantic_slot_count":f.addresses.slots.len(),
        "near_tie_count":f.addresses.close,"decode_exact":true,"decode_ids":plain.ids,"spec":spec_stats,
        "spec_bit_exact":c.mtp.then_some(true),"rollback":rollback,"guarded_rollback":guarded_rollback,"tokenizer_cases":r.tokenization.len(),
        "echo_cases":r.echo.len(),"bayes":bayes,"bayes_decode_checked":r.bayes_ids.is_some()}),
    )
}

/// CUDA exposes committed IDs rather than logits. Keep the CPU dump checks
/// separate from the hardware generation result when auto selects CUDA.
#[cfg(feature = "cuda")]
pub fn verify_cuda(
    engine: &mut crate::cuda::Cuda<'_>,
    image: &crate::format::Image,
    tok: &Tokenizer,
    path: &Path,
    graph: bool,
) -> Result<Value> {
    let cpu = verify(&mut Model::new(image), tok, &image.header.mode, path)?;
    let r: Reference = serde_json::from_slice(&std::fs::read(path)?)?;
    let request = Request {
        prompt: r.prompt,
        max_tokens: r.ids.len(),
        stops: vec![],
        echo_limit: r.echo_limit,
        sampling: Default::default(),
    };
    let mut stats = None;
    for spec in [false, true] {
        if spec && !image.config().mtp {
            continue;
        }
        let result = engine.generate(
            tok,
            std::slice::from_ref(&request),
            Options {
                spec,
                graph,
                bayes: false,
            },
        )?;
        ensure!(result.answers[0].ids == r.ids, "CUDA reference ID mismatch");
        if spec {
            stats = Some(result.answers[0].stats.clone());
        }
    }
    Ok(
        json!({"pass":true, "backend":"cuda", "decode_ids":r.ids, "spec":stats, "cpu_reference":cpu}),
    )
}

#[cfg(feature = "cuda-sim")]
pub fn verify_simulator(
    engine: &mut crate::cuda::Cuda<'_>,
    tok: &Tokenizer,
    mode: &str,
    path: &Path,
) -> Result<Value> {
    let r: Reference = serde_json::from_slice(&std::fs::read(path)?)?;
    let (main, draft, gates) = engine.test_prompt(&r.prompt)?;
    let v = main.len() / r.prompt.len();
    let tol = if mode == "fp32" { 1e-4 } else { 2e-2 };
    let mut err = 0f32;
    let mut draft_err = 0f32;
    for (i, row) in main.chunks_exact(v).enumerate() {
        err = err.max(max_diff(row, r.logits.get(i).context("missing logits")?)?);
        ensure!(
            r.argmax.get(i) == Some(&(argmax(row) as u32)),
            "kernel prefill argmax, row {i}"
        );
        if let Some(expected) = &r.mtp_logits {
            let a = &draft[i * v..(i + 1) * v];
            let b = expected.get(i).context("missing MTP row")?;
            draft_err = draft_err.max(max_diff(a, b)?);
            ensure!(argmax(a) == argmax(b), "kernel MTP argmax, row {i}");
        }
    }
    let gate_err = if let Some(lambda) = &r.lambda {
        max_diff(&gates, lambda)?
    } else {
        0.
    };
    ensure!(
        err < tol && draft_err < tol && gate_err < tol,
        "CPU kernel simulation drift: {err}, {draft_err}, {gate_err}"
    );
    let req = [Request {
        prompt: r.prompt,
        max_tokens: r.ids.len(),
        stops: vec![],
        echo_limit: r.echo_limit,
        sampling: Default::default(),
    }];
    let mut stats = None;
    for spec in [false, true] {
        if spec && r.mtp_logits.is_none() {
            continue;
        }
        let result = engine
            .generate(
                tok,
                &req,
                Options {
                    spec,
                    ..Default::default()
                },
            )?
            .answers
            .remove(0);
        ensure!(result.ids == r.ids, "CPU kernel simulation decode mismatch");
        if spec {
            if let Some(counts) = r.spec_counts {
                ensure!(
                    [result.stats.accepted, result.stats.offered] == counts,
                    "kernel MTP counts"
                );
            }
            stats = Some(result.stats);
        }
        if let Some(want) = &r.bayes_ids {
            let result = engine
                .generate(
                    tok,
                    &req,
                    Options {
                        spec,
                        bayes: true,
                        graph: false,
                    },
                )?
                .answers
                .remove(0);
            ensure!(result.ids == *want, "CPU kernel simulation Bayes mismatch");
        }
    }
    Ok(
        json!({"backend":"cuda-sim","gpu_executed":false,"pass":true,"max_abs_diff":err,
        "mtp_max_abs_diff":draft_err,"lambda_max_abs_diff":gate_err,"decode_ids":r.ids,"spec":stats}),
    )
}
