//! Independent GPU verification. A KORA1 image suffices for comparison
//! with the CPU. An optional PyTorch JSON dump is checked as a second oracle.
use super::{Reference, max_diff};
use crate::cache::Cache;
use crate::format::Image;
use crate::generate::{Engine, Options, Request, validate};
use crate::gpu::Gpu;
use crate::math::argmax;
use crate::model::Model;
use crate::pointer::predict;
use crate::sampling::Sampling;
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

pub fn verify_gpu(
    gpu: &mut Gpu<'_>,
    image: &Image,
    tok: &Tokenizer,
    reference: Option<&Path>,
    prompt: Option<Vec<u32>>,
    max_tokens: usize,
) -> Result<Value> {
    let c = image.config();
    let mut model = Model::new(image);
    let file: Option<Reference> = reference
        .map(|path| -> Result<_> { Ok(serde_json::from_slice(&std::fs::read(path)?)?) })
        .transpose()?;
    let mut req = if let Some(r) = &file {
        Request {
            prompt: r.prompt.clone(),
            max_tokens: r.ids.len(),
            stops: vec![],
            echo_limit: r.echo_limit,
            sampling: Sampling::default(),
        }
    } else {
        let prompt = prompt.unwrap_or_else(|| {
            // Repeated n-grams, a second document and a closed user span.
            let mut ids = vec![
                0, 37, 84, 37, 84, 37, 86, 0, 3, 109, 110, 111, 109, 110, 111, 109, 110, 111, 5, 4,
            ];
            for v in &mut ids {
                *v %= c.vocab as u32;
            }
            ids.truncate(c.context.saturating_sub(max_tokens).max(1));
            ids
        });
        Request {
            prompt,
            max_tokens,
            stops: vec![],
            echo_limit: 0,
            sampling: Sampling::default(),
        }
    };
    let plain = Options::default();
    let spec = Options {
        spec: true,
        ..plain
    };
    let requests = std::slice::from_ref(&req);
    validate(c, requests, plain)?;
    let expected = model.generate(tok, requests, plain)?.answers.remove(0);
    let actual = gpu.generate(tok, requests, plain)?.answers.remove(0);
    ensure!(
        actual.ids == expected.ids,
        "GPU greedy mismatch: {:?} vs CPU {:?}",
        actual.ids,
        expected.ids
    );
    let stops = gpu.check_stops(tok, &req, expected.ids[0])?;
    let mut spec_stats = None;
    let mut rollback = None;
    if c.mtp {
        let drafted = gpu.generate(tok, requests, spec)?.answers.remove(0);
        let oracle = model.generate(tok, requests, spec)?.answers.remove(0);
        ensure!(
            drafted.ids == actual.ids && oracle.ids == actual.ids,
            "GPU speculative IDs diverged"
        );
        ensure!(
            drafted.stats == oracle.stats,
            "GPU speculative acceptance counters differ"
        );
        spec_stats = Some(drafted.stats);
        rollback = Some(gpu.rollback(&req, &actual.ids, false)?);
    }

    // Score every prompt position and every subsequent greedy decision.
    // The final emitted ID has no successor to verify.
    let mut trace_req = req.clone();
    trace_req
        .prompt
        .extend_from_slice(&expected.ids[..expected.ids.len() - 1]);
    trace_req.max_tokens = 1;
    let trace = gpu.trace(&trace_req)?;
    let mut caches = [Cache::new(c)];
    let rows = trace_req
        .prompt
        .iter()
        .map(|&id| caches[0].append(c, 0, id, false))
        .collect::<Result<Vec<_>>>()?;
    let f = model.features(&mut caches, &rows);
    ensure!(
        trace.slots == f.addresses.slots,
        "GPU semantic slots differ from CPU"
    );
    let mut scores = model.emb.project(&f.h);
    let mut raw = 0f32;
    let mut mixed = 0f32;
    let mut lambda = 0f32;
    let mut lift = 0f32;
    let mut draft = 0f32;
    let mut dump_error = 0f32;
    for (i, logits) in scores.chunks_exact_mut(c.vocab).enumerate() {
        raw = raw.max(max_diff(logits, &trace.raw[i])?);
        let p = predict(
            logits,
            f.pointer(i),
            &trace_req.prompt[..=i],
            None,
            1.,
            None,
            true,
        );
        ensure!(
            p.next == trace.next[i],
            "GPU argmax mismatch at row {i}: {} vs {}",
            trace.next[i],
            p.next
        );
        mixed = mixed.max(max_diff(logits, &trace.mixed[i])?);
        lambda = lambda.max(max_diff(&[p.lambda], &[trace.lambda[i]])?);
        if let Some(pointer) = f.pointer(i) {
            lift = lift.max(max_diff(&[pointer.lift], &[trace.lift[i]])?);
        }
        if let Some(r) = &file
            && i < req.prompt.len()
        {
            ensure!(
                r.argmax.get(i) == Some(&trace.next[i]),
                "reference argmax mismatch at row {i}"
            );
            dump_error = dump_error.max(max_diff(
                &trace.mixed[i],
                r.logits.get(i).context("missing logits")?,
            )?);
            if let Some(v) = &r.lm_logits {
                dump_error = dump_error.max(max_diff(
                    &trace.raw[i],
                    v.get(i).context("missing LM logits")?,
                )?);
            }
            if let Some(v) = &r.mtp_logits {
                dump_error = dump_error.max(max_diff(
                    trace.draft.get(i).context("no MTP head")?,
                    v.get(i).context("missing draft")?,
                )?);
            }
        }
    }
    if c.mtp {
        let mut previous = vec![0.; f.h.len()];
        previous[c.d..].copy_from_slice(&f.h[..f.h.len() - c.d]);
        let predictions = model.draft(&mut caches, &rows, &previous, true)?;
        for (i, logits) in predictions.chunks_exact(c.vocab).enumerate() {
            draft = draft.max(max_diff(logits, &trace.draft[i])?);
            ensure!(
                argmax(logits) == argmax(&trace.draft[i]),
                "GPU MTP argmax mismatch at row {i}"
            );
        }
    }
    let tolerance = 1e-4f32;
    ensure!(
        raw.max(mixed).max(lambda).max(lift).max(draft) <= tolerance,
        "GPU drift exceeds {tolerance}: LM {raw}, mixed {mixed}, MTP {draft}, lambda {lambda}, lift {lift}"
    );
    if let Some(path) = reference {
        ensure!(dump_error <= tolerance, "GPU reference drift {dump_error}");
        super::verify(&mut model, tok, &image.header.mode, path)?;
    }
    let mut guarded_rollback = None;
    if c.pointer_heads() > 0 {
        let guarded = Options {
            bayes: true,
            ..plain
        };
        let bayes = model.generate(tok, requests, guarded)?.answers.remove(0);
        for use_spec in [false, true] {
            if use_spec && !c.mtp {
                continue;
            }
            let out = gpu
                .generate(
                    tok,
                    requests,
                    Options {
                        spec: use_spec,
                        ..guarded
                    },
                )?
                .answers
                .remove(0);
            ensure!(bayes.ids == out.ids, "GPU Bayesian decode differs from CPU");
        }
        if c.mtp {
            guarded_rollback = Some(gpu.rollback(&req, &bayes.ids, true)?);
        }
    }

    req.sampling = Sampling {
        seed: 42,
        temperature: 1.2,
        top_p: 0.95,
    };
    let requests = std::slice::from_ref(&req);
    let sampled = model.generate(tok, requests, plain)?.answers.remove(0);
    let mut draw_traffic = Vec::new();
    for use_spec in [false, true] {
        if use_spec && !c.mtp {
            continue;
        }
        let out = gpu
            .generate(
                tok,
                requests,
                Options {
                    spec: use_spec,
                    ..plain
                },
            )?
            .answers
            .remove(0);
        draw_traffic.push(gpu.info()["last_request"].clone());
        ensure!(
            sampled.ids == out.ids,
            "GPU seeded sampling diverged: {:?} vs CPU {:?}",
            out.ids,
            sampled.ids
        );
    }
    Ok(
        json!({"pass":true, "backend":gpu.backend(), "gpu":gpu.info(), "mode":image.header.mode,
        "prefill_rows":req.prompt.len(), "compared_rows":rows.len(), "scores_per_head":rows.len()*c.vocab,
        "argmax_exact":true, "decode_exact":true, "decode_ids":actual.ids, "matched_tokens":req.max_tokens,
        "stops":stops, "spec_bit_exact":c.mtp.then_some(true), "spec":spec_stats, "rollback":rollback, "guarded_rollback":guarded_rollback,
        "bayes_decode_checked": c.pointer_heads() > 0, "lm_max_abs_diff":raw, "max_abs_diff":mixed,
        "mtp_max_abs_diff":draft, "lambda_max_abs_diff":lambda, "lift_max_abs_diff":lift, "tolerance":tolerance,
        "semantic_slot_count":trace.slots.len(), "semantic_slots_exact":true,
        "reference_max_abs_diff":reference.map(|_| dump_error),
        "sampling":{"seed":req.sampling.seed,"temperature":req.sampling.temperature,"top_p":req.sampling.top_p,
            "ids":sampled.ids,"cpu_exact":true,"spec_bit_exact":c.mtp.then_some(true),
            "traffic":draw_traffic}}),
    )
}
