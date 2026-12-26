//! Shared token emission for CLI generation, benchmark verification and SSE.
use crate::sampling::Sampler;
use anyhow::{Result, ensure};
use kora_rs_v27::{Session, format::Topology};
use serde::Serialize;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    Target,
    Inspect,
    Speculate,
}

#[derive(Default, Debug, Serialize)]
pub struct Stats {
    pub emitted: usize,
    pub proposals: usize,
    pub accepted: usize,
    pub target_calls: usize,
    pub stopped: bool,
}
impl Stats {
    pub fn acceptance(&self) -> Option<f64> {
        (self.proposals != 0).then(|| self.accepted as f64 / self.proposals as f64)
    }
}

pub fn validate(c: &Topology, ids: &[usize], tokens: usize, strategy: Strategy) -> Result<()> {
    ensure!(
        tokens > 0 && tokens <= c.context,
        "invalid generation length"
    );
    ensure!(!ids.is_empty(), "empty prompt");
    ensure!(
        strategy != Strategy::Speculate || c.has_flash,
        "--spec requires a Stage 2 KoraFlash checkpoint"
    );
    let mut pos = 0;
    for &id in ids {
        ensure!(id < c.embedding_rows, "invalid token ID");
        if id == c.bos_id {
            pos = 0;
        }
        pos += 1;
        ensure!(pos <= c.context, "prompt exceeds context");
    }
    ensure!(
        pos + tokens - 1 <= c.context,
        "prompt and requested tokens exceed context"
    );
    Ok(())
}

/// Stop on a true callback result. The bonus row represents the prediction
/// after an accepted proposal and is used directly, with no second forward.
pub fn run(
    session: &mut Session<'_>,
    sampler: &mut Sampler,
    prompt: &[usize],
    tokens: usize,
    strategy: Strategy,
    mut emit: impl FnMut(usize) -> Result<bool>,
) -> Result<Stats> {
    session.reset();
    let mut stats = Stats::default();
    let mut next = sampler.draw(session.prefill(prompt)?.probabilities, 0);
    while stats.emitted < tokens {
        stats.emitted += 1;
        stats.stopped = emit(next)?;
        if stats.stopped || stats.emitted == tokens {
            break;
        }
        stats.target_calls += 1;
        if strategy == Strategy::Speculate {
            let verified =
                session.speculate_with(next, |row, p| sampler.draw(p, stats.emitted + row))?;
            if let Some(q) = verified.proposal {
                stats.proposals += 1;
                stats.accepted += usize::from(q == verified.token);
            }
            next = verified.token;
            if let Some(bonus) = verified.bonus {
                stats.emitted += 1;
                stats.stopped = emit(next)?;
                if stats.stopped {
                    break;
                }
                next = bonus;
            }
        } else {
            let prediction = session.step(next)?;
            next = sampler.draw(prediction.probabilities, stats.emitted);
            if strategy == Strategy::Inspect {
                let (_, accepted) = prediction.verify_greedy();
                stats.proposals += 1;
                stats.accepted += usize::from(accepted == Some(true));
            }
        }
    }
    Ok(stats)
}
