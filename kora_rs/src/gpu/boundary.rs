//! Resolve only sampled IDs whose CDF interval is too close to the draw to
//! trust FP32 rounding. Greedy requests never construct a reference model.
use crate::cache::Cache;
use crate::format::Image;
use crate::generate::{Request, TokenSink};
use crate::guard::EchoGuard;
use crate::model::Model;
use crate::pointer::predict;
use crate::tokenizer::Tokenizer;
use anyhow::{Result, ensure};

pub(super) const CHECK_DRAW: u32 = 1 << 15;

pub(super) struct Correction {
    pub lane: usize,
    pub position: usize,
    pub id: u32,
}

pub(super) struct Decisions<'a> {
    tok: &'a Tokenizer,
    pub corrections: Vec<Correction>,
    pub checks: usize,
    sent: Vec<u32>,
}

impl<'a> Decisions<'a> {
    pub fn new(tok: &'a Tokenizer) -> Self {
        Self {
            tok,
            corrections: Vec::new(),
            checks: 0,
            sent: Vec::new(),
        }
    }

    /// The reference sees exactly the prefix at this decision, including
    /// the first ID of an accepted pair. No future KV or pointer key is used.
    pub fn agrees(
        &mut self,
        image: &Image,
        lane: usize,
        req: &Request,
        ids: &[u32],
        id: u32,
        other: u32,
    ) -> Result<bool> {
        ensure!(
            req.sampling.temperature > 0.,
            "invalid CDF marker on greedy lane"
        );
        self.checks += 1;
        let c = image.config();
        let model = Model::new(image);
        let mut prefix = req.prompt.clone();
        prefix.extend_from_slice(ids);
        let first = prefix.len() - 1;
        if other != 0 {
            prefix.push(id);
        }
        let mut caches = [Cache::new(c)];
        let rows = prefix
            .iter()
            .map(|&v| caches[0].append(c, 0, v, false))
            .collect::<Result<Vec<_>>>()?;
        let features = model.features(&mut caches, &rows);
        let mut scores = model.emb.project(&features.h[first * c.d..]);
        let echo = EchoGuard::new(&req.prompt, req.echo_limit);
        for (i, logits) in scores.chunks_exact_mut(c.vocab).enumerate() {
            let at = first + i;
            let source = &prefix[..=at];
            let pointer = features.pointer(at);
            let scale = echo.scale(self.tok, &source[req.prompt.len()..], &[]);
            predict(logits, pointer, source, None, scale, None, false);
            let position = ids.len() + i;
            let predicted = req.sampling.draw(logits, pointer.is_some(), position);
            let device_id = if i == 0 { id } else { other - 1 };
            if predicted != device_id {
                ensure!(
                    !self
                        .corrections
                        .iter()
                        .any(|d| d.lane == lane && d.position == position),
                    "sample correction did not take effect"
                );
                self.corrections.push(Correction {
                    lane,
                    position,
                    id: predicted,
                });
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// A replay can revisit a prefix already delivered over SSE. Verify it
    /// without calling the sink a second time.
    pub fn send(&mut self, sink: &mut TokenSink<'_>, position: usize, id: u32) -> Result<bool> {
        if let Some(previous) = self.sent.get(position) {
            ensure!(*previous == id, "sample replay changed an emitted ID");
            return Ok(true);
        }
        self.sent.push(id);
        sink(id)
    }
}
