use crate::format::Config;
use anyhow::{Result, ensure};

pub const MISSING: u32 = 32768;

#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub lane: usize,
    pub pos: usize,
    pub start: usize,
    pub id: u32,
    pub trial: bool,
}

impl Row {
    pub fn rel(self) -> usize {
        self.pos - self.start
    }
    pub fn history(self, ids: &[u32]) -> (u32, u32) {
        let b = if self.id == 0 || self.pos == 0 {
            MISSING
        } else {
            ids[self.pos - 1]
        };
        let a = if self.pos < 2 || b == 0 || b == MISSING {
            MISSING
        } else {
            ids[self.pos - 2]
        };
        (a, b)
    }
}

/// All keys and values are append-only and laid out as [position, K/V, head, dim].
/// CopyDoc stores the unshifted key; source s uses key s-1. Removing a trial
/// therefore restores last_key without a separate copy or a device synchronisation.
#[derive(Clone, Debug, PartialEq)]
pub struct Cache {
    pub ids: Vec<u32>,
    pub starts: Vec<usize>,
    pub layers: Vec<Vec<f32>>,
    pub draft: Vec<f32>,
    pub pointer: Vec<f32>,
    pub alignment: Vec<f32>,
    pub saved_alignment: Option<Vec<f32>>,
}

impl Cache {
    pub fn new(c: &Config) -> Self {
        Self {
            ids: vec![],
            starts: vec![],
            layers: vec![vec![]; c.layers],
            draft: vec![],
            pointer: vec![],
            alignment: vec![],
            saved_alignment: None,
        }
    }

    /// Forget a completed request while retaining the allocated KV buffers.
    pub(crate) fn reset(&mut self) {
        self.ids.clear();
        self.starts.clear();
        for kv in &mut self.layers {
            kv.clear();
        }
        self.draft.clear();
        self.pointer.clear();
        self.alignment.clear();
        self.saved_alignment = None;
    }

    pub fn append(&mut self, c: &Config, lane: usize, id: u32, trial: bool) -> Result<Row> {
        ensure!((id as usize) < c.vocab, "token {id} out of vocabulary");
        let pos = self.ids.len();
        ensure!(pos < c.context, "context overflow at {pos}");
        let start = if id == 0 {
            pos
        } else {
            self.starts.last().copied().unwrap_or(0)
        };
        self.ids.push(id);
        self.starts.push(start);
        Ok(Row {
            lane,
            pos,
            start,
            id,
            trial,
        })
    }

    pub fn finish_pair(&mut self, c: &Config, accept: bool) {
        let previous = self.saved_alignment.take();
        if !accept {
            self.ids.pop();
            self.starts.pop();
            let n = self.ids.len();
            for kv in &mut self.layers {
                kv.truncate(2 * c.width() * n);
            }
            self.pointer.truncate(2 * 64 * c.pointer_heads() * n);
            if let Some(alignment) = previous {
                self.alignment = alignment;
            }
        }
        // The rejected proposal was never advanced through the draft block.
    }

    pub fn valid(&self, c: &Config, with_draft: bool) -> bool {
        let n = self.ids.len();
        self.starts.len() == n
            && self.layers.iter().all(|l| l.len() == n * 2 * c.width())
            && self.pointer.len() == 2 * 64 * c.pointer_heads() * n
            && self.saved_alignment.is_none()
            && (!with_draft || self.draft.len() == n * 2 * c.width())
            && (!c.witness || c.pointer_heads() == 0 || self.alignment.len() == n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_is_not_bos() {
        let ids = [0, 25, 26, 0, 27, 28];
        let got: Vec<_> = ids
            .iter()
            .enumerate()
            .map(|(pos, &id)| {
                Row {
                    pos,
                    id,
                    lane: 0,
                    start: 0,
                    trial: false,
                }
                .history(&ids)
            })
            .collect();
        assert_eq!(
            got,
            [
                (MISSING, MISSING),
                (MISSING, 0),
                (0, 25),
                (MISSING, MISSING),
                (MISSING, 0),
                (0, 27)
            ]
        );
    }
}
