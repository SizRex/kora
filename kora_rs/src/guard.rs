use crate::tokenizer::{END, Tokenizer, USER};
use std::collections::HashSet;

/// EchoGuard is immutable. Trial rows supply a private suffix, so rejected
/// drafts can never change the generation history or code-fence state.
#[derive(Clone, Debug)]
pub struct EchoGuard {
    limit: usize,
    spans: HashSet<Vec<u32>>,
}

impl EchoGuard {
    pub fn new(prompt: &[u32], limit: usize) -> Self {
        let mut spans = HashSet::new();
        let mut start = None;
        if limit > 0 {
            for (i, &v) in prompt.iter().enumerate() {
                if v == USER {
                    start = Some(i + 1);
                } else if v == END
                    && let Some(s) = start.take()
                {
                    spans.extend(prompt[s..i].windows(limit).map(|w| w.to_vec()));
                }
            }
        }
        Self { limit, spans }
    }
    pub fn scale(&self, tok: &Tokenizer, out: &[u32], pending: &[u32]) -> f32 {
        if self.spans.is_empty() || out.len() + pending.len() < self.limit {
            return 1.;
        }
        let mut combined = Vec::with_capacity(out.len() + pending.len());
        combined.extend_from_slice(out);
        combined.extend_from_slice(pending);
        if !self
            .spans
            .contains(&combined[combined.len() - self.limit..])
        {
            return 1.;
        }
        let text = tok.text(&combined);
        if (text.matches("\x60\x60\x60").count() + text.matches("~~~").count()) % 2 == 1 {
            1.
        } else {
            0.15
        }
    }
}

fn class(g: f64) -> usize {
    [0.05, 0.15, 0.35].iter().filter(|&&c| g >= c).count()
}
fn class32(g: f32) -> usize {
    [0.05_f32, 0.15, 0.35].iter().filter(|&&c| g >= c).count()
}
fn logistic(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
fn log_sigmoid(x: f64) -> f64 {
    x.min(0.) - (-x.abs()).exp().ln_1p()
}
pub fn factor(d: [f64; 4], g: f64) -> f64 {
    factor_class(d, class(g))
}
fn factor_class(d: [f64; 4], bin: usize) -> f64 {
    let rho = logistic(
        d.iter()
            .map(|&x| log_sigmoid(x) + std::f64::consts::LN_2)
            .sum(),
    );
    rho + (1. - rho) * logistic(d[bin])
}
/// Exactly 16 bytes per document. The high-precision reference uses the same
/// posterior formula with FP64 evidence to separate algebra from storage error.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct Bayes(pub [f32; 4]);
const _: () = assert!(std::mem::size_of::<Bayes>() == 16);
impl Bayes {
    pub fn weight64(&self, g: f64) -> f64 {
        factor(self.0.map(f64::from), g)
    }
    pub fn predict(&self, g: f32) -> f32 {
        g * factor_class(self.0.map(f64::from), class32(g)) as f32
    }
    pub fn observe(&mut self, g: f32, log_base: f32, log_kora: f32) {
        self.0[class32(g)] += log_kora - log_base;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prior_and_bins() {
        let mut guard = Bayes::default();
        assert_eq!(std::mem::size_of_val(&guard), 16);
        assert_eq!(guard.predict(0.5), 0.375);
        for (i, g) in [0.01, 0.05, 0.15, 0.35].into_iter().enumerate() {
            guard.observe(g, -2., -1.);
            assert_eq!(guard.0[i], 1.);
        }
        for g in [0., 0.06, 0.2, 0.5, 1.] {
            assert!(factor([2000., -2000., 0., 0.], g).is_finite());
        }
    }
    #[test]
    fn only_closed_user_spans() {
        let g = EchoGuard::new(
            &[2, 10, 11, 5, 3, 12, 13, 14, 5, 4, 10, 11, 5, 3, 20, 21],
            2,
        );
        assert_eq!(g.spans, HashSet::from([vec![12, 13], vec![13, 14]]));
    }
}
