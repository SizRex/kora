//! Counter-based draws have no mutable state to roll back on a rejected MTP draft.
//! Keep mass conversion and SplitMix64 in sync with cuda/kora_kernels.cuh.
use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.,
            top_p: 1.,
            seed: 0,
        }
    }
}

pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

impl Sampling {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.temperature.is_finite() && self.temperature >= 0.,
            "invalid temperature"
        );
        ensure!(
            self.top_p > 0. && self.top_p <= 1.,
            "top-p must be in (0, 1]"
        );
        Ok(())
    }

    pub fn draw(self, scores: &[f32], probabilities: bool, pos: usize) -> u32 {
        debug_assert!(self.temperature > 0.);
        let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights = Vec::with_capacity(scores.len());
        let mut total = 0u64;
        for &x in scores {
            let w = if x == peak {
                1.
            } else if probabilities {
                (x / peak).powf(1. / self.temperature)
            } else {
                ((x - peak) / self.temperature).exp()
            };
            // 2^46 leaves space for a 32K vocabulary and sums exactly on GPU.
            let mass = (w * 70_368_744_177_664.0) as u64;
            weights.push((w, mass));
            total += mass;
        }
        if self.top_p < 1. {
            let mut ids: Vec<_> = (0..scores.len()).collect();
            ids.sort_unstable_by(|&a, &b| weights[b].0.total_cmp(&weights[a].0).then(a.cmp(&b)));
            let need = ((total as f64 * self.top_p as f64).ceil() as u64).clamp(1, total);
            total = 0;
            for id in ids {
                if total < need {
                    total += weights[id].1;
                } else {
                    weights[id].1 = 0;
                }
            }
        }
        let bits = mix64(
            self.seed
                .wrapping_add(0x9e3779b97f4a7c15u64.wrapping_mul(pos as u64 + 1)),
        );
        let unit = (bits >> 11) as f64 * (1. / 9_007_199_254_740_992.);
        let mut at = ((unit * total as f64) as u64).min(total - 1);
        for (i, &(_, mass)) in weights.iter().enumerate() {
            if at < mass {
                return i as u32;
            }
            at -= mass;
        }
        unreachable!("invalid sample mass")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seeded_draws_include_the_crossing_token() {
        let s = Sampling {
            temperature: 1.,
            top_p: 0.75,
            seed: 42,
        };
        let mut counts = [0; 4];
        for i in 0..10_000 {
            counts[s.draw(&[0.3, 0.6, 0.1, 0.0], true, i) as usize] += 1;
        }
        assert!((3100..3600).contains(&counts[0]));
        assert_eq!(counts[0] + counts[1], 10_000);
        assert_eq!(mix64(0x9e3779b97f4a7c15), 0xe220a8397b1dcdaf);
    }
    #[test]
    fn stable_ties_and_temperature() {
        let s = Sampling {
            temperature: 0.5,
            top_p: 0.5,
            seed: u64::MAX,
        };
        for i in 0..32 {
            assert!(s.draw(&[0.; 4], false, i) < 2);
            assert_eq!(s.draw(&[0.2, 0.6, 0.2], true, i), 1);
            assert_eq!(s.draw(&[-1000., 0., -1000.], false, i), 1);
        }
        assert!(
            Sampling {
                temperature: f32::NAN,
                ..s
            }
            .validate()
            .is_err()
        );
        assert!(Sampling { top_p: 0., ..s }.validate().is_err());
    }
}
