//! Counter-based SplitMix64 draws over the final mixed distribution.
use anyhow::{Result, ensure};
use kora_rs_v27::math::argmax;

fn uniform(seed: u64, step: usize) -> f64 {
    let mut x = seed.wrapping_add((step as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

pub struct Sampler {
    temp: f32,
    top_p: f32,
    seed: u64,
    order: Vec<usize>,
    mass: Vec<f64>,
}
impl Sampler {
    pub fn new(v: usize, temp: f32, top_p: f32, seed: u64) -> Result<Self> {
        ensure!(
            temp >= 0. && temp.is_finite(),
            "temperature must be finite and nonnegative"
        );
        ensure!(top_p > 0. && top_p <= 1., "top-p must be in (0, 1]");
        Ok(Self {
            temp,
            top_p,
            seed,
            order: (0..v).collect(),
            mass: vec![0.; v],
        })
    }

    pub fn draw(&mut self, probabilities: &[f32], step: usize) -> usize {
        let largest = argmax(probabilities);
        if self.temp == 0. {
            return largest;
        }
        let max = probabilities[largest] as f64;
        let mut total = 0.;
        let power = (self.temp as f64).recip();
        for (m, &p) in self.mass.iter_mut().zip(probabilities) {
            *m = (p as f64 / max).powf(power);
            total += *m;
        }
        let mut n = self.order.len();
        if self.top_p < 1. {
            self.order
                .sort_unstable_by(|&a, &b| self.mass[b].total_cmp(&self.mass[a]).then(a.cmp(&b)));
            let cutoff = total * self.top_p as f64;
            n = 0;
            total = 0.;
            while total < cutoff && n < self.order.len() {
                total += self.mass[self.order[n]];
                n += 1;
            }
        }
        let mut draw = uniform(self.seed, step) * total;
        for &idx in &self.order[..n] {
            draw -= self.mass[idx];
            if draw < 0. {
                return idx;
            }
        }
        largest
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seeded_nucleus_includes_crossing_token() {
        let mut s = Sampler::new(4, 1., 0.75, 42).unwrap();
        let mut count = [0; 4];
        for i in 0..10_000 {
            count[s.draw(&[0.3, 0.6, 0.1, 0.], i)] += 1;
        }
        assert!((3100..3600).contains(&count[0]));
        assert_eq!(count[2] + count[3], 0);
        assert!(Sampler::new(3, 0., 0., 1).is_err());
    }
}
