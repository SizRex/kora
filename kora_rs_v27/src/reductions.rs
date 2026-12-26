//! SIMD reductions for the vocabulary projection and attention. Keep a
//! separate f64 normalization sum and resolve argmax ties in token order.
use crate::math::{Kernel, softmax};

pub(crate) fn normalize(k: Kernel, x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 64 && k != Kernel::Scalar {
        // SAFETY: Executor only uses feature-checked kernels. This is a safe
        // public-to-the-crate dispatch even when called directly by tests.
        if k == Kernel::Avx512
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("fma")
        {
            unsafe { native::normalize512(x) };
            return;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { native::normalize256(x) };
            return;
        }
    }
    let _ = k;
    softmax(x);
}

pub(crate) fn maximum(x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 64 && is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is detected. The vector loop handles complete chunks only.
        return unsafe { native::max256(x) };
    }
    x.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

pub(crate) fn argmax(x: &[f32]) -> usize {
    let peak = maximum(x);
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 64 && is_x86_feature_detected!("avx2") {
        // SAFETY: feature check above and bounded loads inside.
        return unsafe { native::first256(x, peak) };
    }
    x.iter().position(|&a| a == peak).unwrap_or(0)
}

pub(crate) fn attention64(
    kernel: Kernel,
    query: &[f32],
    cache: &[f32],
    width: usize,
    offset: usize,
    scores: &mut [f32],
    y: &mut [f32],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if query.len() == 64
        && kernel == Kernel::Avx512
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
    {
        assert_eq!(y.len(), 64);
        assert!(width >= 64 && offset <= width - 64 && cache.len() / width / 2 == scores.len());
        // SAFETY: every row contains a full key and value at the validated offset.
        unsafe {
            native::attention64(query, cache, width, offset, scores, y);
        }
        return true;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (kernel, query, cache, width, offset, scores, y);
    false
}

#[cfg(target_arch = "x86_64")]
mod native {
    use std::arch::x86_64::*;
    /// Fuse each 64-wide head's cache reads. Keep the four value accumulators
    /// in registers while the causal prefix is traversed in document order.
    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn attention64(
        query: &[f32],
        cache: &[f32],
        k: usize,
        off: usize,
        scores: &mut [f32],
        y: &mut [f32],
    ) {
        unsafe {
            let q: [__m512; 4] =
                std::array::from_fn(|j| _mm512_loadu_ps(query.as_ptr().add(j * 16)));
            let base = cache.as_ptr().add(off);
            for (p, s) in scores.iter_mut().enumerate() {
                let key = base.add(p * 2 * k);
                let mut v = _mm512_mul_ps(q[0], _mm512_loadu_ps(key));
                for (j, &query) in q.iter().enumerate().skip(1) {
                    v = _mm512_fmadd_ps(query, _mm512_loadu_ps(key.add(j * 16)), v);
                }
                *s = _mm512_reduce_add_ps(v) * 0.125;
            }
            if scores.len() >= 64 {
                normalize512(scores);
            } else {
                crate::math::softmax(scores);
            }
            let mut out = [_mm512_setzero_ps(); 4];
            for (p, &s) in scores.iter().enumerate() {
                let val = base.add((p * 2 + 1) * k);
                let scale = _mm512_set1_ps(s);
                for (j, a) in out.iter_mut().enumerate() {
                    *a = _mm512_fmadd_ps(_mm512_loadu_ps(val.add(j * 16)), scale, *a);
                }
            }
            for (j, value) in out.into_iter().enumerate() {
                _mm512_storeu_ps(y.as_mut_ptr().add(j * 16), value);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn max256(x: &[f32]) -> f32 {
        let mut a = [_mm256_set1_ps(f32::NEG_INFINITY); 4];
        let (groups, tail) = x.as_chunks::<32>();
        for row in groups {
            for (p, chunk) in a.iter_mut().zip(row.as_chunks::<8>().0) {
                *p = _mm256_max_ps(*p, unsafe { _mm256_loadu_ps(chunk.as_ptr()) });
            }
        }
        let m = _mm256_max_ps(_mm256_max_ps(a[0], a[1]), _mm256_max_ps(a[2], a[3]));
        let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let peak = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps::<0x55>(m, m)));
        tail.iter().copied().fold(peak, f32::max)
    }
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn first256(x: &[f32], peak: f32) -> usize {
        let p = _mm256_set1_ps(peak);
        let (groups, tail) = x.as_chunks::<8>();
        for (i, row) in groups.iter().enumerate() {
            let v = unsafe { _mm256_loadu_ps(row.as_ptr()) };
            let mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(v, p)) as u32;
            if mask != 0 {
                return i * 8 + mask.trailing_zeros() as usize;
            }
        }
        tail.iter()
            .position(|&z| z == peak)
            .map_or(0, |i| 8 * groups.len() + i)
    }

    // exp(x) = 2^n exp(r), |r| <= ln(2)/2. Split ln(2) keeps subtraction
    // accurate up to the FP32 underflow limit. Degree eight on this interval.
    macro_rules! polynomial {
        ($x:expr,$set:ident,$fma:ident,$mul:ident,$round:expr) => {{
            let z = $x;
            let n = $round($mul(z, $set(std::f32::consts::LOG2_E)));
            let r = $fma(n, $set(-0.693_145_75), z);
            let r = $fma(n, $set(-1.428_606_8e-6), r);
            let mut y = $set(1. / 40320.);
            for coeff in [
                1. / 5040.,
                1. / 720.,
                1. / 120.,
                1. / 24.,
                1. / 6.,
                0.5,
                1.,
                1.,
            ] {
                y = $fma(y, r, $set(coeff));
            }
            (n, y)
        }};
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn normalize256(x: &mut [f32]) {
        let peak = unsafe { max256(x) };
        let p = _mm256_set1_ps(peak);
        let mut sum0 = _mm256_setzero_pd();
        let mut sum1 = _mm256_setzero_pd();
        let (groups, tail) = x.as_chunks_mut::<8>();
        for row in groups.iter_mut() {
            let v = unsafe { _mm256_loadu_ps(row.as_ptr()) };
            let z = _mm256_max_ps(_mm256_sub_ps(v, p), _mm256_set1_ps(-104.));
            let (n, y) = polynomial!(
                z,
                _mm256_set1_ps,
                _mm256_fmadd_ps,
                _mm256_mul_ps,
                _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>
            );
            let bits = _mm256_slli_epi32::<23>(_mm256_add_epi32(
                _mm256_cvttps_epi32(n),
                _mm256_set1_epi32(191),
            ));
            let exp = _mm256_mul_ps(
                _mm256_mul_ps(y, _mm256_castsi256_ps(bits)),
                _mm256_set1_ps(f32::from_bits(63 << 23)),
            );
            sum0 = _mm256_add_pd(sum0, _mm256_cvtps_pd(_mm256_castps256_ps128(exp)));
            sum1 = _mm256_add_pd(sum1, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(exp)));
            unsafe { _mm256_storeu_ps(row.as_mut_ptr(), exp) };
        }
        let mut parts = [0.; 4];
        unsafe { _mm256_storeu_pd(parts.as_mut_ptr(), _mm256_add_pd(sum0, sum1)) };
        let mut total = parts.into_iter().sum::<f64>();
        for e in tail {
            *e = (*e - peak).exp();
            total += *e as f64;
        }
        let inv = total.recip() as f32;
        for v in x {
            *v *= inv;
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn normalize512(x: &mut [f32]) {
        let peak = unsafe { max256(x) };
        let p = _mm512_set1_ps(peak);
        let mut sum0 = _mm512_setzero_pd();
        let mut sum1 = _mm512_setzero_pd();
        let (groups, tail) = x.as_chunks_mut::<16>();
        for row in groups.iter_mut() {
            let v = unsafe { _mm512_loadu_ps(row.as_ptr()) };
            let z = _mm512_max_ps(_mm512_sub_ps(v, p), _mm512_set1_ps(-104.));
            let (n, y) = polynomial!(
                z,
                _mm512_set1_ps,
                _mm512_fmadd_ps,
                _mm512_mul_ps,
                _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>
            );
            let exp = _mm512_scalef_ps(y, n);
            sum0 = _mm512_add_pd(sum0, _mm512_cvtps_pd(_mm512_castps512_ps256(exp)));
            let high = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(exp)));
            sum1 = _mm512_add_pd(sum1, _mm512_cvtps_pd(high));
            unsafe { _mm512_storeu_ps(row.as_mut_ptr(), exp) };
        }
        let mut total = _mm512_reduce_add_pd(_mm512_add_pd(sum0, sum1));
        for e in tail {
            *e = (*e - peak).exp();
            total += *e as f64;
        }
        let inv = total.recip() as f32;
        for v in x {
            *v *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attention64_matches_reference() {
        let Ok(kernel) = Kernel::select("avx512") else {
            return;
        };
        let generate = |n| (0..n).map(|i| (i as f32 * 0.178).sin()).collect::<Vec<_>>();
        let query = generate(64);
        for n in [1, 2, 63, 64, 127, 256] {
            let kv = generate(n * 256);
            let mut scores = vec![0.; n];
            let mut actual = [0.; 64];
            assert!(attention64(
                kernel,
                &query,
                &kv,
                128,
                64,
                &mut scores,
                &mut actual
            ));
            for (row, s) in kv.as_chunks::<256>().0.iter().zip(&mut scores) {
                *s = crate::math::dot(&query, &row[64..128]) * 0.125;
            }
            softmax(&mut scores);
            let mut expected = [0.; 64];
            for (row, &s) in kv.as_chunks::<256>().0.iter().zip(&scores) {
                crate::math::axpy(&mut expected, &row[192..], s);
            }
            for (a, b) in expected.into_iter().zip(actual) {
                assert!((a - b).abs() < 2e-6);
            }
        }
    }
    #[test]
    fn stable_max_and_softmax_including_subnormals() {
        for n in [64, 65, 71, 128, 255, 16384, 32768] {
            let mut x = (0..n)
                .map(|i| -((i * 751 % 11797) as f32) / 100.)
                .collect::<Vec<_>>();
            x[0] = -97.;
            x[7] = 1.;
            x[n - 1] = 1.;
            assert_eq!(argmax(&x), 7);
            let mut oracle = x.clone();
            softmax(&mut oracle);
            for name in ["avx2", "avx512"] {
                let Ok(k) = Kernel::select(name) else {
                    continue;
                };
                let mut out = x.clone();
                normalize(k, &mut out);
                for (&a, &b) in out.iter().zip(&oracle) {
                    assert!(
                        a.to_bits().abs_diff(b.to_bits()) <= 4,
                        "{name} size {n} {a} {b}"
                    );
                }
            }
        }
    }
}
