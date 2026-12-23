//! Row-major weights, FP32 reductions. A row is reduced in the same order for
//! an isolated token, an MTP verification tile or a batch of independent requests.
use rayon::prelude::*;
use std::sync::OnceLock;

#[derive(Clone, Copy)]
pub enum Weights<'a> {
    F32(&'a [f32]),
    Bf16(&'a [u16]),
    Q8(&'a [i8], &'a [f32]),
}
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub rows: usize,
    pub cols: usize,
    pub data: Weights<'a>,
}

#[inline]
fn expand(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

pub fn use_simd() -> bool {
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::env::var_os("KORA_SCALAR").is_none()
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

pub fn use_wide() -> bool {
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            use_simd()
                && std::env::var_os("KORA_DISABLE_AVX512").is_none()
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512dq")
                && is_x86_feature_detected!("avx512bw")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use std::arch::x86_64::*;

    // Each 512-bit register packs two of the AVX2 accumulators. The final
    // reduction deliberately combines (a+b)+(c+d) in the same lane order as
    // the 256-bit kernel. Multiple requests share the same expanded weights.
    macro_rules! wide_kernel {
        ($name:ident,$ty:ty,$load:expr) => {
            #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq")]
            pub unsafe fn $name<const N: usize>(x: &[f32], w: &[$ty], scale: f32, out: &mut [f32]) {
                let k = w.len();
                debug_assert!(k.is_multiple_of(32) && x.len() >= k * N && out.len() >= N);
                unsafe {
                    let mut lo = [_mm512_setzero_ps(); N];
                    let mut hi = lo;
                    let load = $load;
                    for i in (0..k).step_by(32) {
                        let a = load(w.as_ptr().add(i));
                        let b = load(w.as_ptr().add(i + 16));
                        for j in 0..N {
                            let p = x.as_ptr().add(j * k + i);
                            lo[j] = _mm512_fmadd_ps(_mm512_loadu_ps(p), a, lo[j]);
                            hi[j] = _mm512_fmadd_ps(_mm512_loadu_ps(p.add(16)), b, hi[j]);
                        }
                    }
                    for j in 0..N {
                        let a = _mm256_add_ps(
                            _mm512_castps512_ps256(lo[j]),
                            _mm512_extractf32x8_ps::<1>(lo[j]),
                        );
                        let b = _mm256_add_ps(
                            _mm512_castps512_ps256(hi[j]),
                            _mm512_extractf32x8_ps::<1>(hi[j]),
                        );
                        let sum = _mm256_add_ps(a, b);
                        let f = _mm_add_ps(
                            _mm256_castps256_ps128(sum),
                            _mm256_extractf128_ps::<1>(sum),
                        );
                        let f = _mm_add_ps(f, _mm_movehl_ps(f, f));
                        out[j] = _mm_cvtss_f32(_mm_add_ss(f, _mm_shuffle_ps::<0x55>(f, f))) * scale;
                    }
                }
            }
        };
    }
    wide_kernel!(fp_wide, f32, |p: *const f32| _mm512_loadu_ps(p));
    wide_kernel!(bf_wide, u16, |p: *const u16| _mm512_castsi512_ps(
        _mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(p.cast())))
    ));
    wide_kernel!(q_wide, i8, |p: *const i8| _mm512_cvtepi32_ps(
        _mm512_cvtepi8_epi32(_mm_loadu_si128(p.cast()))
    ));

    // Every load in the unrolled loop is contained in the checked row. Rows
    // with an odd width (notably the CopyDoc gate) use an unaligned scalar tail.
    macro_rules! kernel {
        ($name:ident,$ty:ty,$load:expr,$convert:expr) => {
            #[target_feature(enable = "avx2,fma")]
            pub unsafe fn $name(x: &[f32], w: &[$ty]) -> f32 {
                debug_assert_eq!(x.len(), w.len());
                unsafe {
                    let mut a = _mm256_setzero_ps();
                    let mut b = a;
                    let mut c = a;
                    let mut d = a;
                    let mut i = 0;
                    let load = $load;
                    while i + 32 <= x.len() {
                        a = _mm256_fmadd_ps(
                            _mm256_loadu_ps(x.as_ptr().add(i)),
                            load(w.as_ptr().add(i)),
                            a,
                        );
                        b = _mm256_fmadd_ps(
                            _mm256_loadu_ps(x.as_ptr().add(i + 8)),
                            load(w.as_ptr().add(i + 8)),
                            b,
                        );
                        c = _mm256_fmadd_ps(
                            _mm256_loadu_ps(x.as_ptr().add(i + 16)),
                            load(w.as_ptr().add(i + 16)),
                            c,
                        );
                        d = _mm256_fmadd_ps(
                            _mm256_loadu_ps(x.as_ptr().add(i + 24)),
                            load(w.as_ptr().add(i + 24)),
                            d,
                        );
                        i += 32;
                    }
                    a = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
                    while i + 8 <= x.len() {
                        a = _mm256_fmadd_ps(
                            _mm256_loadu_ps(x.as_ptr().add(i)),
                            load(w.as_ptr().add(i)),
                            a,
                        );
                        i += 8;
                    }
                    let f = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
                    let f = _mm_add_ps(f, _mm_movehl_ps(f, f));
                    let mut sum = _mm_cvtss_f32(_mm_add_ss(f, _mm_shuffle_ps::<0x55>(f, f)));
                    for j in i..x.len() {
                        sum += x[j] * ($convert)(w[j]);
                    }
                    sum
                }
            }
        };
    }
    kernel!(f32dot, f32, |p: *const f32| _mm256_loadu_ps(p), |v: f32| v);
    kernel!(
        bf16dot,
        u16,
        |p: *const u16| _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(p.cast())
        ))),
        super::expand
    );
    kernel!(
        q8dot,
        i8,
        |p: *const i8| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p.cast()))),
        |v: i8| v as f32
    );
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if use_simd() {
        // SAFETY: feature checks and equal slice lengths above.
        return unsafe { avx::f32dot(a, b) };
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Matrix<'_> {
    pub fn read(self, row: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        let r = row * self.cols..(row + 1) * self.cols;
        match self.data {
            Weights::F32(w) => out.copy_from_slice(&w[r]),
            Weights::Bf16(w) => out.iter_mut().zip(&w[r]).for_each(|(o, &v)| *o = expand(v)),
            Weights::Q8(w, s) => out
                .iter_mut()
                .zip(&w[r])
                .for_each(|(o, &v)| *o = (v as f32) * s[row]),
        }
    }

    #[inline]
    pub fn row_dot(self, row: usize, x: &[f32]) -> f32 {
        assert_eq!(x.len(), self.cols);
        let r = row * self.cols..(row + 1) * self.cols;
        match self.data {
            Weights::F32(w) => dot(x, &w[r]),
            Weights::Bf16(w) => {
                let y = &w[r];
                #[cfg(target_arch = "x86_64")]
                if use_simd() {
                    return unsafe { avx::bf16dot(x, y) };
                }
                x.iter().zip(y).map(|(&a, &b)| a * expand(b)).sum()
            }
            Weights::Q8(w, s) => {
                let y = &w[r];
                #[cfg(target_arch = "x86_64")]
                if use_simd() {
                    return unsafe { avx::q8dot(x, y) } * s[row];
                }
                x.iter().zip(y).map(|(&a, &b)| a * (b as f32)).sum::<f32>() * s[row]
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn wide<const N: usize>(self, row: usize, x: &[f32], out: &mut [f32]) {
        let range = row * self.cols..(row + 1) * self.cols;
        // SAFETY: project checks the input stride. Each dispatch consumes only
        // N complete rows, and this entry point is guarded by use_wide().
        assert!(self.cols.is_multiple_of(32) && x.len() >= N * self.cols && out.len() >= N);
        unsafe {
            match self.data {
                Weights::F32(w) => avx::fp_wide::<N>(x, &w[range], 1., out),
                Weights::Bf16(w) => avx::bf_wide::<N>(x, &w[range], 1., out),
                Weights::Q8(w, s) => avx::q_wide::<N>(x, &w[range], s[row], out),
            }
        }
    }

    fn project_row(self, row: usize, x: &[f32], out: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if self.cols.is_multiple_of(32) && use_wide() {
            let mut j = 0;
            while j + 8 <= out.len() {
                self.wide::<8>(row, &x[j * self.cols..], &mut out[j..]);
                j += 8;
            }
            if j + 4 <= out.len() {
                self.wide::<4>(row, &x[j * self.cols..], &mut out[j..]);
                j += 4;
            }
            if j + 2 <= out.len() {
                self.wide::<2>(row, &x[j * self.cols..], &mut out[j..]);
                j += 2;
            }
            if j < out.len() {
                self.wide::<1>(row, &x[j * self.cols..], &mut out[j..]);
            }
            return;
        }
        for (v, input) in out.iter_mut().zip(x.chunks_exact(self.cols)) {
            *v = self.row_dot(row, input);
        }
    }

    /// X[n,in] * W[out,in]^T. Parallelize over weight rows, retaining a row
    /// in L1 across requests. Avoid a transpose in the single-token hot path.
    pub fn project(self, x: &[f32]) -> Vec<f32> {
        assert!(x.len().is_multiple_of(self.cols));
        let n = x.len() / self.cols;
        if n == 0 {
            return vec![];
        }
        let mut y = vec![0.0; self.rows * n];
        let parallel = self.rows * self.cols * n >= 160_000
            && self.rows >= 64
            && rayon::current_num_threads() > 1;
        if n == 1 {
            let calc = |(i, v): (usize, &mut f32)| self.project_row(i, x, std::slice::from_mut(v));
            if parallel {
                y.par_iter_mut().enumerate().with_min_len(32).for_each(calc);
            } else {
                y.iter_mut().enumerate().for_each(calc);
            }
        } else if parallel {
            let mut tmp = vec![0.0; self.rows * n];
            // Reuse a short range of X across adjacent weight rows. This
            // keeps the FFN working set bounded for 32/64-way generation.
            let span = if self.cols > 1536 { 4 } else { 8 };
            if n > span {
                tmp.par_chunks_mut(n * 16)
                    .enumerate()
                    .for_each(|(group, part)| {
                        for j in (0..n).step_by(span) {
                            let end = n.min(j + span);
                            let panel = &x[j * self.cols..end * self.cols];
                            for (i, out) in part.chunks_exact_mut(n).enumerate() {
                                self.project_row(group * 16 + i, panel, &mut out[j..end]);
                            }
                        }
                    });
            } else {
                tmp.par_chunks_exact_mut(n)
                    .enumerate()
                    .with_min_len(16)
                    .for_each(|(row, out)| self.project_row(row, x, out));
            }
            let transpose = |(group, block): (usize, &mut [f32])| {
                for (i, src) in tmp.chunks_exact(n).enumerate() {
                    let count = block.len() / self.rows;
                    for j in 0..count {
                        block[j * self.rows + i] = src[group * 4 + j];
                    }
                }
            };
            if y.len() >= 65_536 {
                y.par_chunks_mut(self.rows * 4)
                    .enumerate()
                    .for_each(transpose);
            } else {
                y.chunks_mut(self.rows * 4).enumerate().for_each(transpose);
            }
        } else {
            for (input, output) in x.chunks_exact(self.cols).zip(y.chunks_exact_mut(self.rows)) {
                for (i, v) in output.iter_mut().enumerate() {
                    *v = self.row_dot(i, input);
                }
            }
        }
        y
    }
}

pub fn rms(x: &[f32]) -> f32 {
    (dot(x, x) / (x.len() as f32) + 1e-5).sqrt()
}
pub fn norm_into(x: &[f32], w: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), w.len());
    let inv = rms(x).recip();
    for ((o, &a), &b) in y.iter_mut().zip(x).zip(w) {
        *o = (a * inv) * b;
    }
}
pub fn norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    assert!(x.len().is_multiple_of(w.len()));
    let mut y = vec![0.; x.len()];
    for (a, b) in x.chunks_exact(w.len()).zip(y.chunks_exact_mut(w.len())) {
        norm_into(a, w, b);
    }
    y
}
pub fn l2(x: &mut [f32], eps: f32) {
    let n = dot(x, x).sqrt().max(eps);
    for a in x {
        *a /= n;
    }
}
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
pub fn argmax(x: &[f32]) -> usize {
    let mut i = 0;
    for j in 1..x.len() {
        if x[j] > x[i] {
            i = j;
        }
    }
    i
}
pub fn softmax(x: &mut [f32]) {
    let peak = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if peak == f32::NEG_INFINITY {
        x.fill(0.0);
        return;
    }
    let mut sum = 0.0f64;
    for p in &mut *x {
        *p = (*p - peak).exp();
        sum += *p as f64;
    }
    let inv = (sum as f32).recip();
    for p in x {
        *p *= inv;
    }
}
pub fn add_scaled(y: &mut [f32], x: &[f32], weight: f32) {
    assert_eq!(y.len(), x.len());
    for (o, &a) in y.iter_mut().zip(x) {
        *o += a * weight;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rows_and_tails() {
        for cols in [1, 3, 7, 8, 9, 15, 17, 31, 32, 63, 64, 127, 769, 833, 2560] {
            let x: Vec<_> = (0..cols).map(|i| (i as f32 * 0.17).sin()).collect();
            let b: Vec<_> = x.iter().map(|f| (f.to_bits() >> 16) as u16).collect();
            let q: Vec<_> = x.iter().map(|f| (f * 127.) as i8).collect();
            for data in [
                Weights::F32(&x),
                Weights::Bf16(&b),
                Weights::Q8(&q, &[0.01]),
            ] {
                let w = Matrix {
                    rows: 1,
                    cols,
                    data,
                };
                let mut row = vec![0.; cols];
                w.read(0, &mut row);
                let oracle = row
                    .iter()
                    .zip(&x)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>();
                let got = w.row_dot(0, &x);
                assert!(
                    (got as f64 - oracle).abs() < 2e-6 * oracle.abs().max(1.0),
                    "{cols} {got} {oracle}"
                );
                assert_eq!(w.project(&x.repeat(4)), vec![got; 4]);
            }
        }
    }
    #[test]
    fn tiled_reductions_are_bit_identical() {
        let k = 768;
        let x: Vec<_> = (0..k * 19).map(|i| (i as f32 * 0.15).cos()).collect();
        let fp: Vec<_> = (0..k).map(|i| (i as f32 * 0.3).sin()).collect();
        let bf: Vec<_> = fp.iter().map(|f| (f.to_bits() >> 16) as u16).collect();
        let q: Vec<_> = fp.iter().map(|f| (f * 124.) as i8).collect();
        for data in [
            Weights::F32(&fp),
            Weights::Bf16(&bf),
            Weights::Q8(&q, &[0.013]),
        ] {
            let w = Matrix {
                rows: 1,
                cols: k,
                data,
            };
            for n in 1..=19 {
                let mut out = vec![0.; n];
                w.project_row(0, &x[..n * k], &mut out);
                for (j, &got) in out.iter().enumerate() {
                    let want = w.row_dot(0, &x[j * k..(j + 1) * k]);
                    assert_eq!(got.to_bits(), want.to_bits(), "batch {n}, row {j}");
                }
            }
        }
    }
    #[test]
    fn deterministic_parallel_batch() {
        let w: Vec<_> = (0..256 * 768).map(|x| (x % 19) as f32).collect();
        let m = Matrix {
            rows: 256,
            cols: 768,
            data: Weights::F32(&w),
        };
        let x: Vec<_> = (0..768 * 4).map(|x| (x as f32).sin()).collect();
        assert_eq!(
            m.project(&x),
            x.as_chunks::<768>()
                .0
                .iter()
                .flat_map(|r| m.project(r))
                .collect::<Vec<_>>()
        );
    }
    #[test]
    fn softmax_empty_and_ties() {
        let mut a = [f32::NEG_INFINITY; 4];
        softmax(&mut a);
        assert_eq!(a, [0.; 4]);
        let mut b = [0., 200., 200.];
        softmax(&mut b);
        assert_eq!(argmax(&b), 1);
        assert_eq!(b, [0., 0.5, 0.5]);
    }
}
