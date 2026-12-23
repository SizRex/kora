//! Row-major weights, FP32 reductions. A row is reduced in the same order for
//! an isolated token, an MTP verification tile or a batch of independent requests.
use rayon::prelude::*;
use std::sync::OnceLock;

#[derive(Clone, Copy)]
pub enum Weights<'a> {
    F32(&'a [f32]),
    Bf16(&'a [u16]),
    Q8(&'a [i8], &'a [f32]),
    Q4(&'a [[u8; 16]], &'a [u16]),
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

// Expand IEEE binary16 without an extra dependency. Image::open rejects
// non-finite scales. The smallest subnormal represents exactly 2^-24.
#[inline]
fn half_scale(bits: u16) -> f32 {
    let sign = (bits as u32 & 0x8000) << 16;
    let mag = bits as u32 & 0x7fff;
    if mag < 0x400 {
        let v = mag as f32 * (1.0 / 16_777_216.);
        f32::from_bits(sign | v.to_bits())
    } else {
        f32::from_bits(sign | ((mag << 13) + 0x3800_0000))
    }
}

#[inline]
fn q4_value(block: &[u8; 16], i: usize, scale: f32) -> f32 {
    let byte = block[i % 16];
    let code = if i < 16 { byte & 15 } else { byte >> 4 };
    (code as i32 - 8) as f32 * scale
}

fn q4_scalar(x: &[f32], blocks: &[[u8; 16]], scales: &[u16]) -> f32 {
    let mut sum = 0.;
    for ((part, block), &bits) in x.chunks(32).zip(blocks).zip(scales) {
        let scale = half_scale(bits);
        for (i, &v) in part.iter().enumerate() {
            sum += v * q4_value(block, i, scale);
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
fn q4_simd() -> bool {
    use_simd() && is_x86_feature_detected!("f16c")
}

#[cfg(target_arch = "x86_64")]
fn q4_wide_available() -> bool {
    use_wide() && q4_simd() && is_x86_feature_detected!("avx512vl")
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

    // Q4_0 stores columns [0..16] in the low nibbles and [16..32] in
    // the high ones. Use the same four reductions in both vector widths.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn reduce_q4(a: __m256, b: __m256, c: __m256, d: __m256) -> f32 {
        let sum = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
        let f = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
        let f = _mm_add_ps(f, _mm_movehl_ps(f, f));
        _mm_cvtss_f32(_mm_add_ss(f, _mm_shuffle_ps::<0x55>(f, f)))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn q4_dot<const N: usize>(
        x: &[f32],
        blocks: &[[u8; 16]],
        scales: &[u16],
        out: &mut [f32],
    ) {
        let k = blocks.len() * 32;
        debug_assert!(scales.len() == blocks.len() && x.len() >= N * k && out.len() >= N);
        let mut acc = [[_mm256_setzero_ps(); 4]; N];
        let mask = _mm256_set1_epi32(15);
        let bias = _mm256_set1_epi32(8);
        unsafe {
            for (i, (block, &bits)) in blocks.iter().zip(scales).enumerate() {
                let s = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)));
                let a = _mm256_cvtepu8_epi32(_mm_loadl_epi64(block.as_ptr().cast()));
                let b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(block.as_ptr().add(8).cast()));
                let unpack = |v| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v, bias)), s);
                let weights = [
                    unpack(_mm256_and_si256(a, mask)),
                    unpack(_mm256_and_si256(b, mask)),
                    unpack(_mm256_srli_epi32::<4>(a)),
                    unpack(_mm256_srli_epi32::<4>(b)),
                ];
                for (j, row) in acc.iter_mut().enumerate() {
                    let p = x.as_ptr().add(j * k + i * 32);
                    for lane in 0..4 {
                        row[lane] = _mm256_fmadd_ps(
                            _mm256_loadu_ps(p.add(lane * 8)),
                            weights[lane],
                            row[lane],
                        );
                    }
                }
            }
        }
        for (sum, [a, b, c, d]) in out.iter_mut().zip(acc) {
            *sum = reduce_q4(a, b, c, d);
        }
    }

    // R weight rows share N input vectors. Both the single-vector and
    // batch kernels visit each row's groups in exactly the same order.
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl")]
    pub unsafe fn q4_wide<const R: usize, const N: usize>(
        x: &[f32],
        blocks: &[[u8; 16]],
        scales: &[u16],
        out: &mut [f32],
        stride: usize,
    ) {
        let groups = blocks.len() / R;
        let k = groups * 32;
        debug_assert!(
            scales.len() == blocks.len() && x.len() >= N * k && out.len() >= (R - 1) * stride + N
        );
        let mut lo = [[_mm512_setzero_ps(); N]; R];
        let mut hi = lo;
        // A permute uses just four index bits. This decodes the bias and
        // converts to FP32 without a separate mask, subtraction or cast.
        let levels = _mm512_setr_ps(
            -8., -7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.,
        );
        unsafe {
            for i in 0..groups {
                for r in 0..R {
                    let ix = r * groups + i;
                    let bits = *scales.get_unchecked(ix);
                    let block = blocks.get_unchecked(ix);
                    let s = _mm512_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)));
                    let codes = _mm512_cvtepu8_epi32(_mm_loadu_si128(block.as_ptr().cast()));
                    let a = _mm512_mul_ps(_mm512_permutexvar_ps(codes, levels), s);
                    let b = _mm512_mul_ps(
                        _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(codes), levels),
                        s,
                    );
                    for j in 0..N {
                        let p = x.as_ptr().add(j * k + i * 32);
                        lo[r][j] = _mm512_fmadd_ps(_mm512_loadu_ps(p), a, lo[r][j]);
                        hi[r][j] = _mm512_fmadd_ps(_mm512_loadu_ps(p.add(16)), b, hi[r][j]);
                    }
                }
            }
        }
        for r in 0..R {
            for j in 0..N {
                out[r * stride + j] = reduce_q4(
                    _mm512_castps512_ps256(lo[r][j]),
                    _mm512_extractf32x8_ps::<1>(lo[r][j]),
                    _mm512_castps512_ps256(hi[r][j]),
                    _mm512_extractf32x8_ps::<1>(hi[r][j]),
                );
            }
        }
    }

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
    #[inline]
    fn groups(self, row: usize) -> std::ops::Range<usize> {
        let n = self.cols.div_ceil(32);
        row * n..(row + 1) * n
    }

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
            Weights::Q4(w, s) => {
                let groups = self.groups(row);
                for ((part, block), &bits) in
                    out.chunks_mut(32).zip(&w[groups.clone()]).zip(&s[groups])
                {
                    let scale = half_scale(bits);
                    for (i, dst) in part.iter_mut().enumerate() {
                        *dst = q4_value(block, i, scale);
                    }
                }
            }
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
            Weights::Q4(w, s) => {
                let groups = self.groups(row);
                let (w, s) = (&w[groups.clone()], &s[groups]);
                #[cfg(target_arch = "x86_64")]
                if q4_simd() {
                    let mut sum = [0.];
                    let n = x.len() / 32;
                    // SAFETY: only complete blocks use unaligned vector loads.
                    unsafe {
                        if q4_wide_available() {
                            avx::q4_wide::<1, 1>(x, &w[..n], &s[..n], &mut sum, 1);
                        } else {
                            avx::q4_dot::<1>(x, &w[..n], &s[..n], &mut sum);
                        }
                    }
                    return sum[0] + q4_scalar(&x[n * 32..], &w[n..], &s[n..]);
                }
                q4_scalar(x, w, s)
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
                Weights::Q4(w, s) => {
                    let r = self.groups(row);
                    avx::q4_wide::<1, N>(x, &w[r.clone()], &s[r], out, N)
                }
            }
        }
    }

    fn project_row(self, row: usize, x: &[f32], out: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if self.cols.is_multiple_of(32)
            && use_wide()
            && (!matches!(self.data, Weights::Q4(..)) || q4_wide_available())
        {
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
        #[cfg(target_arch = "x86_64")]
        if let Weights::Q4(w, s) = self.data
            && self.cols.is_multiple_of(32)
            && q4_simd()
            && out.len() >= 2
        {
            let r = self.groups(row);
            let mut j = 0;
            while j + 2 <= out.len() {
                let panel = &x[j * self.cols..(j + 2) * self.cols];
                // SAFETY: two complete inputs, checked group slices and F16C/AVX2/FMA.
                unsafe {
                    avx::q4_dot::<2>(panel, &w[r.clone()], &s[r.clone()], &mut out[j..]);
                }
                j += 2;
            }
            if j < out.len() {
                out[j] = self.row_dot(row, &x[j * self.cols..]);
            }
            return;
        }
        for (v, input) in out.iter_mut().zip(x.chunks_exact(self.cols)) {
            *v = self.row_dot(row, input);
        }
    }

    fn project_panel(self, row: usize, x: &[f32], dst: &mut [f32], stride: usize, start: usize) {
        let width = x.len() / self.cols;
        #[cfg(target_arch = "x86_64")]
        if let Weights::Q4(w, s) = self.data
            && width == 4
            && self.cols.is_multiple_of(32)
            && (dst.len() / stride).is_multiple_of(2)
            && q4_wide_available()
        {
            // Share four inputs across two weight rows. AVX-512VL lets the
            // compiler also use the upper registers for the FP16 broadcasts.
            let groups = self.cols / 32;
            for (i, pair) in dst.chunks_exact_mut(2 * stride).enumerate() {
                let base = (row + i * 2) * groups;
                let r = base..base + 2 * groups;
                // SAFETY: two complete weight rows, matching scales, four
                // input vectors and two output strides with room for four.
                unsafe { avx::q4_wide::<2, 4>(x, &w[r.clone()], &s[r], &mut pair[start..], stride) }
            }
            return;
        }
        for (i, out) in dst.chunks_exact_mut(stride).enumerate() {
            self.project_row(row + i, x, &mut out[start..start + width]);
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
            let span = if self.cols > 1536 || matches!(self.data, Weights::Q4(..)) {
                4
            } else {
                8
            };
            if n > span {
                tmp.par_chunks_mut(n * 16)
                    .enumerate()
                    .for_each(|(group, part)| {
                        for j in (0..n).step_by(span) {
                            let end = n.min(j + span);
                            let panel = &x[j * self.cols..end * self.cols];
                            self.project_panel(group * 16, panel, part, n, j);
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
    fn q4_half_and_nibble_order() {
        for (bits, expected) in [
            (0, 0.),
            (0x8000, -0.),
            (1, 2f32.powi(-24)),
            (0x83ff, -1023. * 2f32.powi(-24)),
            (0x0400, 2f32.powi(-14)),
            (0xb800, -0.5),
            (0x7bff, 65504.),
        ] {
            assert_eq!(half_scale(bits).to_bits(), expected.to_bits());
        }
        let block = std::array::from_fn(|i| (i | ((15 - i) << 4)) as u8);
        let blocks = [block; 4];
        let m = Matrix {
            rows: 2,
            cols: 33,
            data: Weights::Q4(&blocks, &[0x3c00, 0x3800, 0xbc00, 0]),
        };
        let mut row = [0.; 33];
        for i in 0..2 {
            m.read(i, &mut row);
            let scale = if i == 0 { 1. } else { -1. };
            for j in 0..16 {
                assert_eq!(row[j], (j as f32 - 8.) * scale);
                assert_eq!(row[j + 16], (7. - j as f32) * scale);
            }
            assert_eq!(row[32], if i == 0 { -4. } else { 0. });
        }
    }

    #[test]
    fn q4_scalar_simd_tiles_and_partial_groups() {
        for cols in [1usize, 15, 17, 31, 32, 63, 64, 96, 768, 833, 2560] {
            let count = cols.div_ceil(32);
            let w: Vec<[u8; 16]> = (0..count)
                .map(|g| std::array::from_fn(|i| (i * 43 + g * 71) as u8))
                .collect();
            let scales: Vec<_> = (0..count)
                .map(|i| [0x3157, 0xb420, 0x81ff, 0, 0x24ee][i % 5])
                .collect();
            let m = Matrix {
                rows: 1,
                cols,
                data: Weights::Q4(&w, &scales),
            };
            let x: Vec<_> = (0..cols * 19).map(|i| (i as f32 * 0.15).cos()).collect();
            let mut out = [0.; 19];
            m.project_row(0, &x, &mut out);
            let mut row = vec![0.; cols];
            m.read(0, &mut row);
            for (input, got) in x.chunks_exact(cols).zip(out) {
                let reference: f64 = row
                    .iter()
                    .zip(input)
                    .map(|(&w, &x)| w as f64 * x as f64)
                    .sum();
                let base = q4_scalar(input, &w, &scales);
                assert!((base as f64 - reference).abs() < 1e-4);
                assert!(
                    (got as f64 - reference).abs() < 1e-4,
                    "{cols} {got} {reference}"
                );
                assert_eq!(got.to_bits(), m.row_dot(0, input).to_bits());
            }
            #[cfg(target_arch = "x86_64")]
            if q4_simd() && cols % 32 == 0 {
                let mut narrow = [0.; 2];
                // SAFETY: two complete inputs and runtime CPU feature checks.
                unsafe {
                    avx::q4_dot::<2>(&x, &w, &scales, &mut narrow);
                }
                assert_eq!(narrow, out[..2]);
            }
        }
    }

    #[test]
    fn q4_parallel_panels_match_isolated_inputs() {
        let cols = 768;
        for rows in [67, 68] {
            let count = rows * (cols / 32);
            let blocks: Vec<[u8; 16]> = (0..count)
                .map(|i| std::array::from_fn(|j| (i * 13 + j * 51) as u8))
                .collect();
            let scales: Vec<_> = (0..count)
                .map(|i| [0x3401, 0x8100, 0x3c00, 0xb608, 0][i % 5])
                .collect();
            let m = Matrix {
                rows,
                cols,
                data: Weights::Q4(&blocks, &scales),
            };
            let x: Vec<_> = (0..cols * 19).map(|i| (i as f32 * 0.13).sin()).collect();
            let expected: Vec<_> = x
                .chunks_exact(cols)
                .flat_map(|input| m.project(input))
                .collect();
            for batch in [2, 4, 5, 6, 8, 17, 19] {
                assert_eq!(m.project(&x[..cols * batch]), expected[..rows * batch]);
            }
        }
    }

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
