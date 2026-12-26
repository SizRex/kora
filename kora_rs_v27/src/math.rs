//! Row-major projections. A batch tile reuses decoded weights across inputs.
//! The reduction order for one input is independent of the tile size.
use crate::pool::Pool;
use anyhow::{Result, bail};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    Scalar,
    Avx2,
    Avx512,
}

impl Kernel {
    pub fn select(request: &str) -> Result<Self> {
        if request == "scalar" {
            return Ok(Self::Scalar);
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            if matches!(request, "auto" | "avx512")
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
            {
                return Ok(Self::Avx512);
            }
            if matches!(request, "auto" | "avx2") {
                return Ok(Self::Avx2);
            }
        }
        if request == "auto" {
            return Ok(Self::Scalar);
        }
        bail!("unknown or unavailable SIMD choice {request}")
    }
}

pub(crate) struct Executor {
    pub(crate) pool: Pool,
    pub(crate) kernel: Kernel,
}

impl Executor {
    pub fn new(threads: usize, request: &str) -> Result<Self> {
        Ok(Self {
            pool: Pool::new(threads)?,
            kernel: Kernel::select(request)?,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Weights<'a> {
    F32(&'a [f32]),
    Bf16(&'a [u16]),
    Q8(&'a [i8], &'a [f32]),
    Q4(&'a [u8], &'a [u16]),
}

#[derive(Clone, Copy)]
pub(crate) struct Matrix<'a> {
    weights: Weights<'a>,
    tiled: bool,
    start: usize,
    rows: usize,
    cols: usize,
}

#[inline]
fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn half(bits: u16) -> f32 {
    let magnitude = u32::from(bits & 0x7fff);
    let sign = u32::from(bits & 0x8000) << 16;
    match magnitude {
        0..=1023 => f32::from_bits(sign | ((magnitude as f32 * (1.0 / 16_777_216.0)).to_bits())),
        0x7c00.. => f32::from_bits(sign | 0x7f80_0000 | ((magnitude & 1023) << 13)),
        _ => f32::from_bits(sign | ((magnitude + (112 << 10)) << 13)),
    }
}

#[inline]
fn q4(packed: &[u8], block: usize, col: usize) -> f32 {
    let pair = packed[16 * block + (col & 15)];
    f32::from((pair >> ((col & 16) >> 2)) & 15) - 8.0
}

impl<'a> Matrix<'a> {
    pub fn new(rows: usize, cols: usize, weights: Weights<'a>) -> Self {
        // The vector kernels use unchecked loads only after this extent check.
        assert!(rows > 0 && cols > 0);
        let len = rows.checked_mul(cols).unwrap();
        match weights {
            Weights::F32(w) => assert_eq!(w.len(), len),
            Weights::Bf16(w) => assert_eq!(w.len(), len),
            Weights::Q8(w, s) => {
                assert_eq!(w.len(), len);
                assert_eq!(s.len(), rows);
            }
            Weights::Q4(w, s) => {
                assert_eq!(s.len(), rows * cols.div_ceil(32));
                assert_eq!(w.len(), s.len().checked_mul(16).unwrap());
            }
        }
        Self {
            weights,
            tiled: false,
            start: 0,
            rows,
            cols,
        }
    }
    pub(crate) fn tiled(self) -> Self {
        assert!(self.cols.is_multiple_of(32) && matches!(self.weights, Weights::Q4(..)));
        Self {
            tiled: true,
            ..self
        }
    }
    pub fn subset(self, first: usize, rows: usize) -> Self {
        assert!(first <= self.rows && rows <= self.rows - first && rows > 0);
        Self {
            start: self.start + first,
            rows,
            ..self
        }
    }
    pub fn rows(self) -> usize {
        self.rows
    }
    pub fn cols(self) -> usize {
        self.cols
    }

    #[inline]
    fn value(self, row: usize, col: usize) -> f32 {
        let i = row * self.cols + col;
        match self.weights {
            Weights::F32(v) => v[i],
            Weights::Bf16(v) => bf16(v[i]),
            Weights::Q8(v, scale) => v[i] as f32 * scale[row],
            Weights::Q4(v, scale) => {
                if self.tiled && row < (scale.len() / (self.cols / 32)) & !15 {
                    let panel = (row / 16) * (self.cols / 32) + col / 32;
                    let code = v[panel * 256 + (col & 15) * 16 + (row & 15)];
                    let nibble = (code >> ((col & 16) >> 2)) & 15;
                    return (nibble as f32 - 8.) * half(scale[panel * 16 + (row & 15)]);
                }
                let b = row * self.cols.div_ceil(32) + col / 32;
                q4(v, b, col) * half(scale[b])
            }
        }
    }
    pub fn read(self, row: usize, y: &mut [f32]) {
        assert!(row < self.rows && y.len() == self.cols);
        for (i, dst) in y.iter_mut().enumerate() {
            *dst = self.value(row + self.start, i);
        }
    }

    fn scalar(self, row: usize, x: &[f32]) -> f32 {
        // Independent, direct dequantization path for non-x86 and kernel tests.
        (0..self.cols)
            .map(|i| self.value(row, i) as f64 * x[i] as f64)
            .sum::<f64>() as f32
    }

    fn tile<const N: usize>(self, k: Kernel, x: &[f32], first: usize, y: [&mut [f32]; N]) {
        debug_assert_eq!(x.len(), N * self.cols);
        let start = self.start + first;
        #[cfg(target_arch = "x86_64")]
        // SAFETY: Executor can only be constructed through runtime feature
        // detection. Matrix::new, subset and mul validate all row extents.
        unsafe {
            if self.tiled {
                if k == Kernel::Avx512
                    && let Weights::Q4(w, s) = self.weights
                    && start + y[0].len() <= ((s.len() / (self.cols / 32)) & !15)
                {
                    return simd::panel(self.cols, w, s, x, start, y);
                }
            } else {
                match k {
                    Kernel::Avx512 => return simd::wide(self, x, start, y),
                    Kernel::Avx2 => return simd::avx2(self, x, start, y),
                    Kernel::Scalar => {}
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = k;
        for (input, output) in x.chunks_exact(self.cols).zip(y) {
            for (i, dst) in output.iter_mut().enumerate() {
                *dst = self.scalar(start + i, input);
            }
        }
    }
    fn project_range(self, k: Kernel, rows: &mut crate::pool::Rows<'_>, x: &[f32], base: usize) {
        let cols = self.cols;
        let n = x.len() / cols;
        let first = rows.start();
        let mut j = 0;
        if k == Kernel::Avx512 && !self.tiled {
            while j + 8 <= n {
                self.tile(
                    k,
                    &x[j * cols..(j + 8) * cols],
                    first,
                    rows.lanes::<8>(base + j),
                );
                j += 8;
            }
        }
        while j + 4 <= n {
            self.tile(
                k,
                &x[j * cols..(j + 4) * cols],
                first,
                rows.lanes::<4>(base + j),
            );
            j += 4;
        }
        if j + 2 <= n {
            self.tile(
                k,
                &x[j * cols..(j + 2) * cols],
                first,
                rows.lanes::<2>(base + j),
            );
            j += 2;
        }
        if j < n {
            self.tile(k, &x[j * cols..], first, rows.lanes::<1>(base + j));
        }
    }

    pub fn mul(self, exec: &mut Executor, x: &[f32], y: &mut [f32]) {
        let n = x.len() / self.cols;
        assert_eq!(x.len(), n * self.cols);
        assert_eq!(y.len(), n * self.rows);
        let k = exec.kernel;
        exec.pool.rows(
            y,
            self.rows,
            self.rows >= 64 && n * self.rows * self.cols >= 110_000,
            |rows| self.project_range(k, rows, x, 0),
        );
    }

    /// Channel partitions cover the entire list of active experts. All
    /// experts share one completion barrier, even with uneven group sizes.
    pub fn grouped(self, exec: &mut Executor, x: &[f32], y: &mut [f32], offsets: &[usize]) {
        let count = offsets.len() - 1;
        let width = self.rows / count;
        let n = x.len() / self.cols;
        assert_eq!(width * count, self.rows);
        assert_eq!(n * self.cols, x.len());
        assert_eq!(n * width, y.len());
        assert_eq!(offsets[count], n);
        let k = exec.kernel;
        exec.pool
            .rows(y, width, n * width * self.cols >= 110_000, |rows| {
                for (i, pair) in offsets.windows(2).enumerate() {
                    if pair[0] != pair[1] {
                        let group = self.subset(i * width, width);
                        group.project_range(
                            k,
                            rows,
                            &x[pair[0] * self.cols..pair[1] * self.cols],
                            pair[0],
                        );
                    }
                }
            });
    }

    /// Stack independent projections that consume one common input.
    pub fn stacked<const M: usize>(exec: &mut Executor, mats: [Self; M], x: &[f32], y: &mut [f32]) {
        assert!(mats.iter().all(|m| m.cols == x.len()));
        let total = mats.iter().map(|m| m.rows).sum::<usize>();
        assert_eq!(y.len(), total);
        let k = exec.kernel;
        exec.pool
            .rows(y, total, total * x.len() >= 110_000, |rows| {
                let lo = rows.start();
                let [dst] = rows.lanes::<1>(0);
                let hi = lo + dst.len();
                let mut start = 0;
                for m in mats {
                    let left = lo.max(start);
                    let right = hi.min(start + m.rows);
                    if left < right {
                        m.tile(k, x, left - start, [&mut dst[left - lo..right - lo]]);
                    }
                    start += m.rows;
                }
            });
    }

    /// The dense branch and both selected experts have equal output width,
    /// but different input widths. Give each worker a slice of all three.
    pub fn down_three(exec: &mut Executor, mats: [Self; 3], x: &[f32], y: &mut [f32]) {
        let d = mats[0].rows;
        let k = exec.kernel;
        assert!(mats.iter().all(|m| m.rows == d));
        assert_eq!(x.len(), mats.iter().map(|m| m.cols).sum::<usize>());
        assert_eq!(y.len(), 3 * d);
        exec.pool.rows(y, d, d * x.len() >= 110_000, |rows| {
            let first = rows.start();
            let mut start = 0;
            for (m, dst) in mats.into_iter().zip(rows.lanes::<3>(0)) {
                m.tile(k, &x[start..start + m.cols], first, [dst]);
                start += m.cols;
            }
        });
    }
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use super::*;
    use std::arch::x86_64::*;

    // Both paths decode one aligned logical block of 32. Q4 planes contain
    // columns [0,16) in the low nibbles and [16,32) in the high nibbles.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn sum8(x: __m256) -> f32 {
        let a = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps::<1>(x));
        let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
        _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps::<0x55>(b, b)))
    }

    // Specializing the storage type hoists the format branch out of the inner loop.
    macro_rules! choose {
        ($f:ident, $m:ident, $x:ident, $row:ident, $out:ident, $n:ident) => {
            match $m.weights {
                Weights::F32(_) => $f::<$n, 0>($m, $x, $row, $out),
                Weights::Bf16(_) => $f::<$n, 1>($m, $x, $row, $out),
                Weights::Q8(..) => $f::<$n, 2>($m, $x, $row, $out),
                Weights::Q4(..) => $f::<$n, 3>($m, $x, $row, $out),
            }
        };
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn avx2<const N: usize>(
        m: Matrix<'_>,
        x: &[f32],
        row: usize,
        out: [&mut [f32]; N],
    ) {
        unsafe {
            if let Weights::Q4(values, scales) = m.weights
                && is_x86_feature_detected!("f16c")
            {
                return q4_avx2(m.cols, values, scales, x, row, out);
            }
            choose!(narrow_rows, m, x, row, out, N)
        }
    }
    #[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
    pub(super) unsafe fn wide<const N: usize>(
        m: Matrix<'_>,
        x: &[f32],
        row: usize,
        out: [&mut [f32]; N],
    ) {
        unsafe {
            if let Weights::Q4(values, scales) = m.weights {
                return q4_wide(m.cols, values, scales, x, row, out);
            }
            choose!(wide_rows, m, x, row, out, N)
        }
    }

    #[inline(always)]
    fn tail(m: Matrix<'_>, row: usize, x: &[f32], mut sum: f32, scale: f32) -> f32 {
        for (j, &val) in x.iter().enumerate().skip(m.cols / 32 * 32) {
            let w = match m.weights {
                Weights::Q8(v, _) => v[row * m.cols + j] as f32,
                _ => m.value(row, j),
            };
            sum = w.mul_add(val, sum);
        }
        sum * scale
    }

    /// Sixteen output channels share each activation broadcast. A 32-value
    /// block uses just one half-to-float vector conversion. FMA reductions
    /// have the same ordering for single tokens and batched or tiled rows.
    #[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
    pub(super) unsafe fn panel<const N: usize>(
        cols: usize,
        values: &[u8],
        scales: &[u16],
        x: &[f32],
        start: usize,
        mut out: [&mut [f32]; N],
    ) {
        let blocks = cols / 32;
        let lut = _mm512_setr_ps(
            -8., -7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.,
        );
        let end = start + out[0].len();
        // SAFETY: the caller checked that the requested rows end within the
        // packed prefix. Both weight planes cover every aligned group of 16.
        unsafe {
            for row in ((start & !15)..end).step_by(16) {
                let mut sums = [_mm512_setzero_ps(); N];
                for b in 0..blocks {
                    let base = row * blocks + b * 16;
                    let scale =
                        _mm512_cvtph_ps(_mm256_loadu_si256(scales.as_ptr().add(base).cast()));
                    let mut acc = [[_mm512_setzero_ps(); 4]; N];
                    for j in (0..16).step_by(2) {
                        for i in 0..2 {
                            let code = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                                values.as_ptr().add(16 * (base + j + i)).cast(),
                            ));
                            let lo = _mm512_permutexvar_ps(code, lut);
                            let hi = _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(code), lut);
                            for (lane, a) in acc.iter_mut().enumerate() {
                                let src = x.as_ptr().add(lane * cols + b * 32 + j + i);
                                a[i * 2] = _mm512_fmadd_ps(lo, _mm512_set1_ps(*src), a[i * 2]);
                                a[i * 2 + 1] =
                                    _mm512_fmadd_ps(hi, _mm512_set1_ps(*src.add(16)), a[i * 2 + 1]);
                            }
                        }
                    }
                    for (s, a) in sums.iter_mut().zip(acc) {
                        let total =
                            _mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3]));
                        *s = _mm512_fmadd_ps(total, scale, *s);
                    }
                }
                let lo = start.max(row);
                let hi = end.min(row + 16);
                for (v, dst) in sums.into_iter().zip(out.iter_mut()) {
                    if hi - lo == 16 {
                        _mm512_storeu_ps(dst.as_mut_ptr().add(row - start), v);
                    } else {
                        let mut partial = [0.; 16];
                        _mm512_storeu_ps(partial.as_mut_ptr(), v);
                        dst[lo - start..hi - start].copy_from_slice(&partial[lo - row..hi - row]);
                    }
                }
            }
        }
    }

    /// The low four bits are a permute index. The high nibble is a second
    /// index. Signed FP16 scales are applied exactly, without rounding x.
    #[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
    unsafe fn q4_wide<const N: usize>(
        cols: usize,
        values: &[u8],
        scales: &[u16],
        x: &[f32],
        start: usize,
        out: [&mut [f32]; N],
    ) {
        let blocks = cols.div_ceil(32);
        let full = cols / 32;
        let lut = _mm512_setr_ps(
            -8., -7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.,
        );
        // SAFETY: the tensor extent is validated in Matrix::new. Every block
        // has 16 bytes plus a scale. Masked input lanes never cross a row.
        unsafe {
            for r in 0..out[0].len() {
                let first = (start + r) * blocks;
                let mut acc = [[_mm512_setzero_ps(); 2]; N];
                for b in 0..full {
                    let i = first + b;
                    let code =
                        _mm512_cvtepu8_epi32(_mm_loadu_si128(values.as_ptr().add(16 * i).cast()));
                    let scale = _mm512_cvtph_ps(_mm256_set1_epi16(*scales.get_unchecked(i) as i16));
                    let lo = _mm512_mul_ps(_mm512_permutexvar_ps(code, lut), scale);
                    let hi = _mm512_mul_ps(
                        _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(code), lut),
                        scale,
                    );
                    for (n, a) in acc.iter_mut().enumerate() {
                        let src = x.as_ptr().add(n * cols + b * 32);
                        a[0] = _mm512_fmadd_ps(lo, _mm512_loadu_ps(src), a[0]);
                        a[1] = _mm512_fmadd_ps(hi, _mm512_loadu_ps(src.add(16)), a[1]);
                    }
                }
                if full != blocks {
                    let rem = cols % 32;
                    let i = first + full;
                    let code =
                        _mm512_cvtepu8_epi32(_mm_loadu_si128(values.as_ptr().add(16 * i).cast()));
                    let scale = _mm512_cvtph_ps(_mm256_set1_epi16(*scales.get_unchecked(i) as i16));
                    let lo = _mm512_mul_ps(_mm512_permutexvar_ps(code, lut), scale);
                    let hi = _mm512_mul_ps(
                        _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(code), lut),
                        scale,
                    );
                    let mask = (1u32 << rem) - 1;
                    for (n, a) in acc.iter_mut().enumerate() {
                        let src = x.as_ptr().add(n * cols + full * 32);
                        a[0] = _mm512_fmadd_ps(lo, _mm512_maskz_loadu_ps(mask as u16, src), a[0]);
                        if rem > 16 {
                            a[1] = _mm512_fmadd_ps(
                                hi,
                                _mm512_maskz_loadu_ps((mask >> 16) as u16, src.add(16)),
                                a[1],
                            );
                        }
                    }
                }
                for (n, a) in acc.into_iter().enumerate() {
                    out[n][r] = _mm512_reduce_add_ps(_mm512_add_ps(a[0], a[1]));
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn q4_avx2<const N: usize>(
        cols: usize,
        values: &[u8],
        scales: &[u16],
        x: &[f32],
        start: usize,
        out: [&mut [f32]; N],
    ) {
        let blocks = cols.div_ceil(32);
        let full = cols / 32;
        // SAFETY: loads cover full 32-input blocks and any tail uses checked indexing.
        unsafe {
            for r in 0..out[0].len() {
                let first = (start + r) * blocks;
                let mut acc = [[_mm256_setzero_ps(); 4]; N];
                for b in 0..full {
                    let i = first + b;
                    let bytes = _mm_loadu_si128(values.as_ptr().add(i * 16).cast());
                    let scale = _mm256_cvtph_ps(_mm_set1_epi16(*scales.get_unchecked(i) as i16));
                    let mut w = [_mm256_setzero_ps(); 4];
                    for (j, q) in [bytes, _mm_srli_epi16::<4>(bytes)].into_iter().enumerate() {
                        let signed =
                            _mm_sub_epi8(_mm_and_si128(q, _mm_set1_epi8(15)), _mm_set1_epi8(8));
                        w[j * 2] =
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(signed)), scale);
                        w[j * 2 + 1] = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(signed))),
                            scale,
                        );
                    }
                    for (n, a) in acc.iter_mut().enumerate() {
                        let src = x.as_ptr().add(n * cols + b * 32);
                        for j in 0..4 {
                            a[j] = _mm256_fmadd_ps(w[j], _mm256_loadu_ps(src.add(j * 8)), a[j]);
                        }
                    }
                }
                for (n, a) in acc.into_iter().enumerate() {
                    let v = _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]));
                    let mut sum = sum8(v);
                    if full != blocks {
                        let scale = half(scales[first + full]);
                        for j in full * 32..cols {
                            sum =
                                (q4(values, first + full, j) * scale).mul_add(x[n * cols + j], sum);
                        }
                    }
                    out[n][r] = sum;
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn narrow_rows<const N: usize, const D: u8>(
        m: Matrix<'_>,
        x: &[f32],
        start: usize,
        out: [&mut [f32]; N],
    ) {
        let c = m.cols;
        // SAFETY: all unaligned loads cover only complete logical blocks. Input
        // and weight extents were checked before the task was partitioned.
        unsafe {
            for r in 0..out[0].len() {
                let row = start + r;
                let mut acc = [[_mm256_setzero_ps(); 4]; N];
                for b in 0..c / 32 {
                    let i = row * c + b * 32;
                    let mut w = [_mm256_setzero_ps(); 4];
                    match (D, m.weights) {
                        (0, Weights::F32(v)) => {
                            for (j, part) in w.iter_mut().enumerate() {
                                *part = _mm256_loadu_ps(v.as_ptr().add(i + j * 8));
                            }
                        }
                        (1, Weights::Bf16(v)) => {
                            for (j, part) in w.iter_mut().enumerate() {
                                let u = _mm_loadu_si128(v.as_ptr().add(i + j * 8).cast());
                                *part = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(
                                    _mm256_cvtepu16_epi32(u),
                                ));
                            }
                        }
                        (2, Weights::Q8(v, _)) => {
                            for (j, part) in w.iter_mut().enumerate() {
                                let u = _mm_loadl_epi64(v.as_ptr().add(i + j * 8).cast());
                                *part = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(u));
                            }
                        }
                        (3, Weights::Q4(v, scales)) => {
                            let bi = row * c.div_ceil(32) + b;
                            let bytes = _mm_loadu_si128(v.as_ptr().add(bi * 16).cast());
                            let scale = _mm256_set1_ps(half(*scales.get_unchecked(bi)));
                            for (j, bits) in
                                [bytes, _mm_srli_epi16::<4>(bytes)].into_iter().enumerate()
                            {
                                let q = _mm_sub_epi8(
                                    _mm_and_si128(bits, _mm_set1_epi8(15)),
                                    _mm_set1_epi8(8),
                                );
                                w[2 * j] = _mm256_mul_ps(
                                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)),
                                    scale,
                                );
                                w[2 * j + 1] = _mm256_mul_ps(
                                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(
                                        q,
                                    ))),
                                    scale,
                                );
                            }
                        }
                        _ => unreachable!(),
                    }
                    for (n, lane) in acc.iter_mut().enumerate() {
                        let src = x.as_ptr().add(n * c + b * 32);
                        for j in 0..4 {
                            lane[j] =
                                _mm256_fmadd_ps(w[j], _mm256_loadu_ps(src.add(j * 8)), lane[j]);
                        }
                    }
                }
                let s = match m.weights {
                    Weights::Q8(_, s) => s[row],
                    _ => 1.0,
                };
                for (n, a) in acc.into_iter().enumerate() {
                    let v = _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]));
                    out[n][r] = tail(m, row, &x[n * c..(n + 1) * c], sum8(v), s);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
    unsafe fn wide_rows<const N: usize, const D: u8>(
        m: Matrix<'_>,
        x: &[f32],
        start: usize,
        out: [&mut [f32]; N],
    ) {
        let c = m.cols;
        // SAFETY: the same full-block and bounds invariants as narrow_rows.
        unsafe {
            for r in 0..out[0].len() {
                let row = start + r;
                let mut acc = [[_mm512_setzero_ps(); 2]; N];
                for b in 0..c / 32 {
                    let i = row * c + b * 32;
                    let mut w = [_mm512_setzero_ps(); 2];
                    match (D, m.weights) {
                        (0, Weights::F32(v)) => {
                            for (j, part) in w.iter_mut().enumerate() {
                                *part = _mm512_loadu_ps(v.as_ptr().add(i + j * 16));
                            }
                        }
                        (1, Weights::Bf16(v)) => {
                            for (j, part) in w.iter_mut().enumerate() {
                                let u = _mm256_loadu_si256(v.as_ptr().add(i + j * 16).cast());
                                *part = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(
                                    _mm512_cvtepu16_epi32(u),
                                ));
                            }
                        }
                        (2, Weights::Q8(v, _)) => {
                            for (j, part) in w.iter_mut().enumerate() {
                                let u = _mm_loadu_si128(v.as_ptr().add(i + j * 16).cast());
                                *part = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(u));
                            }
                        }
                        (3, Weights::Q4(v, scales)) => {
                            let bi = row * c.div_ceil(32) + b;
                            let bytes = _mm_loadu_si128(v.as_ptr().add(bi * 16).cast());
                            let scale = _mm512_set1_ps(half(*scales.get_unchecked(bi)));
                            for (j, bits) in
                                [bytes, _mm_srli_epi16::<4>(bytes)].into_iter().enumerate()
                            {
                                let q = _mm_sub_epi8(
                                    _mm_and_si128(bits, _mm_set1_epi8(15)),
                                    _mm_set1_epi8(8),
                                );
                                w[j] = _mm512_mul_ps(
                                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)),
                                    scale,
                                );
                            }
                        }
                        _ => unreachable!(),
                    }
                    for (n, lane) in acc.iter_mut().enumerate() {
                        let src = x.as_ptr().add(n * c + b * 32);
                        lane[0] = _mm512_fmadd_ps(w[0], _mm512_loadu_ps(src), lane[0]);
                        lane[1] = _mm512_fmadd_ps(w[1], _mm512_loadu_ps(src.add(16)), lane[1]);
                    }
                }
                let s = match m.weights {
                    Weights::Q8(_, s) => s[row],
                    _ => 1.0,
                };
                for (n, a) in acc.into_iter().enumerate() {
                    let v = _mm512_add_ps(a[0], a[1]);
                    out[n][r] = tail(m, row, &x[n * c..(n + 1) * c], _mm512_reduce_add_ps(v), s);
                }
            }
        }
    }
}

/// A short fixed-width reduction tree also vectorizes on baseline CPUs.
#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut acc = [0.0; 8];
    let (aa, ra) = a.as_chunks::<8>();
    let (bb, rb) = b.as_chunks::<8>();
    for (x, y) in aa.iter().zip(bb) {
        for j in 0..8 {
            acc[j] += x[j] * y[j];
        }
    }
    let rest = ra.iter().zip(rb).map(|(x, y)| x * y).sum::<f32>();
    acc.into_iter().sum::<f32>() + rest
}
pub(crate) fn rms(x: &[f32]) -> f32 {
    (dot(x, x) / x.len() as f32 + 1e-5).sqrt()
}
pub(crate) fn norm(x: &mut [f32], gain: &[f32]) {
    let inv = rms(x).recip();
    let (a, b) = x.split_at_mut(gain.len());
    for (v, g) in a.iter_mut().zip(gain) {
        *v = *v * inv * g;
    }
    for v in b {
        *v *= inv;
    }
}
pub(crate) fn l2(x: &mut [f32], eps: f32) {
    let den = dot(x, x).sqrt().max(eps);
    for e in x {
        *e /= den;
    }
}
pub(crate) fn axpy(dst: &mut [f32], src: &[f32], alpha: f32) {
    assert_eq!(dst.len(), src.len());
    for (d, x) in dst.iter_mut().zip(src) {
        *d += x * alpha;
    }
}
#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
pub(crate) fn softmax(x: &mut [f32]) -> f32 {
    let peak = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for v in &mut *x {
        *v = (*v - peak).exp();
        sum += f64::from(*v);
    }
    let inv = sum.recip() as f32;
    for v in x {
        *v *= inv;
    }
    peak
}
pub fn argmax(x: &[f32]) -> usize {
    crate::reductions::argmax(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tiled_q4_partial_workers_and_input_only_bos() {
        let (rows, cols) = (81, 96);
        let mut bytes: Vec<u8> = (0..rows * cols / 2)
            .map(|i| (i * 17 + i / 13) as u8)
            .collect();
        let mut scales: Vec<u16> = (0..rows * cols / 32)
            .map(|i| 0x1300 + (i % 501) as u16 + ((i % 2) as u16) * 32768)
            .collect();
        let mut before = vec![0.; rows * cols];
        let plain = Matrix::new(rows, cols, Weights::Q4(&bytes, &scales));
        for (i, dst) in before.chunks_exact_mut(cols).enumerate() {
            plain.read(i, dst);
        }
        crate::format::pack16(&mut bytes, &mut scales, cols / 32);
        let packed = Matrix::new(rows, cols, Weights::Q4(&bytes, &scales)).tiled();
        let mut after = vec![0.; cols];
        for (i, src) in before.chunks_exact(cols).enumerate() {
            packed.read(i, &mut after);
            assert_eq!(src, after);
        }
        let Ok(mut exec) = Executor::new(5, "avx512") else {
            return;
        };
        let m = packed.subset(3, 76);
        let x: Vec<f32> = (0..32 * cols).map(|i| (i as f32 * 0.073).cos()).collect();
        let mut out = vec![0.; 32 * m.rows()];
        m.mul(&mut exec, &x, &mut out);
        let mut single = vec![0.; m.rows()];
        for (input, outputs) in x.chunks_exact(cols).zip(out.chunks_exact(m.rows())) {
            m.mul(&mut exec, input, &mut single);
            assert_eq!(single, outputs);
            for (j, &y) in outputs.iter().enumerate() {
                assert!((y - m.scalar(3 + j, input)).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn fp16_and_nibble_order() {
        assert_eq!(half(0x0001), 2f32.powi(-24));
        assert_eq!(half(0x3c00), 1.0);
        assert_eq!(half(0xb800), -0.5);
        assert_eq!(half(0x7bff), 65504.0);
        assert_eq!(q4(&[0x0f; 16], 0, 0), 7.);
        assert_eq!(q4(&[0x0f; 16], 0, 16), -8.);
    }
    #[test]
    fn kernels_match_scalar_including_partial_expert_rows() {
        for request in ["scalar", "avx2", "avx512"] {
            let Ok(mut exec) = Executor::new(3, request) else {
                continue;
            };
            for cols in [7usize, 16, 31, 32, 33, 63, 512, 576, 864, 1054] {
                let rows = 77;
                let blocks = rows * cols.div_ceil(32usize);
                let weights: Vec<f32> = (0..rows * cols)
                    .map(|i| (i as f32 * 0.371).sin() * 0.03)
                    .collect();
                let bf: Vec<_> = weights.iter().map(|w| (w.to_bits() >> 16) as u16).collect();
                let q8: Vec<_> = weights.iter().map(|w| (*w * 4000.) as i8).collect();
                let scales8: Vec<_> = (0..rows).map(|i| (i + 1) as f32 * 0.000004).collect();
                let q4: Vec<_> = (0..blocks * 16).map(|i| (i * 191) as u8).collect();
                let scales4: Vec<_> = (0..blocks)
                    .map(|i| 0x1900 + (i % 512) as u16 + ((i % 2) as u16) * 32768)
                    .collect();
                let x: Vec<_> = (0..15 * cols).map(|i| (i as f32 * 0.087).cos()).collect();
                for data in [
                    Weights::F32(&weights),
                    Weights::Bf16(&bf),
                    Weights::Q8(&q8, &scales8),
                    Weights::Q4(&q4, &scales4),
                ] {
                    let m = Matrix::new(rows, cols, data).subset(3, rows - 5);
                    let mut y = vec![0.; 15 * m.rows];
                    m.mul(&mut exec, &x, &mut y);
                    let mut single = vec![0.; m.rows];
                    for (input, outputs) in x.chunks_exact(cols).zip(y.chunks_exact(m.rows)) {
                        m.mul(&mut exec, input, &mut single);
                        assert_eq!(single, outputs);
                        for (i, &out) in outputs.iter().enumerate() {
                            let err = (out - m.scalar(i + 3, input)).abs();
                            assert!(err < 1e-5, "{request} cols={cols} row={i} error={err}");
                        }
                    }
                }
            }
        }
    }
}
