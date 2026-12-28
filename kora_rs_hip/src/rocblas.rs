//! Native rocBLAS FFI wrapper (GEMM Ex, Strided Batched GEMM Ex, and solution-index tuning).

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::fmt::Write;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::dynlib::DynLib;
use crate::hip::{HipRuntime, HipStream, HipStreamHandle};

pub type RocblasStatus = c_int;
pub type RocblasHandleRaw = *mut c_void;

pub const ROCBLAS_STATUS_SUCCESS: RocblasStatus = 0;

// Frozen rocBLAS C ABI enums (verified across ROCm 5.x - 7.2.1).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RocblasOperation {
    None = 111,
    Transpose = 112,
    ConjugateTranspose = 113,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RocblasDatatype {
    F16 = 150,
    F32 = 151,
    F64 = 152,
    Bf16 = 168,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RocblasPointerMode {
    Host = 0,
    Device = 1,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RocblasGemmAlgo {
    Standard = 0,
    SolutionIndex = 1,
}

pub const ROCBLAS_GEMM_FLAGS_NONE: u32 = 0;

type FnRocblasInitialize = unsafe extern "C" fn();
type FnRocblasCreateHandle = unsafe extern "C" fn(*mut RocblasHandleRaw) -> RocblasStatus;
type FnRocblasDestroyHandle = unsafe extern "C" fn(RocblasHandleRaw) -> RocblasStatus;
type FnRocblasSetStream = unsafe extern "C" fn(RocblasHandleRaw, HipStreamHandle) -> RocblasStatus;
type FnRocblasSetPointerMode = unsafe extern "C" fn(RocblasHandleRaw, c_int) -> RocblasStatus;
type FnRocblasStatusToString = unsafe extern "C" fn(RocblasStatus) -> *const c_char;
type FnRocblasGemmEx = unsafe extern "C" fn(
    RocblasHandleRaw,
    c_int,         // trans_a
    c_int,         // trans_b
    c_int,         // m
    c_int,         // n
    c_int,         // k
    *const c_void, // alpha
    *const c_void, // a
    c_int,         // a_type
    c_int,         // lda
    *const c_void, // b
    c_int,         // b_type
    c_int,         // ldb
    *const c_void, // beta
    *const c_void, // c
    c_int,         // c_type
    c_int,         // ldc
    *mut c_void,   // d
    c_int,         // d_type
    c_int,         // ldd
    c_int,         // compute_type
    c_int,         // algo
    i32,           // solution_index
    u32,           // flags
) -> RocblasStatus;
type FnRocblasGemmStridedBatchedEx = unsafe extern "C" fn(
    RocblasHandleRaw,
    c_int,         // trans_a
    c_int,         // trans_b
    c_int,         // m
    c_int,         // n
    c_int,         // k
    *const c_void, // alpha
    *const c_void, // a
    c_int,         // a_type
    c_int,         // lda
    i64,           // stride_a
    *const c_void, // b
    c_int,         // b_type
    c_int,         // ldb
    i64,           // stride_b
    *const c_void, // beta
    *const c_void, // c
    c_int,         // c_type
    c_int,         // ldc
    i64,           // stride_c
    *mut c_void,   // d
    c_int,         // d_type
    c_int,         // ldd
    i64,           // stride_d
    c_int,         // batch_count
    c_int,         // compute_type
    c_int,         // algo
    i32,           // solution_index
    u32,           // flags
) -> RocblasStatus;

type FnRocblasGemmExGetSolutions = unsafe extern "C" fn(
    RocblasHandleRaw,
    c_int,         // trans_a
    c_int,         // trans_b
    c_int,         // m
    c_int,         // n
    c_int,         // k
    *const c_void, // alpha
    *const c_void, // a
    c_int,         // a_type
    c_int,         // lda
    *const c_void, // b
    c_int,         // b_type
    c_int,         // ldb
    *const c_void, // beta
    *const c_void, // c
    c_int,         // c_type
    c_int,         // ldc
    *mut c_void,   // d
    c_int,         // d_type
    c_int,         // ldd
    c_int,         // compute_type
    c_int,         // algo
    u32,           // flags
    *mut c_int,    // list_array
    *mut c_int,    // list_size
) -> RocblasStatus;
type FnRocblasGemmStridedBatchedExGetSolutions = unsafe extern "C" fn(
    RocblasHandleRaw,
    c_int,         // trans_a
    c_int,         // trans_b
    c_int,         // m
    c_int,         // n
    c_int,         // k
    *const c_void, // alpha
    *const c_void, // a
    c_int,         // a_type
    c_int,         // lda
    i64,           // stride_a
    *const c_void, // b
    c_int,         // b_type
    c_int,         // ldb
    i64,           // stride_b
    *const c_void, // beta
    *const c_void, // c
    c_int,         // c_type
    c_int,         // ldc
    i64,           // stride_c
    *mut c_void,   // d
    c_int,         // d_type
    c_int,         // ldd
    i64,           // stride_d
    c_int,         // batch_count
    c_int,         // compute_type
    c_int,         // algo
    u32,           // flags
    *mut c_int,    // list_array
    *mut c_int,    // list_size
) -> RocblasStatus;

pub struct RocblasRuntime {
    solutions: Option<FnRocblasGemmExGetSolutions>,
    batched_solutions: Option<FnRocblasGemmStridedBatchedExGetSolutions>,
    _lib: DynLib,
    initialize: FnRocblasInitialize,
    create_handle: FnRocblasCreateHandle,
    destroy_handle: FnRocblasDestroyHandle,
    set_stream: FnRocblasSetStream,
    set_pointer_mode: FnRocblasSetPointerMode,
    status_to_string: FnRocblasStatusToString,
    gemm_ex: FnRocblasGemmEx,
    gemm_strided_batched_ex: FnRocblasGemmStridedBatchedEx,
}

impl RocblasRuntime {
    pub fn load(path: &Path) -> Result<Arc<Self>, String> {
        let lib = DynLib::open(path)?;
        let rt = unsafe {
            Self {
                initialize: lib.get_fn("rocblas_initialize")?,
                create_handle: lib.get_fn("rocblas_create_handle")?,
                destroy_handle: lib.get_fn("rocblas_destroy_handle")?,
                set_stream: lib.get_fn("rocblas_set_stream")?,
                set_pointer_mode: lib.get_fn("rocblas_set_pointer_mode")?,
                status_to_string: lib.get_fn("rocblas_status_to_string")?,
                gemm_ex: lib.get_fn("rocblas_gemm_ex")?,
                gemm_strided_batched_ex: lib.get_fn("rocblas_gemm_strided_batched_ex")?,
                solutions: lib.get_fn("rocblas_gemm_ex_get_solutions").ok(),
                batched_solutions: lib
                    .get_fn("rocblas_gemm_strided_batched_ex_get_solutions")
                    .ok(),
                _lib: lib,
            }
        };
        unsafe { (rt.initialize)() };
        Ok(Arc::new(rt))
    }

    pub fn check(&self, status: RocblasStatus, op: &str) -> Result<(), String> {
        if status == ROCBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            let msg = unsafe {
                let p = (self.status_to_string)(status);
                if p.is_null() {
                    "unknown rocBLAS status".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            Err(format!("rocBLAS {op} failed ({status}): {msg}"))
        }
    }

    pub fn create_handle(self: &Arc<Self>) -> Result<RocblasHandle, String> {
        let mut raw: RocblasHandleRaw = std::ptr::null_mut();
        self.check(
            unsafe { (self.create_handle)(&mut raw) },
            "rocblas_create_handle",
        )?;
        let handle = RocblasHandle {
            rt: Arc::clone(self),
            raw,
            tuned: Mutex::new(read_cache()),
        };
        handle.set_pointer_mode(RocblasPointerMode::Host)?;
        Ok(handle)
    }
}

const CACHE_PATH: &str = ".hip_cache/rocblas_tuned_v2.tsv";
const MAX_SOLUTIONS: usize = 256;

fn tuning_candidates(ids: &[i32], count: i32) -> Vec<i32> {
    // hipBLASLt solutions have signed negative IDs and can be near the
    // end of the list. Include Standard even on a failed or empty query.
    let mut candidates = ids[..(count.max(0) as usize).min(ids.len())].to_vec();
    candidates.push(0);
    candidates.sort_unstable();
    candidates.dedup();
    candidates
}

// m/n and types follow the public row-major API. rocBLAS sees B before A.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct GemmKey {
    batched: bool,
    batch_count: i32,
    op_left: i32,
    op_right: i32,
    m: i32,
    n: i32,
    k: i32,
    a_type: i32,
    b_type: i32,
    c_type: i32,
}

impl GemmKey {
    #[allow(clippy::too_many_arguments)]
    fn new(
        batch: Option<i32>,
        m: i32,
        n: i32,
        k: i32,
        trans_a: bool,
        trans_b: bool,
        a_type: RocblasDatatype,
        b_type: RocblasDatatype,
        c_type: RocblasDatatype,
    ) -> Self {
        let op = |t| {
            if t {
                RocblasOperation::Transpose as i32
            } else {
                RocblasOperation::None as i32
            }
        };
        Self {
            batched: batch.is_some(),
            batch_count: batch.unwrap_or(1),
            op_left: op(trans_b),
            op_right: op(trans_a),
            m,
            n,
            k,
            a_type: a_type as i32,
            b_type: b_type as i32,
            c_type: c_type as i32,
        }
    }

    fn parse(line: &str) -> Option<(Self, i32)> {
        let mut cols = line.split('\t');
        let mut next = || cols.next()?.parse::<i32>().ok();
        let key = Self {
            batched: match next()? {
                0 => false,
                1 => true,
                _ => return None,
            },
            batch_count: next()?,
            op_left: next()?,
            op_right: next()?,
            m: next()?,
            n: next()?,
            k: next()?,
            a_type: next()?,
            b_type: next()?,
            c_type: next()?,
        };
        let index = next()?;
        (cols.next().is_none() && key.batch_count > 0 && key.m > 0 && key.n > 0 && key.k > 0)
            .then_some((key, index))
    }

    fn line(self, index: i32) -> String {
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{index}",
            self.batched as i32,
            self.batch_count,
            self.op_left,
            self.op_right,
            self.m,
            self.n,
            self.k,
            self.a_type,
            self.b_type,
            self.c_type
        )
    }
}

fn read_cache() -> HashMap<GemmKey, i32> {
    fs::read_to_string(CACHE_PATH)
        .unwrap_or_default()
        .lines()
        .filter_map(GemmKey::parse)
        .collect()
}

// The cache is optional even in a read-only working directory. Publish only
// complete snapshots and preserve entries written by other handles.
fn persist(key: GemmKey, index: i32) -> std::io::Result<()> {
    static WRITER: Mutex<()> = Mutex::new(());
    let _guard = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    let path = Path::new(CACHE_PATH);
    fs::create_dir_all(path.parent().unwrap())?;
    let mut map = read_cache();
    map.insert(key, index);
    let mut rows: Vec<_> = map.into_iter().collect();
    rows.sort_unstable();
    let mut text = String::new();
    for (key, id) in rows {
        writeln!(text, "{}", key.line(id)).unwrap();
    }
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let result = fs::write(&tmp, text).and_then(|_| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

struct Gemm {
    key: GemmKey,
    alpha: f32,
    beta: f32,
    a: *const c_void,
    b: *const c_void,
    c: *const c_void,
    d: *mut c_void,
    d_type: i32,
    strides: [i64; 4],
}

impl Gemm {
    #[allow(clippy::too_many_arguments)]
    fn new(
        m: i32,
        n: i32,
        k: i32,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        a: *const c_void,
        a_type: RocblasDatatype,
        b: *const c_void,
        b_type: RocblasDatatype,
        beta: f32,
        c: *const c_void,
        c_type: RocblasDatatype,
        d: *mut c_void,
        d_type: RocblasDatatype,
        batch: Option<(i32, [i64; 4])>,
    ) -> Self {
        let key = GemmKey::new(
            batch.map(|(count, _)| count),
            m,
            n,
            k,
            trans_a,
            trans_b,
            a_type,
            b_type,
            c_type,
        );
        let strides = batch.map_or([0; 4], |(_, strides)| strides);
        Self {
            key,
            alpha,
            beta,
            a,
            b,
            c,
            d,
            d_type: d_type as i32,
            strides,
        }
    }

    // Only packed matrices with identical C/D formats are represented in the key.
    fn cacheable(&self) -> bool {
        let p = self.key;
        let (m, n, k) = (i64::from(p.m), i64::from(p.n), i64::from(p.k));
        self.d_type == p.c_type && (!p.batched || self.strides == [m * k, k * n, m * n, m * n])
    }

    // Discovery and execution share the identical column-major ABI prefix.
    unsafe fn call(
        &self,
        handle: &RocblasHandle,
        index: i32,
        query: Option<(&mut [i32], &mut i32)>,
    ) -> RocblasStatus {
        let p = self.key;
        let ld_l = if p.op_left == RocblasOperation::Transpose as i32 {
            p.k
        } else {
            p.n
        };
        let ld_r = if p.op_right == RocblasOperation::Transpose as i32 {
            p.m
        } else {
            p.k
        };
        let alpha = std::ptr::from_ref(&self.alpha).cast();
        let beta = std::ptr::from_ref(&self.beta).cast();
        let algo = if query.is_some() || index != 0 {
            RocblasGemmAlgo::SolutionIndex
        } else {
            RocblasGemmAlgo::Standard
        } as i32;
        let flags = ROCBLAS_GEMM_FLAGS_NONE;
        macro_rules! invoke {
            ($run:expr, $list:expr, $($arg:expr),+) => {
                if let Some((ids, count)) = query {
                    unsafe { ($list.unwrap())($($arg,)+ algo, flags, ids.as_mut_ptr(), count) }
                } else {
                    unsafe { ($run)($($arg,)+ algo, index, flags) }
                }
            };
        }
        let rt = &handle.rt;
        if p.batched {
            let [sa, sb, sc, sd] = self.strides;
            invoke!(
                rt.gemm_strided_batched_ex,
                rt.batched_solutions,
                handle.raw,
                p.op_left,
                p.op_right,
                p.n,
                p.m,
                p.k,
                alpha,
                self.b,
                p.b_type,
                ld_l,
                sb,
                self.a,
                p.a_type,
                ld_r,
                sa,
                beta,
                self.c,
                p.c_type,
                p.n,
                sc,
                self.d,
                self.d_type,
                p.n,
                sd,
                p.batch_count,
                RocblasDatatype::F32 as i32
            )
        } else {
            invoke!(
                rt.gemm_ex,
                rt.solutions,
                handle.raw,
                p.op_left,
                p.op_right,
                p.n,
                p.m,
                p.k,
                alpha,
                self.b,
                p.b_type,
                ld_l,
                self.a,
                p.a_type,
                ld_r,
                beta,
                self.c,
                p.c_type,
                p.n,
                self.d,
                self.d_type,
                p.n,
                RocblasDatatype::F32 as i32
            )
        }
    }
}

pub struct RocblasHandle {
    rt: Arc<RocblasRuntime>,
    raw: RocblasHandleRaw,
    tuned: Mutex<HashMap<GemmKey, i32>>,
}

unsafe impl Send for RocblasHandle {}
unsafe impl Sync for RocblasHandle {}

impl RocblasHandle {
    pub fn set_stream(&self, stream: &HipStream) -> Result<(), String> {
        self.rt.check(
            unsafe { (self.rt.set_stream)(self.raw, stream.raw()) },
            "rocblas_set_stream",
        )
    }

    pub fn set_pointer_mode(&self, mode: RocblasPointerMode) -> Result<(), String> {
        self.rt.check(
            unsafe { (self.rt.set_pointer_mode)(self.raw, mode as c_int) },
            "rocblas_set_pointer_mode",
        )
    }

    pub(crate) fn needs_bf16_tuning(
        &self,
        batch: Option<i32>,
        m: i32,
        n: i32,
        k: i32,
        ta: bool,
        tb: bool,
    ) -> bool {
        let ty = RocblasDatatype::Bf16;
        let key = GemmKey::new(batch, m, n, k, ta, tb, ty, ty, ty);
        self.has_solutions(key.batched)
            && !self
                .tuned
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(&key)
    }

    fn has_solutions(&self, batched: bool) -> bool {
        if batched {
            self.rt.batched_solutions.is_some()
        } else {
            self.rt.solutions.is_some()
        }
    }

    fn available(&self, g: &Gemm) -> bool {
        g.cacheable() && self.has_solutions(g.key.batched)
    }

    unsafe fn execute(&self, g: Gemm) -> Result<(), String> {
        let index = if self.available(&g) {
            self.tuned
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&g.key)
                .copied()
                .unwrap_or(0)
        } else {
            0
        };
        let mut status = unsafe { g.call(self, index, None) };
        if status != 0 && index != 0 {
            // A different driver or alignment may invalidate a persisted choice.
            self.tuned
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(g.key, 0);
            status = unsafe { g.call(self, 0, None) };
        }
        self.rt.check(
            status,
            if g.key.batched {
                "rocblas_gemm_strided_batched_ex"
            } else {
                "rocblas_gemm_ex"
            },
        )
    }

    unsafe fn tune(
        &self,
        hip: &Arc<HipRuntime>,
        stream: &HipStream,
        g: Gemm,
    ) -> Result<(), String> {
        if !self.available(&g) {
            return Ok(());
        }
        let mut map = self.tuned.lock().unwrap_or_else(|e| e.into_inner());
        if map.contains_key(&g.key) {
            return Ok(());
        }
        self.set_stream(stream)?;
        self.set_pointer_mode(RocblasPointerMode::Host)?;
        let mut ids = [0; MAX_SOLUTIONS];
        let mut count = ids.len() as i32;
        let status = unsafe { g.call(self, 0, Some((&mut ids, &mut count))) };
        if status != 0 {
            count = 0;
        }
        let start = hip.create_event()?;
        let stop = hip.create_event()?;
        let mut best = None;
        for index in tuning_candidates(&ids, count) {
            let launch = || unsafe { g.call(self, index, None) == ROCBLAS_STATUS_SUCCESS };
            if !launch() {
                continue;
            }
            start.record(stream)?;
            if !(0..3).all(|_| launch()) {
                continue;
            }
            stop.record(stream)?;
            stop.synchronize()?;
            let elapsed = stop.elapsed_ms_since(&start)?;
            if elapsed.is_finite() && best.is_none_or(|(ms, _)| elapsed < ms) {
                best = Some((elapsed, index));
            }
        }
        stream.synchronize()?;
        let (_, index) =
            best.ok_or_else(|| format!("no working rocBLAS solution for {:?}", g.key))?;
        map.insert(g.key, index);
        let _ = persist(g.key, index);
        Ok(())
    }

    /// Benchmark standard and indexed GEMMs once per packed shape before capture.
    /// The handle is bound to this stream in host pointer mode.
    ///
    /// # Safety
    /// Use valid device buffers and an exclusive handle outside graph capture.
    /// D must be disposable scratch. It is overwritten repeatedly on a cache miss.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tune_gemm_row_major_ex(
        &self,
        hip: &Arc<HipRuntime>,
        stream: &HipStream,
        m: i32,
        n: i32,
        k: i32,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        a: *const c_void,
        a_type: RocblasDatatype,
        b: *const c_void,
        b_type: RocblasDatatype,
        beta: f32,
        c: *const c_void,
        c_type: RocblasDatatype,
        d: *mut c_void,
        d_type: RocblasDatatype,
    ) -> Result<(), String> {
        unsafe {
            self.tune(
                hip,
                stream,
                Gemm::new(
                    m, n, k, trans_a, trans_b, alpha, a, a_type, b, b_type, beta, c, c_type, d,
                    d_type, None,
                ),
            )
        }
    }

    /// Benchmark standard and indexed strided batched GEMMs once per packed shape before capture.
    /// The handle is bound to this stream in host pointer mode.
    ///
    /// # Safety
    /// Use valid device buffers and an exclusive handle outside graph capture.
    /// D must be disposable scratch. It is overwritten repeatedly on a cache miss.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tune_gemm_strided_batched_row_major_ex(
        &self,
        hip: &Arc<HipRuntime>,
        stream: &HipStream,
        batch_count: i32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        a: *const c_void,
        a_type: RocblasDatatype,
        stride_a: i64,
        b: *const c_void,
        b_type: RocblasDatatype,
        stride_b: i64,
        beta: f32,
        c: *const c_void,
        c_type: RocblasDatatype,
        stride_c: i64,
        d: *mut c_void,
        d_type: RocblasDatatype,
        stride_d: i64,
    ) -> Result<(), String> {
        unsafe {
            self.tune(
                hip,
                stream,
                Gemm::new(
                    m,
                    n,
                    k,
                    trans_a,
                    trans_b,
                    alpha,
                    a,
                    a_type,
                    b,
                    b_type,
                    beta,
                    c,
                    c_type,
                    d,
                    d_type,
                    Some((batch_count, [stride_a, stride_b, stride_c, stride_d])),
                ),
            )
        }
    }

    /// Row-major GEMM with explicit A/B/C/D datatypes and FP32 accumulation:
    /// `D[M, N] = alpha * op(A) @ op(B) + beta * C[M, N]`.
    ///
    /// Supports homogeneous (`F32`, `BF16`, `F16`) as well as mixed (`A=BF16, B=BF16, C/D=F32`)
    /// so backward `dW += dY^T @ X` accumulates directly into FP32 gradient buffers.
    ///
    /// # Safety
    /// All device pointers must be valid for the requested shapes and dtypes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_row_major_ex(
        &self,
        m: i32,
        n: i32,
        k: i32,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        a: *const c_void,
        a_type: RocblasDatatype,
        b: *const c_void,
        b_type: RocblasDatatype,
        beta: f32,
        c: *const c_void,
        c_type: RocblasDatatype,
        d: *mut c_void,
        d_type: RocblasDatatype,
    ) -> Result<(), String> {
        unsafe {
            self.execute(Gemm::new(
                m, n, k, trans_a, trans_b, alpha, a, a_type, b, b_type, beta, c, c_type, d, d_type,
                None,
            ))
        }
    }

    /// Row-major GEMM: `D[M, N] = alpha * op(A) @ op(B) + beta * C[M, N]`.
    ///
    /// # Safety
    /// All device pointers must be valid for the requested shapes and dtypes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_row_major(
        &self,
        m: i32,
        n: i32,
        k: i32,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        a: *const c_void,
        b: *const c_void,
        beta: f32,
        c: *const c_void,
        d: *mut c_void,
        dtype: RocblasDatatype,
    ) -> Result<(), String> {
        unsafe {
            self.gemm_row_major_ex(
                m, n, k, trans_a, trans_b, alpha, a, dtype, b, dtype, beta, c, dtype, d, dtype,
            )
        }
    }

    /// Row-major strided batched GEMM with explicit A/B/C/D datatypes and FP32 accumulation.
    ///
    /// # Safety
    /// All device pointers and batch strides must be valid for `batch_count` matrices.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_strided_batched_row_major_ex(
        &self,
        batch_count: i32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        a: *const c_void,
        a_type: RocblasDatatype,
        stride_a: i64,
        b: *const c_void,
        b_type: RocblasDatatype,
        stride_b: i64,
        beta: f32,
        c: *const c_void,
        c_type: RocblasDatatype,
        stride_c: i64,
        d: *mut c_void,
        d_type: RocblasDatatype,
        stride_d: i64,
    ) -> Result<(), String> {
        unsafe {
            self.execute(Gemm::new(
                m,
                n,
                k,
                trans_a,
                trans_b,
                alpha,
                a,
                a_type,
                b,
                b_type,
                beta,
                c,
                c_type,
                d,
                d_type,
                Some((batch_count, [stride_a, stride_b, stride_c, stride_d])),
            ))
        }
    }

    /// Row-major strided batched GEMM with FP32 accumulation.
    ///
    /// # Safety
    /// All device pointers and batch strides must be valid for `batch_count` matrices.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_strided_batched_row_major(
        &self,
        batch_count: i32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        a: *const c_void,
        stride_a: i64,
        b: *const c_void,
        stride_b: i64,
        beta: f32,
        c: *const c_void,
        stride_c: i64,
        d: *mut c_void,
        stride_d: i64,
        dtype: RocblasDatatype,
    ) -> Result<(), String> {
        unsafe {
            self.gemm_strided_batched_row_major_ex(
                batch_count,
                m,
                n,
                k,
                trans_a,
                trans_b,
                alpha,
                a,
                dtype,
                stride_a,
                b,
                dtype,
                stride_b,
                beta,
                c,
                dtype,
                stride_c,
                d,
                dtype,
                stride_d,
            )
        }
    }
}

impl Drop for RocblasHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.rt.destroy_handle)(self.raw);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_hipblaslt_solutions_are_timed_first() {
        let mut ids = [42; MAX_SOLUTIONS];
        ids[159] = -1140852398;
        ids[255] = i32::MIN;
        assert_eq!(tuning_candidates(&ids, 160), [-1140852398, 0, 42]);
        assert_eq!(tuning_candidates(&ids, 300), [i32::MIN, -1140852398, 0, 42]);
        assert_eq!(tuning_candidates(&ids, -1), [0]);
        assert_eq!(tuning_candidates(&[0, 0], 2), [0]);
    }

    #[test]
    fn signed_solutions_roundtrip_and_keys_separate_shapes() {
        let bf = RocblasDatatype::Bf16;
        let key = GemmKey::new(None, 8192, 2048, 512, false, true, bf, bf, bf);
        assert_eq!((key.op_left, key.op_right), (112, 111));
        for id in [-123456, 0, 42] {
            assert_eq!(GemmKey::parse(&key.line(id)), Some((key, id)));
        }
        let mut map = HashMap::new();
        for (batch, ta, tb, output) in [
            (None, false, true, bf),
            (None, true, false, bf),
            (None, false, true, RocblasDatatype::F32),
            (Some(1), false, true, bf),
            (Some(2), false, true, bf),
        ] {
            let k = GemmKey::new(batch, 8192, 2048, 512, ta, tb, bf, bf, output);
            assert!(map.insert(k, -1).is_none());
        }
        assert!(GemmKey::parse("1\t1\t112").is_none());
        assert!(GemmKey::parse(&(key.line(-1) + "\t1")).is_none());
        assert!(GemmKey::parse(&key.line(-1).replace("8192", "-1")).is_none());
    }

    #[test]
    fn indexed_dispatch_is_limited_to_represented_layouts() {
        let bf = RocblasDatatype::Bf16;
        let p = std::ptr::null_mut();
        let mut g = Gemm::new(
            4,
            8,
            16,
            true,
            false,
            1.,
            p,
            bf,
            p,
            bf,
            0.,
            p,
            bf,
            p,
            bf,
            Some((3, [64, 128, 32, 32])),
        );
        assert!(g.cacheable());
        g.strides[1] = 0;
        assert!(!g.cacheable());
        g.strides[1] = 128;
        g.d_type = RocblasDatatype::F32 as i32;
        assert!(!g.cacheable());
    }
}
