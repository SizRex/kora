//! Native in-process HIPRTC and NVRTC compilers for HSACO and PTX.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;

use crate::dynlib::{DynLib, GpuBackend};

pub type HiprtcResult = c_int;
pub type HiprtcProgram = *mut c_void;

pub const HIPRTC_SUCCESS: HiprtcResult = 0;

type FnHiprtcVersion = unsafe extern "C" fn(*mut c_int, *mut c_int) -> HiprtcResult;
type FnHiprtcGetErrorString = unsafe extern "C" fn(HiprtcResult) -> *const c_char;
type FnHiprtcCreateProgram = unsafe extern "C" fn(
    *mut HiprtcProgram,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> HiprtcResult;
type FnHiprtcDestroyProgram = unsafe extern "C" fn(*mut HiprtcProgram) -> HiprtcResult;
type FnHiprtcCompileProgram =
    unsafe extern "C" fn(HiprtcProgram, c_int, *const *const c_char) -> HiprtcResult;
type FnHiprtcGetProgramLogSize = unsafe extern "C" fn(HiprtcProgram, *mut usize) -> HiprtcResult;
type FnHiprtcGetProgramLog = unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> HiprtcResult;
type FnHiprtcGetCodeSize = unsafe extern "C" fn(HiprtcProgram, *mut usize) -> HiprtcResult;
type FnHiprtcGetCode = unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> HiprtcResult;

const CUDA_PREAMBLE: &str = r#"
#define __shfl_xor(v, mask, width) __shfl_xor_sync(0xffffffffu, (v), (mask), (width))
#define __shfl_down(v, delta, width) __shfl_down_sync(0xffffffffu, (v), (delta), (width))
#define __shfl_up(v, delta, width) __shfl_up_sync(0xffffffffu, (v), (delta), (width))
#define __shfl(v, lane, width) __shfl_sync(0xffffffffu, (v), (lane), (width))
#define __ballot(pred) __ballot_sync(0xffffffffu, (pred))
#define __any(pred) __any_sync(0xffffffffu, (pred))
#define __all(pred) __all_sync(0xffffffffu, (pred))
#define __builtin_amdgcn_exp2f(x) exp2f(x)
#define __builtin_amdgcn_readfirstlane(x) __shfl_sync(0xffffffffu, (x), 0)
#define __builtin_amdgcn_sched_barrier(x) ((void)0)
#line 1
"#;

fn cuda_source(source: &str) -> String {
    format!("{CUDA_PREAMBLE}{source}")
}

fn cuda_arch(target: &str) -> Option<i32> {
    if let Some(num) = target
        .strip_prefix("sm_")
        .or_else(|| target.strip_prefix("compute_"))
    {
        return num.parse::<i32>().ok().filter(|&v| v > 0);
    }
    // Older callers format the CUDA major and minor as gfx{major}{minor:02x}.
    let gfx = target.strip_prefix("gfx")?;
    let (major, minor) = gfx.split_at_checked(gfx.len().checked_sub(2)?)?;
    let major = major.parse::<i32>().ok()?;
    let minor = i32::from_str_radix(minor, 16).ok()?;
    if major <= 0 || !(0..=9).contains(&minor) {
        return None;
    }
    major.checked_mul(10)?.checked_add(minor)
}

fn nvrtc_options(options: &[&str], max_arch: Option<i32>) -> Result<Vec<String>, String> {
    let mut args = Vec::with_capacity(options.len() + 1);
    for &opt in options {
        match opt {
            "-O1" | "-O2" | "-O3" | "-DKORA_CUDA=1" => continue,
            "-std=c++17" => args.push("--std=c++17".into()),
            "-ffast-math" => args.push("--use_fast_math".into()),
            _ => {
                if let Some(target) = opt.strip_prefix("--offload-arch=") {
                    let arch = cuda_arch(target)
                        .ok_or_else(|| format!("invalid CUDA architecture: {target}"))?;
                    let arch = max_arch.map_or(arch, |max| arch.min(max));
                    args.push(format!("--gpu-architecture=compute_{arch}"));
                } else {
                    args.push(opt.to_owned());
                }
            }
        }
    }
    args.push("-DKORA_CUDA=1".into());
    Ok(args)
}

type FnNvrtcArchs = unsafe extern "C" fn(*mut c_int) -> HiprtcResult;

unsafe fn nvrtc_max_arch(lib: &DynLib) -> Option<i32> {
    unsafe {
        let count = lib
            .get_fn::<FnNvrtcArchs>("nvrtcGetNumSupportedArchs")
            .ok()?;
        let get = lib.get_fn::<FnNvrtcArchs>("nvrtcGetSupportedArchs").ok()?;
        let mut n = 0;
        if count(&mut n) != 0 || n <= 0 {
            return None;
        }
        let mut archs = vec![0; n as usize];
        if get(archs.as_mut_ptr()) != 0 {
            return None;
        }
        archs.into_iter().max().filter(|&arch| arch > 0)
    }
}

pub struct HiprtcCompiler {
    backend: GpuBackend,
    max_arch: Option<i32>,
    _lib: DynLib,
    version: FnHiprtcVersion,
    get_error_string: FnHiprtcGetErrorString,
    create_program: FnHiprtcCreateProgram,
    destroy_program: FnHiprtcDestroyProgram,
    compile_program: FnHiprtcCompileProgram,
    get_log_size: FnHiprtcGetProgramLogSize,
    get_log: FnHiprtcGetProgramLog,
    get_code_size: FnHiprtcGetCodeSize,
    get_code: FnHiprtcGetCode,
}

impl HiprtcCompiler {
    pub fn load(path: &Path) -> Result<Self, String> {
        Self::load_for_backend(path, GpuBackend::from_filename(path, "nvrtc"))
    }

    pub fn backend(&self) -> GpuBackend {
        self.backend
    }

    pub fn load_for_backend(path: &Path, backend: GpuBackend) -> Result<Self, String> {
        let lib = DynLib::open(path)?;
        let cuda = backend == GpuBackend::Cuda;
        let symbol = |hip, nv| if cuda { nv } else { hip };
        unsafe {
            Ok(Self {
                backend,
                max_arch: if cuda { nvrtc_max_arch(&lib) } else { None },
                version: lib.get_fn(symbol("hiprtcVersion", "nvrtcVersion"))?,
                get_error_string: lib
                    .get_fn(symbol("hiprtcGetErrorString", "nvrtcGetErrorString"))?,
                create_program: lib.get_fn(symbol("hiprtcCreateProgram", "nvrtcCreateProgram"))?,
                destroy_program: lib
                    .get_fn(symbol("hiprtcDestroyProgram", "nvrtcDestroyProgram"))?,
                compile_program: lib
                    .get_fn(symbol("hiprtcCompileProgram", "nvrtcCompileProgram"))?,
                get_log_size: lib
                    .get_fn(symbol("hiprtcGetProgramLogSize", "nvrtcGetProgramLogSize"))?,
                get_log: lib.get_fn(symbol("hiprtcGetProgramLog", "nvrtcGetProgramLog"))?,
                get_code_size: lib.get_fn(symbol("hiprtcGetCodeSize", "nvrtcGetPTXSize"))?,
                get_code: lib.get_fn(symbol("hiprtcGetCode", "nvrtcGetPTX"))?,
                _lib: lib,
            })
        }
    }

    fn label(&self) -> &'static str {
        match self.backend {
            GpuBackend::Hip => "HIPRTC",
            GpuBackend::Cuda => "NVRTC",
        }
    }

    fn check(&self, res: HiprtcResult, op: &str) -> Result<(), String> {
        if res == HIPRTC_SUCCESS {
            Ok(())
        } else {
            let msg = unsafe {
                let p = (self.get_error_string)(res);
                if p.is_null() {
                    format!("unknown {} error", self.label())
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            let op = if self.backend == GpuBackend::Cuda {
                op.replace("hiprtc", "nvrtc").replace("GetCode", "GetPTX")
            } else {
                op.to_owned()
            };
            Err(format!("{} {op} failed ({res}): {msg}", self.label()))
        }
    }

    pub fn version(&self) -> Result<(i32, i32), String> {
        let mut major = 0;
        let mut minor = 0;
        self.check(
            unsafe { (self.version)(&mut major, &mut minor) },
            "hiprtcVersion",
        )?;
        Ok((major, minor))
    }

    /// Compile source to HSACO or NUL-terminated PTX.
    pub fn compile(&self, name: &str, source: &str, options: &[&str]) -> Result<Vec<u8>, String> {
        self.prepare(None, name, source, options)
    }

    fn prepare(
        &self,
        cache: Option<&Path>,
        name: &str,
        source: &str,
        options: &[&str],
    ) -> Result<Vec<u8>, String> {
        let cuda_src;
        let cuda_args;
        let refs;
        let (source, options) = match self.backend {
            GpuBackend::Hip => (source, options),
            GpuBackend::Cuda => {
                cuda_src = cuda_source(source);
                cuda_args = nvrtc_options(options, self.max_arch)?;
                refs = cuda_args.iter().map(String::as_str).collect::<Vec<_>>();
                (cuda_src.as_str(), refs.as_slice())
            }
        };
        match cache {
            Some(dir) => self.cached_image(dir, name, source, options),
            None => self.compile_image(name, source, options),
        }
    }

    fn compile_image(&self, name: &str, source: &str, options: &[&str]) -> Result<Vec<u8>, String> {
        let c_name = CString::new(name).map_err(|e| format!("invalid program name: {e}"))?;
        let c_src = CString::new(source).map_err(|e| format!("source contains NUL byte: {e}"))?;
        let c_opts: Vec<CString> = options
            .iter()
            .map(|o| CString::new(*o).map_err(|e| format!("invalid option {o}: {e}")))
            .collect::<Result<_, _>>()?;
        let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();

        let mut prog: HiprtcProgram = std::ptr::null_mut();
        self.check(
            unsafe {
                (self.create_program)(
                    &mut prog,
                    c_src.as_ptr(),
                    c_name.as_ptr(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                )
            },
            "hiprtcCreateProgram",
        )?;

        let compile_res = unsafe {
            (self.compile_program)(
                prog,
                opt_ptrs.len() as c_int,
                if opt_ptrs.is_empty() {
                    std::ptr::null()
                } else {
                    opt_ptrs.as_ptr()
                },
            )
        };

        if compile_res != HIPRTC_SUCCESS {
            let mut log_sz = 0usize;
            let _ = unsafe { (self.get_log_size)(prog, &mut log_sz) };
            let mut log_buf = vec![0u8; log_sz.max(1)];
            if log_sz > 0 {
                let _ = unsafe { (self.get_log)(prog, log_buf.as_mut_ptr() as *mut c_char) };
            }
            let log_str = String::from_utf8_lossy(&log_buf)
                .trim_end_matches('\0')
                .to_string();
            unsafe {
                let _ = (self.destroy_program)(&mut prog);
            }
            return Err(format!(
                "{} compile failed for {name} (code {compile_res}):\n{log_str}",
                self.label()
            ));
        }

        let mut code_sz = 0usize;
        let res_sz = unsafe { (self.get_code_size)(prog, &mut code_sz) };
        if res_sz != HIPRTC_SUCCESS {
            unsafe {
                let _ = (self.destroy_program)(&mut prog);
            }
            return self.check(res_sz, "hiprtcGetCodeSize").map(|()| Vec::new());
        }

        let mut code = vec![0u8; code_sz];
        let res_code = unsafe { (self.get_code)(prog, code.as_mut_ptr() as *mut c_char) };
        unsafe {
            let _ = (self.destroy_program)(&mut prog);
        }
        self.check(res_code, "hiprtcGetCode")?;
        if self.backend == GpuBackend::Cuda && code.last() != Some(&0) {
            code.push(0);
        }
        Ok(code)
    }

    /// Compile with a deterministic on-disk HSACO or PTX cache under `cache_dir`.
    pub fn compile_cached(
        &self,
        cache_dir: &Path,
        name: &str,
        source: &str,
        options: &[&str],
    ) -> Result<Vec<u8>, String> {
        self.prepare(Some(cache_dir), name, source, options)
    }

    fn cached_image(
        &self,
        cache_dir: &Path,
        name: &str,
        source: &str,
        options: &[&str],
    ) -> Result<Vec<u8>, String> {
        let nvrtc_version = match self.backend {
            GpuBackend::Hip => None,
            GpuBackend::Cuda => Some(self.version()?),
        };
        let (h, extension) = cache_key(name, source, options, nvrtc_version);
        let safe_name: String = name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let path = cache_dir.join(format!("{safe_name}_{h:016x}.{extension}"));
        if let Ok(bytes) = std::fs::read(&path)
            && !bytes.is_empty()
            && (self.backend == GpuBackend::Hip || bytes.last() == Some(&0))
        {
            return Ok(bytes);
        }

        let code = self.compile_image(name, source, options)?;
        if std::fs::create_dir_all(cache_dir).is_ok() {
            let tmp = cache_dir.join(format!("{safe_name}_{h:016x}_{}.tmp", std::process::id()));
            if std::fs::write(&tmp, &code).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
                let _ = std::fs::remove_file(&tmp);
            }
        }
        Ok(code)
    }
}

// None preserves the original HIPRTC key byte for byte. CUDA also tracks the
// compiler version because driver JIT compatibility depends on the PTX ISA.
fn cache_key(
    name: &str,
    source: &str,
    options: &[&str],
    nvrtc_version: Option<(i32, i32)>,
) -> (u64, &'static str) {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let feed = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let extension = match nvrtc_version {
        None => {
            feed(&mut h, b"kora_rs_hip_hsaco_v1\0");
            "hsaco"
        }
        Some((major, minor)) => {
            feed(&mut h, b"kora_rs_hip_ptx_v1\0");
            feed(&mut h, &major.to_le_bytes());
            feed(&mut h, &minor.to_le_bytes());
            "ptx"
        }
    };
    feed(&mut h, name.as_bytes());
    feed(&mut h, b"\0");
    for opt in options {
        feed(&mut h, opt.as_bytes());
        feed(&mut h, b"\0");
    }
    feed(&mut h, source.as_bytes());

    (h, extension)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_hsaco_key_and_separate_ptx_cache() {
        let key = |version| {
            cache_key(
                "core.hip",
                "sample",
                &["--offload-arch=gfx1100", "-O3", "-std=c++17"],
                version,
            )
        };
        assert_eq!(key(None), (0xf65662bf93d8d99a, "hsaco"));
        let ptx = key(Some((12, 8)));
        assert_eq!(ptx.1, "ptx");
        assert_ne!(key(None).0, ptx.0);
        assert_ne!(key(Some((12, 9))).0, ptx.0);
    }

    #[test]
    fn nvrtc_targets_ptx_without_forcing_fast_math() {
        for (target, cap, expected) in [
            ("sm_120", Some(90), 90),
            ("compute_100", None, 100),
            ("sm_89", Some(120), 89),
            ("sm_80", None, 80),
            ("compute_90", Some(90), 90),
            ("gfx1200", None, 120),
            ("gfx809", None, 89),
        ] {
            let args = nvrtc_options(
                &[
                    &format!("--offload-arch={target}"),
                    "-O3",
                    "-O2",
                    "-O1",
                    "-std=c++17",
                    "-DTEST=2",
                ],
                cap,
            )
            .unwrap();
            assert_eq!(
                args,
                [
                    format!("--gpu-architecture=compute_{expected}"),
                    "--std=c++17".into(),
                    "-DTEST=2".into(),
                    "-DKORA_CUDA=1".into()
                ]
            );
        }
        assert!(nvrtc_options(&["--offload-arch=sm_bad"], None).is_err());
    }

    #[test]
    fn only_explicit_fast_math_is_enabled() {
        assert_eq!(nvrtc_options(&[], None).unwrap(), ["-DKORA_CUDA=1"]);
        assert_eq!(
            nvrtc_options(&["-ffast-math", "-DKORA_CUDA=1"], None).unwrap(),
            ["--use_fast_math", "-DKORA_CUDA=1"]
        );
    }

    #[test]
    fn cuda_preamble_precedes_user_source() {
        let src = cuda_source("kernel_body");
        assert!(src.starts_with(CUDA_PREAMBLE));
        assert!(src.ends_with("#line 1\nkernel_body"));
        for op in [
            "__shfl_xor",
            "__shfl_down",
            "__shfl_up",
            "__shfl",
            "__ballot",
            "__any",
            "__all",
        ] {
            assert!(src.contains(&format!("{op}_sync(0xffffffffu,")));
        }
        for op in ["exp2f", "readfirstlane", "sched_barrier"] {
            assert!(src.contains(&format!("#define __builtin_amdgcn_{op}(")));
        }
    }
}
