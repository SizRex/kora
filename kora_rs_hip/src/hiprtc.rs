//! Native in-process HIPRTC JIT compiler (`HIP C++ -> gfx1100 HSACO`).

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;

use crate::dynlib::DynLib;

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

pub struct HiprtcCompiler {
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
        let lib = DynLib::open(path)?;
        unsafe {
            Ok(Self {
                version: lib.get_fn("hiprtcVersion")?,
                get_error_string: lib.get_fn("hiprtcGetErrorString")?,
                create_program: lib.get_fn("hiprtcCreateProgram")?,
                destroy_program: lib.get_fn("hiprtcDestroyProgram")?,
                compile_program: lib.get_fn("hiprtcCompileProgram")?,
                get_log_size: lib.get_fn("hiprtcGetProgramLogSize")?,
                get_log: lib.get_fn("hiprtcGetProgramLog")?,
                get_code_size: lib.get_fn("hiprtcGetCodeSize")?,
                get_code: lib.get_fn("hiprtcGetCode")?,
                _lib: lib,
            })
        }
    }

    fn check(&self, res: HiprtcResult, op: &str) -> Result<(), String> {
        if res == HIPRTC_SUCCESS {
            Ok(())
        } else {
            let msg = unsafe {
                let p = (self.get_error_string)(res);
                if p.is_null() {
                    "unknown HIPRTC error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            Err(format!("HIPRTC {op} failed ({res}): {msg}"))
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

    /// Compile HIP C++ source into a binary HSACO code object ready for `HipRuntime::load_module_data`.
    pub fn compile(&self, name: &str, source: &str, options: &[&str]) -> Result<Vec<u8>, String> {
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
                "HIPRTC compile failed for {name} (code {compile_res}):\n{log_str}"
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
        Ok(code)
    }

    /// Compile with a deterministic on-disk HSACO cache under `cache_dir`.
    pub fn compile_cached(
        &self,
        cache_dir: &Path,
        name: &str,
        source: &str,
        options: &[&str],
    ) -> Result<Vec<u8>, String> {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let feed = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        feed(&mut h, b"kora_rs_hip_hsaco_v1\0");
        feed(&mut h, name.as_bytes());
        feed(&mut h, b"\0");
        for opt in options {
            feed(&mut h, opt.as_bytes());
            feed(&mut h, b"\0");
        }
        feed(&mut h, source.as_bytes());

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
        let path = cache_dir.join(format!("{safe_name}_{h:016x}.hsaco"));
        if let Ok(bytes) = std::fs::read(&path)
            && !bytes.is_empty()
        {
            return Ok(bytes);
        }

        let code = self.compile(name, source, options)?;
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
