//! Zero-dependency dynamic library loader with ROCm SDK auto-discovery.

use std::ffi::{CString, c_void};
use std::path::{Path, PathBuf};

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    pub type LibHandle = *mut c_void;
    pub type DllDirectoryCookie = *mut c_void;

    const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;
    const LOAD_LIBRARY_SEARCH_USER_DIRS: u32 = 0x0000_0400;
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetDefaultDllDirectories(directory_flags: u32) -> i32;
        fn AddDllDirectory(new_directory: *const u16) -> DllDirectoryCookie;
        fn LoadLibraryExW(
            lp_lib_file_name: *const u16,
            h_file: *mut c_void,
            dw_flags: u32,
        ) -> LibHandle;
        fn GetProcAddress(h_module: LibHandle, lp_proc_name: *const i8) -> *const c_void;
        fn FreeLibrary(h_lib_module: LibHandle) -> i32;
        fn GetLastError() -> u32;
    }

    fn to_wide_null(path: &Path) -> Vec<u16> {
        path.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    pub fn enable_user_dll_dirs() {
        unsafe {
            let _ = SetDefaultDllDirectories(
                LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS,
            );
        }
    }

    pub fn add_search_dir(dir: &Path) -> bool {
        let wide = to_wide_null(dir);
        let cookie = unsafe { AddDllDirectory(wide.as_ptr()) };
        !cookie.is_null()
    }

    pub fn load_library(path: &Path) -> Result<LibHandle, String> {
        let wide = to_wide_null(path);
        // Try default+user dirs first so dependent DLLs in registered ROCm dirs resolve cleanly.
        let handle = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS,
            )
        };
        if !handle.is_null() {
            return Ok(handle);
        }
        let handle2 = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                LOAD_WITH_ALTERED_SEARCH_PATH,
            )
        };
        if !handle2.is_null() {
            return Ok(handle2);
        }
        let err = unsafe { GetLastError() };
        Err(format!(
            "LoadLibraryExW failed for {} (Win32 error {})",
            path.display(),
            err
        ))
    }

    pub unsafe fn get_symbol(
        handle: LibHandle,
        name: &std::ffi::CStr,
    ) -> Result<*const c_void, String> {
        let ptr = unsafe { GetProcAddress(handle, name.as_ptr()) };
        if ptr.is_null() {
            let err = unsafe { GetLastError() };
            Err(format!(
                "GetProcAddress failed for {:?} (Win32 error {})",
                name, err
            ))
        } else {
            Ok(ptr)
        }
    }

    pub unsafe fn unload_library(handle: LibHandle) {
        if !handle.is_null() {
            unsafe {
                let _ = FreeLibrary(handle);
            }
        }
    }
}

#[cfg(unix)]
mod os {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    pub type LibHandle = *mut c_void;
    const RTLD_NOW: c_int = 2;
    const RTLD_GLOBAL: c_int = 0x100;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> LibHandle;
        fn dlsym(handle: LibHandle, symbol: *const c_char) -> *const c_void;
        fn dlclose(handle: LibHandle) -> c_int;
        fn dlerror() -> *const c_char;
    }

    pub fn enable_user_dll_dirs() {}
    pub fn add_search_dir(_dir: &Path) -> bool {
        true
    }

    pub fn load_library(path: &Path) -> Result<LibHandle, String> {
        let cstr = CString::new(path.as_os_str().as_bytes())
            .map_err(|e| format!("invalid library path {}: {e}", path.display()))?;
        let handle = unsafe { dlopen(cstr.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
        if handle.is_null() {
            let msg = unsafe {
                let p = dlerror();
                if p.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            Err(format!("dlopen failed for {}: {msg}", path.display()))
        } else {
            Ok(handle)
        }
    }

    pub unsafe fn get_symbol(handle: LibHandle, name: &CStr) -> Result<*const c_void, String> {
        let ptr = unsafe { dlsym(handle, name.as_ptr()) };
        if ptr.is_null() {
            Err(format!("dlsym failed for {:?}", name))
        } else {
            Ok(ptr)
        }
    }

    pub unsafe fn unload_library(handle: LibHandle) {
        if !handle.is_null() {
            unsafe {
                let _ = dlclose(handle);
            }
        }
    }
}

pub struct DynLib {
    handle: os::LibHandle,
    path: PathBuf,
}

// Handles to loaded process-wide shared libraries are safe to share across threads.
unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

impl DynLib {
    pub fn open(path: &Path) -> Result<Self, String> {
        let handle = os::load_library(path)?;
        Ok(Self {
            handle,
            path: path.to_path_buf(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Look up a symbol and transmute it to a typed function pointer.
    ///
    /// # Safety
    /// Caller must ensure `T` matches the exact C ABI signature of `name`.
    pub unsafe fn get_fn<T: Copy>(&self, name: &str) -> Result<T, String> {
        debug_assert_eq!(
            std::mem::size_of::<T>(),
            std::mem::size_of::<*const c_void>()
        );
        let cstr = CString::new(name).map_err(|e| format!("invalid symbol {name}: {e}"))?;
        let ptr = unsafe { os::get_symbol(self.handle, &cstr)? };
        Ok(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        unsafe { os::unload_library(self.handle) };
    }
}

/// Discovered ROCm runtime library paths.
#[derive(Debug, Clone)]
pub struct RocmPaths {
    pub search_dirs: Vec<PathBuf>,
    pub hip_lib: PathBuf,
    pub hiprtc_lib: PathBuf,
    pub rocblas_lib: PathBuf,
}

fn push_unique(vec: &mut Vec<PathBuf>, path: PathBuf) {
    if path.is_dir() && !vec.iter().any(|p| p == &path) {
        vec.push(path);
    }
}

fn find_first_matching(
    dirs: &[PathBuf],
    exact_names: &[&str],
    prefixes: &[&str],
) -> Option<PathBuf> {
    for dir in dirs {
        for name in exact_names {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
        if let Ok(entries) = std::fs::read_dir(dir) {
            let mut matches: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| {
                    p.is_file()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .map(|s| {
                                let low = s.to_ascii_lowercase();
                                prefixes.iter().any(|pre| {
                                    low.starts_with(pre)
                                        && (low.ends_with(".dll")
                                            || low.ends_with(".so")
                                            || low.contains(".so."))
                                })
                            })
                            .unwrap_or(false)
                })
                .collect();
            matches.sort();
            if let Some(best) = matches.pop() {
                return Some(best);
            }
        }
    }
    None
}

/// Auto-discover ROCm shared library directories from environment variables or local `.venv_rocm`.
pub fn discover_rocm_paths() -> Result<RocmPaths, String> {
    let mut dirs: Vec<PathBuf> = Vec::new();

    for var in [
        "KORA_ROCM_CORE_BIN",
        "KORA_ROCM_LIBS_BIN",
        "ROCM_PATH",
        "HIP_PATH",
    ] {
        if let Ok(val) = std::env::var(var) {
            let p = PathBuf::from(&val);
            push_unique(&mut dirs, p.join("bin"));
            push_unique(&mut dirs, p.join("lib"));
            push_unique(&mut dirs, p);
        }
    }

    // Walk up from current working directory and executable directory looking for `.venv_rocm`.
    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        roots.push(parent.to_path_buf());
    }

    for start in roots {
        let mut cur = Some(start.as_path());
        for _ in 0..6 {
            let Some(dir) = cur else { break };
            let site_win = dir.join(".venv_rocm").join("Lib").join("site-packages");
            push_unique(&mut dirs, site_win.join("_rocm_sdk_core").join("bin"));
            push_unique(
                &mut dirs,
                site_win.join("_rocm_sdk_libraries_custom").join("bin"),
            );
            push_unique(&mut dirs, site_win.join("_rocm_sdk_core").join("lib"));
            push_unique(
                &mut dirs,
                site_win.join("_rocm_sdk_libraries_custom").join("lib"),
            );
            cur = dir.parent();
        }
    }

    #[cfg(unix)]
    {
        push_unique(&mut dirs, PathBuf::from("/opt/rocm/lib"));
        push_unique(&mut dirs, PathBuf::from("/opt/rocm/hip/lib"));
    }

    if dirs.is_empty() {
        return Err(
            "no ROCm directories found (set ROCM_PATH / KORA_ROCM_CORE_BIN or run inside workspace with .venv_rocm)"
                .to_string(),
        );
    }

    os::enable_user_dll_dirs();
    for dir in &dirs {
        let _ = os::add_search_dir(dir);
    }

    #[cfg(windows)]
    let (hip_exact, hip_pre, rtc_exact, rtc_pre, blas_exact, blas_pre) = (
        &["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"][..],
        &["amdhip64"][..],
        &["hiprtc0702.dll", "hiprtc0604.dll", "hiprtc.dll"][..],
        &["hiprtc0"][..],
        &["rocblas.dll"][..],
        &["rocblas"][..],
    );
    #[cfg(unix)]
    let (hip_exact, hip_pre, rtc_exact, rtc_pre, blas_exact, blas_pre) = (
        &["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"][..],
        &["libamdhip64"][..],
        &["libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6"][..],
        &["libhiprtc"][..],
        &["librocblas.so", "librocblas.so.5", "librocblas.so.4"][..],
        &["librocblas"][..],
    );

    let hip_lib = find_first_matching(&dirs, hip_exact, hip_pre)
        .ok_or_else(|| format!("HIP runtime library not found in {:?}", dirs))?;
    let hiprtc_lib = find_first_matching(&dirs, rtc_exact, rtc_pre)
        .ok_or_else(|| format!("HIPRTC library not found in {:?}", dirs))?;
    let rocblas_lib = find_first_matching(&dirs, blas_exact, blas_pre)
        .ok_or_else(|| format!("rocBLAS library not found in {:?}", dirs))?;

    Ok(RocmPaths {
        search_dirs: dirs,
        hip_lib,
        hiprtc_lib,
        rocblas_lib,
    })
}
