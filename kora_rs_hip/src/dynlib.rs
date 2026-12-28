//! Zero-dependency dynamic library loader with ROCm and CUDA SDK auto-discovery.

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

    #[link(name = "dl")]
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
    #[cfg(unix)]
    _sibling: Option<Box<DynLib>>,
    path: PathBuf,
}

// Handles to loaded process-wide shared libraries are safe to share across threads.
unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

impl DynLib {
    pub fn open(path: &Path) -> Result<Self, String> {
        // Wheel installs may lack an rpath for the companion library. Keep its
        // global handle alive until after the main library is unloaded.
        #[cfg(unix)]
        let _sibling = sibling_library(path).and_then(|p| match Self::open(&p) {
            Ok(lib) => Some(Box::new(lib)),
            Err(err) => {
                eprintln!("warning: preload for {} failed: {err}", path.display());
                None
            }
        });
        let handle = os::load_library(path)?;
        Ok(Self {
            handle,
            path: path.to_path_buf(),
            #[cfg(unix)]
            _sibling,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuBackend {
    Hip,
    Cuda,
}

impl GpuBackend {
    pub(crate) fn from_filename(path: &Path, cuda_marker: &str) -> Self {
        if path.file_name().is_some_and(|s| {
            s.to_string_lossy()
                .to_ascii_lowercase()
                .contains(cuda_marker)
        }) {
            Self::Cuda
        } else {
            Self::Hip
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendPreference {
    Auto,
    Hip,
    Cuda,
}

impl From<GpuBackend> for BackendPreference {
    fn from(backend: GpuBackend) -> Self {
        match backend {
            GpuBackend::Hip => Self::Hip,
            GpuBackend::Cuda => Self::Cuda,
        }
    }
}

impl BackendPreference {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "hip" | "rocm" | "amd" => Ok(Self::Hip),
            "cuda" | "nvidia" => Ok(Self::Cuda),
            _ => Err(format!(
                "invalid KORA_GPU_BACKEND {s:?}, expected auto, hip or cuda"
            )),
        }
    }

    /// Compatibility entry point for callers that cannot return an error.
    pub fn from_env() -> Self {
        parse_backend_env().unwrap_or_else(|err| {
            eprintln!("warning: {err}. Set a valid backend before GPU discovery.");
            Self::Auto
        })
    }
}

pub fn parse_backend_env() -> Result<BackendPreference, String> {
    match std::env::var("KORA_GPU_BACKEND") {
        Ok(value) => BackendPreference::parse(&value),
        Err(std::env::VarError::NotPresent) => Ok(BackendPreference::Auto),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err("KORA_GPU_BACKEND is not valid Unicode".into())
        }
    }
}

pub type GpuLibPaths = RocmPaths;

/// The legacy field names denote the driver, runtime compiler and BLAS library.
#[derive(Debug, Clone)]
pub struct RocmPaths {
    pub backend: GpuBackend,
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

fn library_name_matches(name: &str, prefixes: &[&str]) -> bool {
    let low = name.to_ascii_lowercase();
    (low.ends_with(".dll") || low.ends_with(".so") || low.contains(".so."))
        && prefixes.iter().any(|pre| {
            name.get(..pre.len())
                .is_some_and(|start| start.eq_ignore_ascii_case(pre))
        })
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
        if !prefixes.is_empty()
            && let Ok(entries) = std::fs::read_dir(dir)
        {
            let mut matches: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|s| library_name_matches(s, prefixes))
                        && p.is_file()
                })
                .collect();
            matches.sort_by_cached_key(|p| library_version(p));
            if let Some(best) = matches.pop() {
                return Some(best);
            }
        }
    }
    None
}

/// Auto-discover ROCm shared library directories from environment variables or local `.venv_rocm`.
fn discover_hip_paths() -> Result<RocmPaths, String> {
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
        backend: GpuBackend::Hip,
        search_dirs: dirs,
        hip_lib,
        hiprtc_lib,
        rocblas_lib,
    })
}

// Compare all available version components numerically, including patch levels.
fn library_version(path: &Path) -> Vec<u32> {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return Vec::new();
    };
    let suffix = name.split_once(".so.").map_or(name, |(_, v)| v);
    suffix
        .split(|c: char| !c.is_ascii_digit())
        .filter_map(|s| s.parse().ok())
        .collect()
}

#[cfg(any(unix, test))]
fn sibling_rank(main: &[u32], sibling: &[u32]) -> Option<(bool, bool, Vec<u32>)> {
    if !main.is_empty() && !sibling.is_empty() && main[0] != sibling[0] {
        return None;
    }
    let same_minor = main.len() >= 2 && sibling.starts_with(&main[..2]);
    Some((
        same_minor,
        !main.is_empty() && sibling == main,
        sibling.to_vec(),
    ))
}

#[cfg(unix)]
fn sibling_library(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    let base = if name.starts_with("libcublas.so") {
        "libcublasLt.so"
    } else if name.starts_with("libnvrtc.so") {
        "libnvrtc-builtins.so"
    } else {
        return None;
    };
    let main = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
    let version = library_version(&main);
    let prefix = format!("{base}.");
    main.parent()?
        .read_dir()
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let p = entry.path();
            let name = p.file_name()?.to_str()?;
            if !(name == base || name.starts_with(&prefix)) || !p.is_file() {
                return None;
            }
            let resolved = std::fs::canonicalize(&p).unwrap_or(p);
            let rank = sibling_rank(&version, &library_version(&resolved))?;
            Some((rank, resolved))
        })
        .max_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, p)| p)
}

#[cfg(any(unix, test))]
fn is_stub(path: &Path) -> bool {
    path.to_string_lossy()
        .replace('\\', "/")
        .split('/')
        .any(|s| s.to_ascii_lowercase().starts_with("stubs"))
}

#[cfg(any(unix, test))]
fn cuda_driver_path(dirs: &[PathBuf], usable: impl Fn(&Path) -> bool) -> Option<PathBuf> {
    for name in ["libcuda.so.1", "libcuda.so"] {
        for dir in dirs {
            let p = dir.join(name);
            if !is_stub(&p) && usable(&p) {
                return Some(p);
            }
        }
    }
    None
}

fn wheel_dirs(dirs: &mut Vec<PathBuf>, site: &Path) {
    let root = site.join("nvidia");
    for package in ["cuda_nvrtc", "cublas", "cuda_runtime", "cu13"] {
        for sub in ["lib", "bin"] {
            push_unique(dirs, root.join(package).join(sub));
        }
    }
}

fn python_lib_dirs(dirs: &mut Vec<PathBuf>, lib: &Path) {
    wheel_dirs(dirs, &lib.join("site-packages"));
    if let Ok(entries) = lib.read_dir() {
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().starts_with("python3") {
                for site in ["site-packages", "dist-packages"] {
                    wheel_dirs(dirs, &entry.path().join(site));
                }
            }
        }
    }
}

fn cuda_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for var in ["KORA_CUDA_LIB_DIR", "CUDA_PATH", "CUDA_HOME"] {
        if let Some(root) = std::env::var_os(var).filter(|s| !s.is_empty()) {
            let root = PathBuf::from(root);
            push_unique(&mut dirs, root.clone());
            for sub in [
                "bin",
                "bin/x64",
                "lib/x64",
                "lib64",
                "targets/x86_64-linux/lib",
                "lib",
            ] {
                push_unique(&mut dirs, root.join(sub));
            }
        }
    }
    if let Some(paths) = std::env::var_os("LD_LIBRARY_PATH") {
        for dir in std::env::split_paths(&paths) {
            push_unique(&mut dirs, dir);
        }
    }
    #[cfg(windows)]
    if let Some(root) = std::env::var_os("SystemRoot") {
        push_unique(&mut dirs, PathBuf::from(root).join("System32"));
    }
    #[cfg(unix)]
    for dir in [
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/targets/x86_64-linux/lib",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
        "/lib/x86_64-linux-gnu",
        "/usr/local/nvidia/lib64",
        "/usr/local/nvidia/lib",
        "/usr/lib/wsl/lib",
    ] {
        push_unique(&mut dirs, dir.into());
    }
    if let Some(paths) = std::env::var_os("PYTHONPATH") {
        for site in std::env::split_paths(&paths).filter(|p| !p.as_os_str().is_empty()) {
            wheel_dirs(&mut dirs, &site);
        }
    }
    for var in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Some(root) = std::env::var_os(var).filter(|s| !s.is_empty()) {
            python_lib_dirs(&mut dirs, &PathBuf::from(root).join("lib"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for root in cwd.ancestors().take(6) {
            python_lib_dirs(&mut dirs, &root.join(".venv/lib"));
        }
    }
    #[cfg(unix)]
    {
        for lib in [
            "/usr/local/lib",
            "/usr/lib",
            "/opt/conda/lib",
            "/usr/local/lib64",
            "/usr/lib64",
        ] {
            python_lib_dirs(&mut dirs, Path::new(lib));
        }
        if let Some(home) = std::env::var_os("HOME") {
            python_lib_dirs(&mut dirs, &PathBuf::from(home).join(".local/lib"));
        }
    }
    dirs
}

fn discover_cuda_paths() -> Result<RocmPaths, String> {
    let dirs = cuda_dirs();
    #[cfg(windows)]
    let (rtc, rtc_prefix, blas, blas_prefix) = (
        &[
            "nvrtc64_130_0.dll",
            "nvrtc64_120_0.dll",
            "nvrtc64_112_0.dll",
        ][..],
        "nvrtc64_",
        &["cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll"][..],
        "cublas64_",
    );
    #[cfg(unix)]
    let (rtc, rtc_prefix, blas, blas_prefix) = (
        &[
            "libnvrtc.so.13",
            "libnvrtc.so.12",
            "libnvrtc.so.11.2",
            "libnvrtc.so",
        ][..],
        "libnvrtc.so",
        &[
            "libcublas.so.13",
            "libcublas.so.12",
            "libcublas.so.11",
            "libcublas.so",
        ][..],
        "libcublas.so",
    );
    let hiprtc_lib = find_first_matching(&dirs, rtc, &[rtc_prefix])
        .ok_or_else(|| format!("NVRTC library not found in {dirs:?}"))?;
    let rocblas_lib = find_first_matching(&dirs, blas, &[blas_prefix])
        .ok_or_else(|| format!("cuBLAS library not found in {dirs:?}"))?;
    #[cfg(windows)]
    let hip_lib = find_first_matching(&dirs, &["nvcuda.dll"], &[])
        .ok_or_else(|| format!("CUDA driver not found in {dirs:?}"))?;
    // The driver can be mounted in a directory known only to ld.so.
    #[cfg(unix)]
    let hip_lib = cuda_driver_path(&dirs, |p| {
        p.is_file() && std::fs::canonicalize(p).is_ok_and(|real| !is_stub(&real))
    })
    .unwrap_or_else(|| "libcuda.so.1".into());
    os::enable_user_dll_dirs();
    for dir in &dirs {
        let _ = os::add_search_dir(dir);
    }
    Ok(RocmPaths {
        backend: GpuBackend::Cuda,
        search_dirs: dirs,
        hip_lib,
        hiprtc_lib,
        rocblas_lib,
    })
}

fn visibility(value: Option<&str>) -> i8 {
    match value.map(str::trim) {
        Some("" | "-1") => -1,
        None => 0,
        Some(_) => 1,
    }
}

// Even a single SDK may just be a wheel installation without a device.
#[cfg(not(test))]
fn has_device(paths: &RocmPaths) -> bool {
    let Ok(lib) = DynLib::open(&paths.hip_lib) else {
        return false;
    };
    let (init, count) = match paths.backend {
        GpuBackend::Cuda => ("cuInit", "cuDeviceGetCount"),
        GpuBackend::Hip => ("hipInit", "hipGetDeviceCount"),
    };
    unsafe {
        let Ok(init) = lib.get_fn::<unsafe extern "C" fn(u32) -> i32>(init) else {
            return false;
        };
        let Ok(count) = lib.get_fn::<unsafe extern "C" fn(*mut i32) -> i32>(count) else {
            return false;
        };
        let mut n = 0;
        init(0) == 0 && count(&mut n) == 0 && n > 0
    }
}

#[cfg(test)]
fn has_device(_: &RocmPaths) -> bool {
    false
}

fn select_auto(
    hip: Result<RocmPaths, String>,
    cuda: Result<RocmPaths, String>,
    hip_hint: Option<&str>,
    cuda_hint: Option<&str>,
    probe: impl Fn(&RocmPaths) -> bool,
) -> Result<RocmPaths, String> {
    match (hip, cuda) {
        (Ok(paths), Err(missing)) | (Err(missing), Ok(paths)) => {
            let hint = match paths.backend {
                GpuBackend::Hip => hip_hint,
                GpuBackend::Cuda => cuda_hint,
            };
            if visibility(hint) >= 0 && probe(&paths) {
                Ok(paths)
            } else {
                Err(format!(
                    "no visible {:?} device detected. {missing}",
                    paths.backend
                ))
            }
        }
        (Err(h), Err(c)) => Err(format!("GPU discovery failed: {h}. {c}")),
        (Ok(h), Ok(c)) => {
            let (first, second) = if visibility(hip_hint) > visibility(cuda_hint) {
                (h, c)
            } else {
                (c, h)
            };
            for paths in [first, second] {
                let hint = if paths.backend == GpuBackend::Hip {
                    hip_hint
                } else {
                    cuda_hint
                };
                if visibility(hint) >= 0 && probe(&paths) {
                    return Ok(paths);
                }
            }
            Err("no visible GPU detected by CUDA or HIP".into())
        }
    }
}

pub fn discover_gpu_paths(pref: BackendPreference) -> Result<RocmPaths, String> {
    match pref {
        BackendPreference::Hip => discover_hip_paths(),
        BackendPreference::Cuda => discover_cuda_paths(),
        BackendPreference::Auto => {
            // Legacy from_env() cannot return an error. Revalidate before any driver probe.
            parse_backend_env()?;
            let hip = std::env::var("HIP_VISIBLE_DEVICES").ok();
            let rocr = std::env::var("ROCR_VISIBLE_DEVICES").ok();
            let hip_hint = if visibility(rocr.as_deref()) < 0 {
                rocr.as_deref()
            } else {
                hip.as_deref().or(rocr.as_deref())
            };
            select_auto(
                discover_hip_paths(),
                discover_cuda_paths(),
                hip_hint,
                std::env::var("CUDA_VISIBLE_DEVICES").ok().as_deref(),
                has_device,
            )
        }
    }
}

pub fn discover_rocm_paths() -> Result<RocmPaths, String> {
    discover_gpu_paths(parse_backend_env()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_aliases() {
        use BackendPreference::*;
        for (s, expected) in [
            ("auto", Auto),
            (" hip ", Hip),
            ("ROCm", Hip),
            ("amd", Hip),
            ("cuda", Cuda),
            ("NVIDIA", Cuda),
        ] {
            assert_eq!(BackendPreference::parse(s), Ok(expected));
        }
        for value in ["cpu", "", "  ", "autoo"] {
            assert!(BackendPreference::parse(value).is_err());
        }
    }

    #[test]
    fn versioned_library_prefixes_exclude_unrelated_files() {
        assert!(library_name_matches(
            "libcublasLt.so.12.5.1",
            &["libcublasLt.so.12."]
        ));
        assert!(library_name_matches(
            "libnvrtc-builtins.so.12.8",
            &["libnvrtc-builtins.so.12."]
        ));
        assert!(library_name_matches("NVRTC64_129_0.DLL", &["nvrtc64_"]));
        assert!(!library_name_matches(
            "libcublasLt.so.13",
            &["libcublas.so"]
        ));
        assert!(!library_name_matches(
            "libnvrtc-builtins.so.11",
            &["libnvrtc.so"]
        ));
        assert!(!library_name_matches("cublas64_12.lib", &["cublas64_"]));
    }

    #[test]
    fn detection_only_uses_the_filename() {
        for (name, marker) in [
            ("NVCUDA.DLL", "cuda"),
            ("libcuda.so.1", "cuda"),
            ("nvrtc64_120_0.dll", "nvrtc"),
            ("libcublas.so.13", "cublas"),
        ] {
            assert_eq!(
                GpuBackend::from_filename(Path::new(name), marker),
                GpuBackend::Cuda
            );
        }
        assert_eq!(
            GpuBackend::from_filename(Path::new("cuda/amdhip64_7.dll"), "cuda"),
            GpuBackend::Hip
        );
    }

    #[test]
    fn auto_honors_visibility_and_requires_a_working_device() {
        use GpuBackend::*;
        let paths = |backend| {
            Ok(RocmPaths {
                backend,
                search_dirs: vec![],
                hip_lib: PathBuf::new(),
                hiprtc_lib: PathBuf::new(),
                rocblas_lib: PathBuf::new(),
            })
        };
        let both = |hip, cuda, live: Option<GpuBackend>| {
            select_auto(paths(Hip), paths(Cuda), hip, cuda, |p| {
                live.is_none_or(|b| b == p.backend)
            })
            .map(|p| p.backend)
        };
        assert_eq!(both(None, None, None), Ok(Cuda));
        assert_eq!(both(Some("0"), None, None), Ok(Hip));
        assert_eq!(both(None, None, Some(Hip)), Ok(Hip));
        assert_eq!(both(Some("-1"), None, None), Ok(Cuda));
        assert_eq!(both(None, Some(""), None), Ok(Hip));
        assert!(both(Some(""), Some(""), None).is_err());
        assert_eq!(
            select_auto(paths(Hip), Err("missing".into()), None, None, |_| true)
                .unwrap()
                .backend,
            Hip
        );
        assert!(select_auto(paths(Hip), Err("missing".into()), None, None, |_| false).is_err());
        assert!(select_auto(Err("missing".into()), paths(Cuda), None, None, |_| false).is_err());
        assert!(
            select_auto(
                Err("missing".into()),
                paths(Cuda),
                None,
                Some(""),
                |_| panic!()
            )
            .is_err()
        );
    }

    #[test]
    fn prefer_versioned_driver_and_ignore_stubs() {
        let dirs = ["sdk/stubs", r"cuda\stubs", "early", "later"].map(PathBuf::from);
        let available = |p: &Path| p != dirs[2].join("libcuda.so.1");
        assert_eq!(
            cuda_driver_path(&dirs, available),
            Some(dirs[3].join("libcuda.so.1"))
        );
        assert_eq!(
            cuda_driver_path(&dirs[..3], available),
            Some(dirs[2].join("libcuda.so"))
        );
    }

    #[test]
    fn rank_companions_numerically_with_matching_minor_first() {
        let main = library_version(Path::new("libnvrtc.so.12.9.48"));
        let rank = |s: &str| sibling_rank(&main, &library_version(Path::new(s)));
        assert!(rank("libnvrtc-builtins.so.12.9") > rank("libnvrtc-builtins.so.12.10"));
        assert!(rank("libnvrtc-builtins.so.12.10") > rank("libnvrtc-builtins.so.12.8"));
        assert!(rank("libnvrtc-builtins.so.13.0").is_none());
    }
}
