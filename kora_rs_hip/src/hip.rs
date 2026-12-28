//! Native ROCm HIP and CUDA Driver FFI wrapper with RAII streams, buffers, modules, events, and graphs.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

use crate::dynlib::{DynLib, GpuBackend};

pub type HipError = c_int;
pub type HipStreamHandle = *mut c_void;
pub type HipEventHandle = *mut c_void;
pub type HipModuleHandle = *mut c_void;
pub type HipFunctionHandle = *mut c_void;
pub type HipGraphHandle = *mut c_void;
pub type HipGraphExecHandle = *mut c_void;

pub const HIP_SUCCESS: HipError = 0;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HipMemcpyKind {
    HostToHost = 0,
    HostToDevice = 1,
    DeviceToHost = 2,
    DeviceToDevice = 3,
    Default = 4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HipStreamCaptureMode {
    Global = 0,
    ThreadLocal = 1,
    Relaxed = 2,
}

// Verified against ROCm 7.2.1 hip_runtime_api.h (hipDeviceAttribute_t).
pub const HIP_DEV_ATTR_CLOCK_RATE: c_int = 5;
pub const HIP_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 23;
pub const HIP_DEV_ATTR_MEMORY_CLOCK_RATE: c_int = 60;
pub const HIP_DEV_ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 61;
pub const HIP_DEV_ATTR_MULTIPROCESSOR_COUNT: c_int = 63;
pub const HIP_DEV_ATTR_MAX_SHARED_MEM_PER_BLOCK: c_int = 74;
pub const HIP_DEV_ATTR_WARP_SIZE: c_int = 87;

type FnHipInit = unsafe extern "C" fn(c_uint) -> HipError;
type FnHipGetDeviceCount = unsafe extern "C" fn(*mut c_int) -> HipError;
type FnHipSetDevice = unsafe extern "C" fn(c_int) -> HipError;
type FnHipDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> HipError;
type FnHipDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> HipError;
type FnHipMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> HipError;
type FnHipMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError;
type FnHipFree = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnHipMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipError;
type FnHipMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, HipStreamHandle) -> HipError;
type FnHipMemsetAsync =
    unsafe extern "C" fn(*mut c_void, c_int, usize, HipStreamHandle) -> HipError;
type FnHipStreamCreate = unsafe extern "C" fn(*mut HipStreamHandle) -> HipError;
type FnHipStreamDestroy = unsafe extern "C" fn(HipStreamHandle) -> HipError;
type FnHipStreamSynchronize = unsafe extern "C" fn(HipStreamHandle) -> HipError;
type FnHipEventCreate = unsafe extern "C" fn(*mut HipEventHandle) -> HipError;
type FnHipEventDestroy = unsafe extern "C" fn(HipEventHandle) -> HipError;
type FnHipEventRecord = unsafe extern "C" fn(HipEventHandle, HipStreamHandle) -> HipError;
type FnHipEventSynchronize = unsafe extern "C" fn(HipEventHandle) -> HipError;
type FnHipEventElapsedTime =
    unsafe extern "C" fn(*mut f32, HipEventHandle, HipEventHandle) -> HipError;
type FnHipStreamBeginCapture = unsafe extern "C" fn(HipStreamHandle, c_int) -> HipError;
type FnHipStreamEndCapture = unsafe extern "C" fn(HipStreamHandle, *mut HipGraphHandle) -> HipError;
type FnHipGraphInstantiate = unsafe extern "C" fn(
    *mut HipGraphExecHandle,
    HipGraphHandle,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> HipError;
type FnHipGraphLaunch = unsafe extern "C" fn(HipGraphExecHandle, HipStreamHandle) -> HipError;
type FnHipGraphDestroy = unsafe extern "C" fn(HipGraphHandle) -> HipError;
type FnHipGraphExecDestroy = unsafe extern "C" fn(HipGraphExecHandle) -> HipError;
type FnHipModuleLoadData = unsafe extern "C" fn(*mut HipModuleHandle, *const c_void) -> HipError;
type FnHipModuleUnload = unsafe extern "C" fn(HipModuleHandle) -> HipError;
type FnHipModuleGetFunction =
    unsafe extern "C" fn(*mut HipFunctionHandle, HipModuleHandle, *const c_char) -> HipError;
type FnHipModuleLaunchKernel = unsafe extern "C" fn(
    HipFunctionHandle,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    HipStreamHandle,
    *mut *mut c_void,
    *mut *mut c_void,
) -> HipError;
type FnHipGetErrorString = unsafe extern "C" fn(HipError) -> *const c_char;

const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: i32 = 8;
const CU_DEVICE_ATTRIBUTE_WARP_SIZE: i32 = 10;
const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: i32 = 13;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: i32 = 36;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

fn cuda_attribute(attr: i32) -> Result<i32, String> {
    Ok(match attr {
        HIP_DEV_ATTR_MAX_SHARED_MEM_PER_BLOCK => CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
        HIP_DEV_ATTR_WARP_SIZE => CU_DEVICE_ATTRIBUTE_WARP_SIZE,
        HIP_DEV_ATTR_CLOCK_RATE => CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
        HIP_DEV_ATTR_MULTIPROCESSOR_COUNT => CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        HIP_DEV_ATTR_MEMORY_CLOCK_RATE => CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
        HIP_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR => CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        HIP_DEV_ATTR_COMPUTE_CAPABILITY_MINOR => CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        _ => return Err(format!("no CUDA mapping for HIP device attribute {attr}")),
    })
}

type CuErrorText = unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int;
type CuCreate = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
type CuModuleLoadEx = unsafe extern "C" fn(
    *mut HipModuleHandle,
    *const c_void,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> c_int;
enum ModuleLoad {
    Ex(CuModuleLoadEx),
    Basic(FnHipModuleLoadData),
}
enum GraphInstantiate {
    Flags(unsafe extern "C" fn(*mut HipGraphExecHandle, HipGraphHandle, u64) -> c_int),
    Legacy(FnHipGraphInstantiate),
}

// A primary context remains retained by the runtime until all its resources drop.
#[derive(Clone, Copy, PartialEq, Eq)]
struct CuContext(*mut c_void);

// The handle is opaque. Each thread binds it before using the driver.
unsafe impl Send for CuContext {}
unsafe impl Sync for CuContext {}

struct CudaOps {
    device_get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int,
    retain: unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int,
    release: unsafe extern "C" fn(c_int) -> c_int,
    set_current: unsafe extern "C" fn(*mut c_void) -> c_int,
    get_current: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    get_device: unsafe extern "C" fn(*mut c_int) -> c_int,
    driver_version: Option<unsafe extern "C" fn(*mut c_int) -> c_int>,
    retained: Mutex<Vec<(i32, CuContext)>>,
    alloc: unsafe extern "C" fn(*mut u64, usize) -> c_int,
    free: unsafe extern "C" fn(u64) -> c_int,
    htod: unsafe extern "C" fn(u64, *const c_void, usize) -> c_int,
    dtoh: unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int,
    dtod: unsafe extern "C" fn(u64, u64, usize) -> c_int,
    copy: unsafe extern "C" fn(u64, u64, usize) -> c_int,
    htod_async: unsafe extern "C" fn(u64, *const c_void, usize, HipStreamHandle) -> c_int,
    dtoh_async: unsafe extern "C" fn(*mut c_void, u64, usize, HipStreamHandle) -> c_int,
    dtod_async: unsafe extern "C" fn(u64, u64, usize, HipStreamHandle) -> c_int,
    copy_async: unsafe extern "C" fn(u64, u64, usize, HipStreamHandle) -> c_int,
    memset: unsafe extern "C" fn(u64, u8, usize, HipStreamHandle) -> c_int,
    stream_create: CuCreate,
    event_create: CuCreate,
    graph_instantiate: GraphInstantiate,
    module_load: ModuleLoad,
    error_string: CuErrorText,
    error_name: CuErrorText,
}

impl CudaOps {
    unsafe fn load(lib: &DynLib) -> Result<Self, String> {
        unsafe {
            Ok(Self {
                device_get: lib.get_fn("cuDeviceGet")?,
                retain: lib.get_fn("cuDevicePrimaryCtxRetain")?,
                release: lib
                    .get_fn("cuDevicePrimaryCtxRelease_v2")
                    .or_else(|_| lib.get_fn("cuDevicePrimaryCtxRelease"))?,
                set_current: lib.get_fn("cuCtxSetCurrent")?,
                get_current: lib.get_fn("cuCtxGetCurrent")?,
                get_device: lib.get_fn("cuCtxGetDevice")?,
                driver_version: lib.get_fn("cuDriverGetVersion").ok(),
                retained: Mutex::new(Vec::new()),
                alloc: lib.get_fn("cuMemAlloc_v2")?,
                free: lib.get_fn("cuMemFree_v2")?,
                htod: lib.get_fn("cuMemcpyHtoD_v2")?,
                dtoh: lib.get_fn("cuMemcpyDtoH_v2")?,
                dtod: lib.get_fn("cuMemcpyDtoD_v2")?,
                copy: lib.get_fn("cuMemcpy")?,
                htod_async: lib.get_fn("cuMemcpyHtoDAsync_v2")?,
                dtoh_async: lib.get_fn("cuMemcpyDtoHAsync_v2")?,
                dtod_async: lib.get_fn("cuMemcpyDtoDAsync_v2")?,
                copy_async: lib.get_fn("cuMemcpyAsync")?,
                memset: lib.get_fn("cuMemsetD8Async")?,
                stream_create: lib.get_fn("cuStreamCreate")?,
                event_create: lib.get_fn("cuEventCreate")?,
                graph_instantiate: match lib.get_fn("cuGraphInstantiateWithFlags") {
                    Ok(f) => GraphInstantiate::Flags(f),
                    Err(_) => GraphInstantiate::Legacy(lib.get_fn("cuGraphInstantiate_v2")?),
                },
                module_load: match lib.get_fn("cuModuleLoadDataEx") {
                    Ok(f) => ModuleLoad::Ex(f),
                    Err(_) => ModuleLoad::Basic(lib.get_fn("cuModuleLoadData")?),
                },
                error_string: lib.get_fn("cuGetErrorString")?,
                error_name: lib.get_fn("cuGetErrorName")?,
            })
        }
    }

    fn error_text(&self, err: i32) -> String {
        let text = |f: CuErrorText| {
            let mut p = std::ptr::null();
            if unsafe { f(err, &mut p) } == 0 && !p.is_null() {
                unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
            } else {
                "unknown".into()
            }
        };
        format!("{}: {}", text(self.error_name), text(self.error_string))
    }

    unsafe fn memcpy(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        n: usize,
        kind: HipMemcpyKind,
        stream: Option<HipStreamHandle>,
    ) -> i32 {
        use HipMemcpyKind::*;
        let (d, s) = (dst as u64, src as u64);
        unsafe {
            match (kind, stream) {
                (HostToHost, _) => {
                    std::ptr::copy_nonoverlapping(src.cast::<u8>(), dst.cast::<u8>(), n);
                    0
                }
                (HostToDevice, None) => (self.htod)(d, src, n),
                (DeviceToHost, None) => (self.dtoh)(dst, s, n),
                (DeviceToDevice, None) => (self.dtod)(d, s, n),
                (Default, None) => (self.copy)(d, s, n),
                (HostToDevice, Some(q)) => (self.htod_async)(d, src, n, q),
                (DeviceToHost, Some(q)) => (self.dtoh_async)(dst, s, n, q),
                (DeviceToDevice, Some(q)) => (self.dtod_async)(d, s, n, q),
                (Default, Some(q)) => (self.copy_async)(d, s, n, q),
            }
        }
    }
}

enum RuntimeOps {
    Hip(HipOps),
    Cuda(CudaOps),
}

struct HipOps {
    hip_set_device: FnHipSetDevice,
    hip_get_device: unsafe extern "C" fn(*mut c_int) -> HipError,
    hip_malloc: FnHipMalloc,
    hip_free: FnHipFree,
    hip_memcpy: FnHipMemcpy,
    hip_memcpy_async: FnHipMemcpyAsync,
    hip_memset_async: FnHipMemsetAsync,
    hip_stream_create: FnHipStreamCreate,
    hip_event_create: FnHipEventCreate,
    hip_graph_instantiate: FnHipGraphInstantiate,
    hip_module_load_data: FnHipModuleLoadData,
    hip_get_error_string: FnHipGetErrorString,
}

// The legacy BLAS factory has no runtime parameter. Reuse the calling
// thread's driver without extending its lifetime or sharing it across backends.
thread_local! {
    static LAST_HIP: std::cell::RefCell<Weak<HipRuntime>> = const { std::cell::RefCell::new(Weak::new()) };
    static LAST_CUDA: std::cell::RefCell<Weak<HipRuntime>> = const { std::cell::RefCell::new(Weak::new()) };
}

pub struct HipRuntime {
    pub backend: GpuBackend,
    ops: RuntimeOps,
    // These functions have identical signatures in both APIs.
    hip_init: FnHipInit,
    hip_get_device_count: FnHipGetDeviceCount,
    hip_device_get_name: FnHipDeviceGetName,
    hip_device_get_attribute: FnHipDeviceGetAttribute,
    hip_mem_get_info: FnHipMemGetInfo,
    hip_stream_destroy: FnHipStreamDestroy,
    hip_stream_synchronize: FnHipStreamSynchronize,
    hip_event_destroy: FnHipEventDestroy,
    hip_event_record: FnHipEventRecord,
    hip_event_synchronize: FnHipEventSynchronize,
    hip_event_elapsed_time: FnHipEventElapsedTime,
    hip_stream_begin_capture: FnHipStreamBeginCapture,
    hip_stream_end_capture: FnHipStreamEndCapture,
    hip_graph_launch: FnHipGraphLaunch,
    hip_graph_destroy: FnHipGraphDestroy,
    hip_graph_exec_destroy: FnHipGraphExecDestroy,
    hip_module_unload: FnHipModuleUnload,
    hip_module_get_function: FnHipModuleGetFunction,
    hip_module_launch_kernel: FnHipModuleLaunchKernel,
    _lib: DynLib,
}

impl Drop for HipRuntime {
    fn drop(&mut self) {
        if let RuntimeOps::Cuda(cu) = &mut self.ops {
            for (dev, _) in cu
                .retained
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .drain(..)
            {
                unsafe { (cu.release)(dev) };
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub backend: GpuBackend,
    pub device_id: i32,
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub cu_count: i32,
    pub warp_size: i32,
    pub max_lds_bytes: i32,
    pub clock_khz: i32,
    pub mem_clock_khz: i32,
    pub free_bytes: usize,
    pub total_bytes: usize,
}

impl DeviceInfo {
    pub fn arch_string(&self) -> String {
        arch_string(self.backend, self.compute_major, self.compute_minor)
    }
}

fn arch_string(backend: GpuBackend, major: i32, minor: i32) -> String {
    match backend {
        GpuBackend::Hip => format!("gfx{major}{minor:02x}"),
        GpuBackend::Cuda => format!("sm_{major}{minor}"),
    }
}

impl HipRuntime {
    pub fn backend(&self) -> GpuBackend {
        self.backend
    }

    pub fn load(path: &Path) -> Result<Arc<Self>, String> {
        Self::load_for_backend(path, GpuBackend::from_filename(path, "cuda"))
    }

    pub fn load_for_backend(path: &Path, backend: GpuBackend) -> Result<Arc<Self>, String> {
        let lib = DynLib::open(path)?;
        let symbol = |hip, cuda| {
            if backend == GpuBackend::Hip {
                hip
            } else {
                cuda
            }
        };
        let rt = unsafe {
            Self {
                backend,
                ops: match backend {
                    GpuBackend::Hip => RuntimeOps::Hip(HipOps {
                        hip_set_device: lib.get_fn("hipSetDevice")?,
                        hip_get_device: lib.get_fn("hipGetDevice")?,
                        hip_malloc: lib.get_fn("hipMalloc")?,
                        hip_free: lib.get_fn("hipFree")?,
                        hip_memcpy: lib.get_fn("hipMemcpy")?,
                        hip_memcpy_async: lib.get_fn("hipMemcpyAsync")?,
                        hip_memset_async: lib.get_fn("hipMemsetAsync")?,
                        hip_stream_create: lib.get_fn("hipStreamCreate")?,
                        hip_event_create: lib.get_fn("hipEventCreate")?,
                        hip_graph_instantiate: lib.get_fn("hipGraphInstantiate")?,
                        hip_module_load_data: lib.get_fn("hipModuleLoadData")?,
                        hip_get_error_string: lib.get_fn("hipGetErrorString")?,
                    }),
                    GpuBackend::Cuda => RuntimeOps::Cuda(CudaOps::load(&lib)?),
                },
                hip_init: lib.get_fn(symbol("hipInit", "cuInit"))?,
                hip_get_device_count: lib
                    .get_fn(symbol("hipGetDeviceCount", "cuDeviceGetCount"))?,
                hip_device_get_name: lib.get_fn(symbol("hipDeviceGetName", "cuDeviceGetName"))?,
                hip_device_get_attribute: lib
                    .get_fn(symbol("hipDeviceGetAttribute", "cuDeviceGetAttribute"))?,
                hip_mem_get_info: lib.get_fn(symbol("hipMemGetInfo", "cuMemGetInfo_v2"))?,
                hip_stream_destroy: lib.get_fn(symbol("hipStreamDestroy", "cuStreamDestroy_v2"))?,
                hip_stream_synchronize: lib
                    .get_fn(symbol("hipStreamSynchronize", "cuStreamSynchronize"))?,
                hip_event_destroy: lib.get_fn(symbol("hipEventDestroy", "cuEventDestroy_v2"))?,
                hip_event_record: lib.get_fn(symbol("hipEventRecord", "cuEventRecord"))?,
                hip_event_synchronize: lib
                    .get_fn(symbol("hipEventSynchronize", "cuEventSynchronize"))?,
                hip_event_elapsed_time: lib
                    .get_fn(symbol("hipEventElapsedTime", "cuEventElapsedTime"))?,
                hip_stream_begin_capture: lib
                    .get_fn(symbol("hipStreamBeginCapture", "cuStreamBeginCapture_v2"))?,
                hip_stream_end_capture: lib
                    .get_fn(symbol("hipStreamEndCapture", "cuStreamEndCapture"))?,
                hip_graph_launch: lib.get_fn(symbol("hipGraphLaunch", "cuGraphLaunch"))?,
                hip_graph_destroy: lib.get_fn(symbol("hipGraphDestroy", "cuGraphDestroy"))?,
                hip_graph_exec_destroy: lib
                    .get_fn(symbol("hipGraphExecDestroy", "cuGraphExecDestroy"))?,
                hip_module_unload: lib.get_fn(symbol("hipModuleUnload", "cuModuleUnload"))?,
                hip_module_get_function: lib
                    .get_fn(symbol("hipModuleGetFunction", "cuModuleGetFunction"))?,
                hip_module_launch_kernel: lib
                    .get_fn(symbol("hipModuleLaunchKernel", "cuLaunchKernel"))?,
                _lib: lib,
            }
        };
        rt.check(unsafe { (rt.hip_init)(0) }, "hipInit")?;
        let rt = Arc::new(rt);
        Self::slot(backend).with_borrow_mut(|slot| *slot = Arc::downgrade(&rt));
        Ok(rt)
    }

    fn slot(backend: GpuBackend) -> &'static std::thread::LocalKey<std::cell::RefCell<Weak<Self>>> {
        match backend {
            GpuBackend::Hip => &LAST_HIP,
            GpuBackend::Cuda => &LAST_CUDA,
        }
    }

    pub(crate) fn active(backend: GpuBackend) -> Result<Arc<Self>, String> {
        if let Some(rt) = Self::slot(backend).with_borrow(Weak::upgrade) {
            return Ok(rt);
        }
        let paths = crate::dynlib::discover_gpu_paths(backend.into())?;
        Self::load_for_backend(&paths.hip_lib, backend)
    }

    pub fn driver_version(&self) -> Option<i32> {
        let RuntimeOps::Cuda(cu) = &self.ops else {
            return None;
        };
        let mut version = 0;
        (unsafe { cu.driver_version?(&mut version) } == 0).then_some(version)
    }

    pub(crate) fn current_device(&self) -> Result<i32, String> {
        let mut dev = 0;
        match &self.ops {
            RuntimeOps::Hip(hip) => {
                self.check(unsafe { (hip.hip_get_device)(&mut dev) }, "hipGetDevice")?
            }
            RuntimeOps::Cuda(cu) => {
                self.current_context()?;
                self.check(unsafe { (cu.get_device)(&mut dev) }, "cuCtxGetDevice")?;
            }
        }
        Ok(dev)
    }

    pub fn device_arch(&self) -> String {
        self.current_device()
            .and_then(|dev| {
                let major = self.device_attr(dev, HIP_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR)?;
                let minor = self.device_attr(dev, HIP_DEV_ATTR_COMPUTE_CAPABILITY_MINOR)?;
                Ok(arch_string(self.backend, major, minor))
            })
            .unwrap_or_else(|err| {
                eprintln!("warning: cannot determine GPU architecture: {err}");
                String::new()
            })
    }

    pub fn check(&self, err: HipError, op: &str) -> Result<(), String> {
        if err == HIP_SUCCESS {
            Ok(())
        } else {
            let hip = match &self.ops {
                RuntimeOps::Hip(hip) => hip,
                RuntimeOps::Cuda(cu) => {
                    let op = op.strip_prefix("hip").unwrap_or(op);
                    return Err(format!("CUDA {op} failed ({err}): {}", cu.error_text(err)));
                }
            };
            let msg = unsafe {
                let p = (hip.hip_get_error_string)(err);
                if p.is_null() {
                    "unknown HIP error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            Err(format!("HIP {op} failed ({err}): {msg}"))
        }
    }

    pub fn device_count(&self) -> Result<i32, String> {
        let mut count = 0;
        self.check(
            unsafe { (self.hip_get_device_count)(&mut count) },
            "hipGetDeviceCount",
        )?;
        Ok(count)
    }

    pub fn set_device(&self, dev: i32) -> Result<(), String> {
        match &self.ops {
            RuntimeOps::Hip(hip) => {
                self.check(unsafe { (hip.hip_set_device)(dev) }, "hipSetDevice")
            }
            RuntimeOps::Cuda(cu) => {
                let device = self.cuda_device(cu, dev)?;
                let mut retained = cu.retained.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((_, ctx)) = retained.iter().find(|(d, _)| *d == device) {
                    return self.check(unsafe { (cu.set_current)(ctx.0) }, "cuCtxSetCurrent");
                }
                let mut ctx = std::ptr::null_mut();
                self.check(
                    unsafe { (cu.retain)(&mut ctx, device) },
                    "cuDevicePrimaryCtxRetain",
                )?;
                if let Err(err) = self.check(unsafe { (cu.set_current)(ctx) }, "cuCtxSetCurrent") {
                    unsafe { (cu.release)(device) };
                    return Err(err);
                }
                retained.push((device, CuContext(ctx)));
                Ok(())
            }
        }
    }

    // Raw calls follow the current device. On a new thread use a retained
    // primary context, never a foreign context left current by another API.
    fn current_context(&self) -> Result<Option<CuContext>, String> {
        let RuntimeOps::Cuda(cu) = &self.ops else {
            return Ok(None);
        };
        let mut current = std::ptr::null_mut();
        self.check(unsafe { (cu.get_current)(&mut current) }, "cuCtxGetCurrent")?;
        let retained = cu.retained.lock().unwrap_or_else(|e| e.into_inner());
        if retained.iter().any(|(_, ctx)| ctx.0 == current) {
            return Ok(Some(CuContext(current)));
        }
        if let Some(&(_, ctx)) = retained.first() {
            drop(retained);
            self.check(unsafe { (cu.set_current)(ctx.0) }, "cuCtxSetCurrent")?;
            return Ok(Some(ctx));
        }
        drop(retained);
        let mut dev = 0;
        if !current.is_null() {
            self.check(unsafe { (cu.get_device)(&mut dev) }, "cuCtxGetDevice")?;
        }
        self.set_device(dev)?;
        self.check(unsafe { (cu.get_current)(&mut current) }, "cuCtxGetCurrent")?;
        Ok(Some(CuContext(current)))
    }

    pub(crate) fn binding(self: &Arc<Self>) -> Result<RuntimeBinding, String> {
        Ok(RuntimeBinding {
            hip: Arc::clone(self),
            context: self.current_context()?,
        })
    }

    fn cuda_device(&self, cu: &CudaOps, ordinal: i32) -> Result<i32, String> {
        let mut dev = 0;
        self.check(unsafe { (cu.device_get)(&mut dev, ordinal) }, "cuDeviceGet")?;
        Ok(dev)
    }

    pub fn device_attr(&self, dev: i32, attr: c_int) -> Result<i32, String> {
        let (dev, attr) = match &self.ops {
            RuntimeOps::Hip(_) => (dev, attr),
            RuntimeOps::Cuda(cu) => (self.cuda_device(cu, dev)?, cuda_attribute(attr)?),
        };
        let mut val = 0;
        self.check(
            unsafe { (self.hip_device_get_attribute)(&mut val, attr, dev) },
            "hipDeviceGetAttribute",
        )?;
        Ok(val)
    }

    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        self.current_context()?;
        let mut free = 0usize;
        let mut total = 0usize;
        self.check(
            unsafe { (self.hip_mem_get_info)(&mut free, &mut total) },
            "hipMemGetInfo",
        )?;
        Ok((free, total))
    }

    pub fn query_device(&self, dev: i32) -> Result<DeviceInfo, String> {
        self.set_device(dev)?;
        let device = match &self.ops {
            RuntimeOps::Hip(_) => dev,
            RuntimeOps::Cuda(cu) => self.cuda_device(cu, dev)?,
        };
        let mut buf = [0u8; 256];
        self.check(
            unsafe {
                (self.hip_device_get_name)(
                    buf.as_mut_ptr() as *mut c_char,
                    buf.len() as c_int,
                    device,
                )
            },
            "hipDeviceGetName",
        )?;
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let name = String::from_utf8_lossy(&buf[..end]).trim().to_string();
        let (free_bytes, total_bytes) = self.mem_info()?;
        Ok(DeviceInfo {
            backend: self.backend,
            device_id: dev,
            name,
            compute_major: self.device_attr(dev, HIP_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR)?,
            compute_minor: self.device_attr(dev, HIP_DEV_ATTR_COMPUTE_CAPABILITY_MINOR)?,
            cu_count: self.device_attr(dev, HIP_DEV_ATTR_MULTIPROCESSOR_COUNT)?,
            warp_size: self.device_attr(dev, HIP_DEV_ATTR_WARP_SIZE)?,
            max_lds_bytes: self.device_attr(dev, HIP_DEV_ATTR_MAX_SHARED_MEM_PER_BLOCK)?,
            clock_khz: self.device_attr(dev, HIP_DEV_ATTR_CLOCK_RATE)?,
            mem_clock_khz: self.device_attr(dev, HIP_DEV_ATTR_MEMORY_CLOCK_RATE)?,
            free_bytes,
            total_bytes,
        })
    }

    pub fn alloc_raw(&self, bytes: usize) -> Result<*mut c_void, String> {
        let alloc_bytes = bytes.max(1);
        match &self.ops {
            RuntimeOps::Hip(hip) => {
                let mut ptr = std::ptr::null_mut();
                self.check(
                    unsafe { (hip.hip_malloc)(&mut ptr, alloc_bytes) },
                    "hipMalloc",
                )?;
                Ok(ptr)
            }
            RuntimeOps::Cuda(cu) => {
                self.current_context()?;
                let mut addr = 0;
                self.check(
                    unsafe { (cu.alloc)(&mut addr, alloc_bytes) },
                    "cuMemAlloc_v2",
                )?;
                Ok(addr as *mut c_void)
            }
        }
    }

    /// Free a device allocation returned by [`Self::alloc_raw`].
    ///
    /// # Safety
    /// `ptr` must be null or a valid live pointer from this runtime not already freed.
    pub unsafe fn free_raw(&self, ptr: *mut c_void) {
        if !ptr.is_null() && self.current_context().is_ok() {
            unsafe {
                match &self.ops {
                    RuntimeOps::Hip(hip) => (hip.hip_free)(ptr),
                    RuntimeOps::Cuda(cu) => (cu.free)(ptr as u64),
                }
            };
        }
    }

    /// Synchronous memory copy between host and/or device memory.
    ///
    /// # Safety
    /// `dst` and `src` must be valid for `bytes` under `kind`.
    pub unsafe fn memcpy_raw(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: HipMemcpyKind,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        self.current_context()?;
        self.check(
            unsafe {
                match &self.ops {
                    RuntimeOps::Hip(hip) => (hip.hip_memcpy)(dst, src, bytes, kind as c_int),
                    RuntimeOps::Cuda(cu) => cu.memcpy(dst, src, bytes, kind, None),
                }
            },
            "hipMemcpy",
        )
    }

    /// Asynchronous memory copy queued on `stream`.
    ///
    /// # Safety
    /// `dst`, `src`, and `stream` must remain valid until `stream` completes the copy.
    pub unsafe fn memcpy_async_raw(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: HipMemcpyKind,
        stream: HipStreamHandle,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        self.current_context()?;
        self.check(
            unsafe {
                match &self.ops {
                    RuntimeOps::Hip(hip) => {
                        (hip.hip_memcpy_async)(dst, src, bytes, kind as c_int, stream)
                    }
                    RuntimeOps::Cuda(cu) => cu.memcpy(dst, src, bytes, kind, Some(stream)),
                }
            },
            "hipMemcpyAsync",
        )
    }

    /// Asynchronous byte memset queued on `stream`.
    ///
    /// # Safety
    /// `dst` must be a valid device pointer for at least `bytes` bytes and `stream` must be valid.
    pub unsafe fn memset_async_raw(
        &self,
        dst: *mut c_void,
        value: u8,
        bytes: usize,
        stream: HipStreamHandle,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        self.current_context()?;
        self.check(
            unsafe {
                match &self.ops {
                    RuntimeOps::Hip(hip) => {
                        (hip.hip_memset_async)(dst, value as c_int, bytes, stream)
                    }
                    RuntimeOps::Cuda(cu) => (cu.memset)(dst as u64, value, bytes, stream),
                }
            },
            "hipMemsetAsync",
        )
    }

    pub fn create_stream(self: &Arc<Self>) -> Result<HipStream, String> {
        let binding = self.binding()?;
        let mut raw: HipStreamHandle = std::ptr::null_mut();
        self.check(
            unsafe {
                match &self.ops {
                    RuntimeOps::Hip(hip) => (hip.hip_stream_create)(&mut raw),
                    RuntimeOps::Cuda(cu) => (cu.stream_create)(&mut raw, 0),
                }
            },
            "hipStreamCreate",
        )?;
        Ok(HipStream { binding, raw })
    }

    pub fn create_event(self: &Arc<Self>) -> Result<HipEvent, String> {
        let binding = self.binding()?;
        let mut raw: HipEventHandle = std::ptr::null_mut();
        self.check(
            unsafe {
                match &self.ops {
                    RuntimeOps::Hip(hip) => (hip.hip_event_create)(&mut raw),
                    RuntimeOps::Cuda(cu) => (cu.event_create)(&mut raw, 0),
                }
            },
            "hipEventCreate",
        )?;
        Ok(HipEvent { binding, raw })
    }

    pub fn load_module_data(self: &Arc<Self>, hsaco: &[u8]) -> Result<HipModule, String> {
        if hsaco.is_empty() {
            return Err("cannot load empty HSACO image".to_string());
        }
        if self.backend == GpuBackend::Cuda && hsaco.last() != Some(&0) {
            return Err("CUDA PTX must be NUL-terminated".into());
        }
        let binding = self.binding()?;
        let mut raw: HipModuleHandle = std::ptr::null_mut();
        self.check(
            unsafe {
                match &self.ops {
                    RuntimeOps::Hip(hip) => {
                        (hip.hip_module_load_data)(&mut raw, hsaco.as_ptr() as *const c_void)
                    }
                    RuntimeOps::Cuda(cu) => match cu.module_load {
                        ModuleLoad::Ex(f) => f(
                            &mut raw,
                            hsaco.as_ptr().cast(),
                            0,
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                        ),
                        ModuleLoad::Basic(f) => f(&mut raw, hsaco.as_ptr().cast()),
                    },
                }
            },
            "hipModuleLoadData",
        )?;
        Ok(HipModule {
            inner: Arc::new(ModuleInner { binding, raw }),
        })
    }

    pub fn alloc<T>(self: &Arc<Self>, len: usize) -> Result<HipBuffer<T>, String> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| "buffer size overflow".to_string())?;
        let binding = self.binding()?;
        let ptr = self.alloc_raw(bytes)? as *mut T;
        Ok(HipBuffer {
            binding,
            ptr,
            len,
            _marker: PhantomData,
        })
    }
}

// Resource operations must use the context that created the resource,
// even after set_device or a move to a different host thread.
#[derive(Clone)]
pub(crate) struct RuntimeBinding {
    hip: Arc<HipRuntime>,
    context: Option<CuContext>,
}

impl RuntimeBinding {
    pub(crate) fn bind_stream(&self, stream: &HipStream) -> Result<&HipRuntime, String> {
        if self.context != stream.binding.context {
            return Err("stream and resource belong to different GPU contexts".into());
        }
        self.bind()
    }

    pub(crate) fn bind(&self) -> Result<&HipRuntime, String> {
        if let (RuntimeOps::Cuda(cu), Some(ctx)) = (&self.hip.ops, self.context) {
            let mut current = std::ptr::null_mut();
            self.hip
                .check(unsafe { (cu.get_current)(&mut current) }, "cuCtxGetCurrent")?;
            if current != ctx.0 {
                self.hip
                    .check(unsafe { (cu.set_current)(ctx.0) }, "cuCtxSetCurrent")?;
            }
        }
        Ok(&self.hip)
    }
}

pub struct HipStream {
    binding: RuntimeBinding,
    raw: HipStreamHandle,
}

impl HipStream {
    pub fn raw(&self) -> HipStreamHandle {
        self.raw
    }

    pub fn synchronize(&self) -> Result<(), String> {
        let hip = self.binding.bind()?;
        hip.check(
            unsafe { (hip.hip_stream_synchronize)(self.raw) },
            "hipStreamSynchronize",
        )
    }

    pub fn begin_capture(&self, mode: HipStreamCaptureMode) -> Result<(), String> {
        let hip = self.binding.bind()?;
        hip.check(
            unsafe { (hip.hip_stream_begin_capture)(self.raw, mode as c_int) },
            "hipStreamBeginCapture",
        )
    }

    pub fn end_capture(&self) -> Result<HipGraph, String> {
        let mut graph: HipGraphHandle = std::ptr::null_mut();
        let hip = self.binding.bind()?;
        hip.check(
            unsafe { (hip.hip_stream_end_capture)(self.raw, &mut graph) },
            "hipStreamEndCapture",
        )?;
        Ok(HipGraph {
            binding: self.binding.clone(),
            raw: graph,
        })
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(hip) = self.binding.bind()
        {
            unsafe {
                let _ = (hip.hip_stream_destroy)(self.raw);
            }
        }
    }
}

pub struct HipEvent {
    binding: RuntimeBinding,
    raw: HipEventHandle,
}

impl HipEvent {
    pub fn record(&self, stream: &HipStream) -> Result<(), String> {
        let hip = self.binding.bind_stream(stream)?;
        hip.check(
            unsafe { (hip.hip_event_record)(self.raw, stream.raw()) },
            "hipEventRecord",
        )
    }

    pub fn synchronize(&self) -> Result<(), String> {
        let hip = self.binding.bind()?;
        hip.check(
            unsafe { (hip.hip_event_synchronize)(self.raw) },
            "hipEventSynchronize",
        )
    }

    pub fn elapsed_ms_since(&self, start: &HipEvent) -> Result<f32, String> {
        let mut ms = 0.0f32;
        let hip = self.binding.bind()?;
        hip.check(
            unsafe { (hip.hip_event_elapsed_time)(&mut ms, start.raw, self.raw) },
            "hipEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for HipEvent {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(hip) = self.binding.bind()
        {
            unsafe {
                let _ = (hip.hip_event_destroy)(self.raw);
            }
        }
    }
}

pub struct HipGraph {
    binding: RuntimeBinding,
    raw: HipGraphHandle,
}

impl HipGraph {
    pub fn instantiate(&self) -> Result<HipGraphExec, String> {
        let mut exec: HipGraphExecHandle = std::ptr::null_mut();
        let hip = self.binding.bind()?;
        hip.check(
            unsafe {
                let legacy = |f: FnHipGraphInstantiate, out: &mut HipGraphExecHandle| {
                    f(out, self.raw, std::ptr::null_mut(), std::ptr::null_mut(), 0)
                };
                match &hip.ops {
                    RuntimeOps::Hip(hip) => legacy(hip.hip_graph_instantiate, &mut exec),
                    RuntimeOps::Cuda(cu) => match cu.graph_instantiate {
                        GraphInstantiate::Flags(f) => f(&mut exec, self.raw, 0),
                        GraphInstantiate::Legacy(f) => legacy(f, &mut exec),
                    },
                }
            },
            "hipGraphInstantiate",
        )?;
        Ok(HipGraphExec {
            binding: self.binding.clone(),
            raw: exec,
        })
    }
}

impl Drop for HipGraph {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(hip) = self.binding.bind()
        {
            unsafe {
                let _ = (hip.hip_graph_destroy)(self.raw);
            }
        }
    }
}

pub struct HipGraphExec {
    binding: RuntimeBinding,
    raw: HipGraphExecHandle,
}

impl HipGraphExec {
    pub fn launch(&self, stream: &HipStream) -> Result<(), String> {
        let hip = self.binding.bind_stream(stream)?;
        hip.check(
            unsafe { (hip.hip_graph_launch)(self.raw, stream.raw()) },
            "hipGraphLaunch",
        )
    }
}

impl Drop for HipGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(hip) = self.binding.bind()
        {
            unsafe {
                let _ = (hip.hip_graph_exec_destroy)(self.raw);
            }
        }
    }
}

pub struct HipModule {
    inner: Arc<ModuleInner>,
}

struct ModuleInner {
    binding: RuntimeBinding,
    raw: HipModuleHandle,
}

unsafe impl Send for ModuleInner {}
unsafe impl Sync for ModuleInner {}

impl HipModule {
    pub fn load_data(rt: &Arc<HipRuntime>, image: &[u8]) -> Result<Self, String> {
        rt.load_module_data(image)
    }

    pub fn function(&self, name: &str) -> Result<HipFunction, String> {
        let cstr = CString::new(name).map_err(|e| format!("invalid kernel name {name}: {e}"))?;
        let mut func: HipFunctionHandle = std::ptr::null_mut();
        let hip = self.inner.binding.bind()?;
        hip.check(
            unsafe { (hip.hip_module_get_function)(&mut func, self.inner.raw, cstr.as_ptr()) },
            &format!("hipModuleGetFunction({name})"),
        )?;
        Ok(HipFunction {
            module: Arc::clone(&self.inner),
            raw: func,
        })
    }
}

impl Drop for ModuleInner {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(hip) = self.binding.bind()
        {
            unsafe {
                let _ = (hip.hip_module_unload)(self.raw);
            }
        }
    }
}

#[derive(Clone)]
pub struct HipFunction {
    module: Arc<ModuleInner>,
    raw: HipFunctionHandle,
}

unsafe impl Send for HipFunction {}
unsafe impl Sync for HipFunction {}

impl HipFunction {
    /// Launch a compiled kernel on `stream`.
    ///
    /// # Safety
    /// `params` must point to valid kernel argument pointers matching the exact C ABI of the kernel.
    pub unsafe fn launch(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        stream: &HipStream,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let hip = self.module.binding.bind_stream(stream)?;
        hip.check(
            unsafe {
                (hip.hip_module_launch_kernel)(
                    self.raw,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared_mem_bytes,
                    stream.raw(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "hipModuleLaunchKernel",
        )
    }
}

pub struct HipBuffer<T> {
    binding: RuntimeBinding,
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T> HipBuffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn nbytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    pub fn as_void_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    pub fn as_mut_void_ptr(&mut self) -> *mut c_void {
        self.ptr as *mut c_void
    }

    pub fn zero_async(&mut self, stream: &HipStream) -> Result<(), String> {
        let hip = self.binding.bind_stream(stream)?;
        unsafe { hip.memset_async_raw(self.ptr as *mut c_void, 0, self.nbytes(), stream.raw()) }
    }

    pub fn copy_from_host(&mut self, src: &[T]) -> Result<(), String>
    where
        T: Copy,
    {
        if src.len() != self.len {
            return Err(format!(
                "copy_from_host length mismatch: src={} dst={}",
                src.len(),
                self.len
            ));
        }
        let hip = self.binding.bind()?;
        unsafe {
            hip.memcpy_raw(
                self.ptr as *mut c_void,
                src.as_ptr() as *const c_void,
                self.nbytes(),
                HipMemcpyKind::HostToDevice,
            )
        }
    }

    pub fn copy_to_host(&self, dst: &mut [T]) -> Result<(), String>
    where
        T: Copy,
    {
        if dst.len() != self.len {
            return Err(format!(
                "copy_to_host length mismatch: src={} dst={}",
                self.len,
                dst.len()
            ));
        }
        let hip = self.binding.bind()?;
        unsafe {
            hip.memcpy_raw(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr as *const c_void,
                self.nbytes(),
                HipMemcpyKind::DeviceToHost,
            )
        }
    }

    /// Queue a transfer. Keep the source slice alive and unchanged until the stream completes.
    pub fn copy_from_host_async(&mut self, src: &[T], stream: &HipStream) -> Result<(), String>
    where
        T: Copy + 'static,
    {
        if src.len() != self.len {
            return Err(format!(
                "copy_from_host_async length mismatch: src={} dst={}",
                src.len(),
                self.len
            ));
        }
        let hip = self.binding.bind_stream(stream)?;
        unsafe {
            hip.memcpy_async_raw(
                self.ptr as *mut c_void,
                src.as_ptr() as *const c_void,
                self.nbytes(),
                HipMemcpyKind::HostToDevice,
                stream.raw(),
            )
        }
    }

    pub fn copy_from_device_async(
        &mut self,
        src: &HipBuffer<T>,
        stream: &HipStream,
    ) -> Result<(), String>
    where
        T: Copy + 'static,
    {
        if src.len != self.len {
            return Err(format!(
                "copy_from_device_async length mismatch: src={} dst={}",
                src.len, self.len
            ));
        }
        let hip = self.binding.bind_stream(stream)?;
        unsafe {
            hip.memcpy_async_raw(
                self.ptr as *mut c_void,
                src.ptr as *const c_void,
                self.nbytes(),
                HipMemcpyKind::DeviceToDevice,
                stream.raw(),
            )
        }
    }
}

impl<T> Drop for HipBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null()
            && let Ok(hip) = self.binding.bind()
        {
            unsafe { hip.free_raw(self.ptr as *mut c_void) };
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn architecture_names() {
        let mut info = DeviceInfo {
            backend: GpuBackend::Hip,
            device_id: 0,
            name: String::new(),
            compute_major: 11,
            compute_minor: 0,
            cu_count: 0,
            warp_size: 32,
            max_lds_bytes: 0,
            clock_khz: 0,
            mem_clock_khz: 0,
            free_bytes: 0,
            total_bytes: 0,
        };
        assert_eq!(info.arch_string(), "gfx1100");
        info.compute_minor = 10;
        assert_eq!(info.arch_string(), "gfx110a");
        info.backend = GpuBackend::Cuda;
        info.compute_minor = 0;
        for (major, name) in [(9, "sm_90"), (12, "sm_120")] {
            info.compute_major = major;
            assert_eq!(info.arch_string(), name);
        }
    }

    #[test]
    fn hip_attribute_ids_are_translated_only_for_cuda() {
        for (hip, cuda) in [
            (74, 8),
            (87, 10),
            (5, 13),
            (63, 16),
            (60, 36),
            (23, 75),
            (61, 76),
        ] {
            assert_eq!(cuda_attribute(hip), Ok(cuda));
        }
        assert!(cuda_attribute(-1).is_err());
    }
}
