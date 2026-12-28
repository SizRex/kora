//! Native ROCm HIP runtime FFI wrapper with RAII streams, buffers, modules, events, and graphs.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::path::Path;
use std::sync::Arc;

use crate::dynlib::DynLib;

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

pub struct HipRuntime {
    _lib: DynLib,
    hip_init: FnHipInit,
    hip_get_device_count: FnHipGetDeviceCount,
    hip_set_device: FnHipSetDevice,
    hip_device_get_name: FnHipDeviceGetName,
    hip_device_get_attribute: FnHipDeviceGetAttribute,
    hip_mem_get_info: FnHipMemGetInfo,
    hip_malloc: FnHipMalloc,
    hip_free: FnHipFree,
    hip_memcpy: FnHipMemcpy,
    hip_memcpy_async: FnHipMemcpyAsync,
    hip_memset_async: FnHipMemsetAsync,
    hip_stream_create: FnHipStreamCreate,
    hip_stream_destroy: FnHipStreamDestroy,
    hip_stream_synchronize: FnHipStreamSynchronize,
    hip_event_create: FnHipEventCreate,
    hip_event_destroy: FnHipEventDestroy,
    hip_event_record: FnHipEventRecord,
    hip_event_synchronize: FnHipEventSynchronize,
    hip_event_elapsed_time: FnHipEventElapsedTime,
    hip_stream_begin_capture: FnHipStreamBeginCapture,
    hip_stream_end_capture: FnHipStreamEndCapture,
    hip_graph_instantiate: FnHipGraphInstantiate,
    hip_graph_launch: FnHipGraphLaunch,
    hip_graph_destroy: FnHipGraphDestroy,
    hip_graph_exec_destroy: FnHipGraphExecDestroy,
    hip_module_load_data: FnHipModuleLoadData,
    hip_module_unload: FnHipModuleUnload,
    hip_module_get_function: FnHipModuleGetFunction,
    hip_module_launch_kernel: FnHipModuleLaunchKernel,
    hip_get_error_string: FnHipGetErrorString,
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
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

impl HipRuntime {
    pub fn load(path: &Path) -> Result<Arc<Self>, String> {
        let lib = DynLib::open(path)?;
        let rt = unsafe {
            Self {
                hip_init: lib.get_fn("hipInit")?,
                hip_get_device_count: lib.get_fn("hipGetDeviceCount")?,
                hip_set_device: lib.get_fn("hipSetDevice")?,
                hip_device_get_name: lib.get_fn("hipDeviceGetName")?,
                hip_device_get_attribute: lib.get_fn("hipDeviceGetAttribute")?,
                hip_mem_get_info: lib.get_fn("hipMemGetInfo")?,
                hip_malloc: lib.get_fn("hipMalloc")?,
                hip_free: lib.get_fn("hipFree")?,
                hip_memcpy: lib.get_fn("hipMemcpy")?,
                hip_memcpy_async: lib.get_fn("hipMemcpyAsync")?,
                hip_memset_async: lib.get_fn("hipMemsetAsync")?,
                hip_stream_create: lib.get_fn("hipStreamCreate")?,
                hip_stream_destroy: lib.get_fn("hipStreamDestroy")?,
                hip_stream_synchronize: lib.get_fn("hipStreamSynchronize")?,
                hip_event_create: lib.get_fn("hipEventCreate")?,
                hip_event_destroy: lib.get_fn("hipEventDestroy")?,
                hip_event_record: lib.get_fn("hipEventRecord")?,
                hip_event_synchronize: lib.get_fn("hipEventSynchronize")?,
                hip_event_elapsed_time: lib.get_fn("hipEventElapsedTime")?,
                hip_stream_begin_capture: lib.get_fn("hipStreamBeginCapture")?,
                hip_stream_end_capture: lib.get_fn("hipStreamEndCapture")?,
                hip_graph_instantiate: lib.get_fn("hipGraphInstantiate")?,
                hip_graph_launch: lib.get_fn("hipGraphLaunch")?,
                hip_graph_destroy: lib.get_fn("hipGraphDestroy")?,
                hip_graph_exec_destroy: lib.get_fn("hipGraphExecDestroy")?,
                hip_module_load_data: lib.get_fn("hipModuleLoadData")?,
                hip_module_unload: lib.get_fn("hipModuleUnload")?,
                hip_module_get_function: lib.get_fn("hipModuleGetFunction")?,
                hip_module_launch_kernel: lib.get_fn("hipModuleLaunchKernel")?,
                hip_get_error_string: lib.get_fn("hipGetErrorString")?,
                _lib: lib,
            }
        };
        rt.check(unsafe { (rt.hip_init)(0) }, "hipInit")?;
        Ok(Arc::new(rt))
    }

    pub fn check(&self, err: HipError, op: &str) -> Result<(), String> {
        if err == HIP_SUCCESS {
            Ok(())
        } else {
            let msg = unsafe {
                let p = (self.hip_get_error_string)(err);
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
        self.check(unsafe { (self.hip_set_device)(dev) }, "hipSetDevice")
    }

    pub fn device_attr(&self, dev: i32, attr: c_int) -> Result<i32, String> {
        let mut val = 0;
        self.check(
            unsafe { (self.hip_device_get_attribute)(&mut val, attr, dev) },
            "hipDeviceGetAttribute",
        )?;
        Ok(val)
    }

    pub fn mem_info(&self) -> Result<(usize, usize), String> {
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
        let mut buf = [0u8; 256];
        self.check(
            unsafe {
                (self.hip_device_get_name)(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, dev)
            },
            "hipDeviceGetName",
        )?;
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let name = String::from_utf8_lossy(&buf[..end]).trim().to_string();
        let (free_bytes, total_bytes) = self.mem_info()?;
        Ok(DeviceInfo {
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
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let alloc_bytes = bytes.max(1);
        self.check(
            unsafe { (self.hip_malloc)(&mut ptr, alloc_bytes) },
            "hipMalloc",
        )?;
        Ok(ptr)
    }

    /// Free a device allocation returned by [`Self::alloc_raw`].
    ///
    /// # Safety
    /// `ptr` must be null or a valid live pointer from `hipMalloc` not already freed.
    pub unsafe fn free_raw(&self, ptr: *mut c_void) {
        if !ptr.is_null() {
            let _ = unsafe { (self.hip_free)(ptr) };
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
        self.check(
            unsafe { (self.hip_memcpy)(dst, src, bytes, kind as c_int) },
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
        self.check(
            unsafe { (self.hip_memcpy_async)(dst, src, bytes, kind as c_int, stream) },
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
        self.check(
            unsafe { (self.hip_memset_async)(dst, value as c_int, bytes, stream) },
            "hipMemsetAsync",
        )
    }

    pub fn create_stream(self: &Arc<Self>) -> Result<HipStream, String> {
        let mut raw: HipStreamHandle = std::ptr::null_mut();
        self.check(
            unsafe { (self.hip_stream_create)(&mut raw) },
            "hipStreamCreate",
        )?;
        Ok(HipStream {
            hip: Arc::clone(self),
            raw,
        })
    }

    pub fn create_event(self: &Arc<Self>) -> Result<HipEvent, String> {
        let mut raw: HipEventHandle = std::ptr::null_mut();
        self.check(
            unsafe { (self.hip_event_create)(&mut raw) },
            "hipEventCreate",
        )?;
        Ok(HipEvent {
            hip: Arc::clone(self),
            raw,
        })
    }

    pub fn load_module_data(self: &Arc<Self>, hsaco: &[u8]) -> Result<HipModule, String> {
        if hsaco.is_empty() {
            return Err("cannot load empty HSACO image".to_string());
        }
        let mut raw: HipModuleHandle = std::ptr::null_mut();
        self.check(
            unsafe { (self.hip_module_load_data)(&mut raw, hsaco.as_ptr() as *const c_void) },
            "hipModuleLoadData",
        )?;
        Ok(HipModule {
            hip: Arc::clone(self),
            raw,
        })
    }

    pub fn alloc<T>(self: &Arc<Self>, len: usize) -> Result<HipBuffer<T>, String> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| "buffer size overflow".to_string())?;
        let ptr = self.alloc_raw(bytes)? as *mut T;
        Ok(HipBuffer {
            hip: Arc::clone(self),
            ptr,
            len,
            _marker: PhantomData,
        })
    }
}

pub struct HipStream {
    hip: Arc<HipRuntime>,
    raw: HipStreamHandle,
}

impl HipStream {
    pub fn raw(&self) -> HipStreamHandle {
        self.raw
    }

    pub fn synchronize(&self) -> Result<(), String> {
        self.hip.check(
            unsafe { (self.hip.hip_stream_synchronize)(self.raw) },
            "hipStreamSynchronize",
        )
    }

    pub fn begin_capture(&self, mode: HipStreamCaptureMode) -> Result<(), String> {
        self.hip.check(
            unsafe { (self.hip.hip_stream_begin_capture)(self.raw, mode as c_int) },
            "hipStreamBeginCapture",
        )
    }

    pub fn end_capture(&self) -> Result<HipGraph, String> {
        let mut graph: HipGraphHandle = std::ptr::null_mut();
        self.hip.check(
            unsafe { (self.hip.hip_stream_end_capture)(self.raw, &mut graph) },
            "hipStreamEndCapture",
        )?;
        Ok(HipGraph {
            hip: Arc::clone(&self.hip),
            raw: graph,
        })
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.hip.hip_stream_destroy)(self.raw);
            }
        }
    }
}

pub struct HipEvent {
    hip: Arc<HipRuntime>,
    raw: HipEventHandle,
}

impl HipEvent {
    pub fn record(&self, stream: &HipStream) -> Result<(), String> {
        self.hip.check(
            unsafe { (self.hip.hip_event_record)(self.raw, stream.raw()) },
            "hipEventRecord",
        )
    }

    pub fn synchronize(&self) -> Result<(), String> {
        self.hip.check(
            unsafe { (self.hip.hip_event_synchronize)(self.raw) },
            "hipEventSynchronize",
        )
    }

    pub fn elapsed_ms_since(&self, start: &HipEvent) -> Result<f32, String> {
        let mut ms = 0.0f32;
        self.hip.check(
            unsafe { (self.hip.hip_event_elapsed_time)(&mut ms, start.raw, self.raw) },
            "hipEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for HipEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.hip.hip_event_destroy)(self.raw);
            }
        }
    }
}

pub struct HipGraph {
    hip: Arc<HipRuntime>,
    raw: HipGraphHandle,
}

impl HipGraph {
    pub fn instantiate(&self) -> Result<HipGraphExec, String> {
        let mut exec: HipGraphExecHandle = std::ptr::null_mut();
        self.hip.check(
            unsafe {
                (self.hip.hip_graph_instantiate)(
                    &mut exec,
                    self.raw,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                )
            },
            "hipGraphInstantiate",
        )?;
        Ok(HipGraphExec {
            hip: Arc::clone(&self.hip),
            raw: exec,
        })
    }
}

impl Drop for HipGraph {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.hip.hip_graph_destroy)(self.raw);
            }
        }
    }
}

pub struct HipGraphExec {
    hip: Arc<HipRuntime>,
    raw: HipGraphExecHandle,
}

impl HipGraphExec {
    pub fn launch(&self, stream: &HipStream) -> Result<(), String> {
        self.hip.check(
            unsafe { (self.hip.hip_graph_launch)(self.raw, stream.raw()) },
            "hipGraphLaunch",
        )
    }
}

impl Drop for HipGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.hip.hip_graph_exec_destroy)(self.raw);
            }
        }
    }
}

pub struct HipModule {
    hip: Arc<HipRuntime>,
    raw: HipModuleHandle,
}

unsafe impl Send for HipModule {}
unsafe impl Sync for HipModule {}

impl HipModule {
    pub fn function(&self, name: &str) -> Result<HipFunction, String> {
        let cstr = CString::new(name).map_err(|e| format!("invalid kernel name {name}: {e}"))?;
        let mut func: HipFunctionHandle = std::ptr::null_mut();
        self.hip.check(
            unsafe { (self.hip.hip_module_get_function)(&mut func, self.raw, cstr.as_ptr()) },
            &format!("hipModuleGetFunction({name})"),
        )?;
        Ok(HipFunction {
            hip: Arc::clone(&self.hip),
            raw: func,
        })
    }
}

impl Drop for HipModule {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.hip.hip_module_unload)(self.raw);
            }
        }
    }
}

#[derive(Clone)]
pub struct HipFunction {
    hip: Arc<HipRuntime>,
    raw: HipFunctionHandle,
}

unsafe impl Send for HipFunction {}
unsafe impl Sync for HipFunction {}

impl HipFunction {
    /// Launch a compiled HIP kernel on `stream`.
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
        self.hip.check(
            unsafe {
                (self.hip.hip_module_launch_kernel)(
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
    hip: Arc<HipRuntime>,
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
        unsafe {
            self.hip
                .memset_async_raw(self.ptr as *mut c_void, 0, self.nbytes(), stream.raw())
        }
    }

    pub fn copy_from_host(&mut self, src: &[T]) -> Result<(), String> {
        if src.len() != self.len {
            return Err(format!(
                "copy_from_host length mismatch: src={} dst={}",
                src.len(),
                self.len
            ));
        }
        unsafe {
            self.hip.memcpy_raw(
                self.ptr as *mut c_void,
                src.as_ptr() as *const c_void,
                self.nbytes(),
                HipMemcpyKind::HostToDevice,
            )
        }
    }

    pub fn copy_to_host(&self, dst: &mut [T]) -> Result<(), String> {
        if dst.len() != self.len {
            return Err(format!(
                "copy_to_host length mismatch: src={} dst={}",
                self.len,
                dst.len()
            ));
        }
        unsafe {
            self.hip.memcpy_raw(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr as *const c_void,
                self.nbytes(),
                HipMemcpyKind::DeviceToHost,
            )
        }
    }

    pub fn copy_from_host_async(&mut self, src: &[T], stream: &HipStream) -> Result<(), String> {
        if src.len() != self.len {
            return Err(format!(
                "copy_from_host_async length mismatch: src={} dst={}",
                src.len(),
                self.len
            ));
        }
        unsafe {
            self.hip.memcpy_async_raw(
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
    ) -> Result<(), String> {
        if src.len != self.len {
            return Err(format!(
                "copy_from_device_async length mismatch: src={} dst={}",
                src.len, self.len
            ));
        }
        unsafe {
            self.hip.memcpy_async_raw(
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
        if !self.ptr.is_null() {
            unsafe { self.hip.free_raw(self.ptr as *mut c_void) };
        }
    }
}
