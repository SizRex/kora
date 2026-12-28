//! Static 256-byte aligned GPU arena for zero-allocation HIP Graph capture.

use std::ffi::c_void;
use std::sync::Arc;

use crate::hip::HipRuntime;

const ALIGN_BYTES: usize = 256;

fn align_up(n: usize) -> usize {
    (n + (ALIGN_BYTES - 1)) & !(ALIGN_BYTES - 1)
}

#[derive(Debug, Clone, Copy)]
pub struct DeviceSlice {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

/// Pre-allocated contiguous device memory slab with O(1) bump sub-allocation and mark/reset.
/// Guarantees fixed device addresses across training steps for `hipGraphExec_t` replay.
pub struct GpuArena {
    hip: Arc<HipRuntime>,
    base: *mut u8,
    capacity: usize,
    offset: usize,
    peak: usize,
}

impl GpuArena {
    pub fn new(hip: &Arc<HipRuntime>, capacity_bytes: usize) -> Result<Self, String> {
        let cap = align_up(capacity_bytes.max(ALIGN_BYTES));
        let base = hip.alloc_raw(cap)? as *mut u8;
        Ok(Self {
            hip: Arc::clone(hip),
            base,
            capacity: cap,
            offset: 0,
            peak: 0,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn used(&self) -> usize {
        self.offset
    }

    pub fn peak(&self) -> usize {
        self.peak
    }

    pub fn mark(&self) -> usize {
        self.offset
    }

    pub fn reset(&mut self, mark: usize) {
        debug_assert!(mark <= self.offset);
        self.offset = mark;
    }

    pub fn alloc_bytes(&mut self, bytes: usize) -> Result<DeviceSlice, String> {
        let sz = align_up(bytes.max(1));
        let end = self
            .offset
            .checked_add(sz)
            .ok_or_else(|| "GpuArena offset overflow".to_string())?;
        if end > self.capacity {
            return Err(format!(
                "GpuArena out of memory: requested {} bytes at offset {} / capacity {}",
                sz, self.offset, self.capacity
            ));
        }
        let ptr = unsafe { self.base.add(self.offset) as *mut c_void };
        self.offset = end;
        if end > self.peak {
            self.peak = end;
        }
        Ok(DeviceSlice { ptr, bytes })
    }
}

impl Drop for GpuArena {
    fn drop(&mut self) {
        if !self.base.is_null() {
            unsafe { self.hip.free_raw(self.base as *mut c_void) };
        }
    }
}
