//! Bench-only accounting. The allocation-check feature includes worker threads.
use kora_rs_v27::Timings;
use serde_json::{Value, json};
use std::time::Duration;

#[cfg(feature = "allocation-check")]
mod counted {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering};
    pub static COUNT: AtomicUsize = AtomicUsize::new(0);
    struct Counting;
    #[global_allocator]
    static ALLOC: Counting = Counting;
    // SAFETY: all allocations and frees are forwarded to System unchanged.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            COUNT.fetch_add(1, Ordering::Relaxed);
            unsafe { System.alloc(layout) }
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            COUNT.fetch_add(1, Ordering::Relaxed);
            unsafe { System.alloc_zeroed(layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            COUNT.fetch_add(1, Ordering::Relaxed);
            unsafe { System.realloc(ptr, layout, size) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe {
                System.dealloc(ptr, layout);
            }
        }
    }
}

pub fn allocations() -> usize {
    #[cfg(feature = "allocation-check")]
    {
        counted::COUNT.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(feature = "allocation-check"))]
    {
        0
    }
}

#[cfg(windows)]
pub fn peak_rss() -> Option<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        page_faults: u32,
        peak_working_set: usize,
        rest: [usize; 7],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            info: *mut Counters,
            size: u32,
        ) -> i32;
    }
    let size = std::mem::size_of::<Counters>() as u32;
    let mut counters = Counters {
        size,
        ..Counters::default()
    };
    // SAFETY: the OS writes at most size bytes to this PROCESS_MEMORY_COUNTERS.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) };
    (ok != 0).then_some(counters.peak_working_set as u64)
}

#[cfg(target_os = "linux")]
pub fn peak_rss() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kib = status
        .lines()
        .find(|line| line.starts_with("VmHWM:"))?
        .split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()?;
    Some(kib * 1024)
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn peak_rss() -> Option<u64> {
    None
}

pub fn breakdown(t: Timings, tokens: usize) -> Value {
    let ms = |d: Duration| d.as_secs_f64() * 1000. / tokens as f64;
    json!({
        "attention": ms(t.attention), "moe": ms(t.moe), "dense": ms(t.dense),
        "engram": ms(t.engram), "sembank": ms(t.semantic), "copydoc": ms(t.copy),
        "lm_head": ms(t.lm), "depth": ms(t.depth), "mtp": ms(t.draft)
    })
}

/// CPU-time snapshots bracket decode only. Windows reports FILETIME counters
/// in 100 ns units. System kernel time already includes idle time.
#[derive(Clone, Copy)]
pub struct CpuTimes {
    idle: u64,
    system: u64,
    process: u64,
}

#[cfg(windows)]
pub fn cpu_times() -> Option<CpuTimes> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetSystemTimes(idle: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
        fn GetProcessTimes(
            process: *mut std::ffi::c_void,
            created: *mut u64,
            exited: *mut u64,
            kernel: *mut u64,
            user: *mut u64,
        ) -> i32;
    }
    let (mut idle, mut kernel, mut user) = (0, 0, 0);
    let (mut created, mut exited, mut pk, mut pu) = (0, 0, 0, 0);
    // SAFETY: all FILETIME outputs point to separate, aligned 8-byte storage.
    unsafe {
        if GetSystemTimes(&mut idle, &mut kernel, &mut user) == 0
            || GetProcessTimes(
                GetCurrentProcess(),
                &mut created,
                &mut exited,
                &mut pk,
                &mut pu,
            ) == 0
        {
            return None;
        }
    }
    Some(CpuTimes {
        idle,
        system: kernel + user,
        process: pk + pu,
    })
}

#[cfg(not(windows))]
pub fn cpu_times() -> Option<CpuTimes> {
    None
}

pub fn background_load(a: Option<CpuTimes>, b: Option<CpuTimes>) -> Option<f64> {
    let (a, b) = (a?, b?);
    let total = b.system.checked_sub(a.system)?;
    let own = b.process.checked_sub(a.process)?;
    let idle = b.idle.checked_sub(a.idle)?;
    (total > 0).then(|| 100. * total.saturating_sub(idle + own) as f64 / total as f64)
}
