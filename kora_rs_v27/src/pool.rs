//! Synchronous row partitions with persistent workers. A submitted job borrows
//! the caller's stack until all workers acknowledge it, including on unwind.
use anyhow::{Result, ensure};
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{null_mut, without_provenance_mut};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::thread::{self, JoinHandle};

struct Job {
    addr: *const (),
    call: unsafe fn(*const (), usize),
}
const PARKED: *mut Job = without_provenance_mut(1);
const STOP: *mut Job = without_provenance_mut(2);

#[repr(align(128))]
#[derive(Default)]
struct Slot {
    pending: AtomicPtr<Job>,
    failed: AtomicBool,
}

fn worker(id: usize, slot: Arc<Slot>) {
    let mut spins = 0;
    loop {
        let job = slot.pending.load(Ordering::Acquire);
        if job == STOP {
            return;
        }
        if job.is_null() || job == PARKED {
            if spins < 50_000 {
                spins += 1;
                std::hint::spin_loop();
            } else if job == PARKED
                || slot
                    .pending
                    .compare_exchange(null_mut(), PARKED, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                thread::park();
            }
            continue;
        }
        spins = 0;
        // SAFETY: the submitter publishes a live Job and waits for our release
        // store before it can drop either the Job or the borrowed closure.
        let result = catch_unwind(AssertUnwindSafe(|| unsafe {
            ((*job).call)((*job).addr, id);
        }));
        slot.failed.store(result.is_err(), Ordering::Relaxed);
        slot.pending.store(null_mut(), Ordering::Release);
    }
}

struct Worker {
    slot: Arc<Slot>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    fn send(&self, job: *mut Job) {
        if self.slot.pending.swap(job, Ordering::AcqRel) == PARKED {
            self.thread.as_ref().unwrap().thread().unpark();
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.send(STOP);
        let _ = self.thread.take().unwrap().join();
    }
}

pub(crate) struct Pool {
    workers: Vec<Worker>,
}

impl Pool {
    pub fn new(threads: usize) -> Result<Self> {
        ensure!(
            (1..=64).contains(&threads),
            "threads must be between 1 and 64"
        );
        let mut workers = Vec::new();
        for id in 1..threads {
            let slot = Arc::new(Slot::default());
            let other = Arc::clone(&slot);
            let thread = thread::Builder::new()
                .name(format!("kora-{id}"))
                .spawn(move || worker(id, other))?;
            workers.push(Worker {
                slot,
                thread: Some(thread),
            });
        }
        Ok(Self { workers })
    }
    fn run<F: Fn(usize) + Sync>(&mut self, f: F) {
        unsafe fn call<F: Fn(usize) + Sync>(addr: *const (), id: usize) {
            // SAFETY: run creates the pointer from &F and keeps F alive.
            unsafe { (&*addr.cast::<F>())(id) }
        }
        let job = Job {
            addr: std::ptr::from_ref(&f).cast(),
            call: call::<F>,
        };
        let ptr = std::ptr::from_ref(&job).cast_mut();
        for w in &self.workers {
            w.send(ptr);
        }
        let local = catch_unwind(AssertUnwindSafe(|| f(0)));
        let mut failed = false;
        for w in &self.workers {
            while w.slot.pending.load(Ordering::Acquire) == ptr {
                std::hint::spin_loop();
            }
            failed |= w.slot.failed.load(Ordering::Relaxed);
        }
        if let Err(panic) = local {
            std::panic::resume_unwind(panic);
        }
        assert!(!failed, "matvec worker failed");
    }

    /// Assign complete output chunks and one reusable private scratch row to each worker.
    pub fn chunks<F>(
        &mut self,
        y: &mut [f32],
        width: usize,
        scratch: &mut [f32],
        parallel: bool,
        f: F,
    ) where
        F: Fn(usize, &mut [f32], &mut [f32]) + Sync,
    {
        assert!(width > 0 && y.len().is_multiple_of(width));
        let n = y.len() / width;
        let threads = if parallel { self.workers.len() + 1 } else { 1 };
        let stride = scratch.len() / threads;
        let out = OutPtr(y.as_mut_ptr());
        let tmp = OutPtr(scratch.as_mut_ptr());
        let visit = |id| {
            let lo = n * id / threads;
            let hi = n * (id + 1) / threads;
            if lo == hi {
                return;
            }
            let mut rows = Rows {
                base: out,
                lo: lo * width,
                hi: hi * width,
                width: n * width,
                lanes: 1,
                _borrow: PhantomData,
            };
            let mut pad = Rows {
                base: tmp,
                lo: id * stride,
                hi: (id + 1) * stride,
                width: stride * threads,
                lanes: 1,
                _borrow: PhantomData,
            };
            let [dst] = rows.lanes::<1>(0);
            let [buf] = pad.lanes::<1>(0);
            for (i, chunk) in dst.chunks_exact_mut(width).enumerate() {
                f(lo + i, chunk, buf);
            }
        };
        if threads == 1 {
            visit(0);
        } else {
            self.run(visit);
        }
    }

    /// Divide the output channels, keeping all batch lanes for a channel together.
    pub fn rows<F>(&mut self, y: &mut [f32], width: usize, parallel: bool, f: F)
    where
        F: Fn(&mut Rows<'_>) + Sync,
    {
        assert!(width > 0 && y.len().is_multiple_of(width));
        let lanes = y.len() / width;
        let threads = if parallel { self.workers.len() + 1 } else { 1 };
        let base = OutPtr(y.as_mut_ptr());
        let partition = |id| {
            let lo = width * id / threads;
            let hi = width * (id + 1) / threads;
            if lo != hi {
                f(&mut Rows {
                    base,
                    lo,
                    hi,
                    width,
                    lanes,
                    _borrow: PhantomData,
                });
            }
        };
        if threads == 1 {
            partition(0);
        } else {
            self.run(partition);
        }
    }
}

#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: rows assigns each worker a nonoverlapping interval in each output lane.
// The mutable borrow of the original slice spans the whole synchronous job.
unsafe impl Sync for OutPtr {}

pub(crate) struct Rows<'a> {
    base: OutPtr,
    lo: usize,
    hi: usize,
    width: usize,
    lanes: usize,
    _borrow: PhantomData<&'a mut [f32]>,
}

impl Rows<'_> {
    pub fn start(&self) -> usize {
        self.lo
    }
    pub fn lanes<const N: usize>(&mut self, first: usize) -> [&mut [f32]; N] {
        assert!(first <= self.lanes && N <= self.lanes - first);
        std::array::from_fn(|i| {
            // SAFETY: lanes are separated by width, and [lo,hi) is exclusive
            // to this worker. The result cannot outlive this mutable borrow.
            unsafe {
                std::slice::from_raw_parts_mut(
                    self.base.0.add((first + i) * self.width + self.lo),
                    self.hi - self.lo,
                )
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disjoint_rows_park_and_reuse() {
        let mut pool = Pool::new(4).unwrap();
        let mut y = [0.; 3 * 31];
        for i in 0..200 {
            if i == 30 {
                thread::sleep(std::time::Duration::from_millis(10));
            }
            pool.rows(&mut y, 31, true, |r| {
                let start = r.start();
                for (j, row) in r.lanes::<3>(0).iter_mut().enumerate() {
                    for (k, x) in row.iter_mut().enumerate() {
                        *x += (j * 31 + start + k) as f32;
                    }
                }
            });
        }
        for (i, &v) in y.iter().enumerate() {
            assert_eq!(v, (i * 200) as f32);
        }
    }
    #[test]
    fn waits_on_panics() {
        let mut pool = Pool::new(3).unwrap();
        for bad in [0, 1, 2] {
            assert!(catch_unwind(AssertUnwindSafe(|| pool.run(|i| assert_ne!(i, bad)))).is_err());
            pool.run(|_| {});
        }
    }
}
