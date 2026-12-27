use std::time::Instant;

use burn::tensor::{DType, Device, Distribution, FloatDType, Tensor};

/// Independent maxima of the allocator counters at the sampled boundaries.
/// Transient allocations between samples can exceed these values.
#[derive(Default)]
pub(crate) struct PoolStats {
    bytes_in_use: u64,
    bytes_reserved: u64,
    number_allocs: u64,
    samples: usize,
}

impl PoolStats {
    pub(crate) fn sample(&mut self, device: &Device) {
        if let Some(mem) = device.memory_pool_usage() {
            self.bytes_in_use = self.bytes_in_use.max(mem.bytes_in_use);
            self.bytes_reserved = self.bytes_reserved.max(mem.bytes_reserved);
            self.number_allocs = self.number_allocs.max(mem.number_allocs);
            self.samples += 1;
        }
    }

    pub(crate) fn report(&self, label: &str) {
        if self.samples > 0 {
            const MIB: f64 = 1_048_576.0;
            println!(
                "{label} | bytes_in_use={} ({:.2} MiB) | bytes_reserved={} ({:.2} MiB) | number_allocs={} | samples={}",
                self.bytes_in_use,
                self.bytes_in_use as f64 / MIB,
                self.bytes_reserved,
                self.bytes_reserved as f64 / MIB,
                self.number_allocs,
                self.samples,
            );
        }
    }
}

fn report_pool(device: &Device, label: &str) {
    let mut pool = PoolStats::default();
    pool.sample(device);
    pool.report(label);
}

fn fmt_dtype(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "F32",
        DType::Flex32 => "Flex32",
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        _ => "Other",
    }
}

pub fn probe_device(device: &Device) {
    println!("=== Burn 0.22.1 Device Probe ===");
    println!("Device debug:   {device:?}");
    if let Some(id) = device.identity() {
        println!("Adapter:        {}", id.name);
        println!("Compile target: {}", id.fingerprint);
        if let Some(physical) = id.physical {
            println!("Physical device: {physical:?}");
        }
    } else {
        println!("Adapter identity unavailable");
    }
    println!("Default settings: {:?}", device.settings());
    for dt in [
        DType::F32,
        DType::Flex32,
        DType::F16,
        DType::BF16,
        DType::I32,
        DType::I64,
    ] {
        println!("  supports_dtype({dt:?}) = {}", device.supports_dtype(dt));
    }
    report_pool(device, "Memory pool");
    if let Some(pools) = device.memory_pool_report() {
        println!("Dynamic pools: {}", pools.len());
        for (i, pool) in pools.iter().enumerate().filter(|(_, p)| p.pages_peak > 0) {
            println!(
                "  Pool {i} | page size={} B | pages={} | peak pages={} | largest allocation={} B",
                pool.page_size, pool.pages, pool.pages_peak, pool.largest_alloc
            );
        }
    }
}

fn bench_gemm_case(
    device: &Device,
    dtype: DType,
    m: usize,
    k: usize,
    n: usize,
    warmup: usize,
    iters: usize,
) {
    assert!(iters > 0, "GEMM requires at least one timed iteration");
    let a = Tensor::<2>::random([m, k], Distribution::Uniform(-0.1, 0.1), (device, dtype));
    let b = Tensor::<2>::random([k, n], Distribution::Uniform(-0.1, 0.1), (device, dtype));
    device.sync().expect("sync init");

    // Warmup + autotune
    let t_warm = Instant::now();
    for _ in 0..warmup {
        let c = a.clone().matmul(b.clone());
        std::hint::black_box(c);
    }
    device.sync().expect("sync warmup");
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1e3;

    let t0 = Instant::now();
    for _ in 1..iters {
        let c = a.clone().matmul(b.clone());
        std::hint::black_box(c);
    }
    let last_c = a.matmul(b);
    device.sync().expect("sync bench");
    let total_s = t0.elapsed().as_secs_f64();

    // Force readback outside the timed interval. Summing magnitudes in FP32
    // lets us reject all-zero output without cancellation or FP16 overflow.
    let checksum = last_c
        .cast(FloatDType::F32)
        .abs()
        .sum()
        .try_into_data()
        .expect("GEMM checksum readback failed")
        .try_to_vec::<f32>()
        .expect("GEMM checksum is not FP32");
    assert!(
        matches!(checksum.as_slice(), [value] if value.is_finite() && *value > 0.0),
        "invalid GEMM checksum {checksum:?} for {dtype:?} [{m}, {k}] x [{k}, {n}]"
    );

    let per_ms = (total_s * 1e3) / iters as f64;
    let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
    let tflops = (flops * iters as f64) / total_s / 1e12;

    println!(
        "  {:<6} | [{:>5}, {:>5}] x [{:>5}, {:>5}] | {:>7.3} ms/op | {:>6.2} TFLOP/s (warmup {:>6.1} ms)",
        fmt_dtype(dtype),
        m,
        k,
        k,
        n,
        per_ms,
        tflops,
        warm_ms
    );
}

pub fn run_gemm_ceiling(device: &Device) {
    println!("\n=== GEMM Ceiling (Vulkan / CubeCL) ===");
    // Shapes directly relevant to Kora 25M arena (B=16, T=1024 -> M=16384) and 103M/510M dense blocks:
    let cases = [
        (2048usize, 2048usize, 2048usize),
        (4096, 4096, 4096),
        (16384, 256, 768),   // Kora 25M FFN / QKV (B=16, T=1024)
        (16384, 256, 16384), // Kora 25M LM head (B=16, T=1024, V=16384)
        (8192, 768, 2304),   // Kora 510M QKV / FFN (B=2, T=4096)
    ];

    for dt in [DType::F32, DType::Flex32, DType::F16, DType::BF16] {
        if !device.supports_dtype(dt) {
            println!("  {:<6} | unsupported on this device", fmt_dtype(dt));
            continue;
        }
        println!("--- dtype: {} ---", fmt_dtype(dt));
        for &(m, k, n) in &cases {
            let iters = if m * n >= 16384 * 16384 { 10 } else { 30 };
            bench_gemm_case(device, dt, m, k, n, 4, iters);
        }
        device.memory_cleanup();
    }
    report_pool(device, "Memory pool after GEMM");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_reads_back_a_finite_scalar_for_supported_precisions() {
        let device = Device::flex();
        probe_device(&device);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            if device.supports_dtype(dtype) {
                bench_gemm_case(&device, dtype, 16, 8, 24, 1, 2);
            }
        }
    }
}
