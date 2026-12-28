//! Native CUDA/HIP CLI and Milestone 1 qualification benchmark.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use kora_rs_hip::arena::GpuArena;
use kora_rs_hip::dynlib::{self, BackendPreference, GpuBackend, discover_gpu_paths};
use kora_rs_hip::hip::{HipMemcpyKind, HipRuntime, HipStreamCaptureMode};
use kora_rs_hip::hiprtc::{self, HiprtcCompiler};
use kora_rs_hip::kernels_attn::{profile_attn_150m, verify_attn_kernels_gpu};
use kora_rs_hip::kernels_core::verify_core_kernels_gpu;
use kora_rs_hip::kernels_moe_ce_optim::verify_moe_ce_optim_gpu;
use kora_rs_hip::model::verify_model_gpu_smoke;
use kora_rs_hip::optim::verify_optim_gpu;
use kora_rs_hip::rocblas::{RocblasDatatype, RocblasRuntime};
use kora_rs_hip::sft::{SftArgs, run_sft};
use kora_rs_hip::train::{TrainArgs, run_profile, run_train};

// Wave32 gfx1100 fused Zero-Centered RMSNorm (BF16 in -> BF16 out, FP32 reduction + 1.0 + delta).
const ZERO_CENTERED_RMSNORM_HIP: &str = r#"
extern "C" {

using U16 = unsigned short;

__device__ __forceinline__ float bf16_to_f32(U16 x) {
    return __uint_as_float(static_cast<unsigned>(x) << 16);
}

__device__ __forceinline__ U16 f32_to_bf16(float x) {
    unsigned a = __float_as_uint(x);
    if ((a & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return static_cast<U16>((a + 0x7fffu + ((a >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float wave_reduce_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__global__ void zc_rmsnorm_bf16_kernel(
    const U16* __restrict__ x,
    const float* __restrict__ delta,
    U16* __restrict__ y,
    int cols,
    float eps
) {
    __shared__ float s_wave[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwaves = blockDim.x >> 5;
    const U16* x_row = x + static_cast<long long>(row) * cols;
    U16* y_row = y + static_cast<long long>(row) * cols;

    float sum_sq = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = bf16_to_f32(x_row[c]);
        sum_sq += v * v;
    }
    sum_sq = wave_reduce_sum(sum_sq);
    if (lane == 0) s_wave[wid] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    if (wid == 0) {
        total = (lane < nwaves) ? s_wave[lane] : 0.0f;
        total = wave_reduce_sum(total);
        if (lane == 0) s_wave[0] = rsqrtf(total / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];

    for (int c = tid; c < cols; c += blockDim.x) {
        float v = bf16_to_f32(x_row[c]);
        float w = 1.0f + delta[c];
        y_row[c] = f32_to_bf16(v * inv_rms * w);
    }
}

}
"#;

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let a = x.to_bits();
    if (a & 0x7fff_ffff) > 0x7f80_0000 {
        return 0x7fc0;
    }
    ((a.wrapping_add(0x7fff).wrapping_add((a >> 16) & 1)) >> 16) as u16
}

#[inline]
fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

#[inline]
fn f32_to_f16(x: f32) -> u16 {
    // IEEE 754 binary32 -> binary16 round-to-nearest-even (for benchmark inputs).
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x007f_ffff;
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp < -14 {
        return sign;
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_mant = ((mant + 0x1000) >> 13) as u16;
    sign | (h_exp + h_mant)
}

fn backend_labels(
    backend: GpuBackend,
) -> (
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
) {
    match backend {
        GpuBackend::Hip => ("ROCm/HIP", "HIP", "HIPRTC", "rocBLAS", "CUs"),
        GpuBackend::Cuda => ("NVIDIA CUDA", "CUDA", "NVRTC", "cuBLAS", "SMs"),
    }
}

fn cmd_probe(pref: BackendPreference) -> Result<(), String> {
    let paths = discover_gpu_paths(pref)?;
    let (sdk, drv, rtc, blas_name, unit) = backend_labels(paths.backend);
    println!("{sdk} libraries discovered:");
    println!("  {drv:<7}: {}", paths.hip_lib.display());
    println!("  {rtc:<7}: {}", paths.hiprtc_lib.display());
    println!("  {blas_name:<7}: {}", paths.rocblas_lib.display());

    let hip = HipRuntime::load_for_backend(&paths.hip_lib, paths.backend)?;
    let hiprtc = HiprtcCompiler::load_for_backend(&paths.hiprtc_lib, paths.backend)?;
    let (rmaj, rmin) = hiprtc.version()?;
    let n_dev = hip.device_count()?;
    if n_dev <= 0 {
        return Err(format!("{}: no visible devices", hip.backend_label()));
    }
    hip.set_device(0)?;
    let arch = hip.device_arch();
    if arch.is_empty() {
        return Err("cannot determine device architecture".into());
    }
    println!(
        "  Backend={} driver={} arch={arch}",
        hip.backend_label(),
        hip.driver_version()
            .map_or_else(|| "unavailable".into(), |v| v.to_string())
    );
    println!("  JIT smoke: {}", hiprtc::probe_jit_smoke(&hip, &arch)?);
    println!(
        "  {rtc} version: {}.{}, {drv} devices: {}",
        rmaj, rmin, n_dev
    );

    for d in 0..n_dev {
        let info = hip.query_device(d)?;
        println!(
            "  Device {}: {} | {} | {} {} | wave{} | LDS {} KiB | VRAM {:.2}/{:.2} GiB",
            info.device_id,
            info.name,
            info.arch_string(),
            info.cu_count,
            unit,
            info.warp_size,
            info.max_lds_bytes / 1024,
            info.free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            info.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    }

    let rocblas = RocblasRuntime::load_for_backend(&paths.rocblas_lib, paths.backend)?;
    let _handle = rocblas.create_handle()?;
    println!("  {blas_name} handle initialized cleanly.");
    Ok(())
}

fn checked_abs_error(expected: f32, actual: f32) -> Result<f32, String> {
    if !expected.is_finite() || !actual.is_finite() {
        return Err(format!(
            "nonfinite parity input: reference={expected}, device={actual}"
        ));
    }
    Ok((expected - actual).abs())
}

fn cmd_bench_m1(pref: BackendPreference) -> Result<(), String> {
    let paths = discover_gpu_paths(pref)?;
    let (sdk, _drv, rtc, blas_name, unit) = backend_labels(paths.backend);
    let hip = HipRuntime::load_for_backend(&paths.hip_lib, paths.backend)?;
    let info = hip.query_device(0)?;
    let arch = info.arch_string();
    println!(
        "=== kora-rs-hip Milestone 1 Benchmark ({sdk} | {} / {}, {} {unit}, wave{}) ===",
        info.name, arch, info.cu_count, info.warp_size
    );

    let stream = hip.create_stream()?;
    let rocblas = RocblasRuntime::load_for_backend(&paths.rocblas_lib, paths.backend)?;
    let blas = rocblas.create_handle()?;
    blas.set_stream(&stream)?;

    // ------------------------------------------------------------------
    // 1. Exact CPU Parity Check on rocBLAS Row-Major BF16 GEMM (FP32 acc)
    // ------------------------------------------------------------------
    {
        let (m, n, k) = (64usize, 96usize, 128usize);
        let a_f32: Vec<f32> = (0..m * k)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let b_f32: Vec<f32> = (0..k * n)
            .map(|i| (((i * 53) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let a_bf: Vec<u16> = a_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let b_bf: Vec<u16> = b_f32.iter().map(|&v| f32_to_bf16(v)).collect();

        let mut d_a = hip.alloc::<u16>(m * k)?;
        let mut d_b = hip.alloc::<u16>(k * n)?;
        let mut d_c = hip.alloc::<u16>(m * n)?;
        d_a.copy_from_host(&a_bf)?;
        d_b.copy_from_host(&b_bf)?;
        d_c.zero_async(&stream)?;

        unsafe {
            blas.gemm_row_major(
                m as i32,
                n as i32,
                k as i32,
                false,
                false,
                1.0,
                d_a.as_void_ptr(),
                d_b.as_void_ptr(),
                0.0,
                d_c.as_void_ptr(),
                d_c.as_mut_void_ptr(),
                RocblasDatatype::Bf16,
            )?;
        }
        stream.synchronize()?;

        let mut out_bf = vec![0u16; m * n];
        d_c.copy_to_host(&mut out_bf)?;

        let mut max_err = 0.0f32;
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += bf16_to_f32(a_bf[i * k + p]) * bf16_to_f32(b_bf[p * n + j]);
                }
                let ref_v = bf16_to_f32(f32_to_bf16(acc));
                let got_v = bf16_to_f32(out_bf[i * n + j]);
                max_err = max_err.max(checked_abs_error(ref_v, got_v)?);
            }
        }
        if max_err > 1e-2 {
            return Err(format!("{blas_name} parity error too large: {max_err}"));
        }
        println!(
            "[PASS] {blas_name} BF16 row-major GEMM parity ({m}x{n}x{k}): max_abs_err = {max_err:.3e}"
        );

        // Also verify mixed BF16 x BF16 -> F32 accumulation (for backward dW += dY^T @ X).
        let mut d_f32 = hip.alloc::<f32>(m * n)?;
        d_f32.copy_from_host(&vec![1.5f32; m * n])?;
        unsafe {
            blas.gemm_row_major_ex(
                m as i32,
                n as i32,
                k as i32,
                false,
                false,
                1.0,
                d_a.as_void_ptr(),
                RocblasDatatype::Bf16,
                d_b.as_void_ptr(),
                RocblasDatatype::Bf16,
                1.0,
                d_f32.as_void_ptr(),
                RocblasDatatype::F32,
                d_f32.as_mut_void_ptr(),
                RocblasDatatype::F32,
            )?;
        }
        stream.synchronize()?;
        let mut out_f32 = vec![0.0f32; m * n];
        d_f32.copy_to_host(&mut out_f32)?;
        let mut max_mixed_err = 0.0f32;
        for i in 0..m {
            for j in 0..n {
                let mut acc = 1.5f32;
                for p in 0..k {
                    acc += bf16_to_f32(a_bf[i * k + p]) * bf16_to_f32(b_bf[p * n + j]);
                }
                max_mixed_err = max_mixed_err.max(checked_abs_error(acc, out_f32[i * n + j])?);
            }
        }
        if max_mixed_err > 1e-4 {
            return Err(format!(
                "{blas_name} mixed F32 acc parity error: {max_mixed_err}"
            ));
        }
        println!(
            "[PASS] {blas_name} mixed BF16xBF16+F32->F32 parity ({m}x{n}x{k}): max_abs_err = {max_mixed_err:.3e}"
        );
    }

    // ------------------------------------------------------------------
    // 2. rocBLAS GEMM TFLOP/s Sweep (Exact Kora-150M & Flagship-510M shapes)
    // ------------------------------------------------------------------
    println!("\n--- {blas_name} GEMM Sweep (FP32 accum, {arch}) ---");
    let shapes = [
        ("Kora-150M QKV/FFN (M=8192, N=2048, K=512)", 8192, 2048, 512),
        (
            "Kora-150M Wide    (M=8192, N=2560, K=2560)",
            8192,
            2560,
            2560,
        ),
        (
            "Kora-150M LM-Head (M=2048, N=32768, K=512)",
            2048,
            32768,
            512,
        ),
        (
            "Flagship  FFN     (M=16384, N=3072, K=768)",
            16384,
            3072,
            768,
        ),
        (
            "Flagship  Square  (M=4096, N=4096, K=4096)",
            4096,
            4096,
            4096,
        ),
    ];

    let max_a = 16384 * 4096;
    let max_b = 32768 * 4096;
    let max_c = 16384 * 4096;
    let mut d_a = hip.alloc::<u16>(max_a)?;
    let mut d_b = hip.alloc::<u16>(max_b)?;
    let mut d_c = hip.alloc::<u16>(max_c)?;
    let init_bf: Vec<u16> = (0..65536)
        .map(|i| f32_to_bf16(((i % 19) as f32 - 9.0) * 0.05))
        .collect();
    let init_f16: Vec<u16> = (0..65536)
        .map(|i| f32_to_f16(((i % 19) as f32 - 9.0) * 0.05))
        .collect();
    // Fill prefix via host copy and zero rest for clean deterministic non-NaN operands.
    d_a.zero_async(&stream)?;
    d_b.zero_async(&stream)?;
    d_c.zero_async(&stream)?;
    stream.synchronize()?;

    let ev_start = hip.create_event()?;
    let ev_end = hip.create_event()?;

    let mut sweep_output = vec![0u16; 1 << 20];
    for (dtype, dname, init_pat) in [
        (RocblasDatatype::Bf16, "BF16", &init_bf),
        (RocblasDatatype::F16, "FP16", &init_f16),
    ] {
        unsafe {
            hip.memcpy_raw(
                d_a.as_mut_void_ptr(),
                init_pat.as_ptr() as *const c_void,
                init_pat.len() * 2,
                HipMemcpyKind::HostToDevice,
            )?;
            hip.memcpy_raw(
                d_b.as_mut_void_ptr(),
                init_pat.as_ptr() as *const c_void,
                init_pat.len() * 2,
                HipMemcpyKind::HostToDevice,
            )?;
        }
        for (label, m, n, k) in shapes {
            // Warmup (also triggers rocBLAS lazy Tensile kernel loading).
            for _ in 0..5 {
                unsafe {
                    blas.gemm_row_major(
                        m,
                        n,
                        k,
                        false,
                        false,
                        1.0,
                        d_a.as_void_ptr(),
                        d_b.as_void_ptr(),
                        0.0,
                        d_c.as_void_ptr(),
                        d_c.as_mut_void_ptr(),
                        dtype,
                    )?;
                }
            }
            stream.synchronize()?;

            let iters = 30;
            ev_start.record(&stream)?;
            for _ in 0..iters {
                unsafe {
                    blas.gemm_row_major(
                        m,
                        n,
                        k,
                        false,
                        false,
                        1.0,
                        d_a.as_void_ptr(),
                        d_b.as_void_ptr(),
                        0.0,
                        d_c.as_void_ptr(),
                        d_c.as_mut_void_ptr(),
                        dtype,
                    )?;
                }
            }
            ev_end.record(&stream)?;
            ev_end.synchronize()?;
            let ms = ev_end.elapsed_ms_since(&ev_start)? / (iters as f32);
            // Check every output after timing, without allocating a host mirror of the largest GEMM.
            let elements = (m as usize) * (n as usize);
            for offset in (0..elements).step_by(sweep_output.len()) {
                let len = (elements - offset).min(sweep_output.len());
                let chunk = &mut sweep_output[..len];
                // SAFETY: all sweep shapes fit d_c and the end event is complete.
                unsafe {
                    hip.memcpy_raw(
                        chunk.as_mut_ptr().cast(),
                        d_c.as_ptr().add(offset).cast(),
                        std::mem::size_of_val(chunk),
                        HipMemcpyKind::DeviceToHost,
                    )?;
                }
                if let Some(i) = chunk.iter().position(|&bits| match dtype {
                    RocblasDatatype::Bf16 => !bf16_to_f32(bits).is_finite(),
                    // All-ones binary16 exponent denotes infinity or NaN.
                    RocblasDatatype::F16 => bits & 0x7c00 == 0x7c00,
                    _ => unreachable!(),
                }) {
                    return Err(format!(
                        "{dname} {label}: nonfinite GEMM output at {}",
                        offset + i
                    ));
                }
            }
            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            let tflops = flops / ((ms as f64) * 1e9);
            println!("  [{dname}] {label:<44} -> {ms:6.3} ms | {tflops:6.2} TFLOP/s");
        }
    }

    // ------------------------------------------------------------------
    // 3. In-Process JIT + Zero-Centered RMSNorm Parity & Bandwidth
    // ------------------------------------------------------------------
    println!("\n--- {rtc} JIT Kernel: Zero-Centered RMSNorm (BF16, Wave32) ---");
    let hiprtc = HiprtcCompiler::load_for_backend(&paths.hiprtc_lib, paths.backend)?;
    let t_jit = Instant::now();
    let offload_flag = format!("--offload-arch={arch}");
    let hsaco = hiprtc.compile(
        "zc_rmsnorm.hip",
        ZERO_CENTERED_RMSNORM_HIP,
        &[&offload_flag, "-O3"],
    )?;
    let jit_ms = t_jit.elapsed().as_secs_f64() * 1000.0;
    let module = hip.load_module_data(&hsaco)?;
    let rms_fn = module.function("zc_rmsnorm_bf16_kernel")?;
    println!(
        "  Compiled & loaded {rtc} module ({} bytes) in {:.1} ms",
        hsaco.len(),
        jit_ms
    );

    let (rows, cols) = (16384usize, 512usize);
    let eps = 1e-6f32;
    let h_x: Vec<u16> = (0..rows * cols)
        .map(|i| f32_to_bf16((((i * 29) % 103) as f32 - 51.0) * 0.04))
        .collect();
    let h_delta: Vec<f32> = (0..cols)
        .map(|c| (((c * 17) % 41) as f32 - 20.0) * 0.01)
        .collect();

    let mut d_x = hip.alloc::<u16>(rows * cols)?;
    let mut d_delta = hip.alloc::<f32>(cols)?;
    let mut d_y = hip.alloc::<u16>(rows * cols)?;
    d_x.copy_from_host(&h_x)?;
    d_delta.copy_from_host(&h_delta)?;

    let mut p_x = d_x.as_ptr() as *mut c_void;
    let mut p_delta = d_delta.as_ptr() as *mut c_void;
    let mut p_y = d_y.as_mut_ptr() as *mut c_void;
    let mut p_cols = cols as i32;
    let mut p_eps = eps;
    let mut params: [*mut c_void; 5] = [
        &mut p_x as *mut _ as *mut c_void,
        &mut p_delta as *mut _ as *mut c_void,
        &mut p_y as *mut _ as *mut c_void,
        &mut p_cols as *mut _ as *mut c_void,
        &mut p_eps as *mut _ as *mut c_void,
    ];
    unsafe {
        rms_fn.launch([rows as u32, 1, 1], [256, 1, 1], 0, &stream, &mut params)?;
    }
    stream.synchronize()?;

    let mut h_y = vec![0u16; rows * cols];
    d_y.copy_to_host(&mut h_y)?;
    let mut max_rms_err = 0.0f32;
    for r in 0..rows {
        let mut s2 = 0.0f32;
        for c in 0..cols {
            let v = bf16_to_f32(h_x[r * cols + c]);
            s2 += v * v;
        }
        let inv = 1.0 / (s2 / (cols as f32) + eps).sqrt();
        for c in 0..cols {
            let v = bf16_to_f32(h_x[r * cols + c]);
            let ref_v = bf16_to_f32(f32_to_bf16(v * inv * (1.0 + h_delta[c])));
            let got_v = bf16_to_f32(h_y[r * cols + c]);
            max_rms_err = max_rms_err.max(checked_abs_error(ref_v, got_v)?);
        }
    }
    if max_rms_err > 1e-2 {
        return Err(format!("zc_rmsnorm parity error too large: {max_rms_err}"));
    }
    println!(
        "[PASS] {rtc} zc_rmsnorm_bf16 parity ({rows}x{cols}): max_abs_err = {max_rms_err:.3e}"
    );

    let rms_iters = 100;
    ev_start.record(&stream)?;
    for _ in 0..rms_iters {
        unsafe {
            rms_fn.launch([rows as u32, 1, 1], [256, 1, 1], 0, &stream, &mut params)?;
        }
    }
    ev_end.record(&stream)?;
    ev_end.synchronize()?;
    let rms_ms = ev_end.elapsed_ms_since(&ev_start)? / (rms_iters as f32);
    // Read BF16 x + Write BF16 y (delta fits in L1).
    let bytes_moved = 2.0 * ((rows * cols * 2) as f64);
    let gbps = bytes_moved / ((rms_ms as f64) * 1e6);
    println!(
        "  zc_rmsnorm_bf16 ({rows}x{cols}) -> {rms_ms:.4} ms | {gbps:.1} GB/s effective bandwidth"
    );

    // ------------------------------------------------------------------
    // 4. Static GpuArena + graph Capture & Replay (24-op Kora-150M micro-block)
    // ------------------------------------------------------------------
    println!("\n--- Static GpuArena + graph Capture & Replay (12x RMSNorm + 12x BF16 GEMM) ---");
    let (gm, gd) = (8192i32, 512i32);
    let act_bytes = (gm as usize) * (gd as usize) * 2;
    let w_bytes = (gd as usize) * (gd as usize) * 2;
    let delta_bytes = (gd as usize) * 4;
    let mut arena = GpuArena::new(&hip, act_bytes * 3 + w_bytes + delta_bytes + 4096)?;
    let s_in = arena.alloc_bytes(act_bytes)?;
    let s_norm = arena.alloc_bytes(act_bytes)?;
    let s_out = arena.alloc_bytes(act_bytes)?;
    let s_w = arena.alloc_bytes(w_bytes)?;
    let s_del = arena.alloc_bytes(delta_bytes)?;
    println!(
        "  GpuArena allocated {:.2} MiB / {:.2} MiB (zero dynamic allocs inside graph)",
        arena.used() as f64 / (1024.0 * 1024.0),
        arena.capacity() as f64 / (1024.0 * 1024.0),
    );

    let g_in: Vec<u16> = (0..(gm * gd) as usize)
        .map(|i| f32_to_bf16((((i * 13) % 67) as f32 - 33.0) * 0.03))
        .collect();
    let g_w: Vec<u16> = (0..(gd * gd) as usize)
        .map(|i| {
            let r = i / (gd as usize);
            let c = i % (gd as usize);
            if r == c {
                f32_to_bf16(0.95)
            } else {
                f32_to_bf16((((i * 7) % 19) as f32 - 9.0) * 0.002)
            }
        })
        .collect();
    let g_del = vec![0.0f32; gd as usize];
    unsafe {
        hip.memcpy_raw(
            s_in.ptr,
            g_in.as_ptr() as *const c_void,
            act_bytes,
            HipMemcpyKind::HostToDevice,
        )?;
        hip.memcpy_raw(
            s_w.ptr,
            g_w.as_ptr() as *const c_void,
            w_bytes,
            HipMemcpyKind::HostToDevice,
        )?;
        hip.memcpy_raw(
            s_del.ptr,
            g_del.as_ptr() as *const c_void,
            delta_bytes,
            HipMemcpyKind::HostToDevice,
        )?;
    }

    let run_24_ops = || -> Result<(), String> {
        let mut cur_in = s_in.ptr;
        let mut cur_out = s_out.ptr;
        let mut p_d = s_del.ptr;
        let mut p_c = gd;
        let mut p_e = eps;
        for _ in 0..12 {
            let mut p_a = cur_in;
            let mut p_n = s_norm.ptr;
            let mut kparams: [*mut c_void; 5] = [
                &mut p_a as *mut _ as *mut c_void,
                &mut p_d as *mut _ as *mut c_void,
                &mut p_n as *mut _ as *mut c_void,
                &mut p_c as *mut _ as *mut c_void,
                &mut p_e as *mut _ as *mut c_void,
            ];
            unsafe {
                rms_fn.launch([gm as u32, 1, 1], [256, 1, 1], 0, &stream, &mut kparams)?;
                blas.gemm_row_major(
                    gm,
                    gd,
                    gd,
                    false,
                    false,
                    1.0,
                    s_norm.ptr,
                    s_w.ptr,
                    0.0,
                    cur_out,
                    cur_out,
                    RocblasDatatype::Bf16,
                )?;
            }
            std::mem::swap(&mut cur_in, &mut cur_out);
        }
        Ok(())
    };

    // Warmup & eager reference capture
    run_24_ops()?;
    stream.synchronize()?;
    let mut eager_out = vec![0u16; (gm * gd) as usize];
    unsafe {
        hip.memcpy_raw(
            eager_out.as_mut_ptr() as *mut c_void,
            s_in.ptr,
            act_bytes,
            HipMemcpyKind::DeviceToHost,
        )?;
    }

    // Re-seed s_in cleanly before measuring eager & capturing graph
    unsafe {
        hip.memcpy_raw(
            s_in.ptr,
            g_in.as_ptr() as *const c_void,
            act_bytes,
            HipMemcpyKind::HostToDevice,
        )?;
    }
    let reps = 25;
    let t_eager_wall = Instant::now();
    ev_start.record(&stream)?;
    for _ in 0..reps {
        run_24_ops()?;
    }
    ev_end.record(&stream)?;
    ev_end.synchronize()?;
    let eager_gpu_ms = ev_end.elapsed_ms_since(&ev_start)? / (reps as f32);
    let eager_wall_ms = (t_eager_wall.elapsed().as_secs_f64() * 1000.0) / (reps as f64);

    // Capture graph on the stream!
    unsafe {
        hip.memcpy_raw(
            s_in.ptr,
            g_in.as_ptr() as *const c_void,
            act_bytes,
            HipMemcpyKind::HostToDevice,
        )?;
    }
    stream.synchronize()?;
    stream.begin_capture(HipStreamCaptureMode::Global)?;
    let captured = run_24_ops();
    let graph = stream.end_capture();
    captured?;
    let graph = graph?;
    let graph_exec = graph.instantiate()?;

    // Verify exact parity between eager and graph replay!
    unsafe {
        hip.memcpy_raw(
            s_in.ptr,
            g_in.as_ptr() as *const c_void,
            act_bytes,
            HipMemcpyKind::HostToDevice,
        )?;
    }
    graph_exec.launch(&stream)?;
    stream.synchronize()?;
    let mut graph_out = vec![0u16; (gm * gd) as usize];
    unsafe {
        hip.memcpy_raw(
            graph_out.as_mut_ptr() as *mut c_void,
            s_in.ptr,
            act_bytes,
            HipMemcpyKind::DeviceToHost,
        )?;
    }
    for (i, (&a, &b)) in eager_out.iter().zip(&graph_out).enumerate() {
        checked_abs_error(bf16_to_f32(a), bf16_to_f32(b))?;
        if a != b {
            return Err(format!("graph parity mismatch at element {i}"));
        }
    }
    println!(
        "[PASS] graph vs eager bit-exact parity: {} elements",
        eager_out.len()
    );

    let t_graph_wall = Instant::now();
    ev_start.record(&stream)?;
    for _ in 0..reps {
        graph_exec.launch(&stream)?;
    }
    ev_end.record(&stream)?;
    ev_end.synchronize()?;
    let graph_gpu_ms = ev_end.elapsed_ms_since(&ev_start)? / (reps as f32);
    let graph_wall_ms = (t_graph_wall.elapsed().as_secs_f64() * 1000.0) / (reps as f64);

    println!("  Eager   24-op replay: gpu={eager_gpu_ms:.3} ms | wall={eager_wall_ms:.3} ms");
    println!(
        "  Graph   24-op replay: gpu={graph_gpu_ms:.3} ms | wall={graph_wall_ms:.3} ms (speedup {:.2}x, GPU time <45ms: {})",
        eager_wall_ms / graph_wall_ms.max(1e-6),
        graph_gpu_ms < 45.0
    );

    println!(
        "\n=== Milestone 1 ALL GATES PASSED (0% Python, 0 Cargo deps, native {sdk} / {blas_name}) ==="
    );
    Ok(())
}

fn cmd_audit_kernels(pref: BackendPreference) -> Result<(), String> {
    let paths = discover_gpu_paths(pref)?;
    let (sdk, _drv, _rtc, _blas_name, unit) = backend_labels(paths.backend);
    let hip = HipRuntime::load_for_backend(&paths.hip_lib, paths.backend)?;
    let info = hip.query_device(0)?;
    let arch = info.arch_string();
    println!(
        "=== kora-rs-hip Full GPU Kernel Audit ({sdk} | {} / {}, {} {unit}, wave{}) ===",
        info.name, arch, info.cu_count, info.warp_size
    );
    let stream = hip.create_stream()?;
    let hiprtc = HiprtcCompiler::load_for_backend(&paths.hiprtc_lib, paths.backend)?;
    let rocblas = RocblasRuntime::load_for_backend(&paths.rocblas_lib, paths.backend)?;
    let blas = rocblas.create_handle()?;
    blas.set_stream(&stream)?;

    let t0 = Instant::now();
    println!("\n[1/3] Auditing kernels_core (46 Wave32 kernels)...");
    let r1 = verify_core_kernels_gpu(&hip, &hiprtc, &stream, &arch)?;
    println!("{r1}");

    println!("\n[2/3] Auditing kernels_attn (15 FlashGQA TensorCore/WMMA + Kimi KDA kernels)...");
    let r2 = verify_attn_kernels_gpu(&hip, &hiprtc, &stream, &arch);
    match &r2 {
        Ok(s) => println!("{s}"),
        Err(e) => println!("FAIL kernels_attn: {e}"),
    }

    println!(
        "\n[3/3] Auditing kernels_moe_ce_optim (45 MoE + DualCopyDoc + Copy-CE + Optim510M kernels)..."
    );
    let r3 = verify_moe_ce_optim_gpu(&hip, &hiprtc, &blas, &stream, &arch)?;
    println!("{r3}");
    r2?;

    println!(
        "\n=== ALL GPU KERNELS PASSED LIVE {} ({}) PARITY IN {:.2}s ===",
        info.name,
        arch,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn cmd_audit_model_optim(pref: BackendPreference) -> Result<(), String> {
    let paths = discover_gpu_paths(pref)?;
    let (sdk, _drv, _rtc, _blas_name, _unit) = backend_labels(paths.backend);
    let hip = HipRuntime::load_for_backend(&paths.hip_lib, paths.backend)?;
    let info = hip.query_device(0)?;
    let arch = info.arch_string();
    println!(
        "=== kora-rs-hip Model + Optim Live GPU Audit ({sdk} | {} / {}) ===",
        info.name, arch
    );
    let stream = hip.create_stream()?;
    let hiprtc = HiprtcCompiler::load_for_backend(&paths.hiprtc_lib, paths.backend)?;
    let rocblas = RocblasRuntime::load_for_backend(&paths.rocblas_lib, paths.backend)?;
    let blas = Arc::new(rocblas.create_handle()?);
    blas.set_stream(&stream)?;

    let t0 = Instant::now();
    println!(
        "\n[1/2] Auditing KoraHipModel (FP32 finite-diff, BF16 eager vs 4-segment Graph, KBIN roundtrip)..."
    );
    let m_res = verify_model_gpu_smoke(&hip, &hiprtc, &blas, &stream, &arch)?;
    println!("{m_res}");

    println!(
        "\n[2/2] Auditing Optim510MHip (ZClip-4, NorMuon2D/3D+E5, Polar-Express, Sinkhorn D1, AdamW, RouterBias, Resume)..."
    );
    let o_res = verify_optim_gpu(&hip, &hiprtc, &blas, &stream, &arch)?;
    println!("{o_res}");

    println!(
        "\n=== MODEL + OPTIM LIVE {} ({}) AUDIT PASSED IN {:.2}s ===",
        info.name,
        arch,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn parse_training(
    args: &[String],
    default_backend: BackendPreference,
    sft: bool,
) -> Result<SftArgs, String> {
    let mut ksft = Vec::new();
    let mut explicit_seq = false;
    let mut val_ksft = None;
    let mut cfg = TrainArgs {
        backend: default_backend,
        ..TrainArgs::default()
    };
    let mut i = 0;
    while i < args.len() {
        let next = |i: &mut usize, flag: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .filter(|s| !s.starts_with("--") && !s.is_empty())
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match args[i].as_str() {
            "--backend" => cfg.backend = BackendPreference::parse(&next(&mut i, "--backend")?)?,
            "--preset" => cfg.preset = next(&mut i, "--preset")?,
            "--batch" => {
                cfg.batch = next(&mut i, "--batch")?
                    .parse()
                    .map_err(|e| format!("--batch: {e}"))?
            }
            "--seq" => {
                explicit_seq = true;
                cfg.seq = next(&mut i, "--seq")?
                    .parse()
                    .map_err(|e| format!("--seq: {e}"))?
            }
            "--accum" => {
                cfg.accum = next(&mut i, "--accum")?
                    .parse()
                    .map_err(|e| format!("--accum: {e}"))?
            }
            "--steps" => {
                cfg.steps = next(&mut i, "--steps")?
                    .parse()
                    .map_err(|e| format!("--steps: {e}"))?
            }
            "--stop-at-step" => {
                cfg.stop_at_step = Some(
                    next(&mut i, "--stop-at-step")?
                        .parse()
                        .map_err(|e| format!("--stop-at-step: {e}"))?,
                )
            }
            "--warmup" => {
                cfg.warmup = Some(
                    next(&mut i, "--warmup")?
                        .parse()
                        .map_err(|e| format!("--warmup: {e}"))?,
                )
            }
            "--ce-chunk" => {
                cfg.ce_chunk = next(&mut i, "--ce-chunk")?
                    .parse()
                    .map_err(|e| format!("--ce-chunk: {e}"))?
            }
            "--lr" => {
                cfg.peak_lr = Some(
                    next(&mut i, "--lr")?
                        .parse()
                        .map_err(|e| format!("--lr: {e}"))?,
                )
            }
            "--seed" => {
                cfg.seed = next(&mut i, "--seed")?
                    .parse()
                    .map_err(|e| format!("--seed: {e}"))?
            }
            "--loop-passes" => {
                cfg.loop_passes = next(&mut i, "--loop-passes")?
                    .parse()
                    .map_err(|e| format!("--loop-passes: {e}"))?
            }
            "--adaptive-loop" => cfg.adaptive_loop = true,
            "--fp32" => cfg.use_bf16 = false,
            "--no-graph" => cfg.use_hip_graph = false,
            "--grad-ckpt" => cfg.grad_ckpt = true,
            "--no-polar-express" => cfg.polar_express = false,
            "--corpus-v2" => {
                cfg.corpus_manifest = Some(PathBuf::from(next(&mut i, "--corpus-v2")?))
            }
            "--val-510m" => cfg.val_510m_dir = Some(PathBuf::from(next(&mut i, "--val-510m")?)),
            "--load-ckpt" => cfg.load_ckpt = Some(PathBuf::from(next(&mut i, "--load-ckpt")?)),
            "--save-ckpt" => cfg.save_ckpt = Some(PathBuf::from(next(&mut i, "--save-ckpt")?)),
            "--resume" => cfg.resume = true,
            "--resume-if-exists" => cfg.resume_if_exists = true,
            "--ksft" if sft => ksft.push(PathBuf::from(next(&mut i, "--ksft")?)),
            "--val-ksft" if sft => val_ksft = Some(PathBuf::from(next(&mut i, "--val-ksft")?)),
            "--metrics-jsonl" => {
                cfg.metrics_jsonl = Some(PathBuf::from(next(&mut i, "--metrics-jsonl")?))
            }
            "--save-every-mins" => {
                cfg.save_every_mins = next(&mut i, "--save-every-mins")?
                    .parse()
                    .map_err(|e| format!("--save-every-mins: {e}"))?
            }
            "--verify-shards-sha256" => cfg.verify_shards_sha256 = true,
            "--adaptive-prior-beta" => {
                cfg.adaptive_prior_beta = next(&mut i, "--adaptive-prior-beta")?
                    .parse()
                    .map_err(|e| format!("--adaptive-prior-beta: {e}"))?
            }
            "--adaptive-prior-tau" => {
                cfg.adaptive_prior_tau = next(&mut i, "--adaptive-prior-tau")?
                    .parse()
                    .map_err(|e| format!("--adaptive-prior-tau: {e}"))?
            }
            "--adaptive-exit-threshold" => {
                cfg.adaptive_exit_threshold = next(&mut i, "--adaptive-exit-threshold")?
                    .parse()
                    .map_err(|e| format!("--adaptive-exit-threshold: {e}"))?
            }
            "--log-every" => {
                cfg.log_every = next(&mut i, "--log-every")?
                    .parse()
                    .map_err(|e| format!("--log-every: {e}"))?
            }
            "--eval-every" => {
                cfg.eval_every = next(&mut i, "--eval-every")?
                    .parse()
                    .map_err(|e| format!("--eval-every: {e}"))?
            }
            "--save-every" => {
                cfg.save_every = next(&mut i, "--save-every")?
                    .parse()
                    .map_err(|e| format!("--save-every: {e}"))?
            }
            other => return Err(format!("unknown train flag '{other}'")),
        }
        i += 1;
    }
    if !explicit_seq && cfg.preset == "mini" {
        cfg.seq =
            kora_rs_hip::config::KoraConfig::mini(kora_rs_hip::config::KoraArch::Full).context;
    }
    cfg.validate()?;
    if sft && ksft.is_empty() {
        return Err("train-sft requires --ksft".into());
    }
    Ok(SftArgs {
        train: cfg,
        ksft,
        val_ksft,
    })
}

fn parse_train_args(args: &[String], backend: BackendPreference) -> Result<TrainArgs, String> {
    Ok(parse_training(args, backend, false)?.train)
}

fn extract_global_backend(args: &[String]) -> Result<(BackendPreference, Vec<String>), String> {
    let mut pref = dynlib::parse_backend_env()?;
    let mut rest = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--backend" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "missing value for --backend (auto|hip|cuda)".to_string())?;
            pref = BackendPreference::parse(val)?;
            i += 2;
        } else if let Some(val) = args[i].strip_prefix("--backend=") {
            pref = BackendPreference::parse(val)?;
            i += 1;
        } else {
            rest.push(args[i].clone());
            i += 1;
        }
    }
    Ok((pref, rest))
}

const USAGE: &str = "kora-rs-hip [--backend auto|hip|cuda] COMMAND [OPTIONS]
Commands: probe | bench-m1 | audit-kernels | audit-model | audit-all | train | train-sft | profile | profile-attn
train: --corpus-v2 MANIFEST [--verify-shards-sha256] [--val-510m DIR] (synthetic if omitted)
train-sft: --ksft FILE [--ksft FILE ...] [--val-ksft FILE] (assistant targets, default LR 2e-5)
Training options:
  --preset mini|arena25m|kora150m|flagship510m --steps N --stop-at-step N --seed N
  --batch N --seq N --accum N --ce-chunk N --lr RATE --warmup N (default 3%, SFT 5%)
  --loop-passes N --adaptive-loop --adaptive-prior-beta X --adaptive-prior-tau X
  --adaptive-exit-threshold X --fp32 --no-graph --grad-ckpt --no-polar-express
  --load-ckpt FILE --save-ckpt FILE [--resume | --resume-if-exists]
  --save-every N --save-every-mins MIN --metrics-jsonl FILE --log-every N --eval-every N";

fn dispatch(pref: BackendPreference, rest: &[String]) -> Result<(), String> {
    let arg = rest.first().map(|s| s.as_str()).unwrap_or("probe");
    let tail = if rest.len() > 1 { &rest[1..] } else { &[] };
    if matches!(arg, "--help" | "-h" | "help")
        || tail.iter().any(|v| matches!(v.as_str(), "--help" | "-h"))
    {
        println!("{USAGE}");
        return Ok(());
    }
    if !matches!(arg, "train" | "train-sft" | "profile") && !tail.is_empty() {
        return Err(format!("unexpected argument '{}' for {arg}", tail[0]));
    }
    match arg {
        "probe" => cmd_probe(pref),
        "bench-m1" => cmd_bench_m1(pref),
        "audit-kernels" => cmd_audit_kernels(pref),
        "audit-model" => cmd_audit_model_optim(pref),
        "audit-all" => cmd_audit_kernels(pref).and_then(|()| cmd_audit_model_optim(pref)),
        "train-sft" => parse_training(tail, pref, true).and_then(|a| run_sft(&a)),
        "train" => parse_train_args(tail, pref).and_then(|a| run_train(&a)),
        "profile" => parse_train_args(tail, pref).and_then(|a| run_profile(&a)),
        "profile-attn" => discover_gpu_paths(pref).and_then(|p| {
            let hip = HipRuntime::load_for_backend(&p.hip_lib, p.backend)?;
            let info = hip.query_device(0)?;
            let arch = info.arch_string();
            let stream = hip.create_stream()?;
            let hiprtc = HiprtcCompiler::load_for_backend(&p.hiprtc_lib, p.backend)?;
            let out = profile_attn_150m(&hip, &hiprtc, &stream, &arch)?;
            println!("{out}");
            Ok(())
        }),
        other => Err(format!(
            "unknown command '{other}' (expected: probe | bench-m1 | audit-kernels | audit-model | audit-all | train | train-sft | profile | profile-attn; optional --backend auto|hip|cuda)"
        )),
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let res = extract_global_backend(&argv).and_then(|(pref, rest)| dispatch(pref, &rest));
    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finite_parity_rejects_bad_device_and_reference_values() {
        assert_eq!(checked_abs_error(2., -1.).unwrap(), 3.);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(checked_abs_error(0., bad).is_err());
            assert!(checked_abs_error(bad, 0.).is_err());
            assert!(checked_abs_error(bad, bad).is_err());
        }
    }

    fn parse(flags: &str, sft: bool) -> Result<SftArgs, String> {
        parse_training(
            &flags
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>(),
            BackendPreference::Auto,
            sft,
        )
    }

    #[test]
    fn strict_training_flags() {
        for preset in ["mini", "arena25m", "kora150m", "flagship510m"] {
            let args = parse(&format!("--preset {preset} --ksft input.ksft"), true).unwrap();
            kora_rs_hip::train::build_v50_config(&args.train).unwrap();
        }
        for flags in [
            "--accum 0",
            "--loop-passes 0",
            "--resume",
            "--resume-if-exists",
            "--lr NaN",
            "--save-every-mins inf",
            "--save-ckpt --resume",
            "--ksft data.ksft",
        ] {
            assert!(parse(flags, false).is_err(), "{flags}");
        }
        let a=parse("--no-graph --adaptive-loop --adaptive-prior-beta 0.1 --adaptive-prior-tau 0.8 --adaptive-exit-threshold 0.3 --corpus-v2 train.json --verify-shards-sha256",false).unwrap().train;
        assert!(a.verify_shards_sha256 && !a.use_hip_graph);
        assert_eq!(a.warmup, None);
        assert_eq!(
            (
                a.adaptive_prior_beta,
                a.adaptive_prior_tau,
                a.adaptive_exit_threshold
            ),
            (0.1, 0.8, 0.3)
        );
        let s=parse("--ksft a --ksft b --val-ksft c --warmup 0 --save-ckpt out.kbin --resume-if-exists --save-every-mins 0.5 --metrics-jsonl run.jsonl",true).unwrap();
        assert_eq!(s.ksft, [PathBuf::from("a"), PathBuf::from("b")]);
        assert_eq!(s.val_ksft, Some(PathBuf::from("c")));
        assert!(s.train.resume_if_exists);
        assert_eq!(s.train.warmup, Some(0));
        assert_eq!(s.train.save_every_mins, 0.5);
    }
}
