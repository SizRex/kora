//! Channel-wise Kimi Delta Attention for grouped, document-causal BSHD inputs.
//!
//! State is indexed by (value, key). The key decay precedes prediction. Per
//! 32-row chunk we solve `(I + diag(beta) L) [W,U0] = diag(beta) [P*K,V]`,
//! then scan with `U = U0 - W Sin^T`. Each pair uses its own directional
//! product inside the key dot. Tracked forward keeps Sin, U, the prefix
//! buffers and packed FP32 pairs for the transpose solve and read VJP.
//! The transpose solve and the product sweep implement Paper 13, sections 2-3.

#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]

use burn::backend::autodiff::{
    Autodiff, NodeId,
    checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn::backend::fusion::custom::TensorSpec;
use burn::backend::ops::{FloatTensorOps, IntTensorOps};
use burn::backend::wgpu::{CubeBackend, CubeTensor, into_contiguous};
use burn::backend::{
    Backend, Dispatch, DispatchDevice, backend_extension,
    tensor::{FloatTensor, IntTensor},
};
use burn::cubecl;
use burn::cubecl::features::Plane;
use burn::cubecl::prelude::*;
use burn::tensor::{DType, Device, FloatDType, Int, IntDType, Shape, Tensor as BT, TensorData};

use crate::config::AmpPrecision;

const HD: usize = 64;
const CHUNK: usize = 32;
const LOWER: usize = CHUNK * (CHUNK - 1) / 2;
const READ: usize = CHUNK * (CHUNK + 1) / 2;

#[inline]
fn supports_plane_reduce32(client: &Client) -> bool {
    let hw = &client.properties().hardware;
    hw.plane_size_min >= 32
        && (hw.plane_size_max == 32 || hw.plane_size_max == 64)
        && client.features().plane.contains(Plane::Ops)
}

#[inline]
fn supports_deltanet_cube(device: &Device) -> bool {
    let dev = device.clone().without_autodiff();
    match dev.as_dispatch() {
        DispatchDevice::Cube(cube_dev) => {
            let client = cube_dev.client();
            let hw = &client.properties().hardware;
            hw.max_bindings >= 10
                && hw.max_shared_memory_size >= 16_384
                && hw.max_units_per_cube >= 256
                && hw.max_cube_dim.0 >= 32
                && hw.max_cube_dim.1 >= 8
                && hw.max_cube_count.0 >= 65_535
        }
        _ => false,
    }
}

// ============================================================================
// Device Helpers: Wave32/64 Reduction & Chunk Segment/Decay Builders
// ============================================================================

/// Sum a scalar `f32` across the 32 lanes (`tx = 0..32`) of row `ty`.
/// Uses `plane_sum` on Wave32, a zero-LDS 5-step XOR butterfly within each 32-lane half on
/// Wave64, or a portable LDS tree reduction when plane ops are unavailable.
/// Must be called uniformly by all threads in the workgroup.
#[cube]
fn reduce_wave32(
    val: f32,
    s_red: &mut [f32],
    ty: usize,
    tx: usize,
    #[comptime] use_plane_ops: bool,
) -> f32 {
    if comptime![use_plane_ops] {
        if PLANE_DIM == 32u32 {
            plane_sum(val)
        } else {
            let s1 = val + plane_shuffle_xor(val, 16u32);
            let s2 = s1 + plane_shuffle_xor(s1, 8u32);
            let s3 = s2 + plane_shuffle_xor(s2, 4u32);
            let s4 = s3 + plane_shuffle_xor(s3, 2u32);
            s4 + plane_shuffle_xor(s4, 1u32)
        }
    } else {
        let base = ty * 32usize;
        let slot = base + tx;
        s_red[slot] = val;
        sync_cube();
        if tx < 16usize {
            let v = s_red[slot] + s_red[slot + 16usize];
            s_red[slot] = v;
        }
        sync_cube();
        if tx < 8usize {
            let v = s_red[slot] + s_red[slot + 8usize];
            s_red[slot] = v;
        }
        sync_cube();
        if tx < 4usize {
            let v = s_red[slot] + s_red[slot + 4usize];
            s_red[slot] = v;
        }
        sync_cube();
        if tx < 2usize {
            let v = s_red[slot] + s_red[slot + 2usize];
            s_red[slot] = v;
        }
        sync_cube();
        if tx == 0usize {
            let v = s_red[base] + s_red[base + 1usize];
            s_red[base] = v;
        }
        sync_cube();
        let res = s_red[base];
        sync_cube();
        res
    }
}

#[cube]
fn checked_job(count: usize) -> usize {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= count {
        terminate!();
    }
    job
}

// A job indexes [batch, head or group, chunk]. The returned offset indexes
// [batch, time, head or group], with the final feature dimension omitted.
#[cube]
fn token_base(job: usize, t: usize, heads: usize, n: usize) -> usize {
    let bh = job / n;
    ((bh / heads) * t + (job % n) * 32usize) * heads + bh % heads
}

#[cube]
fn chunk_len(job: usize, t: usize, n: usize) -> usize {
    let rem = t - job % n * 32usize;
    if rem < 32usize { rem } else { 32usize }
}

#[cube]
fn group_job(head_job: usize, heads_per_group: usize, n: usize) -> usize {
    head_job / n / heads_per_group * n + head_job % n
}

#[cube]
fn head_job(job: usize, head: usize, heads_per_group: usize, n: usize) -> usize {
    (job / n * heads_per_group + head) * n + job % n
}

#[cube]
fn decay_exp(x: f32) -> f32 {
    // Preserve NaNs while guarding against a positive rounding excursion.
    let bounded = if x > 0.0f32 { 0.0f32 } else { x };
    bounded.exp()
}

// In each 96-word record, rows 0..32 hold contiguous segment numbers.
// The remaining 64 words are per-key bit masks, with one bit per target row.
#[cube]
fn is_direct(bits: i32, i: usize) -> bool {
    ((bits as u32) & (1u32 << (i as u32))) != 0u32
}

#[cube]
fn is_reset(seg: &[i32], i: usize) -> bool {
    let mut previous = 0i32;
    if i > 0usize {
        previous = seg[i - 1usize];
    }
    seg[i] != previous
}

// F0. 8,320 bytes. BOS gates are dead. A small live gate selects raw
// products for its entire segment in this column, including earlier rows.
// Choosing a mode across a BOS would let a prefix change suffix rounding.
#[cube(launch_unchecked)]
fn kda_prefix(
    alpha: &Tensor<f32>,
    k: &Tensor<f32>,
    docs: &Tensor<i32>,
    gates: &mut Tensor<f32>,
    p: &mut Tensor<f32>,
    r: &mut Tensor<f32>,
    meta: &mut Tensor<i32>,
    b: usize,
    t: usize,
    g: usize,
    n: usize,
) {
    let job = checked_job(b * g * n);
    let len = chunk_len(job, t, n);
    let base = token_base(job, t, g, n);
    let tid = UNIT_POS as usize;
    let mut a = Shared::<[f32]>::new_slice(2048usize);
    let mut seg = Shared::<[i32]>::new_slice(32usize);
    #[unroll]
    for pass in 0usize..8usize {
        let idx = tid + pass * 256usize;
        let i = idx / 64usize;
        a[idx] = if i < len {
            alpha[(base + i * g) * 64usize + idx % 64usize]
        } else {
            0.0f32
        };
    }
    if tid == 0usize {
        let first = base / g;
        let t0 = job % n * 32usize;
        let mut last = docs[first];
        if t0 > 0usize {
            last = docs[first - 1usize];
        }
        let mut s = 0i32;
        for i in 0..32usize {
            let id = if i < len {
                let current = docs[first + i];
                if t0 + i == 0usize || last != current {
                    s += 1i32;
                }
                last = current;
                s
            } else {
                -1i32
            };
            seg[i] = id;
            meta[job * 96usize + i] = id;
        }
    }
    sync_cube();
    if tid < 64usize {
        let d = tid;
        let mut bits = 0u32;
        let mut run = 0u32;
        let mut small = false;
        for i in 0..len {
            if is_reset(seg.as_slice(), i) {
                if small {
                    bits |= run;
                }
                run = 0u32;
                small = false;
            } else if a[i * 64usize + d] < 0.5f32 {
                small = true;
            }
            run |= 1u32 << (i as u32);
        }
        if small {
            bits |= run;
        }
        let mode = bits as i32;
        meta[job * 96usize + 32usize + d] = mode;
        let mut log_p = 0.0f32;
        let mut product = 1.0f32;
        for i in 0..32usize {
            let idx = job * 2048usize + i * 64usize + d;
            let mut stored = 0.0f32;
            let mut prefix = 0.0f32;
            if i < len {
                let gate = a[i * 64usize + d];
                let direct = is_direct(mode, i);
                if is_reset(seg.as_slice(), i) {
                    log_p = 0.0f32;
                    product = 1.0f32;
                } else if direct {
                    product *= gate;
                } else {
                    log_p += gate.ln();
                }
                stored = if direct { gate } else { log_p };
                if seg[i] == 0i32 {
                    prefix = if direct { product } else { decay_exp(log_p) };
                }
            }
            a[i * 64usize + d] = stored;
            gates[idx] = stored;
            p[idx] = prefix;
        }
        let end = len - 1usize;
        for j in 0..32usize {
            let mut value = 0.0f32;
            if j < len && seg[j] == seg[end] {
                let mut gamma = 1.0f32;
                if is_direct(mode, end) {
                    for s in j + 1usize..len {
                        gamma *= a[s * 64usize + d];
                    }
                } else {
                    gamma = decay_exp(log_p - a[j * 64usize + d]);
                }
                value = gamma * k[(base + j * g) * 64usize + d];
            }
            r[job * 2048usize + j * 64usize + d] = value;
        }
    }
}

// Call only on a live same-segment interval. Layouts are column-major in
// LDS so the direct branch can walk the interval in ascending time order.
#[cube]
fn interval(buf: &mut [f32], base: usize, bits: i32, i: usize, j: usize) -> f32 {
    let mut gamma = 1.0f32;
    if j < i {
        if is_direct(bits, i) {
            for s in j + 1usize..i + 1usize {
                gamma *= buf[base + s];
            }
        } else {
            gamma = decay_exp(buf[base + i] - buf[base + j]);
        }
    }
    gamma
}

// Four target rows per lane, one source per X coordinate. The strict
// predictor uses K on both sides. A causal read instead uses Q on the left.
// In either case Gamma is inside the dot, never a symmetric Gram scaling.
#[cube]
fn directional_pairs(
    left: &Tensor<f32>,
    k: &Tensor<f32>,
    gates: &Tensor<f32>,
    info: &[i32],
    work: &mut [f32],
    dots: &mut Array<f32>,
    job: usize,
    len: usize,
    left_base: usize,
    heads: usize,
    kv_base: usize,
    g: usize,
    #[comptime] read: bool,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;
    #[unroll]
    for block in 0usize..4usize {
        dots[block] = 0.0f32;
    }
    for panel in 0..4usize {
        let d = panel * 16usize + tid % 16usize;
        #[unroll]
        for half in 0usize..2usize {
            let i = tid / 16usize + half * 16usize;
            let slot = (tid % 16usize) * 32usize + i;
            work[slot] = if i < len {
                k[(kv_base + i * g) * 64usize + d]
            } else {
                0.0f32
            };
            work[512usize + slot] = gates[job * 2048usize + i * 64usize + d];
            if comptime![read] {
                work[1024usize + slot] = if i < len {
                    left[(left_base + i * heads) * 64usize + d]
                } else {
                    0.0f32
                };
            }
        }
        sync_cube();
        #[unroll]
        for block in 0usize..4usize {
            let i = ty + 8usize * block;
            let causal = if comptime![read] { tx <= i } else { tx < i };
            if i < len && causal && info[tx] == info[i] {
                let mut sum = dots[block];
                for c in 0..16usize {
                    let off = c * 32usize;
                    let bits = info[32usize + panel * 16usize + c];
                    let gamma = interval(work, 512usize + off, bits, i, tx);
                    let x = if comptime![read] {
                        work[1024usize + off + i]
                    } else {
                        work[off + i]
                    };
                    sum += x * gamma * work[off + tx];
                }
                dots[block] = sum;
            }
        }
        sync_cube();
    }
}

// Strict predictor L has 496 entries per group. Read A includes the
// diagonal and has 528 entries per query head. Both include zero padding.
#[cube]
fn lower_slot(job: usize, i: usize, j: usize) -> usize {
    job * 496usize + i * (i + 1usize) / 2usize - i + j
}

#[cube]
fn read_slot(hj: usize, i: usize, j: usize) -> usize {
    hj * 528usize + i * (i + 1usize) / 2usize + j
}

// Each lane owns one column. The transpose uses beta[j] L[j,i].
#[cube]
fn solve_tile(work: &mut [f32], tri: &[f32], len: usize, #[comptime] transpose: bool) {
    let tid = UNIT_POS as usize;
    sync_cube();
    if tid < 64usize {
        for step in 0..len {
            let i = if comptime![transpose] {
                len - 1usize - step
            } else {
                step
            };
            let idx = i * 64usize + tid;
            let mut value = work[idx];
            for s in 0..step {
                let j = if comptime![transpose] {
                    len - 1usize - s
                } else {
                    s
                };
                let pos = if comptime![transpose] {
                    j * 32usize + i
                } else {
                    i * 32usize + j
                };
                value -= tri[pos] * work[j * 64usize + tid];
            }
            work[idx] = value;
        }
    }
    sync_cube();
}

// F1. 12,800 bytes. Reuse the pair panels as a single RHS tile.
#[cube(launch_unchecked)]
fn kda_solve(
    k: &Tensor<f32>,
    gates: &Tensor<f32>,
    meta: &Tensor<i32>,
    beta: &Tensor<f32>,
    p: &Tensor<f32>,
    v: &Tensor<f32>,
    w: &mut Tensor<f32>,
    u0: &mut Tensor<f32>,
    lower: ComptimeOption<&mut Tensor<f32>>,
    b: usize,
    t: usize,
    g: usize,
    n: usize,
) {
    let job = checked_job(b * g * n);
    let len = chunk_len(job, t, n);
    let base = token_base(job, t, g, n);
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;
    let mut work = Shared::<[f32]>::new_slice(2048usize);
    let mut tri = Shared::<[f32]>::new_slice(1024usize);
    let mut info = Shared::<[i32]>::new_slice(96usize);
    let mut scale = Shared::<[f32]>::new_slice(32usize);
    if tid < 96usize {
        info[tid] = meta[job * 96usize + tid];
    }
    if tid < 32usize {
        scale[tid] = if tid < len {
            beta[base + tid * g]
        } else {
            0.0f32
        };
    }
    sync_cube();
    let mut dots = Array::<f32>::new(4usize);
    directional_pairs(
        k,
        k,
        gates,
        info.as_slice(),
        work.as_mut_slice(),
        &mut dots,
        job,
        len,
        base,
        g,
        base,
        g,
        false,
    );
    #[unroll]
    for block in 0usize..4usize {
        let i = ty + 8usize * block;
        tri[i * 32usize + tx] = scale[i] * dots[block];
    }
    // Store L before scaling: the beta derivative also needs it at beta=0.
    #[comptime]
    if let ComptimeOption::Some(cache) = lower {
        #[unroll]
        for block in 0usize..4usize {
            let i = ty + 8usize * block;
            if tx < i {
                cache[lower_slot(job, i, tx)] = dots[block];
            }
        }
    }
    #[unroll]
    for rhs in 0usize..2usize {
        #[unroll]
        for pass in 0usize..8usize {
            let idx = tid + pass * 256usize;
            let i = idx / 64usize;
            let off = job * 2048usize + idx;
            let mut value = 0.0f32;
            if i < len {
                let src = (base + i * g) * 64usize + idx % 64usize;
                value = if rhs == 0usize {
                    scale[i] * p[off] * k[src]
                } else {
                    scale[i] * v[src]
                };
            }
            work[idx] = value;
        }
        solve_tile(work.as_mut_slice(), tri.as_slice(), len, false);
        #[unroll]
        for pass in 0usize..8usize {
            let idx = tid + pass * 256usize;
            if rhs == 0usize {
                w[job * 2048usize + idx] = work[idx];
            } else {
                u0[job * 2048usize + idx] = work[idx];
            }
        }
        if rhs == 0usize {
            sync_cube();
        }
    }
}

// F2 / B5. 10,496 / 10,624 bytes including the portable reduction.
// A workgroup owns eight value rows. Each lane keeps two key coordinates
// across chunks. Save Sin or Fs before consuming it in the transition.
#[allow(clippy::collapsible_if)] // Specialize before generating the runtime branch.
#[cube]
fn state_scan(
    w_or_y: &Tensor<f32>,
    u0_or_z0: &Tensor<f32>,
    r_or_k: &Tensor<f32>,
    p: &Tensor<f32>,
    beta: &Tensor<f32>,
    ds: &Tensor<f32>,
    saved: &mut Tensor<f32>,
    u_or_z: &mut Tensor<f32>,
    b: usize,
    t: usize,
    g: usize,
    n: usize,
    #[comptime] reverse: bool,
    #[comptime] planes: bool,
) {
    let owner = checked_job(b * g * 8usize);
    let tile = owner % 8usize * 8usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;
    let f = tile + ty;
    let mut work = Shared::<[f32]>::new_slice(2048usize);
    let mut rows = Shared::<[f32]>::new_slice(256usize);
    let mut red = Shared::<[f32]>::new_slice(256usize);
    let mut end = Shared::<[f32]>::new_slice(64usize);
    let mut scale = Shared::<[f32]>::new_slice(32usize);
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    for step in 0..n {
        let c = if comptime![reverse] {
            n - 1usize - step
        } else {
            step
        };
        let job = owner / 8usize * n + c;
        let len = chunk_len(job, t, n);
        let base = token_base(job, t, g, n);
        let state = job * 4096usize + f * 64usize + tx;
        saved[state] = s0;
        saved[state + 32usize] = s1;
        let off = job * 2048usize;
        #[unroll]
        for pass in 0usize..8usize {
            let idx = tid + pass * 256usize;
            work[idx] = w_or_y[off + idx];
        }
        if tid < 64usize {
            end[tid] = p[off + (len - 1usize) * 64usize + tid];
        }
        if comptime![reverse] {
            if tid < len {
                scale[tid] = beta[base + tid * g];
            }
        }
        sync_cube();
        for i in 0..32usize {
            let idx = i * 64usize + tx;
            let part = work[idx] * s0 + work[idx + 32usize] * s1;
            let dot = reduce_wave32(part, red.as_mut_slice(), ty, tx, planes);
            if tx == 0usize {
                let rhs = u0_or_z0[off + i * 64usize + f];
                rows[ty * 32usize + i] = if comptime![reverse] {
                    rhs + dot
                } else {
                    rhs - dot
                };
            }
        }
        sync_cube();
        u_or_z[off + tid / 8usize * 64usize + tile + tid % 8usize] =
            rows[tid % 8usize * 32usize + tid / 8usize];
        #[unroll]
        for pass in 0usize..8usize {
            let idx = tid + pass * 256usize;
            if comptime![reverse] {
                let i = idx / 64usize;
                work[idx] = if i < len {
                    -scale[i] * p[off + idx] * r_or_k[(base + i * g) * 64usize + idx % 64usize]
                } else {
                    0.0f32
                };
            } else {
                work[idx] = r_or_k[off + idx];
            }
        }
        sync_cube();
        // S+ = Sin diag(E) + U^T R. In reverse,
        // dSin = Fs diag(E) + DS - Z^T diag(beta) X.
        let e0 = end[tx];
        let e1 = end[tx + 32usize];
        s0 = if e0 == 0.0f32 { 0.0f32 } else { s0 * e0 };
        s1 = if e1 == 0.0f32 { 0.0f32 } else { s1 * e1 };
        if comptime![reverse] {
            s0 += ds[state];
            s1 += ds[state + 32usize];
        }
        for i in 0..len {
            let u = rows[ty * 32usize + i];
            s0 += u * work[i * 64usize + tx];
            s1 += u * work[i * 64usize + tx + 32usize];
        }
        sync_cube();
    }
}

#[cube(launch_unchecked)]
fn kda_forward_scan(
    w: &Tensor<f32>,
    u0: &Tensor<f32>,
    r: &Tensor<f32>,
    p: &Tensor<f32>,
    sin: &mut Tensor<f32>,
    u: &mut Tensor<f32>,
    b: usize,
    t: usize,
    g: usize,
    n: usize,
    #[comptime] planes: bool,
) {
    // Beta and DS disappear at expansion time in the forward specialization.
    state_scan(w, u0, r, p, p, p, sin, u, b, t, g, n, false, planes);
}

#[cube(launch_unchecked)]
fn kda_reverse_scan(
    y: &Tensor<f32>,
    z0: &Tensor<f32>,
    k: &Tensor<f32>,
    p: &Tensor<f32>,
    beta: &Tensor<f32>,
    ds: &Tensor<f32>,
    fs: &mut Tensor<f32>,
    z: &mut Tensor<f32>,
    b: usize,
    t: usize,
    g: usize,
    n: usize,
    #[comptime] planes: bool,
) {
    state_scan(y, z0, k, p, beta, ds, fs, z, b, t, g, n, true, planes);
}

// F3. 14,720 bytes. Reuse the pair panels for Q0, then U.
#[cube(launch_unchecked)]
fn kda_read(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    gates: &Tensor<f32>,
    meta: &Tensor<i32>,
    p: &Tensor<f32>,
    sin: &Tensor<f32>,
    u: &Tensor<f32>,
    out: &mut Tensor<f32>,
    read: ComptimeOption<&mut Tensor<f32>>,
    b: usize,
    t: usize,
    h: usize,
    g: usize,
    n: usize,
) {
    let hj = checked_job(b * h * n);
    let job = group_job(hj, h / g, n);
    let len = chunk_len(job, t, n);
    let qb = token_base(hj, t, h, n);
    let kb = token_base(job, t, g, n);
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;
    let mut work = Shared::<[f32]>::new_slice(2048usize);
    let mut a = Shared::<[f32]>::new_slice(1024usize);
    let mut panel = Shared::<[f32]>::new_slice(512usize);
    let mut info = Shared::<[i32]>::new_slice(96usize);
    if tid < 96usize {
        info[tid] = meta[job * 96usize + tid];
    }
    sync_cube();
    let mut dots = Array::<f32>::new(4usize);
    directional_pairs(
        q,
        k,
        gates,
        info.as_slice(),
        work.as_mut_slice(),
        &mut dots,
        job,
        len,
        qb,
        h,
        kb,
        g,
        true,
    );
    #[unroll]
    for block in 0usize..4usize {
        a[(ty + block * 8usize) * 32usize + tx] = dots[block];
    }
    #[comptime]
    if let ComptimeOption::Some(cache) = read {
        #[unroll]
        for block in 0usize..4usize {
            let i = ty + 8usize * block;
            if tx <= i {
                cache[read_slot(hj, i, tx)] = dots[block];
            }
        }
    }
    #[unroll]
    for pass in 0usize..8usize {
        let idx = tid + pass * 256usize;
        let i = idx / 64usize;
        work[idx] = if i < len {
            q[(qb + i * h) * 64usize + idx % 64usize] * p[job * 2048usize + idx]
        } else {
            0.0f32
        };
    }
    sync_cube();
    // Lane (tx,ty) owns token tx and value rows ty + 8*pass.
    let mut sums = Array::<f32>::new(8usize);
    #[unroll]
    for pass in 0usize..8usize {
        #[unroll]
        for half in 0usize..2usize {
            let idx = tid + half * 256usize;
            panel[idx] = sin[job * 4096usize + pass * 512usize + idx];
        }
        sync_cube();
        let mut sum = 0.0f32;
        for d in 0..64usize {
            sum += work[tx * 64usize + d] * panel[ty * 64usize + d];
        }
        sums[pass] = sum;
        sync_cube();
    }
    #[unroll]
    for pass in 0usize..8usize {
        let idx = tid + pass * 256usize;
        work[idx] = u[job * 2048usize + idx];
    }
    sync_cube();
    if tx < len {
        #[unroll]
        for pass in 0usize..8usize {
            let f = ty + pass * 8usize;
            let mut sum = sums[pass];
            for j in 0..tx + 1usize {
                sum += a[tx * 32usize + j] * work[j * 64usize + f];
            }
            out[(qb + tx * h) * 64usize + f] = sum;
        }
    }
}

// Use both halves of each key row on the same logical wave. B7 can then
// reduce one complete beta partial per row without another LDS exchange.
#[cube]
fn product_index(tid: usize, pass: usize) -> usize {
    let i = tid / 32usize + pass / 2usize * 8usize;
    i * 64usize + tid % 32usize + pass % 2usize * 32usize
}

// B1, B6 and B7 all multiply a staged [32,64] value tile by a [64,64]
// state. Stream eight value rows at a time.
#[cube]
fn times_state(
    values: &[f32],
    state: &Tensor<f32>,
    job: usize,
    panel: &mut [f32],
    sums: &mut Array<f32>,
) {
    let tid = UNIT_POS as usize;
    #[unroll]
    for pass in 0usize..8usize {
        sums[pass] = 0.0f32;
    }
    for block in 0..8usize {
        #[unroll]
        for half in 0usize..2usize {
            let idx = tid + half * 256usize;
            panel[idx] = state[job * 4096usize + block * 512usize + idx];
        }
        sync_cube();
        #[unroll]
        for pass in 0usize..8usize {
            let idx = product_index(tid, pass);
            let mut sum = sums[pass];
            #[unroll]
            for f in 0usize..8usize {
                sum += values[idx / 64usize * 64usize + block * 8usize + f]
                    * panel[f * 64usize + idx % 64usize];
            }
            sums[pass] = sum;
        }
        sync_cube();
    }
}

// B1. 10,240 bytes. dA = dO U^T and cQ = dO Sin. B2b applies the segment mask.
#[cube(launch_unchecked)]
fn kda_read_partials(
    grad: &Tensor<f32>,
    u: &Tensor<f32>,
    sin: &Tensor<f32>,
    cq: &mut Tensor<f32>,
    da: &mut Tensor<f32>,
    b: usize,
    t: usize,
    h: usize,
    g: usize,
    n: usize,
) {
    let hj = checked_job(b * h * n);
    let job = group_job(hj, h / g, n);
    let len = chunk_len(job, t, n);
    let qb = token_base(hj, t, h, n);
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;
    let mut go = Shared::<[f32]>::new_slice(2048usize);
    let mut panel = Shared::<[f32]>::new_slice(512usize);
    #[unroll]
    for pass in 0usize..8usize {
        let idx = tid + pass * 256usize;
        let i = idx / 64usize;
        go[idx] = if i < len {
            grad[(qb + i * h) * 64usize + idx % 64usize]
        } else {
            0.0f32
        };
    }
    sync_cube();
    for block in 0..4usize {
        #[unroll]
        for half in 0usize..2usize {
            let idx = tid + half * 256usize;
            panel[idx] = u[job * 2048usize + block * 512usize + idx];
        }
        sync_cube();
        let mut sum = 0.0f32;
        for f in 0..64usize {
            sum += go[tx * 64usize + f] * panel[ty * 64usize + f];
        }
        da[hj * 1024usize + tx * 32usize + block * 8usize + ty] = sum;
        sync_cube();
    }
    let mut sums = Array::<f32>::new(8usize);
    times_state(go.as_slice(), sin, job, panel.as_mut_slice(), &mut sums);
    #[unroll]
    for pass in 0usize..8usize {
        cq[hj * 2048usize + product_index(tid, pass)] = sums[pass];
    }
}

// B2a + B4. 12,416 bytes. Accumulate DU in the original head/row
// order. Reuse the A tile for diag(beta) L and solve both transposed
// systems here, without a global DU write/read or a second dispatch.
#[cube(launch_unchecked)]
fn kda_du_solve(
    read: &Tensor<f32>,
    lower: &Tensor<f32>,
    beta: &Tensor<f32>,
    r: &Tensor<f32>,
    grad: &Tensor<f32>,
    y: &mut Tensor<f32>,
    z0: &mut Tensor<f32>,
    b: usize,
    t: usize,
    h: usize,
    g: usize,
    n: usize,
) {
    let job = checked_job(b * g * n);
    let len = chunk_len(job, t, n);
    let kb = token_base(job, t, g, n);
    let m = h / g;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;
    let mut work = Shared::<[f32]>::new_slice(2048usize);
    let mut a = Shared::<[f32]>::new_slice(1024usize);
    let mut scale = Shared::<[f32]>::new_slice(32usize);
    if tid < len {
        scale[tid] = beta[kb + tid * g];
    }
    let mut sums = Array::<f32>::new(8usize);
    #[unroll]
    for pass in 0usize..8usize {
        sums[pass] = 0.0f32;
    }
    for head in 0..m {
        let qb = kb * m + head;
        let hj = head_job(job, head, m, n);
        #[unroll]
        for block in 0usize..4usize {
            let i = ty + block * 8usize;
            if tx <= i {
                a[i * 32usize + tx] = read[read_slot(hj, i, tx)];
            }
        }
        #[unroll]
        for pass in 0usize..8usize {
            let idx = tid + pass * 256usize;
            let i = idx / 64usize;
            work[idx] = if i < len {
                grad[(qb + i * h) * 64usize + idx % 64usize]
            } else {
                0.0f32
            };
        }
        sync_cube();
        #[unroll]
        for pass in 0usize..8usize {
            let idx = tid + pass * 256usize;
            let j = idx / 64usize;
            let mut sum = sums[pass];
            for i in j..len {
                sum += a[i * 32usize + j] * work[i * 64usize + idx % 64usize];
            }
            sums[pass] = sum;
        }
        sync_cube();
    }
    // The final head barrier protects both shared tiles. Only the
    // strict lower triangle is read by the transpose substitution.
    #[unroll]
    for block in 0usize..4usize {
        let i = ty + block * 8usize;
        if tx < i && i < len {
            a[i * 32usize + tx] = scale[i] * lower[lower_slot(job, i, tx)];
        }
    }
    #[unroll]
    for rhs in 0usize..2usize {
        #[unroll]
        for pass in 0usize..8usize {
            let idx = tid + pass * 256usize;
            work[idx] = if rhs == 0usize {
                r[job * 2048usize + idx]
            } else {
                sums[pass]
            };
        }
        solve_tile(work.as_mut_slice(), a.as_slice(), len, true);
        #[unroll]
        for pass in 0usize..8usize {
            let idx = tid + pass * 256usize;
            if rhs == 0usize {
                y[job * 2048usize + idx] = work[idx];
            } else {
                z0[job * 2048usize + idx] = work[idx];
            }
        }
        if rhs == 0usize {
            sync_cube();
        }
    }
}

// B3. 12,288 bytes. Two disjoint value halves of DS = sum_h dO_h^T Q0_h.
#[cube(launch_unchecked)]
fn kda_ds(
    q: &Tensor<f32>,
    p: &Tensor<f32>,
    grad: &Tensor<f32>,
    ds: &mut Tensor<f32>,
    b: usize,
    t: usize,
    h: usize,
    g: usize,
    n: usize,
) {
    let owner = checked_job(b * g * n * 2usize);
    let job = owner / 2usize;
    let first = owner % 2usize * 32usize;
    let len = chunk_len(job, t, n);
    let kb = token_base(job, t, g, n);
    let m = h / g;
    let tid = UNIT_POS as usize;
    let mut q0 = Shared::<[f32]>::new_slice(2048usize);
    let mut go = Shared::<[f32]>::new_slice(1024usize);
    let mut sums = Array::<f32>::new(8usize);
    #[unroll]
    for pass in 0usize..8usize {
        sums[pass] = 0.0f32;
    }
    for head in 0..m {
        let qb = kb * m + head;
        #[unroll]
        for pass in 0usize..8usize {
            let idx = tid + pass * 256usize;
            let i = idx / 64usize;
            q0[idx] = if i < len {
                q[(qb + i * h) * 64usize + idx % 64usize] * p[job * 2048usize + idx]
            } else {
                0.0f32
            };
        }
        #[unroll]
        for pass in 0usize..4usize {
            let idx = tid + pass * 256usize;
            let i = idx / 32usize;
            go[idx] = if i < len {
                grad[(qb + i * h) * 64usize + first + idx % 32usize]
            } else {
                0.0f32
            };
        }
        sync_cube();
        #[unroll]
        for pass in 0usize..8usize {
            let idx = tid + pass * 256usize;
            let mut sum = sums[pass];
            for i in 0..len {
                sum += go[i * 32usize + idx / 64usize] * q0[i * 64usize + idx % 64usize];
            }
            sums[pass] = sum;
        }
        sync_cube();
    }
    #[unroll]
    for pass in 0usize..8usize {
        ds[owner * 2048usize + tid + pass * 256usize] = sums[pass];
    }
}

// B6. 10,240 bytes. Exit terms dR = U Fs and dE = diag(Fs^T Sin).
#[cube(launch_unchecked)]
fn kda_exit(
    u: &Tensor<f32>,
    fs: &Tensor<f32>,
    sin: &Tensor<f32>,
    dr: &mut Tensor<f32>,
    de: &mut Tensor<f32>,
    jobs: usize,
) {
    let job = checked_job(jobs);
    let tid = UNIT_POS as usize;
    let mut values = Shared::<[f32]>::new_slice(2048usize);
    let mut panel = Shared::<[f32]>::new_slice(512usize);
    #[unroll]
    for pass in 0usize..8usize {
        let idx = tid + pass * 256usize;
        values[idx] = u[job * 2048usize + idx];
    }
    sync_cube();
    let mut sums = Array::<f32>::new(8usize);
    times_state(values.as_slice(), fs, job, panel.as_mut_slice(), &mut sums);
    #[unroll]
    for pass in 0usize..8usize {
        dr[job * 2048usize + product_index(tid, pass)] = sums[pass];
    }
    if tid < 64usize {
        let mut sum = 0.0f32;
        for f in 0..64usize {
            let idx = job * 4096usize + f * 64usize + tid;
            sum += fs[idx] * sin[idx];
        }
        de[job * 64usize + tid] = sum;
    }
}

// B7 + B9. 11,392 bytes. dX = -diag(beta) Z Sin, dV = diag(beta) Z.
// Fuse the two vector dots in dBeta. No division even when beta is zero.
#[cube(launch_unchecked)]
fn kda_value(
    z: &Tensor<f32>,
    sin: &Tensor<f32>,
    k: &Tensor<f32>,
    p: &Tensor<f32>,
    beta: &Tensor<f32>,
    v: &Tensor<f32>,
    dx: &mut Tensor<f32>,
    dv: &mut Tensor<f32>,
    db: &mut Tensor<f32>,
    b: usize,
    t: usize,
    g: usize,
    n: usize,
    #[comptime] planes: bool,
) {
    let job = checked_job(b * g * n);
    let len = chunk_len(job, t, n);
    let kb = token_base(job, t, g, n);
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;
    let mut values = Shared::<[f32]>::new_slice(2048usize);
    let mut panel = Shared::<[f32]>::new_slice(512usize);
    let mut red = Shared::<[f32]>::new_slice(256usize);
    let mut scale = Shared::<[f32]>::new_slice(32usize);
    if tid < len {
        scale[tid] = beta[kb + tid * g];
    }
    #[unroll]
    for pass in 0usize..8usize {
        let idx = tid + pass * 256usize;
        values[idx] = z[job * 2048usize + idx];
    }
    sync_cube();
    let mut sums = Array::<f32>::new(8usize);
    times_state(values.as_slice(), sin, job, panel.as_mut_slice(), &mut sums);
    #[unroll]
    for block in 0usize..4usize {
        let i = ty + block * 8usize;
        let mut term = 0.0f32;
        #[unroll]
        for half in 0usize..2usize {
            let pass = 2usize * block + half;
            let idx = product_index(tid, pass);
            let off = job * 2048usize + idx;
            let mut xbar = 0.0f32;
            if i < len {
                let dest = (kb + i * g) * 64usize + idx % 64usize;
                dv[dest] = scale[i] * values[idx];
                xbar = -scale[i] * sums[pass];
                term += values[idx] * v[dest] - sums[pass] * (p[off] * k[dest]);
            }
            dx[off] = xbar;
        }
        let partial = reduce_wave32(term, red.as_mut_slice(), ty, tx, planes);
        if tx == 0usize && i < len {
            db[kb + i * g] = partial;
        }
    }
}

// B8a. 5,376 bytes. dL_ij = -beta_i <Z_i,U_j>. The last beta term needs
// the unscaled L_ij and the unscaled dot, including at a zero write gate.
#[cube(launch_unchecked)]
fn kda_lower(
    z: &Tensor<f32>,
    u: &Tensor<f32>,
    lower: &Tensor<f32>,
    meta: &Tensor<i32>,
    beta: &Tensor<f32>,
    dl: &mut Tensor<f32>,
    db: &mut Tensor<f32>,
    b: usize,
    t: usize,
    g: usize,
    n: usize,
    #[comptime] planes: bool,
) {
    let job = checked_job(b * g * n);
    let len = chunk_len(job, t, n);
    let kb = token_base(job, t, g, n);
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;
    let mut work = Shared::<[f32]>::new_slice(1024usize);
    let mut info = Shared::<[i32]>::new_slice(32usize);
    let mut scale = Shared::<[f32]>::new_slice(32usize);
    let mut red = Shared::<[f32]>::new_slice(256usize);
    if tid < 32usize {
        info[tid] = meta[job * 96usize + tid];
    }
    if tid < len {
        scale[tid] = beta[kb + tid * g];
    }
    let mut zu = Array::<f32>::new(4usize);
    #[unroll]
    for block in 0usize..4usize {
        zu[block] = 0.0f32;
    }
    for panel in 0..4usize {
        #[unroll]
        for half in 0usize..2usize {
            let i = tid / 16usize + 16usize * half;
            let col = tid % 16usize;
            let src = job * 2048usize + i * 64usize + panel * 16usize + col;
            work[col * 32usize + i] = z[src];
            work[512usize + col * 32usize + i] = u[src];
        }
        sync_cube();
        #[unroll]
        for block in 0usize..4usize {
            let i = ty + 8usize * block;
            if i < len && tx < i && info[tx] == info[i] {
                let mut dot = zu[block];
                #[unroll]
                for col in 0usize..16usize {
                    dot += work[col * 32usize + i] * work[512usize + col * 32usize + tx];
                }
                zu[block] = dot;
            }
        }
        sync_cube();
    }
    #[unroll]
    for block in 0usize..4usize {
        let i = ty + block * 8usize;
        dl[job * 1024usize + i * 32usize + tx] = if i < len {
            -scale[i] * zu[block]
        } else {
            0.0f32
        };
        let l = if tx < i {
            lower[lower_slot(job, i, tx)]
        } else {
            0.0f32
        };
        let term = reduce_wave32(zu[block] * l, red.as_mut_slice(), ty, tx, planes);
        if tx == 0usize && i < len {
            let idx = kb + i * g;
            let result = db[idx] - term;
            db[idx] = result;
        }
    }
}

// B2b / B8b. Owners are (job, eight-key tile). Within each key, tx is the
// target row i. A 32-lane reduction over targets gives one writer per source.
#[cube]
fn load_columns(
    k: &Tensor<f32>,
    gates: &Tensor<f32>,
    meta: &Tensor<i32>,
    alpha: &Tensor<f32>,
    keys: &mut [f32],
    buf: &mut [f32],
    raw: &mut [f32],
    info: &mut [i32],
    job: usize,
    first: usize,
    kb: usize,
    g: usize,
    len: usize,
) {
    let tid = UNIT_POS as usize;
    let j = tid / 8usize;
    let col = tid % 8usize;
    let d = first + col;
    let idx = col * 32usize + j;
    let src = (kb + j * g) * 64usize + d;
    keys[idx] = if j < len { k[src] } else { 0.0f32 };
    raw[idx] = if j < len { alpha[src] } else { 0.0f32 };
    buf[idx] = gates[job * 2048usize + j * 64usize + d];
    if tid < 32usize {
        info[tid] = meta[job * 96usize + tid];
    }
    if tid < 8usize {
        info[32usize + tid] = meta[job * 96usize + 32usize + first + tid];
    }
}

#[cube]
fn load_coeff(matrix: &Tensor<f32>, job: usize, coeff: &mut [f32]) {
    let tid = UNIT_POS as usize;
    #[unroll]
    for pass in 0usize..4usize {
        let idx = tid + pass * 256usize;
        coeff[idx] = matrix[job * 1024usize + idx];
    }
}

// Differentiate x * (P_i c + sum_j Gamma_ij h_j K_j) without a quotient.
// Just before row j, left contains the prefix through j-1. Multiplying it
// by Gamma_ij omits exactly the differentiated factor, even at alpha=0.
// The final target also carries an independent exit sweep with x=1.
#[allow(clippy::collapsible_if)] // The exit sweep only exists in the predictor kernel.
#[cube]
fn product_sweep(
    keys: &[f32],
    buf: &mut [f32],
    raw: &[f32],
    info: &[i32],
    coeff: &[f32],
    exit: &[f32],
    red: &mut [f32],
    totals: &mut Array<f32>,
    len: usize,
    x: f32,
    c: f32,
    e: f32,
    #[comptime] predictor: bool,
    #[comptime] planes: bool,
) -> f32 {
    let i = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let base = ty * 32usize;
    let mut left = c;
    let mut carry = e;
    let mut dkey = 0.0f32;
    let mut dalpha = 0.0f32;
    for j in 0..32usize {
        let mut key_term = 0.0f32;
        let mut alpha_term = 0.0f32;
        if i < len && j <= i && info[j] == info[i] {
            let gamma = interval(buf, base, info[32usize + ty], i, j);
            let reset = is_reset(info, j);
            let idx = base + j;
            let h = coeff[i * 32usize + j];
            if reset {
                left = 0.0f32;
            } else {
                alpha_term = x * gamma * left;
                left *= raw[idx];
            }
            key_term = x * gamma * h;
            left += h * keys[idx];
            if comptime![predictor] {
                if i + 1usize == len {
                    if reset {
                        carry = 0.0f32;
                    } else {
                        alpha_term += gamma * carry;
                        carry *= raw[idx];
                    }
                    key_term += gamma * exit[idx];
                    carry += exit[idx] * keys[idx];
                }
            }
        }
        let dk = reduce_wave32(key_term, red, ty, i, planes);
        let da = reduce_wave32(alpha_term, red, ty, i, planes);
        if i == j {
            dkey = dk;
            dalpha = da;
        }
    }
    totals[0usize] = dkey;
    totals[1usize] = dalpha;
    left
}

// B2b. 8,352 bytes. Loop over all read heads in a group before writing.
#[cube(launch_unchecked)]
fn kda_read_sweep(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    gates: &Tensor<f32>,
    meta: &Tensor<i32>,
    alpha: &Tensor<f32>,
    cq: &Tensor<f32>,
    da: &Tensor<f32>,
    dq: &mut Tensor<f32>,
    dk: &mut Tensor<f32>,
    dalpha: &mut Tensor<f32>,
    b: usize,
    t: usize,
    h: usize,
    g: usize,
    n: usize,
    #[comptime] planes: bool,
) {
    let owner = checked_job(b * g * n * 8usize);
    let job = owner / 8usize;
    let first = owner % 8usize * 8usize;
    let len = chunk_len(job, t, n);
    let kb = token_base(job, t, g, n);
    let i = UNIT_POS_X as usize;
    let d = first + UNIT_POS_Y as usize;
    let m = h / g;
    let mut keys = Shared::<[f32]>::new_slice(256usize);
    let mut buf = Shared::<[f32]>::new_slice(256usize);
    let mut raw = Shared::<[f32]>::new_slice(256usize);
    let mut info = Shared::<[i32]>::new_slice(40usize);
    let mut coeff = Shared::<[f32]>::new_slice(1024usize);
    let mut red = Shared::<[f32]>::new_slice(256usize);
    load_columns(
        k,
        gates,
        meta,
        alpha,
        keys.as_mut_slice(),
        buf.as_mut_slice(),
        raw.as_mut_slice(),
        info.as_mut_slice(),
        job,
        first,
        kb,
        g,
        len,
    );
    let mut key_sum = 0.0f32;
    let mut alpha_sum = 0.0f32;
    for head in 0..m {
        let hj = head_job(job, head, m, n);
        let dest = ((kb + i * g) * m + head) * 64usize + d;
        if head > 0usize {
            sync_cube();
        }
        load_coeff(da, hj, coeff.as_mut_slice());
        sync_cube();
        let x = if i < len { q[dest] } else { 0.0f32 };
        let c = cq[hj * 2048usize + i * 64usize + d];
        let mut totals = Array::<f32>::new(2usize);
        let dx = product_sweep(
            keys.as_slice(),
            buf.as_mut_slice(),
            raw.as_slice(),
            info.as_slice(),
            coeff.as_slice(),
            keys.as_slice(),
            red.as_mut_slice(),
            &mut totals,
            len,
            x,
            c,
            0.0f32,
            false,
            planes,
        );
        if i < len {
            dq[dest] = dx;
        }
        key_sum += totals[0usize];
        alpha_sum += totals[1usize];
    }
    if i < len {
        let dest = (kb + i * g) * 64usize + d;
        dk[dest] = key_sum;
        dalpha[dest] = if is_reset(info.as_slice(), i) {
            0.0f32
        } else {
            alpha_sum
        };
    }
}

// B8b. 9,376 bytes. Add both endpoints of L and the exit contribution.
// Each destination is read and written by exactly the same owner.
#[cube(launch_unchecked)]
fn kda_predict_sweep(
    k: &Tensor<f32>,
    gates: &Tensor<f32>,
    meta: &Tensor<i32>,
    alpha: &Tensor<f32>,
    dx: &Tensor<f32>,
    dl: &Tensor<f32>,
    dr: &Tensor<f32>,
    de: &Tensor<f32>,
    dk: &mut Tensor<f32>,
    dalpha: &mut Tensor<f32>,
    b: usize,
    t: usize,
    g: usize,
    n: usize,
    #[comptime] planes: bool,
) {
    let owner = checked_job(b * g * n * 8usize);
    let job = owner / 8usize;
    let first = owner % 8usize * 8usize;
    let len = chunk_len(job, t, n);
    let kb = token_base(job, t, g, n);
    let i = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let d = first + ty;
    let tid = ty * 32usize + i;
    let mut keys = Shared::<[f32]>::new_slice(256usize);
    let mut buf = Shared::<[f32]>::new_slice(256usize);
    let mut raw = Shared::<[f32]>::new_slice(256usize);
    let mut exit = Shared::<[f32]>::new_slice(256usize);
    let mut info = Shared::<[i32]>::new_slice(40usize);
    let mut coeff = Shared::<[f32]>::new_slice(1024usize);
    let mut red = Shared::<[f32]>::new_slice(256usize);
    load_columns(
        k,
        gates,
        meta,
        alpha,
        keys.as_mut_slice(),
        buf.as_mut_slice(),
        raw.as_mut_slice(),
        info.as_mut_slice(),
        job,
        first,
        kb,
        g,
        len,
    );
    load_coeff(dl, job, coeff.as_mut_slice());
    exit[tid] = dr[job * 2048usize + i * 64usize + d];
    sync_cube();
    let x = keys[tid];
    let c = dx[job * 2048usize + i * 64usize + d];
    let e = de[job * 64usize + d];
    let mut totals = Array::<f32>::new(2usize);
    let target = product_sweep(
        keys.as_slice(),
        buf.as_mut_slice(),
        raw.as_slice(),
        info.as_slice(),
        coeff.as_slice(),
        exit.as_slice(),
        red.as_mut_slice(),
        &mut totals,
        len,
        x,
        c,
        e,
        true,
        planes,
    );
    if i < len {
        let dest = (kb + i * g) * 64usize + d;
        let key_sum = dk[dest] + target + totals[0usize];
        let alpha_sum = dalpha[dest] + totals[1usize];
        dk[dest] = key_sum;
        dalpha[dest] = if is_reset(info.as_slice(), i) {
            0.0f32
        } else {
            alpha_sum
        };
    }
}

// Each group uses two cubes, one per 32-row half of the value axis.
// A 32-lane row owns two columns per lane and keeps the update in registers
// for all query heads, so state is read once and written once.
#[cube(launch_unchecked)]
fn kda_recurrent_step_kernel(
    state: &Tensor<f32>,
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    alpha: &Tensor<f32>,
    beta: &Tensor<f32>,
    out: &mut Tensor<f32>,
    next: &mut Tensor<f32>,
    jobs: usize,
    #[comptime] heads_per_group: usize,
    #[comptime] planes: bool,
) {
    let job = checked_job(jobs);
    let bg = job / 2usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;
    let kv = bg * 64usize;
    let qb = kv * heads_per_group;
    let mut queries = Shared::<[f32]>::new_slice(512usize);
    let mut red = Shared::<[f32]>::new_slice(256usize);
    if tid < 64usize {
        red[tid] = k[kv + tid];
        red[64usize + tid] = alpha[kv + tid];
    }
    #[unroll]
    for pass in 0usize..2usize {
        let i = tid + pass * 256usize;
        if i < heads_per_group * 64usize {
            queries[i] = q[qb + i];
        }
    }
    sync_cube();
    let k0 = red[tx];
    let k1 = red[tx + 32usize];
    let a0 = red[tx + 64usize];
    let a1 = red[tx + 96usize];
    // The portable reduction reuses the key and decay storage (3 KiB total).
    if comptime![!planes] {
        sync_cube();
    }
    let strength = beta[bg];
    for step in 0usize..4usize {
        let r = job % 2usize * 32usize + ty + step * 8usize;
        let idx = (kv + r) * 64usize + tx;
        let p0 = state[idx] * a0;
        let p1 = state[idx + 32usize] * a1;
        let pred = reduce_wave32(p0 * k0 + p1 * k1, red.as_mut_slice(), ty, tx, planes);
        let u = (v[kv + r] - pred) * strength;
        let n0 = p0 + u * k0;
        let n1 = p1 + u * k1;
        next[idx] = n0;
        next[idx + 32usize] = n1;
        #[unroll]
        for qh in 0usize..heads_per_group {
            let col = qh * 64usize + tx;
            let part = n0 * queries[col] + n1 * queries[col + 32usize];
            let dot = reduce_wave32(part, red.as_mut_slice(), ty, tx, planes);
            if tx == 0usize {
                out[qb + qh * 64usize + r] = dot;
            }
        }
    }
}

// Burn dispatch, fusion metadata and five-parent checkpoint rule.
fn kda_recurrent_meta(
    state: &TensorSpec,
    q: &TensorSpec,
    _k: &TensorSpec,
    _v: &TensorSpec,
    _alpha: &TensorSpec,
    _beta: &TensorSpec,
) -> (TensorSpec, TensorSpec) {
    (q.clone(), state.clone())
}

fn kda_fwd_raw_meta(
    q: &TensorSpec,
    k: &TensorSpec,
    _v: &TensorSpec,
    _alpha: &TensorSpec,
    _beta: &TensorSpec,
    _doc_id: &TensorSpec,
) -> (
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
) {
    let b = q.shape[0];
    let t = q.shape[1];
    let g = k.shape[2];
    let n_chunks = t.div_ceil(CHUNK);
    let s_in = TensorSpec::new(Shape::new([b, g, n_chunks, HD, HD]), q.dtype);
    let u = TensorSpec::new(Shape::new([b, g, n_chunks, CHUNK, HD]), q.dtype);
    let meta = TensorSpec::new(Shape::new([b, g, n_chunks, 96]), DType::I32);
    let lower = TensorSpec::new(Shape::new([b, g, n_chunks, LOWER]), q.dtype);
    let read = TensorSpec::new(Shape::new([b, q.shape[2], n_chunks, READ]), q.dtype);
    (
        q.clone(),
        s_in,
        u.clone(),
        u.clone(),
        u.clone(),
        u,
        meta,
        lower,
        read,
    )
}

fn kda_bwd_meta(
    _do_: &TensorSpec,
    q: &TensorSpec,
    k: &TensorSpec,
    v: &TensorSpec,
    alpha: &TensorSpec,
    beta: &TensorSpec,
    _s_in: &TensorSpec,
    _u: &TensorSpec,
    _gates: &TensorSpec,
    _p: &TensorSpec,
    _r: &TensorSpec,
    _meta: &TensorSpec,
    _lower: &TensorSpec,
    _read: &TensorSpec,
) -> (TensorSpec, TensorSpec, TensorSpec, TensorSpec, TensorSpec) {
    (q.clone(), k.clone(), v.clone(), alpha.clone(), beta.clone())
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraKdaExt: Backend {
    #[fusion(dtype = q, shape = q)]
    fn kda_bshd_fwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        doc_id: IntTensor<Self>,
    ) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraKdaRawExt: Backend {
    #[fusion(meta = kda_recurrent_meta)]
    fn kda_recurrent_step(
        state: FloatTensor<Self>,
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = kda_fwd_raw_meta)]
    fn kda_bshd_fwd_raw(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        doc_id: IntTensor<Self>,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        IntTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );

    #[fusion(meta = kda_bwd_meta)]
    fn kda_bshd_bwd(
        do_: FloatTensor<Self>,
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        s_in: FloatTensor<Self>,
        u: FloatTensor<Self>,
        gates: FloatTensor<Self>,
        p: FloatTensor<Self>,
        r: FloatTensor<Self>,
        meta: IntTensor<Self>,
        lower: FloatTensor<Self>,
        read: FloatTensor<Self>,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );
}

#[derive(Debug)]
struct KdaGrad;

impl<B: KoraKdaRawExt> Backward<B, 5> for KdaGrad {
    type State = (
        [NodeId; 5],
        FloatTensor<B>,
        FloatTensor<B>,
        FloatTensor<B>,
        FloatTensor<B>,
        FloatTensor<B>,
        IntTensor<B>,
        FloatTensor<B>,
        FloatTensor<B>,
    );

    fn backward(
        self,
        ops: Ops<Self::State, 5>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let do_ = grads.consume::<B>(&ops.node);
        let (ids, s_in, u, gates, p, r, meta, lower, read) = ops.state;
        let q = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[0]);
        let k = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[1]);
        let v = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[2]);
        let alpha = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[3]);
        let beta = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[4]);

        let (dq, dk, dv, d_alpha, d_beta) = B::kda_bshd_bwd(
            do_, q, k, v, alpha, beta, s_in, u, gates, p, r, meta, lower, read,
        );
        let d_all = [dq, dk, dv, d_alpha, d_beta];
        for (parent, grad) in ops.parents.into_iter().zip(d_all) {
            if let Some(node) = parent {
                grads.register::<B>(node.id, grad);
            }
        }
    }
}

impl<B: KoraKdaExt + KoraKdaRawExt, C: CheckpointStrategy> KoraKdaExt for Autodiff<B, C> {
    fn kda_bshd_fwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        doc_id: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        let prep = <KdaGrad as Backward<B, 5>>::prepare::<C>(
            KdaGrad,
            [q.node(), k.node(), v.node(), alpha.node(), beta.node()],
        )
        .compute_bound()
        .stateful();
        match prep {
            OpsKind::Tracked(mut op) => {
                let ids = [
                    op.checkpoint(&q),
                    op.checkpoint(&k),
                    op.checkpoint(&v),
                    op.checkpoint(&alpha),
                    op.checkpoint(&beta),
                ];
                let (out, s_in, u, gates, p, r, meta, lower, read) = B::kda_bshd_fwd_raw(
                    q.into_primitive(),
                    k.into_primitive(),
                    v.into_primitive(),
                    alpha.into_primitive(),
                    beta.into_primitive(),
                    doc_id,
                );
                op.finish((ids, s_in, u, gates, p, r, meta, lower, read), out)
            }
            OpsKind::UnTracked(op) => {
                let out = B::kda_bshd_fwd(
                    q.into_primitive(),
                    k.into_primitive(),
                    v.into_primitive(),
                    alpha.into_primitive(),
                    beta.into_primitive(),
                    doc_id,
                );
                op.finish(out)
            }
        }
    }
}

impl KoraKdaExt for CubeBackend {
    fn kda_bshd_fwd(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        alpha: CubeTensor,
        beta: CubeTensor,
        doc_id: CubeTensor,
    ) -> CubeTensor {
        kda_forward(q, k, v, alpha, beta, doc_id, false).0
    }
}

fn checked_size(dims: &[usize]) -> usize {
    dims.iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .expect("KDA shape overflow")
}

fn grid_1d(client: &Client, jobs: usize) -> CubeCount {
    let gx = jobs.min(65_535);
    let gy = jobs.div_ceil(gx);
    let limit = client.properties().hardware.max_cube_count;
    assert!(gx <= limit.0 as usize && gy <= limit.1 as usize);
    assert!(checked_size(&[gx, gy]) <= u32::MAX as usize);
    CubeCount::Static(gx as u32, gy as u32, 1)
}

fn check_inputs(
    q: &CubeTensor,
    k: &CubeTensor,
    v: &CubeTensor,
    alpha: &CubeTensor,
    beta: &CubeTensor,
) -> [usize; 5] {
    let [b, t, h, d] = q.meta.shape.dims::<4>();
    let g = k.meta.shape.dims::<4>()[2];
    let n = t.div_ceil(CHUNK);
    assert!(b > 0 && t > 0 && g > 0 && h >= g && h.is_multiple_of(g));
    assert_eq!(d, HD);
    for tensor in [q, k, v, alpha, beta] {
        assert_eq!(tensor.dtype, DType::F32);
        assert_eq!(tensor.device, q.device);
    }
    for tensor in [k, v, alpha] {
        assert_eq!(tensor.meta.shape.dims::<4>(), [b, t, g, HD]);
    }
    assert_eq!(beta.meta.shape.dims::<3>(), [b, t, g]);

    // Check padded scratch, including per-head cQ/dA, before the first
    // unchecked launch. These maxima also bound all smaller job products.
    let max_page = q.client.properties().memory.max_page_size;
    for shape in [
        &[b, t, h, HD][..],
        &[b, t, g, HD],
        &[b, t, g],
        &[b, t],
        &[b, g, n, HD, HD],
        &[b, g, n, CHUNK, HD],
        &[b, g, n, CHUNK, CHUNK],
        &[b, g, n, HD],
        &[b, g, n, 96],
        &[b, h, n, CHUNK, HD],
        &[b, h, n, CHUNK, CHUNK],
    ] {
        let bytes = checked_size(shape)
            .checked_mul(4)
            .expect("KDA byte size overflow");
        assert!(
            bytes <= u32::MAX as usize && bytes as u64 <= max_page,
            "KDA allocation exceeds the address or device limit: {shape:?}"
        );
    }
    [b, t, h, g, n]
}

fn alloc_f32<const D: usize>(proto: &CubeTensor, shape: [usize; D]) -> CubeTensor {
    CubeBackend::float_empty(Shape::new(shape), &proto.device, FloatDType::F32)
}

// Keep tensor binding order visible at each call site. All launches are
// ordered on Q's client. Each output is a fresh allocation or a disjoint
// per-lane update of an earlier result, bound just once in that launch.
macro_rules! launch {
    ($q:ident, $jobs:expr, $kernel:ident, [$($buf:ident),+], $($arg:expr),+ $(,)?) => {{
        $kernel::launch_unchecked(
            &$q.client, grid_1d(&$q.client, $jobs), CubeDim::new_2d(32, 8),
            $($buf.clone().into_tensor_arg(),)+ $($arg),+
        );
    }};
}

// Only tracked operations register cache outputs with Fusion. With no
// checkpoint, both optional stores disappear at kernel expansion time.
fn kda_forward(
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    alpha: CubeTensor,
    beta: CubeTensor,
    doc_id: CubeTensor,
    tracked: bool,
) -> (
    CubeTensor,
    Option<(
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
    )>,
) {
    let [q, k, v, alpha, beta, doc_id] = [q, k, v, alpha, beta, doc_id].map(into_contiguous);
    let [b, t, h, g, n] = check_inputs(&q, &k, &v, &alpha, &beta);
    assert_eq!(doc_id.meta.shape.dims::<1>(), [checked_size(&[b, t])]);
    assert_eq!(doc_id.device, q.device);
    assert_eq!(doc_id.dtype, DType::I32);
    let lower = tracked.then(|| alloc_f32(&q, [b, g, n, LOWER]));
    let jobs = checked_size(&[b, g, n]);
    let heads = checked_size(&[b, h, n]);
    let scan = checked_size(&[b, g, 8]);
    let planes = supports_plane_reduce32(&q.client);
    let tile = || alloc_f32(&q, [b, g, n, CHUNK, HD]);
    let (gates, p, r) = (tile(), tile(), tile());
    let meta = CubeBackend::int_empty(Shape::new([b, g, n, 96]), &q.device, IntDType::I32);
    let sin = alloc_f32(&q, [b, g, n, HD, HD]);
    let u = tile();
    let out = alloc_f32(&q, [b, t, h, HD]);

    // SAFETY: check_inputs bounds all contiguous FP32/I32 accesses.
    // Padded rows are initialized in every producer, including tails.
    let read = unsafe {
        launch!(
            q,
            jobs,
            kda_prefix,
            [alpha, k, doc_id, gates, p, r, meta],
            b,
            t,
            g,
            n
        );
        let (w, u0) = (tile(), tile());
        launch!(
            q,
            jobs,
            kda_solve,
            [k, gates, meta, beta, p, v, w, u0],
            lower.clone().map(|x| x.into_tensor_arg()).into(),
            b,
            t,
            g,
            n
        );
        launch!(
            q,
            scan,
            kda_forward_scan,
            [w, u0, r, p, sin, u],
            b,
            t,
            g,
            n,
            planes
        );
        drop((w, u0));
        let read = tracked.then(|| alloc_f32(&q, [b, h, n, READ]));
        launch!(
            q,
            heads,
            kda_read,
            [q, k, gates, meta, p, sin, u, out],
            read.clone().map(|x| x.into_tensor_arg()).into(),
            b,
            t,
            h,
            g,
            n
        );
        read
    };
    (
        out,
        lower
            .zip(read)
            .map(|(lower, read)| (sin, u, gates, p, r, meta, lower, read)),
    )
}

impl KoraKdaRawExt for CubeBackend {
    fn kda_recurrent_step(
        state: CubeTensor,
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        alpha: CubeTensor,
        beta: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let [state, q, k, v, alpha, beta] = [state, q, k, v, alpha, beta].map(into_contiguous);
        let [b, h, d] = q.meta.shape.dims::<3>();
        let g = k.meta.shape.dims::<3>()[1];
        assert!(b > 0 && g > 0 && h >= g && h.is_multiple_of(g) && h / g <= 8);
        assert_eq!(d, HD);
        for tensor in [&state, &q, &k, &v, &alpha, &beta] {
            assert_eq!(tensor.dtype, DType::F32);
            assert_eq!(tensor.device, q.device);
        }
        assert_eq!(state.meta.shape.dims::<4>(), [b, g, HD, HD]);
        for tensor in [&k, &v, &alpha] {
            assert_eq!(tensor.meta.shape.dims::<3>(), [b, g, HD]);
        }
        assert_eq!(beta.meta.shape.dims::<2>(), [b, g]);
        // State is the largest binding even at eight queries per group.
        let bytes = checked_size(&[b, g, HD, HD, 4]);
        assert!(
            bytes <= u32::MAX as usize
                && bytes as u64 <= q.client.properties().memory.max_page_size
        );
        let jobs = b * g * 2;
        let out = alloc_f32(&q, [b, h, HD]);
        let next = alloc_f32(&q, [b, g, HD, HD]);
        // SAFETY: all contiguous bindings are checked above. Each half writes
        // disjoint rows of both fresh outputs, including on the padded grid.
        unsafe {
            launch!(
                q,
                jobs,
                kda_recurrent_step_kernel,
                [state, q, k, v, alpha, beta, out, next],
                jobs,
                h / g,
                supports_plane_reduce32(&q.client)
            );
        }
        (out, next)
    }

    fn kda_bshd_fwd_raw(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        alpha: CubeTensor,
        beta: CubeTensor,
        doc_id: CubeTensor,
    ) -> (
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
    ) {
        let (out, cache) = kda_forward(q, k, v, alpha, beta, doc_id, true);
        let (sin, u, gates, p, r, meta, lower, read) = cache.expect("tracked KDA cache");
        (out, sin, u, gates, p, r, meta, lower, read)
    }

    fn kda_bshd_bwd(
        do_: CubeTensor,
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        alpha: CubeTensor,
        beta: CubeTensor,
        s_in: CubeTensor,
        u: CubeTensor,
        gates: CubeTensor,
        p: CubeTensor,
        r: CubeTensor,
        meta: CubeTensor,
        lower: CubeTensor,
        read: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        let [grad, q, k, v, alpha, beta] = [do_, q, k, v, alpha, beta].map(into_contiguous);
        let [sin, u, gates, p, r, meta, lower, read] =
            [s_in, u, gates, p, r, meta, lower, read].map(into_contiguous);
        let [b, t, h, g, n] = check_inputs(&q, &k, &v, &alpha, &beta);
        for tensor in [&grad, &sin, &u, &gates, &p, &r, &lower, &read] {
            assert_eq!(tensor.dtype, DType::F32);
            assert_eq!(tensor.device, q.device);
        }
        assert_eq!(grad.meta.shape.dims::<4>(), [b, t, h, HD]);
        assert_eq!(sin.meta.shape.dims::<5>(), [b, g, n, HD, HD]);
        for tensor in [&u, &gates, &p, &r] {
            assert_eq!(tensor.meta.shape.dims::<5>(), [b, g, n, CHUNK, HD]);
        }
        assert_eq!(meta.dtype, DType::I32);
        assert_eq!(meta.device, q.device);
        assert_eq!(meta.meta.shape.dims::<4>(), [b, g, n, 96]);
        assert_eq!(lower.meta.shape.dims::<4>(), [b, g, n, LOWER]);
        assert_eq!(read.meta.shape.dims::<4>(), [b, h, n, READ]);
        let jobs = checked_size(&[b, g, n]);
        let heads = checked_size(&[b, h, n]);
        let scan = checked_size(&[b, g, 8]);
        let columns = checked_size(&[jobs, 8]);
        let planes = supports_plane_reduce32(&q.client);
        let tile = || alloc_f32(&q, [b, g, n, CHUNK, HD]);
        let dq = alloc_f32(&q, [b, t, h, HD]);
        let dk = alloc_f32(&q, [b, t, g, HD]);
        let dv = alloc_f32(&q, [b, t, g, HD]);
        let dalpha = alloc_f32(&q, [b, t, g, HD]);
        let db = alloc_f32(&q, [b, t, g]);

        // SAFETY: same bounds as forward, plus validated checkpoint and
        // upstream shapes. B8a and B8b update disjoint entries in order.
        unsafe {
            let cq = alloc_f32(&q, [b, h, n, CHUNK, HD]);
            let da = alloc_f32(&q, [b, h, n, CHUNK, CHUNK]);
            launch!(
                q,
                heads,
                kda_read_partials,
                [grad, u, sin, cq, da],
                b,
                t,
                h,
                g,
                n
            );
            launch!(
                q,
                columns,
                kda_read_sweep,
                [q, k, gates, meta, alpha, cq, da, dq, dk, dalpha],
                b,
                t,
                h,
                g,
                n,
                planes
            );
            drop((cq, da));
            let (y, z0) = (tile(), tile());
            launch!(
                q,
                jobs,
                kda_du_solve,
                [read, lower, beta, r, grad, y, z0],
                b,
                t,
                h,
                g,
                n
            );
            drop((read, r));
            let ds = alloc_f32(&q, [b, g, n, HD, HD]);
            launch!(
                q,
                checked_size(&[jobs, 2]),
                kda_ds,
                [q, p, grad, ds],
                b,
                t,
                h,
                g,
                n
            );
            drop(grad);
            let fs = alloc_f32(&q, [b, g, n, HD, HD]);
            let z = tile();
            launch!(
                q,
                scan,
                kda_reverse_scan,
                [y, z0, k, p, beta, ds, fs, z],
                b,
                t,
                g,
                n,
                planes
            );
            drop((y, z0, ds));
            let dr = tile();
            let de = alloc_f32(&q, [b, g, n, HD]);
            launch!(q, jobs, kda_exit, [u, fs, sin, dr, de], jobs);
            drop(fs);
            let dx = tile();
            launch!(
                q,
                jobs,
                kda_value,
                [z, sin, k, p, beta, v, dx, dv, db],
                b,
                t,
                g,
                n,
                planes
            );
            drop((sin, p));
            let dl = alloc_f32(&q, [b, g, n, CHUNK, CHUNK]);
            launch!(
                q,
                jobs,
                kda_lower,
                [z, u, lower, meta, beta, dl, db],
                b,
                t,
                g,
                n,
                planes
            );
            drop((lower, z, u));
            launch!(
                q,
                columns,
                kda_predict_sweep,
                [k, gates, meta, alpha, dx, dl, dr, de, dk, dalpha],
                b,
                t,
                g,
                n,
                planes
            );
        }
        (dq, dk, dv, dalpha, db)
    }
}

/// One FP32 decode step. The caller resets state and alpha on BOS.
/// State is `[B,G,value,key]`, Q is `[B,H,D]`, K/V/alpha are `[B,G,D]`,
/// and beta is `[B,G]`. Returns the grouped readout and the updated state.
pub fn kda_deltanet_recurrent_step(
    state: BT<4>,
    q: BT<3>,
    k: BT<3>,
    v: BT<3>,
    alpha: BT<3>,
    beta: BT<2>,
) -> (BT<3>, BT<4>) {
    let [b, h, d] = q.dims();
    let g = k.dims()[1];
    assert!(b > 0 && d > 0 && g > 0 && h >= g && h.is_multiple_of(g));
    assert_eq!(state.dims(), [b, g, d, d]);
    assert_eq!(k.dims(), [b, g, d]);
    assert_eq!(v.dims(), [b, g, d]);
    assert_eq!(alpha.dims(), [b, g, d]);
    assert_eq!(beta.dims(), [b, g]);
    let device = q.device();
    if d == HD
        && h / g <= 8
        && !device.is_autodiff()
        && supports_deltanet_cube(&device)
        && [
            state.dtype(),
            q.dtype(),
            k.dtype(),
            v.dtype(),
            alpha.dtype(),
            beta.dtype(),
        ] == [DType::F32; 6]
    {
        let (out, next) = <Dispatch as KoraKdaRawExt>::kda_recurrent_step(
            state.into_dispatch(),
            q.into_dispatch(),
            k.into_dispatch(),
            v.into_dispatch(),
            alpha.into_dispatch(),
            beta.into_dispatch(),
        );
        return (BT::from_dispatch(out), BT::from_dispatch(next));
    }
    let p = state * alpha.unsqueeze_dim::<4>(2);
    let pred = p
        .clone()
        .matmul(k.clone().unsqueeze_dim::<4>(3))
        .squeeze_dim::<3>(3);
    let u = (v - pred) * beta.unsqueeze_dim::<3>(2);
    let next = p + u.unsqueeze_dim::<4>(3).matmul(k.unsqueeze_dim::<4>(2));
    let queries = q.reshape([b, g, h / g, d]).swap_dims(2, 3);
    let out = next
        .clone()
        .matmul(queries)
        .swap_dims(2, 3)
        .reshape([b, h, d]);
    (out, next)
}

fn sequence_shape(
    q: &BT<4>,
    k: &BT<4>,
    v: &BT<4>,
    alpha: &BT<4>,
    beta: &BT<3>,
    docs: &BT<1, Int>,
) -> [usize; 4] {
    let [b, t, h, d] = q.dims();
    let g = k.dims()[2];
    assert!(b > 0 && t > 0 && d > 0 && g > 0 && h >= g && h.is_multiple_of(g));
    assert_eq!(k.dims(), [b, t, g, d]);
    assert_eq!(v.dims(), [b, t, g, d]);
    assert_eq!(alpha.dims(), [b, t, g, d]);
    assert_eq!(beta.dims(), [b, t, g]);
    assert_eq!(docs.dims(), [checked_size(&[b, t])]);
    [b, t, g, d]
}

/// Differentiable sequential reference for `[B,T,H,D]` queries and `[B,T,G,D]`
/// keys, values and decays. A document starts at position zero or an adjacent
/// change in the flattened `[B*T]` document IDs, even if an old ID recurs.
pub fn kda_deltanet_step_ref(
    q: BT<4>,
    k: BT<4>,
    v: BT<4>,
    alpha: BT<4>,
    beta: BT<3>,
    doc_id: &BT<1, Int>,
) -> BT<4> {
    let [b, t, g, d] = sequence_shape(&q, &k, &v, &alpha, &beta, doc_id);
    let docs = doc_id.clone().reshape([b, t]);
    let mut state = BT::<4>::zeros([b, g, d, d], &q.device());
    let mut outputs = Vec::with_capacity(t);
    for pos in 0..t {
        let row = |x: &BT<4>| x.clone().narrow(1, pos, 1).squeeze_dim::<3>(1);
        let cur = docs.clone().narrow(1, pos, 1);
        let reset = if pos == 0 {
            cur.clone().equal(cur)
        } else {
            cur.not_equal(docs.clone().narrow(1, pos - 1, 1))
        };
        // Mask both operands, keeping a zero derivative attached to alpha
        // even for an all-BOS batch or a single-token input.
        let s_mask = reset.clone().reshape([b, 1, 1, 1]).expand([b, g, d, d]);
        let a_mask = reset.reshape([b, 1, 1]).expand([b, g, d]);
        let (out, next) = kda_deltanet_recurrent_step(
            state.mask_fill(s_mask, 0.0f32),
            row(&q),
            row(&k),
            row(&v),
            row(&alpha).mask_fill(a_mask, 0.0f32),
            beta.clone().narrow(1, pos, 1).squeeze_dim::<2>(1),
        );
        outputs.push(out.unsqueeze_dim::<4>(1));
        state = next;
    }
    BT::cat(outputs, 1)
}

/// Grouped channel-wise DeltaNet. Normalized Q/K and all floating inputs
/// are FP32, alpha is in `[0,1]` and beta is in `[0,2]`. AMP affects projections
/// outside the operation. Flex and other head widths use the sequential graph.
pub fn kda_deltanet_bshd_cube(
    q: BT<4>,
    k: BT<4>,
    v: BT<4>,
    alpha: BT<4>,
    beta: BT<3>,
    doc_id: &BT<1, Int>,
    amp: AmpPrecision,
) -> BT<4> {
    let _ = amp;
    let [_, _, _, d] = sequence_shape(&q, &k, &v, &alpha, &beta, doc_id);
    if d != HD
        || [q.dtype(), k.dtype(), v.dtype(), alpha.dtype(), beta.dtype()] != [DType::F32; 5]
        || doc_id.dtype() != DType::I32
        || !supports_deltanet_cube(&q.device())
    {
        return kda_deltanet_step_ref(q, k, v, alpha, beta, doc_id);
    }
    BT::from_dispatch(<Dispatch as KoraKdaExt>::kda_bshd_fwd(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        alpha.into_dispatch(),
        beta.into_dispatch(),
        doc_id.clone().into_dispatch(),
    ))
}

// Deterministic fixtures shared by the live audit and offline tests.
fn splitmix_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let unit = ((z >> 40) as f32) * (1.0 / 16_777_216.0);
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

fn l2_normalize_rows(data: &mut [f32], row_dim: usize) {
    for chunk in data.chunks_exact_mut(row_dim) {
        let norm_sq: f32 = chunk.iter().map(|&x| x * x).sum();
        let inv = 1.0 / norm_sq.sqrt().max(1.0e-6);
        for x in chunk.iter_mut() {
            *x *= inv;
        }
    }
}

const NAMES: [&str; 6] = ["out", "dq", "dk", "dv", "d_alpha", "d_beta"];
type Results = [Vec<f32>; 6];

#[derive(Clone)]
struct Fixture {
    b: usize,
    t: usize,
    h: usize,
    g: usize,
    d: usize,
    docs: Vec<i32>,
    inputs: [Vec<f32>; 5],
    upstream: Vec<f32>,
}

#[derive(Clone, Copy)]
enum Path {
    Sequential,
    Scalar,
    Cube,
}

impl Fixture {
    fn new(b: usize, t: usize, h: usize, g: usize, d: usize) -> Self {
        let seed = 1009 * t as u64;
        let mut q = splitmix_f32(seed, b * t * h * d, 1.0);
        let mut k = splitmix_f32(seed + 1, b * t * g * d, 1.0);
        l2_normalize_rows(&mut q, d);
        l2_normalize_rows(&mut k, d);
        let v = splitmix_f32(seed + 2, k.len(), 0.45);
        let mut alpha = splitmix_f32(seed + 3, k.len(), 0.14);
        let mut beta = splitmix_f32(seed + 4, b * t * g, 0.96);
        for (row, a) in alpha.chunks_exact_mut(d).enumerate() {
            let pos = row / g % t;
            for x in a.iter_mut() {
                *x += 0.86;
            }
            match pos % 32 {
                0 if pos > 0 => a[3 % d] = 0.0,
                2 | 9 => a[0] = 0.0,
                3 => a[1 % d] = 0.499_999,
                4 => a[1 % d] = 0.5,
                5 => a[2 % d] = 0.500_001,
                6 => a[0] = 1.0e-18,
                8 => a[0] = 1.0,
                31 => a[0] = 0.125,
                _ => {}
            }
            beta[row] = match pos % 19 {
                1 => 1.99,
                3 => 2.0,
                5 => 0.0,
                6 => 0.5,
                8 => 1.0,
                _ => beta[row] + 1.0,
            };
        }
        let mut docs = vec![0; b * t];
        for batch in 0..b {
            let mut id = 0;
            for pos in 0..t {
                // Repeated IDs separated by a different ID are distinct runs.
                if batch == 0 && [7, 13, 31, 32, 33, 63, 64, 83, 136].contains(&pos) {
                    id ^= 1;
                }
                docs[batch * t + pos] = id;
            }
        }
        Self {
            b,
            t,
            h,
            g,
            d,
            docs,
            inputs: [q, k, v, alpha, beta],
            upstream: splitmix_f32(seed + 5, b * t * h * d, 0.35),
        }
    }

    fn equalize(&mut self) {
        for row in self.inputs[3].chunks_exact_mut(self.d) {
            let x = row[0];
            row.fill(x);
        }
    }

    fn reset(&self, token: usize) -> bool {
        token.is_multiple_of(self.t) || self.docs[token] != self.docs[token - 1]
    }

    fn decode(&self, state: &[f32], device: &Device) -> [Vec<f32>; 2] {
        let (b, h, g, d) = (self.b, self.h, self.g, self.d);
        let [q, k, v, alpha, beta] = &self.inputs;
        let tensor = |data: &Vec<f32>, heads| {
            BT::<3>::from_data(TensorData::new(data.clone(), [b, heads, d]), device)
        };
        let (out, next) = kda_deltanet_recurrent_step(
            BT::from_data(TensorData::new(state.to_vec(), [b, g, d, d]), device),
            tensor(q, h),
            tensor(k, g),
            tensor(v, g),
            tensor(alpha, g),
            BT::from_data(TensorData::new(beta.clone(), [b, g]), device),
        );
        [out.into_data(), next.into_data()].map(|x| x.try_into_vec::<f32>().unwrap())
    }

    fn run(&self, device: &Device, path: Path) -> Results {
        let (b, t, h, g, d) = (self.b, self.t, self.h, self.g, self.d);
        let [q, k, v, a, beta] = &self.inputs;
        let tensor = |data: &Vec<f32>, heads| {
            BT::<4>::from_data(TensorData::new(data.clone(), [b, t, heads, d]), device)
        };
        let q = tensor(q, h).require_grad();
        let k = tensor(k, g).require_grad();
        let v = tensor(v, g).require_grad();
        let beta =
            BT::<3>::from_data(TensorData::new(beta.clone(), [b, t, g]), device).require_grad();
        let docs = BT::<1, Int>::from_data(TensorData::new(self.docs.clone(), [b * t]), device);
        let grad = tensor(&self.upstream, h);
        let (out, da, grads) = if matches!(path, Path::Scalar) {
            let scalar = a.chunks_exact(d).map(|row| row[0]).collect::<Vec<_>>();
            let a = BT::<3>::from_data(TensorData::new(scalar, [b, t, g]), device).require_grad();
            let out = crate::kernels_deltanet::gated_deltanet_step_ref(
                q.clone(),
                k.clone(),
                v.clone(),
                a.clone(),
                beta.clone(),
                &docs,
            );
            let grads = (out.clone() * grad).sum().backward();
            (out, a.grad(&grads).unwrap().into_data(), grads)
        } else {
            let a = tensor(a, g).require_grad();
            let out = if matches!(path, Path::Cube) {
                kda_deltanet_bshd_cube(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    a.clone(),
                    beta.clone(),
                    &docs,
                    AmpPrecision::F32,
                )
            } else {
                kda_deltanet_step_ref(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    a.clone(),
                    beta.clone(),
                    &docs,
                )
            };
            let grads = (out.clone() * grad).sum().backward();
            (out, a.grad(&grads).unwrap().into_data(), grads)
        };
        [
            out.into_data(),
            q.grad(&grads).unwrap().into_data(),
            k.grad(&grads).unwrap().into_data(),
            v.grad(&grads).unwrap().into_data(),
            da,
            beta.grad(&grads).unwrap().into_data(),
        ]
        .map(|x| x.try_into_vec::<f32>().unwrap())
    }

    fn check_resets(&self, result: &Results) -> Result<(), String> {
        for (token, row) in result[4].chunks_exact(self.g * self.d).enumerate() {
            if self.reset(token) && row.iter().any(|&x| x != 0.0) {
                return Err(format!("nonzero d_alpha at reset token {token}"));
            }
        }
        Ok(())
    }
}

fn collapse_alpha(result: &mut Results, d: usize) {
    result[4] = result[4]
        .chunks_exact(d)
        .map(|row| row.iter().sum())
        .collect();
}

fn compare(
    got: &Results,
    want: &Results,
    atol: [f32; 2],
    rtol: [f32; 2],
) -> Result<[f32; 2], String> {
    let mut worst = [0.0f32; 2];
    for field in 0..6 {
        let name = NAMES[field];
        let kind = usize::from(field != 0);
        if got[field].len() != want[field].len() {
            return Err(format!("{name} length mismatch"));
        }
        for (i, (&x, &y)) in got[field].iter().zip(&want[field]).enumerate() {
            let diff = (x - y).abs();
            if !x.is_finite() || !y.is_finite() || diff > atol[kind] + rtol[kind] * y.abs() {
                return Err(format!(
                    "{name}[{i}] got {x:e}, expected {y:e}, abs {diff:e}"
                ));
            }
            worst[kind] = worst[kind].max(diff);
        }
    }
    Ok(worst)
}

// Exercise a mid-chunk reset, adjacent boundaries and a reset downstream
// from nonzero Sin. The loss is supported only on the suffix of each row.
fn check_isolation(d: usize, run: impl Fn(&Fixture) -> Results) -> Result<(), String> {
    let splits = [15, 31, 32, 33, 45];
    let mut x = Fixture::new(splits.len(), 65, 2, 1, d);
    let mut y = x.clone();
    for (batch, &split) in splits.iter().enumerate() {
        let start = batch * x.t;
        let mid = start + split;
        for data in [&mut x, &mut y] {
            data.docs[start..mid].fill(0);
            data.docs[mid..start + data.t].fill(1);
            data.upstream[start * 2 * d..mid * 2 * d].fill(0.0);
        }
        for (input, width) in [2 * d, d, d, d, 1].into_iter().enumerate() {
            for val in &mut y.inputs[input][start * width..mid * width] {
                *val = if input == 4 { 2.0 - *val } else { -*val };
            }
        }
        // Force opposite modes on the prefix, keeping every suffix gate fixed.
        x.inputs[3][start * d..mid * d].fill(0.95);
        y.inputs[3][start * d..mid * d].fill(0.0);
    }
    let a = run(&x);
    let b = run(&y);
    x.check_resets(&a)?;
    y.check_resets(&b)?;
    for (batch, &split) in splits.iter().enumerate() {
        for (field, width) in [2 * d, 2 * d, d, d, d, 1].into_iter().enumerate() {
            let start = batch * x.t * width;
            let mid = start + split * width;
            let end = start + x.t * width;
            if a[field][mid..end] != b[field][mid..end]
                || a[field][mid..end].iter().any(|x| !x.is_finite())
            {
                return Err(format!(
                    "{} suffix changed across BOS at {split}",
                    NAMES[field]
                ));
            }
            if field > 0
                && a[field][start..mid]
                    .iter()
                    .chain(&b[field][start..mid])
                    .any(|&x| x != 0.0)
            {
                return Err(format!("{} leaked into prefix at {split}", NAMES[field]));
            }
        }
    }
    Ok(())
}

fn check_decode_parity(run: impl Fn(&Fixture, &[f32]) -> [Vec<f32>; 2]) -> Result<f32, String> {
    let cpu = Device::flex();
    let mut worst = 0.0f32;
    for ratio in [1, 2, 3, 5, 8] {
        let (b, g) = (2, 4);
        let mut case = Fixture::new(b, 1, g * ratio, g, HD);
        let mut state = splitmix_f32(401, b * g * HD * HD, 0.25);
        // The first batch item starts a document, the second has live history.
        state[..g * HD * HD].fill(0.0);
        case.inputs[3][..g * HD].fill(0.0);
        let got = run(&case, &state);
        let want = case.decode(&state, &cpu);
        for (field, name) in ["out", "next"].into_iter().enumerate() {
            if got[field].len() != want[field].len() {
                return Err(format!("decode H/G={ratio} {name} length mismatch"));
            }
            for (i, (&x, &y)) in got[field].iter().zip(&want[field]).enumerate() {
                let diff = (x - y).abs();
                if !diff.is_finite() || diff >= 1.0e-6 {
                    return Err(format!(
                        "decode H/G={ratio} {name}[{i}] got {x:e}, expected {y:e}"
                    ));
                }
                worst = worst.max(diff);
            }
        }
    }
    Ok(worst)
}

/// Live CubeCL versus Flex parity audit for decode, the forward pass and five VJPs.
/// Includes scalar equivalence, Householder writes and exact BOS isolation.
pub fn verify_kda_deltanet_parity(gpu: &Device) -> Result<String, String> {
    if !supports_deltanet_cube(gpu) {
        return Err("KDA parity requires a supported CubeCL device".into());
    }
    let gpu = gpu.clone().without_autodiff();
    let decode = check_decode_parity(|case, state| case.decode(state, &gpu))?;
    let gpu = gpu.autodiff();
    let training = check_kda_parity(|case| case.run(&gpu, Path::Cube))?;
    Ok(format!("{training}, worst_decode={decode:.2e}"))
}

fn check_kda_parity(run: impl Fn(&Fixture) -> Results) -> Result<String, String> {
    let cpu = Device::flex().autodiff();
    let mut worst = [0.0f32; 2];
    for (t, h, g, scalar) in [
        (17, 4, 2, false),
        (32, 4, 2, true),
        (65, 6, 2, false),
        (137, 4, 2, false),
        (256, 4, 2, false),
        (257, 4, 2, false),
    ] {
        let mut case = Fixture::new(2, t, h, g, HD);
        if scalar {
            case.equalize();
        }
        let mut got = run(&case);
        case.check_resets(&got)?;
        let want = case.run(&cpu, Path::Sequential);
        let mut check = |got: &Results, want: &Results, label: &str| -> Result<(), String> {
            // compare accepts equality, so use the last FP32 value below 1e-6.
            let err = compare(got, want, [1.0e-6f32.next_down(); 2], [0.0; 2])
                .map_err(|e| format!("{label} T={t} {e}"))?;
            for i in 0..2 {
                worst[i] = worst[i].max(err[i]);
            }
            Ok(())
        };
        check(&got, &want, "channel")?;
        if scalar {
            collapse_alpha(&mut got, HD);
            let scalar_ref = case.run(&cpu, Path::Scalar);
            check(&got, &scalar_ref, "scalar")?;
        }
    }
    check_isolation(HD, run)?;
    Ok(format!(
        "PASS (T=17,32,65,137,256,257, scalar, cross-BOS=0.00e0, worst_out={:.2e}, worst_grad={:.2e})",
        worst[0], worst[1]
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Scalar CPU implementation of the two triangular solves and VJP.
    // Share only the packed pair layout with the kernels, and compare
    // against the independent sequential Flex graph.
    struct Chunk<'a> {
        x: &'a Fixture,
        group: usize,
        start: usize,
        len: usize,
        seg: Vec<usize>,
        direct: Vec<bool>,
        gates: Vec<f32>,
        p: Vec<f32>,
        r: Vec<f32>,
        lower: Vec<f32>,
        read: Vec<f32>,
        sin: Vec<f32>,
        u: Vec<f32>,
    }

    impl<'a> Chunk<'a> {
        fn kv(&self, i: usize) -> usize {
            ((self.start + i) * self.x.g + self.group) * self.x.d
        }

        fn query(&self, head: usize, i: usize) -> usize {
            let x = self.x;
            ((self.start + i) * x.h + self.group * (x.h / x.g) + head) * x.d
        }

        fn beta(&self, i: usize) -> f32 {
            self.x.inputs[4][self.kv(i) / self.x.d]
        }

        fn new(x: &'a Fixture, group: usize, start: usize, len: usize, sin: Vec<f32>) -> Self {
            let d = x.d;
            let mut s = Self {
                x,
                group,
                start,
                len,
                sin,
                seg: vec![0; len],
                direct: vec![false; len * d],
                gates: vec![0.0; len * d],
                p: vec![0.0; len * d],
                r: vec![0.0; len * d],
                lower: vec![0.0; LOWER],
                read: vec![0.0; READ * (x.h / x.g)],
                u: vec![0.0; len * d],
            };
            let mut id = 0;
            for i in 0..len {
                id += usize::from(x.reset(start + i));
                s.seg[i] = id;
            }
            let [_, k, _, alpha, _] = &x.inputs;
            for col in 0..d {
                let mut first = 0;
                while first < len {
                    let end = (first + 1..len)
                        .find(|&i| s.seg[i] != s.seg[first])
                        .unwrap_or(len);
                    let direct =
                        (first..end).any(|i| !x.reset(start + i) && alpha[s.kv(i) + col] < 0.5);
                    let mut log = 0.0f32;
                    let mut product = 1.0;
                    for i in first..end {
                        let j = i * d + col;
                        let a = alpha[s.kv(i) + col];
                        if !x.reset(start + i) {
                            if direct {
                                product *= a;
                            } else {
                                log += a.ln();
                            }
                        }
                        s.direct[j] = direct;
                        s.gates[j] = if direct { a } else { log };
                        if s.seg[i] == 0 {
                            s.p[j] = if direct { product } else { log.min(0.0).exp() };
                        }
                    }
                    first = end;
                }
            }
            for i in 0..len {
                for col in 0..d {
                    s.r[i * d + col] = s.gamma(len - 1, i, col) * k[s.kv(i) + col];
                }
                for j in 0..i {
                    s.lower[lower_slot(0, i, j)] = s.pair(k, s.kv(i), i, j);
                }
            }
            s
        }

        fn gamma(&self, i: usize, j: usize, col: usize) -> f32 {
            let d = self.x.d;
            if j > i || self.seg[i] != self.seg[j] {
                0.0
            } else if self.direct[i * d + col] {
                (j + 1..=i).map(|s| self.gates[s * d + col]).product()
            } else {
                (self.gates[i * d + col] - self.gates[j * d + col])
                    .min(0.0)
                    .exp()
            }
        }

        fn pair(&self, left: &[f32], base: usize, i: usize, j: usize) -> f32 {
            (0..self.x.d)
                .map(|col| {
                    left[base + col] * self.gamma(i, j, col) * self.x.inputs[1][self.kv(j) + col]
                })
                .sum()
        }

        fn solve(&self, mut rhs: Vec<f32>, transpose: bool) -> Vec<f32> {
            let d = self.x.d;
            let index = |s| if transpose { self.len - 1 - s } else { s };
            for step in 0..self.len {
                let i = index(step);
                for prev in 0..step {
                    let j = index(prev);
                    let (row, col) = if transpose { (j, i) } else { (i, j) };
                    let l = self.beta(row) * self.lower[lower_slot(0, row, col)];
                    for f in 0..d {
                        rhs[i * d + f] -= l * rhs[j * d + f];
                    }
                }
            }
            rhs
        }

        fn forward(&mut self, out: &mut [f32]) -> Vec<f32> {
            let x = self.x;
            let [q, k, v, _, _] = &x.inputs;
            let (d, l) = (x.d, self.len);
            let mut bx = vec![0.0; l * d];
            let mut bv = vec![0.0; l * d];
            for i in 0..l {
                for col in 0..d {
                    bx[i * d + col] = self.beta(i) * self.p[i * d + col] * k[self.kv(i) + col];
                    bv[i * d + col] = self.beta(i) * v[self.kv(i) + col];
                }
            }
            let w = self.solve(bx, false);
            self.u = self.solve(bv, false);
            for i in 0..l {
                for f in 0..d {
                    self.u[i * d + f] -= (0..d)
                        .map(|col| w[i * d + col] * self.sin[f * d + col])
                        .sum::<f32>();
                }
                for head in 0..x.h / x.g {
                    let qi = self.query(head, i);
                    for f in 0..d {
                        out[qi + f] = (0..d)
                            .map(|col| self.sin[f * d + col] * (self.p[i * d + col] * q[qi + col]))
                            .sum();
                    }
                    for j in 0..=i {
                        let a = self.pair(q, qi, i, j);
                        self.read[read_slot(head, i, j)] = a;
                        for f in 0..d {
                            out[qi + f] += a * self.u[j * d + f];
                        }
                    }
                }
            }
            let mut next = self.sin.clone();
            for f in 0..d {
                for col in 0..d {
                    next[f * d + col] *= self.p[(l - 1) * d + col];
                    for i in 0..l {
                        next[f * d + col] += self.u[i * d + f] * self.r[i * d + col];
                    }
                }
            }
            next
        }

        // The three uses are a read, a strict predictor and the chunk exit.
        fn sweep(
            &self,
            i: usize,
            col: usize,
            x: f32,
            mut left: f32,
            coeff: &[f32],
            dk: &mut [f32],
            da: &mut [f32],
        ) -> f32 {
            for j in 0..=i {
                let idx = self.kv(j) + col;
                let suffix = x * self.gamma(i, j, col);
                if self.x.reset(self.start + j) {
                    left = 0.0;
                } else {
                    da[idx] += suffix * left;
                    left *= self.x.inputs[3][idx];
                }
                dk[idx] += suffix * coeff[j];
                left += coeff[j] * self.x.inputs[1][idx];
            }
            left
        }

        fn backward(&self, fs: &[f32], result: &mut Results) -> Vec<f32> {
            let x = self.x;
            let [q, k, v, _, _] = &x.inputs;
            let [_, dq, dk, dv, da, db] = result;
            let (d, l) = (x.d, self.len);
            let mut ds = vec![0.0; d * d];
            let mut du = vec![0.0; l * d];
            for head in 0..x.h / x.g {
                for i in 0..l {
                    let qi = self.query(head, i);
                    let grad = &x.upstream[qi..qi + d];
                    let mut coeff = vec![0.0; l];
                    for j in 0..=i {
                        if self.seg[j] != self.seg[i] {
                            continue;
                        }
                        let a = self.read[read_slot(head, i, j)];
                        for f in 0..d {
                            du[j * d + f] += a * grad[f];
                            coeff[j] += grad[f] * self.u[j * d + f];
                        }
                    }
                    for col in 0..d {
                        let mut cq = 0.0;
                        for f in 0..d {
                            cq += grad[f] * self.sin[f * d + col];
                            ds[f * d + col] += grad[f] * (self.p[i * d + col] * q[qi + col]);
                        }
                        dq[qi + col] = self.sweep(i, col, q[qi + col], cq, &coeff, dk, da);
                    }
                }
            }

            let y = self.solve(self.r.clone(), true);
            let mut z = self.solve(du, true);
            for i in 0..l {
                for f in 0..d {
                    z[i * d + f] += (0..d)
                        .map(|col| y[i * d + col] * fs[f * d + col])
                        .sum::<f32>();
                }
            }
            for col in 0..d {
                let mut de = 0.0;
                let mut dr = vec![0.0; l];
                for f in 0..d {
                    let idx = f * d + col;
                    de += fs[idx] * self.sin[idx];
                    ds[idx] += fs[idx] * self.p[(l - 1) * d + col];
                    for i in 0..l {
                        dr[i] += self.u[i * d + f] * fs[idx];
                        ds[idx] -=
                            z[i * d + f] * self.beta(i) * self.p[i * d + col] * k[self.kv(i) + col];
                    }
                }
                self.sweep(l - 1, col, 1.0, de, &dr, dk, da);
            }

            for i in 0..l {
                let ki = self.kv(i);
                let mut dbeta = 0.0;
                let mut dl = vec![0.0; l];
                for f in 0..d {
                    dv[ki + f] = self.beta(i) * z[i * d + f];
                    dbeta += z[i * d + f] * v[ki + f];
                }
                for j in 0..i {
                    if self.seg[i] != self.seg[j] {
                        continue;
                    }
                    let dot: f32 = (0..d).map(|f| z[i * d + f] * self.u[j * d + f]).sum();
                    dl[j] = -self.beta(i) * dot;
                    dbeta -= dot * self.lower[lower_slot(0, i, j)];
                }
                for col in 0..d {
                    let zs: f32 = (0..d).map(|f| z[i * d + f] * self.sin[f * d + col]).sum();
                    dbeta -= zs * (self.p[i * d + col] * k[ki + col]);
                    let dx = -self.beta(i) * zs;
                    let predictor = self.sweep(i, col, k[ki + col], dx, &dl, dk, da);
                    dk[ki + col] += predictor;
                }
                db[ki / d] = dbeta;
            }
            ds
        }
    }

    fn chunked(x: &Fixture) -> Results {
        let mut result = std::array::from_fn(|i| vec![0.0; x.inputs[i.saturating_sub(1)].len()]);
        for batch in 0..x.b {
            for group in 0..x.g {
                let mut chunks = Vec::new();
                let mut state = vec![0.0; x.d * x.d];
                for pos in (0..x.t).step_by(CHUNK) {
                    let mut chunk =
                        Chunk::new(x, group, batch * x.t + pos, CHUNK.min(x.t - pos), state);
                    state = chunk.forward(&mut result[0]);
                    chunks.push(chunk);
                }
                let mut fs = vec![0.0; x.d * x.d];
                for chunk in chunks.iter().rev() {
                    fs = chunk.backward(&fs, &mut result);
                }
            }
        }
        result
    }

    fn check_close(got: &Results, want: &Results) -> f32 {
        let [out, grad] = compare(got, want, [1.0e-5; 2], [0.0; 2]).unwrap();
        assert!(out < 1.0e-5 && grad < 1.0e-5);
        out.max(grad)
    }

    #[test]
    fn kda_cached_chunk_vjp_matches_flex_at_full_width() {
        eprintln!("{}", check_kda_parity(chunked).unwrap());
    }

    #[test]
    fn kda_packed_pair_offsets_cover_each_group_and_head_once() {
        let (b, h, g, n) = (2, 6, 2, 9);
        let mut lower = vec![false; b * g * n * LOWER];
        let mut read = vec![false; b * h * n * READ];
        for job in 0..b * g * n {
            for i in 0..CHUNK {
                for j in 0..i {
                    let slot = lower_slot(job, i, j);
                    assert!(!std::mem::replace(&mut lower[slot], true));
                }
                for head in 0..h / g {
                    let hj = head_job(job, head, h / g, n);
                    assert_eq!(group_job(hj, h / g, n), job);
                    assert_eq!(hj / n % (h / g), head);
                    for j in 0..=i {
                        let slot = read_slot(hj, i, j);
                        assert!(!std::mem::replace(&mut read[slot], true));
                    }
                }
            }
        }
        assert!(lower.into_iter().chain(read).all(|written| written));
    }

    #[test]
    fn kda_decode_matches_grouped_recurrence_and_bos_on_flex() {
        check_decode_parity(|case, state| {
            let [q, k, v, alpha, beta] = &case.inputs;
            let ratio = case.h / case.g;
            let mut out = vec![0.0; q.len()];
            let mut next = vec![0.0; state.len()];
            for bg in 0..case.b * case.g {
                let kv = bg * HD;
                for r in 0..HD {
                    let row = (kv + r) * HD;
                    // At BOS the update reduces to the rank-one write beta * v * k.
                    let decay = |c: usize| {
                        if bg < case.g {
                            0.0
                        } else {
                            state[row + c] * alpha[kv + c]
                        }
                    };
                    let pred: f32 = (0..HD).map(|c| decay(c) * k[kv + c]).sum();
                    let u = (v[kv + r] - pred) * beta[bg];
                    for c in 0..HD {
                        next[row + c] = decay(c) + u * k[kv + c];
                    }
                    for head in 0..ratio {
                        let base = (bg * ratio + head) * HD;
                        out[base + r] = (0..HD).map(|c| next[row + c] * q[base + c]).sum();
                    }
                }
            }
            [out, next]
        })
        .unwrap();
    }

    #[test]
    fn kda_decode_scales_columns_before_prediction_on_plain_flex() {
        let cpu = Device::flex();
        let (out, next) = kda_deltanet_recurrent_step(
            BT::from_data([[[[1.0, 2.0], [3.0, 4.0]]]], &cpu),
            BT::from_data([[[1.0, 0.0], [0.0, 1.0]]], &cpu),
            BT::from_data([[[0.5, 0.5]]], &cpu),
            BT::from_data([[[1.5, 0.25]]], &cpu),
            BT::from_data([[[0.5, 0.25]]], &cpu),
            BT::from_data([[1.5]], &cpu),
        );
        assert_eq!(
            next.into_data().try_into_vec::<f32>().unwrap(),
            [1.25, 1.25, 0.75, 0.25]
        );
        assert_eq!(
            out.into_data().try_into_vec::<f32>().unwrap(),
            [1.25, 0.75, 1.25, 0.25]
        );
    }

    #[test]
    fn kda_equal_channels_match_scalar_deltanet_fwd_and_grads() {
        let cpu = Device::flex().autodiff();
        let mut x = Fixture::new(2, 65, 6, 2, 8);
        x.equalize();
        let scalar = x.run(&cpu, Path::Scalar);
        for mut got in [x.run(&cpu, Path::Sequential), chunked(&x)] {
            x.check_resets(&got).unwrap();
            collapse_alpha(&mut got, x.d);
            check_close(&got, &scalar);
        }
    }

    #[test]
    fn kda_chunked_reference_matches_sequential_across_lengths_and_bos() {
        let cpu = Device::flex().autodiff();
        for t in [1, 2, 17, 31, 32, 33, 63, 64, 65, 137, 192] {
            let d = if t == 65 { HD } else { 8 };
            let mut x = Fixture::new(2, t, 4, 2, d);
            if t == 17 {
                for i in 0..t {
                    x.docs[i] = i as i32;
                }
            }
            if t == 137 {
                // A zero key and then two equal keys in the unbroken row.
                let base = (t + 35) * x.g * d;
                x.inputs[1][base..base + d].fill(0.0);
                x.inputs[1].copy_within(base + 2 * d..base + 3 * d, base + 4 * d);
            }
            let got = chunked(&x);
            let want = x.run(&cpu, Path::Sequential);
            x.check_resets(&got).unwrap();
            x.check_resets(&want).unwrap();
            let worst = check_close(&got, &want);
            eprintln!("KDA T={t}, D={d}, max absolute error {worst:.3e}");
            if t == 1 || t == 65 {
                assert_eq!(x.run(&cpu, Path::Cube), want);
            }
        }
    }

    // Independent FP64 recurrent loss on one group. Perturb the polynomial
    // itself so centered differences are defined at the gate endpoints.
    fn loss(x: &Fixture, inputs: &[Vec<f64>; 5]) -> f64 {
        assert_eq!((x.b, x.g), (1, 1));
        let [q, k, v, a, beta] = inputs;
        let d = x.d;
        let mut state = vec![0.0; d * d];
        let mut total = 0.0;
        for i in 0..x.t {
            if x.reset(i) {
                state.fill(0.0);
            }
            for f in 0..d {
                let mut pred = 0.0;
                for col in 0..d {
                    state[f * d + col] *= a[i * d + col];
                    pred += state[f * d + col] * k[i * d + col];
                }
                let u = (v[i * d + f] - pred) * beta[i];
                for col in 0..d {
                    state[f * d + col] += u * k[i * d + col];
                }
                for head in 0..x.h {
                    let qi = (i * x.h + head) * d;
                    let out: f64 = (0..d).map(|col| state[f * d + col] * q[qi + col]).sum();
                    total += out * f64::from(x.upstream[qi + f]);
                }
            }
        }
        total
    }

    #[test]
    fn kda_finite_difference_verifies_all_five_grads_including_alpha_zero_and_bos() {
        let mut x = Fixture::new(1, 10, 2, 1, 3);
        x.docs[7..].fill(1);
        let got = chunked(&x);
        let want = x.run(&Device::flex().autodiff(), Path::Sequential);
        check_close(&got, &want);
        assert_eq!(x.inputs[3][2 * x.d], 0.0);
        assert!(got[4][2 * x.d].abs() > 1.0e-6);
        assert_eq!(x.inputs[4][5], 0.0);
        assert!(got[5][5].abs() > 1.0e-6);
        let mut inputs = x
            .inputs
            .clone()
            .map(|row| row.into_iter().map(f64::from).collect::<Vec<_>>());
        let eps = 1.0e-5;
        for field in 0..5 {
            for i in 0..inputs[field].len() {
                let orig = inputs[field][i];
                inputs[field][i] = orig + eps;
                let plus = loss(&x, &inputs);
                inputs[field][i] = orig - eps;
                let minus = loss(&x, &inputs);
                inputs[field][i] = orig;
                let fd = (plus - minus) / (2.0 * eps);
                for actual in [got[field + 1][i], want[field + 1][i]] {
                    assert!(
                        (f64::from(actual) - fd).abs() < 1.0e-5,
                        "{}[{i}] analytical {actual:e}, numerical {fd:e}",
                        NAMES[field + 1]
                    );
                }
                if field == 3 && x.reset(i / x.d) {
                    assert_eq!(fd, 0.0);
                    assert_eq!(got[4][i], 0.0);
                }
            }
        }
    }

    #[test]
    fn kda_cross_bos_isolation_is_exact_zero_in_fwd_and_all_five_grads() {
        let cpu = Device::flex().autodiff();
        check_isolation(8, chunked).unwrap();
        check_isolation(8, |x| x.run(&cpu, Path::Sequential)).unwrap();
    }
}
