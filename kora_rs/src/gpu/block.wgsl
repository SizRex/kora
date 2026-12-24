// Keep a fixed summation tree for QK normalization. Vendor-specific
// subgroup addition can move a seeded draw across a CDF boundary.
var<workgroup> norm_part: array<f32, 32>;
fn head_sum(t: u32, v: f32) -> f32 {
    norm_part[t] = v;
    workgroupBarrier();
    for (var k = 16u; k > 0u; k >>= 1u) {
        if t < k { norm_part[t] += norm_part[t + k]; }
        workgroupBarrier();
    }
    return norm_part[0];
}

@group(1) @binding(0) var<storage, read_write> kv: array<f32>;
fn kv4(i: u32) -> vec4f {
    return vec4f(kv[i], kv[i + 1u], kv[i + 2u], kv[i + 3u]);
}

// Time-major tiles. The history cursor is advanced only by commit.
// Invalid padding in ragged batches may use scratch but never writes a KV.
@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) g: vec3u) {
    let r = g.x;
    if r >= p.b { return; }
    let lane = r % p.batch;
    let s = lane_base(lane);
    var pos = state[s + 5u];
    var start = state[s + 6u];
    var id = state[s + 7u];
    var valid = state[s + 8u] == 0u;
    if (p.flags & PREFILL) != 0u {
        pos = p.a + r / p.batch;
        valid = pos < state[s];
        if valid {
            id = state[ids_offset(lane) + pos];
            start = state[random_offset(lane) + 2u * pos];
        }
    } else if valid {
        state[ids_offset(lane) + pos] = id;
        if id == 0u { start = pos; }
    }
    let b = r * STRIDE;
    x[b + POS] = select(0.0, f32(pos), valid);
    x[b + START] = select(0.0, f32(start), valid);
    x[b + ID] = select(0.0, f32(id), valid);
    x[b + VALID] = select(0.0, 1.0, valid);
}

@compute @workgroup_size(128)
fn embed(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let b = g.x * STRIDE;
    let id = u32(x[b + ID]);
    for (var j = t; j < D; j += 128u) {
        x[b + H + j] = weight(p.a, p.b, D, id, j);
    }
}

@compute @workgroup_size(128)
fn norm(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let b = (g.x + p.e) * STRIDE;
    let inv = inv_rms(t, b + p.a, p.c);
    for (var j = t; j < p.c; j += 128u) {
        x[b + p.b + j] = (x[b + p.a + j] * inv) * scalar(p.d + j);
    }
}

@compute @workgroup_size(128)
fn swiglu(@builtin(global_invocation_id) g: vec3u) {
    if g.x >= FF { return; }
    let b = (g.y + p.a) * STRIDE;
    let a = x[b + UP + g.x];
    x[b + GATE + g.x] = (a * sigmoid(a)) * x[b + UP + FF + g.x];
}

// Each thread owns both halves of a RoPE pair. K and V are fully written
// before any attention workgroup can observe a future row of this tile.
@compute @workgroup_size(32)
fn rotate(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let r = g.y + p.e;
    let b = r * STRIDE;
    let pos = u32(x[b + POS]);
    let start = u32(x[b + START]);
    let head = g.x + p.f;
    let key = head >= HEADS;
    let src = b + QKV + head * HEAD;
    let n = HEAD / 2u;
    var sum = 0.0;
    for (var i = t; i < HEAD; i += 32u) {
        let v = x[src + i];
        sum = fma(v, v, sum);
    }
    let inv = inverseSqrt(head_sum(t, sum) / f32(HEAD) + 1e-5);
    if x[b + VALID] == 0.0 { return; }
    let scale = select(p.a, p.b, key);
    let rope = p.c + (pos - start) * HEAD;
    let cache = kv_base(r % p.batch, pos);
    for (var j = t; j < n; j += 32u) {
        let a = (x[src + j] * inv) * scalar(scale + j);
        let y = (x[src + n + j] * inv) * scalar(scale + n + j);
        let co = scalar(rope + j);
        let si = scalar(rope + n + j);
        let lo = a * co - y * si;
        let hi = y * co + a * si;
        if key {
            let at = cache + (head - HEADS) * HEAD + j;
            kv[at] = lo;
            kv[at + n] = hi;
        } else {
            x[src + j] = lo;
            x[src + n + j] = hi;
        }
    }
    if key {
        let h = head - HEADS;
        for (var j = t; j < HEAD; j += 32u) {
            let at = h * HEAD + j;
            var v = x[b + QKV + D + WIDTH + at];
            if ROUTE && p.g == 1u {
                x[b + V0 + at] = v;
            } else if p.d != 0u {
                let first = x[b + V0 + at];
                let m = scalar(p.d + h);
                v = select(fma(first - v, m - 1.0, first), fma(first - v, m, v), m < 0.5);
            }
            kv[cache + WIDTH + at] = v;
        }
    }
}

var<workgroup> scores: array<f32, T>;
@compute @workgroup_size(128)
fn attention(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let r = g.y + p.a;
    let b = r * STRIDE;
    let start = u32(x[b + START]);
    let count = u32(x[b + POS]) + 1u - start;
    let q = b + QKV + g.x * HEAD;
    let cache = kv_base(r % p.batch, start) + g.x / (HEADS / KV_HEADS) * HEAD;
    var peak = LOW;
    for (var i = t; i < count; i += 128u) {
        let k = cache + i * (2u * WIDTH);
        var a = vec4f(0);
        for (var j = 0u; j < HEAD / 4u; j++) {
            a = fma(load4(q + j * 4u), kv4(k + j * 4u), a);
        }
        var v = (a.x + a.z) + (a.y + a.w);
        for (var j = HEAD / 4u * 4u; j < HEAD; j++) {
            v = fma(x[q + j], kv[k + j], v);
        }
        v *= inverseSqrt(f32(HEAD));
        scores[i] = v;
        peak = max(peak, v);
    }
    peak = reduce(t, peak, true);
    var total = 0.0;
    for (var i = t; i < count; i += 128u) {
        let a = exp(scores[i] - peak);
        scores[i] = a;
        total += a;
    }
    let inv = 1.0 / reduce(t, total, false);
    if t < HEAD {
        var v = 0.0;
        for (var i = 0u; i < count; i++) {
            v = fma(scores[i] * inv, kv[cache + i * (2u * WIDTH) + WIDTH + t], v);
        }
        x[b + ATT + g.x * HEAD + t] = v;
    }
}

// For a proposal the previous hidden vector is the first main row. During
// prefill it is the preceding row of this lane, or the previous tile's tail.
@compute @workgroup_size(128)
fn draft_input(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let r = g.x + p.e;
    let b = r * STRIDE;
    let id = u32(x[b + ID]);
    let pos = u32(x[b + POS]);
    var hh = 0.0;
    var ee = 0.0;
    for (var j = t; j < D; j += 128u) {
        var prev = 0.0;
        if id != 0u && pos > 0u {
            if r < p.batch {
                prev = history[tail(r) + j];
            } else {
                prev = x[b - STRIDE * p.batch + HIDDEN + j];
            }
        }
        let e = weight(p.a, p.b, D, id, j);
        x[b + FUSE + j] = prev;
        x[b + FUSE + D + j] = e;
        hh = fma(prev, prev, hh);
        ee = fma(e, e, ee);
    }
    let hn = inverseSqrt(reduce(t, hh, false) / f32(D) + 1e-5);
    let en = inverseSqrt(reduce(t, ee, false) / f32(D) + 1e-5);
    for (var j = t; j < D; j += 128u) {
        x[b + FUSE + j] *= hn * scalar(p.c + j);
        x[b + FUSE + D + j] *= en * scalar(p.d + j);
    }
}

@compute @workgroup_size(128)
fn proposal(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let lane = g.x;
    let s = lane_base(lane);
    let b = lane * STRIDE;
    var proposed = 0u;
    if V >= 4096u {
        var top = LOW;
        var id = 0u;
        if t < (V + 511u) / 512u {
            top = x[b + MIXED + 3u * t];
            id = u32(x[b + MIXED + 3u * t + 2u]);
        }
        proposed = best_id(t, top, id);
    } else {
        proposed = argmax(t, b + DRAFT);
    }
    if t == 0u {
        // Nonzero only in the explicit rollback audit.
        let id = select(proposed, p.a - 1u, p.a != 0u);
        let pos = u32(x[b + POS]) + 1u;
        let active_row = x[b + VALID] != 0.0 && pos < state[s] + state[s + 1u]
            && !stop(lane, u32(x[b + ID]));
        let dst = b + p.batch * STRIDE;
        let start = select(x[b + START], f32(pos), id == 0u);
        x[dst + START] = select(0.0, start, active_row);
        x[dst + POS] = select(0.0, f32(pos), active_row);
        x[dst + ID] = select(0.0, f32(id), active_row);
        x[dst + VALID] = select(0.0, 1.0, active_row);
        if active_row { state[ids_offset(lane) + pos] = id; }
    }
}
