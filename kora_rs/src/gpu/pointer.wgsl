// Store unshifted CopyDoc keys. Source s attends to K[s-1] and reads V[s].
// Like transformer K/V, data past the committed cursor is never visible.
@compute @workgroup_size(128)
fn copy_store(invocation: Invocation) {
    init_wave(invocation);
    copy_store_row(invocation.t, invocation.g.x, p.a, p.b);
}
fn copy_store_row(t: u32, r: u32, qn: u32, kn: u32) {
    let b = r * STRIDE;
    let at = copy_base(r % p.batch) + u32(x[b + POS]) * 128u;
    let q = b + PTR;
    let qi = inv_rms(t, q, 64u);
    let ki = inv_rms(t, q + 64u, 64u);
    if t < 64u && x[b + VALID] != 0.0 {
        x[q + t] = (x[q + t] * qi) * scalar(qn + t);
        history[at + t] = (x[q + 64u + t] * ki) * scalar(kn + t);
        history[at + 64u + t] = x[q + 128u + t];
    }
}

@compute @workgroup_size(128)
fn copy_raw(invocation: Invocation) {
    init_wave(invocation);
    copy_raw_row(invocation.t, invocation.g.x, p.a, p.b, p.c);
}
fn copy_raw_row(t: u32, r: u32, log_scale: u32, beta1: u32, beta2: u32) {
    let b = r * STRIDE;
    let lane = r % p.batch;
    let pos = u32(x[b + POS]);
    let first = u32(x[b + START]) + 1u;
    let id = u32(x[b + ID]);
    let ids = ids_offset(lane);
    let scale = scalar(log_scale);
    var peak = LOW;
    for (var i = t; i <= pos; i += 128u) {
        if i < first {
            x[b + RAW + i] = 0.0;
            x[b + ALPHA + i] = 0.0;
            continue;
        }
        let k = copy_base(lane) + (i - 1u) * 128u;
        var dot_sum = vec4f(0.0);
        for (var j = 0u; j < 64u; j += 4u) {
            let at = k + j;
            let key = vec4f(history[at], history[at + 1u], history[at + 2u], history[at + 3u]);
            dot_sum = fma(load4(b + PTR + j), key, dot_sum);
        }
        let same = id == state[ids + i - 1u];
        let two = same && i >= 2u && state[ids + i - 2u] == state[ids + pos - 1u];
        var v = ((dot_sum.x + dot_sum.z) + (dot_sum.y + dot_sum.w)) * scale;
        v += select(0.0, scalar(beta1), same);
        v += select(0.0, scalar(beta2), two);
        x[b + ALPHA + i] = v;
        peak = max(peak, v);
    }
    if WITNESS {
        peak = reduce(t, peak, true);
        var total = 0.0;
        for (var i = t; i <= pos; i += 128u) {
            if i >= first {
                let v = exp(x[b + ALPHA + i] - peak);
                total += v;
                x[b + RAW + i] = v;
            }
        }
        let inv = 1.0 / max(reduce(t, total, false), 1e-30);
        for (var i = t; i <= pos; i += 128u) {
            if i >= first { x[b + RAW + i] *= inv; }
        }
    }
}

var<workgroup> ctx_part: array<vec4f, 128>;
@compute @workgroup_size(128)
fn copy_gate(invocation: Invocation) {
    init_wave(invocation);
    copy_gate_row(invocation.t, invocation.g.x + p.f, p.a, p.b, p.c, p.d, p.e);
}
fn copy_gate_row(t: u32, r: u32, credit_at: u32, trust: u32, data: u32, scales: u32, bias: u32) {
    let b = r * STRIDE;
    let pos = u32(x[b + POS]);
    let first = u32(x[b + START]) + 1u;
    let lane = r % p.batch;
    let ids = ids_offset(lane);
    let id = u32(x[b + ID]);
    var hits = 0.0;
    var matched = 0.0;
    var peak = LOW;
    for (var i = first + t; i <= pos; i += 128u) {
        var v = x[b + ALPHA + i];
        if WITNESS && i >= 2u && state[ids + i - 1u] == id {
            var a = 0.0;
            if r >= p.batch {
                a = x[b - p.batch * STRIDE + RAW + i - 1u];
            } else {
                a = history[tail(lane) + D + i - 1u];
            }
            let ratio = f32(pos - first) * a;
            v += scalar(credit_at) * min(3.0, log(1.0 + ratio) - 0.69314718056);
            hits += 1.0;
            matched += ratio;
        }
        x[b + ALPHA + i] = v;
        peak = max(peak, v);
    }
    matched = reduce(t, matched, false);
    hits = reduce(t, hits, false);
    let lift = clamp(log(1.0 + matched) - log(1.0 + hits), -3.0, 3.0);
    peak = reduce(t, peak, true);
    var total = 0.0;
    for (var i = first + t; i <= pos; i += 128u) {
        let a = exp(x[b + ALPHA + i] - peak);
        total += a;
        x[b + ALPHA + i] = a;
    }
    let inv = 1.0 / max(reduce(t, total, false), 1e-30);
    for (var i = first + t; i <= pos; i += 128u) {
        x[b + ALPHA + i] *= inv;
    }
    storageBarrier();
    var gate = 0.0;
    let cols = D + 65u;
    for (var j = t; j < D; j += 128u) {
        gate = fma(weight(data, scales, cols, 0u, j), x[b + HIDDEN + j], gate);
    }
    // Eight independent partial reads cover the 64 - component value
    // vector. They share the same normalized source probabilities.
    var ctx = vec4f(0);
    for (var i = first + t / 16u; i <= pos; i += 8u) {
        let k = copy_base(lane) + i * 128u + 64u + 4u * (t % 16u);
        let v = vec4f(history[k], history[k + 1u], history[k + 2u], history[k + 3u]);
        ctx = fma(vec4f(x[b + ALPHA + i]), v, ctx);
    }
    ctx_part[t] = ctx;
    workgroupBarrier();
    if t < 16u {
        let a = ctx_part[t] + ctx_part[t + 16u];
        let h = ctx_part[t + 32u] + ctx_part[t + 48u];
        let l = ctx_part[t + 64u] + ctx_part[t + 80u];
        let d = ctx_part[t + 96u] + ctx_part[t + 112u];
        let readout = (a + h) + (l + d);
        for (var j = 0u; j < 4u; j++) {
            gate = fma(readout[j], weight(data, scales, cols, 0u, D + t * 4u + j), gate);
        }
    }
    gate = reduce(t, gate, false);
    if t == 0u {
        if pos < first {
            x[b + MIX_GATE] = 0.0;
            x[b + LIFT] = 0.0;
            return;
        }
        gate += weight(data, scales, cols, 0u, D + 64u) * peak;
        x[b + MIX_GATE] = gate + scalar(bias) + scalar(trust) * lift;
        x[b + LIFT] = lift;
    }
}

// One workgroup owns a whole lane for a single decode step. Multi-step
// tiles still need global ordering for shifted keys and Witness alignment.
fn copy_one(t: u32, r: u32) {
    copy_store_row(t, r, p.d, p.e);
    storageBarrier();
    copy_raw_row(t, r, p.f, p.g, p.h);
    storageBarrier();
    copy_gate_row(t, r, p.i, p.j, p.k, p.l, p.m);
}
