// Parallel log-sum-exp. Each workgroup emits (peak, relative mass, id)
// for 512 logits. The top token outside CopyDoc is bounded by the LM peak.
const PARTS = (V + 511u) / 512u;
@compute @workgroup_size(128)
fn lm_part(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let b = (g.y + p.a) * STRIDE;
    let base = g.x * 512u + t;
    var val = vec4f(LOW);
    var top = LOW;
    var id = 0u;
    for (var k = 0u; k < 4u; k++) {
        let i = base + 128u * k;
        if i < V {
            let v = x[b + p.b + i];
            val[k] = v;
            if v > top {
                id = i;
                top = v;
            }
        }
    }
    let best = best_id(t, top, id);
    let peak = x[b + p.b + best];
    var total = 0.0;
    if p.c == 0u {
        let rel = exp(val - vec4f(peak));
        total = reduce(t, (rel.x + rel.z) + (rel.y + rel.w), false);
    }
    if t == 0u {
        let at = b + MIXED + 3u * g.x;
        x[at] = peak;
        x[at + 1u] = total;
        x[at + 2u] = f32(best);
    }
}

// Each source token competes with the unmodified LM winner. All equal IDs
// are accumulated in causal order, without racing floating-point atomics.
// For longer prefixes the planner uses the general distribution kernel.
var<workgroup> sources: array<u32, 512>;
var<workgroup> credit: array<f32, 512>;
@compute @workgroup_size(128)
fn greedy(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let lane = g.x % p.batch;
    let b = (g.x + p.b) * STRIDE;
    let pos = u32(x[b + POS]);
    let at = b + MIXED + 3u * t;
    var top = LOW;
    var best = 0u;
    if t < PARTS {
        top = x[at];
        best = u32(x[at + 2u]);
    }
    let lm = best_id(t, top, best);
    let peak = x[b + LOGITS + lm];
    var part = 0.0;
    if t < PARTS { part = x[at + 1u] * exp(top - peak); }
    let inv = 1.0 / reduce(t, part, false);
    let start = u32(x[b + START]) + 1u;
    let count = pos + 1u - start;
    let correction = (clamp(log(max(1e-30, inv)), -12.0, 0.0) + 3.0) / 3.0;
    let gate = sigmoid(x[b + MIX_GATE] + scalar(p.a) * correction);
    let mix = select(0.0, gate, count > 0u);
    for (var i = t; i < count; i += 128u) {
        sources[i] = state[ids_offset(lane) + start + i];
        credit[i] = mix * x[b + ALPHA + start + i];
    }
    workgroupBarrier();
    var value = (1.0 - mix) * inv;
    var id = lm;
    for (var i = t; i < count; i += 128u) {
        let candidate = sources[i];
        var v = (exp(x[b + LOGITS + candidate] - peak) * inv) * (1.0 - mix);
        for (var j = 0u; j < count; j++) {
            v += select(0.0, credit[j], candidate == sources[j]);
        }
        if v > value || (v == value && candidate < id) {
            value = v;
            id = candidate;
        }
    }
    let next = best_id(t, value, id);
    if t == 0u {
        x[b + NEXT_ID] = f32(next);
        x[b + LAMBDA] = mix;
        x[b + FENCE] = 0.0;
    }
}
