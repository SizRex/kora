// ConfidenceGuard needs the peak *probability*, not the largest raw logit.
// Keep raw LM logits intact for the optional diagnostic path.
@compute @workgroup_size(128)
fn confidence(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let b = (g.x + p.b) * STRIDE;
    var peak = LOW;
    for (var j = t; j < V; j += 128u) { peak = max(peak, x[b + LOGITS + j]); }
    peak = reduce(t, peak, true);
    var total = 0.0;
    for (var j = t; j < V; j += 128u) {
        let v = exp(x[b + LOGITS + j] - peak);
        x[b + MIXED + j] = v;
        total += v;
    }
    let inv = 1.0 / reduce(t, total, false);
    for (var j = t; j < V; j += 128u) { x[b + MIXED + j] *= inv; }
    if t == 0u {
        let correction = (clamp(log(max(1e-30, inv)), -12.0, 0.0) + 3.0) / 3.0;
        let gate = sigmoid(x[b + MIX_GATE] + scalar(p.a) * correction);
        x[b + MIX_GATE] = select(0.0, gate, x[b + POS] > x[b + START]);
    }
}

fn gate_bin(gate: f32) -> u32 {
    return u32(gate >= 0.05) + u32(gate >= 0.15) + u32(gate >= 0.35);
}
fn bayes_factor(d: vec4f, gate: f32) -> f32 {
    let terms = min(d, vec4f(0)) - log(vec4f(1) + exp(-abs(d))) + vec4f(0.69314718056);
    let rho = sigmoid(terms.x + terms.y + terms.z + terms.w);
    return rho + (1.0 - rho) * sigmoid(d[gate_bin(gate)]);
}

var<workgroup> lambda: f32;

// Per-lane temporal order matters for Bayesian evidence and cross-token
// code fences. Results are staged in scratch until commit selects the tail.
@compute @workgroup_size(128)
fn choose(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let lane = g.x;
    let s = lane_base(lane);
    let length = state[s];
    let ids = ids_offset(lane);
    let bayes = (p.flags & BAYES) != 0u;
    let prefill = (p.flags & PREFILL) != 0u;
    var evidence = bitcast<vec4f>(vec4u(state[s + 10u], state[s + 11u], state[s + 12u], state[s + 13u]));
    var fence = state[s + 9u];
    for (var step = 0u; step < p.steps; step++) {
        let b = (lane + step * p.batch) * STRIDE;
        let pos = u32(x[b + POS]);
        let id = u32(x[b + ID]);
        if uniform_flag(t, x[b + VALID] == 0.0) { break; }
        let teacher = pos + 1u < length;
        if uniform_flag(t, teacher && !bayes && (p.flags & TRACE) == 0u) { continue; }
        let gate = x[b + MIX_GATE];
        if t == 0u {
            var mix = gate;
            if bayes {
                if id == 0u { evidence = vec4f(0); }
                mix *= bayes_factor(evidence, gate);
            }
            if !prefill && state[s + 4u] != 0u {
                fence = advance_fence(p.a,id,fence);
                mix *= echo_scale(lane, length, pos, state[s + 4u], fence);
            }
            lambda = select(0.0, mix, POINTER);
            x[b + LAMBDA] = lambda;
            x[b + FENCE] = f32(fence);
        }
        let mix = workgroupUniformLoad(&lambda);
        for (var j = t; j < V; j += 128u) {
            if POINTER {
                if bayes { x[b + LOGITS + j] = x[b + MIXED + j]; }
                x[b + MIXED + j] *= 1.0 - mix;
            } else {
                x[b + MIXED + j] = x[b + LOGITS + j];
            }
        }
        storageBarrier();
        // Repeated source IDs must accumulate in the same order as the CPU.
        if POINTER && t == 0u && mix > 0.0 {
            for (var j = u32(x[b + START]) + 1u; j <= pos; j++) {
                let dst = b + MIXED + state[ids + j];
                x[dst] += mix * x[b + ALPHA + j];
            }
        }
        storageBarrier();
        var next = 0u;
        if uniform_flag(t, (p.flags & SAMPLE) != 0u && bitcast<f32>(state[s + 2u]) > 0.0
                && !teacher && pos + 1u < length + state[s + 1u]) {
            next = draw(t, b + MIXED, lane, pos + 1u);
        } else {
            next = argmax(t, b + MIXED);
        }
        if t == 0u {
            x[b + NEXT_ID] = f32(next & 0x7fffu);
            x[b + NEAR_CDF] = f32(next >> 15u);
            if bayes {
                var target_id = next;
                if teacher { target_id = state[ids + pos + 1u]; }
                let base = x[b + LOGITS + target_id];
                var prob = base * (1.0 - gate);
                for (var j = u32(x[b + START]) + 1u; j <= pos; j++) {
                    if state[ids + j] == target_id { prob += gate * x[b + ALPHA + j]; }
                }
                let bin = gate_bin(gate);
                let delta = log(max(prob, 1.17549435e-38)) - log(max(base, 1.17549435e-38));
                evidence += select(vec4f(0), vec4f(delta), vec4u(0, 1, 2, 3) == vec4u(bin));
                for (var j = 0u; j < 4u; j++) { x[b + EVIDENCE + j] = evidence[j]; }
            }
        }
        workgroupBarrier();
    }
}
