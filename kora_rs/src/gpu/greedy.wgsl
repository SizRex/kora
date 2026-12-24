// Parallel log-sum-exp. Each workgroup emits (peak, relative mass, id)
// for 512 logits. The top token outside CopyDoc is bounded by the LM peak.
var<workgroup> echo: f32;
const PARTS = (V + 511u) / 512u;
@compute @workgroup_size(128)
fn lm_part(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    if g.x == PARTS {
        copy_one(t, g.y);
        return;
    }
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
const CAPACITY = select(min(T, 512u), T, BUCKETS > 0u);
var<workgroup> sources: array<u32, CAPACITY>;
var<workgroup> credit: array<f32, CAPACITY>;
var<workgroup> member: array<atomic<u32>, max(1u, BUCKETS * ((CAPACITY + 31u) / 32u))>;
fn bucket_base(id: u32, words: u32) -> u32 {
    return (((id * 2654435769u) >> 16u) & (max(1u, BUCKETS) - 1u)) * words;
}

// The bit set only narrows the search. Check full IDs after collisions,
// visit positions in time order and let the first occurrence own the sum.
fn add_credit(i: u32, candidate: u32, initial: f32, words: u32) -> f32 {
    let base = bucket_base(candidate, words);
    var v = initial;
    for (var k = 0u; k < words; k++) {
        var mask = atomicLoad(&member[base + k]);
        while mask != 0u {
            let j = k * 32u + firstTrailingBit(mask);
            if candidate == sources[j] {
                if j < i { return LOW; }
                v += credit[j];
            }
            mask &= mask - 1u;
        }
    }
    return v;
}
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
    var mix = select(0.0, gate, count > 0u);
    var fence = 0u;
    if (p.flags & (ECHO | PREFILL)) == ECHO {
        if t == 0u {
            let s = lane_base(lane);
            let limit = state[s + 4u];
            fence = state[s + 9u];
            if limit != 0u {
                if g.x >= p.batch {
                    fence = advance_fence(p.d, u32(x[b - p.batch * STRIDE + ID]), fence);
                }
                fence = advance_fence(p.d, u32(x[b + ID]), fence);
            }
            echo = echo_scale(lane, state[s], pos, limit, fence);
        }
        mix *= workgroupUniformLoad(&echo);
    }
    let words = (count + 31u) / 32u;
    if BUCKETS != 0u {
        for (var i = t; i < BUCKETS * words; i += 128u) { atomicStore(&member[i], 0u); }
        workgroupBarrier();
    }
    for (var i = t; i < count; i += 128u) {
        let token = state[ids_offset(lane) + start + i];
        sources[i] = token;
        if BUCKETS != 0u { atomicOr(&member[bucket_base(token, words) + i / 32u], 1u << (i & 31u)); }
        credit[i] = mix * x[b + ALPHA + start + i];
    }
    workgroupBarrier();
    var value = (1.0 - mix) * inv;
    var id = lm;
    for (var i = t; i < count; i += 128u) {
        let candidate = sources[i];
        var v = (exp(x[b + LOGITS + candidate] - peak) * inv) * (1.0 - mix);
        if BUCKETS != 0u {
            v = add_credit(i, candidate, v, words);
        } else {
            for (var j = 0u; j < count; j++) {
                v += select(0.0, credit[j], candidate == sources[j]);
            }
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
        x[b + FENCE] = f32(fence);
    }
    if p.c != 0u {
        storageBarrier();
        commit_row(invocation);
    }
}
