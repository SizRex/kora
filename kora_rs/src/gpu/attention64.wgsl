// 16 adjacent threads cover a complete 64-component head. Each workgroup
// advances in groups of 32 scores and accumulates eight independent value
// vectors so sequential cache reads do not serialize the entire context.
var<workgroup> att_score: array<f32, select(T, SEGMENT, PARTIAL)>;
var<workgroup> att_value: array<vec4f, 128>;

// Each query group computes its current KV locally. The trial also recomputes
// the previous row of the pair, unless cut by BOS. Only the first query
// publishes a KV head. No group reads another group's concurrent writes.
fn rotate_current(b: u32, head: u32, tid: u32, pos: u32, start: u32, slot: u32) {
    let h = head / (HEADS / KV_HEADS);
    if tid < 64u {
        let j = tid & 31u;
        let key = tid >= 32u;
        let src = b + QKV + select(head * 64u, D + h * 64u, key) + j;
        let v = rotated_pair(src, j, key, pos - start);
        let at = slot + select(0u, 64u, key) + j;
        current[at] = v.x;
        current[at + 32u] = v.y;
    } else {
        let j = tid - 64u;
        let publish = slot == 0u && head % (HEADS / KV_HEADS) == 0u;
        current[slot + 128u + j] = mixed_value(b, h, j, publish);
    }
}

fn kv_read(base: u32, i: u32, count: u32, prefix: u32, component: u32, value: bool) -> vec4f {
    if FOLD && i >= prefix {
        let off = (count - 1u - i) * 192u + select(64u, 128u, value);
        return current4(off + component * 4u);
    }
    return cache4[base + i * (KV_STEP / 4u) + select(0u, value_offset() / 4u, value)];
}

@compute @workgroup_size(128)
fn attention64(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let r = g.y + p.a;
    let b = r * STRIDE;
    if x[b + VALID] == 0.0 { return; }
    let head = select(g.x, g.x / max(1u, p.b), PARTIAL);
    let slice = select(0u, g.x % max(1u, p.b), PARTIAL);
    let start = u32(x[b + START]) + slice * SEGMENT;
    let pos = u32(x[b + POS]);
    if start > pos { return; }
    let count = min(pos + 1u - start, select(T, SEGMENT, PARTIAL));
    let pair = FOLD && r >= p.batch && count > 1u;
    let prefix = count - u32(FOLD) - u32(pair);
    let tid = wave_id * (128u / wave_count) + wave_lane;
    let component = tid % 16u;
    let part = tid / 16u;
    let base = head_base(r % p.batch, start, head / (HEADS / KV_HEADS)) / 4u + component;
    var peak = LOW;
    var q: vec4f;
    if FOLD {
        rotate_current(b, g.x, tid, pos, start, 0u);
        if pair {
            rotate_current(b - STRIDE * p.batch, g.x, tid, pos - 1u, start, 192u);
        }
        workgroupBarrier();
        q = current4(component * 4u);
        if tid < 16u && g.x % (HEADS / KV_HEADS) == 0u {
            let dst = base + (count - 1u) * (KV_STEP / 4u);
            cache4[dst] = current4(64u + component * 4u);
            cache4[dst + value_offset() / 4u] = current4(128u + component * 4u);
        }
    } else {
        q = load4(b + QKV + head * 64u + 4u * component);
    }
    var j = 0u;
    for (; j + 32u <= count; j += 32u) {
        let i = j + part;
        var s = vec4f(
            dot(q, kv_read(base, i, count, prefix, component, false)),
            dot(q, kv_read(base, i + 8u, count, prefix, component, false)),
            dot(q, kv_read(base, i + 16u, count, prefix, component, false)),
            dot(q, kv_read(base, i + 24u, count, prefix, component, false))
        );
        s += subgroupShuffleXor(s, 8u);
        s += subgroupShuffleXor(s, 4u);
        s += subgroupShuffleXor(s, 2u);
        s += subgroupShuffleXor(s, 1u);
        s *= 0.125;
        peak = max(peak, max(max(s.x, s.y), max(s.z, s.w)));
        if component == 0u {
            att_score[i] = s.x;
            att_score[i + 8u] = s.y;
            att_score[i + 16u] = s.z;
            att_score[i + 24u] = s.w;
        }
    }
    for (; j < count; j += 8u) {
        let i = j + part;
        let key = kv_read(base, min(i, count - 1u), count, prefix, component, false);
        var score = dot(q, key);
        score += subgroupShuffleXor(score, 8u);
        score += subgroupShuffleXor(score, 4u);
        score += subgroupShuffleXor(score, 2u);
        score += subgroupShuffleXor(score, 1u);
        score *= 0.125;
        if i < count {
            peak = max(peak, score);
            if component == 0u { att_score[i] = score; }
        }
    }
    peak = reduce(t, peak, true);
    var total = 0.0;
    for (var i = t; i < count; i += 128u) {
        let a = exp(att_score[i] - peak);
        att_score[i] = a;
        total += a;
    }
    let mass = reduce(t, total, false);
    let inv = select(1.0 / mass, 1.0, PARTIAL);
    if PARTIAL && t == 0u {
        x[b + DRAFT + g.x * 68u + 64u] = peak;
        x[b + DRAFT + g.x * 68u + 65u] = mass;
    }
    var acc = vec4f(0);
    var offset = part;
    for (; offset + 24u < count; offset += 32u) {
        let a = kv_read(base, offset, count, prefix, component, true);
        let h = kv_read(base, offset + 8u, count, prefix, component, true);
        let c = kv_read(base, offset + 16u, count, prefix, component, true);
        let d = kv_read(base, offset + 24u, count, prefix, component, true);
        let p4 = vec4f(att_score[offset], att_score[offset + 8u], att_score[offset + 16u], att_score[offset + 24u]) * inv;
        acc = fma(vec4f(p4.x), a, acc);
        acc = fma(vec4f(p4.y), h, acc);
        acc = fma(vec4f(p4.z), c, acc);
        acc = fma(vec4f(p4.w), d, acc);
    }
    for (var i = offset; i < count; i += 8u) {
        let v = kv_read(base, i, count, prefix, component, true);
        acc = fma(vec4f(att_score[i] * inv), v, acc);
    }
    att_value[tid] = acc;
    workgroupBarrier();
    if tid < 16u {
        let a = att_value[tid] + att_value[tid + 16u];
        let h = att_value[tid + 32u] + att_value[tid + 48u];
        let c = att_value[tid + 64u] + att_value[tid + 80u];
        let d = att_value[tid + 96u] + att_value[tid + 112u];
        let v = (a + h) + (c + d);
        let at = b + select(ATT + g.x * 64u, DRAFT + g.x * 68u, PARTIAL) + tid * 4u;
        x[at] = v.x;
        x[at + 1u] = v.y;
        x[at + 2u] = v.z;
        x[at + 3u] = v.w;
    }
}

// DRAFT is dead from proposal selection until the next draft-head projection.
// Each segment stores its maximum, exponential mass and unnormalized vector.
@compute @workgroup_size(32)
fn attention_merge(@builtin(workgroup_id) g: vec3u, @builtin(subgroup_invocation_id) lane: u32) {
    let b = (g.y + p.a) * STRIDE;
    if x[b + VALID] == 0.0 { return; }
    let n = (u32(x[b + POS]) - u32(x[b + START]) + SEGMENT) / SEGMENT;
    let at = b + DRAFT + g.x * p.b * 68u;
    var mx = LOW;
    if lane < n { mx = x[at + lane * 68u + 64u]; }
    let peak = subgroupMax(mx);
    var coeff = 0.0;
    var mass = 0.0;
    if lane < n {
        coeff = exp(mx - peak);
        mass = coeff * x[at + lane * 68u + 65u];
    }
    let inv = 1.0 / subgroupAdd(mass);
    var v = vec2f(0);
    for (var i = 0u; i < n; i++) {
        let w = subgroupShuffle(coeff, i);
        let pos = at + i * 68u + 2u * lane;
        v = fma(vec2f(w), vec2f(x[pos], x[pos + 1u]), v);
    }
    let dst = b + ATT + g.x * 64u + lane * 2u;
    x[dst] = v.x * inv;
    x[dst + 1u] = v.y * inv;
}
