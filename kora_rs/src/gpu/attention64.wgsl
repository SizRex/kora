// 16 adjacent threads cover a complete 64-component head. Each workgroup
// advances in groups of 32 scores and accumulates eight independent value
// vectors so sequential cache reads do not serialize the entire context.
var<workgroup> att_score: array<f32, T>;
var<workgroup> att_value: array<vec4f, 128>;
@group(1) @binding(0) var<storage, read_write> cache4: array<vec4f>;

@compute @workgroup_size(128)
fn attention64(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let r = g.y + p.a;
    let b = r * STRIDE;
    if x[b + VALID] == 0.0 { return; }
    let start = u32(x[b + START]);
    let count = u32(x[b + POS]) + 1u - start;
    let tid = wave_id * (128u / wave_count) + wave_lane;
    let component = tid % 16u;
    let part = tid / 16u;
    let q = load4(b + QKV + g.x * 64u + 4u * component);
    let base = head_base(r % p.batch, start, g.x / (HEADS / KV_HEADS)) / 4u + component;
    var peak = LOW;
    var j = 0u;
    for (; j + 32u <= count; j += 32u) {
        let i = j + part;
        let k = base + i * (KV_STEP / 4u);
        var s = vec4f(dot(q, cache4[k]), dot(q, cache4[k + 2u * KV_STEP]),
                      dot(q, cache4[k + 4u * KV_STEP]), dot(q, cache4[k + 6u * KV_STEP]));
        s += subgroupShuffleXor(s, 8u);
        s += subgroupShuffleXor(s, 4u);
        s += subgroupShuffleXor(s, 2u);
        s += subgroupShuffleXor(s, 1u);
        s *= 0.125;
        peak = max(peak, max(max(s.x,s.y),max(s.z,s.w)));
        if component == 0u {
            att_score[i] = s.x;
            att_score[i+8u] = s.y;
            att_score[i+16u] = s.z;
            att_score[i+24u] = s.w;
        }
    }
    for (; j < count; j += 8u) {
        let i = j + part;
        let key = cache4[base + min(i, count - 1u) * (KV_STEP / 4u)];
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
    let inv = 1.0 / reduce(t, total, false);
    var acc = vec4f(0);
    var offset = part;
    for (; offset + 24u < count; offset += 32u) {
        let at = base + offset * (KV_STEP / 4u) + value_offset() / 4u;
        let a = cache4[at];
        let h = cache4[at + 2u * KV_STEP];
        let c = cache4[at + 4u * KV_STEP];
        let d = cache4[at + 6u * KV_STEP];
        let p4 = vec4f(att_score[offset],att_score[offset+8u],att_score[offset+16u],att_score[offset+24u])*inv;
        acc = fma(vec4f(p4.x),a,acc);
        acc = fma(vec4f(p4.y),h,acc);
        acc = fma(vec4f(p4.z),c,acc);
        acc = fma(vec4f(p4.w),d,acc);
    }
    for (var i = offset; i < count; i += 8u) {
        let v = cache4[base + i * (KV_STEP / 4u) + value_offset() / 4u];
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
        let at = b + ATT + g.x * 64u + tid * 4u;
        x[at] = v.x;
        x[at + 1u] = v.y;
        x[at + 2u] = v.z;
        x[at + 3u] = v.w;
    }
}
