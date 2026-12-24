// 16 adjacent threads cover a complete 64-component head. Each workgroup
// advances eight positions at once and accumulates eight independent value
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
    let base = kv_base(r % p.batch, start) / 4u + g.x / (HEADS / KV_HEADS) * 16u + component;
    var peak = LOW;
    for (var j = 0u; j < count; j += 8u) {
        let i = j + part;
        let key = cache4[base + min(i, count - 1u) * (WIDTH / 2u)];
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
    for (var i = part; i < count; i += 8u) {
        let v = cache4[base + i * (WIDTH / 2u) + WIDTH / 4u];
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
