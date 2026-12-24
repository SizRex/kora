// One workgroup owns all three queries of a KV head in a large batch.
// Online softmax reads both FP32 planes once per position. A trial follows
// its first row in the same group, so only local synchronization is needed.
const GROUP_SIZE = 128u;
const PARTS = GROUP_SIZE / 16u;
var<workgroup> values: array<vec4f, 3u * GROUP_SIZE>;
var<workgroup> reduce3: array<vec3f, GROUP_SIZE / 32u>;

fn across(v: vec3f, peak: bool) -> vec3f {
    var a = vec3f(0);
    if peak { a = subgroupMax(v); } else { a = subgroupAdd(v); }
    if wave_lane == 0u { reduce3[wave_id] = a; }
    workgroupBarrier();
    var sum = reduce3[0];
    for (var i = 1u; i < wave_count; i++) {
        let w = reduce3[i];
        sum = select(sum + w, max(sum, w), peak);
    }
    workgroupBarrier();
    return sum;
}

fn score3(k: vec4f, q0: vec4f, q1: vec4f, q2: vec4f) -> vec3f {
    var s = vec3f(dot(q0, k), dot(q1, k), dot(q2, k));
    s += subgroupShuffleXor(s, 8u);
    s += subgroupShuffleXor(s, 4u);
    s += subgroupShuffleXor(s, 2u);
    s += subgroupShuffleXor(s, 1u);
    return s * 0.125;
}

fn rotate_group(tid: u32, b: u32, group: u32, pos: u32, start: u32) {
    let q = tid / 32u;
    let j = tid & 31u;
    let key = q == 3u;
    let src = b + QKV + select((group * 3u + q) * 64u, D + group * 64u, key) + j;
    let v = rotated_pair(src, j, key, pos - start);
    current[q * 64u + j] = v.x;
    current[q * 64u + j + 32u] = v.y;
    if tid < 64u { current[256u + tid] = mixed_value(b, group, tid, true); }
}

fn packed_row(g: vec3u, r: u32) {
    let b = r * STRIDE;
    if x[b + VALID] == 0.0 { return; }
    let start = u32(x[b + START]);
    let count = u32(x[b + POS]) + 1u - start;
    let tid = wave_id * (GROUP_SIZE / wave_count) + wave_lane;
    let component = tid % 16u;
    let part = tid / 16u;
    let base = head_base(r % p.batch, start, g.x) / 4u + component;
    rotate_group(tid, b, g.x, u32(x[b + POS]), start);
    workgroupBarrier();
    let q0 = current4(component * 4u);
    let q1 = current4(64u + component * 4u);
    let q2 = current4(128u + component * 4u);
    if tid < 16u {
        let dst = base + (count - 1u) * 16u;
        cache4[dst] = current4(192u + component * 4u);
        cache4[dst + value_offset() / 4u] = current4(256u + component * 4u);
    }
    storageBarrier();

    var peak = vec3f(LOW);
    var total = vec3f(0);
    var a = vec4f(0);
    var h = vec4f(0);
    var c = vec4f(0);
    let vbase = base + value_offset() / 4u;
    for (var i = part; i < count; i += PARTS) {
        let key = cache4[base + i * 16u];
        let val = cache4[vbase + i * 16u];
        let s = score3(key, q0, q1, q2);
        let next = max(peak, s);
        let correction = exp(peak - next);
        let w = exp(s - next);
        total = fma(total, correction, w);
        a = fma(vec4f(w.x), val, a * correction.x);
        h = fma(vec4f(w.y), val, h * correction.y);
        c = fma(vec4f(w.z), val, c * correction.z);
        peak = next;
    }
    let top = across(peak, true);
    let factor = exp(peak - top);
    let mass = across(select(vec3f(0), total * factor, component == 0u), false);
    let co = factor / mass;
    values[tid] = a * co.x;
    values[tid + GROUP_SIZE] = h * co.y;
    values[tid + 2u * GROUP_SIZE] = c * co.z;
    workgroupBarrier();
    if tid < 48u {
        let first = (tid / 16u) * GROUP_SIZE + component;
        var sum = vec4f(0);
        for (var i = 0u; i < PARTS; i += 4u) {
            let at = first + i * 16u;
            sum += (values[at] + values[at + 16u]) + (values[at + 32u] + values[at + 48u]);
        }
        let dst = b + ATT + g.x * 192u + tid * 4u;
        x[dst] = sum.x;
        x[dst + 1u] = sum.y;
        x[dst + 2u] = sum.z;
        x[dst + 3u] = sum.w;
    }
}

@compute @workgroup_size(GROUP_SIZE)
fn attention_gqa(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    packed_row(g, g.y);
    if p.steps == 2u {
        workgroupBarrier();
        storageBarrier();
        packed_row(g, g.y + p.batch);
    }
}
