// The full-size model has six vec4s per wave lane. Keep one row in
// registers and hand the routed result straight to pre-attention RMSNorm
// on layers without intervening Engram or semantic injections.
@group(0) @binding(0) var<storage, read> params4: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> planes: array<vec4f>;
const COLS = D / 4u;
const PIECES = (D + 127u) / 128u;

@compute @workgroup_size(32)
fn norm_wave(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
    let b = (g.x + p.e) * (STRIDE / 4u) + t;
    var row: array<vec4f, PIECES>;
    var sum = vec4f(0);
    for (var k = 0u; k < PIECES; k++) {
        let v = planes[b + p.a / 4u + k * 32u];
        row[k] = v;
        sum = fma(v, v, sum);
    }
    let rms = inverseSqrt(subgroupAdd((sum.x + sum.z) + (sum.y + sum.w)) / f32(D) + 1e-5);
    for (var k = 0u; k < PIECES; k++) {
        let w = params4[p.d / 4u + t + k * 32u];
        planes[b + p.b / 4u + k * 32u] = (row[k] * rms) * w;
    }
}

@compute @workgroup_size(32)
fn route_wave(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
    let b = g.x * (STRIDE / 4u) + t;
    var row: array<vec4f, PIECES>;
    var sum = vec4f(0);
    for (var k = 0u; k < PIECES; k++) {
        let v = planes[b + H / 4u + k * 32u];
        row[k] = v;
        sum = fma(v, v, sum);
    }
    let scale = sqrt(subgroupAdd((sum.x + sum.z) + (sum.y + sum.w)) / f32(D) + 1e-5);
    let count = select(p.a, ANCHORS, ANCHORS != 0u);
    let base = b + ANCHOR / 4u;
    if p.b != 0u {
        for (var k = 0u; k < PIECES; k++) {
            planes[base + (count - 1u) * COLS + k * 32u] = row[k] / scale;
        }
    }
    var inv = 1.0 / scale;
    if p.c != 0u {
        var logits = vec4f(LOW);
        for (var i = 0u; i < count; i++) {
            var a = vec4f(0);
            for (var k = 0u; k < PIECES; k++) {
                let w = params4[p.c / 4u + t + k * 32u];
                a = fma(planes[base + i * COLS + k * 32u], w, a);
            }
            logits[i] = subgroupAdd((a.x + a.z) + (a.y + a.w));
        }
        let identity = params4[p.d / 4u].x + log(f32(count));
        let peak = max(identity, max(max(logits.x, logits.y), max(logits.z, logits.w)));
        let v = exp(logits - vec4f(peak));
        let self_score = exp(identity - peak);
        let denom = 1.0 / (self_score + (v.x + v.y) + (v.z + v.w));
        let coeff = v * denom;
        sum = vec4f(0);
        for (var k = 0u; k < PIECES; k++) {
            var a = vec4f(0);
            for (var i = 0u; i < count; i++) {
                a = fma(planes[base + i * COLS + k * 32u], vec4f(coeff[i]), a);
            }
            let h = row[k] * (self_score * denom) + a * scale;
            row[k] = h;
            planes[b + H / 4u + k * 32u] = h;
            sum = fma(h, h, sum);
        }
        inv = inverseSqrt(subgroupAdd((sum.x + sum.z) + (sum.y + sum.w)) / f32(D) + 1e-5);
    }
    if p.e != 0u {
        for (var k = 0u; k < PIECES; k++) {
            let w = params4[p.e / 4u + t + k * 32u];
            planes[b + Z / 4u + k * 32u] = (row[k] * inv) * w;
        }
    }
}
