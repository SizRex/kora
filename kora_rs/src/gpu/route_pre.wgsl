fn param(at: u32) -> f32 { return gain(at / 4u)[at & 3u]; }
// Only the first workgroup publishes the routed residual, into Z.
// H and all previous anchors are immutable during this dispatch.
const PIECES = max(1u, D / 128u);
fn load_route(t: u32, at: u32, n: u32, publish: bool) {
    var row: array<vec4f, PIECES>;
    var sum = vec4f(0);
    let b = at + t;
    for (var k = 0u; k < PIECES; k++) {
        let v = planes[b + H / 4u + k * 32u];
        row[k] = v;
        sum = fma(v, v, sum);
    }
    let scale = sqrt(project_sum(sum) / f32(D) + 1e-5);
    let base = b + ANCHOR / 4u;
    var inv = 1.0 / scale;
    if ANCHORS > 0u {
        var logits = vec4f(LOW);
        for (var i = 0u; i < ANCHORS; i++) {
            var a = vec4f(0);
            for (var k = 0u; k < PIECES; k++) {
                let w = gain(p.h / 4u + t + k * 32u);
                a = fma(planes[base + i * (D / 4u) + k * 32u], w, a);
            }
            logits[i] = project_sum(a);
        }
        let identity = param(p.i) + log(f32(max(1u, ANCHORS)));
        let peak = max(identity, max(max(logits.x, logits.y), max(logits.z, logits.w)));
        let v = exp(logits - vec4f(peak));
        let self_score = exp(identity - peak);
        let denom = 1.0 / (self_score + (v.x + v.y) + (v.z + v.w));
        let coeff = v * denom;
        sum = vec4f(0);
        for (var k = 0u; k < PIECES; k++) {
            var a = vec4f(0);
            for (var i = 0u; i < ANCHORS; i++) {
                a = fma(planes[base + i * (D / 4u) + k * 32u], vec4f(coeff[i]), a);
            }
            let h = row[k] * (self_score * denom) + a * scale;
            row[k] = h;
            sum = fma(h, h, sum);
        }
        inv = inverseSqrt(project_sum(sum) / f32(D) + 1e-5);
    }
    for (var k = 0u; k < PIECES; k++) {
        let j = k * 32u + t;
        if publish && ANCHORS != 0u {
            planes[at + Z / 4u + j] = row[k];
        }
        normalized[n * (D / 4u) + j] = (row[k] * inv) * gain(p.c / 4u + j);
    }
}

