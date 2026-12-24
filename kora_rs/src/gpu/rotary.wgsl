@group(1) @binding(0) var<storage, read_write> cache4: array<vec4f>;

var<workgroup> current: array<f32, 384>;
fn current4(at: u32) -> vec4f {
    return vec4f(current[at], current[at + 1u], current[at + 2u], current[at + 3u]);
}
// Decode prologues share the exact 32-lane norm tree and both RoPE halves.
// The draft block always uses the standalone rotate kernel for both updates.
fn rotated_pair(src: u32, j: u32, key: bool, relative: u32) -> vec2f {
    let lo = x[src];
    let hi = x[src + 32u];
    let sum = head_sum(j, fma(hi, hi, lo * lo));
    let inv = inverseSqrt(sum / 64.0 + 1e-5);
    let scale = select(p.b, p.c, key) + j;
    let rope = p.d + relative * 64u + j;
    let a = (lo * inv) * scalar(scale);
    let y = (hi * inv) * scalar(scale + 32u);
    let co = scalar(rope);
    let si = scalar(rope + 32u);
    return vec2f(a * co - y * si, y * co + a * si);
}

fn mixed_value(b: u32, h: u32, j: u32, publish: bool) -> f32 {
    let at = h * 64u + j;
    var v = x[b + QKV + D + WIDTH + at];
    if ROUTE && p.f == 1u {
        if publish { x[b + V0 + at] = v; }
    } else if p.e != 0u {
        let first = x[b + V0 + at];
        let m = scalar(p.e + h);
        v = select(fma(first - v, m - 1.0, first), fma(first - v, m, v), m < 0.5);
    }
    return v;
}
