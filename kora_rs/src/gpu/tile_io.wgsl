// Common 4-feature microtile and SwiGLU stores for batched projections.
@group(0) @binding(1) var<storage, read_write> planes: array<vec4f>;

fn fma4(a: vec4f, b0: vec4f, b1: vec4f, b2: vec4f, b3: vec4f, sum: vec4f) -> vec4f {
    var v = fma(vec4f(a.x), vec4f(b0.x, b1.x, b2.x, b3.x), sum);
    v = fma(vec4f(a.y), vec4f(b0.y, b1.y, b2.y, b3.y), v);
    v = fma(vec4f(a.z), vec4f(b0.z, b1.z, b2.z, b3.z), v);
    return fma(vec4f(a.w), vec4f(b0.w, b1.w, b2.w, b3.w), v);
}

fn store_tile(seq: u32, row: u32, value: vec4f) {
    let dst = seq * (STRIDE / 4u) + p.d / 4u + row / 4u;
    if GATED {
        let act = (value.xy * (vec2f(1) / (vec2f(1) + exp(-value.xy)))) * value.zw;
        planes[dst][row & 2u] = act.x;
        planes[dst][(row & 2u) + 1u] = act.y;
    } else {
        var v = value;
        if p.i != 0u { v += planes[dst]; }
        planes[dst] = v;
    }
}
