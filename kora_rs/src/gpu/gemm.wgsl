// Register tile for dense batched projections. Four adjacent output
// features share the same activation loads. Each input weight vector is
// used by ROWS sequences before the next iteration over the inner axis.
@group(0) @binding(1) var<storage, read_write> planes: array<vec4f>;

fn dot8(a: vec4f, b: vec4f, w: Pair) -> f32 {
    return dot(a, w.lo) + dot(b, w.hi);
}

@compute @workgroup_size(32)
fn gemm(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
    let y = g.x * 4u + p.j;
    let first = (g.y * ROWS + p.g) * (STRIDE / 4u);
    let stride = p.e / 8u;
    var sums: array<vec4f, ROWS>;
    for (var j = t; j < stride; j += 32u) {
        let i = y * stride + j;
        let w0 = unpack8(i, y);
        let w1 = unpack8(i + stride, y + 1u);
        let w2 = unpack8(i + 2u * stride, y + 2u);
        let w3 = unpack8(i + 3u * stride, y + 3u);
        let col = select(j * 2u, (j / 4u) * 8u + (j & 3u), FORMAT == 3u);
        for (var k = 0u; k < ROWS; k++) {
            let at = first + k * (STRIDE / 4u) + p.c / 4u + col;
            let a = planes[at];
            let b = planes[at + select(1u, 4u, FORMAT == 3u)];
            sums[k] += vec4f(dot8(a, b, w0), dot8(a, b, w1), dot8(a, b, w2), dot8(a, b, w3));
        }
    }
    for (var k = 0u; k < ROWS; k++) {
        var v = subgroupAdd(sums[k]);
        if t == 0u {
            let dst = first + k * (STRIDE / 4u) + p.d / 4u + y / 4u;
            if p.i != 0u { v += planes[dst]; }
            planes[dst] = v;
        }
    }
}
