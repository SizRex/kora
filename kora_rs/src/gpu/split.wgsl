// Long FFN rows have little output parallelism. Cooperating waves own
// disjoint K slices and exchange just one FP32 partial per wave and token.
@group(0) @binding(1) var<storage, read_write> planes: array<vec4f>;
var<workgroup> partial: array<f32, ROWS * (WG / 32u)>;

@compute @workgroup_size(WG)
fn split_k(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32,
           @builtin(subgroup_id) wave: u32, @builtin(num_subgroups) count: u32,
           @builtin(subgroup_invocation_id) lane: u32) {
    let base = (g.y * ROWS + p.g) * (STRIDE / 4u) + p.c / 4u;
    var a: array<vec4f, ROWS>;
    for (var j = t; j < FF / 8u; j += WG) {
        let off = select(j * 2u, (j / 4u) * 8u + (j & 3u), FORMAT == 3u);
        let y = unpack8(g.x * (FF / 8u) + j, g.x);
        for (var n = 0u; n < ROWS; n++) {
            let at = base + n * (STRIDE / 4u) + off;
            let x0 = planes[at];
            let x1 = planes[at + select(1u, 4u, FORMAT == 3u)];
            a[n] = fma(x1, y.hi, fma(x0, y.lo, a[n]));
        }
    }
    for (var n = 0u; n < ROWS; n++) {
        let v = a[n];
        let s = subgroupAdd((v.x + v.z) + (v.y + v.w));
        if lane == 0u { partial[n * (WG / 32u) + wave] = s; }
    }
    workgroupBarrier();
    if t < ROWS {
        var sum = partial[t * (WG / 32u)];
        for (var i = 1u; i < count; i++) { sum += partial[t * (WG / 32u) + i]; }
        let dest = (g.y * ROWS + p.g + t) * STRIDE + p.d + g.x;
        planes[dest / 4u][dest & 3u] += sum;
    }
}
