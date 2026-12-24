// One wave owns one output row. Every lane consumes eight consecutive
// weights, or the two groups of four that share bytes for Q4_0. Neighbouring
// lanes therefore read adjacent 16/8/4 byte words respectively. A multi-row
// tile reuses each unpacked vector for several independent input sequences.
@compute @workgroup_size(32)
fn gemv(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
    // a/b data and scale planes, c/d input and output slots, e/f width
    // and height, g first scratch row, h row count, i residual flag,
    // j projection rows skipped for KV-only draft updates.
    let row = g.x + p.j;
    let first = g.y * ROWS;
    let start = (p.g + first) * STRIDE;
    let width = p.e;
    let rows = p.h;
    var acc: array<vec4f, ROWS>;
    let stride = select(width / 8u, ((width + 31u) / 32u) * 4u, FORMAT == 3u);
    for (var j = t; j < stride; j += 32u) {
        let i = row * stride + j;
        let y = unpack8(i, row);
        let offset = select(j * 8u, (j / 4u) * 32u + (j & 3u) * 4u, FORMAT == 3u);
        let hi = offset + select(4u, 16u, FORMAT == 3u);
        for (var k = 0u; k < ROWS; k++) {
            let at = start + k * STRIDE + p.c;
            var a = vec4f(0);
            var b = vec4f(0);
            if offset < width { a = load4(at + offset); }
            if hi < width { b = load4(at + hi); }
            acc[k] = fma(a, y.lo, acc[k]);
            acc[k] = fma(b, y.hi, acc[k]);
        }
    }
    for (var k = 0u; k < ROWS; k++) {
        let a = acc[k];
        var v = wave_sum(t, (a.x + a.z) + (a.y + a.w));
        if t == 0u && first + k < rows {
            let dst = start + k * STRIDE + p.d + row;
            if p.i != 0u { v += x[dst]; }
            x[dst] = v;
        }
    }
}
