// Keep the CPU AVX2/AVX-512 FMA chains for seeded draws. Four adjacent
// lanes own the same 32 columns modulo K as the four CPU accumulators.
@group(0) @binding(1) var<storage, read_write> planes: array<vec4f>;
fn ordered_sum(lo: vec4f, hi: vec4f) -> f32 {
    var a = lo;
    var b = hi;
    var c: vec4f;
    if FORMAT == 3u {
        // Q4_0 pairs columns 16 apart within each byte.
        a += subgroupShuffleXor(a, 2u);
        b += subgroupShuffleXor(b, 2u);
        c = a + b;
        c += subgroupShuffleXor(c, 1u);
    } else {
        a += subgroupShuffleXor(a, 1u);
        b += subgroupShuffleXor(b, 1u);
        a += subgroupShuffleXor(a, 2u);
        b += subgroupShuffleXor(b, 2u);
        c = a + b;
    }
    return (c.x + c.z) + (c.y + c.w);
}

@compute @workgroup_size(32)
fn ordered(@builtin(workgroup_id) g: vec3u, @builtin(subgroup_invocation_id) id: u32) {
    let row = g.x * 8u + p.j + id / 4u;
    let lane = id & 3u;
    let first = (g.y * ROWS + p.g) * (STRIDE / 4u);
    var a: array<vec4f, ROWS>;
    var b: array<vec4f, ROWS>;
    for (var k = 0u; k < p.e / 32u; k++) {
        let w = unpack8(row * (p.e / 8u) + k * 4u + lane, row);
        let off = k * 8u + select(lane * 2u, lane, FORMAT == 3u);
        for (var n = 0u; n < ROWS; n++) {
            let at = first + n * (STRIDE / 4u) + p.c / 4u + off;
            a[n] = fma(planes[at], w.lo, a[n]);
            b[n] = fma(planes[at + select(1u, 4u, FORMAT == 3u)], w.hi, b[n]);
        }
    }
    for (var n = 0u; n < ROWS; n++) {
        var v = ordered_sum(a[n], b[n]) * row_gain(row);
        if lane == 0u {
            let dst = first + n * (STRIDE / 4u) + p.d / 4u + row / 4u;
            if p.i != 0u { v += planes[dst][row & 3u]; }
            planes[dst][row & 3u] = v;
        }
    }
}
