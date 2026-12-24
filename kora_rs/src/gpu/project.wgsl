// Aligned model-width projections. Each wave accumulates one output
// feature for a token or a verifier pair. The two SwiGLU halves reuse
// the same activation loads and never make a round trip through UP.
@group(0) @binding(1) var<storage, read_write> planes: array<vec4f>;

fn horizontal(v: vec4f) -> f32 {
    return subgroupAdd((v.x + v.z) + (v.y + v.w));
}

@compute @workgroup_size(32)
fn project(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
    let r = g.x + p.j;
    let base = (g.y * ROWS + p.g) * (STRIDE / 4u) + p.c / 4u;
    var inv: array<f32, ROWS>;
    if FUSED && RMS {
        for (var n=0u;n<ROWS;n++) {
            var sum=vec4f(0);
            for (var k=0u;k<D/128u;k++) {
                let v=planes[base+n*(STRIDE/4u)+k*32u+t];
                sum=fma(v,v,sum);
            }
            inv[n]=inverseSqrt(subgroupAdd((sum.x+sum.z)+(sum.y+sum.w))/f32(D)+1e-5);
        }
    }
    var a: array<vec4f, ROWS>;
    var z: array<vec4f, ROWS>;
    for (var k = 0u; k < INNER / 256u; k++) {
        let j = k * 32u + t;
        let off = select(j * 2u, (j / 4u) * 8u + (j & 3u), FORMAT == 3u);
        let y = unpack8(r * (INNER / 8u) + j, r);
        var w1: Pair;
        if FUSED { w1 = unpack8((r + FF) * (INNER / 8u) + j, r + FF); }
        for (var n = 0u; n < ROWS; n++) {
            let at = base + n * (STRIDE / 4u) + off;
            var x0 = planes[at];
            var x1 = planes[at + select(1u, 4u, FORMAT == 3u)];
            if FUSED && RMS {
                x0 = (x0*inv[n])*gain(p.k/4u + off);
                x1 = (x1*inv[n])*gain(p.k/4u + off + select(1u, 4u, FORMAT == 3u));
            }
            a[n] = fma(x1, y.hi, fma(x0, y.lo, a[n]));
            if FUSED { z[n] = fma(x1, w1.hi, fma(x0, w1.lo, z[n])); }
        }
    }
    for (var n = 0u; n < ROWS; n++) {
        var v = horizontal(a[n]);
        if FUSED { v = (v * (1.0 / (1.0 + exp(-v)))) * horizontal(z[n]); }
        if t == 0u {
            let dest = (g.y * ROWS + p.g + n) * STRIDE + p.d + r;
            // The route or injection prologue may have published the
            // residual in a different slot while leaving H immutable.
            if p.i != 0u { v += planes[(dest + p.k) / 4u][dest & 3u]; }
            planes[dest / 4u][dest & 3u] = v;
        }
    }
}
