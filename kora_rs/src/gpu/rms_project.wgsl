// Normalize the input once per group. Logical waves then consume the same
// aligned activations for a group of rows (or pairs of SwiGLU rows).
@group(0) @binding(1) var<storage, read_write> planes: array<vec4f>;
var<workgroup> normalized: array<vec4f, ROWS * (INNER / 4u)>;

fn project_sum(v: vec4f) -> f32 {
    return head_sum(0u, (v.x + v.z) + (v.y + v.w));
}

// The injected residual is published into UP, which is not yet live.
// No group may overwrite H, Z or READ_N while its peers still read them.
fn load_normalized(lane: u32, base: u32, n: u32, publish: bool) {
    var held: array<vec4f, INNER / 128u>;
    var sum = vec4f(0);
    var coeff = 0.0;
    if INJECT {
        var gate = vec4f(0);
        for (var k = 0u; k < INNER / 128u; k++) {
            let j = lane + k * 32u;
            gate = fma(planes[base + p.n / 4u + j], gain(p.m / 4u + j), gate);
        }
        for (var k = 0u; k < p.q / 128u; k++) {
            let j = lane + k * 32u;
            gate = fma(planes[base + p.o / 4u + j], gain((p.m + INNER) / 4u + j), gate);
        }
        coeff = 1.0 / (1.0 + exp(-(project_sum(gate) + param(p.h))));
    }
    for (var k = 0u; k < INNER / 128u; k++) {
        let j = k * 32u + lane;
        var v = planes[base + p.c / 4u + j];
        if INJECT {
            v = fma(vec4f(coeff), planes[base + DELTA / 4u + j], v);
            if publish { planes[base + UP / 4u + j] = v; }
        }
        held[k] = v;
        sum = fma(v, v, sum);
    }
    let inv = inverseSqrt(project_sum(sum) / f32(INNER) + 1e-5);
    for (var k = 0u; k < INNER / 128u; k++) {
        let i = k * 32u + lane;
        let v = (held[k] * inv) * gain(p.k / 4u + i);
        normalized[n * (INNER / 4u) + i] = v;
        if !GATED && !INJECT && publish { planes[base + p.l / 4u + i] = v; }
    }
}

@compute @workgroup_size(WAVES * 32u)
fn rms_project(@builtin(workgroup_id) g: vec3u, @builtin(subgroup_id) wave: u32,
        @builtin(num_subgroups) count: u32, @builtin(subgroup_invocation_id) id: u32) {
    let tid = wave * (WAVES * 32u / count) + id;
    let lane = tid & 31u;
    let row = g.x * WAVES + tid / 32u + p.j;
    let b = (g.y * ROWS + p.g) * (STRIDE / 4u);
    if tid < ROWS * 32u {
        let n = tid / 32u;
        let base = b + n * (STRIDE / 4u);
        if ANCHORS != 0u {
            load_route(lane, base, n, g.x == 0u);
        } else {
            load_normalized(lane, base, n, g.x == 0u);
        }
    }
    workgroupBarrier();
    var a: array<vec4f, ROWS>;
    var z: array<vec4f, ROWS>;
    for (var k = 0u; k < INNER / 256u; k++) {
        let j = k * 32u + lane;
        let off = select(j * 2u, (j / 4u) * 8u + (j & 3u), FORMAT == 3u);
        let y = unpack8(row * (INNER / 8u) + j, row);
        var u: Pair;
        if GATED { u = unpack8((row + FF) * (INNER / 8u) + j, row + FF); }
        for (var n = 0u; n < ROWS; n++) {
            let at = n * (INNER / 4u) + off;
            let x0 = normalized[at];
            let x1 = normalized[at + select(1u, 4u, FORMAT == 3u)];
            a[n] = fma(x1, y.hi, fma(x0, y.lo, a[n]));
            if GATED { z[n] = fma(x1, u.hi, fma(x0, u.lo, z[n])); }
        }
    }
    for (var n = 0u; n < ROWS; n++) {
        var v = project_sum(a[n]);
        if GATED { v = (v * (1.0 / (1.0 + exp(-v)))) * project_sum(z[n]); }
        if lane == 0u {
            let dest = b * 4u + n * STRIDE + p.d + row;
            planes[dest / 4u][dest & 3u] = v;
        }
    }
}
