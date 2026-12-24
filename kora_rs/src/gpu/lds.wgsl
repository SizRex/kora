// Four logical waves compute the quadrants of an 8x8 output tile.
// Stage 256 K columns of each input in 16 KiB, then reuse the dequantized
// weights and FP32 activations across the other quadrants.
var<workgroup> al: array<vec4f, 256>;
var<workgroup> ah: array<vec4f, 256>;
var<workgroup> bl: array<vec4f, 256>;
var<workgroup> bh: array<vec4f, 256>;

@compute @workgroup_size(128)
fn tile(@builtin(workgroup_id) g: vec3u, @builtin(subgroup_id) wave: u32,
       @builtin(num_subgroups) count: u32, @builtin(subgroup_invocation_id) id: u32) {
    let tid = wave * (128u / count) + id;
    let lane = tid % 32u;
    let quad = tid / 32u;
    let seq = g.x * 8u + p.g;
    let row = g.y * select(8u, 4u, GATED) + p.j;
    let stride = INNER / 8u;
    let out_row = row + (quad & 1u) * select(4u, 2u, GATED);
    let at = (quad >> 1u) * 128u + lane;
    let bt = (quad & 1u) * 128u + lane;
    var sums: array<vec4f, 4>;
    for (var step = 0u; step < INNER / 256u; step++) {
        let j = lane + step*32u;
        let col = select(j * 2u, (j / 4u) * 8u + (j & 3u), FORMAT == 3u);
        if step != 0u { workgroupBarrier(); }
        for (var k = 0u; k < 2u; k++) {
            let r = quad + k * 4u;
            let y = row + select(r, (r / 4u)*2u + (r & 1u) + ((r>>1u)&1u)*FF, GATED);
            let u = (seq+r) * (STRIDE / 4u) + p.c / 4u + col;
            let i = tid + k * 128u;
            let w = unpack8(y*stride + j, y);
            al[i] = planes[u];
            ah[i] = planes[u + select(1u, 4u, FORMAT==3u)];
            bl[i] = w.lo;
            bh[i] = w.hi;
        }
        workgroupBarrier();
        let b0 = bl[bt];
        let b1 = bl[bt+32u];
        let b2 = bl[bt+64u];
        let b3 = bl[bt+96u];
        let c0 = bh[bt];
        let c1 = bh[bt+32u];
        let c2 = bh[bt+64u];
        let c3 = bh[bt+96u];
        for (var k = 0u; k < 4u; k++) {
            let v = fma4(al[at+32u*k], b0,b1,b2,b3,sums[k]);
            sums[k] = fma4(ah[at+32u*k], c0,c1,c2,c3,v);
        }
    }
    for (var k = 0u; k < 4u; k++) {
        var v = sums[k];
        v += subgroupShuffleXor(v,16u);
        v += subgroupShuffleXor(v,8u);
        v += subgroupShuffleXor(v,4u);
        v += subgroupShuffleXor(v,2u);
        v += subgroupShuffleXor(v,1u);
        if lane == 0u {
            store_tile(seq + (quad >> 1u) * 4u + k, out_row, v);
        }
    }
}
