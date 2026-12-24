// Four groups of sixteen lanes accumulate one quadrant apiece. The
// register tile avoids LDS synchronization on large quantized projections.
@compute @workgroup_size(64)
fn tile(@builtin(workgroup_id) g: vec3u, @builtin(subgroup_id) wave: u32,
       @builtin(num_subgroups) count: u32, @builtin(subgroup_invocation_id) id: u32) {
    let tid = wave * (64u / count) + id;
    let lane = tid % (16u);
    let quad = tid / (16u);
    let seq = g.x * 8u + p.g;
    let row = g.y * select(8u, 4u, GATED) + p.j;
    let stride = INNER / 8u;
    let out_row = row + (quad & 1u) * select(4u, 2u, GATED);
    let other = out_row + select(2u, FF, GATED);
    let first = (seq + (quad >> 1u)*4u) * (STRIDE / 4u) + p.c / 4u;
    var sums: array<vec4f, 4>;
    for (var j = lane; j < stride; j += 16u) {
        let col = select(j * 2u, (j / 4u) * 8u + (j & 3u), FORMAT == 3u);
        let b0 = unpack8(out_row*stride+j,out_row);
        let b1 = unpack8((out_row+1u)*stride+j,out_row+1u);
        let b2 = unpack8(other*stride+j,other);
        let b3 = unpack8((other+1u)*stride+j,other+1u);
        for (var k = 0u; k < 4u; k++) {
            let at = first + k*(STRIDE / 4u)+col;
            let v = fma4(planes[at], b0.lo,b1.lo,b2.lo,b3.lo,sums[k]);
            sums[k] = fma4(planes[at + select(1u,4u,FORMAT==3u)], b0.hi,b1.hi,b2.hi,b3.hi,v);
        }
    }
    for (var k = 0u; k < 4u; k++) {
        var v = sums[k];
        v += subgroupShuffleXor(v, 8u);
        v += subgroupShuffleXor(v,4u);
        v += subgroupShuffleXor(v,2u);
        v += subgroupShuffleXor(v,1u);
        if lane == 0u {
            store_tile(seq + (quad >> 1u) * 4u + k, out_row, v);
        }
    }
}
