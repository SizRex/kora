// Four adjacent output features. Each logical wave accumulates four
// sequences. Q4_0 stages the entire 768-wide panel once for 32 sequences
// (12 KiB). Wider formats use 256 columns and 16 sequences per group.
const WG = TM * 8u;
const WS = select(32u, 96u, TM == 32u);
const LOAD = (4u * WS + WG - 1u) / WG;
var<workgroup> panel0: array<vec4f, WS * 4u>;
var<workgroup> panel1: array<vec4f, WS * 4u>;

@compute @workgroup_size(WG)
fn panel(@builtin(workgroup_id) g: vec3u, @builtin(subgroup_id) wave: u32,
         @builtin(num_subgroups) count: u32, @builtin(subgroup_invocation_id) id: u32) {
    let tid = wave * (WG / count) + id;
    let lane = tid % 32u;
    let seq = g.x * TM + p.g + (tid / 32u) * 4u;
    let row = g.y * select(4u, 2u, GATED) + p.j;
    let base = seq * (STRIDE / 4u) + p.c / 4u;
    var sums: array<vec4f, 4>;
    for (var k = 0u; k < D / 8u; k += WS) {
        var next: array<Pair, LOAD>;
        for (var i = 0u; i < LOAD; i++) {
            let at = tid + i * WG;
            let r = at / WS;
            let dst = row + select(r, (r & 1u) + (r / 2u) * FF, GATED);
            if at < 4u * WS { next[i] = unpack8(dst * (D / 8u) + k + at % WS, dst); }
        }
        if k != 0u { workgroupBarrier(); }
        for (var i = 0u; i < LOAD; i++) {
            let at = tid + i * WG;
            if at < 4u * WS {
                panel0[at] = next[i].lo;
                panel1[at] = next[i].hi;
            }
        }
        workgroupBarrier();
        for (var v = lane; v < WS; v += 32u) {
            let j = k + v;
            let col = select(j * 2u, (j / 4u) * 8u + (j & 3u), FORMAT == 3u);
            let b0 = panel0[v];
            let b1 = panel0[v + WS];
            let b2 = panel0[v + 2u * WS];
            let b3 = panel0[v + 3u * WS];
            let c0 = panel1[v];
            let c1 = panel1[v + WS];
            let c2 = panel1[v + 2u * WS];
            let c3 = panel1[v + 3u * WS];
            for (var i = 0u; i < 4u; i++) {
                let at = base + i * (STRIDE / 4u) + col;
                let r = fma4(planes[at], b0, b1, b2, b3, sums[i]);
                sums[i] = fma4(planes[at + select(1u, 4u, FORMAT == 3u)], c0, c1, c2, c3, r);
            }
        }
    }
    for (var j = 0u; j < 4u; j++) {
        var v = sums[j];
        v += subgroupShuffleXor(v, 16u);
        v += subgroupShuffleXor(v, 8u);
        v += subgroupShuffleXor(v, 4u);
        v += subgroupShuffleXor(v, 2u);
        v += subgroupShuffleXor(v, 1u);
        if lane == 0u { store_tile(seq + j, row, v); }
    }
}
