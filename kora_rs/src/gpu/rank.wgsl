// Select four candidates per wave, then rank at most sixteen survivors.
// A strict index tiebreaker is shared with the portable full ranking.
var<workgroup> finalists: array<vec2u, 16>;

fn top4(t: u32) {
    if SIDE != 128u { rank_all(t); return; }
    var v = vec2f(biased[t], biased[SIDE + t]);
    for (var k = 0u; k < 4u; k++) {
        let peak = subgroupMax(v);
        let id = subgroupMin(select(vec2u(0xffffffffu), vec2u(t), v == peak));
        if wave_lane == 0u { finalists[4u * wave_id + k] = id; }
        v = select(v, vec2f(LOW), id == vec2u(t));
    }
    workgroupBarrier();
    let n = 4u * wave_count;
    if t < n {
        let i = finalists[t];
        let value = vec2f(biased[i.x], biased[SIDE + i.y]);
        var rank = vec2u(0);
        for (var k = 0u; k < n; k++) {
            let j = finalists[k];
            let y = vec2f(biased[j.x], biased[SIDE + j.y]);
            rank += vec2u((y > value) | ((y == value) & (j < i)));
        }
        if rank.x < 4u { marginal[rank.x] = i.x; }
        if rank.y < 4u { marginal[rank.y + 4u] = i.y; }
    }
}
