// With 32- or 64-lane waves a 128-thread workgroup needs only four
// exchange slots. The subgroup builtins avoid relying on local ID order.
struct Invocation {
    @builtin(workgroup_id) g: vec3u,
    @builtin(local_invocation_index) t: u32,
    @builtin(subgroup_id) wave: u32,
    @builtin(num_subgroups) count: u32,
    @builtin(subgroup_invocation_id) lane: u32,
}

var<private> wave_id: u32;
var<private> wave_count: u32;
var<private> wave_lane: u32;
var<workgroup> partial: array<f32, 4>;
var<workgroup> winner: array<u32, 4>;

fn init_wave(inv: Invocation) {
    wave_id = inv.wave;
    wave_count = inv.count;
    wave_lane = inv.lane;
}

fn reduce(t: u32, value: f32, take_max: bool) -> f32 {
    var v = 0.0;
    if take_max { v = subgroupMax(value); }
    else { v = subgroupAdd(value); }
    if wave_lane == 0u { partial[wave_id] = v; }
    workgroupBarrier();
    var a = partial[0];
    for (var i = 1u; i < wave_count; i++) {
        let b = partial[i];
        a = select(a + b, max(a, b), take_max);
    }
    workgroupBarrier();
    return a;
}

fn best_id(t: u32, score: f32, id: u32) -> u32 {
    let peak = subgroupMax(score);
    let best = subgroupMin(select(0xffffffffu, id, score == peak));
    if wave_lane == 0u {
        partial[wave_id] = peak;
        winner[wave_id] = best;
    }
    workgroupBarrier();
    var result = winner[0];
    var value = partial[0];
    for (var i = 1u; i < wave_count; i++) {
        let other = partial[i];
        if other > value || (other == value && winner[i] < result) {
            result = winner[i];
            value = other;
        }
    }
    workgroupBarrier();
    return result;
}

