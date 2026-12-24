// FXC also requires proof that every thread takes the same branch
// around a barrier, even for row metadata addressed by workgroup ID.
var<workgroup> branch: u32;
fn uniform_flag(t: u32, value: bool) -> bool {
    if t == 0u { branch = u32(value); }
    return workgroupUniformLoad(&branch) != 0u;
}

fn argmax(t: u32, begin: u32) -> u32 {
    var peak = LOW;
    var id = 0u;
    for (var j = t; j < V; j += 128u) {
        let v = x[begin + j];
        if v > peak {
            id = j;
            peak = v;
        }
    }
    return best_id(t, peak, id);
}

fn squares(t: u32, begin: u32, len: u32) -> f32 {
    var s = 0.0;
    for (var j = t; j < len; j += 128u) {
        let a = x[begin + j];
        s = fma(a, a, s);
    }
    return reduce(t, s, false);
}

fn inv_rms(t: u32, begin: u32, len: u32) -> f32 {
    return inverseSqrt(squares(t, begin, len) / f32(len) + 1e-5);
}
