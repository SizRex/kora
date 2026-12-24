struct Invocation {
    @builtin(workgroup_id) g: vec3u,
    @builtin(local_invocation_index) t: u32,
}
fn init_wave(inv: Invocation) {}

// Shared by the 128-thread kernels. A final barrier protects the result
// when a second reduction reuses the same workgroup memory.
var<workgroup> partial: array<f32, 128>;
var<workgroup> winner: array<u32, 128>;

fn reduce(t: u32, value: f32, take_max: bool) -> f32 {
    partial[t] = value;
    workgroupBarrier();
    for (var n = 64u; n > 0u; n >>= 1u) {
        if t < n {
            let a = partial[t];
            let b = partial[t + n];
            partial[t] = select(a + b, max(a, b), take_max);
        }
        workgroupBarrier();
    }
    return workgroupUniformLoad(&partial[0]);
}

fn best_id(t: u32, score: f32, id: u32) -> u32 {
    partial[t] = score;
    winner[t] = id;
    workgroupBarrier();
    for (var n = 64u; n > 0u; n >>= 1u) {
        if t < n {
            let a = partial[t];
            let b = partial[t + n];
            if b > a || (a == b && winner[t + n] < winner[t]) {
                partial[t] = b;
                winner[t] = winner[t + n];
            }
        }
        workgroupBarrier();
    }
    return workgroupUniformLoad(&winner[0]);
}


