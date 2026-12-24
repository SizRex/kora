// Time-major tiles. The history cursor is advanced only by commit.
// Invalid padding in ragged batches may use scratch but never writes a KV.
fn row_info(r: u32, offset: u32, writer: bool) -> vec2u {
    let lane = r % p.batch;
    let s = lane_base(lane);
    var pos = state[s + 5u];
    var start = state[s + 6u];
    var id = state[s + 7u];
    var valid = state[s + 8u] == 0u;
    if (p.flags & PREFILL) != 0u {
        pos = offset + r / p.batch;
        valid = pos < state[s];
        if valid {
            id = state[ids_offset(lane) + pos];
            start = state[random_offset(lane) + 2u * pos];
        }
    } else if valid {
        if writer { state[ids_offset(lane) + pos] = id; }
        if id == 0u { start = pos; }
    }
    if !valid { pos = 0u; start = 0u; id = 0u; }
    if writer {
        let b = r * STRIDE;
        x[b + POS] = f32(pos);
        x[b + START] = f32(start);
        x[b + ID] = f32(id);
        x[b + VALID] = select(0.0, 1.0, valid);
    }
    return vec2u(id, pos);
}

// The draft needs the first row before proposal selection. All other
// plans can initialize row metadata while loading the two embedding tables.
@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) g: vec3u) {
    if g.x < p.b { _ = row_info(g.x, p.a, true); }
}

// Exact 32x32 -> 64 using 16-bit limbs. Fold at bit 31 since 2^31 = 1
// modulo the Engram prime. This path also runs on devices without int64.
fn mul_prime(a: u32, b: u32) -> u32 {
    let m = 2147483647u;
    let al = a & 65535u;
    let bl = b & 65535u;
    let ah = a >> 16u;
    let bh = b >> 16u;
    let z = al * bl;
    let u = ah * bl + (z >> 16u);
    let v = al * bh + (u & 65535u);
    let hi = ah * bh + (u >> 16u) + (v >> 16u);
    let lo = (v << 16u) | (z & 65535u);
    let top = (hi << 1u) | (lo >> 31u);
    return ((lo & m) + (top & m) + (top >> 31u)) % m;
}
fn hash_step(a: u32, b: u32, j: u32) -> u32 {
    return (mul_prime(a, 1000003u) + b + 9176u * j) % 2147483647u;
}
fn bucket(a: u32, n: u32) -> u32 {
    let v = mul_prime(a ^ (a >> 16u), 2246822519u);
    return (v ^ (v >> 13u)) % n;
}
@compute @workgroup_size(128)
fn embed(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
    let b = g.x * STRIDE;
    var info: vec2u;
    if (p.flags & (SPEC | PREFILL)) == SPEC {
        info = vec2u(u32(x[b + ID]), u32(x[b + POS]));
    } else {
        info = row_info(g.x, p.g, t == 0u);
    }
    let id = info.x;
    let pos = info.y;
    for (var j = t; j < D; j += 128u) {
        x[b + H + j] = weight(p.a, p.b, D, id, j);
    }
    if !STATIC_MEM { return; }
    let at = ids_offset(g.x % p.batch) + pos;
    var prev = 32768u;
    var prev2 = 32768u;
    if id != 0u && pos > 0u {
        prev = state[at - 1u];
        if prev != 0u && pos > 1u { prev2 = state[at - 2u]; }
    }
    let bi = bucket(hash_step(prev ^ 7639u, id, 1u), BI);
    let tri = bucket(hash_step(hash_step(prev2 ^ 9157u, prev, 1u), id, 2u), TRI);
    for (var j = t; j < MEMORY; j += 128u) {
        x[b + MEM + j] = weight(p.c, p.d, MEMORY, bi, j);
        x[b + MEM + MEMORY + j] = weight(p.e, p.f, MEMORY, tri, j);
    }
}
