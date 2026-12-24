fn rank_all(t: u32) {
    // Stable ranks on each axis, then the canonical 4x4 Cartesian product.
    // Bias selects the addresses, but the read uses the unbiased scores.
    for (var i = t; i < SIDE; i += 128u) {
        let a = biased[i];
        let z = biased[SIDE + i];
        var ra = 0u;
        var rz = 0u;
        for (var j = 0u; j < SIDE; j++) {
            let l = biased[j];
            let h = biased[SIDE + j];
            ra += u32(l > a || (l == a && j < i));
            rz += u32(h > z || (h == z && j < i));
        }
        if ra < 4u { marginal[ra] = i; }
        if rz < 4u { marginal[rz + 4u] = i; }
    }
}

// The absolute scale is restored after blending unit-RMS depth anchors.
var<workgroup> coeff: array<f32, 65>;
@compute @workgroup_size(128)
fn route(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let b = g.x * STRIDE;
    let scale = sqrt(squares(t, b + H, D) / f32(D) + 1e-5);
    let count = p.a;
    if p.b != 0u {
        let checkpoint = b + ANCHOR + (count - 1u) * D;
        for (var j = t; j < D; j += 128u) {
            x[checkpoint + j] = x[b + H + j] / scale;
        }
        storageBarrier();
    }
    if p.c == 0u { return; }
    var peak = scalar(p.d) + log(f32(count));
    if t == 0u { coeff[0] = peak; }
    for (var i = 0u; i < count; i++) {
        var a = 0.0;
        for (var j = t; j < D; j += 128u) {
            a = fma(x[b + ANCHOR + i * D + j], scalar(p.c + j), a);
        }
        let score = reduce(t, a, false);
        if t == 0u { coeff[1u + i] = score; }
        peak = max(peak, score);
    }
    workgroupBarrier();
    if t == 0u {
        var sum = 0.0;
        for (var i = 0u; i <= count; i++) {
            coeff[i] = exp(coeff[i] - peak);
            sum += coeff[i];
        }
        for (var i = 0u; i <= count; i++) { coeff[i] /= sum; }
    }
    workgroupBarrier();
    for (var j = t; j < D; j += 128u) {
        var old = 0.0;
        for (var i = 0u; i < count; i++) {
            old = fma(x[b + ANCHOR + i * D + j], coeff[i + 1u], old);
        }
        x[b + H + j] = x[b + H + j] * coeff[0] + old * scale;
    }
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
fn engram(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let b = g.x * STRIDE;
    let id = u32(x[b + ID]);
    let pos = u32(x[b + POS]);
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
        x[b + MEM + j] = weight(p.a, p.b, MEMORY, bi, j);
        x[b + MEM + MEMORY + j] = weight(p.c, p.d, MEMORY, tri, j);
    }
}

// The same gated residual is used by Static Engram and the semantic reader.
@compute @workgroup_size(128)
fn inject(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let b = g.x * STRIDE;
    let cols = D + p.c;
    var dot_sum = 0.0;
    for (var j = t; j < cols; j += 128u) {
        let idx = select(p.a + j, p.b + j - D, j >= D);
        dot_sum = fma(x[b + idx], weight(p.d, p.e, cols, 0u, j), dot_sum);
    }
    let gate = sigmoid(reduce(t, dot_sum, false) + scalar(p.f));
    for (var j = t; j < D; j += 128u) {
        x[b + H + j] = fma(gate, x[b + DELTA + j], x[b + H + j]);
    }
}

var<workgroup> raw_score: array<f32, 2u * SIDE>;
var<workgroup> biased: array<f32, 2u * SIDE>;
var<workgroup> marginal: array<u32, 8>;
var<workgroup> joint: array<f32, 16>;
var<workgroup> address: array<u32, 4>;
var<workgroup> prob: array<f32, 4>;

@compute @workgroup_size(128)
fn semantic(invocation: Invocation) {
    init_wave(invocation);
    let g = invocation.g;
    let t = invocation.t;
    let head = g.x;
    let b = g.y * STRIDE;
    let query = b + SEM_Q + head * 2u * KEY;
    let tau = scalar(p.e + head);
    let n1 = max(sqrt(squares(t, query, KEY)), 1e-8);
    let n2 = max(sqrt(squares(t, query + KEY, KEY)), 1e-8);
    for (var i = t; i < SIDE; i += 128u) {
        let off = head * SIDE + i;
        var a = 0.0;
        var z = 0.0;
        for (var j = 0u; j < KEY; j++) {
            let at = off * KEY + j;
            a = fma(x[query + j] / n1, scalar(p.a + at), a);
            z = fma(x[query + KEY + j] / n2, scalar(p.b + at), z);
        }
        raw_score[i] = a * tau;
        raw_score[SIDE + i] = z * tau;
        biased[i] = a * tau + scalar(p.c + off);
        biased[SIDE + i] = z * tau + scalar(p.d + off);
    }
    workgroupBarrier();
    top4(t);
    workgroupBarrier();
    if t < 16u {
        joint[t] = biased[marginal[t / 4u]] + biased[SIDE + marginal[4u + t % 4u]];
    }
    workgroupBarrier();
    if t < 16u {
        var rank = 0u;
        for (var j = 0u; j < 16u; j++) {
            rank += u32(joint[j] > joint[t] || (joint[j] == joint[t] && j < t));
        }
        if rank < 4u {
            let i = marginal[t / 4u];
            let j = marginal[4u + t % 4u];
            address[rank] = i * SIDE + j;
            prob[rank] = raw_score[i] + raw_score[SIDE + j];
            if (p.flags & TRACE) != 0u {
                x[b + SLOTS + p.h + head * 4u + rank] = f32(i * SIDE + j);
            }
        }
    }
    workgroupBarrier();
    if t == 0u {
        let peak = max(max(prob[0], prob[1]), max(prob[2], prob[3]));
        var total = 0.0;
        for (var i = 0u; i < 4u; i++) {
            prob[i] = exp(prob[i] - peak);
            total += prob[i];
        }
        for (var i = 0u; i < 4u; i++) { prob[i] /= total; }
    }
    workgroupBarrier();
    for (var j = t; j < VALUE; j += 128u) {
        var out = 0.0;
        for (var k = 0u; k < 4u; k++) {
            let row = head * SIDE * SIDE + address[k];
            out = fma(weight(p.f, p.g, VALUE, row, j), prob[k], out);
        }
        x[b + READ + head * VALUE + j] = out;
    }
}
