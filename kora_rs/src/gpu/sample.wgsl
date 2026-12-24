// Pair-of-u32 arithmetic keeps 46-bit masses and all prefix sums exact
// without device-specific 64-bit shader extensions. x is low, y is high.
fn add64(a: vec2u, b: vec2u) -> vec2u {
    let c = a.x + b.x;
    return vec2u(c, a.y + b.y + u32(c < a.x));
}
fn sub64(a: vec2u, b: vec2u) -> vec2u {
    return vec2u(a.x - b.x, a.y - b.y - u32(a.x < b.x));
}
fn less64(a: vec2u, b: vec2u) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}
fn shr1(a: vec2u) -> vec2u {
    return vec2u((a.x >> 1u) | (a.y << 31u), a.y >> 1u);
}
fn mass(wt: f32) -> vec2u {
    let hi = u32(wt * 16384.0);
    return vec2u(u32((wt * 16384.0 - f32(hi)) * 4294967296.0), hi);
}
// floor(total * numerator / 2^bits), with optional rounding up. All
// intermediate sums fit in 62 bits for the maximum KORA1 vocabulary.
fn fraction(total: vec2u, numerator: vec2u, bits: u32, round_up: bool) -> vec2u {
    var value = vec2u(0);
    var n = numerator;
    var residue = 0u;
    for (var i = 0u; i < bits; i++) {
        if (n.x & 1u) != 0u { value = add64(value, total); }
        residue |= value.x & 1u;
        value = shr1(value);
        n = shr1(n);
    }
    return add64(value, vec2u(select(0u, residue, round_up), 0u));
}

var<workgroup> bins_lo: array<atomic<u32>, 256>;
var<workgroup> bins_hi: array<atomic<u32>, 256>;
var<workgroup> mass_parts: array<vec2u, 128>;
var<workgroup> need: vec2u;
var<workgroup> cutoff: u32;
var<workgroup> last_tie: u32;
var<workgroup> owner: u32;
var<workgroup> sampled: u32;

fn find_interval(t: u32) {
    workgroupBarrier();
    if t == 0u {
        owner = 0u;
        for (var k = 0u; k < 128u; k++) {
            if less64(need, mass_parts[k]) {
                owner = k;
                break;
            }
            need = sub64(need, mass_parts[k]);
        }
    }
    workgroupBarrier();
}

fn draw(t: u32, begin: u32, lane: u32, pos: u32) -> u32 {
    let s = lane_base(lane);
    let rng = random_offset(lane) + 2u * pos;
    // The top eleven bits of a 53-bit numerator are unused. A reference
    // decision occupies this position only on replay of an ambiguous draw.
    if uniform_flag(t, (state[rng + 1u] & 0x80000000u) != 0u) {
        return state[rng];
    }
    let temperature = bitcast<f32>(state[s + 2u]);
    let top_p = bitcast<f32>(state[s + 3u]);
    var peak = LOW;
    for (var j = t; j < V; j += 128u) { peak = max(peak, x[begin + j]); }
    peak = reduce(t, peak, true);
    var local = vec2u(0);
    for (var j = t; j < V; j += 128u) {
        let v = x[begin + j];
        var wt = 1.0;
        if v != peak {
            if POINTER {
                wt = v / peak;
                if temperature != 1.0 { wt = pow(wt, 1.0 / temperature); }
            } else {
                wt = exp((v - peak) / temperature);
            }
        }
        x[begin + j] = wt;
        local = add64(local, mass(wt));
    }
    mass_parts[t] = local;
    storageBarrier();
    workgroupBarrier();
    if t == 0u {
        var total = vec2u(0);
        for (var i = 0u; i < 128u; i++) { total = add64(total, mass_parts[i]); }
        let bits = bitcast<u32>(top_p);
        let mantissa = (bits & 0x7fffffu) | 0x800000u;
        need = fraction(total, vec2u(mantissa, 0u), 150u - (bits >> 23u), true);
        cutoff = 0u;
        last_tie = V;
    }
    workgroupBarrier();
    let lo = t * V / 128u;
    let hi = (t + 1u) * V / 128u;
    if uniform_flag(t, top_p < 1.0) {
        // Weighted radix select, followed by stable ID order for a tie at
        // the crossing probability. Every bin update carries into its high limb.
        var mask = 0u;
        for (var radix = 0u; radix < 4u; radix++) {
            let shift = 24u - radix * 8u;
            for (var j = t; j < 256u; j += 128u) {
                atomicStore(&bins_lo[j], 0u);
                atomicStore(&bins_hi[j], 0u);
            }
            workgroupBarrier();
            for (var j = t; j < V; j += 128u) {
                let v = x[begin + j];
                let key = bitcast<u32>(v);
                if (key & mask) == cutoff {
                    let k = (key >> shift) & 255u;
                    let m = mass(v);
                    let old = atomicAdd(&bins_lo[k], m.x);
                    atomicAdd(&bins_hi[k], m.y + u32(old + m.x < old));
                }
            }
            workgroupBarrier();
            if t == 0u {
                for (var i = 256u; i > 0u; i--) {
                    let k = i - 1u;
                    let m = vec2u(atomicLoad(&bins_lo[k]), atomicLoad(&bins_hi[k]));
                    if !less64(m, need) {
                        cutoff |= k << shift;
                        break;
                    }
                    need = sub64(need, m);
                }
            }
            mask |= 255u << shift;
            workgroupBarrier();
        }
        local = vec2u(0);
        for (var j = lo; j < hi; j++) {
            let v = x[begin + j];
            if bitcast<u32>(v) == cutoff { local = add64(local, mass(v)); }
        }
        mass_parts[t] = local;
        if t == 0u { need = sub64(need, vec2u(1,0)); }
        find_interval(t);
        if t == owner {
            for (var j = lo; j < hi; j++) {
                let v = x[begin + j];
                if bitcast<u32>(v) != cutoff { continue; }
                let m = mass(v);
                if less64(need, m) {
                    last_tie = j;
                    break;
                }
                need = sub64(need, m);
            }
        }
        workgroupBarrier();
    }
    local = vec2u(0);
    for (var j = lo; j < hi; j++) {
        let v = x[begin + j];
        let key = bitcast<u32>(v);
        if key > cutoff || (key == cutoff && j <= last_tie) { local = add64(local, mass(v)); }
    }
    mass_parts[t] = local;
    workgroupBarrier();
    if t == 0u {
        var total = vec2u(0);
        for (var k = 0u; k < 128u; k++) { total = add64(total, mass_parts[k]); }
        need = fraction(total, vec2u(state[rng], state[rng + 1u]), 53u, false);
        sampled = 0u;
    }
    find_interval(t);
    if t == owner {
        for (var j = lo; j < hi; j++) {
            let v = x[begin + j];
            let key = bitcast<u32>(v);
            if key < cutoff || (key == cutoff && j > last_tie) { continue; }
            let m = mass(v);
            if less64(need, m) {
                // Each mass is relative to the peak and scaled by 2^46.
                // Within 32 FP32 epsilons of an endpoint (2^28 mass
                // units), a tiny change in earlier logits can change the ID.
                let margin = vec2u(1u << 28u, 0u);
                let near = less64(need, margin) || less64(sub64(m, need), margin);
                sampled = j | select(0u, CHECK_DRAW, near);
                break;
            }
            need = sub64(need, m);
        }
    }
    return workgroupUniformLoad(&sampled);
}
