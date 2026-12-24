@compute @workgroup_size(128)
fn commit(invocation: Invocation) {
    init_wave(invocation);
    commit_row(invocation);
}

fn commit_row(invocation: Invocation) {
    let g = invocation.g;
    let t = invocation.t;
    let lane = g.x;
    let s = lane_base(lane);
    let prefill = (p.flags & PREFILL) != 0u;
    let first = lane * STRIDE;
    if x[first + VALID] == 0.0 {
        if t == 0u && !prefill { state[p.q + lane] = 0xffffffffu; }
        return;
    }
    var b = first;
    var result = u32(x[b + ID]);
    if prefill {
        let count = min(p.steps, state[s] - u32(x[b + POS]));
        b += (count - 1u) * p.batch * STRIDE;
    } else if (p.flags & SPEC) != 0u && p.steps == 2u {
        let trial = first + p.batch * STRIDE;
        if x[trial + VALID] != 0.0 && x[first + NEXT_ID] == x[trial + ID] {
            b = trial;
            // Each token fits in 15 bits. A zero high half means one ID.
            result |= (u32(x[b + ID]) + 1u) << 16u;
        }
    }
    let pos = u32(x[b + POS]);
    if (p.flags & (SPEC | TRACE)) != 0u {
        for (var j = t; j < D; j += 128u) { history[tail(lane) + j] = x[b + HIDDEN + j]; }
    }
    if WITNESS && POINTER {
        for (var j = t; j <= pos; j += 128u) { history[tail(lane) + D + j] = x[b + RAW + j]; }
    }
    if t == 0u {
        if (p.flags & SAMPLE) != 0u {
            // The first ID came from the previous committed distribution.
            // Only an accepted second ID can consume this row's first draw.
            if !prefill && (state[s + 14u] != 0u || (b != first && x[first + NEAR_CDF] != 0.0)) {
                result |= CHECK_DRAW;
            }
            if pos + 1u >= state[s] { state[s + 14u] = u32(x[b + NEAR_CDF]); }
        }
        state[s + 5u] = pos + 1u;
        state[s + 6u] = u32(x[b + START]);
        if pos + 1u >= state[s] { state[s + 7u] = u32(x[b + NEXT_ID]); }
        if !prefill {
            state[p.q + lane] = result;
            state[s + 8u] = u32(pos + 1u >= state[s] + state[s + 1u] || stop(lane, u32(x[b + ID])));
            state[s + 9u] = u32(x[b + FENCE]);
        }
        if (p.flags & BAYES) != 0u {
            for (var j = 0u; j < 4u; j++) { state[s + 10u + j] = bitcast<u32>(x[b + EVIDENCE + j]); }
        }
    }
}
