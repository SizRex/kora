fn echo_scale(lane: u32, length: u32, pos: u32, limit: u32, fence: u32) -> f32 {
    if limit == 0u || (fence & 8u) != 0u || pos + 1u < length + limit { return 1.0; }
    let ids = ids_offset(lane);
    var start = 0u;
    for (var j = 0u; j < length; j++) {
        let id = state[ids + j];
        if id == 3u { start = j + 1u; }
        if id == 5u && start != 0u {
            for (var k = start; k + limit <= j; k++) {
                var same = true;
                for (var i = 0u; i < limit; i++) {
                    if state[ids + k + i] != state[ids + pos + 1u - limit + i] {
                        same = false;
                        break;
                    }
                }
                if same { return 0.15; }
            }
            start = 0u;
        }
    }
    return 1.0;
}

// A verifier row observes the first token of its own lane, without
// touching the committed fence until the proposal decision is known.
fn advance_fence(table: u32, id: u32, fence: u32) -> u32 {
    let v = (w[table + id] >> ((fence & 7u) * 4u)) & 15u;
    return (fence & 8u) ^ v;
}
