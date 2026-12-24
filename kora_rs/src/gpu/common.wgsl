@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<u32>;
@group(0) @binding(3) var<storage, read_write> history: array<f32>;

const POS = META;
const START = META + 1u;
const ID = META + 2u;
const VALID = META + 3u;
const NEXT_ID = META + 4u;
const FENCE = META + 5u;
const EVIDENCE = META + 6u;
const MIX_GATE = META + 10u;
const LIFT = META + 11u;
const LAMBDA = META + 12u;

// The first LANES words are the only range copied to the host. Lane headers
// contain prompt length, output limit, temperature, top-p, EchoGuard limit,
// cursor, document start, pending ID, finished flag, fence and four Bayes
// bins. The tail holds token IDs, a stop bitset and two RNG words per token.
// Prompt positions reuse their RNG slots for document starts.
fn lane_base(lane: u32) -> u32 { return LANES + lane * LANE; }
fn ids_offset(lane: u32) -> u32 { return lane_base(lane) + HEADER; }
fn stop_offset(lane: u32) -> u32 { return ids_offset(lane) + T; }
fn random_offset(lane: u32) -> u32 { return stop_offset(lane) + (V + 31u) / 32u; }
fn stop(lane: u32, id: u32) -> bool {
    return (state[stop_offset(lane) + id / 32u] & (1u << (id % 32u))) != 0u;
}
fn copy_base(lane: u32) -> u32 { return lane * (129u * p.pitch + D); }
fn tail(lane: u32) -> u32 { return copy_base(lane) + 128u * p.pitch; }
fn kv_base(lane: u32, pos: u32) -> u32 { return (lane * p.pitch + pos) * 2u * WIDTH; }
// Store adjacent positions of a head consecutively on the tuned path.
fn head_base(lane:u32, pos:u32, head:u32) -> u32 {
    if HEAD_MAJOR { return ((lane * KV_HEADS + head) * p.pitch * 2u + pos) * HEAD; }
    return kv_base(lane, pos) + head * HEAD;
}
const KV_STEP = select(WIDTH * 2u, HEAD, HEAD_MAJOR);
fn value_offset() -> u32 { return select(WIDTH, p.pitch * HEAD, HEAD_MAJOR); }
fn sigmoid(z: f32) -> f32 { return 1.0 / (1.0 + exp(-z)); }

fn load4(i: u32) -> vec4f {
    return vec4f(x[i], x[i + 1u], x[i + 2u], x[i + 3u]);
}
