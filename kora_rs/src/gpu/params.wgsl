// The first four words describe a tile. The remaining words are local
// to the kernel and supplied by plan.rs. No descriptor updates per GEMV.
struct Params {
    batch: u32, pitch: u32, steps: u32, flags: u32,
    a: u32, b: u32, c: u32, d: u32,
    e: u32, f: u32, g: u32, h: u32,
    i: u32, j: u32, k: u32, l: u32,
    m: u32, n: u32, o: u32, q: u32,
}
var<push_constant> p: Params;
const LOW = -3.40282346e38f;
