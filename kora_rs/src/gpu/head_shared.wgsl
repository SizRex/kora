// Keep a fixed summation tree for QK normalization. Vendor-specific
// subgroup addition can move a seeded draw across a CDF boundary.
var<workgroup> norm_part: array<f32, 32>;
fn head_sum(t: u32, v: f32) -> f32 {
    norm_part[t] = v;
    workgroupBarrier();
    for (var k = 16u; k > 0u; k >>= 1u) {
        if t < k { norm_part[t] += norm_part[t + k]; }
        workgroupBarrier();
    }
    return norm_part[0];
}
