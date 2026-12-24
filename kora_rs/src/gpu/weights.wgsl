@group(0) @binding(0) var<storage, read> w: array<u32>;
fn scalar(i: u32) -> f32 { return bitcast<f32>(w[i]); }

// Sparse embedding, memory lookup and ragged gate rows. The hot projections
// use vector loads in gemv.wgsl. All offsets are measured in 32-bit words.
fn weight(data: u32, scales: u32, cols: u32, row: u32, j: u32) -> f32 {
    let i = row * cols + j;
    if FORMAT == 0u { return scalar(data + i); }
    if FORMAT == 1u {
        let pair = w[data + i / 2u];
        return bitcast<f32>((pair << (16u - (i & 1u) * 16u)) & 0xffff0000u);
    }
    if FORMAT == 2u {
        let packed = w[data + i / 4u];
        let code = bitcast<i32>(packed << (24u - (i & 3u) * 8u)) >> 24u;
        return f32(code) * scalar(scales + row);
    }
    let block = row * ((cols + 31u) / 32u) + j / 32u;
    let scale = unpack2x16float(w[scales + block / 2u])[block & 1u];
    let packed = w[data + 4u * block + (j % 16u) / 4u];
    let shift = (j & 3u) * 8u + ((j >> 2u) & 4u);
    return f32(i32((packed >> shift) & 15u) - 8) * scale;
}
