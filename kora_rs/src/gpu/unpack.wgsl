struct Pair { lo: vec4f, hi: vec4f }
fn unpack_bf(a: u32, b: u32) -> vec4f {
    return bitcast<vec4f>(vec4u(a << 16u, a & 0xffff0000u, b << 16u, b & 0xffff0000u));
}
fn unpack_i8(a: u32) -> vec4f {
    return vec4f(bitcast<vec4i>(vec4u(a) << vec4u(24,16,8,0)) >> vec4u(24));
}
fn unpack_i4(a: u32) -> vec4f {
    return vec4f(vec4i((vec4u(a) >> vec4u(0,8,16,24)) & vec4u(15)) - vec4i(8));
}

