use super::layout::Layout;
use anyhow::{Context, Result};
use std::collections::HashMap;
use wgpu::{ComputePipeline, Device, PipelineLayout};

const COMMON: &str = include_str!("common.wgsl");
const WEIGHTS: &str = include_str!("weights.wgsl");
const REDUCE: &str = include_str!("reduce.wgsl");
const GEMV: &str = include_str!("gemv.wgsl");

const SUBGROUP: &str = r#"
fn wave_sum(t: u32, v: f32) -> f32 { return subgroupAdd(v); }
"#;
const SHARED: &str = r#"
var<workgroup> sums: array<f32, 32>;
fn wave_sum(t: u32, v: f32) -> f32 {
    sums[t] = v;
    workgroupBarrier();
    for (var n = 16u; n > 0u; n >>= 1u) {
        if t < n { sums[t] += sums[t + n]; }
        workgroupBarrier();
    }
    return workgroupUniformLoad(&sums[0]);
}
"#;
const LOADERS: [&str; 4] = [
    r#"
@group(0) @binding(0) var<storage, read> w: array<vec4u>;
fn unpack8(i: u32, row: u32) -> Pair {
    let off = p.a / 4u + 2u * i;
    return Pair(bitcast<vec4f>(w[off]), bitcast<vec4f>(w[off + 1u]));
}"#,
    r#"
@group(0) @binding(0) var<storage, read> w: array<vec4u>;
fn unpack8(i: u32, row: u32) -> Pair {
    let v = w[p.a / 4u + i];
    return Pair(unpack_bf(v.x, v.y), unpack_bf(v.z, v.w));
}"#,
    r#"
@group(0) @binding(0) var<storage, read> w: array<vec2u>;
fn unpack8(i: u32, row: u32) -> Pair {
    let v = w[p.a / 2u + i];
    let s = bitcast<f32>(w[p.b / 2u + row / 2u][row & 1u]);
    return Pair(unpack_i8(v.x) * s, unpack_i8(v.y) * s);
}"#,
    r#"
@group(0) @binding(0) var<storage, read> w: array<u32>;
fn unpack8(i: u32, row: u32) -> Pair {
    let v = w[p.a + i];
    let s = unpack2x16float(w[p.b + i / 8u])[(i >> 2u) & 1u];
    return Pair(unpack_i4(v) * s, unpack_i4(v >> 4u) * s);
}"#,
];

const Q8_DENSE: &str = r#"
@group(0) @binding(0) var<storage, read> w: array<vec2u>;
fn row_gain(row: u32) -> f32 { return bitcast<f32>(w[p.b / 2u + row / 2u][row & 1u]); }
fn unpack8(i: u32, row: u32) -> Pair {
    let v = w[p.a / 2u + i];
    return Pair(vec4f(unpack4xI8(v.x)), vec4f(unpack4xI8(v.y)));
}
"#;

const HEAD_WAVE: &str = r#"
// Keep the same pairwise tree as the shared implementation for seeded draws.
fn head_sum(t: u32, value: f32) -> f32 {
    var v = value;
    v += subgroupShuffleXor(v, 16u);
    v += subgroupShuffleXor(v, 8u);
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}
"#;

pub const SEGMENT: u32 = 128;
pub const ROUTED: [[&str; 2]; 4] = [
    ["mv_route_1", "mv_route_1p"],
    ["mv_route_2", "mv_route_2p"],
    ["mv_route_3", "mv_route_3p"],
    ["mv_route_4", "mv_route_4p"],
];

pub struct Kernels {
    pub pipelines: HashMap<&'static str, ComputePipeline>,
    pub tuned: bool,
    pub fuse_norm: bool,
    pub waves: u32,
    pub panel_rows: u32,
    pub panel_wide: bool,
}

impl Kernels {
    pub fn new(
        device: &Device,
        pipeline: &PipelineLayout,
        layout: &Layout,
        mode: &str,
        subgroup: bool,
        tuned: bool,
    ) -> Result<Self> {
        let format = match mode {
            "fp32" => 0,
            "bf16" => 1,
            "q8" => 2,
            "q4_0" => 3,
            _ => unreachable!(),
        };
        let params = format!(
            "{}\nconst FORMAT: u32 = {format}u;\n{}",
            layout.shader,
            include_str!("params.wgsl")
        );
        let head_major = tuned;
        let base = format!("{params}\nconst HEAD_MAJOR = {head_major};\n{COMMON}");
        let mut kernels = HashMap::new();
        let mut compile =
            |source: String, names: &[&'static str], entry: Option<&str>| -> Result<()> {
                device.push_error_scope(wgpu::ErrorFilter::Validation);
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(names[0]),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
                if let Some(error) = pollster::block_on(device.pop_error_scope()) {
                    return Err(anyhow::Error::new(error).context("compile WGSL"));
                }
                for &name in names {
                    device.push_error_scope(wgpu::ErrorFilter::Internal);
                    device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let kernel = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(name),
                        layout: Some(pipeline),
                        module: &shader,
                        entry_point: Some(entry.unwrap_or(name)),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            // Each kernel initializes all of its own shared state.
                            zero_initialize_workgroup_memory: false,
                            ..Default::default()
                        },
                        cache: None,
                    });
                    let validation = pollster::block_on(device.pop_error_scope());
                    let internal = pollster::block_on(device.pop_error_scope());
                    if let Some(error) = validation.or(internal) {
                        return Err(anyhow::Error::new(error))
                            .with_context(|| format!("create pipeline {name}"));
                    }
                    kernels.insert(name, kernel);
                }
                Ok(())
            };
        let loader = format!("{}\n{}", include_str!("unpack.wgsl"), LOADERS[format]);
        let waves = if mode == "q4_0" { 8 } else { 4 };
        let panel_rows = if mode == "q4_0" { 32 } else { 16 };
        // At Q8 the older register tile wins on the large FFN and LM grids.
        let panel_wide = mode != "q8";
        let fuse_norm = tuned && matches!(mode, "bf16" | "q8");
        if tuned {
            let quantized = matches!(mode, "q8" | "q4_0");
            let ordered_loader = if format == 2 {
                format!("{}\n{Q8_DENSE}", include_str!("unpack.wgsl"))
            } else {
                format!("{loader}\nfn row_gain(row:u32)->f32{{return 1.0;}}")
            };
            for (name, rows) in [("mv_ordered", 1), ("mv_ordered2", 2), ("mv_ordered4", 4)] {
                let src = include_str!("ordered.wgsl");
                compile(
                    format!("{params}\nconst ROWS = {rows}u;\n{ordered_loader}\n{src}"),
                    &[name],
                    Some("ordered"),
                )?;
            }
            let io = include_str!("tile_io.wgsl");
            if layout.full_shape {
                let panel = include_str!("panel.wgsl");
                for (name, gated) in [("mm_panel", false), ("mm_panel_up", true)] {
                    if gated && !panel_wide {
                        continue;
                    }
                    compile(
                        format!(
                            "{params}\nconst TM = {panel_rows}u; const GATED = {gated};\n{loader}\n{io}\n{panel}"
                        ),
                        &[name],
                        Some("panel"),
                    )?;
                }
            }
            for (name, inner, gate, wide) in [
                ("mm_d", "D", false, false),
                ("mm_up", "D", true, true),
                ("mm_ff", "FF", false, false),
                ("mm_head", "D", false, true),
            ] {
                let tile = if wide && quantized {
                    include_str!("quad.wgsl")
                } else {
                    include_str!("lds.wgsl")
                };
                compile(
                    format!(
                        "{params}\nconst INNER = {inner}; const GATED = {gate};\n{loader}\n{io}\n{tile}"
                    ),
                    &[name],
                    Some("tile"),
                )?;
            }
            for (name, rows) in [("mv_split", 1), ("mv_split2", 2)] {
                let split = include_str!("split.wgsl");
                compile(
                    format!(
                        "{params}\nconst ROWS: u32 = {rows}u; const WG: u32 = 128u;\n{loader}\n{split}"
                    ),
                    &[name],
                    Some("split_k"),
                )?;
            }
            let project = include_str!("project.wgsl");
            let route_src = include_str!("route_pre.wgsl");
            let gains = match format {
                2 => "fn gain(i:u32)->vec4f {return bitcast<vec4f>(vec4u(w[2u*i],w[2u*i+1u]));}",
                3 => {
                    "fn gain(i:u32)->vec4f {return bitcast<vec4f>(vec4u(w[4u*i],w[4u*i+1u],w[4u*i+2u],w[4u*i+3u]));}"
                }
                _ => "fn gain(i:u32)->vec4f {return bitcast<vec4f>(w[i]);}",
            };
            if layout.full_shape {
                let source = include_str!("rms_project.wgsl");
                let mut projection = |names: [&'static str; 2],
                                      inner: u32,
                                      gate: bool,
                                      inject: bool,
                                      anchors: usize|
                 -> Result<()> {
                    for (n, name) in names.into_iter().enumerate() {
                        let rows = n + 1;
                        let variant = format!(
                            "const ROWS = {rows}u; const WAVES = {waves}u; const INNER = {inner}u;
                             const GATED = {gate}; const INJECT = {inject}; const ANCHORS = {anchors}u;"
                        );
                        compile(
                            format!(
                                "{params}\n{variant}\n{loader}\n{gains}\n{HEAD_WAVE}\n{route_src}\n{source}"
                            ),
                            &[name],
                            Some("rms_project"),
                        )?;
                    }
                    Ok(())
                };
                projection(["mv_rms_up", "mv_rms_up2"], 768, true, false, 0)?;
                projection(["mv_rms_d", "mv_rms_d2"], 768, false, false, 0)?;
                projection(["mv_rms_read", "mv_rms_read2"], 512, false, false, 0)?;
                projection(["mv_inject", "mv_inject2"], 768, false, true, 0)?;
                for (i, names) in ROUTED.into_iter().enumerate() {
                    projection(names, 768, false, false, i + 1)?;
                }
            }
            for (name, rows, fused) in [
                ("mv_d", 1, false),
                ("mv_d2", 2, false),
                ("mv_gate", 1, true),
                ("mv_gate2", 2, true),
            ] {
                let rms = fuse_norm && rows == 1 && fused;
                compile(
                    format!(
                        "{params}\nconst ROWS: u32 = {rows}u; const INNER = D; const FUSED = {fused}; const RMS = {rms};\n{loader}\n{gains}\n{project}"
                    ),
                    &[name],
                    Some("project"),
                )?;
            }
        }
        let reduction = if subgroup { SUBGROUP } else { SHARED };
        let mat = format!("{loader}\n{reduction}\n{GEMV}");
        if subgroup {
            compile(
                format!(
                    "{params}\nconst ANCHORS = 0u;\n{}",
                    include_str!("norm.wgsl")
                ),
                &["norm_wave", "route_wave"],
                None,
            )?;
            if tuned {
                for (i, key) in ["route_1", "route_2", "route_3", "route_4"]
                    .into_iter()
                    .enumerate()
                {
                    let source = include_str!("norm.wgsl");
                    compile(
                        format!("{params}\nconst ANCHORS = {}u;\n{source}", i + 1),
                        &[key],
                        Some("route_wave"),
                    )?;
                }
            }
            let mm = include_str!("gemm.wgsl");
            for (name, rows) in [("mm4", 4), ("mm8", 8)] {
                compile(
                    format!("{params}\nconst ROWS: u32 = {rows}u;\n{loader}\n{mm}"),
                    &[name],
                    Some("gemm"),
                )?;
            }
        }
        for (name, rows) in [("mv", 1), ("mv2", 2), ("mv4", 4), ("mv8", 8)] {
            compile(
                format!("{base}\nconst ROWS: u32 = {rows}u;\n{mat}"),
                &[name],
                Some("gemv"),
            )?;
        }
        let reduction = if subgroup {
            include_str!("subgroup.wgsl")
        } else {
            include_str!("shared.wgsl")
        };
        let base = format!("{base}\n{WEIGHTS}\n{reduction}\n{REDUCE}\n");
        if subgroup {
            let rotary = include_str!("rotary.wgsl");
            if tuned && layout.full_shape {
                let gqa = include_str!("attention_gqa.wgsl");
                compile(
                    format!("{base}\n{HEAD_WAVE}\n{rotary}\n{gqa}"),
                    &["attention_gqa"],
                    None,
                )?;
            }
            for (name, fold, part) in [
                ("attention64", false, false),
                ("attention_rotary", true, false),
                ("attention_split", false, true),
            ] {
                if (fold || part) && !tuned {
                    continue;
                }
                let att = include_str!("attention64.wgsl");
                let src = format!(
                    "{base}\nconst FOLD = {fold}; const PARTIAL = {part}; const SEGMENT = {SEGMENT}u;\n{HEAD_WAVE}\n{rotary}\n{att}"
                );
                if part {
                    compile(src.clone(), &["attention_merge"], None)?;
                }
                compile(src, &[name], Some("attention64"))?;
            }
        }
        compile(
            base.clone() + include_str!("input.wgsl"),
            &["prepare", "embed"],
            None,
        )?;
        let head = if tuned {
            HEAD_WAVE
        } else {
            include_str!("head_shared.wgsl")
        };
        let ranks = if tuned {
            include_str!("rank.wgsl")
        } else {
            "\nfn top4(t: u32) { rank_all(t); }\n"
        };
        compile(
            base.clone() + head + include_str!("block.wgsl"),
            &[
                "norm",
                "swiglu",
                "rotate",
                "attention",
                "draft_input",
                "proposal",
            ],
            None,
        )?;
        compile(
            base.clone() + include_str!("memory.wgsl") + ranks,
            &["route", "inject", "semantic"],
            None,
        )?;
        let base = base + include_str!("echo.wgsl");
        let greedy = base.clone()
            + include_str!("pointer.wgsl")
            + include_str!("commit.wgsl")
            + include_str!("greedy.wgsl");
        compile(
            format!("{greedy}\nconst BUCKETS = 0u;"),
            &[
                "copy_store",
                "copy_raw",
                "copy_gate",
                "lm_part",
                "greedy",
                "commit",
            ],
            None,
        )?;
        // The 2K path uses 24 KiB for ordered candidate lists, plus
        // subgroup exchange slots. Keep the general chooser on smaller LDS.
        if tuned && device.limits().max_compute_workgroup_storage_size >= 25 * 1024 {
            compile(
                format!("{greedy}\nconst BUCKETS = 32u;"),
                &["greedy_long"],
                Some("greedy"),
            )?;
        }
        compile(
            base + include_str!("sample.wgsl") + include_str!("decode.wgsl"),
            &["confidence", "choose"],
            None,
        )?;
        Ok(Self {
            pipelines: kernels,
            tuned,
            fuse_norm,
            waves,
            panel_rows,
            panel_wide,
        })
    }
}
