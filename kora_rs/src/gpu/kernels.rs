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

pub struct Kernels(pub HashMap<&'static str, ComputePipeline>);

impl Kernels {
    pub fn new(
        device: &Device,
        pipeline: &PipelineLayout,
        layout: &Layout,
        mode: &str,
        subgroup: bool,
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
        let base = format!("{params}\n{COMMON}");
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
        let reduction = if subgroup { SUBGROUP } else { SHARED };
        let mat = format!("{loader}\n{reduction}\n{GEMV}");
        if subgroup {
            compile(
                format!("{params}\n{}", include_str!("norm.wgsl")),
                &["norm_wave", "route_wave"],
                None,
            )?;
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
            compile(
                base.clone() + include_str!("attention64.wgsl"),
                &["attention64"],
                None,
            )?;
        }
        compile(
            base.clone() + include_str!("block.wgsl"),
            &[
                "prepare",
                "embed",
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
            base.clone() + include_str!("memory.wgsl"),
            &["route", "engram", "inject", "semantic"],
            None,
        )?;
        compile(
            base.clone() + include_str!("pointer.wgsl"),
            &["copy_store", "copy_raw", "copy_gate"],
            None,
        )?;
        compile(
            base.clone() + include_str!("greedy.wgsl"),
            &["lm_part", "greedy"],
            None,
        )?;
        compile(
            base + include_str!("sample.wgsl") + include_str!("decode.wgsl"),
            &["confidence", "choose", "commit"],
            None,
        )?;
        Ok(Self(kernels))
    }
}
