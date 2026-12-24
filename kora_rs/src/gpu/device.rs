use super::kernels::Kernels;
use super::layout::{LANES, Layout, PUSH_SIZE, lane_words};
use super::plan::Plan;
use super::profile::Profile;
use super::weights::Weights;
use crate::format::Config;
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::cell::Cell;
use std::time::Instant;
use wgpu::{
    Backends, BindGroup, BindGroupLayout, Buffer, BufferUsages as Usage, Device, Features,
    ShaderStages,
};

pub struct Runtime {
    pub device: Device,
    pub queue: wgpu::Queue,
    pub kernels: Kernels,
    pub info: wgpu::AdapterInfo,
    pub subgroup: bool,
    subgroup_range: [u32; 2],
    subgroup_supported: bool,
    timestamps_supported: bool,
    profile: Option<Profile>,
    pub weights: Buffer,
    main: BindGroupLayout,
    cache: BindGroupLayout,
}

#[derive(Copy, Clone, Default, Serialize)]
struct Traffic {
    request_upload_bytes: usize,
    prefill_submissions: usize,
    decode_submissions: usize,
    decode_readback_bytes: usize,
}

pub struct Batch {
    pub batch: usize,
    pub pitch: usize,
    pub rows: usize,
    pub scratch: Buffer,
    pub state: Buffer,
    pub history: Buffer,
    pub kv: Vec<Buffer>,
    main: BindGroup,
    cache: Vec<BindGroup>,
    readback: Buffer,
    traffic: Cell<Traffic>,
}

fn bindings(device: &Device, name: &str, read: &[bool]) -> BindGroupLayout {
    let entries: Vec<_> = read
        .iter()
        .enumerate()
        .map(|(i, &read_only)| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(name),
        entries: &entries,
    })
}

fn bind(device: &Device, layout: &BindGroupLayout, buffers: &[&Buffer]) -> BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &entries,
    })
}

impl Runtime {
    pub fn new(mode: &str, layout: &Layout, weights: &Weights, vulkan: bool) -> Result<Self> {
        let backends = if vulkan {
            vec![Backends::VULKAN]
        } else {
            vec![Backends::VULKAN, Backends::DX12, Backends::METAL]
        };
        let allowed = if vulkan {
            Backends::VULKAN
        } else {
            Backends::from_env().unwrap_or(Backends::all())
        };
        let mut errors = Vec::new();
        for backend in backends {
            let enabled = backend & allowed & wgpu::Instance::enabled_backend_features();
            if enabled.is_empty() {
                continue;
            }
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: enabled,
                ..Default::default()
            });
            let mut adapters = instance.enumerate_adapters(enabled);
            adapters.retain(|a| a.get_info().device_type != wgpu::DeviceType::Cpu);
            adapters.sort_by_key(|a| match a.get_info().device_type {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::IntegratedGpu => 1,
                _ => 2,
            });
            for adapter in adapters {
                match Self::create(&adapter, mode, layout, weights) {
                    Ok(gpu) => return Ok(gpu),
                    Err(error) => errors.push(format!("{}: {error:#}", adapter.get_info().name)),
                }
            }
        }
        if errors.is_empty() {
            bail!("no compatible hardware GPU adapter found");
        }
        bail!("GPU initialization failed: {}", errors.join(" | "))
    }

    fn create(
        adapter: &wgpu::Adapter,
        mode: &str,
        layout: &Layout,
        weights: &Weights,
    ) -> Result<Self> {
        let limits = adapter.limits();
        let storage = limits.max_storage_buffer_binding_size.min(i32::MAX as u32);
        ensure!(
            weights.bytes.len() <= storage as usize,
            "storage binding too small for model"
        );
        let mut features = Features::PUSH_CONSTANTS;
        let timestamp_features =
            Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_PASSES;
        let timestamps_supported = adapter.features().contains(timestamp_features);
        let profile_mode = std::env::var("KORA_GPU_PROFILE").ok();
        if profile_mode.is_some() {
            ensure!(
                timestamps_supported,
                "adapter lacks in-pass timestamps for KORA_GPU_PROFILE"
            );
            features |= timestamp_features;
        }
        let subgroup = limits.min_subgroup_size >= 32
            && adapter.features().contains(Features::SUBGROUP)
            && std::env::var_os("KORA_GPU_SHARED").is_none();
        if subgroup {
            features |= Features::SUBGROUP;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Kora compute"),
            required_features: features,
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            required_limits: wgpu::Limits {
                max_push_constant_size: PUSH_SIZE,
                max_buffer_size: limits.max_buffer_size.min(i32::MAX as u64),
                max_storage_buffer_binding_size: storage,
                ..Default::default()
            },
            ..Default::default()
        }))
        .context("request compute device")?;
        let main = bindings(
            &device,
            "weights, scratch, control, history",
            &[true, false, false, false],
        );
        let cache = bindings(&device, "layer cache", &[false]);
        let pipeline = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Kora kernels"),
            bind_group_layouts: &[&main, &cache],
            push_constant_ranges: &[wgpu::PushConstantRange {
                stages: ShaderStages::COMPUTE,
                range: 0..PUSH_SIZE,
            }],
        });
        let info = adapter.get_info();
        let tuned = subgroup
            && info.backend == wgpu::Backend::Vulkan
            && info.vendor == 0x1002
            && info.device == 0x744c
            && limits.max_subgroup_size <= 64
            && std::env::var_os("KORA_GPU_PORTABLE").is_none();
        let (kernels, subgroup) =
            match Kernels::new(&device, &pipeline, layout, mode, subgroup, tuned) {
                Ok(kernels) => (kernels, subgroup),
                Err(error) if subgroup => {
                    eprintln!("Using portable reduction kernels: {error:#}");
                    let shared = Kernels::new(&device, &pipeline, layout, mode, false, false)
                        .with_context(|| format!("subgroup pipeline also failed: {error:#}"))?;
                    (shared, false)
                }
                Err(error) => return Err(error),
            };
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("packed model"),
            size: weights.bytes.len() as u64,
            usage: Usage::STORAGE | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            return Err(error.into());
        }
        queue.write_buffer(&buffer, 0, &weights.bytes);
        queue.submit([]);
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let profile = profile_mode.map(|mode| Profile::new(&device, &queue, mode != "pass"));
        Ok(Self {
            profile,
            subgroup_range: [limits.min_subgroup_size, limits.max_subgroup_size],
            subgroup_supported: adapter.features().contains(Features::SUBGROUP),
            timestamps_supported,
            device,
            queue,
            info: adapter.get_info(),
            subgroup,
            kernels,
            weights: buffer,
            main,
            cache,
        })
    }

    pub fn info(&self, batch: Option<&Batch>) -> Value {
        let mut bytes = self.weights.size();
        let mut kv = 0;
        if let Some(b) = batch {
            kv = b.kv.iter().map(Buffer::size).sum::<u64>();
            bytes += b.scratch.size() + b.history.size() + b.state.size() + kv;
        }
        json!({"adapter": self.info.name, "driver": self.info.driver, "driver_info": self.info.driver_info,
            "backend": format!("{:?}", self.info.backend), "subgroup_reduction": self.subgroup,
            "subgroup_supported": self.subgroup_supported, "subgroup_range": self.subgroup_range,
            "vendor": self.info.vendor,"device_id": self.info.device, "tuned": self.kernels.tuned,
            "in_pass_timestamps": self.timestamps_supported, "profile": self.profile.as_ref().map(Profile::report),
            "last_request": batch.map(|b| b.traffic.get()),
            "weight_bytes": self.weights.size(), "kv_bytes": kv, "resident_buffer_bytes": bytes,
            "resident_mib": bytes as f64 / 1048576.0})
    }

    pub fn allocate(
        &self,
        c: &Config,
        l: &Layout,
        batch: usize,
        pitch: usize,
        rows: usize,
    ) -> Result<Batch> {
        let device = &self.device;
        let create = |name, words: usize, usage| -> Result<_> {
            let size = (words as u64) * 4;
            ensure!(
                size <= device.limits().max_storage_buffer_binding_size as u64
                    && size <= device.limits().max_buffer_size,
                "{name} allocation exceeds adapter limits"
            );
            device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let b = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size,
                usage,
                mapped_at_creation: false,
            });
            if let Some(error) = pollster::block_on(device.pop_error_scope()) {
                return Err(error.into());
            }
            Ok(b)
        };
        let storage = Usage::STORAGE | Usage::COPY_SRC;
        let scratch = create("activations", rows * l.stride as usize, storage)?;
        let state = create(
            "requests",
            LANES + batch * lane_words(c),
            storage | Usage::COPY_DST,
        )?;
        let history = create(
            "CopyDoc and hidden tails",
            batch * (129 * pitch + c.d),
            storage,
        )?;
        let readback = create("committed IDs", batch, Usage::MAP_READ | Usage::COPY_DST)?;
        let main = bind(
            device,
            &self.main,
            &[&self.weights, &scratch, &state, &history],
        );
        let mut kv = Vec::new();
        let mut cache = Vec::new();
        for _ in 0..c.layers + usize::from(c.mtp) {
            let b = create("layer KV", batch * pitch * 2 * c.width(), storage)?;
            cache.push(bind(device, &self.cache, &[&b]));
            kv.push(b);
        }
        Ok(Batch {
            batch,
            pitch,
            rows,
            scratch,
            state,
            history,
            kv,
            main,
            cache,
            readback,
            traffic: Cell::default(),
        })
    }

    pub fn upload_request(&self, batch: &Batch, control: &[u32]) {
        if let Some(profile) = &self.profile {
            profile.reset();
        }
        let bytes = bytemuck::cast_slice(control);
        self.queue.write_buffer(&batch.state, 0, bytes);
        batch.traffic.set(Traffic {
            request_upload_bytes: bytes.len(),
            ..Default::default()
        });
    }

    pub fn read(&self, buffer: &Buffer, out: &mut [u32]) -> Result<()> {
        let slice = buffer.slice(..std::mem::size_of_val(out) as u64);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |status| {
            let _ = sender.send(status);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        receiver.recv()??;
        bytemuck::cast_slice_mut(out).copy_from_slice(&slice.get_mapped_range());
        buffer.unmap();
        Ok(())
    }

    pub fn execute(
        &self,
        batch: &Batch,
        plan: &Plan<'_>,
        output: Option<&mut [u32]>,
    ) -> Result<()> {
        self.replay(batch, plan, output, &mut None, false)
    }

    fn encode(&self, batch: &Batch, plan: &Plan<'_>, bytes: usize) -> Result<wgpu::CommandBuffer> {
        let clock = self.profile.as_ref();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            if let Some(p) = clock {
                ensure!(
                    p.count(plan) <= wgpu::QUERY_SET_MAX_QUERIES,
                    "profile exceeds timestamp limit"
                );
                if !p.detail {
                    pass.write_timestamp(&p.queries, 0);
                }
            }
            plan.record(
                &mut pass,
                &batch.main,
                &batch.cache,
                clock.filter(|p| p.detail).map(|p| &p.queries),
            );
            if let Some(p) = clock.filter(|p| !p.detail) {
                pass.write_timestamp(&p.queries, 1);
            }
        }
        if let Some(p) = clock {
            p.resolve(&mut encoder, plan);
        }
        if bytes != 0 {
            encoder.copy_buffer_to_buffer(&batch.state, 0, &batch.readback, 0, bytes as u64);
        }
        Ok(encoder.finish())
    }

    /// The next plan reads the *device* cursor at execution time. Recording it
    /// overlaps this submission without speculatively changing the KV cache.
    /// A stop, cancellation or error simply drops the unsubmitted buffer.
    pub fn replay(
        &self,
        batch: &Batch,
        plan: &Plan<'_>,
        output: Option<&mut [u32]>,
        pending: &mut Option<wgpu::CommandBuffer>,
        lookahead: bool,
    ) -> Result<()> {
        let clock = self.profile.as_ref();
        let start = clock.map(|_| Instant::now());
        let bytes = output.as_deref().map_or(0, std::mem::size_of_val);
        let commands = match pending.take() {
            Some(cmd) => cmd,
            None => self.encode(batch, plan, bytes)?,
        };
        let mut traffic = batch.traffic.get();
        if output.is_some() {
            traffic.decode_submissions += 1;
            traffic.decode_readback_bytes += bytes;
        } else {
            traffic.prefill_submissions += 1;
        }
        let submit = start.map(|_| Instant::now());
        self.queue.submit([commands]);
        let submitted = start.map(|_| Instant::now());
        if lookahead {
            *pending = Some(self.encode(batch, plan, bytes)?);
        }
        let wait = start.map(|_| Instant::now());
        let decode = output.is_some();
        batch.traffic.set(traffic);
        if let Some(out) = output {
            self.read(&batch.readback, out)?;
        } else {
            self.device.poll(wgpu::PollType::wait_indefinitely())?;
        }
        if let (Some(p), Some(t0), Some(t1), Some(t2), Some(t3)) =
            (clock, start, submit, submitted, wait)
        {
            let host = [t1 - t0 + (t3 - t2), t2 - t1, t3.elapsed()].map(|d| d.as_secs_f64() * 1e6);
            p.collect(self, plan, decode, host)?;
        }
        Ok(())
    }
}
