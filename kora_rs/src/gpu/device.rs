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
    decode_cycles: usize,
    decode_idle_cycles: usize,
    cpu_cdf_checks: usize,
    sample_replays: usize,
}

pub struct Batch {
    pub batch: usize,
    pub pitch: usize,
    pub limit: usize,
    pub rows: usize,
    pub scratch: Buffer,
    pub state: Buffer,
    pub history: Buffer,
    pub kv: Vec<Buffer>,
    main: BindGroup,
    cache: Vec<BindGroup>,
    readback: [Buffer; 2],
    traffic: Cell<Traffic>,
}

impl Batch {
    pub(super) fn record_checks(&self, checks: usize, replays: usize) {
        let mut t = self.traffic.get();
        t.cpu_cdf_checks = checks;
        t.sample_replays = replays;
        self.traffic.set(t);
    }
}

struct Submitted {
    index: wgpu::SubmissionIndex,
    slot: usize,
    cycles: usize,
}

/// Streams only pre-record commands. A normal request can queue one more
/// command buffer because the complete cursor and stop state live on-device.
pub struct Replay {
    encoded: Option<wgpu::CommandBuffer>,
    inflight: Option<Submitted>,
    window: usize,
    ids_per_cycle: usize,
}

impl Replay {
    fn schedule(
        window: usize,
        ids_per_cycle: usize,
        queued: Option<usize>,
        budget: usize,
    ) -> (usize, usize) {
        // Even a run accepting every proposal must not overshoot the limit.
        // Begin with two cycles and grow while previous work is running.
        let horizon = budget.div_ceil(ids_per_cycle);
        let current = queued.unwrap_or(window.min(horizon).min(2));
        let next = window.min(current * 2).min(horizon.saturating_sub(current));
        (current, next)
    }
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
                max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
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
            bytes += b.readback.iter().map(Buffer::size).sum::<u64>();
        }
        json!({"adapter": self.info.name, "driver": self.info.driver, "driver_info": self.info.driver_info,
            "backend": format!("{:?}", self.info.backend), "subgroup_reduction": self.subgroup,
            "subgroup_supported": self.subgroup_supported, "subgroup_range": self.subgroup_range,
            "vendor": self.info.vendor,"device_id": self.info.device, "tuned": self.kernels.tuned,
            "workgroup_storage_bytes": self.device.limits().max_compute_workgroup_storage_size,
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
        let readback = [
            create("committed IDs A", LANES, Usage::MAP_READ | Usage::COPY_DST)?,
            create("committed IDs B", LANES, Usage::MAP_READ | Usage::COPY_DST)?,
        ];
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
            limit: pitch,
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

    pub fn upload_request(&self, batch: &Batch, control: &[u32], replay: bool) {
        // Count all commands, including a discarded sampled suffix, in the
        // request totals. The same allocation is reused on a corrected draw.
        let mut traffic = if replay {
            batch.traffic.get()
        } else {
            if let Some(profile) = &self.profile {
                profile.reset();
            }
            Traffic::default()
        };
        let bytes = bytemuck::cast_slice(control);
        self.queue.write_buffer(&batch.state, 0, bytes);
        traffic.request_upload_bytes += bytes.len();
        batch.traffic.set(traffic);
    }

    pub fn read(&self, buffer: &Buffer, out: &mut [u32]) -> Result<()> {
        self.read_at(buffer, out, None)
    }

    fn read_at(
        &self,
        buffer: &Buffer,
        out: &mut [u32],
        index: Option<wgpu::SubmissionIndex>,
    ) -> Result<()> {
        let slice = buffer.slice(..std::mem::size_of_val(out) as u64);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |status| {
            let _ = sender.send(status);
        });
        // Waiting for the queue tail here would also drain the next slot.
        self.device.poll(wgpu::PollType::Wait {
            submission_index: index,
            timeout: None,
        })?;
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

    fn encode(
        &self,
        batch: &Batch,
        plan: &Plan<'_>,
        cycles: usize,
        slot: usize,
    ) -> Result<wgpu::CommandBuffer> {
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
            for step in 0..cycles.max(1) {
                plan.record(
                    &mut pass,
                    &batch.main,
                    &batch.cache,
                    clock.filter(|p| p.detail).map(|p| &p.queries),
                    (step * batch.batch) as u32,
                );
            }
            if let Some(p) = clock.filter(|p| !p.detail) {
                pass.write_timestamp(&p.queries, 1);
            }
        }
        if let Some(p) = clock {
            p.resolve(&mut encoder, plan);
        }
        if cycles != 0 {
            let bytes = batch.batch * cycles * 4;
            encoder.copy_buffer_to_buffer(&batch.state, 0, &batch.readback[slot], 0, bytes as u64);
        }
        Ok(encoder.finish())
    }

    /// Queue prefix tiles in order. Only the last tile must be drained for
    /// accurate prefill timing. Limit the number of pending command buffers
    /// for long prompts. The first stream command may be recorded here,
    /// but is not submitted until the entire prefill has finished.
    pub fn prefill(
        &self,
        batch: &Batch,
        plan: &Plan<'_>,
        last: bool,
        stream: Option<(&Plan<'_>, &mut Replay)>,
    ) -> Result<()> {
        if self.profile.is_some() || !self.kernels.tuned {
            return self.execute(batch, plan, None);
        }
        self.queue.submit([self.encode(batch, plan, 0, 0)?]);
        let mut traffic = batch.traffic.get();
        traffic.prefill_submissions += 1;
        batch.traffic.set(traffic);
        if let Some((decode, pending)) = stream {
            pending.encoded = Some(self.encode(batch, decode, 1, 0)?);
        }
        if last || traffic.prefill_submissions.is_multiple_of(4) {
            self.device.poll(wgpu::PollType::wait_indefinitely())?;
        }
        Ok(())
    }

    pub fn decoder(&self, batch: usize, streaming: bool, spec: bool, stops: bool) -> Replay {
        // The output prefix holds LANES IDs. Stop sets bound lookahead to
        // one idle cycle. Profiling reuses a single timestamp staging buffer.
        let window = if !self.kernels.tuned || streaming || self.profile.is_some() {
            0
        } else if stops {
            1
        } else {
            8.min(LANES / batch)
        };
        Replay {
            encoded: None,
            inflight: None,
            window,
            ids_per_cycle: if spec { 2 } else { 1 },
        }
    }

    fn submit_decode(
        &self,
        batch: &Batch,
        plan: &Plan<'_>,
        slot: usize,
        cycles: usize,
    ) -> Result<Submitted> {
        let bytes = batch.batch * cycles * 4;
        let commands = self.encode(batch, plan, cycles, slot)?;
        let mut traffic = batch.traffic.get();
        traffic.decode_submissions += 1;
        traffic.decode_cycles += cycles;
        traffic.decode_readback_bytes += bytes;
        batch.traffic.set(traffic);
        Ok(Submitted {
            index: self.queue.submit([commands]),
            slot,
            cycles,
        })
    }

    pub fn decode(
        &self,
        batch: &Batch,
        plan: &Plan<'_>,
        pending: &mut Replay,
        budget: usize,
        output: &mut [u32; LANES],
    ) -> Result<usize> {
        if pending.window == 0 {
            self.replay(
                batch,
                plan,
                Some(&mut output[..batch.batch]),
                &mut pending.encoded,
                budget > 1,
            )?;
            return Ok(batch.batch);
        }
        let queued = pending.inflight.as_ref().map(|work| work.cycles);
        let (cycles, next) =
            Replay::schedule(pending.window, pending.ids_per_cycle, queued, budget);
        let current = match pending.inflight.take() {
            Some(work) => work,
            None => self.submit_decode(batch, plan, 0, cycles)?,
        };
        if next > 0 {
            pending.inflight = Some(self.submit_decode(batch, plan, 1 - current.slot, next)?);
        }
        let words = cycles * batch.batch;
        self.read_at(
            &batch.readback[current.slot],
            &mut output[..words],
            Some(current.index),
        )?;
        Ok(words)
    }

    /// Check every remaining ID on early stop. Finish all GPU work inside
    /// decode time, before the next request can reuse the batch.
    pub fn finish_decode(&self, batch: &Batch, pending: Replay, mut idle: usize) -> Result<()> {
        if let Some(Submitted {
            index,
            slot,
            cycles,
        }) = pending.inflight
        {
            let mut out = [0; LANES];
            let words = &mut out[..cycles * batch.batch];
            self.read_at(&batch.readback[slot], words, Some(index))?;
            ensure!(
                words.iter().all(|&word| word == u32::MAX),
                "GPU advanced a finished lane"
            );
            idle += cycles;
        }
        let mut traffic = batch.traffic.get();
        traffic.decode_idle_cycles = idle;
        batch.traffic.set(traffic);
        Ok(())
    }

    fn replay(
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
        let cycles = usize::from(output.is_some());
        let commands = match pending.take() {
            Some(cmd) => cmd,
            None => self.encode(batch, plan, cycles, 0)?,
        };
        let mut traffic = batch.traffic.get();
        if output.is_some() {
            traffic.decode_submissions += 1;
            traffic.decode_cycles += 1;
            traffic.decode_readback_bytes += bytes;
        } else {
            traffic.prefill_submissions += 1;
        }
        let submit = start.map(|_| Instant::now());
        self.queue.submit([commands]);
        let submitted = start.map(|_| Instant::now());
        if lookahead {
            *pending = Some(self.encode(batch, plan, cycles, 0)?);
        }
        let wait = start.map(|_| Instant::now());
        let decode = output.is_some();
        batch.traffic.set(traffic);
        if let Some(out) = output {
            self.read(&batch.readback[0], out)?;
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

#[cfg(test)]
mod tests {
    use super::{LANES, Replay};

    #[test]
    fn decode_windows_preserve_output_bounds() {
        for batch in 1..=LANES {
            let window = 8.min(LANES / batch);
            for ids in [1, 2] {
                for budget in 1usize..=2048 {
                    let horizon = budget.div_ceil(ids);
                    for queued in [None, Some(window.min(horizon))] {
                        let (now, next) = Replay::schedule(window, ids, queued, budget);
                        assert!(now > 0 && now.max(next) * batch <= LANES);
                        assert!(now + next <= horizon);
                        assert_eq!(next == 0, now == horizon);
                    }
                }
            }
        }
    }

    #[test]
    fn decode_windows_ramp_up_and_shrink_after_acceptance() {
        assert_eq!(Replay::schedule(8, 2, None, 64), (2, 4));
        assert_eq!(Replay::schedule(8, 2, Some(4), 60), (4, 8));
        assert_eq!(Replay::schedule(8, 2, Some(8), 19), (8, 2));
        assert_eq!(Replay::schedule(8, 2, Some(2), 3), (2, 0));
        assert_eq!(Replay::schedule(1, 1, None, 2), (1, 1));
        assert_eq!(Replay::schedule(1, 2, None, 2), (1, 0));
    }
}
