//! Opt-in GPU clock measurements for the last request. Never allocate queries,
//! timestamp commands or extra readbacks in the normal inference path.
use super::device::Runtime;
use super::plan::Plan;
use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::BTreeMap;
use wgpu::{Buffer, BufferUsages as Usage, CommandEncoder, Device, QuerySet};

#[derive(Default, Serialize)]
struct Time {
    calls: usize,
    gpu_us: f64,
}

#[derive(Default, Serialize)]
struct Phase {
    passes: usize,
    dispatches: usize,
    switches: usize,
    gpu_us: f64,
    host_encode_us: f64,
    host_submit_us: f64,
    host_wait_us: f64,
    stages: BTreeMap<&'static str, Time>,
    kernels: BTreeMap<&'static str, Time>,
}

pub(super) struct Profile {
    pub queries: QuerySet,
    pub detail: bool,
    resolve: Buffer,
    staging: Buffer,
    period_ns: f64,
    phases: RefCell<[Phase; 2]>,
}

impl Profile {
    pub fn new(device: &Device, queue: &wgpu::Queue, detail: bool) -> Self {
        let count = if detail {
            wgpu::QUERY_SET_MAX_QUERIES
        } else {
            2
        };
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Kora timestamp storage"),
                size: count as u64 * 8,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("Kora compute clock"),
                ty: wgpu::QueryType::Timestamp,
                count,
            }),
            detail,
            resolve: buffer(Usage::QUERY_RESOLVE | Usage::COPY_SRC),
            staging: buffer(Usage::COPY_DST | Usage::MAP_READ),
            period_ns: f64::from(queue.get_timestamp_period()),
            phases: RefCell::default(),
        }
    }

    pub fn reset(&self) {
        self.phases.replace(Default::default());
    }

    pub fn count(&self, plan: &Plan<'_>) -> u32 {
        if self.detail {
            plan.len() as u32 + 1
        } else {
            2
        }
    }

    pub fn resolve(&self, encoder: &mut CommandEncoder, plan: &Plan<'_>) {
        let count = self.count(plan);
        encoder.resolve_query_set(&self.queries, 0..count, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.staging, 0, u64::from(count) * 8);
    }

    pub fn collect(
        &self,
        gpu: &Runtime,
        plan: &Plan<'_>,
        decode: bool,
        host: [f64; 3],
    ) -> Result<()> {
        let mut words = vec![0u32; self.count(plan) as usize * 2];
        gpu.read(&self.staging, &mut words)?;
        let ticks = |i: usize| (u64::from(words[2 * i + 1]) << 32) | u64::from(words[2 * i]);
        let us = |start, end| (ticks(end) - ticks(start)) as f64 * self.period_ns / 1000.;
        let end = words.len() / 2 - 1;
        ensure!(
            (0..end).all(|i| ticks(i + 1) >= ticks(i)),
            "GPU timestamps out of order"
        );
        let p = &mut self.phases.borrow_mut()[decode as usize];
        p.passes += 1;
        p.dispatches += plan.len();
        p.gpu_us += us(0, end);
        p.host_encode_us += host[0];
        p.host_submit_us += host[1];
        p.host_wait_us += host[2];
        let mut last = "";
        for (i, (name, stage)) in plan.labels().enumerate() {
            if name != last {
                p.switches += 1;
            }
            last = name;
            if self.detail {
                for item in [
                    p.stages.entry(stage).or_default(),
                    p.kernels.entry(name).or_default(),
                ] {
                    item.calls += 1;
                    item.gpu_us += us(i, i + 1);
                }
            }
        }
        Ok(())
    }

    pub fn report(&self) -> Value {
        let phases = self.phases.borrow();
        json!({"period_ns": self.period_ns, "per_dispatch": self.detail,
            "prefill": phases[0], "decode": phases[1]})
    }
}
