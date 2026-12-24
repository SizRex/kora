//! Build the sequence of dispatches once per tile shape. Replaying a decode
//! plan changes no descriptors and performs no host writes or weight copies.
use super::kernels::{Kernels, ROUTED, SEGMENT};
use super::layout::{
    BAYES, ECHO, LAST_ONLY, Layout, NO_LM, PREFILL, PUSH_SIZE, SAMPLE, SPEC, TRACE,
};
use super::weights::{Matrix, Weights};
use crate::format::Config;
use wgpu::{BindGroup, ComputePass, ComputePipeline};

struct Call<'a> {
    kernel: &'a ComputePipeline,
    name: &'static str,
    stage: &'static str,
    push: [u32; PUSH_SIZE as usize / 4],
    layer: usize,
    x: u32,
    y: u32,
}

pub struct Plan<'a> {
    calls: Vec<Call<'a>>,
}

pub struct Planner<'a> {
    pub c: &'a Config,
    pub w: &'a Weights,
    pub l: &'a Layout,
    pub k: &'a Kernels,
    pub batch: u32,
    pub pitch: u32,
    pub limit: u32,
}

struct Builder<'a, 'b> {
    env: &'b Planner<'a>,
    plan: Plan<'a>,
    steps: u32,
    flags: u32,
    layer: usize,
    first: u32,
    rows: u32,
}

impl Plan<'_> {
    pub fn len(&self) -> usize {
        self.calls.len()
    }

    pub fn labels(&self) -> impl Iterator<Item = (&'static str, &'static str)> + '_ {
        self.calls.iter().map(|c| (c.name, c.stage))
    }

    pub fn record(
        &self,
        pass: &mut ComputePass<'_>,
        main: &BindGroup,
        cache: &[BindGroup],
        clock: Option<&wgpu::QuerySet>,
        output_offset: u32,
    ) {
        if let Some(q) = clock {
            pass.write_timestamp(q, 0);
        }
        pass.set_bind_group(0, main, &[]);
        let mut layer = usize::MAX;
        for (i, call) in self.calls.iter().enumerate() {
            if call.layer != layer {
                layer = call.layer;
                pass.set_bind_group(1, &cache[layer], &[]);
            }
            pass.set_pipeline(call.kernel);
            // The final dispatch commits to a separate word per cycle/lane.
            if output_offset != 0 && i + 1 == self.calls.len() {
                debug_assert!(matches!(call.name, "commit" | "greedy" | "greedy_long"));
                let mut push = call.push;
                push[19] = output_offset;
                pass.set_push_constants(0, bytemuck::cast_slice(&push));
            } else {
                pass.set_push_constants(0, bytemuck::cast_slice(&call.push));
            }
            pass.dispatch_workgroups(call.x, call.y, 1);
            if let Some(q) = clock {
                pass.write_timestamp(q, i as u32 + 1);
            }
        }
    }
}

impl<'a> Planner<'a> {
    pub fn tile(&self, steps: u32, flags: u32, offset: u32, forced: Option<u32>) -> Plan<'a> {
        let prefill = flags & PREFILL != 0;
        let spec = flags & SPEC != 0;
        let trace = flags & TRACE != 0;
        let rows = self.batch * steps;
        let mut b = Builder {
            env: self,
            plan: Plan {
                calls: Vec::with_capacity(256),
            },
            steps,
            flags,
            layer: 0,
            first: 0,
            rows: if prefill { rows } else { self.batch },
        };
        if !prefill && spec {
            b.call("prepare", b.rows.div_ceil(64), 1, &[offset, b.rows]);
        }
        // A one-token request cannot offer a second token. The KV-only
        // update below still commits the draft cache with the main row.
        if !prefill && spec && steps == 2 {
            b.draft(true);
            if self.c.vocab >= 4096 {
                b.call(
                    "lm_part",
                    self.c.vocab.div_ceil(512) as u32,
                    self.batch,
                    &[0, self.l.DRAFT, 1],
                );
            }
            b.call("proposal", self.batch, 1, &[forced.map_or(0, |id| id + 1)]);
        }
        b.rows = rows;
        b.main(offset);
        b.first = 0;
        b.rows = rows;
        if self.c.mtp && (spec || trace) {
            if prefill || !spec || steps == 1 {
                b.draft(trace && prefill);
            } else {
                // The second row's draft KV depends on the first main hidden
                // state. It is invisible after rejection and overwritten on reuse.
                b.rows = self.batch;
                b.first = self.batch;
                b.draft(false);
            }
        }
        if flags & NO_LM == 0 && !b.sparse_greedy() {
            b.call("choose", self.batch, 1, &[self.w.vector("fences")]);
        }
        if !b.greedy_commit() {
            b.call("commit", self.batch, 1, &[]);
        }
        b.plan
    }
}

impl Builder<'_, '_> {
    fn call(&mut self, name: &'static str, x: u32, y: u32, args: &[u32]) {
        let mut push = [0; PUSH_SIZE as usize / 4];
        push[..4].copy_from_slice(&[self.env.batch, self.env.pitch, self.steps, self.flags]);
        push[4..4 + args.len()].copy_from_slice(args);
        let l = self.env.l;
        let stage = if name.starts_with("mv") || name.starts_with("mm") {
            match args[3] {
                v if v == l.QKV => "qkv",
                v if v == l.UP || v == l.GATE => "up",
                v if v == l.LOGITS => "lm_head",
                v if v == l.DRAFT => "draft_head",
                v if v == l.PTR => "pointer_qkv",
                v if v == l.SEM_Q => "semantic_query",
                v if v == l.DELTA => "memory_out",
                _ if args[2] == l.GATE => "down",
                _ if args[2] == l.ATT => "attention_out",
                _ => "draft_fuse",
            }
        } else if name.starts_with("route_") {
            "route_wave"
        } else {
            name
        };
        self.plan.calls.push(Call {
            kernel: &self.env.k.pipelines[name],
            name,
            stage,
            push,
            layer: self.layer,
            x,
            y,
        });
    }

    fn mv(&mut self, m: Matrix, from: u32, to: u32, add: bool) {
        self.project(m, from, to, add, 0, 0);
    }

    // A speculative verifier must use the same per-lane reduction as a
    // serial decode. The choice depends on the lane count, not the number
    // of live proposals. Sampling uses a fixed CPU-like reduction throughout.
    fn tile_rows(&self) -> u32 {
        if self.flags & PREFILL != 0 {
            self.rows
        } else {
            self.env.batch
        }
    }

    fn tuned(&self) -> bool {
        self.env.k.tuned && self.flags & SAMPLE == 0
    }

    fn project(&mut self, m: Matrix, from: u32, to: u32, add: bool, skip: u32, extra: u32) {
        let height = m.rows - skip;
        let args = [
            m.data,
            m.scales,
            from,
            to,
            m.cols,
            m.rows,
            self.first,
            self.rows,
            u32::from(add),
            skip,
            extra, // RMS gain or offset from H to the routed residual.
        ];
        let tile_rows = self.tile_rows();
        let l = self.env.l;
        if self.env.k.tuned
            && self.flags & SAMPLE != 0
            && m.cols.is_multiple_of(32)
            && height.is_multiple_of(8)
        {
            let (name, tile) = if self.rows.is_multiple_of(4) {
                ("mv_ordered4", 4)
            } else if self.rows.is_multiple_of(2) {
                ("mv_ordered2", 2)
            } else {
                ("mv_ordered", 1)
            };
            self.call(name, height / 8, self.rows / tile, &args);
            return;
        }
        if self.tuned() && tile_rows <= 2 {
            let pair = self.rows.is_multiple_of(2);
            let batches = if pair { self.rows / 2 } else { self.rows };
            if from == l.GATE && m.cols.is_multiple_of(32) {
                self.call(
                    if pair { "mv_split2" } else { "mv_split" },
                    height,
                    batches,
                    &args,
                );
                return;
            }
            if m.cols == self.env.c.d as u32 && m.cols.is_multiple_of(256) {
                let name = match (to == l.GATE, pair) {
                    (true, false) => "mv_gate",
                    (true, true) => "mv_gate2",
                    (false, false) => "mv_d",
                    (false, true) => "mv_d2",
                };
                self.call(
                    name,
                    if to == l.GATE { height / 2 } else { height },
                    batches,
                    &args,
                );
                return;
            }
        }
        if self.tuned()
            && tile_rows.is_multiple_of(8)
            && m.cols.is_multiple_of(256)
            && height.is_multiple_of(8)
            && (m.cols == self.env.c.d as u32 || m.cols == self.env.c.ff as u32)
        {
            let panel = self.env.k.panel_rows;
            let wide = to == l.GATE || to == l.LOGITS || to == l.DRAFT;
            if l.full_shape
                && m.cols == 768
                && tile_rows.is_multiple_of(panel)
                && (!wide || self.env.k.panel_wide)
            {
                let name = if to == l.GATE {
                    "mm_panel_up"
                } else {
                    "mm_panel"
                };
                self.call(name, self.rows / panel, height / 4, &args);
                return;
            }
            let name = if to == l.GATE {
                "mm_up"
            } else if to == l.LOGITS || to == l.DRAFT {
                "mm_head"
            } else if m.cols == self.env.c.d as u32 {
                "mm_d"
            } else {
                "mm_ff"
            };
            // Adjacent workgroups consume the same weights across the batch.
            self.call(name, self.rows / 8, height / 8, &args);
            return;
        }
        if self.flags & SAMPLE == 0
            && tile_rows.is_multiple_of(4)
            && m.cols.is_multiple_of(32)
            && m.rows.is_multiple_of(4)
            && self.env.k.pipelines.contains_key("mm4")
        {
            let (name, n) = if tile_rows.is_multiple_of(8) {
                ("mm8", 8)
            } else {
                ("mm4", 4)
            };
            self.call(name, height / 4, self.rows / n, &args);
            return;
        }
        let (name, tile) = if self.rows.is_multiple_of(8) {
            ("mv8", 8)
        } else if self.rows.is_multiple_of(4) {
            ("mv4", 4)
        } else if self.rows.is_multiple_of(2) {
            ("mv2", 2)
        } else {
            ("mv", 1)
        };
        self.call(name, height, self.rows / tile, &args);
    }

    fn narrow(&self) -> bool {
        self.tuned() && self.env.l.full_shape && self.tile_rows() <= 2
    }

    fn rms_call(&mut self, names: [&'static str; 2], height: u32, args: &[u32]) {
        let pair = self.rows.is_multiple_of(2);
        let waves = self.env.k.waves;
        debug_assert!(height.is_multiple_of(waves));
        self.call(
            names[usize::from(pair)],
            height / waves,
            if pair { self.rows / 2 } else { self.rows },
            args,
        );
    }

    fn rms_project(&mut self, m: Matrix, from: u32, normalized: u32, to: u32, gain: u32) -> bool {
        let l = self.env.l;
        let height = if to == l.GATE { m.rows / 2 } else { m.rows };
        if !self.narrow() || !height.is_multiple_of(self.env.k.waves) {
            return false;
        }
        let names = match (from, to, m.cols) {
            (_, dest, 768) if dest == l.GATE => ["mv_rms_up", "mv_rms_up2"],
            (src, _, 512) if src == l.READ => ["mv_rms_read", "mv_rms_read2"],
            (_, _, 768) => ["mv_rms_d", "mv_rms_d2"],
            _ => return false,
        };
        self.rms_call(
            names,
            height,
            &[
                m.data, m.scales, from, to, m.cols, m.rows, self.first, self.rows, 0, 0, gain,
                normalized,
            ],
        );
        true
    }

    fn wave(&self) -> bool {
        self.env.c.d.is_multiple_of(128)
            && self.env.c.d <= 1024
            && self.env.k.pipelines.contains_key("norm_wave")
    }

    fn fuse_route(&self, index: usize) -> bool {
        let c = self.env.c;
        self.wave()
            && c.depth_route
            && index < c.layers
            && c.layers.div_ceil(c.depth_stride) <= 4
            && (!c.static_engram || !c.static_layers.contains(&index))
            && !c.readers().contains(&index)
    }

    fn norm(&mut self, from: u32, to: u32, dim: usize, name: &str) {
        let kernel = if self.wave() && dim == self.env.c.d {
            "norm_wave"
        } else {
            "norm"
        };
        self.call(
            kernel,
            self.rows,
            1,
            &[from, to, dim as u32, self.env.w.vector(name), self.first],
        );
    }

    fn merge_inject(&self, index: usize) -> bool {
        let c = self.env.c;
        if !self.narrow() || index >= c.layers {
            return false;
        }
        // When both readers are present, only the last injection may move.
        if c.readers().contains(&index) {
            (c.sem_heads * c.value()).is_multiple_of(128)
        } else {
            c.static_engram && c.static_layers.contains(&index) && (2 * c.mem).is_multiple_of(128)
        }
    }

    fn qkv_route(&self, index: usize) -> bool {
        // Anchor creation remains a separate dispatch. The QKV groups
        // read immutable anchors and only one publishes the new residual.
        self.narrow() && self.fuse_route(index) && !index.is_multiple_of(self.env.c.depth_stride)
    }

    /// Return the slot holding the residual to add after attention.
    fn qkv(&mut self, name: &str, index: usize, kv_only: bool) -> u32 {
        let (c, l, w) = (self.env.c, self.env.l, self.env.w);
        let m = w.matrix(&format!("{name}.qkv"));
        let pre = format!("{name}.pre.weight");
        if self.merge_inject(index) {
            let (gate, from, read, cols) = if c.readers().contains(&index) {
                (
                    format!("semantic.{index}.gate"),
                    l.Z,
                    l.READ_N,
                    c.sem_heads * c.value(),
                )
            } else {
                let j = c.static_layers.iter().position(|&n| n == index).unwrap();
                (format!("memory.gates.{j}"), l.H, l.MEM, c.mem * 2)
            };
            self.rms_call(
                ["mv_inject", "mv_inject2"],
                m.rows,
                &[
                    m.data,
                    m.scales,
                    l.H,
                    l.QKV,
                    0,
                    0,
                    self.first,
                    w.vector(&format!("{gate}.bias")),
                    0,
                    0,
                    w.vector(&pre),
                    0,
                    w.vector(&format!("{gate}.weight")),
                    from,
                    read,
                    cols as u32,
                ],
            );
            return l.UP;
        }
        if self.qkv_route(index) {
            self.rms_call(
                ROUTED[index / c.depth_stride],
                m.rows,
                &[
                    m.data,
                    m.scales,
                    w.vector(&pre),
                    l.QKV,
                    0,
                    0,
                    self.first,
                    w.vector(&format!("depth.{index}.query")),
                    w.vector(&format!("depth.{index}.identity_logit")),
                ],
            );
            return l.Z;
        }
        if !self.fuse_route(index) {
            if index < c.layers && self.rms_project(m, l.H, l.Z, l.QKV, w.vector(&pre)) {
                return l.H;
            }
            self.norm(l.H, l.Z, c.d, &pre);
        }
        self.project(
            m,
            l.Z,
            l.QKV,
            false,
            if kv_only { c.d as u32 } else { 0 },
            0,
        );
        l.H
    }

    fn attend(&mut self, name: &str, index: usize, kv_only: bool) {
        let (c, w) = (self.env.c, self.env.w);
        let heads = c.heads as u32;
        let qn = w.vector(&format!("{name}.qn.weight"));
        let kn = w.vector(&format!("{name}.kn.weight"));
        let rope = w.vector("rope");
        let mix = if index < c.layers {
            w.optional(&format!("depth.{index}.value_logits"))
        } else {
            0
        };
        let first_layer = u32::from(index == 0);
        let tuned = self.tuned() && c.head() == 64;
        let segments = self.env.limit.div_ceil(SEGMENT);
        let split = tuned
            && self.env.limit > 512
            && self.tile_rows() <= 2
            && segments <= 32
            && segments * heads * 68 <= c.vocab as u32;
        // The predicting and KV-only draft must use the same RoPE kernel
        // even on trained weights with non-unit normalization gains.
        if tuned && index < c.layers && !split && self.rows <= 2 * self.env.batch {
            if self.env.l.full_shape && self.env.batch >= 48 && c.heads == 3 * c.kv {
                self.call(
                    "attention_gqa",
                    c.kv as u32,
                    self.env.batch,
                    &[self.first, qn, kn, rope, mix, first_layer],
                );
                return;
            }
            self.call(
                "attention_rotary",
                heads,
                self.rows,
                &[self.first, qn, kn, rope, mix, first_layer],
            );
            return;
        }
        let skip = if kv_only { heads } else { 0 };
        self.call(
            "rotate",
            heads + c.kv as u32 - skip,
            self.rows,
            &[qn, kn, rope, mix, self.first, skip, first_layer],
        );
        if kv_only {
            return;
        }
        if split {
            self.call(
                "attention_split",
                segments * heads,
                self.rows,
                &[self.first, segments],
            );
            self.call("attention_merge", heads, self.rows, &[self.first, segments]);
        } else {
            let attention = if c.head() == 64 && self.env.k.pipelines.contains_key("attention64") {
                "attention64"
            } else {
                "attention"
            };
            self.call(attention, heads, self.rows, &[self.first]);
        }
    }

    fn block(&mut self, name: &str, index: usize, kv_only: bool) {
        let (c, l, w) = (self.env.c, self.env.l, self.env.w);
        self.layer = index;
        let residual = self.qkv(name, index, kv_only);
        self.attend(name, index, kv_only);
        if kv_only {
            return;
        }
        self.project(
            w.matrix(&format!("{name}.out.weight")),
            l.ATT,
            l.H,
            true,
            0,
            residual - l.H,
        );
        let post = format!("{name}.post.weight");
        let up = w.matrix(&format!("{name}.up.weight"));
        let fused = self.tuned()
            && c.d.is_multiple_of(256)
            && (self.tile_rows() <= 2 || self.tile_rows().is_multiple_of(8));
        if !self.rms_project(up, l.H, l.Z, l.GATE, w.vector(&post)) {
            if fused && self.rows == 1 && self.env.k.fuse_norm {
                self.project(up, l.H, l.GATE, false, 0, w.vector(&post));
            } else {
                self.norm(l.H, l.Z, c.d, &post);
                self.mv(up, l.Z, if fused { l.GATE } else { l.UP }, false);
                if !fused {
                    self.call(
                        "swiglu",
                        c.ff.div_ceil(128) as u32,
                        self.rows,
                        &[self.first],
                    );
                }
            }
        }
        self.mv(w.matrix(&format!("{name}.down.weight")), l.GATE, l.H, true);
    }

    fn draft(&mut self, predict: bool) {
        let (c, l, w) = (self.env.c, self.env.l, self.env.w);
        let emb = w.matrix("emb.weight");
        self.call(
            "draft_input",
            self.rows,
            1,
            &[
                emb.data,
                emb.scales,
                w.vector("mtp.hn.weight"),
                w.vector("mtp.en.weight"),
                self.first,
            ],
        );
        self.mv(w.matrix("mtp.fuse.weight"), l.FUSE, l.H, false);
        self.block("mtp.block", c.layers, !predict);
        if predict {
            self.norm(l.H, l.Z, c.d, "mtp.final.weight");
            self.mv(emb, l.Z, l.DRAFT, false);
        }
    }

    fn inject(&mut self, gate: &str, first: u32, second: u32, size: usize) {
        let w = self.env.w;
        let m = w.matrix(&format!("{gate}.weight"));
        self.call(
            "inject",
            self.rows,
            1,
            &[
                first,
                second,
                size as u32,
                m.data,
                m.scales,
                w.vector(&format!("{gate}.bias")),
            ],
        );
    }

    fn semantic(&mut self, i: usize, index: usize) {
        let (c, l, w) = (self.env.c, self.env.l, self.env.w);
        let prefix = format!("semantic.{i}");
        let bank = if c.semantic == "shared" {
            "bank"
        } else {
            &prefix
        };
        let v = c.sem_heads * c.value();
        let pre = format!("{prefix}.pre.weight");
        let query = w.matrix(&format!("{prefix}.query.weight"));
        if !self.rms_project(query, l.H, l.Z, l.SEM_Q, w.vector(&pre)) {
            self.norm(l.H, l.Z, c.d, &pre);
            self.mv(query, l.Z, l.SEM_Q, false);
        }
        let values = w.matrix(&format!("{bank}.values.weight"));
        self.call(
            "semantic",
            c.sem_heads as u32,
            self.rows,
            &[
                w.vector(&format!("{bank}.k1")),
                w.vector(&format!("{bank}.k2")),
                w.vector(&format!("{prefix}.b1")),
                w.vector(&format!("{prefix}.b2")),
                w.vector(&format!("{prefix}.log_tau")),
                values.data,
                values.scales,
                (index * c.sem_heads * 4) as u32,
            ],
        );
        let read = format!("{prefix}.read.weight");
        let out = w.matrix(&format!("{prefix}.out.weight"));
        if !self.rms_project(out, l.READ, l.READ_N, l.DELTA, w.vector(&read)) {
            self.norm(l.READ, l.READ_N, v, &read);
            self.mv(out, l.READ_N, l.DELTA, false);
        }
        if !self.merge_inject(i) {
            self.inject(&format!("{prefix}.gate"), l.Z, l.READ_N, v);
        }
    }

    fn sparse_greedy(&self) -> bool {
        self.env.c.pointer_heads() > 0
            && self.env.c.vocab >= 4096
            && (self.env.limit <= 512 || self.env.k.pipelines.contains_key("greedy_long"))
            && self.flags & (BAYES | SAMPLE) == 0
            && (self.flags & ECHO == 0 || self.tuned())
            && self.flags & (TRACE | PREFILL) != (TRACE | PREFILL)
    }

    fn greedy_commit(&self) -> bool {
        self.tuned() && self.sparse_greedy() && self.flags & (PREFILL | TRACE | SPEC) == 0
    }

    fn main(&mut self, offset: u32) {
        let (c, l, w) = (self.env.c, self.env.l, self.env.w);
        let emb = w.matrix("emb.weight");
        let mut args = [emb.data, emb.scales, 0, 0, 0, 0, offset];
        if c.static_engram {
            let a = w.matrix("memory.tables.0.weight");
            let b = w.matrix("memory.tables.1.weight");
            args[2..6].copy_from_slice(&[a.data, a.scales, b.data, b.scales]);
        }
        self.call("embed", self.rows, 1, &args);
        for i in 0..c.layers {
            if c.depth_route && !self.qkv_route(i) {
                let wave = self.wave() && c.layers.div_ceil(c.depth_stride) <= 4;
                let pre = if self.fuse_route(i) {
                    w.vector(&format!("layers.{i}.pre.weight"))
                } else {
                    0
                };
                self.call(
                    if wave && self.env.k.tuned {
                        ["route_1", "route_2", "route_3", "route_4"][i / c.depth_stride]
                    } else if wave {
                        "route_wave"
                    } else {
                        "route"
                    },
                    self.rows,
                    1,
                    &[
                        (1 + i / c.depth_stride) as u32,
                        u32::from(i % c.depth_stride == 0),
                        w.optional(&format!("depth.{i}.query")),
                        w.optional(&format!("depth.{i}.identity_logit")),
                        pre,
                    ],
                );
            }
            if c.static_engram
                && let Some(j) = c.static_layers.iter().position(|&n| n == i)
            {
                self.mv(
                    w.matrix(&format!("memory.out.{j}.weight")),
                    l.MEM,
                    l.DELTA,
                    false,
                );
                if c.readers().contains(&i) || !self.merge_inject(i) {
                    self.inject(&format!("memory.gates.{j}"), l.H, l.MEM, c.mem * 2);
                }
            }
            if let Some(j) = c.readers().iter().position(|&n| n == i) {
                self.semantic(i, j);
            }
            self.block(&format!("layers.{i}"), i, false);
        }
        self.tail();
    }

    fn tail(&mut self) {
        let (c, l, w) = (self.env.c, self.env.l, self.env.w);
        let emb = w.matrix("emb.weight");
        let fused = c.pointer_heads() > 0
            && self.rms_project(
                w.matrix("pointer.qkv"),
                l.H,
                l.HIDDEN,
                l.PTR,
                w.vector("final.weight"),
            );
        if !fused {
            self.norm(l.H, l.HIDDEN, c.d, "final.weight");
        }
        let copy_one =
            self.tuned() && self.sparse_greedy() && self.steps == 1 && self.flags & PREFILL == 0;
        if c.pointer_heads() > 0 && !fused {
            self.mv(w.matrix("pointer.qkv"), l.HIDDEN, l.PTR, false);
        }
        if c.pointer_heads() > 0 && !copy_one {
            self.call(
                "copy_store",
                self.rows,
                1,
                &[w.vector("pointer.qn.weight"), w.vector("pointer.kn.weight")],
            );
            self.call(
                "copy_raw",
                self.rows,
                1,
                &[
                    w.vector("pointer.log_scale"),
                    w.vector("pointer.beta1"),
                    w.vector("pointer.beta2"),
                ],
            );
        }
        if self.flags & NO_LM != 0 {
            return;
        }
        if self.flags & LAST_ONLY != 0 {
            self.first = self.rows - self.env.batch;
            self.rows = self.env.batch;
        }
        if c.pointer_heads() > 0 && !copy_one {
            let m = w.matrix("pointer.gate.weight");
            self.call(
                "copy_gate",
                self.rows,
                1,
                &[
                    w.optional("pointer.witness.credit"),
                    w.optional("pointer.witness.trust"),
                    m.data,
                    m.scales,
                    w.vector("pointer.gate.bias"),
                    self.first,
                ],
            );
        }
        self.mv(emb, l.HIDDEN, l.LOGITS, false);
        if self.sparse_greedy() {
            let mut args = [0; 13];
            args[..3].copy_from_slice(&[self.first, l.LOGITS, 0]);
            if copy_one {
                let m = w.matrix("pointer.gate.weight");
                args[3..].copy_from_slice(&[
                    w.vector("pointer.qn.weight"),
                    w.vector("pointer.kn.weight"),
                    w.vector("pointer.log_scale"),
                    w.vector("pointer.beta1"),
                    w.vector("pointer.beta2"),
                    w.optional("pointer.witness.credit"),
                    w.optional("pointer.witness.trust"),
                    m.data,
                    m.scales,
                    w.vector("pointer.gate.bias"),
                ]);
            }
            self.call(
                "lm_part",
                c.vocab.div_ceil(512) as u32 + u32::from(copy_one),
                self.rows,
                &args,
            );
            self.call(
                if self.env.limit > 512 {
                    "greedy_long"
                } else {
                    "greedy"
                },
                self.rows,
                1,
                &[
                    w.optional("pointer.confidence"),
                    self.first,
                    u32::from(self.greedy_commit()),
                    w.vector("fences"),
                ],
            );
        } else if c.pointer_heads() > 0 {
            self.call(
                "confidence",
                self.rows,
                1,
                &[w.optional("pointer.confidence"), self.first],
            );
        }
    }
}
