//! Explicit diagnostic transfers. None of these paths are reachable from
//! normal generation, streaming, or timed benchmark iterations.
use super::layout::{BAYES, ECHO, LANES, PREFILL, SPEC, TILE, TRACE};
use super::plan::Plan;
use super::{Gpu, Options, Request};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use wgpu::{Buffer, BufferUsages};

#[derive(Default)]
pub(crate) struct Trace {
    pub raw: Vec<Vec<f32>>,
    pub mixed: Vec<Vec<f32>>,
    pub draft: Vec<Vec<f32>>,
    pub lambda: Vec<f32>,
    pub lift: Vec<f32>,
    pub next: Vec<u32>,
    pub slots: Vec<u32>,
}

impl Gpu<'_> {
    fn download(&self, spans: &[(&Buffer, usize, usize)]) -> Result<Vec<u32>> {
        let n = spans.iter().map(|(_, _, n)| n).sum::<usize>();
        let stage = self.runtime.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("verification readback"),
            size: 4 * n as u64,
            mapped_at_creation: false,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        });
        let mut encoder = self
            .runtime
            .device
            .create_command_encoder(&Default::default());
        let mut dest = 0;
        for &(src, offset, count) in spans {
            encoder.copy_buffer_to_buffer(src, offset as u64 * 4, &stage, dest, count as u64 * 4);
            dest += count as u64 * 4;
        }
        self.runtime.queue.submit([encoder.finish()]);
        let mut result = vec![0; n];
        self.runtime.read(&stage, &mut result)?;
        Ok(result)
    }

    pub(crate) fn trace(&mut self, req: &Request) -> Result<Trace> {
        self.initialize(std::slice::from_ref(req), Options::default())?;
        let batch = self.cache.as_ref().unwrap();
        let c = self.c;
        let l = &self.layout;
        let mut trace = Trace::default();
        let mut slots = vec![Vec::new(); c.readers().len()];
        // A 51-row trace normally exercises only the ragged kernel. Also
        // allow scoring the exact one-row, verifier and tiled GEMM paths.
        let tile = std::env::var("KORA_GPU_VERIFY_TILE")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()?
            .unwrap_or(TILE);
        ensure!((1..=TILE).contains(&tile), "invalid GPU verification tile");
        for offset in (0..req.prompt.len()).step_by(tile) {
            let count = tile.min(req.prompt.len() - offset);
            let plan = self
                .planner()
                .tile(count as u32, PREFILL | TRACE, offset as u32, None);
            self.runtime.execute(batch, &plan, None)?;
            let words = self.download(&[(&batch.scratch, 0, l.stride as usize * count)])?;
            for row in bytemuck::cast_slice::<u32, f32>(&words).chunks_exact(l.stride as usize) {
                let read = |slot: u32| row[slot as usize..slot as usize + c.vocab].to_vec();
                trace.raw.push(read(l.LOGITS));
                let mut mixed = read(l.MIXED);
                if c.pointer_heads() > 0 {
                    for a in &mut mixed {
                        ensure!(a.is_finite() && *a >= 0., "invalid GPU probability");
                        *a = a.max(f32::MIN_POSITIVE).ln();
                    }
                }
                trace.mixed.push(mixed);
                if c.mtp {
                    trace.draft.push(read(l.DRAFT));
                }
                trace.next.push(row[l.META as usize + 4] as u32);
                trace.lift.push(row[l.META as usize + 11]);
                trace.lambda.push(row[l.META as usize + 12]);
                for (i, dst) in slots.iter_mut().enumerate() {
                    let start = l.SLOTS as usize + i * c.sem_heads * 4;
                    dst.extend(
                        row[start..start + c.sem_heads * 4]
                            .iter()
                            .map(|&v| v as u32),
                    );
                }
            }
        }
        trace.slots = slots.into_iter().flatten().collect();
        Ok(trace)
    }

    fn snapshot(&self, n: usize) -> Result<Vec<u32>> {
        let b = self.cache.as_ref().unwrap();
        let mut spans = vec![
            (&b.state, LANES + 5, 9), // cursor, document boundary, pending, stop, fence, evidence
            (&b.state, LANES + super::layout::HEADER, n),
            (&b.history, b.pitch * 128, self.c.d),
        ];
        if self.c.pointer_heads() != 0 {
            spans.push((&b.history, 0, n * 128));
            if self.c.witness {
                spans.push((&b.history, b.pitch * 128 + self.c.d, n));
            }
        }
        for layer in &b.kv {
            if self.runtime.kernels.tuned {
                for plane in 0..2 * self.c.kv {
                    spans.push((layer, plane * b.pitch * self.c.head(), n * self.c.head()));
                }
            } else {
                spans.push((layer, 0, 2 * self.c.width() * n));
            }
        }
        let words = self.download(&spans)?;
        ensure!(words[0] == n as u32, "GPU committed the wrong cache length");
        Ok(words)
    }

    fn audit_step(&self, plan: &Plan<'_>) -> Result<u32> {
        let mut result = [0];
        self.runtime
            .execute(self.cache.as_ref().unwrap(), plan, Some(&mut result))?;
        Ok(result[0])
    }

    fn audit_prefill(&mut self, req: &Request, flags: u32) -> Result<()> {
        self.initialize(
            std::slice::from_ref(req),
            Options {
                spec: true,
                bayes: flags & BAYES != 0,
                graph: false,
            },
        )?;
        for offset in (0..req.prompt.len()).step_by(TILE) {
            let count = TILE.min(req.prompt.len() - offset);
            let plan = self
                .planner()
                .tile(count as u32, flags | PREFILL, offset as u32, None);
            self.runtime
                .execute(self.cache.as_ref().unwrap(), &plan, None)?;
        }
        Ok(())
    }

    /// The override changes only the proposed ID, never the main verifier.
    /// Compare complete committed GPU prefixes, including draft KV and Witness,
    /// against a serial GPU run after every accepted pair and rejected BOS.
    pub(crate) fn rollback(&mut self, req: &Request, ids: &[u32], bayes: bool) -> Result<Value> {
        let flags =
            TRACE | if bayes { BAYES } else { 0 } | if req.echo_limit > 0 { ECHO } else { 0 };
        // Bound diagnostic memory independently of user-provided generation length.
        let n = ids.len().min(32);
        let mut req = req.clone();
        req.max_tokens = n;
        self.audit_prefill(&req, flags)?;
        let serial = self.planner().tile(1, flags, 0, None);
        let mut snapshots = Vec::new();
        let mut expected = Vec::new();
        let mut pos = 0;
        let mut turn = 0;
        while pos < n {
            let accept = turn % 2 == 0 && pos + 1 < n;
            let draft = if accept {
                ids[pos + 1]
            } else {
                u32::from(ids.get(pos + 1) == Some(&0))
            };
            let count = if accept { 2 } else { 1 };
            for &id in &ids[pos..pos + count] {
                ensure!(
                    self.audit_step(&serial)? == id,
                    "GPU serial rollback reference diverged"
                );
            }
            pos += count;
            snapshots.push(self.snapshot(req.prompt.len() + pos)?);
            expected.push((accept, draft, pos));
            turn += 1;
        }
        self.audit_prefill(&req, flags | SPEC)?;
        let mut pos = 0;
        let (mut accepted, mut rejected, mut rejected_bos) = (0, 0, 0);
        let mut checked = 0;
        for ((accept, draft, end), reference) in expected.into_iter().zip(snapshots) {
            let plan = self.planner().tile(2, flags | SPEC, 0, Some(draft));
            let out = self.audit_step(&plan)?;
            ensure!(
                out & 0xffff == ids[pos] && out >> 16 == if accept { draft + 1 } else { 0 },
                "wrong forced proposal decision at {pos}"
            );
            let actual = self.snapshot(req.prompt.len() + end)?;
            if let Some(i) = actual.iter().zip(&reference).position(|(a, b)| a != b) {
                anyhow::bail!(
                    "GPU transaction mismatch after token {end}, word {i}: {:#x} vs {:#x}",
                    actual[i],
                    reference[i]
                );
            }
            checked += actual.len();
            if accept {
                accepted += 1;
            } else if pos + 1 < n {
                rejected += 1;
                rejected_bos += usize::from(draft == 0);
            }
            pos = end;
        }
        ensure!(
            n < 4 || accepted > 0 && rejected > 0,
            "missing GPU rollback branch"
        );
        Ok(
            json!({"bit_exact":true, "accepted":accepted, "rejected":rejected,
            "rejected_bos":rejected_bos, "state_comparisons":turn, "words_compared":checked, "bayes":bayes}),
        )
    }
}
