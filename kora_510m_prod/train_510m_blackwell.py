"""Single-device Blackwell pretraining with exact CPU qualification and restartable updates."""

from __future__ import annotations

import argparse
import errno
import gc
import json
import os
import random
import signal
import sys
import threading
import time
import warnings
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path

if __name__ == "__main__" and ("--dry-run-budget" in sys.argv or "--mini" in sys.argv):
    for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        os.environ[key] = ""
    os.environ["OMP_NUM_THREADS"] = "2"

import numpy as np
import torch

import blackwell_flash_copydoc_ce as flash
import blackwell_triton_ops as ops
from checkpoint_510m import (Checkpoints, atomic_json, capture_rng, export_model,
                             marker, restore_rng, verified_load)
from config_510m import (BF16_RATES, BOS, CONTEXTS, CU_PER_HOUR, DUTY, GLOBAL_TOKENS,
                         Config510M, Curriculum, mini_510m)
from data_pack_510m import PackedStream, sha256_file
from eval_510m import Heldout, probes, tokenizer_bytes
from model_510m import Kora510M
from optim_510m import Optim510M, Schedule, TriSWA, optimizer_census

GIB = 1 << 30
FEATURES = ("sem_gate", "sem_pr", "depth_cone", "depth_cos")
METRICS = ("loss", "mix_nll", "base_nll", "mtp_nll", "sigreg_loss", *FEATURES)


def seed_everything(seed, device):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


def estimate_budget(config, curriculum, schedule, *, accum=2, rates=BF16_RATES,
                    requested_tokens=None, duty=DUTY, cu_per_hour=CU_PER_HOUR, frozen_target=False):
    """Build real meta tensors. Keep exact storage separate from hardware estimates."""
    if len(rates) != 3 or min(rates) <= 0 or not 0 < duty <= 1 or cu_per_hour <= 0:
        raise ValueError("Invalid throughput, duty cycle or billing assumption")
    with torch.device("meta"):
        model = Kora510M(config)
        census = model.census()
        if frozen_target:
            model.freeze_for_mtp()
        optim = optimizer_census(model)
    persistent = 4*(census["stored"] + optim["trainable"]) + optim["optimizer_matrix_bytes"]
    phases = []
    for row, rate in zip(curriculum.phases(), rates, strict=True):
        if accum < 1 or row["batch"] % accum:
            raise ValueError("Accumulation must divide all global row counts")
        ctx = row["context"]
        micro = row["batch"]//accum
        micro_tokens = micro*ctx
        flops = config.matrix_flops(ctx)
        if frozen_target:
            # The frozen path runs target features only. The draft's tied
            # output still propagates dH but computes no vocabulary dW.
            macs = flops["linear_macs"]
            macs.pop("copy_projections")
            macs.pop("lm_head")
            draft_attention = 2*config.d*(ctx+1)
            flops["copy_forward"] = 0
            flops["forward"] = 2*sum(macs.values()) + flops["attention_forward"]
            flops["train"] = (flops["forward"] + 4*macs["mtp"] + 5*draft_attention//2
                              - 2*config.vocab*config.d)
        kv = config.kv_bytes(ctx)
        hours = row["tokens"]/rate/3600/duty
        # The arena activation fit is a planning proxy, independent of exact state sizes.
        activation_fit = 0.732*micro_tokens/1024
        ce_tile = 2*config.vocab*min(micro_tokens, config.chunk_tokens)
        phases.append(dict(**row, microbatch=micro, accum=accum, kv_bf16_bytes=kv,
                           logical_flops_per_token=flops, rate_assumption=rate,
                           hours_estimate=hours, cu_estimate=hours*cu_per_hour,
                           vram_proxy_gib=persistent/GIB+activation_fit+ce_tile/GIB,
                           ce_bf16_tile_bytes=ce_tile))
    total_positions = curriculum.steps*curriculum.batch_tokens
    return dict(model=census, optimizer=optim, frozen_target=frozen_target,
                v30_dynamics=config.v30_dynamics, sigreg=config.sigreg,
                requested_tokens=requested_tokens or total_positions,
                scheduled_tokens=total_positions, steps=curriculum.steps, batch_tokens=curriculum.batch_tokens,
                wsd=dict(warmup_steps=schedule.warm_steps, last_stable_step=schedule.stable_end,
                         decay_steps=schedule.steps-schedule.stable_end, floor=schedule.floor),
                swa_mean_lag_steps=TriSWA(curriculum.steps, scale_safe=schedule.v30_dynamics).lags,
                fp32_weights_grad_optimizer_matrix_bytes=persistent,
                duty=duty, cu_per_hour=cu_per_hour, phases=phases,
                estimated_hours=sum(p["hours_estimate"] for p in phases),
                estimated_cu=sum(p["cu_estimate"] for p in phases))


def print_budget(budget):
    census = budget["model"]
    print(f'Stored {census["stored"]:,}   Active {census["active"]:,}   Inactive {census["inactive"]:,}')
    print(f'Dynamics {"kora-v3.0 (E2+E3+E4+E5)" if budget.get("v30_dynamics") else "legacy-v2.7"}'
          f'   SIGReg {budget.get("sigreg", "off")}')
    for name, count in census["by_group"].items():
        print(f"  {name:22s} {count:>15,}")
    print(f'Positions {budget["scheduled_tokens"]:,}   Requested {budget["requested_tokens"]:,}'
          f'   Steps {budget["steps"]:,}   Batch {budget["batch_tokens"]:,}')
    print("WSD", budget["wsd"], "  Tri-SWA lag", budget["swa_mean_lag_steps"])
    print("FP32 weights + gradients + optimizer matrices (bytes)",
          budget["fp32_weights_grad_optimizer_matrix_bytes"])
    print("    T    B  micro x A    steps       positions   train FLOP/tok     KV bytes    GiB*    tok/s*   hours*      CU*")
    for p in budget["phases"]:
        print(f'{p["context"]:5d} {p["batch"]:4d} {p["microbatch"]:5d} x {p["accum"]:<2d}'
              f' {p["steps"]:8,d} {p["tokens"]:15,d} {p["logical_flops_per_token"]["train"]:16,d}'
              f' {p["kv_bf16_bytes"]["total"]:12,d} {p["vram_proxy_gib"]:7.2f}'
              f' {p["rate_assumption"]:9,d} {p["hours_estimate"]:8.2f} {p["cu_estimate"]:8.2f}')
    print(f'Total estimate {budget["estimated_hours"]:.2f} hours, {budget["estimated_cu"]:.2f} CU.')
    print("* Planning assumptions only. VRAM uses the 510M BF16 activation fit and one CE tile.")
    print("KV is per lane. Logical matrix FLOPs assume a full document and exclude optimizer,")
    print("scalar operations, kernel-specific replays and optional activation checkpointing.")


def micro_step(model, x, y, weights):
    """No host data reads. The optimizer, cursor, metrics and load updates are outside capture."""
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda, cache_enabled=False):
        _, info = model(x, y, diagnostics=True)
        loss = info["main"]*weights[0] + info["draft"]*weights[1]
    loss.backward()
    with torch.no_grad():
        values = (loss.detach(), info["mix"].sum()*weights[2], info["base"].sum()*weights[2],
                  info["draft"].detach()*weights[3], info["sigreg"].detach()*weights[0])
        features = [info["geometry"][key].mean()*weights[4] for key in FEATURES]
        return (torch.stack((*values, *features)), info["moe_counts"], info["sem_counts"],
                info["sem_gate_sums"]*weights[2])


def _gradient_sample(model):
    # Stratify across every parameter, including sparse controls and expert banks.
    parts = []
    for p in model.parameters():
        if p.requires_grad:
            if p.grad is None:
                raise RuntimeError("Unused trainable parameter during graph warmup")
            g = p.grad.reshape(-1)
            parts.append(g[::max(1, g.numel()//32)][:32])
    return torch.cat(parts).float()


def _check_replay(reference, actual):
    metrics, moe, sem, sem_gates, gradient = reference
    got, routed, read, got_gates, sample = actual
    if not torch.equal(moe, routed) or not torch.equal(sem, read):
        raise RuntimeError("CUDA replay changed expert or semantic assignment counts")
    if not torch.allclose(metrics, got, rtol=2e-4, atol=2e-5):
        raise RuntimeError("CUDA replay metrics disagree with eager execution")
    if not torch.allclose(sem_gates, got_gates, rtol=2e-4, atol=2e-5):
        raise RuntimeError("CUDA replay semantic gate sums disagree with eager execution")
    if not torch.allclose(gradient, sample, rtol=1e-3, atol=1e-5):
        raise RuntimeError("CUDA replay gradients disagree with eager execution")


class CapturedMicrobatch:
    """One graph for the live shape. Accumulate into fixed FP32 gradient buffers."""

    def __init__(self, model, batch):
        self.model = model
        dev = model.emb.weight.device
        self.inputs = tuple(torch.empty_like(t, device=dev) for t in batch)
        self.stage(batch)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=dev)
        default = torch.cuda.current_stream(dev)
        rng = capture_rng(dev)
        stream.wait_stream(default)
        try:
            with torch.cuda.stream(stream):
                # Three side-stream warmups stabilize cuBLAS/Triton/FlexAttention workspaces.
                for _ in range(3):
                    model.zero_grad(set_to_none=False)
                    micro_step(model, *self.inputs)
                model.zero_grad(set_to_none=False)
            default.wait_stream(stream)
            torch.cuda.synchronize(dev)
            # Compare a changed document boundary against eager execution so that
            # stale captured masks cannot pass a same-input smoke test.
            restore_rng(rng, dev)
            cut = self.inputs[0].size(1)//2
            self.inputs[0][:, cut].fill_(BOS)
            reference = (*micro_step(model, *self.inputs), _gradient_sample(model))
            self.stage(batch)
            model.zero_grad(set_to_none=False)
            torch.cuda.synchronize(dev)
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = micro_step(model, *self.inputs)
            default.wait_stream(stream)
            restore_rng(rng, dev)
            self.inputs[0][:, cut].fill_(BOS)
            model.zero_grad(set_to_none=False)
            self.graph.replay()
            _check_replay(reference, (*self.outputs, _gradient_sample(model)))
        finally:
            default.wait_stream(stream)
            restore_rng(rng, dev)
            model.zero_grad(set_to_none=False)

    def stage(self, batch):
        for target, src in zip(self.inputs, batch, strict=True):
            target.copy_(src, non_blocking=src.is_pinned())

    def run(self, batch):
        self.stage(batch)
        self.graph.replay()
        return self.outputs


@dataclass
class Update:
    step: int
    context: int
    valid: int
    rates: object
    metrics: torch.Tensor
    norms: torch.Tensor
    counts: torch.Tensor
    bucket_names: tuple[str, ...] = ("trunk", "control", "canon")

    def record(self):
        data = dict(zip(METRICS, self.metrics.tolist(), strict=True))
        cv = self.counts.std(-1, correction=0)/self.counts.mean(-1).clamp_min(1.)
        data.update(step=self.step, context=self.context, valid_targets=self.valid,
                    phase=self.rates.phase, wsd_factor=self.rates.factor,
                    bias_rate=self.rates.bias_rate, e2_lambda=self.rates.e2_lambda,
                    d2_control=self.rates.multiplier("control", 8.),
                    d2_canon=self.rates.multiplier("canon", 10.),
                    moe_load_cv=float(cv.mean()), moe_load_cv_max=float(cv.max()),
                    grad_norm=dict(zip(self.bucket_names, self.norms.tolist(), strict=True)))
        return data


def _clone_packed_stream(stream):
    clone = object.__new__(PackedStream)
    clone.source = stream.source
    clone.rng = random.Random()
    clone.rng.setstate(stream.rng.getstate())
    clone.window_docs = stream.window_docs
    clone.repeat = stream.repeat
    clone.shard_idx = stream.shard_idx
    clone.doc_offset = stream.doc_offset
    clone.epoch = stream.epoch
    clone.token_count = stream.token_count
    clone.pending = deque(stream.pending)
    clone.available = stream.available
    clone.read_count = stream.read_count
    clone.last_context = stream.last_context
    clone.spill_rows = stream.spill_rows
    return clone


def _stream_cursor(stream):
    return (
        stream.shard_idx, stream.doc_offset, stream.epoch, stream.token_count,
        stream.available, stream.read_count, stream.last_context, stream.spill_rows,
        len(stream.pending), stream.rng.getstate(),
    )


def _apply_packed_stream(dst, src):
    dst.rng.setstate(src.rng.getstate())
    dst.shard_idx = src.shard_idx
    dst.doc_offset = src.doc_offset
    dst.epoch = src.epoch
    dst.token_count = src.token_count
    dst.pending = src.pending
    dst.available = src.available
    dst.read_count = src.read_count
    dst.last_context = src.last_context
    dst.spill_rows = src.spill_rows


def _prepare_host_batch(stream, batch, context, accum, mtp_only, mtp_weight):
    x, y = stream.next_batch(batch, context)
    valid = y.ge(0) & y.ne(BOS)
    draft = valid & x.ne(BOS)
    draft[:, 0] = False
    v_counts = valid.view(accum, -1).sum(dim=1).tolist()
    d_counts = draft.view(accum, -1).sum(dim=1).tolist()
    total = sum(v_counts)
    aux = sum(d_counts)
    if not total or (mtp_only and not aux):
        raise ValueError("Batch has no supervised targets")
    weight = 1.0 if mtp_only else mtp_weight
    denom_aux = max(1, aux)
    factors = [
        torch.tensor([vc / total, weight * (dc / denom_aux), 1.0 / total, dc / denom_aux, 1.0 / accum])
        for vc, dc in zip(v_counts, d_counts, strict=True)
    ]
    return x, y, total, factors


class _BatchPrefetcher:
    """Single daemon worker overlapping host batch packing with GPU execution."""

    def __init__(self):
        self._start = threading.Event()
        self._done = threading.Event()
        self._stop = False
        self._job = None
        self._res = None
        self._exc = None
        self._thread = threading.Thread(target=self._loop, name="kora-batch-prefetch", daemon=True)
        self._thread.start()

    def _loop(self):
        while True:
            self._start.wait()
            self._start.clear()
            if self._stop:
                return
            job = self._job
            self._job = None
            try:
                self._res = job()
                self._exc = None
            except BaseException as exc:
                self._res = None
                self._exc = exc
            finally:
                self._done.set()

    def submit(self, job):
        self._done.clear()
        self._job = job
        self._start.set()

    def collect(self):
        self._done.wait()
        res, exc = self._res, self._exc
        self._res = self._exc = None
        return res, exc

    def close(self):
        if not self._stop:
            self._stop = True
            self._start.set()
            self._thread.join(timeout=2.0)


class TrainingEngine:
    def __init__(self, model, opt, stream, curriculum, accum, *, use_graph=False,
                 strict_graph=False, log_event=None, prefetch=None):
        self.model, self.opt, self.stream = model, opt, stream
        self.curriculum, self.accum = curriculum, accum
        self.device = model.emb.weight.device
        if self.device.type != "cuda" and use_graph:
            raise ValueError("CUDA Graphs require CUDA")
        if use_graph and not model.c.blackwell_triton:
            raise ValueError("Capture requires the device-only expert dispatch")
        if (accum < 1 or any(curriculum.batch_tokens % (accum*t) for t in curriculum.contexts)
                or max(curriculum.contexts) > model.c.context):
            raise ValueError("Invalid microbatch, context or accumulation")
        if opt.schedule.steps != curriculum.steps or opt.schedule.batch_tokens != curriculum.batch_tokens:
            raise ValueError("Optimizer and data schedules disagree")
        self.use_graph = use_graph
        self.strict_graph = strict_graph
        self.log_event = log_event
        self.graph = self.shape = None
        self.graph_events = []
        self._pinned_shape = None
        self._pinned_slots = []
        self._pinned_events = []
        can_prefetch = isinstance(stream, PackedStream)
        self.prefetch_enabled = bool((self.device.type == "cuda" and can_prefetch)
                                     if prefetch is None else (prefetch and can_prefetch))
        self._prefetcher = _BatchPrefetcher() if self.prefetch_enabled else None
        self._prefetched = None
        if self.device.type == "cuda" and model.c.blackwell_triton and hasattr(model, "refresh_bf16_shadow"):
            model.refresh_bf16_shadow()

    def close(self):
        self._prefetched = None
        if self._prefetcher is not None:
            self._prefetcher.close()
            self._prefetcher = None

    def _emit_graph(self, action, **details):
        record = dict(action=action, **details)
        self.graph_events.append(record)
        if self.log_event is not None:
            self.log_event("cuda_graph", **record)

    def _stage_host(self, slot, x_slice, y_slice, factors):
        """Reuse pre-allocated pinned host buffers per (micro, T) shape."""
        shape = tuple(x_slice.shape)
        if self._pinned_shape != shape:
            pin = self.device.type == "cuda"
            self._pinned_shape = shape
            self._pinned_slots = [
                (torch.empty(shape, dtype=x_slice.dtype, pin_memory=pin),
                 torch.empty(shape, dtype=y_slice.dtype, pin_memory=pin),
                 torch.empty(factors.shape, dtype=factors.dtype, pin_memory=pin))
                for _ in range(self.accum)
            ]
            self._pinned_events = [None] * self.accum
        if self.device.type == "cuda" and self._pinned_events[slot] is not None:
            self._pinned_events[slot].synchronize()
        x_buf, y_buf, f_buf = self._pinned_slots[slot]
        x_buf.copy_(x_slice)
        y_buf.copy_(y_slice)
        f_buf.copy_(factors)
        return x_buf, y_buf, f_buf

    def _execute(self, batch, slot=0):
        if self.use_graph:
            target_shape = tuple(batch[0].shape)
            if self.shape != target_shape:
                prev_shape = self.shape
                self.graph = None
                self.shape = target_shape
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                action = "recapture" if prev_shape is not None else "capture"
                self._emit_graph(action, prev_shape=list(prev_shape) if prev_shape else None,
                                 new_shape=list(target_shape))
                last_exc = None
                for attempt in range(2):
                    try:
                        self.graph = CapturedMicrobatch(self.model, batch)
                        self._emit_graph("captured", shape=list(target_shape), attempt=attempt + 1)
                        last_exc = None
                        break
                    except torch.OutOfMemoryError:
                        raise
                    except RuntimeError as exc:
                        last_exc = exc
                        self.graph = None
                        self.model.zero_grad(set_to_none=True)
                        gc.collect()
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
                        if attempt == 0:
                            self._emit_graph("retry", shape=list(target_shape), error=str(exc))
                if last_exc is not None:
                    if self.strict_graph:
                        raise RuntimeError(f"Strict CUDA graph capture failed for shape {target_shape}") from last_exc
                    warnings.warn(
                        f"CUDA capture failed for shape {target_shape}; using eager Triton for this shape "
                        f"(will retry on next context transition). {last_exc}",
                        stacklevel=2,
                    )
                    self._emit_graph("fallback_eager", shape=list(target_shape), error=str(last_exc))
            if self.graph is not None:
                outputs = self.graph.run(batch)
                if self.device.type == "cuda":
                    ev = torch.cuda.Event()
                    ev.record()
                    self._pinned_events[slot] = ev
                return outputs
        outputs = micro_step(self.model, *(t.to(self.device, non_blocking=t.is_pinned()) for t in batch))
        if self.device.type == "cuda":
            ev = torch.cuda.Event()
            ev.record()
            self._pinned_events[slot] = ev
        return outputs

    def step(self):
        step = self.opt.completed + 1
        context = self.curriculum.context(step)
        batch = self.curriculum.batch_tokens // context
        cached = self._prefetched
        self._prefetched = None
        prepared = None
        if cached is not None:
            c_step, c_cursor, c_batch, c_after, c_new_shards, c_exc = cached
            if (c_step == step and isinstance(self.stream, PackedStream)
                    and _stream_cursor(self.stream) == c_cursor):
                if c_exc is not None:
                    raise c_exc
                if c_new_shards:
                    for idx, entry, digest in c_new_shards:
                        self.stream.source.hashes[idx] = digest
                        if entry is not None:
                            self.stream.source.open_files[idx] = entry
                            self.stream.source.open_files.move_to_end(idx)
                            while len(self.stream.source.open_files) > self.stream.source.max_open:
                                self.stream.source.open_files.popitem(last=False)
                _apply_packed_stream(self.stream, c_after)
                prepared = c_batch
        if prepared is None:
            prepared = _prepare_host_batch(
                self.stream, batch, context, self.accum, self.model.mtp_only, self.model.c.mtp_weight,
            )
        x, y, total, factors_list = prepared
        rates = self.opt.prepare(step)
        self.opt.zero_grad(set_to_none=not (self.use_graph and self.graph is not None))
        self.model.train()
        accum = None
        micro = batch // self.accum
        for slot, sl in enumerate(range(0, batch, micro)):
            index = slice(sl, sl + micro)
            inputs = self._stage_host(slot, x[index], y[index], factors_list[slot])
            outputs = self._execute(inputs, slot=slot)
            if accum is None:
                # The next replay writes to the same graph output addresses.
                accum = tuple(t.clone() for t in outputs)
            else:
                for dst, src in zip(accum, outputs, strict=True):
                    dst.add_(src)
        prefetch_meta = None
        if (self._prefetcher is not None and step < self.curriculum.steps
                and isinstance(self.stream, PackedStream)):
            next_step = step + 1
            next_context = self.curriculum.context(next_step)
            next_batch = self.curriculum.batch_tokens // next_context
            before_cursor = _stream_cursor(self.stream)
            before_hashes = dict(self.stream.source.hashes)
            clone = _clone_packed_stream(self.stream)
            mtp_only = self.model.mtp_only
            mtp_weight = self.model.c.mtp_weight
            accum_n = self.accum

            def _job():
                return _prepare_host_batch(clone, next_batch, next_context, accum_n, mtp_only, mtp_weight)

            self._prefetcher.submit(_job)
            prefetch_meta = (next_step, before_cursor, before_hashes, clone)
        metrics, counts, sem, sem_gates = accum
        step_ok = False
        try:
            norms = self.opt.step(rates, metrics[0], counts, sem, sem_gates=sem_gates)
            if hasattr(self.model, "refresh_bf16_shadow"):
                self.model.refresh_bf16_shadow()
            step_ok = True
        finally:
            if prefetch_meta is not None:
                next_step, before_cursor, before_hashes, clone = prefetch_meta
                res, exc = self._prefetcher.collect()
                new_shards = []
                for idx in list(self.stream.source.hashes.keys()):
                    if idx not in before_hashes:
                        digest = self.stream.source.hashes.pop(idx)
                        entry = self.stream.source.open_files.pop(idx, None)
                        new_shards.append((idx, entry, digest))
                if step_ok:
                    self._prefetched = (next_step, before_cursor, res, clone, new_shards, exc)
        return Update(step, context, total, rates, metrics, norms, counts,
                      bucket_names=tuple(self.opt.clippers.keys()))



def _numbers(value, cast):
    return tuple(cast(v) for v in value.split(","))


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dry-run-budget", action="store_true", help="Meta tensors only. No data or device discovery.")
    cli.add_argument("--budget-json", action="store_true")
    cli.add_argument("--rates", type=lambda s: _numbers(s, int), default=BF16_RATES,
                     help="Planning throughput in positions/s at 1K,2K,4K")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--mini", action="store_true", help="Small CPU test model with 128 vocabulary rows")
    cli.add_argument("--vocab", type=int, default=0, help="Optional vocabulary override (e.g. 32768 with --mini)")
    cli.add_argument("--context", type=int, default=0, help="Optional max model context override")
    cli.add_argument("--total-tokens", type=int)
    cli.add_argument("--phase-shares", type=lambda s: _numbers(s, float), default=(.5, .3, .2))
    cli.add_argument("--floor", type=float, choices=(.020, .045), default=.020)
    cli.add_argument("--accum", type=int, default=2)
    cli.add_argument("--seed", type=int, default=4829)
    cli.add_argument("--blackwell-triton", action="store_true")
    cli.add_argument("--ce-chunk", type=int, default=0,
                     help="FusedLinearCopyCE chunk tokens (0 = auto 8192 on >=70 GiB CUDA with --blackwell-triton, else 4096)")
    cli.add_argument("--no-cuda-graph", action="store_true")
    cli.add_argument("--strict-cuda-graph", action="store_true",
                     help="Fail loudly if CUDA Graph capture or context recapture fails")
    cli.add_argument("--checkpoint-blocks", action="store_true", help="Trade compute for activation memory")
    cli.add_argument("--v30-dynamics", action=argparse.BooleanOptionalAction, default=True,
                     help="Enable Kora v3.0 zero-inference-cost training dynamics (E2+E3+E4+E5). "
                          "Pass --no-v30-dynamics for legacy v2.7.")
    cli.add_argument("--enable-sigreg", choices=("off", "e2", "e2_depth", "sem", "depth", "both"),
                     nargs="?", const="both", default=None,
                     help="Defaults to e2 under --v30-dynamics and off under --no-v30-dynamics")
    cli.add_argument("--enable-mtp", action="store_true")
    cli.add_argument("--engram-layout", choices=("pass2", "historical"), default="pass2",
                     help="N2 rows per trigram/skip slice. Pass 2 uses 262144, historical uses 131072.")
    cli.add_argument("--mtp-only-from", type=Path, help="Initialize a new frozen-target run from a validated checkpoint")
    cli.add_argument("--data", type=Path, help="Directory of pretokenized uint16 .bin training shards")
    cli.add_argument("--tokenizer", type=Path, help="ByteLevel BPE tokenizer JSON")
    cli.add_argument("--window-docs", type=int, default=8192)
    cli.add_argument("--repeat", action="store_true", help="Explicitly allow another corpus pass")
    cli.add_argument("--run-dir", type=Path, default=Path("run_510m"))
    cli.add_argument("--resume", default="auto", help="auto, never or a specific checksummed step file")
    cli.add_argument("--keep", type=int, default=3)
    cli.add_argument("--save-every", type=int, default=2000)
    cli.add_argument("--save-seconds", type=float, default=900.)
    cli.add_argument("--session-seconds", type=float, default=0., help="Graceful exit at a step boundary")
    cli.add_argument("--stop-after", type=int, help="Absolute step for an early stop without changing WSD")
    cli.add_argument("--cu-limit", type=float, help="Cumulative wall-clock estimate. Frozen MTP defaults to 30 CU.")
    cli.add_argument("--log-every", type=int, default=20)
    cli.add_argument("--peak-tflops", type=float, default=480., help="Assumed dense BF16 peak for logical MFU")
    cli.add_argument("--eval-dir", type=Path, help="Directory with en, cosmo, code and wiki .bin files")
    cli.add_argument("--eval-every", type=int, default=5000)
    cli.add_argument("--eval-windows", type=int, default=8)
    cli.add_argument("--probe-dir", type=Path)
    cli.add_argument("--probe-hook", type=Path)
    cli.add_argument("--probe-every", type=int, default=20000)
    cli.add_argument("--probe-limit", type=int, default=32)
    args = cli.parse_args(argv)
    if args.mini:
        args.device = "cpu"
    if args.total_tokens is None:
        args.total_tokens = 256 if args.mini else (33_554_432 if args.mtp_only_from else 30_000_000_000)
    if args.mtp_only_from:
        args.enable_mtp = True
        if args.cu_limit is None:
            args.cu_limit = 30.
        if args.enable_sigreg not in (None, "off"):
            cli.error("SIGReg cannot update a frozen target")
        args.enable_sigreg = "off"
    elif args.enable_sigreg is None:
        args.enable_sigreg = "e2" if args.v30_dynamics else "off"
    if min(args.accum, args.total_tokens, args.keep, args.window_docs, args.log_every,
           args.save_every, args.eval_every, args.eval_windows, args.probe_limit, args.probe_every) < 1:
        cli.error("Intervals, horizon and batch settings must be positive")
    if (args.save_seconds < 0 or args.session_seconds < 0 or args.peak_tflops <= 0
            or args.ce_chunk < 0
            or (args.cu_limit is not None and args.cu_limit <= 0)
            or (args.stop_after is not None and args.stop_after < 1)):
        cli.error("Invalid time, step or compute limit")
    if not args.dry_run_budget:
        if not args.data:
            cli.error("--data is required for training")
        if args.tokenizer is None:
            here = Path(__file__).resolve().parent
            candidates = (here / "tokenizer_510m.json",
                          here.parent / "kora_data_pipeline" / "tokenizer_510m.json")
            bundled = next((p for p in candidates if p.is_file()), None)
            if not args.mini or args.vocab == 32768:
                if bundled is not None:
                    warnings.warn(
                        f"--tokenizer omitted; defaulting to bundled {bundled.name} to bind KORA2 tokenizer_sha256.",
                        stacklevel=2,
                    )
                    args.tokenizer = bundled
                else:
                    cli.error("--tokenizer is required to persist tokenizer_sha256 for KORA2 exports")
            else:
                warnings.warn(
                    "Running --mini without --tokenizer; exported checkpoints will have tokenizer_sha256=None.",
                    stacklevel=2,
                )
        if args.eval_dir and not args.tokenizer:
            cli.error("--eval-dir requires --tokenizer for byte-accurate evaluation")
        if args.device == "cpu" and not args.mini:
            cli.error("Use --mini for CPU training or --dry-run-budget for the full model")
    return args


def configuration(args):
    build = mini_510m if args.mini else Config510M
    overrides = {}
    if getattr(args, "vocab", 0):
        overrides["vocab"] = args.vocab
    if getattr(args, "context", 0):
        overrides["context"] = args.context
    c = build(enable_mtp=args.enable_mtp, sigreg=args.enable_sigreg,
              v30_dynamics=args.v30_dynamics,
              blackwell_triton=args.blackwell_triton, checkpoint_blocks=args.checkpoint_blocks,
              **overrides)
    if args.engram_layout == "historical":
        c = replace(c, tri=c.tri//2)
    batch_tokens = 64 if args.mini else GLOBAL_TOKENS
    contexts = (8, 16, 32) if args.mini else CONTEXTS
    steps = (args.total_tokens+batch_tokens-1)//batch_tokens
    plan = Curriculum(steps, batch_tokens, contexts, args.phase_shares)
    if any((batch_tokens//t) % args.accum for t in contexts):
        raise ValueError("--accum must divide the global row count in every context phase")
    return c, plan, Schedule(steps, batch_tokens, args.floor, v30_dynamics=args.v30_dynamics)


class Telemetry:
    def __init__(self, path):
        self.path = path
        if path.is_file() and path.stat().st_size:
            # Drop only an interrupted final JSON line after an ungraceful disconnect.
            with path.open("rb+") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    pos = f.tell()
                    while pos:
                        start = max(0, pos-65536)
                        f.seek(start)
                        idx = f.read(pos-start).rfind(b"\n")
                        if idx >= 0:
                            pos = start+idx+1
                            break
                        pos = start
                    f.truncate(pos)

    def log(self, event, **data):
        line = json.dumps(dict(event=event, time_unix=time.time(), **data), allow_nan=False)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line+"\n")
        print(line, flush=True)


class RunLock:
    """Process-scoped advisory lock. The operating system releases it on preemption."""

    def __init__(self, directory):
        self.directory = directory

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.handle = (self.directory/".writer.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.ENOSYS, errno.ENOTSUP):
                warnings.warn("Mount does not support advisory locking. Ensure this is the only writer.")
                return self
            self.handle.close()
            raise RuntimeError(f"Cannot acquire single-writer lock for {self.directory}") from exc
        return self

    def __exit__(self, *exc):
        self.handle.close()


def _load_target(path, model, tokenizer_hash):
    """Boot a new draft stage from a published export or a raw optimizer checkpoint."""
    if path.name.startswith("step-"):
        state = verified_load(path)
        source = state["model"]
        source_config = state["contract"]["model"]
        source_hash = state["contract"]["tokenizer_sha256"]
    else:
        manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if sha256_file(path) != manifest["sha256"]:
            raise ValueError("Frozen-target export checksum mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True)
        source = state["weights"]
        source_config = state["meta"]["config"]
        source_hash = state["meta"]["tokenizer_sha256"]
    expected = model.export_metadata()["config"]
    for key, value in expected.items():
        if key != "enable_mtp" and source_config.get(key) != value:
            raise ValueError(f"Incompatible frozen target setting {key}")
    if tokenizer_hash != source_hash:
        raise ValueError("Target tokenizer mismatch")
    missing, extra = model.load_state_dict(source, strict=False)
    if extra or any(not (n.startswith("mtp.") or n.endswith((".ema", ".ema1", ".ema2"))) for n in missing):
        raise ValueError(f"Incomplete frozen target. Missing {missing}, unexpected {extra}")


def _launch(args, c, plan, schedule, device, budget, started, stop):
    directory = args.run_dir
    store = Checkpoints(directory/"checkpoints", args.keep)
    log = Telemetry(directory/"telemetry.jsonl")
    tokenizer_hash = sha256_file(args.tokenizer) if args.tokenizer else None
    table = tokenizer_bytes(args.tokenizer, c.vocab) if args.tokenizer else None
    validation = (Heldout(args.eval_dir, table, context=plan.contexts[-1], windows=args.eval_windows)
                  if args.eval_dir else None)
    stream = PackedStream(args.data, vocab=c.vocab, seed=args.seed, window_docs=args.window_docs,
                          repeat=args.repeat)
    if args.eval_dir:
        heldout_paths = {p.resolve() for p in args.eval_dir.glob("*.bin")}
        if any(p.resolve() in heldout_paths for p in stream.source.files):
            raise ValueError("Training and held-out shards must be separate")
    seed_everything(args.seed, device)
    model = Kora510M(c)
    frozen_hash = None
    if args.mtp_only_from:
        frozen_hash = sha256_file(args.mtp_only_from)
        if args.resume == "never" or (args.resume == "auto" and not store.candidates()):
            _load_target(args.mtp_only_from, model, tokenizer_hash)
        model.freeze_for_mtp()
    model.to(device)
    if args.ce_chunk > 0:
        model.ce.chunk = args.ce_chunk
        model.ce.auto_chunk = False
    elif args.blackwell_triton and device.type == "cuda":
        if torch.cuda.get_device_properties(device).total_memory >= 70 * GIB:
            model.ce.chunk = 8192
    if hasattr(model, "refresh_bf16_shadow"):
        model.refresh_bf16_shadow()
    opt = Optim510M(model, schedule)
    use_graph = device.type == "cuda" and args.blackwell_triton and not args.no_cuda_graph
    contract = dict(model=asdict(c), plan=asdict(plan), schedule=asdict(schedule), seed=args.seed,
                    tokenizer_sha256=tokenizer_hash, frozen_target_sha256=frozen_hash,
                    requested_tokens=args.total_tokens, accum=args.accum, device=device.type,
                    graph_requested=use_graph, optimizer_version=1,
                    shards=stream.source.manifest, window_docs=args.window_docs, repeat=args.repeat)
    restored = store.restore(model, opt, stream, contract, args.resume)
    if hasattr(model, "refresh_bf16_shadow"):
        model.refresh_bf16_shadow()
    elapsed_before = restored["elapsed"] if restored else 0.
    if args.stop_after is not None and args.stop_after < opt.completed:
        raise ValueError("The requested stop precedes the restored update")
    engine = TrainingEngine(model, opt, stream, plan, args.accum, use_graph=use_graph,
                            strict_graph=args.strict_cuda_graph, log_event=log.log)
    atomic_json(directory/"run.json", dict(contract=contract, budget=budget, torch=str(torch.__version__)))
    log.log("resume" if restored else "start", step=opt.completed, tokens=stream.token_count,
            restored=restored, rejected=store.rejected, graph_requested=use_graph,
            device=device.type, mtp_only=model.mtp_only, v30_dynamics=c.v30_dynamics,
            sigreg=c.sigreg)

    def elapsed():
        return elapsed_before + time.monotonic()-started

    def save(boundary=None):
        path = store.save(model, opt, stream, contract, elapsed=elapsed(), boundary=boundary)
        log.log("checkpoint", file=path.name, step=opt.completed, tokens=stream.token_count,
                boundary=boundary)
        return time.monotonic()

    def stopping():
        return (stop[0] or (args.stop_after is not None and opt.completed >= args.stop_after)
                or (args.session_seconds > 0 and time.monotonic()-started >= args.session_seconds)
                or (args.cu_limit is not None and device.type == "cuda"
                    and elapsed()*CU_PER_HOUR/3600 >= args.cu_limit))

    last_save = time.monotonic()
    prev_step = opt.completed
    last_saved_step = opt.completed
    perf_start = time.perf_counter()
    try:
        while opt.completed < plan.steps and not stopping():
            try:
                result = engine.step()
            except StopIteration as exc:
                if opt.completed > last_saved_step:
                    save()
                raise RuntimeError("Training shards exhausted before the planned token budget") from exc
            step, tokens = result.step, stream.token_count
            finished = step == plan.steps
            boundary = ("predecay" if step == schedule.stable_end and not finished else
                        "context" if step in plan.boundaries[:-1] and not finished else None)
            due = (step % args.save_every == 0 or marker(tokens, plan.batch_tokens) != "rolling"
                   or (args.save_seconds > 0 and time.monotonic()-last_save >= args.save_seconds)
                   or boundary is not None or finished or stopping())
            evaluate = validation and step % args.eval_every == 0 and not finished
            probe = ((args.probe_dir or args.probe_hook) and (step % args.probe_every == 0 or finished))
            report = step == 1 or step % args.log_every == 0 or due or evaluate or probe
            if report:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                duration = time.perf_counter()-perf_start
                rate = (step-prev_step)*plan.batch_tokens/max(1e-9, duration)
                logical = c.matrix_flops(result.context)["train"]
                peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
                record = result.record()
                if model.mtp_only:
                    record.update(mix_nll=None, base_nll=None)
                log.log("train", **record, tokens=tokens, tokens_per_second=rate,
                        epoch=stream.epoch, optimizer_steps_per_second=rate/plan.batch_tokens,
                        mfu=(rate*logical/(args.peak_tflops*1e12)
                             if device.type == "cuda" and not model.mtp_only else None),
                        peak_vram_bytes=peak, clip_firing=opt.clip_report(), graph_active=engine.graph is not None,
                        cu_estimate=elapsed()*CU_PER_HOUR/3600 if device.type == "cuda" else 0.)
                prev_step = step
            if due:
                last_save = save(boundary)
                last_saved_step = step
            if evaluate:
                log.log("eval", step=step, **validation(model))
            if probe:
                scores = probes(model, args.probe_dir, hook=args.probe_hook, step=step, limit=args.probe_limit)
                log.log("probes", step=step, scores=scores)
            if report:
                perf_start = time.perf_counter()
        if opt.completed < plan.steps:
            if opt.completed > last_saved_step:
                save()
            log.log("paused", step=opt.completed, tokens=stream.token_count)
            return
        if validation:
            evals = []

            def score():
                evaluation = validation(model)
                evals.append(evaluation)
                return evaluation["mix_bpb"]

            def publish(choice):
                export_model(directory, model, tokenizer_hash, opt.completed, choice)

            selection = opt.swa.evaluate_and_gate(model, score, publish)
            log.log("selection", step=opt.completed, **selection, evaluations=evals)
        else:
            export_model(directory, model, tokenizer_hash, opt.completed, "raw")
            log.log("selection", candidate="raw", accepted=False, reason="no held-out set")
        log.log("complete", step=opt.completed, tokens=stream.token_count, elapsed_seconds=elapsed())
    finally:
        engine.close()
        stream.source.close()


def main(argv=None):
    started = time.monotonic()
    args = arguments(argv)
    if args.device == "cpu" or args.dry_run_budget:
        torch.set_num_threads(2)
    c, plan, schedule = configuration(args)
    budget = estimate_budget(c, plan, schedule, accum=args.accum, rates=args.rates,
                             requested_tokens=args.total_tokens, frozen_target=args.mtp_only_from is not None)
    if args.dry_run_budget:
        if args.budget_json:
            print(json.dumps(budget, indent=2))
        else:
            print_budget(budget)
        return
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --dry-run-budget for CPU-only planning.")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if args.blackwell_triton and not (ops.HAS_TRITON and flash.HAS_TRITON):
            raise RuntimeError("Missing Triton for --blackwell-triton")
        if args.blackwell_triton and torch.cuda.get_device_capability() < (8, 0):
            raise RuntimeError("Triton BF16 kernels require sm_80 or newer (A100/H100/B200/G4)")
    stop = [False]

    def request_stop(*_):
        stop[0] = True

    old = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        with RunLock(args.run_dir):
            _launch(args, c, plan, schedule, device, budget, started, stop)
    finally:
        for sig, previous in old.items():
            signal.signal(sig, previous)


if __name__ == "__main__":
    main()

