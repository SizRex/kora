# Paper 18. Kora v4.5 / v5.0 master implementation and experiment roadmap

**Decision record for the next engineering session, 2026-12-28**

**Scope** Rust/Burn 0.22.1, CubeCL 0.11.4, Flex CPU, Vulkan on one RX 7900 XTX

Start with the existing **v4.0 Hybrid-Loop2** checkpoint contract. Ship each change behind an independent switch. Promote a stack only after it beats a freshly paired control at the promised cost. Keep the unmodified v3.0 and v4.0 paths available throughout.

| Phase | Question | Exit evidence |
|---|---|---|
| 0 | Can an old run continue unchanged, and can each feature be identified unambiguously? | Clean-source and fixture-backed Flex passes, exact schema, deterministic resume, CPU references |
| 1 | Is the implementation correct and fast enough to measure quality? | Extended `audit-kernels`, one-update parity, memory trace, optimized warm throughput |
| 2 | Which improvements survive equal targets and equal time? | Seven paired configurations, two seeds, separate 600-update and 900-second trials, frozen champion |
| 3 | Can the actual Flagship train at 4K and replay its own policy? | Less than 16 GiB live without rematerialization, throughput screen, matched online Dr.GRPO and held-out reward |
| 4 | Is the winning implementation safe to scale? | Real 32K-tokenizer feeder, restart and deployment proof, bounded pilot, approved cost and stop plan |

**Evidence key.** *Current* means a source or archived result listed below. *Proposed* means an implementation contract, threshold or experiment in this paper. No v4.5/v5.0 result is claimed. Names such as KDA, Gemma 4, Ouro, MiniMax-M2 and LFM2 identify design inspirations or stress questions. The definitions and gates here are specific to Kora.

Sections 1 and 2 freeze the model and persistence contract. Sections 3 through 7 are the execution order. Section 8 lists rollback actions.

Use the [benchmark protocol](../../BENCHMARK_PROTOCOL.md) for all device decisions and [Paper 12](12_arena25m_v31_v40_experiment_playbook.md) for the existing procedure. Paths in commands are relative to the crate root. All GPU examples are individual future operations requiring separate approval. This document authorizes no launch.

## 1. Release ladder and frozen controls

### 1.1 What exists today

[Configuration](../../src/config.rs), [CLI dispatch](../../src/main.rs) and [training](../../src/train.rs) distinguish a **preset** from **feature flags**. Archive records for `4829` and `9059` specify `Arena25M`, `Full`, `vstack=true`, `hybrid_deltanet=true` and `loop_core=true`. The run names, [results](../../../benchmarks/kora_rs_burn_v40_report/comparison.md) and [crate guide](../../README.md) identify two passes. These archived config files omit the pass count. Today's `TrainArgs::create_logger` includes it. Record the exact command and the printed `loop=2x` as well as the resume manifest.

| Current configuration | Stored / active parameters | Physical blocks and execution |
|---|---:|---|
| v3.0 `--preset arena25m --arch full` | 25,427,085 / 13,630,605 | 12 GQA, Top-2 of 12 x 288 at layers 2 through 9. Arena `--vstack` preserves this census. |
| **Control** adds `--vstack --hybrid-deltanet --loop-passes 2` to that base | **25,436,575 / 13,640,095** | 9 DeltaNet and 3 GQA stored. Repeat layers 3 through 8 for 18 executions. |
| Separate `--preset arena25m-v4 --arch full` | 25,370,027 / 13,180,331 | Mod-64 widths, 64 x 64 experts and six routed sites. Exclude from the control. |
| `--preset flagship510m --arch full` | 510,419,501 / 160,064,045 | 14 GQA, Top-2 of 24 x 864 at layers 2 through 13. |
| Same Flagship plus `--hybrid-deltanet --loop-passes 2` | 510,481,749 / 160,126,293 | Derived from ten scalar gate sets plus 768 loop parameters. Repeat layers 3 through 10 for 22 executions. |
| Separate `--preset flagship510m-v4 --arch full` | 529,016,607 / 163,325,727 | Different 64 x 320 expert topology. Exclude from the 510M pair. |

All indices are zero-based. `is_deltanet_layer` leaves each fourth and the last layer global. Arena globals are `{3,7,11}` and Flagship globals are `{3,7,11,13}`. [The trunk](../../src/model.rs) repeats the half-open interval `[floor(L/4), L-floor(L/4))`, shares physical weights, adds the scaled `loop_embed` cue and reuses the saved per-layer value-anchor prefix. [The cache](../../src/kv_cache.rs) keeps independent histories for repeated executions. Active parameter counts describe routing sparsity. Record executed blocks and measured work separately.

### 1.2 Proposed releases

| Tier | Opt-in contents | Compatibility boundary |
|---|---|---|
| v4.0 frozen | Scalar per-group decay, Householder write, independent GQA, fixed passes, ordinary gains | No new option, construction order, RNG draw, tensor, manifest field or inference change on either legacy path. |
| **v4.5 Precision Hybrid** | Channel-wise KDA, shared global KV and zero-centered RMSNorm, each independent. Stage 4 gains a DeltaNet LR multiplier and a replay monitor. | `--hybrid-deltanet` continues to select scalar decay unless explicitly extended. Retain the original GQA and fixed-loop paths. Stage 4 controls never change a pretraining checkpoint. |
| **v5.0 Adaptive Lean** | Adaptive Loop2/3 and a separately pruned Full model. Optional PLE-Engram, NoPE/YaRN and offline Top-K supervision enter one at a time. | `--lean-v5` expands only to the two removal controls. It does not turn on adaptive depth or import the entire v4.5 tier. F freezes the exact accepted subset. |

All new switches below are **proposals absent from the current parsers**. Use only the present-day command blocks until a build has passed the relevant contracts. In particular, `--arch trunk` drops other components and cannot isolate SemBank. `--distill` in the post-training parser is a draft-training option. It cannot consume a Top-K teacher file.

### 1.3 Numerical contracts to freeze before coding

1. **KDA.** Use the [current DeltaNet reference](../../src/kernels_deltanet.rs) layout `S[dv,dk]`. Replace the scalar decay by `a[b,t,g,dk] = sigmoid(Wa z + ba)`. For a reset set `P=0`, otherwise `P=S_prev diag(a)`. Then `u=beta (v-Pk)`, `S=P+u k^T`, `y_h=S q_h` for each associated query head. Keep the current SiLU and L2-normalized Q/K and `beta=2 sigmoid(Wb z - ln(3))`. Use [Paper 13](13_kimi_kda_channelwise_deltanet_cubecl.md) linear rank 32 for the tournament. Factor `Wa` into a uniform down projection and zero up projection, with one flattened channel bias. Initialize channel j in every group with half-life `2 * 512^(j/(H-1))` via a logit of the corresponding retention. Broadcast the existing group prior only in the scalar-equivalence fixture. Keep FP32 gates, recurrence and adjoints, division-free segmented products, `CHUNK=32`, zero-atomic backward and a **design target** of at most 16 KiB LDS per workgroup against the source's 32 KiB device ceiling. A scalar WY decay product cannot represent unequal channel decays. Compare the tiled scan against the sequential recurrence before optimizing it. For upstream state adjoint `D` including readout, `dP=D-beta (Dk) k^T` and `da_j=sum_i dP_ij S_prev,ij`. Both incoming-state and decay derivatives are exactly zero at reset. Include the query, key, value and beta paths.
2. **Shared global KV.** Use [Paper 15, Option A2](15_global_layer_kv_compression_shared_mla_yarn.md) with two banks. Let `a` be the original visit and `b` the repeat. Arena visits `(3a,7a,3b,7b,11)` read `(3a,7a,3a,7a,7a)`. Flagship appends visit 13 reading 7a. Additional passes read the same first-visit owners. The first visits at 3 and 7 each append once per new row. Readers consume normalized, position-transformed K and already depth-mixed V. Keep private Q, Q norm, output gate, output projection, hidden routing, convolutions and independent recurrent histories. Freeze unused upper KV, K-norm and value-mix parameters for this first ablation. Sum each read's gradient into the donor in fixed order, including anchor publications. No second rotation, second V mix, second append or cross-document read. Reject missing, later, cyclic or position-incompatible sources. Use a Mini-derived fixture with enough layers for the map.
3. **Zero-centered RMSNorm.** For block pre/post, attention Q/K, final and semantic `RmsNorm` modules use `(1 + delta) * x / sqrt(mean(x^2) + 1e-5)` with FP32 reduction and zero initialization. The folded Arena post-norm tail stays at gain one. Leave unit-only norms, custom pointer weights and V2 `read_w` unchanged. Preserve the current `scalar` optimizer group, multiplier 1.0 and zero weight decay. This gives no exact-arithmetic decay advantage. Measure rounding and stability before assigning a benefit. An explicit import may compute `delta=gamma-1` and check reconstructed outputs. Do not silently reinterpret legacy gains or carry optimizer moments across a conversion.
4. **Ouro-style depth.** Use [Paper 14](14_ouro_adaptive_early_exit_loop_core.md) P2. A shared FP32 RMS gain and scalar head read the causal core-end stream `0.6*s0 + 0.4*s1` after each nonterminal pass. For `p<P` set `h_p=sigmoid(w^T RMS(x_p)+b)`, force `h_P=1` and use `q_p=h_p product_{j<p}(1-h_j)`. For dense training fork the shared tail and pointer per depth, take expected per-row Copy-CE `sum_p q_p loss_p`, add `beta * KL(q || Uniform(1..P))` over valid rows and account for E2 once. Keep both residual streams intact. Zero logits initialize Loop2 evenly. Hard inference exits at the first cumulative mass at least the threshold, with threshold 1 forcing full depth. Record entropy, depth histogram, mean depth and **actual** executed work.

   For an early exit use Paper 14's Carry rule. The dense masked oracle and packed hard path both advance each skipped visit's Canon histories and recurrent write using the deepest executed write inputs. For private GQA append its carried, already transformed K/V exactly once. With A2, a reader references the first visit's bank and never writes. Skip inactive queries, readout and FFN/MoE, then run one tail. Route gradients from later reads to the selected write. Clear state at BOS and rebuild after eviction. A mask alone earns no speed credit. Score the hard policy separately from the training objective.
5. **Lean.** Keep Full, V_Stack when selected, routed experts, depth routing, SkipHashEngram, DualCopyDoc and Witness. First measure E2 removal with all readers present. Next remove the bank, readers, associated routing state, EMA and E2. Reject `--sem-2d-balance` without readers. `KoraSchedule` currently receives `cfg.enable_e2_sigreg` as `v30_dynamics`. Decouple the E2 loss toggle from [optimizer dynamics](../../src/optim_kora.rs), clipping, taper and SWA scheduling before calling this an isolated ablation. Keep unrelated update rules identical.
6. **Optional branches.** Use [Paper 17's three-site PLE](17_v50_edge_co_design_ple_distillation_vs_lfm2_qwen35_gemma4.md) only after the Lean vote. Pack three token-indexed slices, one per former reader, at width 32 on Arena and 256 on Flagship. Retain the former reader indices as PLE sites before clearing `readers`. Apply each site's sigmoid gate, RMS-scaled projection and two stream scales after hidden routing and any same-site Engram injection, once per physical site. Measure PLE in isolation from hash compression. Paper 17's compressed mod-64 topology has its own separate census. For the position experiment use NoPE on the L7 family (7 and 11 on Arena, plus 13 on Flagship). The L3 family retains [split-half pRoPE](../../src/layers.rs). A YaRN trial scales only rotating groups. Freeze the original context, frequency ramp and attention scaling in the format contract before any extrapolation. Derive positions from document-relative indices. Distillation changes the objective only and has its own Phase 4 gate.

## 2. Schema, checkpoint and deployment contract

### 2.1 Preserve the exact reader and writer boundary

[`TrainArgs::manifest` and `validate_manifest`](../../src/train.rs) currently write the following **30** names in this order. The groups below also describe the accepted historical boundaries.

| Keys through | Additional keys in writer order |
|---|---|
| 6 | `completed_step`, `schedule_steps`, `optim_mode`, `has_optim`, `cursor_file`, `seed` |
| 20 | `preset`, `arch`, `vstack`, `curriculum`, `batch`, `accum`, `seq_len`, `precision`, `lr`, `zclip4`, `tri_swa`, `schedule`, `data`, `normalized_1gib` |
| 24 | `polar_express`, `power_ema`, `mhc_ortho`, `bounded_relu2` |
| 25 | `fine_moe_top4` |
| 30 | `hybrid_deltanet`, `loop_core`, `loop_passes`, `mtp_weight`, `sem_2d_balance` |

The reader checks supplied values, rejects unknown and duplicate keys, trailing input and incomplete sets. Six keys are for flat legacy state only. The flat path also warns when there is no manifest. Preserve these narrow cases for legacy requests only. A 20-key state requires default later options, 24 also requires Top-4 off, and 25 requires all five v4.0 defaults. Keep the 30-key bytes and order when all extensions are off. Keep effective loop count and the current distinction between stored argument flags and preset-derived defaults. `steps` is an absolute invocation endpoint. `schedule_steps` is the shared horizon. Require `completed_step <= steps <= schedule_steps`, matching optimizer, seed, cursor and geometry.

**Proposed exact sets.** Append complete groups, using exact key-set equality after parsing. Simply accepting any 30 known keys would create a hole once the vocabulary grows.

| Form | Exact additional keys | Selection rule |
|---|---|---|
| v4.5, 34 total | `schema_version` = 45, `deltanet_kda_projection`, `shared_global_kv`, `zero_centered_rms` | KDA rank32 or at least one boolean enabled, with no v5.0 change. |
| v5.0, 49 total | All 34 with `schema_version` = 50, then `loop_policy_version`, `loop_exit_mode`, `loop_write_policy`, `loop_prior_beta`, `loop_prior_tau`, `loop_exit_threshold`, `loop_gain_margin`, `loop_soft_steps`, `loop_gate_steps`, `no_sembank`, `no_e2`, `ple_dim`, `global_nope`, `yarn_scale`, `distill_ktdl_sha256` | Any v5.0 change, even if all three v4.5 options are at default. Always write all fifteen additions. |

This integrated contract consolidates the separate Paper 13 and 14 proposals. Their isolated 31- and 39-key sketches are not deployed formats. Do not silently accept partial groups. The KDA selector is `scalar` or `rank32` in this release. The adaptive group uses policy version 1, mode `Fixed` or `Packed`, `Carry`, beta 0.05, prior ratio 1.0, threshold 0.5 and margin 0.005 nats. Fixed uses zero phase counts. Packed uses the successful-update counts specified in Section 5.2. Round-trip FP64 policy settings and derive FP32 gate values exactly once.

Use JSON booleans, integer dimensions, finite round-trip numbers and a lowercase 64-hex digest or empty string when disabled. Parse new FP32 settings back to FP32 before comparing bit patterns, canonicalize signed zero and reject NaN, infinity, overflow and out-of-range values. Test a non-exact decimal such as 0.01. Resolve aliases before serialization. No additional key for the Lean alias, local file name, Stage 4 multiplier or observed metric. Add resolved settings alongside the current run record's `loop_passes`. Reject a legacy manifest with an active extension even if every shape fits.

### 2.2 Cross-file change matrix

The following table defines **proposed** mappings. `D` is model width, `G` is `cfg.kv`, `H` is `cfg.head()`, `P` is the pass count and `R` is PLE width. In tensor names `L` expands to `weight:layers.{i}.` and `V` to `weight:depth.{i}.`. The prefix `weight:` is literal. New training flags enter `parse_train_args` and `TrainArgs` unless explicitly scoped to Stage 4. The last column names proposed required tags inside a KORA2 **v3** JSON architecture object. A dash means no new state at that boundary.

| Proposed CLI and legal value | Resolved `KoraConfig` or other owner | `state_manifest.json` | `KBIN0001` keys and PyTorch shapes | `load_pytorch_weights_strict` or earlier rejection | `KoraKvCache` | KORA2 v3 tag |
|---|---|---|---|---|---|---|
| `--deltanet-kda` | `deltanet_kda_projection=rank32` (default `scalar`) | `deltanet_kda_projection` | Replace scalar alpha and bias with `Ldelta_kda_down.weight [32,D]`, `Ldelta_kda_up.weight [G*H,32]`, `Ldelta_kda_bias [G*H]`. Keep `Ldelta_beta.weight [G,D]`. | Require Hybrid, all and only DeltaNet sites, channel count and metadata. Reject scalar gates in either wrong direction. | Same FP32 `delta_state [1,G,H,H]` per execution, column decay | `deltanet_kda_projection`, `decay_axis` |
| `--shared-global-kv` | `shared_global_kv=false` | `shared_global_kv` | Keep `Lkv.weight [2*G*H,D]`, `Lkn.weight [H]`, `Vvalue_logits` and existing `Vvalue_anchor_logits`. Freeze these at never-writing upper sites. | Require Hybrid, all original tensors, exact A2 map and writer policy. Reject identity or alternate maps. | Two first-visit `k_rot` and `v_mixed` owners, immutable consumer views | `shared_global_kv`, `kv_owner` |
| `--zero-centered-rms` | `zero_centered_rms=false` | `zero_centered_rms` | Store offsets at existing `Lpre.weight`, `Lpost.weight`, `Lqn.weight`, `Lkn.weight` and applicable `weight:semantic.{site}.{pre,read}.weight`. Final uses the v3 sentinel below. | Require the gain convention even at identical shapes. Validate `post_width(i)`. | Same buffers, same effective gains on both paths | `zero_centered_rms` |
| `--rlvr-deltanet-lr-scale S`, `0<S<=1` | `PosttrainArgs.rlvr_deltanet_lr_scale=1` only | None. Record in Stage 4 run config. | No weight change. Scale registered decay, bias and beta parameter groups. | Reject explicit use outside hybrid `train-rlvr`. Require a nonempty verified parameter set. | None | None |
| `logp_drift_max`, metric only | `Replay::checked_behavior` and Stage 4 logger | None | None | Abort on missing trace, non-finite drift or maximum at least `1e-4` before update | No persisted cache field | None |
| `--loop-adaptive` | `loop_exit_mode=Packed` (default `Fixed`) | Nine policy fields above | Keep `weight:loop_embed [D]`. Add `weight:halt_norm.weight [D]`, `weight:halt_gate.weight [1,D]` and `weight:halt_gate.bias [1]`. | Require Full Hybrid, MTP off, `P in {2,3}`, all three halt tensors and exact pass count. Reject stray heads. | Independent `loop_layers`, cumulative exit mass and depth per token, transient carried writes | `loop_exit_mode`, `loop_write_policy`, `loop_passes` |
| `--loop-prior-beta B`, finite `B>=0` | `loop_prior_beta=0.05` | `loop_prior_beta` | None | Require adaptive training and exact resume value. No weights-only dependency. | None | None, training only |
| `--loop-exit-thresh T`, `0<T<=1` | `loop_exit_threshold=0.5` | `loop_exit_threshold` | No new weight, threshold in metadata | Require adaptive mode for explicit setting. Reject policy mismatch. | Invalidate cached decisions on change | `loop_exit_threshold` |
| `--lean-v5` | Macro for `no_sembank=true` and `enable_e2_sigreg=false` | `no_sembank=true`, `no_e2=true` | Same omissions as both rows below | Compare resolved flags, forbid a partial Lean payload | Full trunk minus semantic state | Derived from `no_sembank`, no alias tag |
| `--no-sembank` | `no_sembank=false` by default. When set, clear `readers` and disable E2. | `no_sembank` and implied `no_e2` | Omit `weight:bank.*`, `weight:semantic.*` including load buffers, and `weight:sigreg.reader_gate_ema` | Reject orphan reader, bank, EMA, balance request or partial removal | No semantic reads. Preserve pointer, Canon and Engram history. | `no_sembank` |
| `--no-e2` | Existing `enable_e2_sigreg=false` when requested on Full | `no_e2` | No trainable change. Retain reader buffers and existing optional EMA while readers exist. | Check loss setting at resume. Allow inference with identical reader weights. | No change | None, training only |
| `--ple-dim R`, 0 or positive multiple of 64 up to D | `ple_dim=0` | `ple_dim` | `weight:memory.ple.weight [vocab,R]`, `weight:memory.ple_out.{s}.weight [D,R]` per static site | Require Full, exact rows including BOS, site count and width. Forbid keys at zero. | Token lookup only, no extra growing history | `ple_dim` |
| `--global-nope` | `global_nope=false` | `global_nope` | No trainable change | Require Hybrid, matching group mask and donor position policy | Skip Q/K rotation for the designated group, retain document mask | `global_nope`, `nope_layers` |
| `--yarn-scale Y`, finite `Y>=1` | `yarn_scale=1` | `yarn_scale` | No trainable change | Require a rotating global group, identical scale, original context and table rule | Rebuild position tables and invalidate rotated keys on change | `yarn_scale`, `rope_base_context`, `rope_rule` |
| `--distill-ktdl FILE` | `TrainArgs.distill_ktdl=None`, no model field | `distill_ktdl_sha256` | No teacher tensors in student weights | Validate file digest, teacher metadata and cursor alignment in training preflight. Strict model load stays unchanged. | None | None, training only |

For example, `Ldelta_kda_down.weight` at layer zero denotes `weight:layers.0.delta_kda_down.weight`. Current `weight:layers.0.delta_alpha.weight` exists only in the scalar family. `Vvalue_logits` at layer 11 denotes `weight:depth.11.value_logits`. Replace every `delta_alpha.is_some()` mixer check with a mode-aware predicate. For the first implementation bind new structural options to `ArchMode::Full`. Test invalid combinations before device initialization. Centralize resolution in [config](../../src/config.rs) so `preset_config`, `build_config`, `eval-4domain`, `estimate-vram`, `diagnose`, `serve`, `chat`, [`generate`](../../src/generate.rs) and [post-training](../../src/posttrain_cli.rs) reconstruct the same model or refuse unsupported combinations. Keep legacy `--loop-core` behavior and use unambiguous `--loop-passes 2` for new experiments. Reject duplicate or conflicting extension values.

### 2.3 Fail closed before replacing the first parameter

**Current.** [`KbinArchive`](../../src/kbin.rs) rejects bad magic, duplicate names, unsupported types, malformed sizes, truncation and trailing bytes. `load_pytorch_weights_strict` checks MoE and reader state counts, semantic geometry, unexpected `weight:loop_embed`, a DeltaNet alpha projection on a non-hybrid model, every expected FP32 shape and payload length, and the optional Rust reader EMA when present. Its shape walk uses `visit_pytorch_weights` and `pytorch_weight_shapes`. It preserves `ParamId` and transposes PyTorch linear weights on import. The existing extra-key checks are selective. Same-shape gains, Loop2 versus Loop3 and position rules cannot be inferred from legacy weights alone. Preserve PyTorch fixtures with auxiliary reference tensors.

**Proposed.** Keep `KBIN0001` framing. For any inference-changing extension require a reserved `meta:arch_v3` I32 vector and rename the mandatory final gain to `weight:final_v3.weight [D]`. Omit `weight:final.weight` in this form so an old shape walker fails even on a purely semantic change. Reserve this sentinel for changed inference only. Keep the legacy key for E2-only, distillation-only and LR-only changes. Validate both directions, including old archives loaded into new models. The vector uses this exact order, with booleans encoded as 0/1 and floating values as FP32 bit patterns in I32 words.

```text
3, layers, d, heads, kv, vocab, output_vocab, bos_id,
vstack, mhc_ortho, bounded_relu2, hybrid_deltanet, loop_passes,
deltanet_kda_projection, shared_global_kv, zero_centered_rms,
loop_exit_mode, loop_exit_threshold_bits, no_sembank, ple_dim,
global_nope, yarn_scale_bits, rope_base_context, rope_rule,
kv_owner[0..layers), nope_mask[0..layers)
```

Length is `24 + 2*layers`. Encode scalar and rank32 as 0 and 1, Fixed and Packed as 0 and 1. For Packed also require Paper 14's `meta:loop_policy_v1` I32 `[1,P,0]` (Carry) and `meta:loop_exit_threshold` FP32 `[1]` equal to the threshold word. Reject disagreement, unexpected metadata on Fixed, and unsupported variants. Use -1 for a recurrent layer and the source layer for a global. With sharing off each visit writes private buffers. With A2, resolve every read to the first visit of the named source. Use a zero NoPE mask on recurrent layers. Rule 0 keeps current pRoPE, rule 1 denotes the frozen scaled variant. Set base context to zero when no scaling is active, otherwise bind the training reference context, independent of serving capacity. For rule 1 start with a 4,096-position reference and scale 2 only after the unscaled control passes. Follow Paper 15's wide-frequency P4 trial with `j=4i` for the first eight physical pairs (`i=0..7`) at H=64 and identity on the rest. For `f_j=theta^(-2j/H)` set `r=clamp((4096*f_j/(2*pi)-1)/31,0,1)` and `f'_j=f_j*(r+(1-r)/Y)`. Leave attention temperature unchanged. Compare to the same wide-frequency oracle at `Y=1` before attributing any gain to scaling. The unextended default remains rule 0. Changing this rule requires a new identifier.

Compare the vector and resolved shapes before mutating weights, loads or optimizer state. Require exact reserved metadata and extended `weight:` key sets, including the EMA policy. Reject mixed sentinels, duplicate writers, wrong pass counts, non-finite extended payloads and stray extension keys in old models. Pass metadata through snapshots, streaming writes, strict imports and candidate installation. Keep integer metadata out of gradient, SWA, Power-EMA and quantization arithmetic. Test unchanged parameter IDs and an unchanged pre-load snapshot on every negative case. No automatic migration from an old optimizer into a changed graph.

**Publication.** Preserve `current_state.json` pointing to `gen_{completed:08}_{seq}` after syncing raw `weights.kbin`, `optim.kbin` for Kora, `cursor.json` for Unique or `legacy_cursor.json` otherwise, and `state_manifest.json`. Validate pointer step, manifest, optimizer step/horizon and cursor words together. `--save-every` needs `--save-state`. Restore into a different output root with `--resume-state` and the same horizon. `--resume-ckpt` loads weights and routing buffers only. `--save-ckpt` can contain the final selected candidate, while the resumable generation must contain the matching raw model.

**Resume work required.** The current `split_horizon_resume_matches_continuous_training` checks weights, cursor and manifest bytes, then selected optimizer metadata. [Power-EMA](../../src/optim_v31.rs) has its own serialization, but `run_train` constructs fresh profiles and its stride and flush depend on the invocation endpoint. For extended runs persist all profiles, update counters, pending valid-token mass and cadence within the same atomic generation. Base cadence on the common horizon, never flush at an artificial split, and score a temporary copy at evaluation. Apply the same rule to every enabled auxiliary state. Reject unsupported resumptions for new features. Keep MTP off in this tournament. Never claim an interrupted legacy Power-EMA run reproduces an uninterrupted selection without proof.

**Deployment.** [Base export](../../src/kora2_export.rs), [draft export](../../src/kora2_posttrain_export.rs) and [inspection](../../src/tools.rs) currently target KORA2 **v2**. The base exporter explicitly refuses V_Stack. The positional `export-kora2` parser reconstructs a preset alone. Add an explicit refusal for every unrepresentable graph before writing v2. Preserve byte-identical supported v2 exports. Proposed v3 keeps the KORA2 magic, uses binary and JSON version 3 together, checks payload SHA-256, per-tensor CRC and shape/offset boundaries, requires the architecture tags above plus the existing topology and stack flags, and refuses unknown required tags. For the [Paper 17](17_v50_edge_co_design_ple_distillation_vs_lfm2_qwen35_gemma4.md) container reserve a distinct integrated plan alongside its `edge1` example. Require architecture `kora-edge-v3`, a visit-indexed source map derived from the training vector, `skip=carry_writes` for Packed, `mixer=kda32` on rank-32 sites and `norm=effective_gain`. Project KBIN down/up and bias to `layers.{i}.delta_alpha_in.weight`, `layers.{i}.delta_alpha_out.weight` and `layers.{i}.delta_alpha_bias`. Map halt tensors to `loop.halt_norm.weight`, `loop.halt.weight` and `loop.halt.bias`. Fold centered offsets once, map the sentinel to `final.weight`, and omit the dormant upper KV and value-mix tensors from inference. The centering tag records training origin only. Reject incompatible `edge1` semantics. Check a matching [native reader](../../../kora_rs_v27/src/format.rs) and native forward implementation independently. Until both understand v3, retain extended KBIN within Burn and block native promotion. A successful integrity check alone does not establish semantic parity.

## 3. Phase 0. CPU engineering and audit plan

### 3.1 File ownership for 2026-12-28

Four work lanes, one writer per file. The coordinator owns integration. Other lanes send interface requests to the owner instead of editing shared code. Every participant uses **0% GPU**. This is a proposed allocation for the next session. No agent needs a device to implement a CubeCL kernel or a Flex oracle.

| Wave and barrier | Coordinator, interfaces and trainer | CPU A, numerical kernels | CPU B, model and decoding | CPU C, persistence and post-training |
|---|---|---|---|---|
| 0A, freeze signatures | `src/config.rs`, `src/main.rs`, `src/train.rs`. Publish canonical flags, map, counts and audit hooks. | `src/kernels_deltanet.rs`. Specify scalar broadcast and channel reference tensors. | `src/model.rs`, `src/layers.rs`. Freeze donor lifetime, loop outputs and norm API. | `src/kbin.rs`, `src/optim_kora.rs`. Freeze keys, optimizer roles and strict negatives. |
| 0B, v4.5 only | Same files plus `src/telemetry.rs` and `src/eval.rs`. Implement 34-key reader/writer, run config and precise Prod logging. | Add KDA forward/backward in the same file. Own `src/kernels.rs` and `src/kernels_flash.rs` for norm and donor-gradient parity. | Same files plus `src/kv_cache.rs`, `src/generate.rs`. Implement both forward paths, state ownership, prefix replay and ordered router events in `src/moe.rs`. | Same files plus `src/posttrain_cli.rs` and `src/posttrain.rs`. Implement metadata, scale after post-train role conversion, ordered route trace and abort logging. |
| 0C, v5.0 after 0B Flex pass | Add 49-key contract, data identity and auxiliary loss plumbing. Own `src/data.rs` and `src/planner.rs`. | Adaptive reduction, gradients, optional `src/copy.rs` and `src/kernels_ce.rs` sparse teacher loss, no dense teacher matrix. | Implement adaptive model and cache, Lean and PLE. Own `src/memory.rs`, `src/dynamics.rs` and `src/remat.rs`. Reject unsupported replay paths. | Add optional keys, role coverage and `src/optim_v31.rs` snapshot persistence. Checkpoint candidate installation and resume negatives. |
| 0D, integration freeze | Sole writer of `tests/integration_parity.rs`, `src/bench.rs` and `src/lib.rs`. Wire audit calls in `src/main.rs`. Assemble clean-source evidence. | Finish module-local CPU parity, static LDS, bindings, tiling and fallback ledger. | Own `src/diagnostics.rs`. Reconcile live census, execution trace, cache bytes and hard policy. | Own `src/kora2_export.rs`, `src/kora2_posttrain_export.rs` and `src/tools.rs`. Preserve v2, add rejection and v3 inspection fixtures. |

At each barrier publish signatures and failure cases, merge only the listed files, then run one serialized Flex check. Resolve failures with the file owner. No whole-tree formatting by parallel writers. Only the coordinator may transfer a file after its prior writer stops. Keep changes to any external native runtime in a separate later work package. If fewer workers are available, serialize lanes without changing ownership.

### 3.2 PowerShell, current CPU commands

Run the following **during implementation**, first from an independent clean source tree without `artifacts/` and then from the fixture-backed crate. Do not remove a working fixture directory to simulate a clean clone. Visibility variables do not disable Vulkan. Use only CPU subcommands in this shell. The test target names and serialized invocation follow the [crate guide](../../README.md) and [integration suite](../../tests/integration_parity.rs).

```powershell
$ErrorActionPreference = 'Stop'
$env:HIP_VISIBLE_DEVICES = ''
$env:ROCR_VISIBLE_DEVICES = ''
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
function Assert-Kora18Exit {
    if ($LASTEXITCODE -ne 0) { throw "Native exit $LASTEXITCODE" }
}
Test-Path -LiteralPath 'artifacts' -PathType Container
cargo test --release --lib -- --test-threads=1
Assert-Kora18Exit
cargo test --release --test integration_parity -- --test-threads=1
Assert-Kora18Exit
cargo build --release
Assert-Kora18Exit
$exe = (Resolve-Path -LiteralPath 'target/release/kora-rs-burn.exe').Path
Get-FileHash -LiteralPath $exe -Algorithm SHA256 | Select-Object Hash
& $exe audit
Assert-Kora18Exit
& $exe audit-posttrain
Assert-Kora18Exit
& $exe audit-posttrain-cli
Assert-Kora18Exit
```

In the fixture-backed crate require all five nonempty inputs, no skipped parity checks and a warning-free build. Fixture-free success and PyTorch parity are separate requirements.

```powershell
foreach ($file in 'mini_510m_ref.kbin','mini_510m_optim2_ref.kbin','mini_510m_step1_debug.kbin',
                   'mini_vstack_ref.kbin','mini_koraflash_ref.kbin') {
    if ((Get-Item -LiteralPath "artifacts/$file").Length -le 0) { throw $file }
}
& $exe parity
Assert-Kora18Exit
& $exe optim-parity
Assert-Kora18Exit
& $exe vstack-parity
Assert-Kora18Exit
& $exe koraflash-parity
Assert-Kora18Exit
```

### 3.3 Invariants required before any training arm

The checklist defines **new coverage** beyond existing named tests. Run Flex first. Repeat numerical and state invariants in the extended Vulkan audit on the same fixtures, one approved process at a time. Tiny deterministic one-update or split-state fixtures are correctness checks. They do not contribute quality or throughput results.

- [ ] **Legacy path.** For v3.0 Base, V_Stack, v4.0 Hybrid, Loop2 and Loop3, assert identical initial snapshots, fixture logits, update bytes and old manifest serialization with all new options off. Assert `expected_full_counts() == model.census()` and exactly one optimizer role and gradient bucket per live parameter and no update or weight decay for dormant tensors. Include both mod-64 presets as separate controls.
- [ ] **Causality and zero leak.** Extend `edge_sequence_lengths_and_bos_patterns`, `large_moe_is_causal_and_document_local` and `cross_bos_isolation_is_exact_zero_in_fwd_and_all_five_grads`. Use lengths 1, 2, 31, 32, 33, 63, 64, 65 and 96, ragged tails, two rows, adjacent BOS and resets immediately before, at and after a chunk boundary. Alter the future and demand unchanged prefix outputs, halt decisions and ordered expert IDs. Alter only earlier documents and require exactly zero suffix difference and zero gradient into the old document with a suffix-only loss. Check the reset decay derivative, all five DeltaNet input gradients, donor reads, Canon, Engram, pointer and Witness histories.
- [ ] **Analytic and backend agreement.** Extend `chunked_wy_matches_burn_sequential_autograd_across_lengths_and_bos_patterns` and `finite_difference_verifies_all_five_analytic_gradients_including_alpha_zero_and_bos`. Test equal-channel reduction to scalar, unequal gates, zero/near-one decays, beta on both sides of one, no-reset and multi-reset tiles. Check all shared consumers against explicit donor reuse, summed donor gradients, RMS offset gradients including folded tails, and finite-difference halt gradients including the prior. Require normalized halt mass within `1e-6`, no invalid contributions, and identical hard decisions at ties.
- [ ] **Cache versus full prefix, bit for bit.** Extend `kv_cache_generate_matches_kora_generator_bit_for_bit` and `kv_cache_v4_hybrid_loop_combined_matches_full_forward`. Compare every greedy and seeded output ID, stop point, route and pass decision exactly. In a deterministic same-backend reference mode with identical operation order compare probability and copy-weight bit patterns at every prefix. Include growth, suffix reuse, prompt replacement, eviction, BOS, repeated passes and alternating early/late exits. Require identical traces on repeated runs. Current token tests use tolerances for floating values. Keep a separate numerical report for fused paths and never substitute approximate equality for the bitwise gate.
- [ ] **Atomic split.** Extend `split_horizon_resume_matches_continuous_training` and `optim510m_cosine_tri_swa_scaler_full_resume_bit_exact`. Start from the same raw snapshot. Compare 41 updates against 19 plus resume to absolute 41 at common horizon 100, crossing the 20-update averaging boundary. For Packed repeat at horizon 600 around steps 60 and 90. Exercise a late split inside the SWA window as well. Exercise dropout, E2, scaler, SWA, pending EMA mass, loads and both cursor families. Compare raw weights, complete deterministically ordered optimizer file, auxiliary states, cursor, manifest and final selected weight bytes within each backend. Exclude generation names, elapsed times and logs. Reject partial publication, wrong seed, horizon, pass count, donor map, feature, teacher hash or cursor before the first write.
- [ ] **Negative and clean-source suite.** Extend `manifest_binds_training_geometry_and_dynamics`, `atomic_manifest_rejects_incomplete_or_incompatible_state` and `vstack_requires_every_extension_before_loading_weights`. Delete, duplicate, mistype or substitute each new field and tensor independently, including swaps preserving the field count. Test both import directions, optional EMA and an interrupted publish. All new core tests must construct their data locally and execute without `artifacts/`. A skipped optional reference test supplies no positive evidence.
- [ ] **Execution coverage.** Require the same donor map, depth policy, precision, norm convention and BOS behavior in plain and packed paths, evaluation, generation, Stage 4 and any enabled rematerialization. Test repeated passes on a 64-wide head fixture. Stock Mini has width 32 per head and can take the fallback. Refuse unverified combinations before allocating the model.

## 4. Phase 1. Vulkan parity and optimization first

### 4.1 One approval, one foreground GPU process, one configuration

Use a fresh operator shell after Phase 0. Record source identity, binary SHA-256, OS, driver, power plan, adapter, environment, cache temperature and first-use compile time. Confirm device zero is the intended **discrete RX 7900 XTX, gfx1100, 24 GiB**. Verify zero competing workloads in OS GPU-engine and dedicated-memory views before **each** launch. Process names alone cannot prove this. If uncertain, stop. The helper below displays ownership and runs exactly one approved executable. The typed tag acknowledges the operator's check. It cannot grant approval.

```powershell
$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath 'target/release/kora-rs-burn.exe').Path
Get-FileHash -Algorithm SHA256 -LiteralPath $exe | Select-Object Hash
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber
Get-Item Env:CUBECL_ENVIRONMENT,Env:CUBECL_AUTOTUNE_LEVEL -ErrorAction SilentlyContinue
function Invoke-Kora18Gpu {
    param([Parameter(Mandatory)][string]$Tag, [Parameter(Mandatory)][string[]]$Argv)
    if ($Tag -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid run tag' }
    $dir = "runs/$Tag"
    if (Test-Path -LiteralPath $dir) { throw 'Use a fresh run tag' }
    Get-CimInstance Win32_Process | Select-Object ProcessId, Name | Sort-Object Name | Out-Host
    Write-Host ($Argv -join ' ')
    if ((Read-Host "After explicit approval and an idle-card check, type $Tag") -cne $Tag) {
        throw 'Launch deferred'
    }
    New-Item -ItemType Directory -Path $dir -ErrorAction Stop | Out-Null
    & $exe @Argv 1> "$dir/stdout.txt" 2> "$dir/stderr.txt"
    $code = $LASTEXITCODE
    Get-Content -LiteralPath "$dir/stdout.txt" -Tail 15
    if ($code -ne 0) { throw "Exit $code. Inspect stderr and stop." }
}
```

Keep the memory view and live logs visible during execution, including initialization, warmup, first optimizer allocation and evaluation. Use a second CPU terminal for `Get-Content -LiteralPath "runs/<tag>/stdout.txt" -Wait` with the actual tag. Keep private command lines out of shared logs. Release the card after exit, report results and obtain fresh explicit approval even for a repeat, probe, diagnostic, decode or profile-free run. Never chain examples, queue jobs, run a second profiler process on the card or loop over arms. Stop if the user needs the card.

| Signal | Enforced stop or hold |
|---|---|
| Capability or instability | Stop on a wrong adapter, absent F16, driver fault, device loss, paging, unbounded reservation growth or uncertain ownership. |
| Allocator and OS | Stop at 18 GiB reserved for an unqualified shape. Never exceed 22 GiB (22,528 MiB) live, reserved or dedicated, or reach a lower OS budget. Maintain at least 2 GiB free. Apply the stricter Flagship limits in Phase 3. Track live, reserved, OS dedicated and shared separately. Never sum them. |
| Numerics | Start F16 scale at 256. Abort on non-finite loss, metrics or gradients, or scale reaching 1. Reject a clean comparison on any retry, including warmup, or differing attempted and effective counts on these full batches. |
| Completeness | Require successful exit, exact census, all intended updates, valid-target count, positive synchronized wall time and complete evidence. Hold a missing trace. Requalify after a code, driver, precision, shape or cache-policy change. |
| Throughput | Hold a greater than 5% regression against a matched warm reference and optimize before scaling. A speed claim requires a median improvement strictly above 5% across at least three independently approved warm runs per finalist and reference. |

### 4.2 Probe, ceiling and kernel audit

Select **one** value per approval, in the order `probe`, `bench`, `audit-kernels`. The existing [GEMM benchmark](../../src/bench.rs) probes again and times supported dtypes. Require finite positive F16 results and report the fastest observed shape. F16 support alone cannot establish WMMA use. `audit-kernels` directly selects Vulkan. It has no CPU mode or feature selector.

```powershell
$operation = 'probe'
if ($operation -notin 'probe','bench','audit-kernels') { throw 'Invalid operation' }
Invoke-Kora18Gpu -Tag "p1-$operation-r1" -Argv @($operation)
```

The current success banner covers 15 existing families including scalar DeltaNet. **A legacy green banner cannot release A through F.** Register four additional named checks in the existing command and require a nonzero exit on failure. Log actual kernel selection and fail on fallback. Compare identical inputs and cotangents against independently computed Flex references.

| New check | Fields to report, in addition to the Phase 0 invariants |
|---|---|
| KDA | Worst forward and `dq, dk, dv, da, dbeta` error by shape, final state and reset leakage, LDS bytes, bindings and dispatch count. Cover Arena `Hq/G=4/2` and Flagship `12/4` at head width 64. |
| Adaptive Loop | Both stream outputs, gate weights, survival, prior, logits and backward, fixed-depth equivalence at forced last exit, hard oracle, carried writes and dispatch counts. |
| Shared KV | Donor K/V, all independent Q gradients, donor gradient sum, owner append count, pass-local BOS isolation and unique allocation bytes. |
| Zero-centered RMSNorm | 3D/4D forward, input and gain backward, zero and nonzero offsets, small variances, full and folded widths, fused versus unfused. |

Preserve operator-specific tests. The scalar [DeltaNet verifier](../../src/kernels_deltanet.rs) uses `abs(error) <= atol + rtol*abs(reference)` with both tolerances `5e-5` for outputs and `2e-4` for gradients. Use these as outer limits for the KDA scan. On small well-conditioned FP32 fixtures additionally target maximum absolute error below `1e-5` and below `2e-3` for mixed F16 with FP32 reductions. Use the tighter applicable bound. All discrete isolation and bitwise tests remain exact. Qualify new PLE, position or teacher kernels before enabling them.

### 4.3 Short profiles before the first 600-step run

Use the [Opt 12/13 table](../../README.md) to identify regressions worth investigating. The figures below are **archived references with distinct workloads**. Rebuild local controls with the same binary as each candidate.

| Historical reference | Arena25M | Flagship 4K |
|---|---|---|
| Opt 12 | Full synthetic 97,613 pre-E2 and 89,099 E2-active tok/s. Real V_Stack 76,712 and 73,307 E2-active. | 17,497 tok/s at accumulation 4 profiled, 20,494 peak at 8, 14.22 GiB live reference |
| Opt 13 | Full synthetic 92,776 peak and 86,124 average. Real V_Stack 72,410 peak and 71,421 average. | 16,447 tok/s at 4 and 19,150 at 8, 13.80 GiB live reference |
| v4.0 | Real Hybrid-Loop2, 45,513 and 44,824 tok/s at the **600-step** settings | Single-pass Hybrid at accumulation 4, 14,202 tok/s and 14.19 GiB live without `--grad-ckpt` |

**Current profile template.** Select a single case. First qualify any unknown footprint at microbatch one, then request eight only after inspection. Keep geometry fixed within the comparison. Use Base, V_Stack, Hybrid-Loop2 and then one approved change at a time. The `$extra` array starts empty. After implementation take one row from Section 5.2 on top of `control` and change the tag. A synthetic profile cannot establish a real-data rate.

```powershell
$case = 'control'
$micro = 1
$withProfile = $true
$extra = @()
$variant = 'legacy'
$rep = 1
if ($micro -notin 1,8 -or $case -notin 'base','stack','control') { throw 'Unknown shape' }
$archFlags = @()
if ($case -ne 'base') { $archFlags += '--vstack' }
if ($case -eq 'control') { $archFlags += @('--hybrid-deltanet','--loop-passes','2') }
$timing = @('--steps','40','--warmup','10')
if ($withProfile) { $timing = @('--steps','12','--warmup','3','--profile') }
$tag = "p1-$case-$variant-b$micro-profile$withProfile-r$rep"
$call = @('train','--device','vulkan','--preset','arena25m','--arch','full',
          '--optim','kora','--precision','f16','--loss-scale','256','--seed','4829',
          '--data','synthetic','--schedule','cosine','--batch',"$micro",'--accum','4',
          '--seq','1024','--ce-chunk','512','--tasks-max','32','--val-batches','0',
          '--log-dir',"runs/$tag",'--run-name',$tag) + $archFlags + $extra + $timing
Invoke-Kora18Gpu -Tag $tag -Argv $call
```

At microbatch eight the 12/3 run measures 294,912 nominal positions. For a sustained run set `$withProfile=$false` under new approval. The 40/10 run measures 983,040 nominal positions with six five-update windows. Inspect actual valid counts. The current throughput numerator is `effective_tokens`, whereas attempted tokens count submitted positions, including retries. Treat any discrepancy as a diagnostic before comparing rates. Record `effective_tokens / wall_s` from one synchronization boundary to the next. Never average logged token rates to reconstruct this number. In the 600-step configuration also run the short **real-data** variant below before scaling.

1. Record `Data+Layout`, `Fwd+CopyCE`, `Bwd+Accum` and `Optim+Commit` in milliseconds per step. Record AMP, retries, peak sample count and window range. Exclude first-use compilation and autotuning from warm comparisons.
2. If data/layout exceeds 10% of summed phase time, inspect packing, token copies and cache access. If forward dominates, check Q/K layout, FP32 promotions, donor materialization and repeated reads. If backward exceeds 50%, inspect scan tiles and saved tensors. If optimizer exceeds 25%, inspect role mapping, snapshot copies and small dispatches. These are proposed investigation thresholds.
3. Change one bottleneck at a time, repeat the affected parity checks and then remeasure without profiling. Require at least 95% of the matched warm control or return to optimization. Investigate any sudden speedup accompanied by missing E2, a missing pass, skipped gradients or an altered census. Only a measured improvement over 5% earns a speed claim.

## 5. Phase 2. Arena25M two-seed tournament

### 5.1 Pin the input stream

Use the `normalized data contract`, [loader](../../src/eval.rs), [cache resolver](../../src/data.rs) and [inventory](../../src/tools.rs). The normalized 1 GiB view contains 1,073,741,824 source bytes and 263,395,946 valid targets. A 600-step trial consumes a **prefix** of that view. Exact document order is seed-dependent. Pair each treatment with its own seed's control, from the same initial stream cursor. Hash tokenizer, manifest, shards, repair and validation files. Compare to the approved inventory. The inventory command omits the level-zero replacement, so check that separately.

```powershell
$env:KORA_CACHE_DIR = (Resolve-Path -LiteralPath '../local_cache_v7').Path
$env:KORA_UNIQUE_MANIFEST = (Resolve-Path -LiteralPath '../kora_data_pipeline/cache_1gib_unique/manifest_1gib_unique.json').Path
$manifest = Get-Content -LiteralPath $env:KORA_UNIQUE_MANIFEST -Raw -Encoding UTF8 | ConvertFrom-Json
$cache = Join-Path $env:KORA_CACHE_DIR ('v1_' + $manifest.base.sha256)
$files = @($env:KORA_UNIQUE_MANIFEST, (Join-Path $cache 'tokenizer.json'))
foreach ($domain in 'en','cosmo','code','wiki') {
    $files += @((Join-Path $cache "val_$domain.u16"),(Join-Path $cache "val_$domain.u64"))
}
Get-FileHash -Algorithm SHA256 -LiteralPath $files | Select-Object Hash
$inventory = & $exe audit-corpus 1024
if ($LASTEXITCODE -ne 0 -or ($inventory -join ' ') -notmatch '1024 MiB\s+101 shards\s+0 missing\s+0 invalid') {
    throw 'Inventory failed'
}
$repair = @($manifest.shards | Where-Object { $_.level -eq 0 })
if ($repair.Count -ne 1 -or $repair[0].name -ne '0025_0_code') { throw 'Review normalized view' }
foreach ($suffix in 'u16','u64','rows.u64') {
    $path = Join-Path (Split-Path -Parent $env:KORA_UNIQUE_MANIFEST) ($repair[0].name + '.' + $suffix)
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash -ne $repair[0].sha256.$suffix) {
        throw "Replacement digest mismatch $suffix"
    }
}
```

Run the Phase 0 cache-backed suite with the same inputs. Confirm `normalized_1gib_curriculum_consumes_every_target` actually entered its body. The seed 4829 curriculum's 8,045 updates do not define the 9059 schedule. The present trials use fixed 1K context without curriculum.

### 5.2 Pre-register the arms

The table fixes two seeds **s4829 and s9059 for every row** in both budget columns. That is 28 planned cells before repetitions and optional diagnostics. Each cell needs its own approval. Complete controls first, then A, B, C, D and E. Freeze F before its evaluation. Reverse the order of paired repeats when feasible to expose thermal drift. Never substitute past results for a new control.

| Arm | Change from Control, proposed arguments shown as data | 600 updates | 900 seconds | Diagnostic and promotion route |
|---|---|---|---|---|
| Control | `--preset arena25m --arch full --vstack --hybrid-deltanet --loop-passes 2` | Both seeds | Both seeds | Reproduce old path. Investigate mean Mix drift above 0.002 versus the archive before comparisons. |
| A | `--deltanet-kda` | Both | Both | Channel-wise memory. Quality route, no extra recurrent state. |
| B | `--shared-global-kv` | Both | Both | Reuse donor KV on each pass. Memory route. |
| C | `--zero-centered-rms` | Both | Both | Same census, zero-initialized offsets. Quality route. |
| D | `--loop-adaptive --loop-prior-beta 0.05 --loop-exit-thresh 0.5` | Both | Both | Loop2 cap. Speed route or quality route plus hard-decode gain. |
| E | `--lean-v5`, exactly `--no-sembank --no-e2` | Both | Both | Remove readers and E2 only. Speed route with protected iso-token quality. |
| F | Union of the promoted A through E rows in alphabetical order | Both | Both | Combined champion. Compare to Control and the strongest eligible component. |

Arm E is the no-reinvestment experiment in [Paper 16](16_v50_wallclock_roi_pruning_and_minimax_rlvr_stability.md). Its separately widened Lean-A and Lean-B models need their own controls. For E, run the companion `--no-e2` with readers intact before attributing cost to SemBank. Compare Control to this companion for E2 and the companion to E for the bank. Standalone `--no-sembank` implies removal of its dependent regularizer. Verify it and the Lean macro resolve identically without wasting a duplicate arm. Record `delta ms/update` and `delta Mix / ms saved` only for positive savings. Mark zero or negative savings separately. Preserve DepthRoute, DualCopyDoc and all other unrelated features. For D use 60 dense expected-loss updates, 30 gate-only calibration updates, then 510 packed hard updates at 600. During calibration freeze the trunk and train only the halt head and its norm on detached per-depth evidence with the prescribed gain margin. Retain the same 60 and 30 prefix lengths in the time trial, then use packed hard for the balance. In short fixtures of fewer than 90 updates use explicit fixture counts (1 dense, 1 gate-only, then packed) and persist them. Derive these once from the schedule horizon, never from a split endpoint. Enforce the separate soft-to-hard gap below 0.001 BPB per domain after calibration. For D, log hard versus soft evaluation and latency at matched prefixes. Dense weighted execution still pays for two passes. Do not equate expected depth with training speed.

The throughput test compares per-seed ratios under identical input and timing policy. Count dense updates, calibration and packed work in D and F. F requires at least two compatible promoted components. A proposed v5.0 **Adaptive Lean** champion requires both D and E to survive composition. If either fails, retain the best qualified subset under its actual feature list and hold the v5.0 scale decision. Test PLE, position and teacher variants separately after locking the trunk. If F loses, peel back the last addition and compare the immediate parent under a new approval.

### 5.3 Arithmetic checks before spending compute

At batch one, T=4,096 and FP32 storage, count each distinct K/V allocation once and each recurrent state once. The trunk-only formula in bytes is `4 * (2*T*G*H*N_global_owners + G*H*H*N_delta_executions)`. Report actual buffer capacities as well as this analytical payload. Exclude pointer, Canon, semantic keys, allocator slack and adaptive scratch from this particular number, and list them separately in total cache memory.

| Graph | Global owners / recurrent executions | Trunk MiB at 4K |
|---|---:|---:|
| Arena all GQA / single-pass Hybrid | 12 / 0 or 3 / 9 | 48.00000 or 12.28125 |
| Arena Loop2 / A2 shared Loop2 | 5 / 13 or 2 / 13 | **20.40625 or 8.40625** |
| Flagship all GQA / single-pass Hybrid | 14 / 0 or 4 / 10 | 112.00000 or 32.62500 |
| Flagship Loop2 / A2 shared Loop2 | 6 / 16 or 2 / 16 | **49.00000 or 17.00000** |

Count KDA parameters once per stored recurrent block. Rank-32 decay adds `N_delta_stored * (32*(D+G*H)+G*H-G*(D+1))`, or 107,118 on Arena and 299,480 on Flagship. Arm A therefore expects 25,543,693 stored and 13,747,213 active. These counts use the historical `arena25m` control. Paper 13's mod-64 track is separate. Arm B preserves the stored census and leaves 65,536 + 64 + 2 + 6 = 65,608 Arena L11 parameters dormant. Report this reduction in executed parameters separately from the configuration's MoE-active count. C adds zero. D adds 513 shared parameters. E removes 544,768 bank and 299,562 reader parameters under the current V_Stack census, leaving 24,592,245 stored and 12,795,765 active. These are derived expectations for the specified designs. Verify each against the loaded model and optimizer, including F. Count pruned layers and extra activations separately from stored parameter savings.

For the shared-KV finalist, also run Paper 15's paired 4K transfer screen at Arena `2 x 4 x 4096` with 600 updates per seed after smaller-shape qualification. Use identical initial states and document windows. A 1K probe and a 4K payload calculation establish no 4K quality result. Hold on any upper paired 95% delta above +0.001 Mix, +0.002 Wiki or +0.003 Code. Keep the pointer dense and storage FP32 for the A2 vote.

### 5.4 One-cell PowerShell template

**Current supported case** is Control with the existing arguments. Begin with `short` under Phase 1, then `steady`, then `tokens` or `time` only after release. For proposed rows, substitute the exact row's argument array for `$extra` and set `$arm` only in a qualified build. The `time` setting is a calibration command until the timer below is implemented. For example, A will need `@('--deltanet-kda')`. F must use its recorded union. Do not pass proposed flags to today's executable. Preserve the seed, cache, precision, 64-window probe, candidate policy and CE chunk of 1,024 on both sides. A full-size short profile with evaluation is conditional on prior small-batch and evaluation headroom.

```powershell
$arm = 'control'
$extra = @()
$seed = 4829
$mode = 'short'
$rep = 1
$calibratedRate = 0.0
if ($seed -notin 4829,9059 -or $mode -notin 'short','steady','tokens','time') { throw 'Invalid cell' }
if ($arm -notin 'control','A','B','C','D','E','F','E2only') { throw 'Unknown arm' }
if (($arm -eq 'control') -ne ($extra.Count -eq 0)) { throw 'Check feature list' }
$steps = 600
$horizon = 600
$warm = 5
$timing = @()
if ($mode -eq 'short')  { $steps = 12; $horizon = 12; $warm = 3; $timing = @('--profile') }
if ($mode -eq 'steady') { $steps = 40; $horizon = 40; $warm = 10 }
if ($mode -eq 'time') {
    if ($calibratedRate -le 0) { throw 'Supply matched warm valid targets per second' }
    $warm = 0
    $horizon = 2048
    $steps = [int][Math]::Floor(897.5 * $calibratedRate / 32768)
    if ($steps -lt 1 -or $steps -gt $horizon) { throw 'Review the common time horizon' }
}
$tag = "p2-$arm-$mode-s$seed-r$rep"
$dir = "runs/$tag"
$call = @('train','--device','vulkan','--preset','arena25m','--arch','full','--vstack',
          '--hybrid-deltanet','--loop-passes','2','--optim','kora','--schedule','cosine',
          '--data','1gib','--normalized-1gib','--precision','f16','--loss-scale','256',
          '--batch','8','--accum','4','--seq','1024','--ce-chunk','1024','--tasks-max','32',
          '--seed',"$seed",'--steps',"$steps",'--schedule-steps',"$horizon",'--warmup',"$warm",
          '--val-batches','2','--eval-4domain','--eval-mode','probe','--eval-windows','64',
          '--eval-batch','8','--tri-swa','--power-ema','--log-dir',$dir,'--run-name',$tag,
          '--save-ckpt',"$dir/selected.kbin",'--save-state',"$dir/state") + $extra + $timing
Invoke-Kora18Gpu -Tag $tag -Argv $call
```

**Equal targets.** 8 x 4 x 1,024 = 32,768 positions per update. Require exactly 600 updates, 19,660,800 valid targets and the same packed prefix per seed. The 5 timing-warmup updates are part of training. The timed interval covers 595 updates or 19,496,960 valid targets on full batches. Require `--schedule-steps 600`, default Kora peak LR 0.0004, ZClip4, no curriculum and no rematerialization. Derive shared initial tensors from a common named snapshot or key-stable initialization and verify byte equality where semantics are identical. A changed allocation order can perturb later RNG draws even with the same seed. Initialize new tensors separately and keep the same microbatch seed schedule.

**Equal time, current calibration only.** Use a fresh run, identical warm cache policy, `--warmup 0` and common 2,048-step cosine horizon. The clock starts on synchronization before update one, after initialization and the initial probe. It includes data, training, logging and averaging through the training end sync. Report initialization, final validation, serialization and total process time separately. Both sides receive exactly **900 seconds** of training opportunity. A result can only use a fully synchronized state completed by the deadline. The current CLI accepts steps, with no deadline switch. This template checks the elapsed time after exit and cannot guarantee a 15-minute stop. Use the measured rate only to propose the endpoint. Accept the present command as a calibration observation only if the actual `summary.json.elapsed_secs` lies in **[895,900]** and the model stays frozen for the unspent remainder. A miss in either direction is HOLD. Do not score a post-deadline checkpoint, interpolate BPB, kill a writer or stretch the 600-step curve. Recalibrate under fresh approval before reading quality. The calibration row never enters the promotion table.

**Equal time, official 15-minute vote.** Require the in-process timer and commit boundary of [Paper 16, Section 12](16_v50_wallclock_roi_pruning_and_minimax_rlvr_stability.md) at **900.000 seconds**. Keep its separate 1,800-second study out of this table. Precompile both paths, perform five disposable warmups per graph, then restore initial weights, loads, moments, scaler, sampler, averaging state, RNG and data cursor. Start a monotonic clock immediately before the first fetch. Use `min(1, elapsed / 900)` for the common continuous schedule, including LR, E2 and cooldown. Bias correction and Packed phase counts use successful updates. Include setup inside each step, averaging, logging, synchronization and transactional snapshot costs. Fence each update, admit only complete commits with end time <= 900 seconds and retain the prior generation if an update overruns. Exclude overrun targets and weights, record overrun time and score after the deadline. Reject an exhausted stream or any retry. Hold all time-based votes until this harness exists. Record the clock policy and feature identity with each result. Do not resume a timed trial in progress.

For this clock trial, score **raw weights** as the primary endpoint. Some SWA snapshots may not yet exist. Report matched candidate sets only as secondary evidence. A profile-free rate and the 900-second training clock have different warmup conventions. Never use one in place of the other.

**Current CPU-side checks after one completed step-based cell or calibration.** Use variables from the exact invocation. These checks complement the hardware and correctness gates.

```powershell
$s = Get-Content -LiteralPath "$dir/summary.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$rows = @(Get-Content -LiteralPath "$dir/eval.jsonl" -Encoding UTF8 |
          ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.step -eq $steps })
$raw = @($rows | Where-Object { $_.candidate -eq 'raw' })
if ($s.steps -ne $steps -or $s.tokens_seen -ne (32768L * $steps) -or $raw.Count -ne 1) {
    throw 'Incomplete trial'
}
if ($mode -eq 'time' -and ($s.elapsed_secs -lt 895 -or $s.elapsed_secs -gt 900)) {
    throw 'HOLD. Clock miss'
}
$ptr = Get-Content -LiteralPath "$dir/state/current_state.json" -Raw | ConvertFrom-Json
$gen = Join-Path "$dir/state" $ptr.generation
$state = Get-Content -LiteralPath "$gen/state_manifest.json" -Raw | ConvertFrom-Json
if ($ptr.completed_step -ne $steps -or $state.completed_step -ne $steps -or
    $state.schedule_steps -ne $horizon -or $state.seed -ne $seed -or
    $state.loop_passes -ne 2 -or !$state.hybrid_deltanet -or !$state.normalized_1gib) {
    throw 'State and trial differ'
}
$s | Select-Object steps,tokens_seen,elapsed_secs,avg_tok_per_sec,final_bpb
$rows | Select-Object candidate,mix_bpb,en_bpb,cosmo_bpb,code_bpb,wiki_bpb
Get-FileHash -Algorithm SHA256 -LiteralPath @("$gen/weights.kbin","$gen/optim.kbin","$dir/selected.kbin") |
    Select-Object Hash
```

### 5.5 Scorecard and deterministic decision rule

[`HeldoutEval4Domain`](../../src/eval.rs) computes `Mix=0.45*EN+0.30*Cosmo+0.25*Code` and `Prod=(NLL_en+NLL_cosmo+NLL_code)/(ln(2)*(bytes_en+bytes_cosmo+bytes_code))`. Wiki is held out of both. [Telemetry](../../src/telemetry.rs) currently saves `mix_bpb`, `wiki_bpb` and component BPBs in `eval.jsonl`. The console prints `production_byte_weighted_bpb` to four decimals. Before voting, log unrounded Prod and per-document NLL and byte counts per candidate, or recompute from those same frozen numerator and denominator records. A rounded console difference cannot break a tie.

For orientation, the archived 600-step two-seed table reports approximately Mix 1.25955, Prod 1.2071, Wiki 1.63505, Code 1.0195 and 45,169 tok/s. The `first seed` selected raw, the `second` selected `pema_short`. Pair raw with raw. Also report raw, `tri_linear`, `tri_quad` and all three `pema_*` candidates at step 600 when enabled. Use the lowest final Mix with the trainer's first-in-order tie rule, then take all domain scores from that same candidate. Never select on Wiki, switch per-domain winners or substitute the best earlier step.

**Proposed gates.** For each seed compute `delta = arm - matched control` in BPB, then average the two deltas with equal seed weight. Negative is better. Use raw final endpoints for the table. Selected-to-selected must also stay within the safety ceilings. Use the lower of the paired per-seed median speed ratios for throughput. Each median requires at least three separately approved, matched, warm profile-free measurements. KV is the worst per-seed measured trunk payload at 4K. Record total cache bytes alongside it.

| Metric | PROMOTE safety ceiling or floor | HOLD band if evidence is complete | KILL boundary after confirmation |
|---|---:|---:|---:|
| Mix BPB at 600 | delta <= +0.0005 | above +0.0005 through +0.0030 | > +0.0030 |
| Prod BPB at 600 | delta <= +0.0005 | above +0.0005 through +0.0030 | > +0.0030 |
| OOD Wiki BPB at both budgets | each mean delta <= +0.0010 | above +0.0010 through +0.0050 | > +0.0050 |
| Code BPB at both budgets | each mean delta <= +0.0010 | above +0.0010 through +0.0040 | > +0.0040 |
| 4K trunk KV MiB | <= 20.41 | above 20.41 through 24.00 | > 24.00 |
| Training effective tok/s | ratio >= 0.95 | 0.85 through below 0.95 | < 0.85 |
| Mix at 900 seconds | delta <= +0.0005 | above +0.0005 through +0.0030 | > +0.0030 |
| Prod at 900 seconds | delta <= +0.0005 | above +0.0005 through +0.0030 | > +0.0030 |

Apply decisions in this order.

1. **Invalidate** a broken pair, missed clock, contaminated data, absent metric, retry or wrong model. HOLD until repaired. A reproducible isolation, replay or resume failure blocks the implementation immediately, regardless of BPB. Any speed regression over 5% first triggers the optimization hold. A KILL boundary requires a separately approved confirmation after remediation.
2. **KILL** a confirmed red metric even if another metric improves. Otherwise **HOLD** any amber metric, a single-seed regression beyond a red threshold, or a primary benefit with inconsistent signs. Missing evidence is never a win.
3. **PROMOTE** only green candidates with a benefit on their assigned route. Quality requires mean Mix at 600 <= -0.0015, Prod <= -0.0010 and lower Mix on both seeds. Memory requires <= 8.41 MiB and at least 55% less trunk KV, with positive total-cache savings. Speed requires a ratio >= 1.10 and mean 900-second Mix <= -0.0015 with both seeds improving. For D additionally require at least 10% faster measured hard decode, whole-schedule speed ratio >= 1.05, mean executed depth <= 1.75, both seeds improving at 900 seconds and nonpositive mean 900-second Wiki delta. A quality win can qualify D only with those same additional requirements. Its stretch goal is 60,000 training tok/s. E must take the speed route.
4. **F must earn the launch.** Require the green safety vector, mean Mix <= -0.0010 at 600 and <= -0.0020 at 900, both seeds improving at both endpoints, nonpositive Prod deltas and speed ratio >= 1.10. Require no more than +0.0005 Mix at either budget versus the best eligible parent chosen by 900-second Mix. Before scale transfer, confirm on locked disjoint evaluation documents. Bootstrap 10,000 paired document resamples within domains, use the same document draws for both seeds, recompute byte ratios, and require the upper 95% bound on F's Mix difference below zero at both budgets. Control multiplicity for exploratory arm claims, for example with Holm adjustment. Two seeds alone cannot establish generalization across random initializations.

## 6. Phase 3. Flagship 510M at 4K and Stage 4 stress

### 6.1 Qualify memory and throughput without activation checkpointing

Use `--preset flagship510m --arch full` for the 510M topology. Keep V_Stack consistently off for the simple Full GQA versus Hybrid-Loop2-KDA stress pair. If F was promoted with V_Stack, separately qualify that exact stack and its own V_Stack-matched control, including a separate Stage 4 test. Never attribute stack effects to KDA. Compare the 14-block Full GQA model, single-pass Hybrid, fixed Hybrid-Loop2, its KDA extension, then the frozen F. Each shape starts at 1K, then 2K, then 4K only with headroom through first backward and optimizer allocation. Use one process per approved shape. No `--grad-ckpt` on the qualifying line.

The [planner](../../src/planner.rs) is a screening tool. The [protocol's capacity example](../../BENCHMARK_PROTOCOL.md) uses rematerialization and conservative estimates. The [later optimization records](../../README.md) include measured no-rematerialization runs on other graphs. Neither is evidence of a Loop2-KDA or F fit. Update the ledger for pass-dependent tensors, scan workspaces, KV sharing, E2 removal and actual optimizer roles. Never override an unresolved unsafe estimate with a historical number.

**Current CPU screen** for the scalar Loop2 parent. Repeat the estimate under the exact architecture once its parser and memory accounting exist.

```powershell
& $exe estimate-vram --preset flagship510m --arch full --optim kora --precision f16 `
    --hybrid-deltanet --loop-passes 2 --batch 1 --accum 4 --seq 4096 `
    --ce-chunk 1024 --vram-gib 18
if ($LASTEXITCODE -ne 0) { throw 'Capacity planning failed' }
```

**Current one-shape template.** Select `gqa`, `hybrid` or `loop2`. Start at accumulation one for unknown shapes, then qualify accumulation four at that length. Use a new variant label and an audited extra array for future candidates. For the unprofiled sustained check use the same qualified geometry and a fresh tag.

```powershell
$shape = 'gqa'
$length = 1024
$accum = 1
$withProfile = $true
$rep = 1
$extra = @()
$variant = 'legacy'
if ($shape -notin 'gqa','hybrid','loop2' -or $length -notin 1024,2048,4096 -or
    $accum -notin 1,4) { throw 'Unknown capacity case' }
$topology = @()
if ($shape -ne 'gqa') { $topology += '--hybrid-deltanet' }
if ($shape -eq 'loop2') { $topology += @('--loop-passes','2') }
$timing = @('--steps','40','--warmup','10')
if ($withProfile) { $timing = @('--steps','6','--warmup','2','--profile') }
$tag = "p3-$shape-$variant-t$length-a$accum-profile$withProfile-r$rep"
$call = @('train','--device','vulkan','--preset','flagship510m','--arch','full',
          '--optim','kora','--precision','f16','--schedule','wsd','--loss-scale','256',
          '--data','synthetic','--batch','1','--accum',"$accum",'--seq',"$length",
          '--ce-chunk','1024','--tasks-max','32','--seed','4829','--val-batches','0',
          '--log-dir',"runs/$tag",'--run-name',$tag) + $topology + $extra + $timing
Invoke-Kora18Gpu -Tag $tag -Argv $call
```

**Acceptance at 4K.** Require the printed `grad_ckpt=false`, exact topology and census. At accumulation four, six updates with two warmup cover 65,536 nominal timed positions. Verify submitted versus valid counts and zero retries explicitly. The current [pool sampler](../../src/bench.rs) reports independent sampled maxima and can miss short spikes. Instrument the allocator high-water mark or equivalent in-process tracing before certifying the following strict budget.

| Measurement | Pass threshold and action |
|---|---|
| Allocator live peak | **`bytes_in_use < 17,179,869,184`** throughout allocation, 1K/2K/4K, first moments, steady steps, save and the separate real validation qualification. Equality fails. Missing high-water evidence is HOLD. |
| Allocator reservation | Stay below 18 GiB during qualification, with a plateau. Investigate fragmentation separately from live tensors. |
| Dedicated and shared | Stop at the lower of the OS limit and **20,000,000,000 bytes** dedicated. Require no paging or workload migration into shared memory. Report `24 GiB - peak dedicated GiB`, plus the separate live and reserved peaks. |
| Sustained rate | Proposed Loop2-KDA minimum **10,000 effective tok/s** and >= 95% of fresh fixed Loop2 at 4K, B1, accumulation 4. F target **12,000 tok/s** and >= 95% of its matched parent. Use three warm profile-free runs. Recheck on real data before Phase 4. |

If any limit fails, stop growth. Attribute the largest live interval to scan, saved activations, averaging or optimizer state, then repeat the smaller shape. A separately approved `--grad-ckpt` experiment can diagnose the excess after replay parity. It cannot satisfy the no-checkpoint gate. Synthetic weights have no standing in the reasoning experiment.

### 6.2 MiniMax-M2 stress question. Can the sampled policy be replayed exactly?

**Current boundary.** [`train-rlvr`](../../src/posttrain_cli.rs) accepts Mini or Flagship, optional `--vstack`, an explicit tokenizer for Flagship and the Dr.GRPO controls below. It does not parse `--hybrid-deltanet`, `--loop-passes` or the new switches. It has no `--precision`, `--tasks-max` or RLVR optimizer resume. `online_features` currently executes a separate FP32 block walk for the routed model. It traces the ordered Top-2 expert IDs and recomputes the whole prefix. Adding parser branches alone would leave the repeated core out of that walk.

Follow [Paper 16's replay gate](16_v50_wallclock_roi_pruning_and_minimax_rlvr_stability.md) for the frozen numerical audit. Before the paired stress test, share the exact trunk traversal or prove equivalence for rollout, differentiable replay and frozen reference. Include repeated core calls, their load-slot map, value anchors, effective gains, BOS boundaries and all hard halt decisions. Trace `(document, token, pass, layer, rank)` for every routed call. Preserve the [filtered policy, replay and Dr.GRPO contracts](../../src/posttrain.rs), including temperature one, no top-k/top-p truncation, matched pointer mixture, frozen reference for KL, action mask and normalization. Keep group centering and the original fixed maximum-completion denominator. Apply the proposed LR multiplier **after** `Optim510M::new_posttrain` assigns its role multipliers. Scale only DeltaNet alpha factors, channel bias and beta updates. Leave all GQA, router and unrelated parameter rates unchanged.

| Case | Inputs and intervention |
|---|---|
| G | Trained Full GQA Stage 3 checkpoint. No hybrid options. |
| H | Independently trained Hybrid-Loop2-KDA Stage 3 checkpoint matched on tokenizer, data, exposure, SFT policy and evaluation. Future additions `--hybrid-deltanet --loop-passes 2 --deltanet-kda --rlvr-deltanet-lr-scale 1.0`. |
| H-guard | Same initial H weights. Change only the Stage 4 scale to 0.25. Pre-register this arm. Never use a lower LR to excuse a replay failure. |
| F | Exact eventual shipping graph with the accepted scale, measured independently versus its matched Full GQA baseline. Require deterministic routing and exit replay first. |

Before any active update, replay fixed actions through FP32 sequential, full-prefix, cached and chunked paths. Compare ordered expert and semantic addresses, pass counts, masks, resets and reference KL. Include response lengths 31, 32, 33, 512, 1,024 and 2,048 and total length 4,096. A 4,096-token response plus a prompt needs separate longer-context qualification. Inject one route flip and a drift of exactly 1e-4 to exercise both rejection paths. Discard all pending gradients for a failed group. Measure FP32 reference and replay memory independently from F16 pretraining.

**Current CPU input preparation** for a future operator. The `supplied pack` mixes math and Python. In this snapshot 3,025 rows are math and 121 are Python. The Rust CLI uses `MathReward`. Freeze a math-only, online, UTF-8 input without stored `responses`. Use the same hash and order on both sides. Check every gold with `verify_math_answer` and ensure each encoded prompt including controls fits 3,840 tokens for the 256-token limit before starting. Keep the 1,319 `GSM8K holdout` questions outside training.

```powershell
$tok = '../kora_data_pipeline/tokenizer_510m.json'
$pack = '../kora_data_pipeline/posttrain_pack'
$math = 'runs/p18-math-online.jsonl'
if (Test-Path -LiteralPath $math) { throw 'Reuse the verified file without rewriting it' }
$lines = @(Get-Content -LiteralPath "$pack/stage4_rlvr.jsonl" -Encoding UTF8 | Where-Object {
    $row = $_ | ConvertFrom-Json
    $row.kind -eq 'math' -and $row.prompt -and $null -ne $row.answer -and
        $row.PSObject.Properties.Name -notcontains 'responses'
})
if ($lines.Count -ne 3025) { throw 'Unexpected online math inventory' }
New-Item -ItemType Directory -Path 'runs' -Force | Out-Null
[IO.File]::WriteAllLines((Join-Path (Get-Location) $math),[string[]]$lines,[Text.UTF8Encoding]::new($false))
Get-FileHash -LiteralPath @($tok,$math,"$pack/holdout/gsm8k.jsonl") -Algorithm SHA256 |
    Select-Object Hash
```

**Current G syntax**, conditional on a compatible trained Stage 3 checkpoint and new observability for a voting result. The prompt requests an existing input path. Never repurpose the Arena checkpoint. Use a separately approved one-update memory and replay check before 32 active updates. Obtain independent approvals for the second seed and each graph.

```powershell
$ckpt = Read-Host 'Relative path to verified Full GQA Stage 3 KBIN'
if (!(Test-Path -LiteralPath $ckpt -PathType Leaf)) { throw 'Missing trained checkpoint' }
$seed = 4829
$updates = 1
$tag = "p3-rlvr-g-s$seed-u$updates-r1"
$call = @('train-rlvr','--device','vulkan','--preset','flagship510m','--checkpoint',$ckpt,
          '--tokenizer',$tok,'--context','4096','--data',$math,'--output',"runs/$tag/rlvr.kbin",
          '--steps',"$updates",'--seed',"$seed",'--group-size','4','--max-tokens','256',
          '--lr','0.000003','--ce-chunk','64','--clip-low','0.2','--clip-high','0.28',
          '--kl-beta','0.02','--log-dir',"runs/$tag/log")
Invoke-Kora18Gpu -Tag $tag -Argv $call
```

**Matched trial.** Use s4829 and s9059, group size 4, 256 maximum generated tokens, 32 active updates and at most `max(8*32,32+16)=256` attempts per side for the screen. For the release decision restart qualified finalists from their respective Stage 3 baseline with a full 200-update horizon and 1,600-attempt cap. Keep the 32-update screens separate, since the cosine schedule depends on the horizon. Uniform groups skip the whole optimizer update including KL and momentum. Record the ordered prompt IDs, attempted groups, skipped fraction, all generated tokens, updates and elapsed time. The number of attempts can differ between models. Compare shared prompt prefixes separately and use a locked held-out evaluation for the reward vote. If either model exhausts the bound, HOLD. Stored responses use the initial policy for behavior scores and cannot qualify online drift.

| Evidence | Proposed release condition |
|---|---|
| `logp_drift_max = max abs(logp_rollout - logp_replay)` | Compute over all valid response positions per rollout **before any optimizer update**. Maximum over attempts must be finite and **strictly below 1e-4**. Preserve existing `max_logp_err`. Add instrumentation for skipped online groups in audit mode without training on them. |
| MoE route-flip rate | Count changed ordered IDs divided by compared IDs on overlapping prefix extensions and independently on replay. Both denominators positive and both rates **0.000%**. Any change, missing trace or extra pass aborts before update. Record mismatch coordinates before returning an error. |
| Gradient stability | Log unclipped global L2 and separate DeltaNet L2, clip multiplier and non-finite count before `check_finite_and_clip_grads` discards the raw norm. Require finite positive global norms, zero non-finite values, H global p95 <= 1.5 times G p95, max <= 5 times its own median and global clipping frequency <= G + 10 percentage points. Check no missing or persistently zero gate gradients. |
| Objective and reward | Require finite loss, KL, clip fraction and rewards in `objectives.jsonl`. Freeze the same greedy 256-token evaluator, tokenizer, verifier and question IDs for pre/post Stage 4. Require H or H-guard to improve its own strict held-out accuracy by >= 1.0 percentage point on average, with positive gain on each seed and paired 95% lower bound above zero. Its gain and final accuracy must each be within 0.5 percentage point of G or better. Report attempts, completion length and reward per wall hour. |

The current CLI logs `max_logp_err` and a zero `route_flips` on surviving online updates. It already rejects changed routes and drift at the threshold. For a fresh same-weight online group investigate any nonzero clip fraction. This does not supply a denominator, failed-row telemetry, pre-clip norm distribution or held-out accuracy. Add these before voting. A verifier or replay failure is a correctness stop. On genuine gradient instability with intact replay, evaluate the pre-registered guarded variant from the same initial checkpoint. If neither passes, retain Full GQA for Stage 4 and explicitly hold hybrid scale transfer.

## 7. Phase 4. Real-data readiness, optional Top-K pilot and scale decision

### 7.1 Close the data and runtime gap

**Current blocker.** `run_train` asserts `preset.is_arena() || data == Synthetic` and restricts four-domain cache evaluation to Arena. The `real feeder` supplies the sibling Python trainer. It does not implement a Burn Flagship input path. Neither an Arena token stream nor a synthetic `flagship510m` command can be used to claim real v5.0 pretraining. The Python trainer also needs explicit graph and optimizer equivalence before it can stand in for the winning Rust model.

**Current PowerShell planning commands, CPU only.** Use the CPU environment from the crate root. The first call describes the feeder schedule. The second asks the production trainer for budget arithmetic only. Keep the dry-run switch. No training or cloud submission is included.

```powershell
$python = (Resolve-Path -LiteralPath '../.venv/Scripts/python.exe').Path
$feeder = '../kora_data_pipeline/feeder_510m_wsd.py'
$budget = 30000000000L
& $python -B $feeder --total-tokens $budget
if ($LASTEXITCODE -ne 0) { throw 'Feeder plan failed' }
& $python -B $feeder --train --dry-run-budget --device cpu --total-tokens $budget
if ($LASTEXITCODE -ne 0) { throw 'Budget plan failed' }
$steps = [long][Math]::Ceiling($budget / 131072.0)
$planned = $steps * 131072L
[pscustomobject]@{ Updates = $steps; PlannedPairs = $planned; Requested = $budget }
```

The [production geometry](../../../kora_510m_prod/config_510m.py) uses 131,072 prediction pairs per global update. A 30B request rounds to **228,882 updates and 30,000,021,504 planned pairs**. This is a proposed planning example. Freeze the actual budget and horizon before the first update. With one local device at B1 and T=4,096 the same global batch would need accumulation 32, a new throughput and memory qualification beyond Phase 3's accumulation four. Measure it before projecting time. Do not extrapolate cloud throughput from the desktop.

**Required implementation handoff.** Connect the winning runtime to the `32K tokenizer and WSD source contract`. Preserve BOS 0, control IDs 0 through 7, exclusion sets, licensed-source filters, validation exclusions, 13-gram benchmark filtering, document-level deduplication and exact loss masks. Pin the source revisions and WSD transition. Use the existing `val_510m` EN, Cosmo, Code and Wiki streams with the correct byte accounting. Exclude all holdouts from teacher generation. Prove matching target order and complete cursor recovery including pending packed spans, per-domain counters, RNG and deduplication state. Bind a source/configuration digest and cursor version in a separately versioned production extension before enabling this source. The 49-field experimental form alone cannot certify an external stream. Require an audited real-data command from the integrated runtime before any full-run approval.

### 7.2 Optional LFM2-style offline Top-K pilot

This is a proposed student-only experiment. Keep the winning architecture, optimizer, seed, tokenizer, target order, batch, context, schedule and evaluation constant. Use a licensed frozen teacher with the **same output-token indexing**. Start with an Arena plumbing check, then a 510M real-data pilot. A successful Arena file cannot be reused with the Flagship vocabulary.

| Proposed KTDL contract | Required check |
|---|---|
| Header | Follow [Paper 17, Section 5](17_v50_edge_co_design_ple_distillation_vs_lfm2_qwen35_gemma4.md). Use a 256-byte little-endian `KTDL0001` header with tokenizer, teacher, layout, dataset, payload and header digests. Check vocabulary, BOS, causal window, ordinal range, stride and checked byte lengths before use. Start with K=32, F16 gaps and temperature 1. |
| Row identity | One record per valid prediction pair in canonical packed row and column order. Hash every packed input, target, relative position and validity bit, including masks. A BOS input predicting text is valid. BOS targets and padding consume no records. Reject gaps and overlapping valid ordinals. |
| Payload | Each 132-byte pilot row stores FP32 `r=LSE(outside)-LSE(inside)`, 32 distinct in-range U16 IDs and 32 ordered F16 gaps from the maximum. Require a zero first gap and finite nonnegative monotone gaps. Allow negative infinity for r only at exact zero tail mass. Never silently clip a Q8 overflow in a later codec trial. |
| Loss | Keep ordinary Copy-CE. Add 0.25 times the decoupled teacher loss on the **base tied head**. At temperature 1 this is binary KL on top-set mass plus teacher set mass times conditional KL inside that set. Recover teacher mass as `sigmoid(-r)`. Compute student set and complement log partitions directly in FP32, leaving the pointer objective unchanged. Use the same valid-target denominator and chunked student logits with only O(chunk x K) teacher staging. |
| Recovery | Persist the next record identity and offset with the dataset cursor. Retry and prefetch must not commit an extra row. Verify cold restart, wrong teacher, shuffled rows, duplicate IDs, corrupted tail, premature EOF, excess data and non-finite score rejection. |

Verify zero summed KD logit gradient, finite differences including labels outside the set, unchanged pointer gradients at fixed base logits, masked rows, tied IDs, near-unit head mass and exact KD-off behavior. For 33,554,432 valid pairs the pilot payload alone is 4,429,185,024 bytes (4.125 GiB) plus headers. Reserve space per distinct packed order.

Use the Phase 2 command with a **future** `--distill-ktdl FILE` addition only after integration, starting with the 12/3 plumbing profile and a matched student-only reference. For 510M use two seeds and 256 global updates per side (33,554,432 prediction pairs at production geometry), with equal-target and equal-time checks and identical held-out scoring. Profile teacher I/O, host queue depth, loss time, cache footprint and transfer bytes. Report offline teacher-generation time and cost separately and amortized over actual reuse.

**Promote the teacher recipe independently** only if both seeds improve, mean Mix <= -0.0020 versus the unassisted student, Prod <= -0.0010, Wiki and Code each <= +0.0010, equal-time Mix <= -0.0010, throughput >= 95% of the paired student and all memory, parity and restart checks pass. These are deltas. A mismatched teacher row, contamination, unstable tail gradient or confirmed regression beyond the Phase 2 red boundary kills the pilot. On inconclusive evidence retain ordinary student training. No teacher dependency ships in inference.

### 7.3 Full-run launch ticket

Require every box below for the exact proposed runtime and site. A passing architecture vote permits a request for a run. It does not authorize spending or reserve the GPU.

- [ ] F meets both Phase 2 budgets and the locked-document confirmation. Confirm the full normalized Arena epoch against a fresh matched control on both seeds with no domain beyond the green ceilings, a negative pooled Mix delta and complete target accounting. Recompute the packed horizon per seed and geometry.
- [ ] Phase 3 passes for F itself, including 4K no-rematerialization live memory, sustained throughput, deployment, online replay and held-out math reward. Validate the final global batch and save/eval working set on the intended backend. A different accelerator or distributed layout repeats its own parity and optimization ladder.
- [ ] The actual 510M corpus and tokenizer pass the source audit. A 256-update real-data student-only pilot on each seed achieves zero retries, exact planned valid-target counts, finite losses and >= 95% of matched parent throughput. Require no worse than +0.0005 mean Mix and Prod or +0.0010 Wiki and Code on the frozen Flagship validation. Inspect active expert occupancy, halt distribution, copy gains and gradient tails.
- [ ] Interrupt a planned pilot after update 127, restart to 256 on the same horizon and compare against uninterrupted bytes, the next 32 batches, cursor, optimizer, selected weights and evaluation. Audit checkpoint atomicity, peak staging space and recovery time. Keep two independently restorable generations. Prove native v3 parity or block the deployment-dependent release.
- [ ] Budget the full schedule from the **lower** sustained warm pilot rate, with explicit evaluation, save, transfer and recovery overhead. Estimate hours as `planned_pairs / (3600 * effective_tok_s) + overhead_hours`. Add 20% contingency to hours, storage and cost. Verify a recent balance and quotas for the selected provider and require explicit user approval of the ceiling. The project budget freeze rules out Modal launches before 2027-01-01. Recheck credits after that date. Local training still needs a free card and one-process approval.
- [ ] Pin code and binary hashes, feature map, teacher decision, schedule, source fingerprint, checkpoints, stop criteria and reporting owner. Review at updates 32, 128 and 256, then at each 1% of the horizon and each WSD transition. Stop on any integrity violation, budget exhaustion, memory stop, non-finite value or unresolved >5% regression. Resume only from a verified generation under a new approval.

## 8. Ten risks and rollback actions

| # | Failure and concrete trigger | Immediate rollback |
|---:|---|---|
| 1 | Schema drift. A legacy snapshot changes bytes, an invalid field set loads, or a semantic mismatch mutates the model. | Stop publication. Restore the legacy writer and strict preflight, quarantine the extended generation, rerun negative fixtures. |
| 2 | KDA reset or tiling error. Any cross-BOS leakage, tolerance breach or workgroup exceeding the 16 KiB design budget. | Return to scalar decay for production. Reproduce in the sequential channel oracle, retile and repeat analytic backward parity. |
| 3 | Shared KV alias. Extra append, wrong source visit, wrong donor gradient, or B still exceeds 8.41 MiB. | Restore private global KV. Compare first-visit owner traces and count actual allocations before reconsidering B. |
| 4 | RMS gain confusion. A legacy gain is treated as an offset, folded tail differs from one, or FP32 fixture error reaches `1e-5`. | Restore ordinary norms and original weights. Recheck the sentinel, explicit conversion and every fused path. |
| 5 | Adaptive depth shortcut. Any hard-oracle disagreement, stale pass history, missing carried write or mean executed depth above 1.75 without the required benefit. | Return to fixed Loop2. Disable packed execution, validate dense hard replay and remeasure actual decode latency. |
| 6 | Lean confound or regression. Removing E2 changes unrelated optimizer rates, or E loses more than 0.0040 Code or 0.0050 Wiki after confirmation. | Restore bank and E2. Separate optimizer dynamics and repeat the E2-only comparison before attributing cost. |
| 7 | Budget or selection bias. Missing 900-second commit fence, clock outside [895,900] seconds for calibration, different prefixes, mismatched candidate sets or missing unrounded Prod. | Invalidate the affected comparison. Freeze timing, input and candidate policy, then recalibrate without consulting quality. |
| 8 | Device or memory failure. Competing GPU client, paging, scale 1, any non-finite value, live Flagship memory >= 16 GiB or a stricter protocol stop. | Stop the process safely and release the card. Return to the last qualified smaller shape, inspect peaks and request separate approval for diagnostics. |
| 9 | RLVR instability. Drift >= `1e-4`, any ordered route change, failed norm gate or insufficient reward evidence. | Cancel before update on replay faults. Restore the matched Stage 3 checkpoint. Test 0.25 scale only for genuine gradient instability. Retain G if unresolved. |
| 10 | Irrecoverable training or teacher mismatch. Split-state byte difference, wrong source/digest, duplicate target or teacher row, or insufficient funded runway. | Stop before committing the next update. Restore the last verified generation with its original data contract. Remove distillation only in a new student-only run. Defer scaling until funded and verified. |

### Operator handoff after every approved cell

Report the configuration and decision before considering any next launch. Record failures as carefully as wins.

```text
Phase / arm / budget / seed / approval / revision and binary hash / input hashes
Resolved preset and features / exact argument vector / driver and cache state
Stored and active parameters / pass histogram / valid targets / completed updates
Attempted and effective tokens / retries / AMP scale / wall seconds / effective tok/s
Phase milliseconds / sampled and traced peaks / OS dedicated and shared / 4K trunk and total cache
Raw and selected candidate / Mix / Prod / EN / Cosmo / Code / Wiki / paired deltas
If applicable, replay drift / route changes and denominator / gradient quantiles / held-out reward
Checkpoint generation and digests / exit status / PROMOTE, HOLD or KILL / reason / card released
```

**Next session starts at 0A.** Freeze the feature map, compatible state sets, file ownership and parity fixtures first. The first device decision is a separately approved Phase 1 probe after the CPU gates pass.
