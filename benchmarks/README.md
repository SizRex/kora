# Replaying the Kora arena measurements

From the repository root with Python 3.12 and NumPy 2.2.6, run the following offline command. It reads JSON only and uses no model weights, training corpus or accelerator.

```bash
python -B benchmarks/replay.py
```

[The replay](replay.py) checks 1,200 paired BPB intervals from Waves 1–7, 25 Mix intervals including diagnostic comparisons from Wave 8, 31 Mix entries from Wave 9, and 460 intervals and bootstrap win fractions from Waves 10–11. Wave 9 Stage 2a also occurs inside Stage 2b. Counting saved entries does not make them independent trials. The [research log](../docs/RESEARCH_LOG.md) interprets the results.

## What is archived

| Evidence | Contents and limits |
|---|---|
| Waves 1–7 | Each arena with a bootstrap report has a neighboring `by_document.json` containing the validation arrays, selected manifest fields and SHA-256 of the historical LF results export. [Wave 1](kora_v2/summary.json) and [Wave 2A](kora_v21/summary.json) also have restored absolute summaries. `reported_session_seconds` is the last job-state timer, which can differ from operator wall time. [CPU check lists](legacy_cpu_checks.json) are historical status records. |
| [Wave 8 RX 64 MiB](kora_v2_local_64/) | [Pass 1 F0–F4](kora_v2_local_64/f0_f4_results.json), [dense controls and F5–F6](kora_v2_local_64/t0_f5_f6_results.json), their intervals and [original Pass 1 timings](kora_v2_local_64/pass1_paired.json). Some archive comparisons reference a larger, 256 MiB G4 Transformer. Use same-budget comparisons for quality claims. |
| [Wave 8 RX 256 MiB](kora_v2_local_256/) | F0, T0+D2 and T0 use the same local Pass 2 schedule. [Document nats and bytes](kora_v2_local_256/by_document.json) supplement the summary. [G4 Transformer rows](kora_v23/t0_validation.json) are included for cross-stack diagnostics. |
| [Wave 9 G4](kora_v25_dream/) | [64 MiB](kora_v25_dream/stage1_64m_24arms_validation.json) and [256 MiB](kora_v25_dream/stage2b_256m_champion_validation.json) files contain phase timers, trajectories and per-document scores. An arm's zero-based `stage` is the first available archive containing that row, which can include preloads. This identifies the earliest preserved copy. In particular F0r appears in an early continuation whose requested model list omits the preloaded control. All four 2a rows transfer unchanged to 2b. The manifests omit the exact historical turbo switch. |
| [Waves 10 and 11 RX](kora_v27_wave10_11/) | Three full archives include per-document measurements and paired bootstrap reports. The 25-step smoke has no final evaluation. The 256 MiB Wave 11 reference is the exact Wave 10 J3 row. [Validation IDs](kora_v27_wave10_11/validation_ids.json) were reconstructed from the pinned 256 MiB export. Each ID combines domain, zero-based position and SHA-256 of little-endian uint16 tokens. Tokenization differs at 512 MiB. |
| [Waves 12 & 14 RX, `1 GiB unique` B200 & H100 Audits](kora_v30_wave12_14/) | [Wave 12 SIGReg](kora_v30_wave12_14/w12_256m_results.json) (`seed 4829`), [Wave 14 primary 16-arm tournament](kora_v30_wave12_14/w14_256m_s4829_results.json) (`seed 4829`), [Wave 14 3-arm replication](kora_v30_wave12_14/w14_256m_s9059_results.json) (`seed 9059`), [ROCm Pass 4 audit](kora_v30_wave12_14/audit_rocm_pass4.json), [`1 GiB unique` Chinchilla B200 scorecards](kora_v30_wave12_14/scale_arena_u1024m_b200_s4829_scorecards.md) & [summary JSON](kora_v30_wave12_14/scale_arena_u1024m_b200_s4829_summary.json), and [live H100 Stage 4 + `libseccomp2` audit](kora_v30_wave12_14/audit_510m_posttrain_h100_stage4.json). |
| Systems | [Vulkan clean timings](../kora_rs/audit_vulkan_pass2_clean.json), [synthetic CPU Step 10](kora_rs_step10_cpu.json), [`kora-rs-v27` Phase 1](../kora_rs_v27/audit_kora_rs_v27.json) & [Phase 2](../kora_rs_v27/audit_kora_rs_v27_phase2.json), [Pass 2 HIP archive](../kora_v27/rocm_pass3/audit_rocm_pass2.json), [Pass 3 HIP archive](kora_v27_wave10_11/audit_rocm_pass3.json), [Pass 4 HIP archive](kora_v30_wave12_14/audit_rocm_pass4.json), [production-shape preflights](kora_v2_preflight/). These are separate workloads. |
| Shipped v1 | [RLVR evaluation](kora_150m_rlvr_eval.json) and [comparison](kora_150m_rlvr_comparison.json) are aggregate records. Without per-task answer masks, only bounds on paired significance can be reconstructed. |

## Statistical conventions

Each four-column validation array holds total bits, bytes, repeat-rare bits and repeat-rare bytes per ordered document. Wave 8 uses separate nats and byte arrays. The replay converts nats to bits with division by ln 2. It rejects different byte denominators before paired sampling. Old arrays have positional indices and domain hashes, with no original per-item identifiers. Reconstruction from a verified cache is explicitly identified above. The source documents and private weights are excluded.

The replay uses 5,000 NumPy generator draws with seed 4829, sampling documents with replacement inside each domain. Each arm uses the same indices. Compute BPB as the ratio of sums, then form Mix with weights 45% English, 30% Cosmopedia and 25% code. Wiki remains separate. The 95% interval uses the 2.5% and 97.5% quantiles. `p_better` is the fraction of resamples with negative candidate-minus-reference BPB. It is not a two-sided p-value. Arithmetic comparisons allow 2×10⁻¹³ absolute error for ordering and floating-point effects. Repeat-Rare overlaps the domain measurements.

The script also checks conditional D2, D4, D5 and bank replacement contrasts, all 16 raw erosion comparisons, exclusion of the 32 SWA probe documents and six 200-step ROCm control intervals. It reports exact two-sided McNemar results on Wave 11 item masks and feasible p-value bounds for the aggregate v1 counts. The seven-test adjustment covers the reported downstream metrics only. Those sensitivity analyses do not undo candidate selection. Session clocks, unarchived checkpoint diagnostics, original dataset rights and accelerator performance cannot be reconstructed by this command.

[Current CPU validation](cpu_validation/README.md) includes the four machine-readable Stage-0 results, progress logs, import checks and negative controls for v2.5–v2.7. Stage-0 CPU audits for the newer stacks live alongside their packages: [`kora_v28/audit_v28_cpu.json`](../kora_v28/audit_v28_cpu.json), [`kora_v30/audit_v30_cpu.json`](../kora_v30/audit_v30_cpu.json) (`15/15` PASS), [`kora_510m_prod/audit_510m_cpu.json`](../kora_510m_prod/audit_510m_cpu.json) (`35/35` PASS), and [`kora_510m_posttrain/audit_posttrain_cpu.json`](../kora_510m_posttrain/audit_posttrain_cpu.json) (`9/9` PASS). The historical GPU reports remain separate.

## Source provenance

The [public source inventory](public_sources.json) records the current public files separately from the historical reports. With CPU PyTorch and NumPy installed, run `python -B benchmarks/source_records.py` to check it. Use `--write` only after reviewing a source change. For the porting diff compare the public tree to [the pre-remediation import](https://github.com/SizRex/kora/tree/1126e5f1f5063ed99f8f8178763f806071ec52f0) with `git diff 1126e5f -- kora_v25 kora_v27 kora_rlvr` and include any new files. That commit is a public import, not an asserted lab training commit.

| Source family | Historical evidence | Public check |
|---|---|---|
| v2.5 | [Stage-0](kora_v25_dream/audit_v25_dream_cpu.json) recorded 20 files, `c54d753216bf…`. [Stage 2b](kora_v25_dream/stage2b_256m_champion_validation.json) recorded `8e0798fb6457…`. | The current 23-file payload includes the preload contract. Run the offline driver to print its digest. |
| ROCm | The [Pass 3 lab report](kora_v27_wave10_11/audit_rocm_pass3.json) already differed from `1126e5f` in the bench, fast and kernel Pass 3 Python loaders after LF normalization. | The public inventory lists every difference against that report. [Pass 2](../kora_v27/rocm_pass3/pass2_port.json) has separate historical and portable hashes. [Build notes](../kora_v27/rocm_pass3/README_ROCM.md) distinguish source, binary and device qualification. |
| RLVR | [Original policy summary](kora_150m_rlvr_summary.json) records `e3c856e7f59a…`. | The current inventory has 89 files. Its LF digest is `d005c2dbde05…`. Packaging uses actual bytes, so compare LF checkouts. |

The inventory does not recreate missing historical revisions. The public changes have CPU evidence, with live hardware replication still outstanding.
