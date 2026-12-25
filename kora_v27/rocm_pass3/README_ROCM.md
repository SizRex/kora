# Wave 8 and ROCm Pass 2 on Windows

This is the public port of the RX 7900 XTX lab. The [historical Pass 2 audit](audit_rocm_pass2.json) retains the original ten source digests, device identity, F0 trajectory and binary SHA-256. The [port manifest](pass2_port.json) lists only changed files and pins the dependencies. The English instructions replace the lab notes. The Python changes relocate imports and cache paths, remove plotting and private environment dependencies, check resume settings and separate CPU code generation from loading. The HIP source, training math and measured data are unchanged. The CPU-only oracle uses the frozen v11 reference dispatch for F2/F3 to avoid sensitivity to ragged BLAS tile sizes. The first F5 update check computes the polar reference on the full physical group before selecting 32 sentinel matrices. This preserves the original 2e-7 gate under two CPU threads. Git stores LF. Both historical export and published LF checksums are recorded.

The lab binary hash is checked when the historical object is present. The public builder sets an explicit Clang compilation-unit ID for each file. The compiler previously used its invocation and absolute paths. On SDK 7.2.1 the public and lab ELF images have byte-identical machine code, read-only data and metadata. The symbol strings, dynamic symbol ordering and associated hash tables differ. Public binaries are verified against **separate full SHA-256 pins** and the original ABI, instruction and resource checks. The benchmark still checks the exact 20-step F0 trajectory and final state. A CPU check cannot establish training parity.

| Image | Historical SHA-256 | Rebuilt SHA-256 |
|---|---|---|
| Pass 2 | `33efc9b6f07fbf3854953f235d1e628f39c119d4236b83f4f9b030254aeda440` | `dc4170a346f533b8d07eb5cc022a5f4838282012bf5a476353318b73e988b2ec` |
| Pass 3 | `4f9213e4ce63b449d5180f59bcca3062e3ee7c4edac77f14415b8e1f9f28b67a` | `ed9c221aef0193fc2765b9433e3c8ad522066c8539f934313dd6489d7eeff778` |

## CPU preflight

Run from this directory. Use Python 3.12 with CPU PyTorch 2.8.0, NumPy 2.2.6 and tokenizers 0.22.2 for real data. Follow the [cache export and qualification procedure](README_ROCM_PASS3.md#running-locally). No corpus, weights or binaries are included.

```powershell
python -B -c "import bench_rocm as be; be.imports(); import mobius_and_t0d2, run_mobius_t0d2, profile_rocm"
python -B qualify_pass3.py --cpu-only
python -B run_mobius_t0d2.py --check --mib 256 --models F0 T0 T0ref --cache-root ../../local_cache_v7
python -B run_mobius_t0d2.py --audit --cache-root ../../local_cache_v7
python -B check_rocm.py --cpu --out work/cpu.json --cache-root ../../local_cache_v7
```

The dense Transformer comes from [Wave 4](../../kora_v23/v9_models.py). Its D2 partition oracle is the [dense frontier optimizer](../../kora_v2_frontier/v10_optim.py). The M0 benchmark imports the separate [frozen MoE reference](../../kora_v2_freeze/reference/v10_models.py). The [archived G4 T0 validation rows](../../benchmarks/kora_v23/t0_validation.json) supply the historical reference alongside the [manifest](../../benchmarks/kora_v23/manifest.json). On 64 MiB the comparison with that 256 MiB G4 row is a plumbing check only. The [64 MiB Pass 1 F0 recording](../../benchmarks/kora_v2_local_64/f0_f4_results.json) serves as a checksum-pinned CPU fixture for that round-trip only. Pass 2 trains its own F0 unless an explicitly supplied reference matches its execution settings.

## Hardware replication

Use a qualified Windows ROCm 7.2.1 stack, a free gfx1100 RX 7900 XTX and a verified local cache. Complete the [Pass 2/3 build, device guards and paired benchmark](README_ROCM_PASS3.md#running-locally) first. Run these commands in order, one process at a time. The shared directory accumulates the same three arms as the original single invocation with `--models F0 T0 T0ref`. Each command reuses only complete compatible results. Use a new directory for changed settings.

```powershell
python -B run_mobius_t0d2.py --run-rocm --mib 256 --seed 4829 --models F0 --micro-b 6 --accum 2 --fast-rocm --benchmarks --save-weights --bench-bs 8 --out runs/wave8
python -B run_mobius_t0d2.py --run-rocm --mib 256 --seed 4829 --models T0 --micro-b 6 --accum 2 --fast-rocm --benchmarks --save-weights --bench-bs 8 --out runs/wave8
python -B run_mobius_t0d2.py --run-rocm --mib 256 --seed 4829 --models T0ref --micro-b 6 --accum 2 --fast-rocm --benchmarks --save-weights --bench-bs 8 --out runs/wave8
```

| CLI | Model | RX Pass 2 validation Mix BPB |
|---|---|---:|
| `T0ref` | Transformer, original optimizer | 1.10657 |
| `T0` | Transformer + Kora optimizer (T0+D2) | 1.05201 |
| `F0` | Frozen Kora v2, no joint draft | 0.99609 |

[Summary](../../benchmarks/kora_v2_local_256/summary.json) · [Per-document nats and byte denominators](../../benchmarks/kora_v2_local_256/by_document.json) · [Paired comparisons](../../benchmarks/kora_v2_local_256/bootstrap.json). The path accounts for 49.4% and 50.6% of the observed gap in sequence. Optimizer, draft, memory and routing differ. A causal attribution would also require F0 with the T0 optimizer and a matched draft.
