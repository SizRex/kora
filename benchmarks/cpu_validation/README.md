# CPU validation record

[Audit resolution](../../docs/AUDIT_RESOLUTION.md) · [Source fingerprints](../public_sources.json) · [Benchmark data](../README.md)

Python 3.12.0, PyTorch 2.8.0+cpu, NumPy 2.2.6, two CPU threads, HIP/ROCR/CUDA visibility disabled. Tokenizers 0.22.2 was used for the real cache. The AMD 7.2.1 offline compiler targeted gfx1100. No GPU runtime was initialized for the tests and no Colab CU were consumed. This record includes CPU tests only. It conveys no new hardware performance or equivalence claim.

## Stage-0 results

The JSON files contain the full stdout from `--out -`. The accompanying text files contain the progress stream, with LF line endings. All four commands exited 0. The real-data run used a read-only verified export. The 64 MiB smoke and preflight checks were independent of the full 256 MiB schedule. Commands below assume the repository root and its conventional cache location.

| Command | JSON | Progress | Result |
|---|---|---|---|
| `python -B kora_v25/check_v25_cpu.py --out -` | [v2.5](v25.json) | [log](v25.txt) | 25/25 arms, 10/10 proofs |
| `python -B kora_v27/check_v26_cpu.py --synthetic-kappa --out -` | [synthetic](v26_synthetic.json) | [log](v26_synthetic.txt) | 23/23, tokenizer identity skipped |
| `python -B kora_v27/check_v26_cpu.py --cache-root local_cache_v7 --out -` | [pinned](v26_pinned.json) | [log](v26_pinned.txt) | 23/23, 11,742 classes, both digests matched |
| `python -B kora_v27/check_v27_cpu.py --out -` | [v2.7](v27.json) | [log](v27.txt) | 24 named and five custom arms passed |

[Wave 8 CPU report](wave8.json) checks both schedules, numerical contracts and five 12×1,024 CPU updates each for T0+D2, F5 and F6 using `run_mobius_t0d2.py --audit`. The F5 test retains its original 2×10⁻⁷ bound. Historical GPU qualification remains separate.

## Verification output

Each successful check below exited 0. Negative controls deliberately exercised the relevant rejection paths. A temporary copy contained only the public CPU sources and selected numerical reports. Missing cache pointers, missing required baselines, changed Pass 2 source, an edited historical audit and a changed portable object were all rejected. Package checks on the two original CPU archives passed (60 hashed files and 144 checks for the frontier, 72 members and 190 checks for the freeze). The empty clones now emit the build instructions before reading generated evidence.

### Rendered figures

`python -B docs/diagrams/render_diagrams.py --verify`

```text
verify: OK, named comparisons, bounds, profiles and labels match
light: 693 labels, minimum contrast 4.631:1
dark: 693 labels, minimum contrast 5.245:1
PASS 20 SVGs match byte for byte (read-only)
```

### Diagram negative controls

`python -B docs/diagrams/test_render_diagrams.py`

```text
test_bad_contrast (__main__.DiagramTests.test_bad_contrast) ... ok
test_duplicate_unsorted_label_and_color (__main__.DiagramTests.test_duplicate_unsorted_label_and_color) ... ok
test_stale_svg_and_unexpected_file (__main__.DiagramTests.test_stale_svg_and_unexpected_file) ... ok
test_swapped_bank_baseline (__main__.DiagramTests.test_swapped_bank_baseline) ... ok
test_swapped_j3_control (__main__.DiagramTests.test_swapped_j3_control) ... ok
test_v1_and_g4_data_substitution (__main__.DiagramTests.test_v1_and_g4_data_substitution) ... ok
test_verify_and_check_read_only (__main__.DiagramTests.test_verify_and_check_read_only) ... ok
test_wrong_ci_bound (__main__.DiagramTests.test_wrong_ci_bound) ... ok

----------------------------------------------------------------------
Ran 8 tests in 2.029s

OK
```

### Archive and resume contract

`python -B kora_v27/test_reproduction.py`

```text
test_cache_compaction_and_final_probabilities (__main__.ResumeTests.test_cache_compaction_and_final_probabilities) ... ok
test_cache_missing_precedes_device (__main__.ResumeTests.test_cache_missing_precedes_device) ... ok
test_checkpoint_digest_is_required_for_reuse (__main__.ResumeTests.test_checkpoint_digest_is_required_for_reuse) ... ok
test_current_import_and_contract_failures (__main__.ResumeTests.test_current_import_and_contract_failures) ... ok
test_denominators_and_order_fail_closed (__main__.ResumeTests.test_denominators_and_order_fail_closed) ... ok
test_guard_rejects_missing_qualification (__main__.ResumeTests.test_guard_rejects_missing_qualification) ... ok
test_historical_import_and_tamper (__main__.ResumeTests.test_historical_import_and_tamper) ... ok
test_missing_base_and_explicit_pair (__main__.ResumeTests.test_missing_base_and_explicit_pair) ... ok
test_reuse_recomputes_bootstrap_and_erosion (__main__.ResumeTests.test_reuse_recomputes_bootstrap_and_erosion) ... ok
test_roundtrip_all_archived_keys_and_flags (__main__.ResumeTests.test_roundtrip_all_archived_keys_and_flags) ... ok
test_schedule_tail_and_snapshot_indices (__main__.ResumeTests.test_schedule_tail_and_snapshot_indices) ... ok
test_seed_suffix_for_both_runners (__main__.ResumeTests.test_seed_suffix_for_both_runners) ... ok
test_smoke_never_completes_full_schedule (__main__.ResumeTests.test_smoke_never_completes_full_schedule) ... ok
test_wave9_preload_contract (__main__.ResumeTests.test_wave9_preload_contract) ... ok

----------------------------------------------------------------------
Ran 14 tests in 9.572s

OK
```

### Offline benchmark replay

`python -B benchmarks/replay.py`

```text
PASS Waves 1-7: 1200 paired document intervals
PASS Wave 8: 25 archived Mix intervals (including cross-budget diagnostics)
PASS Wave 9: 31 Mix entries (Stage 2a also appears in 2b)
PASS Waves 10-11: 460 paired document intervals and win fractions
D1-D4 vs J3: Mix -0.00778162 [-0.00881087, -0.00676881], wins 5000/5000, Wiki -0.01438263
W1 with D1-D5: Mix +0.00356355 [+0.00270424, +0.00447677], wins 0/5000, Wiki -0.00663867
D4 after D1-D3: Mix -0.00065578 [-0.00154529, +0.00025560], wins 4583/5000, Wiki -0.00161066
D5 after D1-D4: Mix +0.00000763 [-0.00088004, +0.00088685], wins 2443/5000, Wiki +0.00291191
D2 after D1+D3: Mix -0.00231630 [-0.00313544, -0.00146426], wins 5000/5000, Wiki -0.00824923
D1-D4 vs J3 excluding all 32 probe documents: Mix -0.00766524 [-0.00872806, -0.00659422], wins 5000/5000, Wiki -0.01441111
Erosion: shared step 3758 +0.00438492, disjoint +0.00556354
PASS ROCm: 6 paired intervals. Champion mean +0.00017570, SD 0.00088897, illustrative t interval [-0.00092811, +0.00127950]
v1 human exact McNemar p bounds [0.125, 0.65873808]
v1 mbpp exact McNemar p bounds [1, 1]
v1 gsm8k exact McNemar p bounds [2.220446e-16, 0.0018002865]
Wave 11 arc acc: 214/159 discordant wins/losses, two-sided p=0.00510544, seven-test adjusted=0.03573811
Wave 11 arc acc_norm: 139/143 discordant wins/losses, two-sided p=0.85825492, seven-test adjusted=1.00000000
Wave 11 hella acc: 187/187 discordant wins/losses, two-sided p=1.00000000, seven-test adjusted=1.00000000
Wave 11 hella acc_norm: 344/333 discordant wins/losses, two-sided p=0.70076293, seven-test adjusted=1.00000000
Wave 11 piqa acc: 93/88 discordant wins/losses, two-sided p=0.76632009, seven-test adjusted=1.00000000
Wave 11 piqa acc_norm: 83/92 discordant wins/losses, two-sided p=0.54547266, seven-test adjusted=1.00000000
Wave 11 lambada exact: 180/157 discordant wins/losses, two-sided p=0.23070502, seven-test adjusted=1.00000000
```

### Public source inventory

`python -B benchmarks/source_records.py`

```text
v25: 23 files, SHA-256 261677ce8a0c43a36dd1975bec87aa0cf0c2be170f7dfe422cf7a912a555a63b
rlvr: 89 files, SHA-256 d005c2dbde058abd7e20e1a2fc3f309f210c323892464441d2677301511a90b7
Wave runner SHA-256 ce27497f6ae62e6fdd3b34993be8453e8a90da12ac37da43e578c08f272e34b7
Pass 3 engine SHA-256 c64b821d432894d4a8729e6125751611f093c010f6cfa55ca4345302b68fad0a
PASS public source record. Historical measurements unchanged.
```

### Pass 2 imports

From `kora_v27/rocm_pass3/`, called `bench_rocm.imports()`, loaded the Wave 8 modules, checked both M0 module paths and printed CPU state.

```text
PASS bench_rocm.imports(): local_arena, mobius_and_t0d2, run_mobius_t0d2, profile_rocm, check_rocm
M0: kora_v2_freeze/reference/v10_models.py kora_v2_freeze/reference/v10_optim.py
torch 2.8.0+cpu threads 2 GPU initialized False
```

### Pass 2 and Pass 3 CPU qualification

From the same directory, `python -B qualify_pass3.py --cpu-only --cache-root ../../local_cache_v7` with a verified local copy of the authorized export.

```text
PASS Pass 2 source manifest (10 files, 17 v11 dependencies), ABI 70 + 25 kernels
PASS Wave 8 imports and static bounds
PASS 64 MiB schedule 065ca990fe19ae602c793e9de6993dc4ac9f8fcf880daf8eb3a6dbe3c02ff3a3 (1372 steps, 16576137 targets)
PASS 256 MiB schedule cd745aacb685325a8d8710717b39168d374fdcbdf8d89dfa989897bd4e16f94f (5368 steps, 65830590 targets)
PASS F0 contract: 103823888 stored, 56637968 active
PASS Champion contract: 103823888 stored, 56637968 active
PASS CPU only. Hardware qualification and trajectories require a separate run.
```

### Offline ELF verification

Rebuilt both objects in an isolated tree with `qualify_pass3.py --cpu-only --rebuild`. Called `baseline()` and `inspect_object(qualified_path(), ABI, WMMA)` to recheck the full pins and ABI.

```text
PASS ELF/ABI and pins: 70 25 kernels
Pass 2 dc4170a346f533b8d07eb5cc022a5f4838282012bf5a476353318b73e988b2ec
Pass 3 ed9c221aef0193fc2765b9433e3c8ad522066c8539f934313dd6489d7eeff778
GPU initialized: False
```

### Isolated checkout and negative controls

An isolated copy without neighboring lab modules ran the following checks. The copy used the in-repository Pass 2 manifest and an explicitly selected SDK. The first rejection cases ran without any dataset. Tampering was performed only on private copies.

```text
PASS qualify_pass3.py --cpu-only exit 0
PASS Pass 2 source manifest (10 files, 17 v11 dependencies), ABI 70 + 25 kernels
PASS Wave 8 imports and static bounds
PASS F0 contract: 103823888 stored, 56637968 active
PASS Champion contract: 103823888 stored, 56637968 active
PASS CPU only. Hardware qualification and trajectories require a separate run.
PASS qualify_pass3.py --cpu-only --rebuild exit 0
PASS Pass 2 source manifest (10 files, 17 v11 dependencies), ABI 70 + 25 kernels
PASS Wave 8 imports and static bounds
PASS F0 contract: 103823888 stored, 56637968 active
PASS Champion contract: 103823888 stored, 56637968 active
PASS Pass 2 ELF and portable SHA-256 dc4170a346f533b8d07eb5cc022a5f4838282012bf5a476353318b73e988b2ec
PASS Pass 3 ELF and local SHA-256 ed9c221aef0193fc2765b9433e3c8ad522066c8539f934313dd6489d7eeff778
PASS CPU only. Hardware qualification and trajectories require a separate run.
PASS rocm_kernels_pass3.py  exit 0 70 verified kernels
PASS check_rocm_pass3.py  exit 0
REJECT run_v26_rocm.py --mib 64 exit 2 current_256.json
REJECT run_v27_rocm.py --mib 64 exit 2 current_256.json
REJECT run_v27_rocm.py --arms CUSTOM:j3+d1+d2+d3+d4 exit 2 Paired comparison requires V26_J3
REJECT check_v26_cpu.py  exit 2 --synthetic-kappa
PASS rocm_kernels_pass3.py --build exit 0
REJECT rocm_kernels_pass3.py  exit 1 changed local_arena.py
REJECT rocm_kernels_pass3.py  exit 1 changed historical Pass 2 audit
REJECT rocm_kernels_pass3.py  exit 1 changed public P2 binary
PASS check_rocm.py --cpu --out exit 0
PASS isolated Wave 8 model causality and BOS checks: 9/9
CPU archive preflight and 15 real-schedule updates in the isolated tree
PASS CPU audit Wave 8, T0+D2, F5 and F6, 5 updates each, no GPU initialization
PASS temporary tree removed.
```

### Wave 8 CPU forward checks

`python -B check_rocm.py --cpu --out work/causality.json` in the isolated tree. A wrapper counted all nine rows.

```text
=== PRE-FLIGHT CAUSALITY & BOS ISOLATION AUDIT (STRICT 0.0 ON CPU) ===
  F0_KoraV2_Freeze           | params=103,823,888 | future_leak=0.00e+00 | bos_leak=0.00e+00
  F1_PostMoE_FastWeight      | params=103,823,900 | future_leak=0.00e+00 | bos_leak=0.00e+00
  F2_SharedExpertGate        | params=103,827,984 | future_leak=0.00e+00 | bos_leak=0.00e+00
  F3_DeepSeek_SigmoidMoE     | params=103,823,896 | future_leak=0.00e+00 | bos_leak=0.00e+00
  F4_CanonKV                 | params=103,848,464 | future_leak=0.00e+00 | bos_leak=0.00e+00
T0_D2_Control 0.0 0.0
T0_VanillaTransformer 0.0 0.0
F5_MobiusPool 0.0 0.0
F6_SignedMobius 0.0 0.0
PASS 9/9 CPU reference forward checks
```

### Input preflight

The four [archived arm lists](../../kora_v27/README.md#local-hardware-replication) and two fresh pair plans were parsed with `--preflight`. The 9059 case tests key selection and packing only.

```text
cache_digest=66b98126c881d579a0c65f21091cff7f440967038c64c8603a2264b7ca6b3178 schedule_sha=cd745aacb685325a8d8710717b39168d374fdcbdf8d89dfa989897bd4e16f94f steps=5368 tokens=65830590 baseline=V25_Base
PASS CPU preflight: 12 arms. No device opened or results written.
cache_digest=66b98126c881d579a0c65f21091cff7f440967038c64c8603a2264b7ca6b3178 schedule_sha=065ca990fe19ae602c793e9de6993dc4ac9f8fcf880daf8eb3a6dbe3c02ff3a3 steps=1372 tokens=16576137 baseline=V25_Base
PASS CPU preflight: 20 arms. No device opened or results written.
cache_digest=66b98126c881d579a0c65f21091cff7f440967038c64c8603a2264b7ca6b3178 schedule_sha=cd745aacb685325a8d8710717b39168d374fdcbdf8d89dfa989897bd4e16f94f steps=5368 tokens=65830590 baseline=V26_J3
PASS CPU preflight: 17 arms. No device opened or results written.
cache_digest=66b98126c881d579a0c65f21091cff7f440967038c64c8603a2264b7ca6b3178 schedule_sha=065ca990fe19ae602c793e9de6993dc4ac9f8fcf880daf8eb3a6dbe3c02ff3a3 steps=25 tokens=307200 baseline=V26_J3
PASS CPU preflight: 19 arms. No device opened or results written.
cache_digest=66b98126c881d579a0c65f21091cff7f440967038c64c8603a2264b7ca6b3178 schedule_sha=cd745aacb685325a8d8710717b39168d374fdcbdf8d89dfa989897bd4e16f94f steps=5368 tokens=65830590 baseline=V26_J3
PASS CPU preflight: 2 arms. No device opened or results written.
cache_digest=66b98126c881d579a0c65f21091cff7f440967038c64c8603a2264b7ca6b3178 schedule_sha=5ef5ef325f486a712c50b2a5ad69d4523a763f335ab1e3107d83853db653c132 steps=5362 tokens=65830590 baseline=V26_J3_s9059
PASS CPU preflight: 2 arms. No device opened or results written.
PASS 399 ordered validation IDs, 4 archived command lines and 2 fresh pair plans
GPU initialized: False
```

### Training recipes and geometry

Parsed five source recipes offline, compared all RLVR settings, checked the Wave 9 plan and built three production fixtures on the PyTorch meta device.

```text
PASS v1 offline CLI parse: 5 recipes, both training stages B32 x A2 + compile + CE 2048
PASS RLVR offline settings: 34 fields, 89 source files, no launch
PASS Wave 9 F0 and champion dry plan, --turbo pass2
PASS CPU meta swiglu 510417178 160061722
PASS CPU meta relu2 510417178 160061722
PASS CPU meta smaller-table 502028570 151673114
GPU initialized: False
```

### KORA1 round-trip

`python -B kora_150m/restore_instruct.py kora-150m-instruct-bf16.bin --out runs/recovered/sft` on a local release image. The reconstructed container digest can differ across PyTorch builds.

```text
PASS strict CPU load and BF16 KORA1 round-trip 5c4de347ae13adaa3e13c212e554d47513a49bee8192b2c71bbf0185c0203ff4
tokenizer.json SHA-256 e23b53f061b4ddd92e730108df0cd8ad8f5af23b307e90e67c87decd109d9833
reconstructed model_bf16.pt SHA-256 892bcbd0e2d065354334ff7371428970b80c205a705545719233902a1e2c9818
```

### Vulkan input inventory

Ran `check_pass2.py fixtures` and `check_pass2.py check-inputs` with the two historical binaries and the trained and synthetic images. Reading bytes did not execute either EXE.

```text
PASS both binary hashes and all six input digests. No executable launched.
```

### Syntax and CLI discovery

Parsed and compiled Python ASTs in memory, then checked help for Wave scripts, the legacy CPU audit and new entry points.

```text
PASS Python syntax: 290 files, no warnings
PASS 25 CLI help paths, no GPU or network launches
```

### Figure layout

All 20 SVGs rasterized with resvg on CPU. At eightfold measurement scale, 1,386 Segoe UI and Arial label checks found zero text intersections over 0.15 px on both axes and zero background overflows over 1.5 px. The contrast regression uses the sampled background behind each label. Font substitutions and all browser sizes are outside this test.

### Publication scan

`python -B tools/check_publication.py` with [the pinned Markdown dependencies](../../docs/README.md#publication-checks).

```text
744 publishable files, 42 Markdown documents, 852 relative links including 35 fragments
Cyrillic=0, drive paths=0, emails=0, credential patterns=0
PASS publication scan, 0 issues
```
