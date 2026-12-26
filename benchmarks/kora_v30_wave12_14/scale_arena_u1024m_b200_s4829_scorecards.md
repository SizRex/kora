# Kora scale verdicts

## V30_E2_E3_E4_E5 vs V27_Base — KILL

263,395,946 training targets. All deltas are candidate minus baseline.

### 1. Headline quality

| Baseline Mix | Candidate Mix | ΔBPB | p(beat) | Paired 95% CI |
|---:|---:|---:|---:|---:|
| 0.947311 | 0.947829 | +0.000519 | 0.1490 | [-0.000463, +0.001458] |

Paired document draws 5,000, seed 4829. Mix weights are 45% English, 30% Cosmo and 25% code.

| en | cosmo | code | rare |
|---:|---:|---:|---:|
| +0.001612 | -0.000718 | +0.000036 | +0.002557 |

| Task | Δ accuracy (pp) | Δ normalized (pp) | Δ exact (pp) | Δ BPB |
|---|---:|---:|---:|---:|
| arc | +0.968 | +0.968 | n/a | n/a |
| hella | +0.219 | -0.418 | n/a | n/a |
| piqa | -0.762 | -1.795 | n/a | n/a |
| lambada | n/a | n/a | -1.029 | n/a |
| human | n/a | n/a | n/a | -0.010844 |
| mbpp | n/a | n/a | n/a | +0.000632 |

### 2. Trajectory

OLS slope in BPB per natural log token. The 20–80% window drives the rule.

| Window | LR-matched | Matched n | Raw | Raw n |
|---|---:|---:|---:|---:|
| 20–80% | -0.000087 | 7 | -0.000087 | 7 |
| 50–100% | +0.003299 | 7 | +0.003299 | 7 |

LR confound warning False. Pair erosion +0.001027.

### 3. Generalization and length

| Δ Wiki | Wiki doc wins | Δ raw probe | Δ selected probe | Prefix | Δ 1K | Δ <4 KiB | Δ ≥4 KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| +0.000536 | 0.4194 | +0.000223 | +0.000398 | 1024 | +0.000398 | -0.000200 | +0.000136 |

### 4. Representation and cost

| Arm | Mean uniq | Agree % | Head PR | Gate | L3/L6/L9 μE % | cos L6–L9 | MoE CV | Min count | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V27_Base | 58.27 | 60.90 | 14.10 | 0.08670 | 29.8/24.5/19.7 | 0.7238 | 0.000237 | 0 | 226456.0 |
| V30_E2_E3_E4_E5 | 63.73 | 79.80 | 20.98 | 0.13968 | 27.2/19.7/18.7 | 0.7143 | 0.000229 | 0 | 208835.3 |

Stored change +0.00%. Time overhead +8.44%. Erosion change against a shared reference n/a.

Scale signals 1/3. generalization = False, catching up = False, structural cure = True.

Promotion checks. negative mix = False, paired confidence = False, slope ok = True, benchmark ok = True.

## V30_E2_E4_E5_ZC4_V5 vs V27_Base — SCALE-WATCH

263,395,946 training targets. All deltas are candidate minus baseline.

### 1. Headline quality

| Baseline Mix | Candidate Mix | ΔBPB | p(beat) | Paired 95% CI |
|---:|---:|---:|---:|---:|
| 0.947311 | 0.945677 | -0.001633 | 1.0000 | [-0.002575, -0.000752] |

Paired document draws 5,000, seed 4829. Mix weights are 45% English, 30% Cosmo and 25% code.

| en | cosmo | code | rare |
|---:|---:|---:|---:|
| -0.000504 | -0.003241 | -0.001736 | -0.002172 |

| Task | Δ accuracy (pp) | Δ normalized (pp) | Δ exact (pp) | Δ BPB |
|---|---:|---:|---:|---:|
| arc | +1.726 | +0.253 | n/a | n/a |
| hella | +0.110 | +0.060 | n/a | n/a |
| piqa | +0.000 | -0.598 | n/a | n/a |
| lambada | n/a | n/a | +0.039 | n/a |
| human | n/a | n/a | n/a | -0.014864 |
| mbpp | n/a | n/a | n/a | -0.000663 |

### 2. Trajectory

OLS slope in BPB per natural log token. The 20–80% window drives the rule.

| Window | LR-matched | Matched n | Raw | Raw n |
|---|---:|---:|---:|---:|
| 20–80% | +0.001976 | 7 | +0.001976 | 7 |
| 50–100% | +0.002840 | 7 | +0.002840 | 7 |

LR confound warning False. Pair erosion +0.000156.

### 3. Generalization and length

| Δ Wiki | Wiki doc wins | Δ raw probe | Δ selected probe | Prefix | Δ 1K | Δ <4 KiB | Δ ≥4 KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.003337 | 0.7581 | +0.000072 | +0.000027 | 1024 | +0.000027 | -0.002119 | -0.001727 |

### 4. Representation and cost

| Arm | Mean uniq | Agree % | Head PR | Gate | L3/L6/L9 μE % | cos L6–L9 | MoE CV | Min count | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V27_Base | 58.27 | 60.90 | 14.10 | 0.08670 | 29.8/24.5/19.7 | 0.7238 | 0.000237 | 0 | 226456.0 |
| V30_E2_E4_E5_ZC4_V5 | 63.93 | 78.83 | 21.28 | 0.11820 | 28.8/20.2/19.3 | 0.7318 | 0.000262 | 0 | 208859.6 |

Stored change +0.00%. Time overhead +8.42%. Erosion change against a shared reference n/a.

Scale signals 2/3. generalization = True, catching up = False, structural cure = True.

Promotion checks. negative mix = True, paired confidence = True, slope ok = False, benchmark ok = True.

## L1_LoopCore2x vs V27_Base — KILL

263,395,946 training targets. All deltas are candidate minus baseline.

### 1. Headline quality

| Baseline Mix | Candidate Mix | ΔBPB | p(beat) | Paired 95% CI |
|---:|---:|---:|---:|---:|
| 0.947311 | 0.962462 | +0.015152 | 0.0000 | [+0.014013, +0.016283] |

Paired document draws 5,000, seed 4829. Mix weights are 45% English, 30% Cosmo and 25% code.

| en | cosmo | code | rare |
|---:|---:|---:|---:|
| +0.014887 | +0.017811 | +0.012437 | +0.010566 |

| Task | Δ accuracy (pp) | Δ normalized (pp) | Δ exact (pp) | Δ BPB |
|---|---:|---:|---:|---:|
| arc | +0.000 | +0.168 | n/a | n/a |
| hella | +0.259 | -0.040 | n/a | n/a |
| piqa | -0.707 | -0.925 | n/a | n/a |
| lambada | n/a | n/a | -0.330 | n/a |
| human | n/a | n/a | n/a | +0.014203 |
| mbpp | n/a | n/a | n/a | +0.026746 |

### 2. Trajectory

OLS slope in BPB per natural log token. The 20–80% window drives the rule.

| Window | LR-matched | Matched n | Raw | Raw n |
|---|---:|---:|---:|---:|
| 20–80% | +0.005162 | 7 | +0.005162 | 7 |
| 50–100% | +0.012995 | 7 | +0.012995 | 7 |

LR confound warning False. Pair erosion +0.005327.

### 3. Generalization and length

| Δ Wiki | Wiki doc wins | Δ raw probe | Δ selected probe | Prefix | Δ 1K | Δ <4 KiB | Δ ≥4 KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| +0.019488 | 0.0323 | +0.016282 | +0.016114 | 1024 | +0.016114 | +0.015317 | +0.014359 |

### 4. Representation and cost

| Arm | Mean uniq | Agree % | Head PR | Gate | L3/L6/L9 μE % | cos L6–L9 | MoE CV | Min count | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V27_Base | 58.27 | 60.90 | 14.10 | 0.08670 | 29.8/24.5/19.7 | 0.7238 | 0.000237 | 0 | 226456.0 |
| L1_LoopCore2x | 62.60 | 75.67 | 16.72 | 0.13079 | 27.4/24.1/20.9 | 0.8792 | 0.000300 | 3 | 226895.5 |

Stored change -33.31%. Time overhead -0.19%. Erosion change against a shared reference n/a.

Scale signals 1/3. generalization = False, catching up = False, structural cure = True.

Promotion checks. negative mix = False, paired confidence = False, slope ok = False, benchmark ok = True.

## EV_GrandStack vs V27_Base — SCALE-WATCH

263,395,946 training targets. All deltas are candidate minus baseline.

### 1. Headline quality

| Baseline Mix | Candidate Mix | ΔBPB | p(beat) | Paired 95% CI |
|---:|---:|---:|---:|---:|
| 0.947311 | 0.944450 | -0.002860 | 1.0000 | [-0.003858, -0.001805] |

Paired document draws 5,000, seed 4829. Mix weights are 45% English, 30% Cosmo and 25% code.

| en | cosmo | code | rare |
|---:|---:|---:|---:|
| -0.001914 | -0.003534 | -0.003756 | +0.003267 |

| Task | Δ accuracy (pp) | Δ normalized (pp) | Δ exact (pp) | Δ BPB |
|---|---:|---:|---:|---:|
| arc | +1.473 | -0.253 | n/a | n/a |
| hella | +0.299 | -0.189 | n/a | n/a |
| piqa | -0.871 | -1.632 | n/a | n/a |
| lambada | n/a | n/a | -0.524 | n/a |
| human | n/a | n/a | n/a | -0.010437 |
| mbpp | n/a | n/a | n/a | +0.006858 |

### 2. Trajectory

OLS slope in BPB per natural log token. The 20–80% window drives the rule.

| Window | LR-matched | Matched n | Raw | Raw n |
|---|---:|---:|---:|---:|
| 20–80% | +0.000946 | 7 | +0.000946 | 7 |
| 50–100% | +0.002076 | 7 | +0.002076 | 7 |

LR confound warning False. Pair erosion +0.001141.

### 3. Generalization and length

| Δ Wiki | Wiki doc wins | Δ raw probe | Δ selected probe | Prefix | Δ 1K | Δ <4 KiB | Δ ≥4 KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.001636 | 0.6452 | -0.003219 | -0.002942 | 1024 | -0.002942 | -0.003156 | -0.003373 |

### 4. Representation and cost

| Arm | Mean uniq | Agree % | Head PR | Gate | L3/L6/L9 μE % | cos L6–L9 | MoE CV | Min count | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V27_Base | 58.27 | 60.90 | 14.10 | 0.08670 | 29.8/24.5/19.7 | 0.7238 | 0.000237 | 0 | 226456.0 |
| EV_GrandStack | 64.00 | 78.33 | 20.61 | 0.35938 | 36.7/28.6/23.6 | 0.7537 | 0.000235 | 1 | 200467.9 |

Stored change +0.00%. Time overhead +12.96%. Erosion change against a shared reference n/a.

Scale signals 2/3. generalization = True, catching up = False, structural cure = True.

Promotion checks. negative mix = True, paired confidence = True, slope ok = False, benchmark ok = True.
