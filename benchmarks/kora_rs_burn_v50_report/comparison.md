# Training run comparison

Speedup and BPB changes use the first run as baseline. Negative BPB changes indicate improvement.

| Run | Steps | Tokens | tok/s | Speedup | Final BPB | Final BPB delta | Best Mix BPB | Mix BPB delta |
|:----|------:|-------:|------:|--------:|----------:|-------:|-------------:|-------:|
| Dense Transformer (s4829) | 600 | 19660800 | 150956.10 | 1.0000x | 1.519499 | +0.000000 | 1.519499 | +0.000000 |
| v3.0 Control (s4829) | 600 | 19660800 | 58715.11 | 0.3890x | 1.263903 | -0.255596 | 1.263903 | -0.255596 |
| v3.0 Control (s9059) | 600 | 19660800 | 68091.57 | 0.4511x | 1.263519 | -0.255980 | 1.263519 | -0.255980 |
| v4.0 Hybrid-Loop2 18L (s4829) | 600 | 19660800 | 45513.36 | 0.3015x | 1.259680 | -0.259819 | 1.259680 | -0.259819 |
| v4.0 Hybrid-Loop2 18L (s9059) | 600 | 19660800 | 44823.84 | 0.2969x | 1.259371 | -0.260128 | 1.259371 | -0.260128 |
| v4.5 Full KDA+SharedKV (s4829) | 600 | 19660800 | 39881.19 | 0.2642x | 1.257836 | -0.261663 | 1.257836 | -0.261663 |
| v4.5 Full KDA+SharedKV (s9059) | 600 | 19660800 | 39745.89 | 0.2633x | 1.257717 | -0.261782 | 1.257717 | -0.261782 |
| v5.0 Iso-Lean-A (s4829) | 600 | 19660800 | 44925.05 | 0.2976x | 1.256423 | -0.263076 | 1.256423 | -0.263076 |
| v5.0 Iso-Lean-A (s9059) | 600 | 19660800 | 44663.68 | 0.2959x | 1.257889 | -0.261610 | 1.257889 | -0.261610 |
| v5.0 Ouro Adaptive (s4829) | 600 | 19660800 | 41126.44 | 0.2724x | 1.257358 | -0.262141 | 1.257358 | -0.262141 |

Without a current summary, throughput is the mean of logged rates. Missing final BPB falls back to the last training sample.

## Four-domain evaluation

Each row uses the candidate with the lowest Mix BPB for that run.

| Run | Candidate | Step | Tokens | Context | Mix BPB | EN | Cosmo | Code | OOD Wiki BPB | Mix gain | Wiki gain |
|:----|:----------|-----:|-------:|--------:|--------:|---:|------:|-----:|-------------:|---------:|----------:|
| Dense Transformer (s4829) | Raw | 600 | 19660800 | 1024 | 1.51950 | 1.69100 | 1.34867 | 1.41578 | 2.08660 | 0.00000 | 0.00000 |
| v3.0 Control (s4829) | Raw | 600 | 19660800 | 1024 | 1.26390 | 1.47499 | 1.14944 | 1.02130 | 1.64883 | 0.22824 | 0.49329 |
| v3.0 Control (s9059) | Raw | 600 | 19660800 | 1024 | 1.26352 | 1.47338 | 1.14935 | 1.02276 | 1.64231 | 0.23255 | 0.49131 |
| v4.0 Hybrid-Loop2 18L (s4829) | Raw | 600 | 19660800 | 1024 | 1.25968 | 1.47106 | 1.14495 | 1.01686 | 1.63668 | 0.22994 | 0.49185 |
| v4.0 Hybrid-Loop2 18L (s9059) | Power-EMA short | 600 | 19660800 | 1024 | 1.25937 | 1.46738 | 1.14510 | 1.02208 | 1.63338 | 0.23226 | 0.48593 |
| v4.5 Full KDA+SharedKV (s4829) | Raw | 600 | 19660800 | 1024 | 1.25784 | 1.46913 | 1.14331 | 1.01494 | 1.64123 | 0.22768 | 0.49511 |
| v4.5 Full KDA+SharedKV (s9059) | Raw | 600 | 19660800 | 1024 | 1.25772 | 1.46702 | 1.14330 | 1.01828 | 1.63700 | 0.23114 | 0.48400 |
| v5.0 Iso-Lean-A (s4829) | Power-EMA medium | 600 | 19660800 | 1024 | 1.25642 | 1.46843 | 1.14156 | 1.01264 | 1.63630 | 0.23069 | 0.49835 |
| v5.0 Iso-Lean-A (s9059) | Raw | 600 | 19660800 | 1024 | 1.25789 | 1.46699 | 1.14521 | 1.01673 | 1.62446 | 0.22884 | 0.48400 |
| v5.0 Ouro Adaptive (s4829) | Raw | 600 | 19660800 | 1024 | 1.25736 | 1.47010 | 1.14302 | 1.01163 | 1.63435 | 0.22689 | 0.49777 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bpb_comparison_dark.svg">
  <img alt="Training bits per byte" src="bpb_comparison_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="throughput_comparison_dark.svg">
  <img alt="Training throughput" src="throughput_comparison_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="eval4_comparison_dark.svg">
  <img alt="Four-domain bits per byte" src="eval4_comparison_light.svg">
</picture>
