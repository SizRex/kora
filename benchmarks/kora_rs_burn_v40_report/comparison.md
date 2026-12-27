# Training run comparison

Speedup and BPB changes use the first run as baseline. Negative BPB changes indicate improvement.

| Run | Steps | Tokens | tok/s | Speedup | Final BPB | Final BPB delta | Best Mix BPB | Mix BPB delta |
|:----|------:|-------:|------:|--------:|----------:|-------:|-------------:|-------:|
| Dense Transformer (s4829) | 600 | 19660800 | 150956.10 | 1.0000x | 1.519499 | +0.000000 | 1.519499 | +0.000000 |
| v3.0 Control (s4829) | 600 | 19660800 | 58715.11 | 0.3890x | 1.263903 | -0.255596 | 1.263903 | -0.255596 |
| v3.0 Control (s9059) | 600 | 19660800 | 68091.57 | 0.4511x | 1.263519 | -0.255980 | 1.263519 | -0.255980 |
| v4.0 Hybrid 12L (s4829) | 600 | 19660800 | 65203.62 | 0.4319x | 1.261908 | -0.257591 | 1.261908 | -0.257591 |
| v4.0 Hybrid-Loop2 18L (s4829) | 600 | 19660800 | 45513.36 | 0.3015x | 1.259680 | -0.259819 | 1.259680 | -0.259819 |
| v4.0 Hybrid-Loop2 18L (s9059) | 600 | 19660800 | 44823.84 | 0.2969x | 1.259371 | -0.260128 | 1.259371 | -0.260128 |
| v4.0 Hybrid-Loop3 24L (s4829) | 600 | 19660800 | 34292.03 | 0.2272x | 1.258905 | -0.260594 | 1.258905 | -0.260594 |
| v4.0 Hybrid-Loop3 24L (s9059) | 600 | 19660800 | 34372.18 | 0.2277x | 1.260910 | -0.258589 | 1.260910 | -0.258589 |

Without a current summary, throughput is the mean of logged rates. Missing final BPB falls back to the last training sample.

## Four-domain evaluation

Each row uses the candidate with the lowest Mix BPB for that run.

| Run | Candidate | Step | Tokens | Context | Mix BPB | EN | Cosmo | Code | OOD Wiki BPB | Mix gain | Wiki gain |
|:----|:----------|-----:|-------:|--------:|--------:|---:|------:|-----:|-------------:|---------:|----------:|
| Dense Transformer (s4829) | Raw | 600 | 19660800 | 1024 | 1.51950 | 1.69100 | 1.34867 | 1.41578 | 2.08660 | 0.00000 | 0.00000 |
| v3.0 Control (s4829) | Raw | 600 | 19660800 | 1024 | 1.26390 | 1.47499 | 1.14944 | 1.02130 | 1.64883 | 0.22824 | 0.49329 |
| v3.0 Control (s9059) | Raw | 600 | 19660800 | 1024 | 1.26352 | 1.47338 | 1.14935 | 1.02276 | 1.64231 | 0.23255 | 0.49131 |
| v4.0 Hybrid 12L (s4829) | Power-EMA short | 600 | 19660800 | 1024 | 1.26191 | 1.47245 | 1.15018 | 1.01700 | 1.64802 | 0.23129 | 0.49494 |
| v4.0 Hybrid-Loop2 18L (s4829) | Raw | 600 | 19660800 | 1024 | 1.25968 | 1.47106 | 1.14495 | 1.01686 | 1.63668 | 0.22994 | 0.49185 |
| v4.0 Hybrid-Loop2 18L (s9059) | Power-EMA short | 600 | 19660800 | 1024 | 1.25937 | 1.46738 | 1.14510 | 1.02208 | 1.63338 | 0.23226 | 0.48593 |
| v4.0 Hybrid-Loop3 24L (s4829) | Raw | 600 | 19660800 | 1024 | 1.25890 | 1.47059 | 1.14427 | 1.01544 | 1.64505 | 0.23145 | 0.49593 |
| v4.0 Hybrid-Loop3 24L (s9059) | Raw | 600 | 19660800 | 1024 | 1.26091 | 1.46914 | 1.14705 | 1.02272 | 1.63435 | 0.23273 | 0.48294 |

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
