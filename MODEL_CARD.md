# Kora-150M v1 model card

[Release files and checksums](https://github.com/SizRex/kora/releases/tag/v0.1.0) · [Evaluation protocols](README.md#caveats-v1) · [Source and weights license](LICENSE) · [Executable notices](kora_rs/THIRD_PARTY_NOTICES.md)

The v1 KORA1 images are English, code and math research models with a 2,048-token context and a byte-level BPE vocabulary of 32,768. The embedded decoder has 189,108,388 parameters including a one-step draft head. The later v2–v2.7 small-arena experiments use different models and validation data.

| Artifact family | Training stage | Intended evaluation |
|---|---|---|
| Base | 10,003,415,040 tokens, 76,320 updates | Completion |
| Instruct | Base followed by 100,663,296 packed SFT tokens, 768 updates | Chat |
| RLVR | Instruct followed by 120 policy updates, 511,092 response tokens | Chat with code and math verification |

Each family ships in BF16, Q8 and Q4_0. Quantization changes the weights and can change generated answers. The [training recipe](kora_150m/README.md), [SFT extraction and RLVR settings](kora_rlvr/README.md#released-rlvr-settings) and [native engine](kora_rs/README.md) describe their respective workflows. These models can produce incorrect or unsafe code. Inspect generated programs and isolate execution. Performance on a single benchmark does not establish suitability for consequential decisions.

## Training data and attribution

The [v1 source manifest](kora_150m/hf_manifest.json) lists the training and evaluation inputs. Its evaluation inventories and one live Parquet listing lack full immutable provenance. The published filtering procedure uses a normalized 13-gram blocklist for the named tasks. It cannot certify absence of cross-source duplicates. GSM8K and WikiText were outside the initial list.

The [RLVR manifest](kora_rlvr/rlvr_manifest.json) declares MBPP (CC BY 4.0), GSM8K (MIT), NuminaMath-CoT (Apache-2.0) and **[KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1)** by Zhangchen Xu, Yang Liu, Yueqin Yin, Mingyuan Zhou and Radha Poovendran. KodCode revision `97d81f0695ddd7c5c02bfe16436db9a17a4a21e5` is licensed under [Creative Commons Attribution-NonCommercial 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [adapter](kora_rlvr/rlvr_data.py) filters questions, reference solutions and tests and converts them into training tasks. No endorsement is implied. No dataset text accompanies the weights.

The [released run](benchmarks/kora_150m_rlvr_summary.json) enabled `use_kodcode`. MBPP supplied at most 464 distinct source items to the code pool of 731. Thus the pool included at least 267 KodCode items under this adapter. The report does not count the tasks sampled from each source or the successful rollouts by source. A new run with `--no-use-kodcode` would be a different policy.

## Scope of permissions

The [custom MITNC-1.0 terms](LICENSE) expressly cover Kora software, documentation and model weights, including an Anthropic / Claude exclusion. This is source-available software. Third-party sources retain their respective licenses. The noncommercial condition applies to the licensed KodCode material. The records alone do not resolve its application to derived weights. A separate rights review for commercial use and redistribution of the RLVR weights remains outstanding. Do not treat this card as commercial clearance. Preserve the Kora attribution and review third-party terms before distributing models or executables.
