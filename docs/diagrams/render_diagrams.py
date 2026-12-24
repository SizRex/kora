#!/usr/bin/env python3
"""Render Kora's README figures as light and GitHub-dark SVG pairs.

Figures written next to this script:

    kora_architecture_{light,dark}.svg     The frozen Kora v2 architecture (510M-A160M + KoraFlash)
    kora_block_anatomy_{light,dark}.svg    One decoder layer: Standard Transformer vs Kora v2 sparse MoE
    kora_vs_transformer_{light,dark}.svg   60.31M-active head-to-head at 131.8M tokens
    kora_learning_curves_{light,dark}.svg  Validation BPB vs tokens and vs GPU wall-clock time

All four figures share one design system: a cool-gray stage, borderless panels,
white cards with hairline strokes, cobalt blue for computation, emerald for
memory, charcoal for the output endpoint and the Standard Transformer, and thin
orthogonal connectors.

Benchmark numbers come from three 512 MiB arenas that share data, tokenizer,
schedule, seed and GPU model:

    benchmarks/kora_v23_512          Standard Transformer, Kora Dense (v2.3)
    benchmarks/kora_v2_frontier_512  Kora Dense + FastWeight
    benchmarks/kora_v2_freeze_512    Kora v2 sparse MoE with joint MTP and without it

plus kora_v2_freeze_512/wall_clock.json and the 510M-A160M throughput records
in benchmarks/kora_v2_preflight. The values, including the 21 validation probes
of every run, are embedded below verbatim, so the script needs no inputs.
`--verify` re-reads every source file and compares each embedded value
exactly. It also checks that the architecture facts drawn in Figures 1 and 2
still appear in docs/kora_v2_architecture_freeze.md and
docs/kora_v2_koraflash_spec.md.

Usage:
    python render_diagrams.py            write the 8 SVG files
    python render_diagrams.py --verify   check the embedded data, then write
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent                  # the kora/ directory
BENCH = ROOT / "benchmarks"
DOCS = ROOT / "docs"

# ---------------------------------------------------------------------------
# Data. Exact copies from benchmarks/<arena>/summary.json: weighted_bpb,
# domains.{code,wiki}.bpb, rare_bpb, benchmarks.{human,mbpp}.bpb,
# benchmarks.arc.acc, cost.{params,active_params,mtp_params,
# matrix_plus_conv_token,logical_layers}, train.{seconds,tokens} and
# train.validation. Never edit by hand; `--verify` proves they still match.
# ---------------------------------------------------------------------------

ORDER = ("T0", "C5", "D4", "E1", "E4")
RUNS = {
    "T0": ("kora_v23_512", "T0_VanillaTransformer"),
    "C5": ("kora_v23_512", "C5_NorMuon_CWD"),
    "D4": ("kora_v2_frontier_512", "D4_FastWeight_SemBank"),
    "E1": ("kora_v2_freeze_512", "E1_MoE_DS41_pRoPE"),
    "E4": ("kora_v2_freeze_512", "E4_MoE_NoMTP"),
}
NAMES = {   # legends and learning curves
    "T0": "Standard Transformer",
    "C5": "Kora Dense (v2.3)",
    "D4": "Kora Dense + FastWeight",
    "E1": "Kora v2 MoE (Joint MTP)",
    "E4": "Kora v2 MoE (No-MTP / KoraFlash)",
}
MILESTONES = {  # the progression in Figure 3
    "T0": "Standard Transformer",
    "C5": "Kora Dense (v2.3)",
    "D4": "Kora Dense + FastWeight",
    "E1": "Kora v2 Sparse MoE",
    "E4": "No-MTP / KoraFlash track",
}
MANIFESTS = {  # manifest.json: run_id and the first 8 hex digits of source_sha
    "kora_v23_512": ("arena_v9_512_top4", "be153540"),
    "kora_v2_frontier_512": ("arena_v11_d0d2d4_512_s4829", "52c446f6"),
    "kora_v2_freeze_512": ("freeze_e0e1e2e4_512_s4829", "e64bb90f"),
}

SUMMARY = {
    "T0": {
        "mix": 1.037717385491881,
        "code": 0.7777583625156779,
        "wiki": 1.533090555355234,
        "rare": 0.835023506547433,
        "human": 0.9131818520990698,
        "mbpp": 1.2605629901854687,
        "arc": 0.35185185185185186,
        "params": 60310672,
        "active": None,
        "mtp_params": 3672704,
        "flops": 138413056,
        "layers": 12,
        "seconds": 477.5665115039992,
        "tokens": 131761154,
    },
    "C5": {
        "mix": 0.9799675193282935,
        "code": 0.7136161933089025,
        "wiki": 1.439878098666697,
        "rare": 0.6926977431570187,
        "human": 0.8147125717215652,
        "mbpp": 1.1755916632289947,
        "arc": 0.3472222222222222,
        "params": 60310672,
        "active": None,
        "mtp_params": 3672704,
        "flops": 119924866,
        "layers": 12,
        "seconds": 712.1136451759994,
        "tokens": 131761154,
    },
    "D4": {
        "mix": 0.9512037952577517,
        "code": 0.6897592253926789,
        "wiki": 1.4133298130184058,
        "rare": 0.6560811065398493,
        "human": 0.8012557712599905,
        "mbpp": 1.1424179150405396,
        "arc": 0.3779461279461279,
        "params": 60310672,
        "active": None,
        "mtp_params": 3672704,
        "flops": 120039554,
        "layers": 12,
        "seconds": 739.2604494810003,
        "tokens": 131761154,
    },
    "E1": {
        "mix": 0.9338499725747031,
        "code": 0.673022768547205,
        "wiki": 1.4000564800533912,
        "rare": 0.6482335728816049,
        "human": 0.7672849521219168,
        "mbpp": 1.1179804666700035,
        "arc": 0.3640572390572391,
        "params": 107496592,
        "active": 60310672,
        "mtp_params": 3672704,
        "flops": 119924866,
        "layers": 12,
        "seconds": 1063.292282467999,
        "tokens": 131761154,
    },
    "E4": {
        "mix": 0.9349829225404364,
        "code": 0.67673170115904,
        "wiki": 1.3987653155752329,
        "rare": 0.6506283094138501,
        "human": 0.7961555379913714,
        "mbpp": 1.105788673971419,
        "arc": 0.39814814814814814,
        "params": 103823888,
        "active": 56637968,
        "mtp_params": 0,
        "flops": 119924866,
        "layers": 12,
        "seconds": 995.8676302300009,
        "tokens": 131761154,
    },
}

CURVES = {  # train.validation probes: (step, tokens, seconds, mix_bpb, wiki_bpb)
    "T0": (
        (0, 0, 2.589124129000993, 3.4479547223631792, 3.8152512450402534),
        (536, 6586368, 28.551006483998208, 1.8579945229466879, 2.4772311962130344),
        (1073, 13185024, 52.19374860899916, 1.5175257012749002, 2.0504890483559053),
        (1609, 19771392, 75.79240501399909, 1.3969542316013144, 1.9062758518684821),
        (2145, 26357760, 99.40985341499982, 1.336823000750775, 1.8804523543484437),
        (2682, 32956416, 123.0813428529982, 1.3140853479122698, 1.8136459635874238),
        (3218, 39542784, 146.71267537099993, 1.2845080635056143, 1.7741404621839916),
        (3754, 46129152, 170.33435057099996, 1.2527861383280294, 1.7446056788693238),
        (4291, 52727808, 193.98800907300028, 1.2435874107083558, 1.7502648151021927),
        (4827, 59314176, 217.60367799400046, 1.2140112469533624, 1.748934934087137),
        (5364, 65912832, 241.26809975500146, 1.1974645733016742, 1.7113621507063574),
        (5900, 72499200, 264.88582743499865, 1.1872714862841687, 1.7060066432647445),
        (6436, 79085568, 288.50957935399856, 1.1631011379645124, 1.6399568407456573),
        (6973, 85684224, 312.1705556650013, 1.1414183004799128, 1.6586571451462784),
        (7509, 92270592, 335.78471112699845, 1.1309613726035794, 1.6132773707640111),
        (8045, 98856960, 359.3920736500004, 1.109691231928677, 1.5951585721020414),
        (8582, 105455616, 383.05630286000087, 1.0951052565823556, 1.5955568812384284),
        (9118, 112041984, 406.6806304890015, 1.0829247752500004, 1.5767267169382149),
        (9654, 118628352, 430.3024060889984, 1.07145627557716, 1.556823494509875),
        (10191, 125227008, 453.9627947100016, 1.0585420592993688, 1.549552207585261),
        (10727, 131761154, 477.5662257440017, 1.0566032187238086, 1.5251765865214795),
    ),
    "C5": (
        (0, 0, 0.5924998959999357, 2.7181043983564774, 2.8178332048130197),
        (536, 6586368, 41.03423583100084, 1.50491266915131, 1.8758938614420602),
        (1073, 13185024, 76.39946202400097, 1.3339010784614176, 1.7848212001914698),
        (1609, 19771392, 111.68737025500013, 1.2566080883559707, 1.6936162757441613),
        (2145, 26357760, 146.98940754200157, 1.2120896842558504, 1.6747777618134367),
        (2682, 32956416, 182.362103473999, 1.1909253750486992, 1.6441025251989632),
        (3218, 39542784, 217.66937189999953, 1.1683148788851956, 1.6086759428083688),
        (3754, 46129152, 252.97235298799933, 1.142329173522714, 1.5826783691555701),
        (4291, 52727808, 288.33064816200203, 1.1314079485264212, 1.5787601086735104),
        (4827, 59314176, 323.63003154000035, 1.1103640293554309, 1.5739585057173444),
        (5364, 65912832, 358.9928738039998, 1.0971368743557903, 1.5478266722835798),
        (5900, 72499200, 394.2826870839999, 1.08584861581281, 1.5448567650674174),
        (6436, 79085568, 429.58197609299896, 1.0658716637659595, 1.5157624872488638),
        (6973, 85684224, 464.93922121799915, 1.0536022350907555, 1.5223837078205813),
        (7509, 92270592, 500.2293287579996, 1.0436612365673714, 1.4936939031226193),
        (8045, 98856960, 535.5114671699994, 1.0302641097277339, 1.4894301577986446),
        (8582, 105455616, 570.8691537750019, 1.0196574654742983, 1.4783605162277267),
        (9118, 112041984, 606.1648216440008, 1.0120593085029426, 1.4689286089198428),
        (9654, 118628352, 641.4652618520013, 1.0034449173054245, 1.460861680335107),
        (10191, 125227008, 676.8212578070015, 0.9972154999404667, 1.4577937315328873),
        (10727, 131761154, 712.1133082870001, 0.9946983586028857, 1.4472286461821045),
    ),
    "D4": (
        (0, 0, 0.5921143970044795, 2.727296489227289, 2.8355784411838383),
        (536, 6586368, 42.58193683800346, 1.4341925001827165, 1.8180790957722088),
        (1073, 13185024, 79.2899771490047, 1.2938146800389814, 1.7401357441183372),
        (1609, 19771392, 115.92148272700433, 1.2316074058787874, 1.6544632875073684),
        (2145, 26357760, 152.55337125500228, 1.190682996811204, 1.6440364764533404),
        (2682, 32956416, 189.25834794699767, 1.1769718535705347, 1.6401222843636216),
        (3218, 39542784, 225.90135867200297, 1.1517484675738716, 1.5934155905523555),
        (3754, 46129152, 262.5411820990048, 1.122142579714365, 1.5763568501180574),
        (4291, 52727808, 299.2285669740013, 1.1141315845255757, 1.5545929133266685),
        (4827, 59314176, 335.85394532400096, 1.0894948222017116, 1.5599787332834512),
        (5364, 65912832, 372.57334764199913, 1.0757627476241727, 1.5201089533994736),
        (5900, 72499200, 409.31975957500254, 1.066355709421363, 1.5177854590315594),
        (6436, 79085568, 445.98954682399926, 1.0453281456947794, 1.4828381340582215),
        (6973, 85684224, 482.68636874799995, 1.0273545500064578, 1.4973483100709344),
        (7509, 92270592, 519.3151027600034, 1.0194065530127006, 1.459730153208348),
        (8045, 98856960, 555.9359960139991, 1.003864625405993, 1.4493627183656723),
        (8582, 105455616, 592.638029968999, 0.9909819530297597, 1.4510644479493195),
        (9118, 112041984, 629.2785229880028, 0.9812571557171801, 1.4319161480377387),
        (9654, 118628352, 665.9220127060034, 0.9723472464851007, 1.4299843805055157),
        (10191, 125227008, 702.6298795000039, 0.9649309785497, 1.429408519880446),
        (10727, 131761154, 739.2600722610005, 0.9627641634554833, 1.4161757799870602),
    ),
    "E1": (
        (0, 0, 0.7324446139973588, 2.712474260698376, 2.8035883337425833),
        (536, 6586368, 59.52543461800087, 1.4263581584774776, 1.81715444892852),
        (1073, 13185024, 112.41936231799627, 1.2882374586036058, 1.7406010425061822),
        (1609, 19771392, 165.1993714939963, 1.2260607706106326, 1.6707229647636692),
        (2145, 26357760, 218.0066000739971, 1.1782649114340864, 1.653496305545897),
        (2682, 32956416, 270.9002353449978, 1.1626382219200382, 1.638664781581595),
        (3218, 39542784, 323.6939631579953, 1.1374683902796554, 1.5811544280920862),
        (3754, 46129152, 376.4868035709951, 1.1091048195596789, 1.5696206893628404),
        (4291, 52727808, 429.38068229099736, 1.0993718463165845, 1.55282429479469),
        (4827, 59314176, 482.18730101099936, 1.0773183321047322, 1.5483464467764463),
        (5364, 65912832, 535.0755809529946, 1.059184990568769, 1.5157240259562819),
        (5900, 72499200, 587.8726185349951, 1.0476302986349268, 1.5128525120044065),
        (6436, 79085568, 640.6912590619977, 1.0254127263884913, 1.475564294549932),
        (6973, 85684224, 693.5830215530004, 1.012203569574266, 1.4774791437124235),
        (7509, 92270592, 746.3586117499945, 1.0038250957152144, 1.4561144851706462),
        (8045, 98856960, 799.1390361659942, 0.9833917470839472, 1.4417023278026215),
        (8582, 105455616, 852.0285769369948, 0.9708474395256075, 1.429952108434276),
        (9118, 112041984, 904.8271044689973, 0.9612978966570958, 1.4194367807610226),
        (9654, 118628352, 957.6184684069958, 0.9520965950247272, 1.4192095727475316),
        (10191, 125227008, 1010.5068645110005, 0.9451086257554712, 1.4156427338767832),
        (10727, 131761154, 1063.2919070779972, 0.9408960552836163, 1.4034623307133895),
    ),
    "E4": (
        (0, 0, 0.7335420450035599, 2.712474260698376, 2.8035883337425833),
        (536, 6586368, 55.72968206900259, 1.4298384984457715, 1.8251500591398886),
        (1073, 13185024, 105.25763064700004, 1.2903788098400824, 1.749786507906058),
        (1609, 19771392, 154.67714092000097, 1.2294194957205842, 1.6666003676254657),
        (2145, 26357760, 204.12512265599798, 1.1817197148233014, 1.6554282287052675),
        (2682, 32956416, 253.6641492609997, 1.164516691852532, 1.638192761964651),
        (3218, 39542784, 303.1086890480001, 1.1393884913763672, 1.5869887140838639),
        (3754, 46129152, 352.5518595350004, 1.1112074627589545, 1.5715423236782755),
        (4291, 52727808, 402.09254707999935, 1.1001260265094308, 1.5481063554555448),
        (4827, 59314176, 451.5374365270036, 1.0792081220451597, 1.5428486876611034),
        (5364, 65912832, 501.0742487230018, 1.0659586456758543, 1.511909526636149),
        (5900, 72499200, 550.5072199119968, 1.0498486031630159, 1.5071727258268854),
        (6436, 79085568, 599.9816765119976, 1.0279081144514337, 1.4763795184997497),
        (6973, 85684224, 649.6003709139986, 1.0111311684584412, 1.4737505285432386),
        (7509, 92270592, 699.0486009219967, 1.003146246381136, 1.45886148969177),
        (8045, 98856960, 748.4772632340027, 0.9859164126539159, 1.448806890639895),
        (8582, 105455616, 798.016353701998, 0.974821890196454, 1.435533745837471),
        (9118, 112041984, 847.461043629999, 0.9633140917823266, 1.4246648532941133),
        (9654, 118628352, 896.913281717003, 0.9541670475157563, 1.4199668743845324),
        (10191, 125227008, 946.4380335780006, 0.9492967779674581, 1.4181249221959429),
        (10727, 131761154, 995.8672112700006, 0.9443341697052736, 1.4055452377103743),
    ),
}

WALL = {  # kora_v2_freeze_512/wall_clock.json: equal_wall, No-MTP (candidate) vs joint MTP (reference)
    "seconds": 995.8672112700006,
    "candidate_mix": 0.9443341697052736,
    "reference_mix": 0.9470429148339203,
    "probe_mix_delta": -0.002708745128646717,
    "reference_targets": 123400481.90329863,
}
THROUGHPUT = {  # 510M-A160M preflight on the G4 Blackwell GPU, 4K context
    "moe_global": 109887.0,   # g4_v2_matrix_results.json  Global4K_NoMTP_B16xA2  tok_s
    "moe_swa": 122088.0,      # g4_v2_matrix_results.json  SWA3to1_NoMTP_B16xA2   tok_s
    "dense": 79863.0,         # g4_v3_preflight_results.json  Dense_248M_4K_NoMTP  tok_s
    "step_tokens": 131072,    # g4_v3_preflight_results.json  Dense_248M_4K_NoMTP  toks_per_step
}
# E1 train.timing_windows: optimizer_fraction of each window, and valid_targets / steps.
OPTIMIZER_FRACTION = (0.28076646847663045, 0.2800301630564593, 0.27815909051340804)
ARENA_STEP_TOKENS = 12288
SEMBANK_DEAD = 0.0          # E1 train.semantic_dead.union

# Architecture facts drawn in Figures 1 and 2, as they appear in the docs once
# Markdown emphasis and code ticks are removed (compared case-insensitively).
DOC_FACTS = {
    "kora_v2_architecture_freeze.md": (
        "14 decoder layers, d = 768, GQA 12 Q / 4 KV heads",
        "32,768 English/Python/Math byte-level BPE (tied input embedding & LM head)",
        "50% Partial RoPE",
        "L0–L1 dense (d_ff = 3,168)",
        "1 shared expert (1,440) + top-2 of 24 routed experts (864)",
        "F.grouped_mm",
        "loss-free EMA bias balancing (0 aux loss)",
        "mHC2 (exact 2-stream doubly-stochastic hyper-connections, spectral norm ≤ 1.0)",
        "BOS-aware CanonConv (k = 4) before attention & FFN",
        "RMS QK-Norm + Head-Wise Output Gate",
        "Static Engram (262,144×64 @ L1, 131,072×64 @ L10)",
        "SharedSemBank (Latin-Square XOR, 4×128×128×128) @ L3, L7, L10",
        "CopyDoc + Witness + Detached ConfidenceGuard (global document pointer)",
        "DepthRoute (stride 3, 5 checkpoints L0, L3, L6, L9, L12)",
        "~152M active per token",
        "Q8 (recommended): 484.7 MiB",
        "Default to Global 4K",
        "3:1 SWA-1024",
        "Per-Expert 3D NorMuon + CWD",
        "Head-Wise Q/K NorMuon",
        "gamma = 0.98",
        "6.89M 1-layer KoraFlash",
    ),
    "kora_v2_koraflash_spec.md": (
        "6,892,188",
        "Read five pre-route states after pretraining",
        "every draft length 2..8",
        "Exact suffix hints",
        "Transactional multi-row verifier",
        "0,3,6,9,12",
    ),
}

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------

THEMES = {
    "light": {
        "canvas": "#ffffff",
        "stage": "#f7f9fc",
        "panel": "#e9eef4",
        "band": "#dbe3eb",
        "card": "#ffffff",
        "ink": "#17212b",
        "ink2": "#3b4855",
        "ink3": "#5c6b7a",
        "line": "#29343f",
        "neutral": "#8a97a5",
        "hair": "#e4e9ef",
        "axis": "#aeb8c3",
        "blue": "#1d74c6",
        "blue_fill": "#edf4fc",
        "green": "#13865b",
        "green_fill": "#e9f6f0",
        "endpoint": "#212b34",
        "endpoint_stroke": "#212b34",
        "on_endpoint": "#ffffff",
        "on_endpoint2": "#b9c4ce",
        # Kora milestones are one ordinal blue ramp; the No-MTP track is green and dashed.
        "series": {"T0": "#3e4a57", "C5": "#82b3e4", "D4": "#4a90d6", "E1": "#1d74c6", "E4": "#13865b"},
    },
    "dark": {
        "canvas": "#0d1117",
        "stage": "#10161e",
        "panel": "#161c26",
        "band": "#1d2531",
        "card": "#0f141b",
        "ink": "#e6edf3",
        "ink2": "#b6c0ca",
        "ink3": "#8b98a6",
        "line": "#8e9bab",
        "neutral": "#5d6a79",
        "hair": "#1f2731",
        "axis": "#3b4654",
        "blue": "#58a6ff",
        "blue_fill": "#0f2238",
        "green": "#3fb978",
        "green_fill": "#0f211b",
        "endpoint": "#29323f",
        "endpoint_stroke": "#3c4757",
        "on_endpoint": "#f0f6fc",
        "on_endpoint2": "#a9b5c1",
        "series": {"T0": "#b1bac4", "C5": "#2f66a0", "D4": "#3e87d6", "E1": "#58a6ff", "E4": "#3fb978"},
    },
}
SERIES_W = {"T0": 2.0, "C5": 2.0, "D4": 2.0, "E1": 2.6, "E4": 2.4}
SERIES_DASH = {"E4": "6 3.5"}

FONT_STACK = '-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans",Helvetica,Arial,sans-serif'
MINUS = "\u2212"

# Conservative advance widths per 1000 em: the wider of Segoe UI and Arial
# (bold: the widest of Segoe UI Semibold, Segoe UI Bold and Arial Bold). Used
# only to prove at render time that every label fits inside its box.
_GLYPHS = ' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~\u2013\u2014\u2212\xd7\xb7\u2192\u2190\u2191\u2193\u03bb\xb2\xb3\u2295\u2264\u2265\u2016\u2082\u2026\u2019\u0394\u221a\u2211\u2248\xb1\u03b3\u03c3\u03a3'
_W_REG = [278, 284, 392, 591, 556, 889, 800, 230, 333, 333, 417, 684, 278, 400, 278, 390, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 684, 684, 684, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 898, 748, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 302, 379, 302, 684, 556, 333, 556, 588, 500, 589, 556, 313, 589, 566, 242, 242, 500, 242, 861, 566, 586, 588, 589, 348, 500, 339, 566, 500, 723, 500, 500, 500, 334, 260, 334, 684, 556, 1000, 684, 684, 333, 1000, 1000, 500, 500, 500, 366, 366, 750, 685, 685, 459, 750, 1000, 229, 668, 650, 713, 685, 684, 560, 600, 650]
_W_BOLD = [278, 333, 493, 592, 575, 889, 850, 293, 369, 369, 455, 707, 278, 404, 278, 443, 575, 575, 575, 575, 576, 575, 575, 575, 575, 575, 333, 333, 707, 707, 707, 611, 975, 722, 722, 722, 737, 667, 611, 778, 766, 317, 556, 722, 611, 957, 790, 778, 667, 778, 722, 667, 611, 723, 667, 1005, 667, 667, 611, 369, 436, 369, 707, 556, 333, 556, 620, 556, 619, 556, 383, 619, 611, 284, 284, 559, 284, 916, 611, 611, 620, 619, 398, 556, 389, 611, 556, 797, 556, 556, 500, 389, 326, 389, 707, 556, 1000, 707, 707, 333, 1000, 1000, 500, 500, 556, 404, 404, 750, 708, 708, 596, 750, 1000, 290, 719, 650, 713, 708, 707, 600, 640, 690]
_REG = dict(zip(_GLYPHS, _W_REG))
_BOLD = dict(zip(_GLYPHS, _W_BOLD))
_SAFETY = 1.04  # headroom for wider system fonts such as SF Pro
_RICH = re.compile(r"([_^])\{([^}]*)\}")


class LayoutError(RuntimeError):
    """A label would not fit where the layout puts it."""


def parse_rich(s: str) -> list[tuple[str, str]]:
    """Split 'P_{LM} + x^{2}' into (text, kind) runs; kind is '', 'sub' or 'sup'."""
    runs, pos = [], 0
    for m in _RICH.finditer(s):
        if m.start() > pos:
            runs.append((s[pos:m.start()], ""))
        runs.append((m.group(2), "sub" if m.group(1) == "_" else "sup"))
        pos = m.end()
    if pos < len(s):
        runs.append((s[pos:], ""))
    return runs


def text_width(s: str, size: float, weight: int = 400) -> float:
    table = _BOLD if weight >= 600 else _REG
    total = 0.0
    for chunk, kind in parse_rich(s):
        scale = 0.72 if kind else 1.0
        total += sum(table.get(ch, 640) for ch in chunk) * size * scale / 1000
    return total * _SAFETY


def num(v: float) -> str:
    """Compact SVG number."""
    out = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if out in ("-0", "") else out


def signed(v: float, digits: int) -> str:
    """Fixed-point number with a typographic minus and an explicit plus."""
    out = f"{v:+.{digits}f}"
    return out.replace("-", MINUS)


def change(new: float, old: float) -> float:
    """Relative change in percent."""
    return (new - old) / old * 100


def interp(curve, xi: int, x: float, yi: int = 3) -> float:
    """Linear interpolation of probe field yi at position x of field xi."""
    for a, b in zip(curve, curve[1:]):
        if a[xi] <= x <= b[xi]:
            t = (x - a[xi]) / (b[xi] - a[xi])
            return a[yi] + t * (b[yi] - a[yi])
    raise ValueError(f"{x} outside the probed range")


# ---------------------------------------------------------------------------
# SVG writer
# ---------------------------------------------------------------------------


class Svg:
    def __init__(self, key: str, width: int, height: int, theme: str, title: str, desc: str):
        self.key, self.w, self.h = key, width, height
        self.c = THEMES[theme]
        self.title, self.desc = title, desc
        self.items: list[str] = []
        self.markers: dict[tuple[str, float], str] = {}
        self.clips: list[str] = []

    # -- defs ---------------------------------------------------------------
    def marker(self, color: str, size: float) -> str:
        key = (color, size)
        if key not in self.markers:
            self.markers[key] = f"{self.key}-a{len(self.markers)}"
        return self.markers[key]

    def clip(self, x: float, y: float, w: float, h: float) -> str:
        cid = f"{self.key}-c{len(self.clips)}"
        self.clips.append(
            f'<clipPath id="{cid}"><rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}"/></clipPath>'
        )
        return cid

    # -- primitives ---------------------------------------------------------
    def rect(self, x, y, w, h, fill, stroke=None, sw=1.0, rx=0.0, dash=None):
        a = f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}"'
        if rx:
            a += f' rx="{num(rx)}"'
        a += f' fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{num(sw)}"'
            if dash:
                a += f' stroke-dasharray="{dash}"'
        self.items.append(a + "/>")

    def circle(self, cx, cy, r, fill, stroke=None, sw=1.0):
        a = f'<circle cx="{num(cx)}" cy="{num(cy)}" r="{num(r)}" fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{num(sw)}"'
        self.items.append(a + "/>")

    def path(self, pts, color, sw=1.4, arrow=None, dash=None, join="miter", cap="butt", clip=None, opacity=None):
        d = "M" + " L".join(f"{num(x)},{num(y)}" for x, y in pts)
        a = f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{num(sw)}"'
        if join != "miter":
            a += f' stroke-linejoin="{join}"'
        if cap != "butt":
            a += f' stroke-linecap="{cap}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if opacity is not None:
            a += f' stroke-opacity="{num(opacity)}"'
        if arrow:
            a += f' marker-end="url(#{self.marker(color, arrow)})"'
        if clip:
            a += f' clip-path="url(#{clip})"'
        self.items.append(a + "/>")

    def text(self, x, y, s, size, fill, weight=400, anchor="start", max_w=None, tabular=False, halo=None):
        """Draw a label; `halo` paints a surface-colored outline so gridlines stop short of the glyphs."""
        width = text_width(s, size, weight)
        if max_w is not None and width > max_w + 0.01:
            raise LayoutError(f"{self.key}: {s!r} needs {width:.1f}px, has {max_w:.1f}px")
        a = f'<text x="{num(x)}" y="{num(y)}" font-size="{num(size)}" fill="{fill}"'
        if weight != 400:
            a += f' font-weight="{weight}"'
        if anchor != "start":
            a += f' text-anchor="{anchor}"'
        if tabular:
            a += ' class="n"'
        if halo:
            a += f' stroke="{halo}" stroke-width="4" stroke-linejoin="round" paint-order="stroke"'
        body, offset = [], 0.0
        for chunk, kind in parse_rich(s):
            target = {"": 0.0, "sub": 0.3 * size, "sup": -0.38 * size}[kind]
            attrs = ""
            if target != offset:
                attrs += f' dy="{num(target - offset)}"'
                offset = target
            if kind:
                attrs += f' font-size="{num(size * 0.72)}"'
            body.append(f"<tspan{attrs}>{escape(chunk)}</tspan>" if attrs else escape(chunk))
        self.items.append(a + ">" + "".join(body) + "</text>")
        return width

    def open_group(self, clip=None):
        self.items.append(f'<g clip-path="url(#{clip})">' if clip else "<g>")

    def close_group(self):
        self.items.append("</g>")

    def render(self) -> str:
        c = self.c
        head = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" role="img" aria-labelledby="{self.key}-t {self.key}-d">',
            f'<title id="{self.key}-t">{escape(self.title)}</title>',
            f'<desc id="{self.key}-d">{escape(self.desc)}</desc>',
            "<defs>",
            f"<style>text{{font-family:{FONT_STACK}}}.n{{font-variant-numeric:tabular-nums}}</style>",
        ]
        for (color, size), mid in self.markers.items():
            head.append(
                f'<marker id="{mid}" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="{num(size)}" '
                f'markerHeight="{num(size)}" markerUnits="userSpaceOnUse" orient="auto">'
                f'<path d="M0,1 L10,5 L0,9 Z" fill="{color}"/></marker>'
            )
        head += self.clips
        head.append("</defs>")
        head.append(f'<rect width="{self.w}" height="{self.h}" fill="{c["canvas"]}"/>')
        return "\n".join(head + self.items + ["</svg>"]) + "\n"


# ---------------------------------------------------------------------------
# Shared components
# ---------------------------------------------------------------------------

CARD_KINDS = {
    # fill, stroke, title ink, sub ink
    "compute": ("card", "blue", "blue", "ink3"),
    "memory": ("green_fill", "green", "green", "ink3"),
    "neutral": ("card", "neutral", "ink", "ink3"),
    "state": ("card", "line", "ink", "ink3"),
    "endpoint": ("endpoint", "endpoint_stroke", "on_endpoint", "on_endpoint2"),
    "band": ("band", None, "ink", "ink3"),
}


def header(s: Svg, title: str, subtitle: str, size: float = 22) -> None:
    s.text(32, 45, title, size, s.c["ink"], 700, max_w=s.w - 64)
    s.text(32, 68, subtitle, 13, s.c["ink2"], max_w=s.w - 64)


def footer(s: Svg, *notes: str) -> None:
    """One or two lines of small print under the stage."""
    for i, note in enumerate(notes):
        s.text(32, s.h - 17 - 14 * (len(notes) - 1 - i), note, 10.5, s.c["ink3"], max_w=s.w - 64)


def stage(s: Svg, x, y, w, h) -> None:
    s.rect(x, y, w, h, s.c["stage"], rx=8)


def panel(s: Svg, x, y, w, h, title=None, meta=None) -> None:
    s.rect(x, y, w, h, s.c["panel"], rx=5)
    meta_w = 0.0
    if meta:
        meta_w = s.text(x + w - 16, y + 24, meta, 11.5, s.c["ink3"], 500, anchor="end", tabular=True)
    if title:
        s.text(x + 16, y + 24, title, 14, s.c["ink"], 600, max_w=w - 48 - meta_w)


def card(s: Svg, x, y, w, h, title, *subs, kind="compute", size=13.0, sub_size=11.0, pad=10, weight=600, rx=3.0,
         dash=None):
    """A labeled box. Each sub is a string or (string, ink_key)."""
    fill, stroke, tcol, scol = (s.c[k] if k else None for k in CARD_KINDS[kind])
    s.rect(x, y, w, h, fill, stroke, sw=1.4, rx=rx, dash=dash)
    lines = [(title, size, weight, tcol)]
    for sub in subs:
        text, ink = (sub, None) if isinstance(sub, str) else sub
        lines.append((text, sub_size, 400, s.c[ink] if ink else scol))
    gaps = [ln[1] + 4.5 for ln in lines[1:]]
    block = 0.72 * size + sum(gaps)
    base = y + h / 2 - block / 2 + 0.72 * size
    for i, (text, fs, fw, ink) in enumerate(lines):
        if i:
            base += gaps[i - 1]
        s.text(x + w / 2, base, text, fs, ink, fw, anchor="middle", max_w=w - 2 * pad)


def pill(s: Svg, x_right, y_mid, label, fill, ink, size=10.0) -> None:
    """A small rounded tag whose right edge sits at x_right."""
    w = text_width(label, size, 600) + 16
    s.rect(x_right - w, y_mid - 9, w, 18, fill, rx=9)
    s.text(x_right - w / 2, y_mid + 3.5, label, size, ink, 600, anchor="middle")


def arrow(s: Svg, pts, color=None, size=7.0, sw=1.4) -> None:
    s.path(pts, color or s.c["line"], sw=sw, arrow=size)


def dot(s: Svg, x, y, color, r=2.6) -> None:
    s.circle(x, y, r, color)


def ringed(s: Svg, x, y, color, surface, r=4.5) -> None:
    """A data marker with a 2px surface ring, legible where it crosses lines."""
    s.circle(x, y, r + 2, surface)
    s.circle(x, y, r, color)


def plus_node(s: Svg, x, y, r=9.0) -> None:
    s.circle(x, y, r, s.c["card"], s.c["line"], sw=1.4)
    s.path([(x - r + 4, y), (x + r - 4, y)], s.c["line"], sw=1.4)
    s.path([(x, y - r + 4), (x, y + r - 4)], s.c["line"], sw=1.4)


def lin(d0: float, d1: float, r0: float, r1: float):
    k = (r1 - r0) / (d1 - d0)
    return lambda v: r0 + (v - d0) * k


def enter_from_top(points, y_max):
    """Drop the leading probes above y_max and start the line where it crosses y_max."""
    for i, (x, v) in enumerate(points):
        if v <= y_max:
            break
    else:
        raise ValueError("curve never enters the plot")
    if i == 0:
        return points
    (xa, va), (xb, vb) = points[i - 1], points[i]
    t = (y_max - va) / (vb - va)
    return [(xa + t * (xb - xa), y_max)] + points[i:]


def series_key(s: Svg, x, y, k, length=22.0) -> None:
    """The line sample used in legends and callouts."""
    s.path([(x, y), (x + length, y)], s.c["series"][k], sw=SERIES_W[k], dash=SERIES_DASH.get(k), cap="butt")


# ---------------------------------------------------------------------------
# Figure 1: the frozen Kora v2 architecture
# ---------------------------------------------------------------------------

ARCH = {  # numbers printed in Figures 1 and 2; DOC_FACTS ties each one to the docs
    "layers": 14, "d": 768, "q_heads": 12, "kv_heads": 4, "vocab": 32768,
    "dense_ff": 3168, "shared_ff": 1440, "routed_ff": 864, "experts": 24, "top_k": 2,
    "engram": ((262_144, 64, 1), (131_072, 64, 10)),
    "readers": (3, 7, 10), "taps": (0, 3, 6, 9, 12),
    "q8_mib": 484.7, "flash_params": 6_892_188, "draft": (2, 8),
}


def build_architecture(theme: str) -> str:
    W, H = 1000, 736
    title = "The Frozen Kora v2 Architecture"
    taps = ARCH["taps"]
    s = Svg("arch", W, H, theme, title,
            "Byte-level BPE tokens, the input embedding and a two-stream mHC seed feed two dense ReLU-squared "
            "layers (L0-L1) and twelve sparse ReLU-squared mixture-of-experts layers (L2-L13). Static Engram "
            "tables inject at L1 and L10, the SharedSemBank is read at L3, L7 and L10, and the DepthRoute bus "
            "keeps checkpoints of L0, L3, L6, L9 and L12. The output fuses the tied LM head with the CopyDoc "
            "pointer, Witness and a detached ConfidenceGuard. After pretraining, the KoraFlash sidecar reads "
            "the DepthRoute taps and optional CopyDoc hints to draft tokens that one target pass verifies.")
    c = s.c
    blue, green, line = c["blue"], c["green"], c["line"]
    header(s, title,
           "510M-A160M sparse ReLU\u00b2 mixture of experts: ~510M parameters stored, ~152M active per token. "
           "Blue is computation, green is memory.")
    stage(s, 24, 84, W - 48, H - 130)
    footer(s, f"Frozen Kora v2 \u00b7 {ARCH['layers']}L \u00d7 d={ARCH['d']} \u00b7 GQA {ARCH['q_heads']}/"
              f"{ARCH['kv_heads']} \u00b7 50% Partial RoPE \u00b7 4K Context (Global default; 3:1 SWA-1024 Day-1 "
              f"gated) \u00b7 {ARCH['q8_mib']:.0f} MiB Q8 resident")

    # Columns.
    mx0, mx1 = 44, 214            # memory cards
    gx = 230                      # gutter for the one memory wire that changes rows
    tp0, tp1 = 244, 504           # trunk panels
    sx0, sx1 = 260, 488           # layer slabs
    tcx = (sx0 + sx1) / 2         # trunk spine
    rx = 526                      # DepthRoute rail
    op0, op1 = 548, 958           # output lane panel
    cx0, cx1 = 564, 942           # output lane cards
    # Rows: one slab per layer, L13 at the top.
    P, SH = 26, 18
    ys = {k: 197 + (13 - k) * P for k in range(2, 14)}
    moe_top, moe_bot = 104, ys[2] + SH / 2 + 14
    dense_top = moe_bot + 14
    ys[1] = dense_top + 45
    ys[0] = ys[1] + P
    dense_bot = ys[0] + SH / 2 + 14
    in_y0, in_y1 = dense_bot + 18, dense_bot + 56

    # ---- Trunk ------------------------------------------------------------
    panel(s, tp0, moe_top, tp1 - tp0, moe_bot - moe_top, "Sparse MoE Core", "L2\u2013L13")
    for i, note in enumerate((
        f"1 shared ReLU\u00b2 expert \u00b7 d_ff {ARCH['shared_ff']:,}",
        f"top-{ARCH['top_k']} of {ARCH['experts']} routed \u00b7 d_ff {ARCH['routed_ff']} \u00b7 F.grouped_mm",
        "loss-free EMA bias balancing \u00b7 0 aux loss",
    )):
        s.text(sx0, moe_top + 44 + 14 * i, note, 10.5, c["ink3"], max_w=sx1 - sx0)
    s.rect(tp0, dense_top, tp1 - tp0, dense_bot - dense_top, c["panel"], rx=5)
    s.text(sx0, dense_top + 22, "Dense Prelude", 13.5, c["ink"], 600, max_w=tcx - sx0 - 12)
    s.text(sx1, dense_top + 22, f"d_ff {ARCH['dense_ff']:,}", 11.5, c["ink3"], 500, anchor="end")

    s.path([(tcx, ys[0]), (tcx, ys[1])], line, sw=1.4)
    s.path([(tcx, ys[2]), (tcx, ys[13])], line, sw=1.4)
    arrow(s, [(tcx, ys[1] - SH / 2), (tcx, ys[2] + SH / 2)], size=6)
    for k in range(14):
        fill = c["blue_fill"] if k < 2 else c["card"]
        s.rect(sx0, ys[k] - SH / 2, sx1 - sx0, SH, fill, blue, sw=1.2, rx=3)
        s.text(tcx, ys[k] + 4, f"L{k}", 10.5, blue, 600, anchor="middle")

    # ---- Input ------------------------------------------------------------
    bpe, emb, seed = (mx0, in_y0, 124, in_y1 - in_y0), (188, in_y0, 136, in_y1 - in_y0), \
        (344, in_y0, tp1 - 344, in_y1 - in_y0)
    in_mid = (in_y0 + in_y1) / 2
    arrow(s, [(bpe[0] + bpe[2], in_mid), (emb[0], in_mid)], size=6)
    arrow(s, [(emb[0] + emb[2], in_mid), (seed[0], in_mid)], size=6)
    seed_x = seed[0] + seed[2] / 2
    arrow(s, [(seed_x, in_y0), (seed_x, ys[0] + SH / 2)], size=6)
    card(s, *bpe, "Byte-Level BPE", f"V = {ARCH['vocab']:,}", size=12.5, sub_size=10.5)
    card(s, *emb, "Input Embedding", f"d = {ARCH['d']}", size=12.5, sub_size=10.5)
    card(s, *seed, "2-Stream mHC Seed", "two residual streams", size=12.5, sub_size=10.5)

    # ---- Memory column -----------------------------------------------------
    (e1_rows, e1_dim, e1_at), (e2_rows, e2_dim, e2_at) = ARCH["engram"]
    e2 = (mx0, 120, mx1 - mx0, 76)
    sem = (mx0, ys[10] - 13, mx1 - mx0, ys[3] - ys[10] + 26)
    e1 = (mx0, ys[1] - 38, mx1 - mx0, 76)
    e2_out = e2[1] + e2[3] / 2
    arrow(s, [(mx1, e2_out), (gx, e2_out), (gx, ys[e2_at] - 5), (sx0, ys[e2_at] - 5)], green, size=6)
    arrow(s, [(mx1, ys[10] + 5), (sx0, ys[10] + 5)], green, size=6)
    for k in ARCH["readers"][:-1]:
        arrow(s, [(mx1, ys[k]), (sx0, ys[k])], green, size=6)
    arrow(s, [(mx1, ys[e1_at]), (sx0, ys[e1_at])], green, size=6)
    card(s, *e2, "Static Engram #2", f"{e2_rows / 1000:.0f}K \u00d7 {e2_dim} table", f"injected at L{e2_at}",
         kind="memory", size=12.5, sub_size=10.5)
    card(s, *sem, "SharedSemBank", "Latin-Square XOR", "4\u00d7128\u00d7128\u00d7128",
         f"{SEMBANK_DEAD:.0%} dead slots", "reads at " + ", ".join(f"L{k}" for k in ARCH["readers"]),
         kind="memory", size=12.5, sub_size=10.5)
    card(s, *e1, "Static Engram #1", f"{e1_rows / 1000:.0f}K \u00d7 {e1_dim} table", f"injected at L{e1_at}",
         kind="memory", size=12.5, sub_size=10.5)

    # ---- DepthRoute bus ----------------------------------------------------
    s.path([(rx, ys[taps[-1]]), (rx, ys[taps[0]])], green, sw=1.6)
    for k in taps:
        s.path([(sx1, ys[k]), (rx, ys[k])], green, sw=1.4)
        dot(s, rx, ys[k], green)

    # ---- Output lane --------------------------------------------------------
    op_bot = ys[13] + 18 + 28 + 40 + 28 + 44 + 16
    panel(s, op0, moe_top, op1 - op0, op_bot - moe_top, "Output & Context Copy", "global document pointer")
    fin = (cx0, ys[13] - 18, 136, 36)
    lm = (cx0, fin[1] + fin[3] + 26, 136, 40)
    copy = (724, lm[1], cx1 - 724, 40)
    mix = (cx0, lm[1] + lm[3] + 28, 212, 44)
    guard = (800, mix[1], cx1 - 800, 44)
    end = (cx0, op_bot + 18, cx1 - cx0, 38)
    branch_y = (moe_bot + dense_top) / 2   # the rail branches off between the trunk panels, clear of every slab
    dr = (cx0, branch_y - 30, 296, 60)
    flash = (cx0, dr[1] + dr[3] + 22, cx1 - cx0, in_y1 - (dr[1] + dr[3] + 22))
    lm_x, copy_x = lm[0] + lm[2] / 2, 752
    arrow(s, [(sx1, ys[13]), (fin[0], ys[13])])
    arrow(s, [(lm_x, fin[1] + fin[3]), (lm_x, lm[1])], size=6)
    arrow(s, [(fin[0] + fin[2], ys[13]), (812, ys[13]), (812, copy[1])], size=6)
    arrow(s, [(lm_x, lm[1] + lm[3]), (lm_x, mix[1])], size=6)
    arrow(s, [(copy_x, copy[1] + copy[3]), (copy_x, mix[1])], green, size=6)
    arrow(s, [(871, copy[1] + copy[3]), (871, guard[1])], green, size=6)
    arrow(s, [(guard[0], mix[1] + 22), (mix[0] + mix[2], mix[1] + 22)], green, size=6)
    s.text((guard[0] + mix[0] + mix[2]) / 2, mix[1] + 15, "\u03bb", 12, green, 700, anchor="middle")
    s.text(lm_x + 6, mix[1] - 9, "P_{LM}", 10.5, c["ink3"])
    s.text(copy_x + 6, mix[1] - 9, "P_{copy}", 10.5, c["ink3"])
    mix_x = mix[0] + mix[2] / 2
    arrow(s, [(mix_x, mix[1] + mix[3]), (mix_x, end[1])])
    card(s, *fin, "Final RMSNorm", size=12.5)
    card(s, *lm, "Tied LM Head", f"{ARCH['vocab']:,} tokens", size=12.5, sub_size=10.5)
    card(s, *copy, "CopyDoc + Witness", "copies from the document", kind="memory", size=12.5, sub_size=10.5)
    card(s, *mix, "Calibrated Mix", "(1 \u2212 \u03bb)\u00b7P_{LM} + \u03bb\u00b7P_{copy}", size=12.5)
    card(s, *guard, "ConfidenceGuard", "detached gate", kind="memory", size=12.5, sub_size=10.5)
    s.rect(*end, c["endpoint"], c["endpoint_stroke"], sw=1.0, rx=3)
    s.text(end[0] + end[2] / 2, end[1] + 24, "Next-Token Distribution", 14.5, c["on_endpoint"], 700, anchor="middle")

    # DepthRoute card, KoraFlash sidecar and the hint wire around the right edge.
    arrow(s, [(rx, branch_y), (dr[0], branch_y)], green, size=6)
    ro_x = dr[0] + 148
    arrow(s, [(ro_x, dr[1] + dr[3]), (ro_x, flash[1])], green, size=6)
    s.text(ro_x + 7, flash[1] - 7, "read-only", 10, c["ink3"])
    hint_x, hint_y = 967, flash[1] + 56   # mid-margin; enters beside the line that names the hints
    arrow(s, [(cx1, copy[1] + copy[3] / 2), (hint_x, copy[1] + copy[3] / 2), (hint_x, hint_y), (cx1, hint_y)],
          green, size=6)
    s.text(hint_x - 8, branch_y + 4, "suffix hints", 10, c["ink3"], anchor="end")
    card(s, *dr, "DepthRoute Bus", "5 RMS-normalized checkpoints (stride 3)",
         ", ".join(f"L{k}" for k in taps) + " \u00b7 read by L1\u2013L13", kind="memory", size=12.5, sub_size=10.5)
    fx, fy, fw, fh = flash
    s.rect(fx, fy, fw, fh, c["card"], blue, sw=1.4, rx=3, dash="6 4")
    s.text(fx + 16, fy + 24, "KoraFlash Sidecar", 13, blue, 600)
    pill(s, fx + fw - 12, fy + 20, "0 pretraining overhead", c["blue_fill"], blue)
    lo, hi = ARCH["draft"]
    for i, note in enumerate((
        f"{ARCH['flash_params'] / 1e6:.2f}M-parameter 1-layer block-diffusion drafter",
        "reads the 5 DepthRoute taps + optional CopyDoc suffix hints",
        f"predicts {lo}\u2013{hi} tokens; one target pass verifies them",
        "exact transactional rollback of rejected tokens",
    )):
        s.text(fx + 16, fy + 45 + 15 * i, note, 11, c["ink2"] if i == 0 else c["ink3"], max_w=fw - 32)
    return s.render()


# ---------------------------------------------------------------------------
# Figure 2: one decoder layer, Standard Transformer vs Kora v2 sparse MoE
# ---------------------------------------------------------------------------


def build_block_anatomy(theme: str) -> str:
    # Rows, top to bottom: (name, height); y holds the top edge of each row.
    rows = [("out", 30), ("m_out", 38), ("routed", 50), ("router", 38), ("m_in", 36), ("a_out", 38),
            ("gate", 36), ("gqa", 36), ("a_in", 36), ("hook", 72), ("in", 30)]
    y, top, mid = 146, {}, {}
    for name, h in rows:
        top[name], mid[name] = y, y + h / 2
        y += h + (30 if name == "m_out" else 12)
    hgt = dict(rows)
    panel_bot = top["in"] + hgt["in"] + 16
    band_y = panel_bot + 16                      # the optimizer band, 48 tall, then the stage edge
    W, H = 1000, band_y + 48 + 16 + 46
    title = "Inside One Decoder Layer: Standard Transformer vs Frozen Kora v2 Sparse MoE"
    s = Svg("block", W, H, theme, title,
            "Side by side: a pre-norm Transformer layer with one residual stream, and a Kora v2 sparse MoE "
            "layer (L2-L13) with two doubly-stochastic mHC streams, a DepthRoute and tri-memory hook, "
            "BOS-aware CanonConv, GQA with QK-Norm and 50% partial RoPE, a head-wise output gate, and a "
            "shared ReLU-squared expert next to top-2-of-24 routed ReLU-squared experts.")
    c = s.c
    blue, green, line = c["blue"], c["green"], c["line"]
    header(s, title, "Charcoal parts are the shared baseline, blue marks what Kora changes, green is memory. "
                     "Data flows upward.", size=21)
    stage(s, 24, 84, W - 48, H - 130)
    footer(s, "Spec: docs/kora_v2_architecture_freeze.md  \u00b7  reference code: kora_v2_freeze/v11_frontier.py "
              "and v11_models.py  \u00b7  L0\u2013L1 use one dense ReLU\u00b2 FFN (d_ff 3,168) in place of the MoE")

    # ---- Standard Transformer -------------------------------------------
    lx0, lx1 = 42, 372
    panel(s, lx0, 104, lx1 - lx0, panel_bot - 104, "Standard Transformer", "Llama / Qwen style")
    rx = 106                       # residual stream
    c0, c1, norm_w = 150, 356, 90
    s.path([(rx, top["in"]), (rx, top["out"] + hgt["out"])], line, sw=1.6)
    ffn = (c0, top["routed"], c1 - c0, top["router"] + hgt["router"] - top["routed"])
    for r_in, op, r_add in (("a_in", ("gqa",), "a_out"), ("m_in", ("router", "routed"), "m_out")):
        y_in, y_add = mid[r_in], mid[r_add]
        dot(s, rx, y_in, line)
        arrow(s, [(rx, y_in), (c0, y_in)], size=6)
        op_bot = top[op[0]] + hgt[op[0]]
        arrow(s, [(c0 + norm_w / 2, top[r_in]), (c0 + norm_w / 2, op_bot)], size=6)
        arrow(s, [((c0 + c1) / 2, top[op[-1]]), ((c0 + c1) / 2, y_add), (rx + 11, y_add)], size=6)
        plus_node(s, rx, y_add, 10)
        card(s, c0, top[r_in], norm_w, hgt[r_in], "RMSNorm", kind="neutral", size=12.5)
    card(s, c0, top["gqa"], c1 - c0, hgt["gqa"], "GQA \u00b7 QK-Norm \u00b7 Full RoPE", kind="neutral", size=12.5)
    card(s, *ffn, "SwiGLU FFN", "dense \u00b7 3 weight matrices", kind="neutral", size=12.5)
    card(s, rx - 38, top["in"], 76, hgt["in"], "x_{l}", kind="state", size=13.5)
    card(s, rx - 38, top["out"], 76, hgt["out"], "x_{l+1}", kind="state", size=13.5)
    s.text(c0, mid["in"] + 4, "1 residual stream", 11, c["ink3"])

    # ---- Kora v2 sparse MoE layer ----------------------------------------
    kx0, kx1 = 392, 958
    panel(s, kx0, 104, kx1 - kx0, panel_bot - 104, "Frozen Kora v2 Sparse MoE Layer", "\u00d7 12 \u00b7 L2\u2013L13")
    s1, s2 = 568, 584              # the two mHC streams
    w0 = 548                       # hook and write cards span the streams
    k0, k1 = 616, 944              # sublayer cards
    norm_w, canon_x = 88, 724
    sh0, sh1, ro0 = 616, 762, 782  # shared expert, router and routed experts
    s.path([(s1, top["in"]), (s1, top["out"] + hgt["out"])], blue, sw=1.6)
    s.path([(s2, top["in"]), (s2, top["out"] + hgt["out"])], blue, sw=1.6)

    # Memory source into the hook, and brackets naming the two sublayers in the free column.
    mem = (406, top["hook"], 126, hgt["hook"])
    arrow(s, [(mem[0] + mem[2], mid["hook"]), (w0, mid["hook"])], green, size=6)
    card(s, *mem, "Memory Sources", "Static Engram", "SharedSemBank XOR", "DepthRoute bus", kind="memory",
         size=12.5, sub_size=10, pad=8)
    bk = 534
    for lo, hi, name in (("a_in", "a_out", "Attention"), ("m_in", "m_out", "Sparse MoE")):
        b0, b1 = top[hi], top[lo] + hgt[lo]
        s.path([(bk + 6, b0), (bk, b0), (bk, b1), (bk + 6, b1)], c["axis"], sw=1)
        s.text(bk - 10, (b0 + b1) / 2 - 2, name, 12, c["ink2"], 600, anchor="end")
        s.text(bk - 10, (b0 + b1) / 2 + 13, "sublayer", 11, c["ink3"], anchor="end")

    # Sublayer inputs: mHC read (H_pre), RMSNorm, BOS-aware CanonConv.
    for r_in in ("a_in", "m_in"):
        y_in = mid[r_in]
        s.path([(s1, y_in), (s2, y_in)], line, sw=1.4)
        dot(s, s1, y_in, line)
        dot(s, s2, y_in, line)
        arrow(s, [(s2, y_in), (k0, y_in)], size=6)
        s.text((s2 + k0) / 2, y_in - 6, "H_{pre}", 10, c["ink3"], anchor="middle")
        arrow(s, [(k0 + norm_w, y_in), (canon_x, y_in)], size=6)
        card(s, k0, top[r_in], norm_w, hgt[r_in], "RMSNorm", kind="neutral", size=12.5)
        card(s, canon_x, top[r_in], k1 - canon_x, hgt[r_in], "BOS-Aware CanonConv", "k = 4 causal taps",
             size=12.5, sub_size=10.5)

    # Attention sub-block.
    att_x = (canon_x + k1) / 2
    for lo, hi in (("a_in", "gqa"), ("gqa", "gate"), ("gate", "a_out")):
        arrow(s, [(att_x, top[lo]), (att_x, top[hi] + hgt[hi])], size=6)
    card(s, k0, top["gqa"], k1 - k0, hgt["gqa"], f"GQA {ARCH['q_heads']}/{ARCH['kv_heads']} \u00b7 QK-Norm",
         ("50% Partial RoPE", "blue"), kind="neutral", size=12.5, sub_size=10.5)
    card(s, k0, top["gate"], k1 - k0, hgt["gate"], "Head-Wise Output Gate", "\u03c3(W_{g}z) per head \u2192 output projection",
         size=12.5, sub_size=10.5)

    # Sparse MoE sub-block: shared expert beside router -> routed experts, summed into the write.
    shared_x, routed_x = (sh0 + sh1) / 2, (ro0 + k1) / 2
    arrow(s, [(740, top["m_in"]), (740, top["router"] + hgt["router"])], size=6)
    arrow(s, [(routed_x, top["m_in"]), (routed_x, top["router"] + hgt["router"])], size=6)
    arrow(s, [(routed_x, top["router"]), (routed_x, top["routed"] + hgt["routed"])], size=6)
    sum_y = (top["m_out"] + hgt["m_out"] + top["routed"]) / 2
    sum_x = (shared_x + routed_x) / 2
    s.path([(shared_x, top["routed"]), (shared_x, sum_y), (sum_x - 9, sum_y)], line, sw=1.4)
    s.path([(routed_x, top["routed"]), (routed_x, sum_y), (sum_x + 9, sum_y)], line, sw=1.4)
    arrow(s, [(sum_x, sum_y - 9), (sum_x, top["m_out"] + hgt["m_out"])], size=6)
    plus_node(s, sum_x, sum_y)
    card(s, sh0, top["routed"], sh1 - sh0, top["router"] + hgt["router"] - top["routed"], "Shared Expert",
         f"ReLU\u00b2 \u00b7 d_ff {ARCH['shared_ff']:,}", "always on", size=12.5, sub_size=10.5)
    card(s, ro0, top["router"], k1 - ro0, hgt["router"], f"Router \u00b7 top-{ARCH['top_k']} of {ARCH['experts']}",
         "loss-free EMA bias, 0 aux", size=12.5, sub_size=10.5)
    card(s, ro0, top["routed"], k1 - ro0, hgt["routed"], "Routed Experts",
         f"ReLU\u00b2 \u00b7 d_ff {ARCH['routed_ff']} each", "native F.grouped_mm", size=12.5, sub_size=10.5)

    # Writes, the hook and the stream states (cards drawn over the streams).
    for r in ("a_out", "m_out"):
        card(s, w0, top[r], k1 - w0, hgt[r], "mHC Mix & Write",
             "H_{res} doubly stochastic, \u2016H_{res}\u2016_{2} \u2264 1 \u00b7 H_{post} writes \u0394", size=12.5, sub_size=10.5)
    card(s, w0, top["hook"], k1 - w0, hgt["hook"], "DepthRoute + Tri-Memory Hook",
         "routes over depth checkpoints \u00b7 adds Engram (L1, L10)",
         "and SharedSemBank XOR (L3, L7, L10) to both streams", kind="memory", size=12.5, sub_size=10.5)
    card(s, s1 - 28, top["in"], s2 - s1 + 56, hgt["in"], "H_{l}", kind="state", size=13.5)
    card(s, s1 - 28, top["out"], s2 - s1 + 56, hgt["out"], "H_{l+1}", kind="state", size=13.5)
    s.text(k0, mid["in"] + 4, "2 mHC streams (H_{pre}, H_{res}, H_{post})", 11, c["ink3"])

    # ---- Training optimizer band -------------------------------------------
    by0 = band_y
    s.rect(42, by0, 916, 48, c["band"], rx=5)
    s.text(58, by0 + 19, "Zero-inference-cost training optimizer", 12.5, c["ink"], 600)
    s.text(942, by0 + 19, "training only: no inference weights, memory or latency", 11, c["ink3"], anchor="end")
    s.text(58, by0 + 36, "Per-Expert 3D NorMuon + CWD  \u00b7  Head-Wise Q/K NorMuon  \u00b7  Calibrated Sinkhorn "
                         "Momentum (\u03b3 = 0.98) on Embedding & Engram", 11, c["ink2"], max_w=884)
    return s.render()


# ---------------------------------------------------------------------------
# Figure 3: Kora vs Standard Transformer at 131.8M tokens
# ---------------------------------------------------------------------------

DOMAINS = (
    ("mix", "Overall Mix"),
    ("code", "Code"),
    ("wiki", "Held-Out Wiki"),
    ("rare", "Repeat-Rare"),
    ("human", "HumanEval BPB"),
    ("mbpp", "MBPP BPB"),
)


def build_vs_transformer(theme: str) -> str:
    # The domain panel sets the height: legend, column heads, six rows, then the axis.
    py0, row_h = 244, 46
    dom_ky0 = py0 + 76
    dom_bottom = dom_ky0 + 30 + row_h * len(DOMAINS)
    py1 = dom_bottom + 48 + 14
    W, H = 1000, py1 + 18 + 60
    t0, e1, e4 = SUMMARY["T0"], SUMMARY["E1"], SUMMARY["E4"]
    active, tokens = e1["active"] / 1e6, t0["tokens"] / 1e6
    title = f"Kora vs Standard Transformer ({active:.2f}M Active Params, {tokens:.1f}M Tokens)"
    s = Svg("vs", W, H, theme, title,
            "Headline changes of Kora v2 sparse MoE against a matched Standard Transformer, the Overall Mix "
            "bits per byte of four architecture milestones, and the relative change of each Kora arm on six "
            "evaluation domains.")
    c = s.c
    surface = c["card"]
    header(s, title, "Same data, tokenizer, schedule, seed and G4 Blackwell GPU model in every run. "
                     "Lower bits per byte (BPB) is better.")
    stage(s, 24, 84, W - 48, H - 144)
    footer(s,
           f"Arms with an MTP head run {t0['params'] / 1e6:.2f}M active parameters (dense arms store exactly "
           f"{t0['params'] / 1e6:.2f}M, Kora v2 Sparse MoE {e1['params'] / 1e6:.1f}M); the No-MTP "
           f"track drops the {e1['mtp_params'] / 1e6:.2f}M MTP head ({e4['active'] / 1e6:.2f}M active).",
           "Data: benchmarks/kora_v23_512, kora_v2_frontier_512 and kora_v2_freeze_512 (summary.json)  \u00b7  "
           "code digests " + ", ".join(v[1] for v in MANIFESTS.values())
           + "  \u00b7  FLOPs = matrix + conv per token")

    # ---- Headline tiles ------------------------------------------------------
    panel(s, 42, 104, 916, 124,
          f"Kora v2 Sparse MoE ({e1['params'] / 1e6:.1f}M total / {active:.2f}M active) vs Standard Transformer",
          f"{tokens:.1f}M tokens each")
    tiles = (
        (f"{signed(change(e1['mix'], t0['mix']), 2)}%", "Overall Mix BPB",
         f"{t0['mix']:.4f} \u2192 {e1['mix']:.4f}", "E1"),
        (f"{signed(change(e1['code'], t0['code']), 1)}%", "Code BPB",
         f"{t0['code']:.4f} \u2192 {e1['code']:.4f}", "E1"),
        (f"{signed(change(e1['rare'], t0['rare']), 1)}%", "Repeat-Rare BPB",
         f"{t0['rare']:.4f} \u2192 {e1['rare']:.4f}", "E1"),
        (f"{signed(change(e1['human'], t0['human']), 1)}%", "HumanEval BPB",
         f"{t0['human']:.4f} \u2192 {e1['human']:.4f}", "E1"),
        (f"{signed(change(e1['flops'], t0['flops']), 1)}%", "Active FLOPs / token",
         f"{t0['flops'] / 1e6:.1f}M \u2192 {e1['flops'] / 1e6:.1f}M", "E1"),
    )
    tw, gap = (916 - 28 - 4 * 10) / 5, 10
    for i, (value, label, detail, k) in enumerate(tiles):
        x = 56 + i * (tw + gap)
        s.rect(x, 140, tw, 74, c["card"], rx=4)
        s.rect(x, 150, 3, 54, c["series"][k], rx=1.5)
        s.text(x + 16, 168, value, 22, c["ink"], 700, max_w=tw - 24)
        s.text(x + 16, 186, label, 11.5, c["ink2"], 600, max_w=tw - 24)
        s.text(x + 16, 202, detail, 10.5, c["ink3"], tabular=True, max_w=tw - 24)

    # ---- Milestones ----------------------------------------------------------
    ax0, ax1 = 42, 548
    panel(s, ax0, py0, ax1 - ax0, py1 - py0, "Overall Mix BPB, Milestone by Milestone", "lower is better")
    kx0, kx1, ky0, ky1 = ax0 + 14, ax1 - 14, py0 + 38, py1 - 14
    s.rect(kx0, ky0, kx1 - kx0, ky1 - ky0, c["card"], rx=4)
    d0, d1 = 0.92, 1.05
    gx0, gx1 = kx0 + 202, kx1 - 142
    sx = lin(d0, d1, gx0, gx1)
    val_x, chg_x = kx1 - 86, kx1 - 14
    head_y = ky0 + 22
    s.text(kx0 + 16, head_y, "Milestone", 10.5, c["ink3"])
    s.text(val_x, head_y, "Mix BPB", 10.5, c["ink3"], anchor="end")
    s.text(chg_x, head_y, "change", 10.5, c["ink3"], anchor="end")
    call_h = 78                                   # the No-MTP callout closes the card
    pitch = (ky1 - 16 - call_h - 52 - 16 - (ky0 + 54)) / (len(ORDER) - 1)
    row_y = {k: ky0 + 54 + pitch * i for i, k in enumerate(ORDER)}
    grid_top, grid_bot = row_y["T0"] - 16, row_y["E4"] + 16
    for v in (0.92, 0.96, 1.00, 1.04):
        s.path([(sx(v), grid_top), (sx(v), grid_bot)], c["hair"], sw=1)
        s.text(sx(v), grid_bot + 16, f"{v:.2f}", 10.5, c["ink3"], anchor="middle", tabular=True)
    s.text((gx0 + gx1) / 2, grid_bot + 33, "Overall Mix BPB", 11, c["ink2"], anchor="middle")
    s.path([(sx(t0["mix"]), grid_top), (sx(t0["mix"]), grid_bot)], c["series"]["T0"], sw=1.5)
    for k in ORDER:
        y, v, col = row_y[k], SUMMARY[k]["mix"], c["series"][k]
        strong = k in ("E1", "E4")
        name_x = kx0 + 16
        s.circle(name_x + 4, y - 4, 4, col)
        s.text(name_x + 14, y, MILESTONES[k], 12, c["ink"] if strong or k == "T0" else c["ink2"],
               600 if strong else 400, max_w=gx0 - name_x - 26)
        if k != "T0":
            s.path([(sx(t0["mix"]), y - 4), (sx(v), y - 4)], col, sw=2, dash=SERIES_DASH.get(k))
        ringed(s, sx(v), y - 4, col, surface)
        s.text(val_x, y, f"{v:.4f}", 12, c["ink"], 600 if k == "E1" else 400, anchor="end", tabular=True)
        s.text(chg_x, y, "baseline" if k == "T0" else f"{signed(change(v, t0['mix']), 2)}%", 12,
               c["ink3"] if k == "T0" else c["ink"], 600 if k == "E1" else 400, anchor="end", tabular=True)
    # The No-MTP callout.
    cy0 = grid_bot + 52
    s.rect(kx0 + 16, cy0, kx1 - kx0 - 32, call_h, c["green_fill"], c["green"], sw=1.2, rx=4)
    s.text(kx0 + 30, cy0 + 24, "No-MTP / KoraFlash track: best of all five arms on", 12, c["ink"], 600,
           max_w=kx1 - kx0 - 60)
    s.text(kx0 + 30, cy0 + 43, f"Held-Out Wiki {e4['wiki']:.4f}  \u00b7  MBPP {e4['mbpp']:.4f} BPB  \u00b7  "
                               f"ARC-Easy {e4['arc']:.1%}", 12, c["ink2"], tabular=True, max_w=kx1 - kx0 - 60)
    s.text(kx0 + 30, cy0 + 61, f"Mix {e4['mix']:.4f} ({signed(change(e4['mix'], t0['mix']), 2)}%) at "
                               f"{e4['active'] / 1e6:.2f}M active, without the joint MTP head", 10.5, c["ink3"],
           tabular=True, max_w=kx1 - kx0 - 60)

    # ---- Domains -------------------------------------------------------------
    bx0, bx1 = 568, 958
    panel(s, bx0, py0, bx1 - bx0, py1 - py0, "Change vs Standard Transformer", "by domain")
    arms = ("C5", "D4", "E1", "E4")
    short = {"C5": "Kora Dense (v2.3)", "D4": "Kora Dense + FastWeight", "E1": "Kora v2 Sparse MoE",
             "E4": "No-MTP / KoraFlash"}
    for i, k in enumerate(arms):
        lx, ly = bx0 + 16 + (i % 2) * 182, py0 + 48 + (i // 2) * 18
        s.circle(lx + 4, ly - 4, 4, c["series"][k])
        s.text(lx + 14, ly, short[k], 11, c["ink2"], max_w=160)
    kx0, kx1, ky0, ky1 = bx0 + 14, bx1 - 14, dom_ky0, py1 - 14
    s.rect(kx0, ky0, kx1 - kx0, ky1 - ky0, c["card"], rx=4)
    gx0, gx1 = kx0 + 122, kx1 - 74
    sx = lin(-25.0, 0.0, gx0, gx1)
    s.text(kx0 + 12, ky0 + 20, "Domain", 10.5, c["ink3"])
    s.text(kx1 - 12, ky0 + 20, "best", 10.5, c["ink3"], anchor="end")
    top_y, bottom = ky0 + 30, dom_bottom
    for t in (-25, -20, -15, -10, -5):
        s.path([(sx(t), top_y), (sx(t), bottom)], c["hair"], sw=1)
    for i in range(1, len(DOMAINS)):
        s.path([(kx0 + 12, top_y + row_h * i), (kx1 - 12, top_y + row_h * i)], c["hair"], sw=1)
    s.path([(sx(0), top_y), (sx(0), bottom)], c["series"]["T0"], sw=1.5)
    for t in (-20, -10, 0):           # labels every 10%, gridlines every 5%
        s.text(sx(t), bottom + 16, f"{signed(t, 0)}%" if t else "0", 10.5, c["ink3"], anchor="middle", tabular=True)
    s.text((gx0 + gx1) / 2, bottom + 33, "change in BPB vs Standard Transformer", 11, c["ink2"], anchor="middle")
    for i, (key, label) in enumerate(DOMAINS):
        mid = top_y + row_h * i + row_h / 2
        s.text(kx0 + 12, mid - 2, label, 12, c["ink"], 600, max_w=gx0 - kx0 - 20)
        s.text(kx0 + 12, mid + 13, f"Transformer {t0[key]:.4f}", 10, c["ink3"], tabular=True, max_w=gx0 - kx0 - 20)
        pcts = {k: change(SUMMARY[k][key], t0[key]) for k in arms}
        best = min(arms, key=lambda k: pcts[k])
        for j, k in enumerate(arms):
            ringed(s, sx(pcts[k]), mid + (j - 1.5) * 9, c["series"][k], surface, r=4)
        s.circle(kx1 - 60, mid - 1, 4, c["series"][best])
        s.text(kx1 - 12, mid + 3, f"{signed(pcts[best], 1)}%", 11.5, c["ink"], 600, anchor="end", tabular=True)
    return s.render()


# ---------------------------------------------------------------------------
# Figure 4: learning curves at equal tokens and equal wall-clock time
# ---------------------------------------------------------------------------


NOTE_H = 64   # Figure 4's note band: a title and two lines


def build_learning_curves(theme: str) -> str:
    py0, py1 = 128, 540
    ny = py1 + 16                                     # the note band, then the stage edge
    W, H = 1000, ny + NOTE_H + 16 + 46
    tokens = SUMMARY["T0"]["tokens"] / 1e6
    title = f"Training Efficiency: Equal Tokens & Equal GPU Wall-Clock ({tokens:.1f}M Tokens)"
    s = Svg("curves", W, H, theme, title,
            "Validation bits per byte on a fixed probe for the Standard Transformer and four Kora runs, "
            "against training tokens and against elapsed GPU time, with two equal-time comparisons marked.")
    c = s.c
    surface = c["card"]
    header(s, title, "Lower is better. Fixed validation probe at every 5% of training (the final full evaluation "
                     "scores a little lower); values between probes are interpolated.")
    stage(s, 24, 84, W - 48, H - 130)
    footer(s, "Data: benchmarks/kora_v23_512, kora_v2_frontier_512 and kora_v2_freeze_512 (summary.json "
              "train.validation, wall_clock.json)  \u00b7  kora_v2_preflight (510M-A160M throughput)")

    # Legend.
    x = 42
    for k in ORDER:
        series_key(s, x, 107, k)
        x += 30
        x += s.text(x, 111, NAMES[k], 11.5, c["ink2"]) + 22

    t_eq = CURVES["T0"][-1][2]                       # the Transformer finishes
    t_nm = WALL["seconds"]                           # the No-MTP run finishes
    d4_eq = interp(CURVES["D4"], 2, t_eq)
    d4_tok = interp(CURVES["D4"], 2, t_eq, 1)
    e1_nm = interp(CURVES["E1"], 2, t_nm)
    e4_nm = CURVES["E4"][-1][3]
    wiki_gap = CURVES["E4"][-1][4] - interp(CURVES["E1"], 2, t_nm, 4)
    t_end = CURVES["E1"][-1][2]

    y_lo, y_hi = 0.90, 1.55
    panels = (   # x range, title, meta, probe field, domain end, ticks, x label, left and right margins
        (42, 450, "Equal training tokens", f"{tokens:.1f}M tokens each", 1, SUMMARY["T0"]["tokens"],
         [(v * 1e6, f"{v}M" if v else "0") for v in (0, 25, 50, 75, 100, 125)], "Training tokens", 46, 64),
        (470, 958, "Equal GPU wall-clock time", "one G4 Blackwell GPU", 2, t_end,
         [(v, f"{v:,}") for v in range(0, 1001, 200)], "Elapsed G4 Blackwell time (s)", 12, 18),
    )
    for px0, px1, ptitle, meta, xi, d1, ticks, xlabel, left, right in panels:
        panel(s, px0, py0, px1 - px0, py1 - py0, ptitle, meta)
        kx0, ky0, kx1, ky1 = px0 + 14, py0 + 38, px1 - 14, py1 - 14
        s.rect(kx0, ky0, kx1 - kx0, ky1 - ky0, surface, rx=4)
        x0, x1, y0, y1 = kx0 + left, kx1 - right, ky0 + 26, ky1 - 44
        sx, sy = lin(0.0, d1, x0, x1), lin(y_lo, y_hi, y1, y0)
        for i in range(7):
            s.path([(x0, sy(0.9 + 0.1 * i)), (x1, sy(0.9 + 0.1 * i))], c["hair"], sw=1)
        if xi == 1:   # the panels share one y axis
            s.text(x0 - 40, ky0 + 17, "Validation BPB", 10.5, c["ink3"])
            for i in range(7):
                v = 0.9 + 0.1 * i
                s.text(x0 - 8, sy(v) + 3.5, f"{v:.2f}", 10.5, c["ink3"], anchor="end", tabular=True)
        s.path([(x0, y1), (x1, y1)], c["axis"], sw=1)
        for v, lab in ticks:
            s.path([(sx(v), y1), (sx(v), y1 + 4)], c["axis"], sw=1)
            s.text(sx(v), y1 + 17, lab, 10.5, c["ink3"], anchor="middle", tabular=True)
        s.text((x0 + x1) / 2, y1 + 35, xlabel, 11, c["ink2"], anchor="middle")

        clip = s.clip(x0, y0 - 1, x1 - x0 + 1, y1 - y0 + 1)
        cw, ch, cy = 188, 80, y0 + 4                      # the two callout cards (wall-clock panel)
        if xi == 2:
            for t in (t_eq, t_nm):
                s.path([(sx(t), cy + ch), (sx(t), y1)], c["ink3"], sw=1.5, dash="6 4")
        s.open_group(clip)
        for k in ("C5", "D4", "T0", "E4", "E1"):
            pts = [(sx(x), sy(v)) for x, v in enter_from_top([(p[xi], p[3]) for p in CURVES[k][1:]], y_hi)]
            s.path(pts, c["series"][k], sw=SERIES_W[k], dash=SERIES_DASH.get(k), join="round", cap="round")
        s.close_group()

        if xi == 1:
            # End labels with leaders, nudged apart where the ends crowd together.
            placed = sorted(((sy(CURVES[k][-1][3]), k) for k in ORDER), reverse=True)
            last = None
            for y_true, k in placed:
                y_lab = y_true if last is None else min(y_true, last - 13)
                last = y_lab
                col = c["series"][k]
                s.path([(x1 + 5, y_true), (x1 + 10, y_true), (x1 + 16, y_lab)], col, sw=1, join="round")
                ringed(s, x1, y_true, col, surface, r=3.5)
                s.text(x1 + 19, y_lab + 3.5, f"{CURVES[k][-1][3]:.4f}", 10.5, c["ink2"],
                       600 if k in ("T0", "E1") else 400, tabular=True)
            continue

        # Equal wall-clock: finish markers, the two equal-time rules and their callouts.
        for k in ORDER:
            ringed(s, sx(CURVES[k][-1][2]), sy(CURVES[k][-1][3]), c["series"][k], surface, r=3.5)
        ringed(s, sx(t_eq), sy(d4_eq), c["series"]["D4"], surface, r=3.5)
        ringed(s, sx(t_nm), sy(e1_nm), c["series"]["E1"], surface, r=3.5)
        callouts = (
            (x1 - 2 * cw - 8, f"{t_eq:.1f} s: Transformer done",
             (("T0", "Transformer", f"{CURVES['T0'][-1][3]:.4f}"),
              ("D4", "Dense + FastWeight", f"{d4_eq:.4f}")),
             f"{signed(d4_eq - CURVES['T0'][-1][3], 4)} after only {d4_tok / 1e6:.1f}M tokens"),
            (x1 - cw, f"{t_nm:.1f} s: No-MTP done",
             (("E4", "No-MTP", f"{e4_nm:.4f}"), ("E1", "Joint MTP", f"{e1_nm:.4f}")),
             f"{signed(e4_nm - e1_nm, 4)} Mix  \u00b7  {signed(wiki_gap, 3)} Wiki"),
        )
        for (bx, head, rows, foot), t in zip(callouts, (t_eq, t_nm)):
            if not bx + 12 < sx(t) < bx + cw - 12:
                raise LayoutError(f"{s.key}: the {t:.1f} s rule misses its callout")
            s.rect(bx, cy, cw, ch, surface, c["axis"], sw=1, rx=4)
            s.text(bx + 10, cy + 18, head, 11, c["ink"], 600, max_w=cw - 20)
            for i, (k, name, val) in enumerate(rows):
                yy = cy + 36 + 16 * i
                series_key(s, bx + 10, yy - 4, k, 14)
                s.text(bx + 30, yy, name, 10.5, c["ink2"], max_w=cw - 84)
                s.text(bx + cw - 10, yy, val, 10.5, c["ink"], 600, anchor="end", tabular=True)
            s.text(bx + 10, cy + 71, foot, 10.5, c["ink3"], tabular=True, max_w=cw - 20)

    # Why MoE trails on the wall-clock panel at this scale.
    opt = sum(OPTIMIZER_FRACTION) / len(OPTIMIZER_FRACTION)
    fast, faster = (THROUGHPUT["moe_global"] / THROUGHPUT["dense"] - 1) * 100, \
        (THROUGHPUT["moe_swa"] / THROUGHPUT["dense"] - 1) * 100
    s.rect(42, ny, 916, NOTE_H, c["band"], rx=5)
    s.text(58, ny + 19, "Why the MoE trails on wall-clock at this scale", 12.5, c["ink"], 600)
    s.text(58, ny + 36, f"At 60M scale ({ARENA_STEP_TOKENS / 1000:.0f}K tokens per step) the joint-MTP MoE spends "
                        f"{opt:.0%} of each step in its optimizer (per-expert NorMuon + CWD).", 11, c["ink2"], max_w=884)
    s.text(58, ny + 52, f"At the production 510M-A160M shape ({THROUGHPUT['step_tokens'] / 1000:.0f}K tokens per step, "
                        f"4K context) the No-MTP MoE runs {fast:.0f}\u2013{faster:.0f}% faster than Dense 248M: "
                        f"{THROUGHPUT['moe_global'] / 1000:.1f}K\u2013{THROUGHPUT['moe_swa'] / 1000:.1f}K vs "
                        f"{THROUGHPUT['dense'] / 1000:.1f}K tokens/s.", 11, c["ink2"], max_w=884)
    return s.render()


# ---------------------------------------------------------------------------
# Verification and entry point
# ---------------------------------------------------------------------------


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _plain(text: str) -> str:
    """Markdown prose without emphasis or code ticks, lower-cased."""
    return re.sub(r"[`*]", "", text).lower()


def verify() -> int:
    """Re-read every source file and compare each embedded value exactly."""
    bad = []
    summaries = {d: _load(BENCH / d / "summary.json") for d in MANIFESTS}
    for k, (d, run) in RUNS.items():
        r = summaries[d][run]
        cost, train, bench = r["cost"], r["train"], r["benchmarks"]
        want = {
            "mix": r["weighted_bpb"],
            "code": r["domains"]["code"]["bpb"],
            "wiki": r["domains"]["wiki"]["bpb"],
            "rare": r["rare_bpb"],
            "human": bench["human"]["bpb"],
            "mbpp": bench["mbpp"]["bpb"],
            "arc": bench["arc"]["acc"],
            "params": cost["params"],
            "active": cost.get("active_params"),
            "mtp_params": cost["mtp_params"],
            "flops": cost["matrix_plus_conv_token"],
            "layers": cost["logical_layers"],
            "seconds": train["seconds"],
            "tokens": train["tokens"],
        }
        if set(want) != set(SUMMARY[k]):
            bad.append(f"SUMMARY[{k}] has fields {sorted(SUMMARY[k])}")
        for field, value in want.items():
            if SUMMARY[k].get(field) != value:
                bad.append(f"SUMMARY[{k}][{field}] = {SUMMARY[k].get(field)!r}, JSON has {value!r}")
        probes = tuple((p["step"], p["tokens"], p["seconds"], p["mix_bpb"], p["domains"]["wiki"])
                       for p in train["validation"])
        if CURVES[k] != probes:
            bad.append(f"CURVES[{k}] differs from train.validation")
    for d, (run_id, digest) in MANIFESTS.items():
        m = _load(BENCH / d / "manifest.json")
        if m["run_id"] != run_id or not m["source_sha"].startswith(digest):
            bad.append(f"MANIFESTS[{d}] differs from manifest.json")

    e1 = summaries["kora_v2_freeze_512"]["E1_MoE_DS41_pRoPE"]["train"]
    windows = e1["timing_windows"]
    if tuple(w["optimizer_fraction"] for w in windows) != OPTIMIZER_FRACTION:
        bad.append("OPTIMIZER_FRACTION differs from E1 train.timing_windows")
    if any(w["valid_targets"] != ARENA_STEP_TOKENS * (w["last"] - w["first"] + 1) for w in windows):
        bad.append("ARENA_STEP_TOKENS differs from E1 train.timing_windows")
    if any(SUMMARY[k]["mix"] >= CURVES[k][-1][3] for k in ORDER):
        bad.append("Figure 4 says every final full evaluation scores below the last probe")
    if e1["semantic_dead"]["union"] != SEMBANK_DEAD:
        bad.append("SEMBANK_DEAD differs from E1 train.semantic_dead")

    wall = _load(BENCH / "kora_v2_freeze_512" / "wall_clock.json")
    eq, qe = wall["equal_wall"], wall["equal_wall"]["quality_estimate"]
    if (wall["candidate"], wall["reference"]) != (RUNS["E4"][1], RUNS["E1"][1]):
        bad.append("wall_clock.json compares other runs")
    for field, value in {
        "seconds": eq["seconds"],
        "candidate_mix": qe["candidate"]["mix_bpb"],
        "reference_mix": qe["reference"]["mix_bpb"],
        "probe_mix_delta": qe["probe_mix_delta"],
        "reference_targets": qe["reference"]["estimated_targets"],
    }.items():
        if WALL[field] != value:
            bad.append(f"WALL[{field}] = {WALL[field]!r}, wall_clock.json has {value!r}")
    # The figure interpolates the probes itself; it must agree with wall_clock.json.
    for label, mine, theirs in (
        ("seconds", CURVES["E4"][-1][2], WALL["seconds"]),
        ("No-MTP Mix", CURVES["E4"][-1][3], WALL["candidate_mix"]),
        ("joint-MTP Mix", interp(CURVES["E1"], 2, WALL["seconds"]), WALL["reference_mix"]),
        ("joint-MTP tokens", interp(CURVES["E1"], 2, WALL["seconds"], 1), WALL["reference_targets"]),
    ):
        if abs(mine - theirs) > 1e-9 * max(1.0, abs(theirs)):
            bad.append(f"interpolated {label} {mine!r} disagrees with wall_clock.json {theirs!r}")

    matrix = {row["label"]: row for row in _load(BENCH / "kora_v2_preflight" / "g4_v2_matrix_results.json")}
    pre = {row["label"]: row for row in _load(BENCH / "kora_v2_preflight" / "g4_v3_preflight_results.json")}
    for field, value in {
        "moe_global": matrix["Global4K_NoMTP_B16xA2"]["tok_s"],
        "moe_swa": matrix["SWA3to1_NoMTP_B16xA2"]["tok_s"],
        "dense": pre["Dense_248M_4K_NoMTP"]["tok_s"],
        "step_tokens": pre["Dense_248M_4K_NoMTP"]["toks_per_step"],
    }.items():
        if THROUGHPUT[field] != value:
            bad.append(f"THROUGHPUT[{field}] = {THROUGHPUT[field]!r}, preflight JSON has {value!r}")
    if matrix["Global4K_NoMTP_B16xA2"]["micro_b"] * matrix["Global4K_NoMTP_B16xA2"]["accum"] * 4096 \
            != THROUGHPUT["step_tokens"]:
        bad.append("the MoE preflight rows use another step size")

    for name, facts in DOC_FACTS.items():
        text = _plain((DOCS / name).read_text(encoding="utf-8"))
        for fact in facts:
            if _plain(fact) not in text:
                bad.append(f"{name} no longer states {fact!r}")

    for line in bad:
        print("MISMATCH", line)
    print("verify:", "OK, every embedded value matches" if not bad else f"{len(bad)} mismatches")
    return 1 if bad else 0


FIGURES = {
    "kora_architecture": build_architecture,
    "kora_block_anatomy": build_block_anatomy,
    "kora_vs_transformer": build_vs_transformer,
    "kora_learning_curves": build_learning_curves,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--verify", action="store_true", help="check embedded data against the benchmark JSON")
    args = parser.parse_args()
    if args.verify and verify():
        return 1
    for name, build in FIGURES.items():
        for theme in ("light", "dark"):
            (OUT / f"{name}_{theme}.svg").write_text(build(theme), encoding="utf-8", newline="\n")
    print(f"wrote {2 * len(FIGURES)} SVG files to {OUT.name}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
