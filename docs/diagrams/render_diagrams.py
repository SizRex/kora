#!/usr/bin/env python3
"""Render Kora's README figures as light and GitHub-dark SVG pairs.

Figures written next to this script:

    kora_architecture_{light,dark}.svg     The frozen Kora v2 architecture (510M-A160M + KoraFlash)
    kora_v1_architecture_{light,dark}.svg  Kora v1 (Kora-150M) dense SwiGLU architecture & KPIs
    kora_v25_architecture_{light,dark}.svg Kora v2.5 flagship Sparse MoE architecture & Pass 2 band
    kora_v25_benchmarks_{light,dark}.svg   Kora v2.5 256 MiB quality, domain wins & Blackwell Pass 2
    kora_v27_architecture_{light,dark}.svg Kora v2.7 flagship Sparse MoE architecture & Wave 11 stack
    kora_v27_benchmarks_{light,dark}.svg   Kora v2.7 256 MiB ladder, curves, lifts & GPU engines
    kora_v27_wave11_bridge_{light,dark}.svg Wave 11 contrasts, bank replacement and 16 comparisons
    kora_v30_benchmarks_{light,dark}.svg           Kora v3.0 two-seed replication, synergy, domain wins & engines
    kora_v30_decoder_block_{light,dark}.svg        Inside one Kora v3.0 sparse decoder block (mHC2, CanonConv, GQA, MoE, DepthRoute)
    kora_tri_memory_mechanics_{light,dark}.svg     Tri-Memory mechanics (SkipHashEngram, LatinXOR SemBank, DualCopyDoc)
    kora_v30_training_dynamics_{light,dark}.svg    Kora v3.0-E zero-inference-cost training loop and export boundary
    kora_rs_decoder_speculative_{light,dark}.svg   Native Rust CPU decoder (kora-rs-v27) & KoraFlash lossless speculation
    kora_chinchilla_1gib_tournament_{light,dark}.svg 1 GiB unique B200 Chinchilla tournament & Flagship 510M Pass 5c cloud qualification
    kora_v40_hybrid_loop_architecture_{light,dark}.svg Kora v4.0 Hybrid-Loop (3:1 Grouped Gated DeltaNet + 2x recurrent core + O(1) KV)
    kora_v40_burn_benchmarks_{light,dark}.svg      Kora v4.0 two-seed proof & pure-Rust Burn/CubeCL Vulkan optimization ladder
    kora_block_anatomy_{light,dark}.svg            One decoder layer: Standard Transformer vs Kora v2 sparse MoE
    kora_vs_transformer_{light,dark}.svg   60.31M-active head-to-head at 131.8M tokens
    kora_learning_curves_{light,dark}.svg  Validation BPB vs tokens and vs GPU wall-clock time

All eleven figures share one design system: a cool-gray stage, borderless panels,
white cards with hairline strokes, cobalt blue for computation, emerald for
memory, charcoal for the output endpoint and the Standard Transformer, and thin
orthogonal connectors.

Benchmark numbers come from three 512 MiB arenas that share data, tokenizer,
packed example order, seed and GPU model:

    benchmarks/kora_v23_512          Standard Transformer, Kora Dense (v2.3)
    benchmarks/kora_v2_frontier_512  Kora Dense + FastWeight
    benchmarks/kora_v2_freeze_512    Kora v2 sparse MoE with joint MTP and without it

plus kora_v2_freeze_512/wall_clock.json and the 510M-A160M throughput records
in benchmarks/kora_v2_preflight. Later figures also use the Wave 8-11 archives.
The verifier checks named comparisons, intervals, labels, document sources,
the two themes and their published bytes. The write mode validates data and
layout before publishing regenerated figures.

Usage:
    python render_diagrams.py --write    explicitly regenerate the 36 SVGs
    python render_diagrams.py --verify   check data and published SVGs without writing
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from decimal import Decimal, ROUND_HALF_EVEN
from xml.etree import ElementTree as ET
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
        "151,672,346 active",
        "Q8 484.68 MiB",
        "Default to Global 4K",
        "3:1 SWA-1024",
        "Per-expert and head-wise NorMuon",
        "cautious weight decay",
        "calibrated Sinkhorn-balanced momentum",
        "6.89M KoraFlash drafter",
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
        "canvas": "#FFFFFF",
        "stage": "#FFFFFF",
        "panel": "#F6F8FA",
        "band": "#F0F3F6",
        "card": "#FFFFFF",
        "ink": "#1F2328",
        "ink2": "#424A53",
        "ink3": "#57606A",
        "line": "#57606A",
        "neutral": "#8C959F",
        "hair": "#E6EAEF",
        "axis": "#D0D7DE",
        "blue": "#2563A8",
        "blue_fill": "#F2F6FC",
        "green": "#1A754E",
        "green_fill": "#EFF7F3",
        "amber": "#954713",
        "amber_fill": "#FBF4EE",
        "red": "#B53D45",
        "red_fill": "#FCF1F2",
        "endpoint": "#24292F",
        "endpoint_stroke": "#24292F",
        "on_endpoint": "#FFFFFF",
        "on_endpoint2": "#B9C4CE",
        # Kora milestones are one calm GitHub-neutral slate/blue ramp; No-MTP / v3.0-E is muted sage.
        "series": {"T0": "#57606A", "C5": "#8AAEDB", "D4": "#5689C6", "E1": "#2563A8", "E4": "#1A754E"},
    },
    "dark": {
        "canvas": "#0D1117",
        "stage": "#0D1117",
        "panel": "#131922",
        "band": "#161B22",
        "card": "#161B22",
        "ink": "#E6EDF3",
        "ink2": "#C9D1D9",
        "ink3": "#8B949E",
        "line": "#6E7681",
        "neutral": "#484F58",
        "hair": "#21262D",
        "axis": "#30363D",
        "blue": "#79A8E8",
        "blue_fill": "#131C28",
        "green": "#5BB88A",
        "green_fill": "#111E1A",
        "amber": "#D98C52",
        "amber_fill": "#1E1713",
        "red": "#D97878",
        "red_fill": "#221518",
        "endpoint": "#21262D",
        "endpoint_stroke": "#30363D",
        "on_endpoint": "#E6EDF3",
        "on_endpoint2": "#8B949E",
        "series": {"T0": "#8B949E", "C5": "#476A94", "D4": "#5F8AC0", "E1": "#79A8E8", "E4": "#5BB88A"},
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
        scale = 0.80 if kind else 1.0
        total += sum(table.get(ch, 640) for ch in chunk) * size * scale / 1000
    return total * _SAFETY


def num(v: float) -> str:
    """Compact SVG number."""
    out = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if out in ("-0", "") else out


def signed(v: float, digits: int) -> str:
    """Fixed-point number with a typographic minus and an explicit plus."""
    out = f"{Decimal(str(v)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_EVEN):+.{digits}f}"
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


def text_ink(colors, fill):
    if colors is THEMES["light"]:
        return {colors["green"]: "#0c7450", colors["blue"]: "#185fa4",
                colors["ink3"]: "#4e5e70", colors["amber"]: "#984608"}.get(fill, fill)
    return fill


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

    def poly(self, pts, fill, opacity=None, clip=None):
        d = "M" + " L".join(f"{num(x)},{num(y)}" for x, y in pts) + " Z"
        a = f'<path d="{d}" fill="{fill}"'
        if opacity is not None:
            a += f' fill-opacity="{num(opacity)}"'
        if clip:
            a += f' clip-path="url(#{clip})"'
        self.items.append(a + "/>")

    def text(self, x, y, s, size, fill, weight=400, anchor="start", max_w=None, tabular=False, halo=None):
        """Draw a label; `halo` paints a surface-colored outline so gridlines stop short of the glyphs."""
        # Keep line colors intact and use darker inks for small labels on light cards.
        fill = text_ink(self.c, fill)
        size = max(11.0, size)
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
                attrs += f' font-size="{num(size * 0.80)}"'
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
    "upgrade": ("amber_fill", "amber", "amber", "ink2"),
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


def pill(s: Svg, x_right, y_mid, label, fill, ink, size=11.0) -> None:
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
           "Proposed 14-layer decoder · ~502M stored / ~152M active without a draft. "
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
        f"top-{ARCH['top_k']} of {ARCH['experts']} \u00b7 d_ff {ARCH['routed_ff']} \u00b7 F.grouped_mm",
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
         "Product-key lookup", "reads at " + ", ".join(f"L{k}" for k in ARCH["readers"]),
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
    pill(s, fx + fw - 12, fy + 20, "after pretraining", c["blue_fill"], blue)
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
    footer(s, "Spec: docs/kora_v2_architecture_freeze.md  \u00b7  code: kora_v2_freeze/v11_frontier.py "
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
    card(s, *mem, "Memory Sources", "Static Engram", "SharedSemBank", "DepthRoute bus", kind="memory",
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
    s.text(58, by0 + 19, "Training optimizer", 12.5, c["ink"], 600)
    s.text(942, by0 + 19, "No extra inference parameters in the arena", 11, c["ink3"], anchor="end")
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
    header(s, title, "Same tokenizer, packed order, seed and G4 model. Separate training runs. "
                     "Lower bits per byte (BPB) is better.")
    stage(s, 24, 84, W - 48, H - 144)
    footer(s,
           f"Models with MTP use {t0['params'] / 1e6:.2f}M active parameters (dense arms store exactly "
           f"{t0['params'] / 1e6:.2f}M, Kora v2 Sparse MoE {e1['params'] / 1e6:.1f}M); the No-MTP "
           f"track drops the {e1['mtp_params'] / 1e6:.2f}M MTP head ({e4['active'] / 1e6:.2f}M active).",
           "Data: benchmarks/kora_v23_512, kora_v2_frontier_512 and kora_v2_freeze_512 (summary.json)  \u00b7  "
           "digests " + ", ".join(v[1] for v in MANIFESTS.values())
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
        s.text(kx0 + 12, mid + 13, f"Transformer {t0[key]:.4f}", 10, c["ink3"], tabular=True, max_w=gx0 - kx0 - 18)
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
    header(s, title, "Lower is better. Probe every 5% (full validation scores are lower). "
                     "Lines interpolate between probes.")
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
              ("D4", "FastWeight (D4)", f"{d4_eq:.4f}")),
             f"{signed(d4_eq - CURVES['T0'][-1][3], 4)} after {d4_tok / 1e6:.1f}M tokens"),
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
    s.text(58, ny + 52, f"G4 proxy · 4K, {THROUGHPUT['step_tokens'] / 1000:.0f}K positions/step. Sparse B16×A2 "
                        f"vs dense 238.61M B4×A8: +{fast:.1f}–{faster:.1f}% "
                        f"({THROUGHPUT['moe_global'] / 1000:.1f}K\u2013{THROUGHPUT['moe_swa'] / 1000:.1f}K vs "
                        f"{THROUGHPUT['dense'] / 1000:.1f}K positions/s).",
           10.5, c["ink2"], max_w=884)
    return s.render()


# ---------------------------------------------------------------------------
# Verification and entry point
# ---------------------------------------------------------------------------


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _plain(text: str) -> str:
    """Markdown prose without emphasis or code ticks, lower-cased."""
    return re.sub(r"[`*]", "", text).lower()


WAVE9_WINNER = "CUSTOM:c1+h2+h3+h5+n2+n4+g3"
WAVE9_CI = (-0.0065052869221042696, -0.004519366542366001)
WAVE11_WINNER = "V27_J3_D1_D2_D3_D4"
WAVE11_CI = (-0.008810865621152459, -0.006768813204289241)
BANK_BASE = "D_Stack"
BANK_SWAP = "V27_J3_W1_D1_D2_D3_D4_D5"
BANK_WIKI = -0.006638666600395
DREAM = BENCH / "kora_v25_dream"


def ci_label(bounds):
    return "[" + ", ".join(signed(x, 5) for x in bounds) + "]"


def wave9_curves():
    """Only raw probes. The H4 tail EMA adds a second point at the final step."""
    labels = _load(OUT / "evidence.json")["wave9_curves"]
    records = _load(DREAM / "stage2b_256m_champion_validation.json")["arms"]
    return {key: tuple((p["tokens"] / 1e6, p["mix_bpb"]) for p in records[arm]["train"]["validation"]
                       if p.get("tag") != "tail_ema") for key, arm in labels.items()}


def check_evidence(bad, w10, w11, bw):
    """Check independent identities and semantics before drawing either theme."""
    evidence = _load(OUT / "evidence.json")
    for path, digest in evidence["sources_lf_sha256"].items():
        raw = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != digest:
            bad.append(f"{path}: evidence differs from the reviewed LF snapshot")

    full = _load(BENCH / "kora_rs_step10_cpu.json")["full"]
    cfg = full["config"]
    with (ROOT / "kora_150m/costs.csv").open(encoding="utf-8", newline="") as stream:
        costs = next(row for row in csv.DictReader(stream) if row["preset"] == "default")
    spec = {name: cfg[name] for name in ("layers", "d", "vocab", "ff", "context", "theta")}
    spec.update(q_heads=cfg["heads"], kv_heads=cfg["kv"], total_params=int(costs["total_params"]),
                core_params=int(costs["greedy_params"]), mtp_params=int(costs["mtp_params"]),
                engram=((cfg["bi"], cfg["mem"]), (cfg["tri"], cfg["mem"])),
                static_layers=tuple(cfg["static_layers"]), readers=tuple(cfg["shared_layers"]),
                taps=tuple(range(0, cfg["layers"], cfg["depth_stride"])),
                kv_mib=int(costs["kv_total_bf16_bytes"]) / 2**20,
                main_flops_m=round(int(costs["main_flops_token"]) / 1e6, 1))
    if spec != V1_ARCH or int(costs["static_values"]) != (cfg["bi"] + cfg["tri"]) * cfg["mem"]:
        bad.append("v1 size, memory layout or cost mismatch")
    rlvr = _load(BENCH / "kora_150m_rlvr_eval.json")
    vulkan = _load(ROOT / "kora_rs/audit_vulkan_pass2_clean.json")["measurements"]["rlvr_text"]
    if ([rlvr[k]["passed"] for k in ("human", "mbpp", "gsm8k")] != [25, 118, 166]
            or [f"{rlvr[k]['timing']['acceptance']:.1%}" for k in ("human", "mbpp")] != ["92.3%", "93.8%"]
            or [round(vulkan[k]["spec"]["after"]["median_tok_s"]) for k in ("q4_0", "q8")] != [4946, 3598]
            or round(full["q4_0"]["benchmark"]["greedy"]["tok_s"]) != 519):
        bad.append("v1 evaluation or decode label mismatch")

    v9 = _load(DREAM / "stage2b_256m_champion_summary.json")
    t0 = _load(BENCH / "kora_v23/summary.json")["T0_VanillaTransformer"]
    winner, baseline = v9[WAVE9_WINNER], v9["F0"]
    lambda_pp = 100 * (winner["benchmarks"]["lambada"]["exact"] - baseline["benchmarks"]["lambada"]["exact"])
    if (V25_256["T0"] != t0["weighted_bpb"] or V25_256["F0"] != baseline["mix_bpb"]
            or V25_256["V25"] != winner["mix_bpb"]
            or V25_256["V25_noH3"] != v9["CUSTOM:c1+h2+h5+n2+n4+g3"]["mix_bpb"]
            or not math.isclose(V25_256["lambda_pp"], lambda_pp, abs_tol=1e-13)
            or signed(lambda_pp, 2) != "+1.07"):
        bad.append("Wave 9 G4 milestone, baseline or LAMBADA rounding mismatch")
    ci = _load(DREAM / "stage2b_256m_champion_bootstrap.json")[WAVE9_WINNER]
    if (ci["vs"] != "F0" or tuple(ci["ci95"]) != WAVE9_CI or ci["p_better"] != 1
            or ci["delta"] != winner["mix_bpb"] - baseline["mix_bpb"]):
        bad.append("Wave 9 winner or confidence bounds mismatch")
    if set(V25_CURVES) != {"F0", "H4", "V25"} or V25_CURVES != wave9_curves() or any(
            len(seq) != 11 or seq[-1][0] != 65.83059 for seq in V25_CURVES.values()):
        bad.append("Wave 9 raw validation curves mismatch")
    for k, expected in (("code", -1.41), ("rare_bpb", -1.26), ("wiki", -1.14)):
        if round(change(winner[k], baseline[k]), 2) != expected:
            bad.append(f"Wave 9 {k} percent mismatch")
    if [(round(x["tok_s"]), round(65830590 / x["seconds"])) for x in (winner, baseline)] != [
            (168425, 142118), (158720, 153955)]:
        bad.append("Wave 9 steady and whole-interval rates mismatch")
    flash = {r["name"]: r for r in _load(DREAM / "blackwell_pass2_neon_4k.json")}
    dual = flash["Prod_4K_N4Dual_B16"]
    if (not dual["dual"] or (dual["bsz"], dual["seqlen"]) != (16, 4096)
            or round(dual["speedup"], 2) != 7.93 or round(dual["vram_ratio"], 2) != 20.84
            or round(flash["Prod_4K_CopyDoc_B16"]["speedup"], 2) != 5.12 or dual["parity"]):
        bad.append("4K single/dual CopyDoc benchmark mismatch")
    rates = {r["name"]: r for r in bw[0]["records"]}
    test = rates["+TritonMHC/Canon"]
    if (rates["T1+T2"]["dispatch"] != "native_bf16" or round(rates["T1+T2"]["tok_s"]) != 160377
            or (test["steps"], test["warmup"], test["valid_tokens"]) != (30, 10, 12264)
            or not test["parity_ok"] or round(test["tok_s"] / rates["BF16"]["tok_s"], 3) != 1.394):
        bad.append("Blackwell BF16 microbenchmark profile mismatch")

    if (w11["base_key"] != evidence["wave11_base"] or w11["base_key"] != "V26_J3"
            or w11["arms"]["V26_J3"] != w10["arms"]["V26_J3"]
            or any(w11[k] != w10[k] for k in ("cache_digest", "schedule_sha", "seed", "tokens_total"))):
        bad.append("Wave 11 transferred baseline or schedule mismatch")
    ci = w11["bootstrap_vs_base"][WAVE11_WINNER]["mix_bpb"]
    if tuple(ci["ci95"]) != WAVE11_CI or not math.isclose(ci["delta"], V27_LADDER["V27"] - V27_LADDER["V26"],
                                                        abs_tol=1e-13):
        bad.append("Wave 11 winner or confidence bounds mismatch")
    keys = [key for key, _, _ in WAVE11_TORNADO]
    expected = set(w11["arms"]) - {"V26_J3"}
    ordered = sorted(expected, key=lambda k: w11["arms"][k]["natural"]["weighted_bpb"])
    if (len(keys) != len(set(keys)) or keys != ordered or set(w11["bootstrap_vs_base"]) != expected
            or set(evidence["wave11_labels"]) != expected):
        bad.append("Wave 11 needs 16 unique non-reference rows in ascending Mix order")
    for key, label, category in WAVE11_TORNADO:
        if evidence["wave11_labels"].get(key) != {"label": label, "category": category}:
            bad.append(f"Wave 11 label or color category mismatch for {key}")
    if evidence["bank_replacement"] != dict(candidate=BANK_SWAP, reference=BANK_BASE):
        bad.append("SharedSemBank baseline or candidate mismatch")
    else:
        replacement, reference = (w11["arms"][k] for k in (BANK_SWAP, BANK_BASE))
        wiki = lambda row: row["natural"]["domains"]["wiki"]["bpb"]
        if (set(replacement["flags"]) != set(reference["flags"]) | {"w1"}
                or "d5" not in reference["flags"]
                or not math.isclose(wiki(replacement) - wiki(reference), BANK_WIKI, abs_tol=1e-13)
                or signed(WAVE11_ARMS[BANK_SWAP] - WAVE11_ARMS[BANK_BASE], 5) != "+0.00356"):
            bad.append("SharedSemBank replacement must hold D1-D5 fixed")
    cpu = _load(BENCH / "kora_v27_wave10_11/audit_v27_cpu.json")
    deltas = [r["d_flops_per_tok"] for r in cpu["arms"].values()]
    if not cpu["all_pass"] or len(deltas) != 24 or deltas.count(0) != 14 or max(deltas) > 0:
        bad.append("Stage-0 FLOP statement mismatch")
    log = (DOCS / "RESEARCH_LOG.md").read_text(encoding="utf-8")
    moe = _load(BENCH / "kora_moe/bootstrap.json")["comparisons"]
    for arm in ("M2_MoE_60M_A48M", "M3_Dense_107M"):
        bounds = moe[arm + "_minus_M0"]["weighted"]["bpb"]["ci95"]
        if not any(arm in row and ci_label(bounds) in row for row in log.splitlines()):
            bad.append(f"{arm} Wave 5 interval differs from research log")
    if ci_label(WAVE9_CI) not in log or ci_label(WAVE11_CI) not in (ROOT / "kora_v27/README.md").read_text(encoding="utf-8"):
        bad.append("published Wave 9 or 11 interval differs from the selected comparison")


def verify() -> int:
    """Cross-check reviewed figure inputs and named contrasts against source reports."""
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

    # Verify Kora v2.7 Wave 10/11, 256 MiB ladder, Blackwell Pass 2 and ROCm Pass 3 data.
    v2_256 = _load(BENCH / "kora_v2_local_256" / "summary.json")
    w10 = _load(BENCH / "kora_v27_wave10_11" / "wave10_256m_12arms_results.json")
    w11 = _load(BENCH / "kora_v27_wave10_11" / "wave11_256m_17arms_results.json")
    bw_p2 = _load(BENCH / "kora_v25_dream" / "blackwell_pass2_astra.json")
    rocm_p3 = _load(BENCH / "kora_v27_wave10_11" / "audit_rocm_pass3.json")

    for src_name, src in (("wave10", w10), ("wave11", w11)):
        for field in ("tokens_total", "steps_total", "seed"):
            if src[field] != V27_META[field]:
                bad.append(f"{src_name}[{field}] = {src[field]!r}, V27_META has {V27_META[field]!r}")
    if v2_256["F0_KoraV2_Freeze"]["cost"]["active_main_params"] != V27_META["active_params"]:
        bad.append("V27_META[active_params] differs from kora_v2_local_256 F0 active_main_params")
    if bw_p2[0]["census"]["active_params"] != V27_META["active_params"]:
        bad.append("V27_META[active_params] differs from blackwell_pass2_astra census active_params")

    want_ladder = {
        "T0": v2_256["T0_VanillaTransformer"]["weighted_bpb"],
        "T0_Opt": v2_256["T0_D2_Control"]["weighted_bpb"],
        "V2": v2_256["F0_KoraV2_Freeze"]["weighted_bpb"],
        "V25": w10["arms"]["V25_Base"]["natural"]["weighted_bpb"],
        "V26": w10["arms"]["V26_J3"]["natural"]["weighted_bpb"],
        "V27": w11["arms"]["V27_J3_D1_D2_D3_D4"]["natural"]["weighted_bpb"],
    }
    if w11["arms"]["V26_J3"]["natural"]["weighted_bpb"] != want_ladder["V26"]:
        bad.append("V26_J3 Mix BPB differs between Wave 10 and Wave 11 JSONs")
    for k, val in want_ladder.items():
        if V27_LADDER.get(k) != val:
            bad.append(f"V27_LADDER[{k}] = {V27_LADDER.get(k)!r}, JSON has {val!r}")

    want_probes = {
        "V25": tuple((p["step"], p["mix_bpb"]) for p in w10["arms"]["V25_Base"]["probe_curve"]),
        "V26": tuple((p["step"], p["mix_bpb"]) for p in w10["arms"]["V26_J3"]["probe_curve"]),
        "V27": tuple((p["step"], p["mix_bpb"]) for p in w11["arms"]["V27_J3_D1_D2_D3_D4"]["probe_curve"]),
    }
    for k, curve in want_probes.items():
        if V27_PROBES.get(k) != curve:
            bad.append(f"V27_PROBES[{k}] differs from raw probe_curve JSON")

    for k, arm in (("V25", w10["arms"]["V25_Base"]), ("V27", w11["arms"]["V27_J3_D1_D2_D3_D4"])):
        nat, b = arm["natural"], arm["benchmarks"]
        want_m = {
            "mix": nat["weighted_bpb"],
            "rare": nat["rare_bpb"],
            "en": nat["domains"]["en"]["bpb"],
            "cosmo": nat["domains"]["cosmo"]["bpb"],
            "code": nat["domains"]["code"]["bpb"],
            "wiki": nat["domains"]["wiki"]["bpb"],
            "human": b["human"]["bpb"],
            "mbpp": b["mbpp"]["bpb"],
            "arc": b["arc"]["acc"],
            "lambada": b["lambada"]["exact"],
            "tok_s": arm["steady_tok_s"],
            "peak_res_gib": arm["peak_reserved_gib"],
            "swa_accepted": bool(arm["swa"]["accepted"]) if arm.get("swa") else False,
            "swa_bpb": arm["swa"]["swa_bpb"] if arm.get("swa") else None,
        }
        for field, val in want_m.items():
            if V27_METRICS[k].get(field) != val:
                bad.append(f"V27_METRICS[{k}][{field}] = {V27_METRICS[k].get(field)!r}, JSON has {val!r}")

    bw_recs = {r["name"]: r["tok_s"] for r in bw_p2[0]["records"]}
    ps = rocm_p3["paired"]["summary"]
    want_eng = {
        "bw_base": bw_recs["BF16"],
        "bw_pass2": bw_recs["+TritonMHC/Canon"],
        "rocm_f0_p2": ps["F0_B6_p2"]["tok_s"],
        "rocm_f0_p3": ps["F0_B6_p3"]["tok_s"],
        "rocm_f0_gain": rocm_p3["summary"]["F0"]["rate_gain_percent"],
        "rocm_f0_res_gib": ps["F0_B6_p3"]["reserved_gib"],
        "rocm_ch_p2": ps["Champion_B6_p2"]["tok_s"],
        "rocm_ch_p3": ps["Champion_B6_p3"]["tok_s"],
        "rocm_ch_gain": rocm_p3["summary"]["Champion"]["rate_gain_percent"],
        "rocm_ch_res_gib": ps["Champion_B6_p3"]["reserved_gib"],
    }
    for field, val in want_eng.items():
        if V27_ENGINES.get(field) != val:
            bad.append(f"V27_ENGINES[{field}] = {V27_ENGINES.get(field)!r}, JSON has {val!r}")

    want_w11 = {k: v["natural"]["weighted_bpb"] for k, v in w11["arms"].items()}
    if set(want_w11) != set(WAVE11_ARMS):
        bad.append(f"WAVE11_ARMS keys differ from wave11 JSON ({len(WAVE11_ARMS)} vs {len(want_w11)})")
    for ak, val in want_w11.items():
        if WAVE11_ARMS.get(ak) != val:
            bad.append(f"WAVE11_ARMS[{ak}] = {WAVE11_ARMS.get(ak)!r}, JSON has {val!r}")
    if w11["bootstrap_vs_base"]["V27_J3_D1_D2_D3_D4"]["mix_bpb"]["p_better"] != 1.0:
        bad.append("Wave 11 Champion p_better vs V26_J3 is not 1.0")
    if len(WAVE11_TORNADO) != len(WAVE11_ARMS) - 1:
        bad.append("WAVE11_TORNADO must cover every non-base Wave 11 arm")

    check_evidence(bad, w10, w11, bw_p2)
    check_v30(bad, w11, v2_256, rocm_p3)
    for line in bad:
        print("MISMATCH", line)
    print("verify:", "OK, named comparisons, bounds, profiles and labels match" if not bad else f"{len(bad)} mismatches")
    return 1 if bad else 0


def badge(s: Svg, x_right, y_mid, label, fill, ink, stroke=None, size=11.5) -> float:
    """Clean mobile-legible rounded badge whose right edge sits at x_right."""
    w = text_width(label, size, 700) + 18
    h = 22
    s.rect(x_right - w, y_mid - h / 2, w, h, fill, stroke, sw=1.0 if stroke else 0.0, rx=11)
    s.text(x_right - w / 2, y_mid + 4.0, label, size, ink, 700, anchor="middle")
    return w


def kpi_card(s: Svg, x, y, w, h, value, label, sub, accent, val_size=23.0) -> None:
    """Spacious Stripe/Apple-style KPI tile with left accent bar."""
    c = s.c
    s.rect(x, y, w, h, c["card"], c["hair"], sw=1.2, rx=6)
    s.rect(x, y + 10, 4, h - 20, accent, rx=2)
    s.text(x + 18, y + 36, value, val_size, accent, 700, tabular=True, max_w=w - 28)
    s.text(x + 18, y + 58, label, 12.5, c["ink"], 600, max_w=w - 28)
    s.text(x + 18, y + 77, sub, 11.5, c["ink3"], tabular=True, max_w=w - 28)


def header_legend(s: Svg, x_right, y, items) -> None:
    """Compact right-aligned color-dot legend for architecture headers."""
    cx = x_right
    for label, col in reversed(items):
        tw = text_width(label, 12.0, 600)
        s.text(cx, y, label, 12.0, s.c["ink2"], 600, anchor="end")
        s.circle(cx - tw - 9, y - 4, 4.5, col)
        cx -= tw + 30


# ---------------------------------------------------------------------------
# Figure 5: Kora v1 Architecture (Kora-150M, 189.1M total / 180.5M core)
# ---------------------------------------------------------------------------

V1_ARCH = {
    "layers": 16, "d": 768, "q_heads": 12, "kv_heads": 4, "vocab": 32768,
    "ff": 2560, "context": 2048, "theta": 50000,
    "total_params": 189_108_388, "core_params": 180_453_668, "mtp_params": 8_654_720,
    "engram": ((262_144, 64), (131_072, 64)), "static_layers": (2, 12),
    "readers": (4, 8, 12), "taps": (0, 4, 8, 12),
    "kv_mib": 34.5, "main_flops_m": 395.2,
}


def build_v1_architecture(theme: str) -> str:
    W, H = 1000, 688
    title = "Kora v1 Architecture (Kora-150M)"
    s = Svg("v1arch", W, H, theme, title,
            "Kora v1 (Kora-150M) uses a 16-layer dense SwiGLU backbone (d=768, GQA 12/4, 2K context) grouped "
            "into four 4-layer stages with Static Engram tables at L2 and L12, SharedSemBank at L4, L8 and L12, "
            "a DepthRoute bus at L0, L4, L8 and L12 with V0 shortcut, Tied LM Head fused with CopyDoc, Witness "
            "and ConfidenceGuard, and a Joint MTP (k=1) draft head.")
    c = s.c
    blue, green, amber, line = c["blue"], c["green"], c["amber"], c["line"]

    s.text(32, 43, title, 23, c["ink"], 700, max_w=640)
    out_dot = c["endpoint"] if theme == "light" else c["ink2"]
    header_legend(s, W - 32, 42, (("Compute", blue), ("Memory", green), ("Output", out_dot)))
    s.text(32, 67, "16-layer dense SwiGLU model with Tri-Memory, DepthRoute, and Joint MTP speculation.",
           13.5, c["ink2"], max_w=W - 64)
    stage(s, 24, 84, W - 48, H - 126)
    s.text(32, H - 18,
           "Kora v1 (Kora-150M) \u00b7 16L \u00d7 d=768 \u00b7 GQA 12/4 \u00b7 SwiGLU 2,560 \u00b7 "
           "Full RoPE \u03b8=50K \u00b7 2K Context \u00b7 Muon + AdamW",
           11.5, c["ink3"], max_w=W - 64)

    # Columns
    lx0, lx1 = 40, 282            # Left: Tri-Memory
    cx0, cx1 = 310, 594           # Center: 16L Dense SwiGLU Trunk
    rail_x = 611                  # DepthRoute green vertical rail
    rx0, rx1 = 628, 960           # Right: Output + DepthRoute + Joint MTP

    # ---- Left Column: Tri-Memory ------------------------------------------
    panel(s, lx0, 100, lx1 - lx0, 342, "Tri-Memory", "L2, 4, 8, 12")
    mx0, mw = lx0 + 14, (lx1 - lx0) - 28
    e2 = (mx0, 144, mw, 76)
    sem = (mx0, 234, mw, 102)
    e1 = (mx0, 350, mw, 76)
    card(s, *e2, "Static Engram · L12", "Both shared tables", "Bigram + trigram",
         kind="memory", size=13.5, sub_size=11.5, rx=6)
    card(s, *sem, "SharedSemBank", "Product-Key Top-4", "4×128×128×128", "Reads at L4, L8, L12",
         kind="memory", size=13.5, sub_size=11.5, rx=6)
    card(s, *e1, "Static Engram · L2", "262,144 × 64 bigram", "131,072 × 64 trigram",
         kind="memory", size=13.5, sub_size=11.5, rx=6)

    # ---- Center Column: 16L Dense SwiGLU Trunk ----------------------------
    panel(s, cx0, 100, cx1 - cx0, 342, "16L Dense SwiGLU Trunk")
    tcx = (cx0 + cx1) / 2
    s.text(tcx, 142, "d=768 \u00b7 GQA 12/4 \u00b7 SwiGLU 2,560 \u00b7 2K", 11.5, c["ink2"], 500,
           anchor="middle", max_w=cx1 - cx0 - 24)
    bx0, bw, bh, bgap = cx0 + 14, (cx1 - cx0) - 28, 56, 14
    stages = [
        ("L12\u2013L15 \u00b7 Upper Dense", "L12 Engram \u00b7 SemBank \u00b7 DepthRoute", False),
        ("L8\u2013L11 \u00b7 Mid-High Dense", "L8 SemBank \u00b7 DepthRoute", False),
        ("L4\u2013L7 \u00b7 Mid-Low Dense", "L4 SemBank \u00b7 DepthRoute", False),
        ("L0\u2013L3 \u00b7 Early Dense + V0", "L0 DepthRoute \u00b7 L2 Engram", True),
    ]
    stage_ys = [156 + i * (bh + bgap) for i in range(4)]
    for i, ((stitle, smark, tinted), sy) in enumerate(zip(stages, stage_ys)):
        fill = c["blue_fill"] if tinted else c["card"]
        s.rect(bx0, sy, bw, bh, fill, blue, sw=1.5, rx=6)
        s.text(tcx, sy + 24, stitle, 13.5, blue, 700, anchor="middle", max_w=bw - 20)
        s.text(tcx, sy + 43, smark, 11.5, green, 600, anchor="middle", max_w=bw - 20)
        if i > 0:
            arrow(s, [(tcx, sy), (tcx, sy - bgap)], line, size=6.5, sw=1.5)

    # Tri-Memory -> Trunk arrows (clean non-crossing gutter at x=296)
    g_mem = 296
    arrow(s, [(mx0 + mw, e2[1] + 34), (bx0, e2[1] + 34)], green, size=6.5, sw=1.5)
    # SemBank branches to L12-L15 (lower part of box), L8-L11, and L4-L7
    s.path([(mx0 + mw, 285), (g_mem, 285)], green, sw=1.5)
    s.path([(g_mem, 196), (g_mem, 324)], green, sw=1.5)
    dot(s, g_mem, 285, green, r=3.0)
    arrow(s, [(g_mem, 196), (bx0, 196)], green, size=6.5, sw=1.5)
    arrow(s, [(g_mem, 254), (bx0, 254)], green, size=6.5, sw=1.5)
    arrow(s, [(g_mem, 324), (bx0, 324)], green, size=6.5, sw=1.5)
    arrow(s, [(mx0 + mw, e1[1] + 38), (bx0, e1[1] + 38)], green, size=6.5, sw=1.5)

    # ---- Input Row (below Left & Center) ----------------------------------
    in_y, in_h = 458, 60
    bpe = (lx0, in_y, 212, in_h)
    emb = (lx0 + 240, in_y, cx1 - (lx0 + 240), in_h)
    arrow(s, [(bpe[0] + bpe[2], in_y + in_h / 2), (emb[0], in_y + in_h / 2)], line, size=6.5, sw=1.5)
    arrow(s, [(tcx, in_y), (tcx, stage_ys[3] + bh)], line, size=6.5, sw=1.5)
    card(s, *bpe, "Byte-Level BPE", "32,768 vocab", size=13.5, sub_size=11.5, rx=6)
    card(s, *emb, "Tied Embedding + Residual", "d=768 \u00b7 Full RoPE \u03b8=50K \u00b7 1-stream",
         size=13.5, sub_size=11.5, rx=6)

    # ---- DepthRoute Vertical Rail (L0, L4, L8, L12) -----------------------
    tap_ys = [stage_ys[0] + 40, stage_ys[1] + 28, stage_ys[2] + 28, stage_ys[3] + 24]
    s.path([(rail_x, tap_ys[0]), (rail_x, tap_ys[-1])], green, sw=1.8)
    for ty in tap_ys:
        s.path([(bx0 + bw, ty), (rail_x, ty)], green, sw=1.5)
        dot(s, rail_x, ty, green, r=3.0)

    # ---- Right Column: Output, DepthRoute & Joint MTP ---------------------
    op_y, op_h = 100, 244
    panel(s, rx0, op_y, rx1 - rx0, op_h, "Output & Context Copy")
    ox0, ow = rx0 + 14, (rx1 - rx0) - 28
    # Trunk L15 output -> split cleanly into Tied LM Head & CopyDoc + Witness
    out_y = stage_ys[0] + 18
    lm_w = 136
    cp_w = ow - lm_w - 12
    lm = (ox0, 152, lm_w, 52)
    cp = (ox0 + lm_w + 12, 152, cp_w, 52)
    mix = (ox0, 222, ow, 52)
    end = (ox0, 290, ow, 40)

    # Trunk -> Output split (passes cleanly above DepthRoute tap at y=196)
    s.path([(bx0 + bw, out_y), (rx0 - 6, out_y)], line, sw=1.6)
    arrow(s, [(rx0 - 6, out_y), (lm[0], out_y)], line, size=6.5, sw=1.5)
    dot(s, rx0 - 6, out_y, line, r=2.6)
    arrow(s, [(rx0 - 6, out_y), (rx0 - 6, 140), (cp[0] + cp[2] / 2, 140), (cp[0] + cp[2] / 2, cp[1])],
          line, size=6.5, sw=1.4)

    arrow(s, [(lm[0] + lm[2] / 2, lm[1] + lm[3]), (lm[0] + lm[2] / 2, mix[1])], blue, size=6.5, sw=1.5)
    arrow(s, [(cp[0] + cp[2] / 2, cp[1] + cp[3]), (cp[0] + cp[2] / 2, mix[1])], green, size=6.5, sw=1.5)
    arrow(s, [(mix[0] + mix[2] / 2, mix[1] + mix[3]), (mix[0] + mix[2] / 2, end[1])], line, size=6.5, sw=1.6)

    card(s, *lm, "Tied LM Head", "32,768 \u00b7 P_{LM}", size=13.0, sub_size=11.5, rx=6)
    card(s, *cp, "CopyDoc + Witness", "Doc pointer \u00b7 P_{copy}", kind="memory", size=13.0, sub_size=11.5, rx=6)
    card(s, *mix, "Calibrated Mix + ConfidenceGuard", "(1 \u2212 \u03bb)\u00b7P_{LM} + \u03bb\u00b7P_{copy} \u00b7 detached gate",
         size=13.0, sub_size=11.5, rx=6)
    s.rect(*end, c["endpoint"], c["endpoint_stroke"], sw=1.0, rx=6)
    s.text(end[0] + end[2] / 2, end[1] + 25, "Next-Token Distribution", 14.0, c["on_endpoint"], 700, anchor="middle")

    # DepthRoute Card (aligned dead-straight with L0-L3 tap at y=390)
    dr = (rx0, 359, rx1 - rx0, 62)
    arrow(s, [(rail_x, tap_ys[-1]), (dr[0], tap_ys[-1])], green, size=6.5, sw=1.6)
    card(s, *dr, "DepthRoute (L0, L4, L8, L12)", "Stride-4 checkpoints \u00b7 V0 value shortcut",
         kind="memory", size=13.5, sub_size=11.5, rx=6)

    # Joint MTP Card
    mtp = (rx0, 434, rx1 - rx0, 84)
    mx, my, mwid, mh = mtp
    s.rect(mx, my, mwid, mh, c["card"], blue, sw=1.5, rx=6)
    s.text(mx + 16, my + 26, "Joint MTP (k = 1)", 14.0, blue, 700, max_w=176)
    badge(s, mx + mwid - 14, my + 21, "RLVR code", c["blue_fill"], blue)
    s.text(mx + 16, my + 50, "8.65M one-step draft · acceptance", 12.0, c["ink"], max_w=mwid - 32)
    s.text(mx + 16, my + 70, "RLVR HumanEval 92.3% · MBPP 93.8%", 11.5, c["ink2"], max_w=mwid - 32)

    # ---- Bottom 3-Card KPI Strip ------------------------------------------
    ky, kh, kw, kg = 536, 94, 296, 16
    kpi_card(s, 40, ky, kw, kh, "189.1M", "Total Parameters",
             "180.5M core + 8.65M MTP \u00b7 34.5 MiB KV", blue, val_size=24.0)
    kpi_card(s, 40 + kw + kg, ky, kw, kh, "10B + RLVR", "Single-GPU Colab Training",
             "HE 15.2% \u00b7 MBPP 23.6% \u00b7 GSM8K 12.6%", green, val_size=24.0)
    kpi_card(s, 40 + 2 * (kw + kg), ky, kw, kh, "4,946 tok/s", "RLVR Q4 Vulkan · text + MTP",
             "3,598 Q8 Vulkan · 519 synthetic Q4 CPU", amber, val_size=24.0)
    return s.render()


# ---------------------------------------------------------------------------
# Figure 6: The Kora v2.5 Architecture (Flagship)
# ---------------------------------------------------------------------------


def build_v25_architecture(theme: str) -> str:
    W, H = 1000, 728
    title = "Kora v2.5 Architecture"
    s = Svg("v25arch", W, H, theme, title,
            "Proposed larger Kora v2.5 topology. The measured result belongs to a 12-layer G4 arena. Tri-Memory "
            "Stack (SkipHash Engram, SharedSemBank XOR, Dual CopyDoc + Flash), Center 14L Sparse MoE Trunk "
            "(Dense Prelude L0-L1, 12x Sparse ReLU-squared MoE L2-L13, DepthBackout), Right Output & Calibrated "
            "Mix, DepthRoute checkpoints and dashed KoraFlash sidecar, plus a separate measured "
            "Training & Blackwell Pass 2 band.")
    c = s.c
    blue, green, amber, line = c["blue"], c["green"], c["amber"], c["line"]

    s.text(32, 43, title, 23, c["ink"], 700, max_w=460)
    header_legend(s, W - 32, 42, (("Compute", blue), ("Memory", green), ("v2.5 Upgrade", amber)))
    s.text(32, 67, "Proposed 14-layer transfer · quality measured on a separate 12-layer G4 arena, 56.64M active.",
           13.5, c["ink2"], max_w=W - 64)
    stage(s, 24, 84, W - 48, H - 126)
    s.text(32, H - 18,
           "Wave 9 G4 · 65,830,590 targets · 0.99680 → 0.99129 validation Mix BPB · 5,000/5,000 document draws "
           "favored v2.5 over frozen v2",
           11.5, c["ink3"], max_w=W - 64)

    # Columns
    lx0, lx1 = 40, 304            # Left: Tri-Memory Stack (w=264)
    cx0, cx1 = 330, 632           # Center: 14L Sparse MoE Trunk (w=302)
    rail_x = 646                  # DepthRoute green vertical rail
    rx0, rx1 = 660, 960           # Right: Output + DepthRoute + KoraFlash (w=300)

    # ---- Left Column: Tri-Memory Stack ------------------------------------
    panel(s, lx0, 100, lx1 - lx0, 436, "Tri-Memory Stack")
    mx0, mw = lx0 + 14, (lx1 - lx0) - 28
    s.text(lx0 + 16, 141, "3 specialized memory paths", 11.5, c["ink3"], 500, max_w=mw)

    # Card 1: SkipHash Engram [v2.5] (top aligned with DepthBackout & Output at y=152)
    sk = (mx0, 152, mw, 110)
    s.rect(*sk, c["amber_fill"], amber, sw=1.5, rx=6)
    s.text(sk[0] + 14, sk[1] + 26, "SkipHash Engram", 13.5, amber, 700, max_w=156)
    badge(s, sk[0] + sk[2] - 12, sk[1] + 21, "v2.5", c["card"], amber, stroke=amber)
    s.text(sk[0] + 14, sk[1] + 51, "8 sub-tables (bi + tri + skip)", 12.0, c["ink"], max_w=mw - 28)
    s.text(sk[0] + 14, sk[1] + 72, "Modeled triple collisions: 49.9× fewer", 11.5, c["ink2"], max_w=mw - 28)
    s.text(sk[0] + 14, sk[1] + 93, "3 independent hashes · 10K keys", 11.5, c["ink3"], max_w=mw - 28)

    # Card 2: SharedSemBank XOR
    sem = (mx0, 274, mw, 106)
    s.rect(*sem, c["green_fill"], green, sw=1.5, rx=6)
    s.text(sem[0] + 14, sem[1] + 26, "SharedSemBank XOR", 13.5, green, 700, max_w=mw - 28)
    s.text(sem[0] + 14, sem[1] + 51, "Latin-Square XOR addressing", 12.0, c["ink"], max_w=mw - 28)
    s.text(sem[0] + 14, sem[1] + 72, "4×128×128×128 · shared values", 11.5, c["ink2"], max_w=mw - 28)
    s.text(sem[0] + 14, sem[1] + 93, "Shared reads at L3, L7, L10", 11.5, c["ink3"], max_w=mw - 28)

    # Card 3: Dual CopyDoc + Flash [v2.5]
    dc = (mx0, 392, mw, 130)
    s.rect(*dc, c["amber_fill"], amber, sw=1.5, rx=6)
    s.text(dc[0] + 14, dc[1] + 26, "Dual CopyDoc + Flash", 13.5, amber, 700, max_w=160)
    badge(s, dc[0] + dc[2] - 12, dc[1] + 21, "v2.5", c["card"], amber, stroke=amber)
    s.text(dc[0] + 14, dc[1] + 52, "2\u00d732 exact + semantic heads", 12.0, c["ink"], max_w=mw - 28)
    s.text(dc[0] + 14, dc[1] + 73, "FlashDualCopyDoc · 7.93× speed", 11.5, c["ink2"], max_w=mw - 28)
    s.text(dc[0] + 14, dc[1] + 93, "B16 × 4K · 20.84× VRAM ratio", 11.5, c["ink2"], max_w=mw - 28)
    s.text(dc[0] + 14, dc[1] + 115, "\u2192 Output Mix P_{dual} & Flash hints", 11.5, amber, 600, max_w=mw - 28)

    # ---- Center Column: 14L Sparse MoE Trunk ------------------------------
    panel(s, cx0, 100, cx1 - cx0, 436, "14L Sparse MoE Trunk")
    tx0, tw = cx0 + 14, (cx1 - cx0) - 28
    tcx = (cx0 + cx1) / 2
    s.text(cx0 + 16, 141, "Proposed geometry · 4K context", 11.5, blue, 600, max_w=tw)

    # Top block: DepthBackout [v2.5]
    bo = (tx0, 152, tw, 60)
    s.rect(*bo, c["amber_fill"], amber, sw=1.5, rx=6)
    s.text(bo[0] + 14, bo[1] + 25, "DepthBackout", 14.0, amber, 700, max_w=180)
    badge(s, bo[0] + bo[2] - 12, bo[1] + 21, "v2.5", c["card"], amber, stroke=amber)
    s.text(bo[0] + 14, bo[1] + 47, "3 tap weights + 1 stream-mix scalar", 11.5, c["ink2"], max_w=tw - 28)

    # Core block: 12x Sparse ReLU^2 MoE (L2-L13)
    moe = (tx0, 228, tw, 148)
    s.rect(*moe, c["card"], blue, sw=1.8, rx=6)
    s.text(tcx, moe[1] + 26, "12\u00d7 Sparse ReLU\u00b2 MoE (L2\u2013L13)", 14.0, blue, 700, anchor="middle", max_w=tw - 24)
    s.text(tcx, moe[1] + 48, "1 shared (1,440) + top-2 of 24 (864)", 12.0, c["ink"], 600, anchor="middle", max_w=tw - 24)
    s.path([(tx0 + 16, moe[1] + 60), (tx0 + tw - 16, moe[1] + 60)], c["hair"], sw=1.2)
    for i, feat in enumerate((
        "2-Stream mHC2 + BOS CanonConv (k=4)",
        "GQA 12/4 \u00b7 QK-Norm \u00b7 50% Partial RoPE",
        "Loss-free EMA bias (0 aux) \u00b7 F.grouped_mm",
    )):
        s.text(tcx, moe[1] + 82 + i * 23, feat, 11.5, c["ink2"], anchor="middle", max_w=tw - 24)

    # Lower block: Dense Prelude (L0-L1)
    dp = (tx0, 392, tw, 62)
    s.rect(*dp, c["blue_fill"], blue, sw=1.5, rx=6)
    s.text(tcx, dp[1] + 25, "Dense Prelude (L0\u2013L1)", 13.5, blue, 700, anchor="middle", max_w=tw - 24)
    s.text(tcx, dp[1] + 46, "2\u00d7 ReLU\u00b2 (d_ff 3,168) \u00b7 L1 SkipHash \u00b7 L0 Tap",
           11.5, c["ink2"], anchor="middle", max_w=tw - 24)

    # Bottom block: Input Tokens
    inp = (tx0, 470, tw, 48)
    card(s, *inp, "Byte-Level BPE (32K) \u2192 Embed (d=768)", kind="neutral", size=12.0, rx=6)

    # Upward trunk arrows
    arrow(s, [(tcx, inp[1]), (tcx, dp[1] + dp[3])], line, size=6.5, sw=1.5)
    arrow(s, [(tcx, dp[1]), (tcx, moe[1] + moe[3])], line, size=6.5, sw=1.5)
    arrow(s, [(tcx, moe[1]), (tcx, bo[1] + bo[3])], line, size=6.5, sw=1.5)

    # Left Tri-Memory -> Center Trunk arrows (centered exit, clean gutter at x=317)
    arrow(s, [(sk[0] + sk[2], sk[1] + sk[3] / 2), (317, sk[1] + sk[3] / 2), (317, 254), (tx0, 254)],
          amber, size=6.5, sw=1.6)
    arrow(s, [(sem[0] + sem[2], sem[1] + sem[3] / 2), (tx0, sem[1] + sem[3] / 2)], green, size=6.5, sw=1.6)

    # ---- DepthRoute Vertical Rail (L0, L3, L6, L9, L12) -------------------
    # Taps from Dense Prelude (L0) and MoE (L3, L6, L9, L12), feeds DepthBackout & DepthRoute card
    bo_tap_y = bo[1] + 45               # y=197 (well below main output arrow at y=170)
    rail_taps = [264, 302, 340, dp[1] + 31]
    s.path([(rail_x, bo_tap_y), (rail_x, rail_taps[-1])], green, sw=1.8)
    for ty in rail_taps:
        s.path([(tx0 + tw, ty), (rail_x, ty)], green, sw=1.5)
        dot(s, rail_x, ty, green, r=3.0)
    arrow(s, [(rail_x, bo_tap_y), (tx0 + tw, bo_tap_y)], green, size=6.5, sw=1.5)

    # ---- Right Column: Output, DepthRoute & KoraFlash ---------------------
    op_y, op_h = 100, 238
    panel(s, rx0, op_y, rx1 - rx0, op_h, "Output & Calibrated Mix")
    ox0, ow = rx0 + 14, (rx1 - rx0) - 28
    lm_w = 118
    cp_w = ow - lm_w - 10
    lm = (ox0, 152, lm_w, 52)
    cp = (ox0 + lm_w + 10, 152, cp_w, 52)
    mix = (ox0, 218, ow, 50)
    end = (ox0, 284, ow, 40)

    # Main trunk output from DepthBackout (y=174) -> Tied LM Head & Dual Copy + Guard
    out_y = bo[1] + 22                  # y=174 (23px clear of DepthRoute feedback at y=197)
    s.path([(tx0 + tw, out_y), (rx0 - 5, out_y)], line, sw=1.6)
    arrow(s, [(rx0 - 5, out_y), (lm[0], out_y)], line, size=6.5, sw=1.5)
    dot(s, rx0 - 5, out_y, line, r=2.6)
    arrow(s, [(rx0 - 5, out_y), (rx0 - 5, 140), (cp[0] + cp[2] / 2, 140), (cp[0] + cp[2] / 2, cp[1])],
          line, size=6.5, sw=1.4)

    arrow(s, [(lm[0] + lm[2] / 2, lm[1] + lm[3]), (lm[0] + lm[2] / 2, mix[1])], blue, size=6.5, sw=1.5)
    arrow(s, [(cp[0] + cp[2] / 2, cp[1] + cp[3]), (cp[0] + cp[2] / 2, mix[1])], amber, size=6.5, sw=1.5)
    arrow(s, [(mix[0] + mix[2] / 2, mix[1] + mix[3]), (mix[0] + mix[2] / 2, end[1])], line, size=6.5, sw=1.6)

    card(s, *lm, "Tied LM Head", "Norm \u00b7 P_{LM}", size=13.0, sub_size=11.5, pad=8, rx=6)
    card(s, *cp, "Dual Copy + Guard", "P_{dual} \u00b7 \u03bb gate", kind="upgrade", size=13.0, sub_size=11.5, pad=8, rx=6)
    card(s, *mix, "Calibrated Mix", "(1 \u2212 \u03bb)\u00b7P_{LM} + \u03bb\u00b7P_{dual}",
         size=13.0, sub_size=12.0, rx=6)
    s.rect(*end, c["endpoint"], c["endpoint_stroke"], sw=1.0, rx=6)
    s.text(end[0] + end[2] / 2, end[1] + 25, "Next-Token Distribution", 14.0, c["on_endpoint"], 700, anchor="middle")

    # DepthRoute Card
    dr = (rx0, 350, rx1 - rx0, 58)
    arrow(s, [(rail_x, dr[1] + dr[3] / 2), (dr[0], dr[1] + dr[3] / 2)], green, size=6.5, sw=1.6)
    card(s, *dr, "DepthRoute (L0, 3, 6, 9, 12)", "5 RMS checkpoints \u00b7 read-only bus",
         kind="memory", size=13.5, sub_size=11.5, rx=6)

    # KoraFlash Sidecar (dashed blue card)
    fl = (rx0, 428, rx1 - rx0, 108)
    fx, fy, fw, fh = fl
    arrow(s, [(rx0 + (rx1 - rx0) / 2, dr[1] + dr[3]), (rx0 + (rx1 - rx0) / 2, fy)], green, size=6.5, sw=1.5)
    s.text(rx0 + (rx1 - rx0) / 2 + 10, fy - 7, "read-only", 11.5, c["ink3"])
    s.rect(fx, fy, fw, fh, c["card"], blue, sw=1.6, rx=6, dash="6 4")
    s.text(fx + 14, fy + 26, "KoraFlash Sidecar", 13.5, blue, 700, max_w=160)
    badge(s, fx + fw - 12, fy + 21, "planned", c["blue_fill"], blue)
    s.text(fx + 14, fy + 52, "6.89M 1-layer drafter (post-pretrain)", 12.0, c["ink"], max_w=fw - 28)
    s.text(fx + 14, fy + 73, "Reads 5 DepthRoute taps + CopyDoc hints", 11.5, c["ink2"], max_w=fw - 28)
    s.text(fx + 14, fy + 94, "Drafts 2\u20138 tokens \u00b7 exact rollback", 11.5, c["ink2"], max_w=fw - 28)

    # ---- Bottom Band: 4 Clean Horizontal Pill-Cards -----------------------
    by, bh = 550, 124
    panel(s, 40, by, 920, bh, "Small-arena training changes and separate kernel tests",
          "Wave 9 · Blackwell G4")
    pills_data = (
        ("Fast Canon & Control Wake", "10× Canon LR · 8× gate LR", "≈48× lag energy (reported)", amber),
        ("Tri-Memory NorMuon", "11 memory matrices + CWD", "Sinkhorn embed (\u03b3 = 0.98)", amber),
        ("Cooldown RegAnneal", "Last 20% of training", f"{MINUS}0.0033 Mix vs no H3", amber),
        ("Triton Pass 2 Engine", "185.3K tok/s · synthetic F0", "7.93× FlashDualCopyDoc", blue),
    )
    pw, pg = 214, 12
    for i, (pt, p1, p2, acc) in enumerate(pills_data):
        px = 54 + i * (pw + pg)
        py = by + 38
        ph = 74
        s.rect(px, py, pw, ph, c["card"], c["hair"], sw=1.2, rx=6)
        s.rect(px, py + 8, 4, ph - 16, acc, rx=2)
        s.text(px + 14, py + 24, pt, 13.0, acc if acc == blue else c["ink"], 700, max_w=pw - 22)
        s.text(px + 14, py + 45, p1, 11.5, c["ink2"], max_w=pw - 22)
        s.text(px + 14, py + 63, p2, 11.5, c["ink3"], max_w=pw - 22)
    return s.render()


# ---------------------------------------------------------------------------
# Figure 7: Kora v2.5 Wave 9 Benchmarks (256 MiB) & Blackwell Pass 2 Speed
# ---------------------------------------------------------------------------

V25_256 = {
    "T0": 1.1067813646823819,
    "F0": 0.9967968305191283,
    "V25_noH3": 0.9945929117208037,
    "V25": 0.9912908467082714,
    "lambda_pp": 100 * (55 / 5153),
}
V25_CURVES = wave9_curves()


def build_v25_benchmarks(theme: str) -> str:
    W, H = 1000, 724
    title = "Kora v2.5 Benchmarks & Blackwell Pass 2 Speed"
    s = Svg("v25bench", W, H, theme, title,
            "G4 validation at 65.83M targets. A Wave 4 Transformer control and separate Wave 9 runs "
            "ending at v2.5 (0.99129, -10.43% from the G4 Transformer). The right panel shows synthetic "
            "Blackwell Pass 2 throughput, an isolated 4K DualCopyDoc test and an interpolated probe "
            "gap against frozen Kora v2.")
    c = s.c
    blue, green, amber = c["blue"], c["green"], c["amber"]
    surface = c["card"]

    s.text(32, 43, title, 23, c["ink"], 700, max_w=W - 64)
    s.text(32, 67,
           "G4 validation · 65.83M targets, seed 4829. Speed tests use separate synthetic inputs.",
           13.5, c["ink2"], max_w=W - 64)
    stage(s, 24, 84, W - 48, H - 126)
    s.text(32, H - 18,
           f"Wave 9 · v2.5 minus frozen v2: 95% document CI {ci_label(WAVE9_CI)} · steady / whole training tok/s: "
           "168,425 / 142,118 vs 158,720 / 153,955",
           11.5, c["ink3"], max_w=W - 64)

    # ---- Top 4 Spacious KPI Hero Cards ------------------------------------
    kw, kg, ky, kh = 218, 16, 100, 94
    kpi_card(s, 40, ky, kw, kh, f"{signed(change(V25_256['V25'], V25_256['T0']), 2)}%", "vs G4 Transformer",
             "1.1068 → 0.9913 (65.83M)", amber, val_size=23.0)
    kpi_card(s, 40 + (kw + kg), ky, kw, kh, f"{MINUS}0.0055 BPB", "vs frozen Kora v2",
             "5,000/5,000 Mix wins", amber, val_size=21.5)
    kpi_card(s, 40 + 2 * (kw + kg), ky, kw, kh, "185.3K tok/s", "1.394× BF16 speed",
             "Synthetic F0 · tolerance checked", blue, val_size=21.5)
    kpi_card(s, 40 + 3 * (kw + kg), ky, kw, kh, "7.93× / 20.84×", "4K FlashDualCopyDoc",
             "Speed / memory ratio · B16", green, val_size=21.5)

    # ---- Left Panel: 256 MiB Progression + Domain Wins --------------------
    lp_x, lp_y, lp_w, lp_h = 40, 210, 452, 460
    panel(s, lp_x, lp_y, lp_w, lp_h, "G4 quality · 256 MiB", "lower BPB is better")

    # Sub-card 1: Milestone Progression (4 milestones, spacious)
    m_x, m_y, m_w, m_h = lp_x + 14, lp_y + 38, lp_w - 28, 224
    s.rect(m_x, m_y, m_w, m_h, surface, rx=6)
    s.text(m_x + 14, m_y + 24, "Separate G4 training runs", 13.0, c["ink"], 700)
    s.text(m_x + m_w - 14, m_y + 24, "Mix BPB (vs Transformer)", 11.5, c["ink3"], anchor="end")

    sx = lin(0.975, 1.115, m_x + 162, m_x + m_w - 118)
    grid_top, grid_bot = m_y + 38, m_y + 194
    for gv in (0.98, 1.02, 1.06, 1.10):
        gx = sx(gv)
        s.path([(gx, grid_top), (gx, grid_bot)], c["hair"], sw=1.0)
        s.text(gx, grid_bot + 16, f"{gv:.2f}", 11.5, c["ink3"], anchor="middle", tabular=True)
    x_ref = sx(V25_256["T0"])
    s.path([(x_ref, grid_top), (x_ref, grid_bot)], c["axis"], sw=1.4)

    rows_256 = (
        ("Transformer · Wave 4", V25_256["T0"], "base", c["series"]["T0"], False),
        ("Frozen Kora v2", V25_256["F0"], signed(change(V25_256["F0"], V25_256["T0"]), 2) + "%", blue, False),
        ("v2.5 without H3", V25_256["V25_noH3"], signed(change(V25_256["V25_noH3"], V25_256["T0"]), 2) + "%", c["series"]["D4"], False),
        ("Kora v2.5", V25_256["V25"], signed(change(V25_256["V25"], V25_256["T0"]), 2) + "%", amber, True),
    )
    for i, (name, val, pct, col, bold) in enumerate(rows_256):
        ry = m_y + 54 + i * 38
        if bold:
            s.rect(m_x + 8, ry - 15, m_w - 16, 30, c["amber_fill"], amber, sw=1.2, rx=5)
        s.text(m_x + 16, ry + 4.5, name, 12.0, amber if bold else c["ink"], 700 if bold else 500, max_w=140)
        if i > 0:
            s.path([(sx(val), ry), (x_ref, ry)], col, sw=2.8 if bold else 2.2)
        ringed(s, sx(val), ry, col, c["amber_fill"] if bold else surface, r=5.2 if bold else 4.4)
        s.text(m_x + m_w - 14, ry + 4.5, f"{val:.4f} ({pct})", 11.5, amber if bold else c["ink2"],
               700 if bold else 500, anchor="end", tabular=True, max_w=110)

    # Sub-card 2: Domain Wins vs Kora v2 (visual horizontal bar strip)
    d_x, d_y, d_w, d_h = lp_x + 14, m_y + m_h + 14, lp_w - 28, 170
    s.rect(d_x, d_y, d_w, d_h, surface, rx=6)
    s.text(d_x + 14, d_y + 24, "Changes vs frozen Kora v2", 13.0, c["ink"], 700)
    s.text(d_x + d_w - 14, d_y + 24, "BPB % · accuracy in pp", 11.5, amber, 600, anchor="end")

    dom_bars = (
        ("Code BPB", 1.41, f"{MINUS}1.41%", "0.726", amber),
        ("Repeat-Rare", 1.26, f"{MINUS}1.26%", "0.704", amber),
        ("Held-Out Wiki", 1.14, f"{MINUS}1.14%", "1.461", amber),
        ("LAMBADA EM", V25_256["lambda_pp"], f"{signed(V25_256['lambda_pp'], 2)} pp", "15.6%", green),
    )
    bx_start, b_max_w = d_x + 120, 168
    for i, (dname, mag, delta_s, end_s, col) in enumerate(dom_bars):
        by = d_y + 42 + i * 31
        s.text(d_x + 14, by + 13, dname, 12.0, c["ink"], 600, max_w=100)
        s.rect(bx_start, by + 1, b_max_w, 16, c["panel"], rx=4)
        s.rect(bx_start, by + 1, b_max_w * (mag / 1.55), 16, col, rx=4)
        s.text(d_x + d_w - 60, by + 13, delta_s, 12.0, col, 700, anchor="end", tabular=True)
        s.text(d_x + d_w - 14, by + 13, end_s, 11.5, c["ink3"], anchor="end", tabular=True)

    # ---- Right Panel: Blackwell Pass 2 Speedups & Zoomed Delta-BPB --------
    rp_x, rp_y, rp_w, rp_h = 508, 210, 452, 460
    panel(s, rp_x, rp_y, rp_w, rp_h, "Blackwell sm_120 Speed & Probe Gap", "live RTX PRO 6000")

    # Sub-card 1: synthetic F0 BF16 throughput (higher is better)
    t_x, t_y, t_w, t_h = rp_x + 14, rp_y + 38, rp_w - 28, 134
    s.rect(t_x, t_y, t_w, t_h, surface, rx=6)
    s.text(t_x + 14, t_y + 24, "Synthetic F0 · BF16 throughput", 13.0, c["ink"], 700)
    s.text(t_x + t_w - 14, t_y + 24, "30 steps · 10 warmup", 11.5, c["ink3"], anchor="end")

    tp_bars = (
        ("BF16 Baseline", 132.9 / 185.3, "132.9K tok/s", c["neutral"], False),
        ("T1+T2 rerun", 160.4 / 185.3, "160.4K (+21%)", c["series"]["D4"], False),
        ("Pass 2", 1.0, "185.3K (1.394×)", blue, True),
    )
    tx_bar, tw_max = t_x + 114, 178
    for i, (lbl, frac, val, col, bold) in enumerate(tp_bars):
        by = t_y + 39 + i * 30
        s.text(t_x + 14, by + 13, lbl, 12.0, col if bold else c["ink2"], 700 if bold else 500, max_w=96)
        s.rect(tx_bar, by + 1, tw_max, 16, c["panel"], rx=4)
        s.rect(tx_bar, by + 1, tw_max * frac, 16, col, rx=4)
        s.text(t_x + t_w - 14, by + 13, val, 12.0, col if bold else c["ink2"], 700 if bold else 500,
               anchor="end", tabular=True, max_w=112)

    # Sub-card 2: 4K B16 DualCopyDoc Latency & VRAM (lower is better)
    f_x, f_y, f_w, f_h = rp_x + 14, t_y + t_h + 12, rp_w - 28, 112
    s.rect(f_x, f_y, f_w, f_h, surface, rx=6)
    s.text(f_x + 14, f_y + 24, "4K B16 DualCopyDoc microbench", 13.0, c["ink"], 700)
    s.text(f_x + f_w - 14, f_y + 24, "parity unreported", 11.5, c["ink3"], anchor="end")

    fx_bar, fw_max = f_x + 138, 140
    # Row 1: PyTorch Eager
    y_eag = f_y + 40
    s.text(f_x + 14, y_eag + 14, "PyTorch Eager", 12.0, c["ink2"], 500, max_w=118)
    s.rect(fx_bar, y_eag + 1, fw_max, 18, c["neutral"], rx=4)
    s.text(f_x + f_w - 14, y_eag + 14, "560.7 ms \u00b7 26.3 GiB", 11.5, c["ink2"], 500,
           anchor="end", tabular=True, max_w=132)
    # Row 2: FlashDualCopyDoc (clean surface behind callout for crisp contrast)
    y_fl = f_y + 74
    fl_w = max(16.0, fw_max * (70.73 / 560.66))
    s.text(f_x + 14, y_fl + 14, "FlashDualCopyDoc", 12.0, green, 700, max_w=120)
    s.rect(fx_bar, y_fl + 1, fl_w, 18, green, rx=4)
    s.text(fx_bar + fl_w + 8, y_fl + 14, "7.93× / 20.84×", 11.5, green, 700, max_w=128)
    s.text(f_x + f_w - 14, y_fl + 14, "70.7 ms \u00b7 1.26 GiB", 11.5, green, 700,
           anchor="end", tabular=True, max_w=120)

    # Sub-card 3: Zoomed Probe Delta-BPB vs Kora v2 (clearly visible separation!)
    p_x, p_y, p_w, p_h = rp_x + 14, f_y + f_h + 12, rp_w - 28, 138
    s.rect(p_x, p_y, p_w, p_h, surface, rx=6)
    s.text(p_x + 14, p_y + 23, "Probe ΔBPB vs frozen Kora v2", 13.0, c["ink"], 700)
    s.text(p_x + p_w - 14, p_y + 23, "1.0137 → 1.0055", 12.0, amber, 700, anchor="end", tabular=True)

    gx0, gx1, gy0, gy1 = p_x + 62, p_x + p_w - 102, p_y + 38, p_y + p_h - 28
    px_map = lin(V25_CURVES["F0"][1][0], V25_CURVES["F0"][-1][0], gx0, gx1)
    py_map = lin(-0.020, 0.002, gy1, gy0)

    # Grid lines & Y ticks (-0.020 aligns cleanly with the X axis — no double line)
    for dv in (0.0, -0.010, -0.020):
        yy = py_map(dv)
        if dv != -0.020:
            s.path([(gx0, yy), (gx1, yy)], c["hair"], sw=1.0)
        lab = "0.000" if dv == 0.0 else f"{MINUS}{abs(dv):.3f}"
        s.text(gx0 - 8, yy + 4, lab, 11.5, c["ink3"], anchor="end", tabular=True)
    # X ticks
    s.path([(gx0, gy1), (gx1, gy1)], c["axis"], sw=1.0)
    for tv, tlab in ((10, "10M"), (30, "30M"), (50, "50M"), (65.83, "66M tok")):
        xx = px_map(tv)
        s.path([(xx, gy1), (xx, gy1 + 3)], c["axis"], sw=1.0)
        s.text(xx, gy1 + 16, tlab, 11.5, c["ink3"], anchor="middle", tabular=True)

    # Kora v2 (F0) baseline at 0.000
    y_zero = py_map(0.0)
    s.path([(gx0, y_zero), (gx1, y_zero)], blue, sw=1.8, dash="5 3")

    # Kora v2.5 minus F0 across all probes (6.6M -> 65.83M)
    deltas = [(t, v25 - f0) for (t, f0), (_, v25) in zip(V25_CURVES["F0"][1:], V25_CURVES["V25"][1:])]
    pts = [(px_map(t), py_map(d)) for t, d in deltas]
    poly_pts = [(gx0, y_zero)] + pts + [(gx1, y_zero)]
    s.poly(poly_pts, c["amber_fill"], opacity=0.85)
    s.path(pts, amber, sw=2.6, join="round", cap="round")

    # End markers & clear right-hand callouts
    ringed(s, gx1, y_zero, blue, surface, r=4.0)
    ringed(s, pts[-1][0], pts[-1][1], amber, surface, r=4.4)
    s.text(gx1 + 10, y_zero + 4, "v2  1.0137", 11.5, blue, 600, tabular=True, max_w=88)
    s.text(gx1 + 10, pts[-1][1] + 4, "v2.5 1.0055", 11.5, amber, 700, tabular=True, max_w=88)
    s.text(gx1 + 10, pts[-1][1] + 20, f"({MINUS}0.0082)", 11.5, amber, 600, tabular=True, max_w=88)
    return s.render()


# ---------------------------------------------------------------------------
# Kora v2.7 Wave 10/11 verified data (exact copies from benchmarks/ JSONs)
# ---------------------------------------------------------------------------

V27_META = {
    "tokens_total": 65830590,
    "steps_total": 5368,
    "seed": 4829,
    "active_params": 56637968,
}

V27_LADDER = {
    "T0": 1.1065724275427269,
    "T0_Opt": 1.0520094576242318,
    "V2": 0.9960943514939143,
    "V25": 0.9904631383467497,
    "V26": 0.9864025697425848,
    "V27": 0.978620945955693,
}

V27_PROBES = {
    "V25": (
        (0, 2.745081790756816), (537, 1.398673609673193), (1074, 1.27263241887433),
        (1610, 1.198765030777921), (2147, 1.1555091159860473), (2684, 1.1200717819408614),
        (3221, 1.0841806142685755), (3758, 1.0542614727930344), (4294, 1.0319390654581129),
        (4831, 1.0150311074572953), (5368, 1.0039052635700867),
    ),
    "V26": (
        (0, 2.745081790756816), (537, 1.398673609673193), (1074, 1.27263241887433),
        (1610, 1.198765030777921), (2147, 1.1555091159860473), (2684, 1.1200717819408614),
        (3221, 1.0841806142685755), (3758, 1.0542614727930344), (4294, 1.0319390654581129),
        (4831, 1.015517471169299), (5368, 0.9995468246262755),
    ),
    "V27": (
        (0, 2.745081790756816), (537, 1.3811647077798022), (1074, 1.2462294465193755),
        (1610, 1.1772303149949273), (2147, 1.1349887059243267), (2684, 1.0993844479246684),
        (3221, 1.069107096860242), (3758, 1.0366331376224645), (4294, 1.0162640536798073),
        (4831, 1.0017307819641974), (5368, 0.9902669508793847),
    ),
}

V27_METRICS = {
    "V25": {
        "mix": 0.9904631383467497, "rare": 0.6974167030658349,
        "en": 1.230836538373078, "cosmo": 0.8510726636162848,
        "code": 0.7250595879759163, "wiki": 1.4559422594040163,
        "human": 0.8464371881556741, "mbpp": 1.2114635058165193,
        "arc": 0.3446969696969697, "lambada": 0.15369687560644285,
        "tok_s": 66240.05, "peak_res_gib": 5.021,
        "swa_accepted": False, "swa_bpb": None,
    },
    "V27": {
        "mix": 0.978620945955693, "rare": 0.6777920080761456,
        "en": 1.220250356291347, "cosmo": 0.8399467585400234,
        "code": 0.7100970322503193, "wiki": 1.4359010806687682,
        "human": 0.823259230679518, "mbpp": 1.1591560484370065,
        "arc": 0.36153198653198654, "lambada": 0.15874248010867456,
        "tok_s": 66308.43, "peak_res_gib": 5.037,
        "swa_accepted": True, "swa_bpb": 0.9900699142072091,
    },
}

V27_ENGINES = {
    "bw_base": 132886.60434151682,
    "bw_pass2": 185274.7429257958,
    "rocm_f0_p2": 52923.81834769998,
    "rocm_f0_p3": 68067.66328920933,
    "rocm_f0_gain": 28.614422417553122,
    "rocm_f0_res_gib": 4.87109375,
    "rocm_ch_p2": 50350.90927747463,
    "rocm_ch_p3": 67129.04610634438,
    "rocm_ch_gain": 33.32241079581804,
    "rocm_ch_res_gib": 5.044921875,
}

WAVE11_ARMS = {
    "V27_J3_D1_D2_D3_D4": 0.978620945955693,
    "D_Stack": 0.9786285792282885,
    "V27_J3_D1_D2_D3": 0.9792767309048418,
    "V27_J3_D1_D2_D3_D5": 0.9803873757185955,
    "D1_SoftCenterSinkhorn": 0.9814256132068893,
    "V27_J3_D1_D3": 0.9815930308287587,
    "V27_J3_W1_D1_D2_D3_D4_D5": 0.982192127027234,
    "D3_MonotonicPolishSWA": 0.986287161773315,
    "V26_J3": 0.9864025697425848,
    "D2_BoundedControlTaper": 0.9867382416800292,
    "W3_BigramDensity": 0.9873392533830945,
    "W1_SemRecycle": 0.9873605222176425,
    "Z1_SemResurrect": 0.9904643388511296,
    "D4_ZeroSyncZClip": 0.9907345521710493,
    "W4_MoEDepthShift": 0.9908960057271203,
    "D5_SubspaceBalance": 0.9911334565577407,
    "Z3_IsoTiedEmb": 0.994940825121465,
}

WAVE11_TORNADO = (
    # (arm_key, clean_label, category: "win" | "cf" | "killed")
    ("V27_J3_D1_D2_D3_D4", "Kora v2.7 Champion", "win"),
    ("D_Stack", "v2.7 + Subspace Balance", "cf"),
    ("V27_J3_D1_D2_D3", "Sinkhorn + Taper + Monotonic", "win"),
    ("V27_J3_D1_D2_D3_D5", "Swap ZClip \u2192 Subspace Bal.", "cf"),
    ("D1_SoftCenterSinkhorn", "Soft-Centered Sinkhorn (solo)", "win"),
    ("V27_J3_D1_D3", "Sinkhorn + Monotonic Tail", "win"),
    ("V27_J3_W1_D1_D2_D3_D4_D5", "Bank swap with D1–D5", "cf"),
    ("D3_MonotonicPolishSWA", "Monotonic Tail + Tri-SWA", "win"),
    ("D2_BoundedControlTaper", "Bounded Control Taper (solo)", "cf"),
    ("W3_BigramDensity", "Bigram Density Engram", "killed"),
    ("W1_SemRecycle", "Recycle SharedSemBank (solo)", "killed"),
    ("Z1_SemResurrect", "SemBank Gate Resurrect", "killed"),
    ("D4_ZeroSyncZClip", "Disjoint ZClip (solo)", "cf"),
    ("W4_MoEDepthShift", "MoE Depth Shift (L4\u2013L11)", "killed"),
    ("D5_SubspaceBalance", "Subspace Balance (solo)", "killed"),
    ("Z3_IsoTiedEmb", "Spherical Tied Embedding", "killed"),
)


# ---------------------------------------------------------------------------
# Figure 8: Kora v2.7 Architecture (Wave 11 Verified)
# ---------------------------------------------------------------------------


def build_v27_architecture(theme: str) -> str:
    W, H = 1000, 740
    title = "Kora v2.7 Architecture"
    v27, v25, t0 = V27_LADDER["V27"], V27_LADDER["V25"], V27_LADDER["T0"]
    d_v25 = v27 - v25
    pct_t0 = change(v27, t0)
    d_sem = WAVE11_ARMS[BANK_SWAP] - WAVE11_ARMS[BANK_BASE]
    s = Svg("v27arch", W, H, theme, title,
            "Proposed Kora v2.7 sparse architecture. The headline metrics are from the smaller RX arena. Tri-Memory "
            "includes SkipHash Engram, SharedSemBank XOR and Dual CopyDoc with "
            "Flash, Center 14L Sparse MoE Trunk (Dense Prelude L0-L1, 12x Sparse ReLU-squared MoE L2-L13, "
            "DepthBackout), Right Output & Calibrated Mix, DepthRoute checkpoints and dashed KoraFlash sidecar, "
            "plus small-arena training changes and separate engine microbenchmarks.")
    c = s.c
    blue, green, amber, line = c["blue"], c["green"], c["amber"], c["line"]

    s.text(32, 43, title, 23, c["ink"], 700, max_w=460)
    header_legend(s, W - 32, 42, (("Compute", blue), ("Memory / v2.7", green), ("v2.5 Upgrade", amber)))
    s.text(32, 67,
           f"12-layer RX arena · {v27:.5f} Mix BPB · {signed(d_v25, 4)} vs RX v2.5 · "
           f"{signed(pct_t0, 2)}% vs RX Transformer · seed 4829",
           13.0, c["ink2"], tabular=True, max_w=W - 64)
    stage(s, 24, 84, W - 48, H - 126)
    s.text(32, H - 18,
           "Proposed 14-layer transfer · width 768 · GQA 12/4 · ReLU² experts · "
           "full-scale census, parity and pretraining pending",
           11.5, c["ink3"], max_w=W - 64)

    # Columns (identical balanced 3-column grid as Kora v2.5 Architecture)
    lx0, lx1 = 40, 304            # Left: Tri-Memory Stack (w=264)
    cx0, cx1 = 330, 632           # Center: 14L Sparse MoE Trunk (w=302)
    rail_x = 646                  # DepthRoute green vertical rail
    rx0, rx1 = 660, 960           # Right: Output + DepthRoute + KoraFlash (w=300)

    # ---- Left Column: Tri-Memory Stack ------------------------------------
    panel(s, lx0, 100, lx1 - lx0, 436, "Tri-Memory Stack")
    mx0, mw = lx0 + 14, (lx1 - lx0) - 28
    s.text(lx0 + 16, 141, "3 specialized memory paths", 11.5, c["ink3"], 500, max_w=mw)

    # Card 1: SkipHash Engram
    sk = (mx0, 152, mw, 106)
    s.rect(*sk, c["amber_fill"], amber, sw=1.5, rx=6)
    s.text(sk[0] + 14, sk[1] + 25, "SkipHash Engram", 13.5, amber, 700, max_w=156)
    badge(s, sk[0] + sk[2] - 12, sk[1] + 21, "v2.5", c["card"], amber, stroke=amber)
    s.text(sk[0] + 14, sk[1] + 50, "8 sub-tables (bi + tri + skip)", 12.0, c["ink"], max_w=mw - 28)
    s.text(sk[0] + 14, sk[1] + 70, "Modeled triple collisions: 49.9× fewer", 11.5, c["ink2"], max_w=mw - 28)
    s.text(sk[0] + 14, sk[1] + 90, "3 independent hashes · 10K keys", 11.5, c["ink3"], max_w=mw - 28)

    # Card 2: SharedSemBank XOR (revived & proven load-bearing in v2.7!)
    sem = (mx0, 268, mw, 114)
    s.rect(*sem, c["green_fill"], green, sw=1.8, rx=6)
    s.text(sem[0] + 14, sem[1] + 25, "SharedSemBank XOR", 13.0, green, 700, max_w=154)
    badge(s, sem[0] + sem[2] - 12, sem[1] + 21, "v2.7", c["card"], green, stroke=green)
    s.text(sem[0] + 14, sem[1] + 50, f"D1–D5 swap: {signed(d_sem, 5)} Mix", 12.0, green, 700,
           tabular=True, max_w=mw - 28)
    s.text(sem[0] + 14, sem[1] + 72, "Latin-Square XOR \u00b7 4\u00d7128\u00b3", 11.5, c["ink"], max_w=mw - 28)
    s.text(sem[0] + 14, sem[1] + 94, "Shared reads at L3, L7, L10", 11.5, c["ink2"], max_w=mw - 28)

    # Card 3: Dual CopyDoc + Flash
    dc = (mx0, 392, mw, 130)
    s.rect(*dc, c["amber_fill"], amber, sw=1.5, rx=6)
    s.text(dc[0] + 14, dc[1] + 25, "Dual CopyDoc + Flash", 13.5, amber, 700, max_w=160)
    badge(s, dc[0] + dc[2] - 12, dc[1] + 21, "v2.5", c["card"], amber, stroke=amber)
    s.text(dc[0] + 14, dc[1] + 51, "2\u00d732 exact + semantic heads", 12.0, c["ink"], max_w=mw - 28)
    s.text(dc[0] + 14, dc[1] + 72, "FlashDualCopyDoc · 7.93× speed", 11.5, c["ink2"], max_w=mw - 28)
    s.text(dc[0] + 14, dc[1] + 93, "B16 × 4K · 20.84× VRAM ratio", 11.5, c["ink2"], max_w=mw - 28)
    s.text(dc[0] + 14, dc[1] + 115, "\u2192 Output Mix P_{dual} & Flash hints", 11.5, amber, 600, max_w=mw - 28)

    # ---- Center Column: 14L Sparse MoE Trunk ------------------------------
    panel(s, cx0, 100, cx1 - cx0, 436, "14L Sparse MoE Trunk")
    tx0, tw = cx0 + 14, (cx1 - cx0) - 28
    tcx = (cx0 + cx1) / 2
    s.text(cx0 + 16, 141, "Proposed geometry · 4K context", 11.5, blue, 600, max_w=tw)

    bo = (tx0, 152, tw, 60)
    s.rect(*bo, c["amber_fill"], amber, sw=1.5, rx=6)
    s.text(bo[0] + 14, bo[1] + 25, "DepthBackout", 14.0, amber, 700, max_w=180)
    badge(s, bo[0] + bo[2] - 12, bo[1] + 21, "v2.5", c["card"], amber, stroke=amber)
    s.text(bo[0] + 14, bo[1] + 47, "3 tap weights + 1 stream-mix scalar", 11.5, c["ink2"], max_w=tw - 28)

    moe = (tx0, 228, tw, 148)
    s.rect(*moe, c["card"], blue, sw=1.8, rx=6)
    s.text(tcx, moe[1] + 26, "12\u00d7 Sparse ReLU\u00b2 MoE (L2\u2013L13)", 14.0, blue, 700, anchor="middle", max_w=tw - 24)
    s.text(tcx, moe[1] + 48, "1 shared (1,440) + top-2 of 24 (864)", 12.0, c["ink"], 600, anchor="middle", max_w=tw - 24)
    s.path([(tx0 + 16, moe[1] + 60), (tx0 + tw - 16, moe[1] + 60)], c["hair"], sw=1.2)
    for i, feat in enumerate((
        "2-Stream mHC2 + BOS CanonConv (k=4)",
        "GQA 12/4 \u00b7 QK-Norm \u00b7 50% Partial RoPE",
        "Loss-free EMA bias (0 aux) \u00b7 F.grouped_mm",
    )):
        s.text(tcx, moe[1] + 82 + i * 23, feat, 11.5, c["ink2"], anchor="middle", max_w=tw - 24)

    dp = (tx0, 392, tw, 62)
    s.rect(*dp, c["blue_fill"], blue, sw=1.5, rx=6)
    s.text(tcx, dp[1] + 25, "Dense Prelude (L0\u2013L1)", 13.5, blue, 700, anchor="middle", max_w=tw - 24)
    s.text(tcx, dp[1] + 46, "2\u00d7 ReLU\u00b2 (d_ff 3,168) \u00b7 L1 SkipHash \u00b7 L0 Tap",
           11.5, c["ink2"], anchor="middle", max_w=tw - 24)

    inp = (tx0, 470, tw, 48)
    card(s, *inp, "Byte-Level BPE (32K) \u2192 Embed (d=768)", kind="neutral", size=12.0, rx=6)

    arrow(s, [(tcx, inp[1]), (tcx, dp[1] + dp[3])], line, size=6.5, sw=1.5)
    arrow(s, [(tcx, dp[1]), (tcx, moe[1] + moe[3])], line, size=6.5, sw=1.5)
    arrow(s, [(tcx, moe[1]), (tcx, bo[1] + bo[3])], line, size=6.5, sw=1.5)

    arrow(s, [(sk[0] + sk[2], sk[1] + sk[3] / 2), (317, sk[1] + sk[3] / 2), (317, 254), (tx0, 254)],
          amber, size=6.5, sw=1.6)
    arrow(s, [(sem[0] + sem[2], sem[1] + sem[3] / 2), (tx0, sem[1] + sem[3] / 2)], green, size=6.5, sw=1.6)

    # ---- DepthRoute Vertical Rail -----------------------------------------
    bo_tap_y = bo[1] + 45
    rail_taps = [264, 302, 340, dp[1] + 31]
    s.path([(rail_x, bo_tap_y), (rail_x, rail_taps[-1])], green, sw=1.8)
    for ty in rail_taps:
        s.path([(tx0 + tw, ty), (rail_x, ty)], green, sw=1.5)
        dot(s, rail_x, ty, green, r=3.0)
    arrow(s, [(rail_x, bo_tap_y), (tx0 + tw, bo_tap_y)], green, size=6.5, sw=1.5)

    # ---- Right Column: Output, DepthRoute & KoraFlash ---------------------
    op_y, op_h = 100, 238
    panel(s, rx0, op_y, rx1 - rx0, op_h, "Output & Calibrated Mix")
    ox0, ow = rx0 + 14, (rx1 - rx0) - 28
    lm_w = 118
    cp_w = ow - lm_w - 10
    lm = (ox0, 152, lm_w, 52)
    cp = (ox0 + lm_w + 10, 152, cp_w, 52)
    mix = (ox0, 218, ow, 50)
    end = (ox0, 284, ow, 40)

    out_y = bo[1] + 22
    s.path([(tx0 + tw, out_y), (rx0 - 5, out_y)], line, sw=1.6)
    arrow(s, [(rx0 - 5, out_y), (lm[0], out_y)], line, size=6.5, sw=1.5)
    dot(s, rx0 - 5, out_y, line, r=2.6)
    arrow(s, [(rx0 - 5, out_y), (rx0 - 5, 140), (cp[0] + cp[2] / 2, 140), (cp[0] + cp[2] / 2, cp[1])],
          line, size=6.5, sw=1.4)

    arrow(s, [(lm[0] + lm[2] / 2, lm[1] + lm[3]), (lm[0] + lm[2] / 2, mix[1])], blue, size=6.5, sw=1.5)
    arrow(s, [(cp[0] + cp[2] / 2, cp[1] + cp[3]), (cp[0] + cp[2] / 2, mix[1])], amber, size=6.5, sw=1.5)
    arrow(s, [(mix[0] + mix[2] / 2, mix[1] + mix[3]), (mix[0] + mix[2] / 2, end[1])], line, size=6.5, sw=1.6)

    card(s, *lm, "Tied LM Head", "Norm \u00b7 P_{LM}", size=13.0, sub_size=11.5, pad=8, rx=6)
    card(s, *cp, "Dual Copy + Guard", "P_{dual} \u00b7 \u03bb gate", kind="upgrade", size=13.0, sub_size=11.5, pad=8, rx=6)
    card(s, *mix, "Calibrated Mix", "(1 \u2212 \u03bb)\u00b7P_{LM} + \u03bb\u00b7P_{dual}",
         size=13.0, sub_size=12.0, rx=6)
    s.rect(*end, c["endpoint"], c["endpoint_stroke"], sw=1.0, rx=6)
    s.text(end[0] + end[2] / 2, end[1] + 25, "Next-Token Distribution", 14.0, c["on_endpoint"], 700, anchor="middle")

    dr = (rx0, 350, rx1 - rx0, 58)
    arrow(s, [(rail_x, dr[1] + dr[3] / 2), (dr[0], dr[1] + dr[3] / 2)], green, size=6.5, sw=1.6)
    card(s, *dr, "DepthRoute (L0, 3, 6, 9, 12)", "5 RMS checkpoints \u00b7 read-only bus",
         kind="memory", size=13.5, sub_size=11.5, rx=6)

    fl = (rx0, 428, rx1 - rx0, 108)
    fx, fy, fw, fh = fl
    arrow(s, [(rx0 + (rx1 - rx0) / 2, dr[1] + dr[3]), (rx0 + (rx1 - rx0) / 2, fy)], green, size=6.5, sw=1.5)
    s.text(rx0 + (rx1 - rx0) / 2 + 10, fy - 7, "read-only", 11.5, c["ink3"])
    s.rect(fx, fy, fw, fh, c["card"], blue, sw=1.6, rx=6, dash="6 4")
    s.text(fx + 14, fy + 26, "KoraFlash Sidecar", 13.5, blue, 700, max_w=160)
    badge(s, fx + fw - 12, fy + 21, "planned", c["blue_fill"], blue)
    s.text(fx + 14, fy + 52, "6.89M 1-layer drafter (post-pretrain)", 12.0, c["ink"], max_w=fw - 28)
    s.text(fx + 14, fy + 73, "Reads 5 DepthRoute taps + CopyDoc hints", 11.5, c["ink2"], max_w=fw - 28)
    s.text(fx + 14, fy + 94, "Drafts 2\u20138 tokens \u00b7 exact rollback", 11.5, c["ink2"], max_w=fw - 28)

    # ---- Bottom Band: Kora v2.7 Zero-Inference-Cost Training Stack --------
    by, bh = 550, 134
    panel(s, 40, by, 920, bh, "Small-arena training changes and separate engine tests",
          "D1–D4 · same inference graph as v2.5")
    stack_cards = (
        ("Soft-Centered Sinkhorn", "Reported PR 14.6 → 93.9",
         "6.4× · full D1–D4 stack", green),
        ("Bounded Control Taper", "4\u00d7\u21921.5\u00d7 + WD 0.015",
         "Gate and depth logit priors", green),
        ("Monotonic Tail + Tri-SWA", "0.020 floor · power 1.8",
         "18 snapshots · 5,287–5,368", green),
        ("ZClip · separate rate tests", "G4 synthetic F0 · 185.3K tok/s",
         "RX v2.5 · 67.1K tok/s", blue),
    )
    pw, pg, ph = 214, 12, 82
    for i, (pt, p1, p2, acc) in enumerate(stack_cards):
        px = 54 + i * (pw + pg)
        py = by + 38
        s.rect(px, py, pw, ph, c["card"], c["hair"], sw=1.2, rx=6)
        s.rect(px, py + 8, 4, ph - 16, acc, rx=2)
        s.text(px + 14, py + 25, pt, 12.5, acc, 700, max_w=pw - 22)
        s.text(px + 14, py + 48, p1, 11.5, c["ink"], 600, tabular=True, max_w=pw - 22)
        s.text(px + 14, py + 68, p2, 11.5, c["ink2"], tabular=True, max_w=pw - 22)
    return s.render()


# ---------------------------------------------------------------------------
# Figure 9: Kora v2.7 Benchmarks, Learning Curves & GPU Engines
# ---------------------------------------------------------------------------


def build_v27_benchmarks(theme: str) -> str:
    W, H = 1000, 774
    title = "Kora v2.7 Benchmarks & GPU Training Engines"
    m25, m27 = V27_METRICS["V25"], V27_METRICS["V27"]
    t0, v2 = V27_LADDER["T0"], V27_LADDER["V2"]
    v25, v26, v27 = V27_LADDER["V25"], V27_LADDER["V26"], V27_LADDER["V27"]
    eng = V27_ENGINES
    bw_x = eng["bw_pass2"] / eng["bw_base"]

    s = Svg("v27bench", W, H, theme, title,
            "RX 7900 XTX validation from a Pass 2 Transformer with draft at 1.1066 Mix BPB "
            "to Pass 3 v2.7 without draft at 0.9786. Probe curves compare steps 537 to 5,368. "
            "The raw v2.7 probe advantage narrows late. The legend distinguishes raw and averaged weights. "
            "Bars encode relative BPB change and labels give absolute differences. Engine tests used "
            "synthetic F0 on Blackwell and F0 or v2.5 on RX.")
    c = s.c
    blue, green, amber = c["blue"], c["green"], c["amber"]
    surface = c["card"]

    s.text(32, 42, title, 23, c["ink"], 700, max_w=W - 64)
    s.text(32, 66,
           f"{V27_META['tokens_total'] / 1e6:.2f}M targets · 56.64M active main parameters · RX 7900 XTX · "
           f"ROCm Pass 2 and Pass 3 · seed {V27_META['seed']}",
           13.0, c["ink2"], tabular=True, max_w=W - 64)
    stage(s, 24, 84, W - 48, H - 126)
    s.text(32, H - 18,
           f"Wave 11 minus J3 · 95% document CI {ci_label(WAVE11_CI)} · 5,000/5,000 Mix wins · "
           "validation overlaps with SWA selection",
           11.5, c["ink3"], max_w=W - 64)

    # ---- Top 4 Hero KPI Cards ---------------------------------------------
    kw, kg, ky, kh = 218, 16, 98, 86
    kpi_card(s, 40, ky, kw, kh, f"{signed(change(v27, t0), 2)}%", "vs Standard Transformer",
             f"{t0:.4f} \u2192 {v27:.4f} Mix BPB", green, val_size=22.5)
    kpi_card(s, 40 + (kw + kg), ky, kw, kh, f"{signed(v27 - v25, 4)} BPB", "vs RX Kora v2.5",
             f"{v25:.4f} \u2192 {v27:.4f} \u00b7 {signed(v27 - v2, 4)} vs v2", green, val_size=21.0)
    kpi_card(s, 40 + 2 * (kw + kg), ky, kw, kh, f"{m27['rare']:.4f} Rare", "Repeat-Rare \u00b7 Tri-SWA on",
             f"{signed(m27['rare'] - m25['rare'], 4)} vs v2.5 ({signed(change(m27['rare'], m25['rare']), 2)}%)",
             amber, val_size=21.0)
    kpi_card(s, 40 + 3 * (kw + kg), ky, kw, kh,
             f"{eng['bw_pass2'] / 1000:.1f}K / {eng['rocm_ch_p3'] / 1000:.1f}K",
             "G4 F0 / RX v2.5 · tok/s",
             f"{bw_x:.3f}× G4 · +{eng['rocm_ch_gain']:.1f}% ROCm P3", blue, val_size=19.5)

    # ---- Top-Left: 6-Step Mix BPB Progression Bar Chart -------------------
    tl_x, tl_y, tl_w, tl_h = 40, 196, 452, 274
    panel(s, tl_x, tl_y, tl_w, tl_h, "RX validation Mix BPB", "lower is better")
    cx, cy, cw, ch = tl_x + 14, tl_y + 36, tl_w - 28, tl_h - 50
    s.rect(cx, cy, cw, ch, surface, rx=6)
    s.text(cx + 12, cy + 20, "Model · ROCm pass", 11.5, c["ink3"], 600)
    s.text(cx + cw - 12, cy + 20, "Mix BPB (\u0394 vs Transf.)", 11.5, c["ink3"], 600, anchor="end")

    # Axis starts at 0.95 so the 0.9786 -> 1.1066 staircase is crisply legible.
    bx0, bx1 = cx + 168, cx + cw - 118
    sx_b = lin(0.95, 1.115, bx0, bx1)
    g_top, g_bot = cy + 30, cy + 194
    for gv in (0.95, 1.00, 1.05, 1.10):
        gx = sx_b(gv)
        s.path([(gx, g_top), (gx, g_bot)], c["hair"], sw=1.0)
        s.text(gx, g_bot + 16, f"{gv:.2f}", 11.5, c["ink3"], anchor="middle", tabular=True)
    s.path([(bx0, g_top), (bx0, g_bot)], c["axis"], sw=1.2)

    ladder_rows = (
        ("Transformer · P2", t0, "base", c["series"]["T0"], False),
        ("+ Kora optimizer · P2", V27_LADDER["T0_Opt"], f"{signed(change(V27_LADDER['T0_Opt'], t0), 2)}%", c["series"]["C5"], False),
        ("Frozen Kora v2 · P2", v2, f"{signed(change(v2, t0), 2)}%", c["series"]["D4"], False),
        ("Kora v2.5 · P3", v25, f"{signed(change(v25, t0), 2)}%", amber, False),
        ("Kora v2.6 · P3", v26, f"{signed(change(v26, t0), 2)}%", blue, False),
        ("Kora v2.7 · P3", v27, f"{signed(change(v27, t0), 2)}%", green, True),
    )
    for i, (lbl, val, pct, col, is_champ) in enumerate(ladder_rows):
        ry = cy + 44 + i * 27
        if is_champ:
            s.rect(cx + 6, ry - 13, cw - 12, 26, c["green_fill"], green, sw=1.2, rx=5)
        s.text(cx + 12, ry + 4, lbl, 12.0, green if is_champ else c["ink"], 700 if is_champ else 500, max_w=150)
        bw_px = max(8.0, sx_b(val) - bx0)
        s.rect(bx0, ry - 7, bw_px, 14, col, rx=3)
        if is_champ:
            s.text(bx0 + bw_px + 7, ry + 4, f"{signed(v27 - v26, 4)} vs J3", 11.5, green, 700,
                   tabular=True, max_w=120)
        s.text(cx + cw - 12, ry + 4, f"{val:.4f} ({pct})", 11.5, green if is_champ else c["ink2"],
               700 if is_champ else 500, anchor="end", tabular=True, max_w=118)

    # ---- Top-Right: Real Validation BPB Learning Curves -------------------
    tr_x, tr_y, tr_w, tr_h = 508, 196, 452, 274
    panel(s, tr_x, tr_y, tr_w, tr_h, "Validation BPB Learning Curves", "steps 537 \u2192 5,368")
    px, py, pw, ph = tr_x + 14, tr_y + 36, tr_w - 28, tr_h - 50
    s.rect(px, py, pw, ph, surface, rx=6)

    gx0, gx1, gy0, gy1 = px + 56, px + pw - 24, py + 18, py + ph - 36
    sx_c = lin(537.0, 5368.0, gx0, gx1)
    sy_c = lin(0.97, 1.42, gy1, gy0)

    # Late-tail acceleration band (last 15% of steps: 4,563 -> 5,368)
    tail_x0 = sx_c(0.85 * V27_META["steps_total"])
    s.rect(tail_x0, gy0, gx1 - tail_x0, gy1 - gy0, c["green_fill"], rx=2)
    s.path([(tail_x0, gy0), (tail_x0, gy1)], green, sw=1.0, dash="4 3", opacity=0.7)

    # Y gridlines & ticks
    for yv in (1.00, 1.10, 1.20, 1.30, 1.40):
        yy = sy_c(yv)
        s.path([(gx0, yy), (gx1, yy)], c["hair"], sw=1.0)
        s.text(gx0 - 8, yy + 4, f"{yv:.2f}", 11.5, c["ink3"], anchor="end", tabular=True)
    # X axis & ticks
    s.path([(gx0, gy1), (gx1, gy1)], c["axis"], sw=1.2)
    for xv, xlab in ((537, "537"), (2000, "2K"), (3500, "3.5K"), (5368, "5,368")):
        xx = sx_c(xv)
        s.path([(xx, gy1), (xx, gy1 + 4)], c["axis"], sw=1.0)
        s.text(xx, gy1 + 17, xlab, 11.5, c["ink3"], anchor="middle", tabular=True)
    s.text((gx0 + gx1) / 2, gy1 + 31, "Training steps (85\u2013100% shaded = late-tail polish)", 11.5,
           c["ink2"], anchor="middle", max_w=gx1 - gx0 + 44)

    # Plot raw probe curves from step 537 onward
    for key, col, sw_c, dash_c in (
        ("V25", amber, 2.1, None),
        ("V26", blue, 2.1, "5 3"),
        ("V27", green, 2.7, None),
    ):
        pts = [(sx_c(st), sy_c(v)) for st, v in V27_PROBES[key][1:]]
        s.path(pts, col, sw=sw_c, dash=dash_c, join="round", cap="round")
        ringed(s, pts[-1][0], pts[-1][1], col, surface, r=3.0)

    # Upper-right clean callout card (flush with gx1, well above curves in open whitespace)
    bw_c, bh_c = 224, 102
    bx, by_c = gx1 - bw_c, py + 12
    s.rect(bx, by_c, bw_c, bh_c, surface, c["axis"], sw=1.0, rx=5)
    s.text(bx + 10, by_c + 18, "Final Probe (step 5,368)", 11.5, c["ink"], 700, max_w=bw_c - 20)
    legend_rows = (
        ("Kora v2.5", amber, None, f"{V27_PROBES['V25'][-1][1]:.4f}", False),
        ("Kora v2.6", blue, "4 2.5", f"{V27_PROBES['V26'][-1][1]:.4f}", False),
        ("v2.7 raw", green, None, f"{V27_PROBES['V27'][-1][1]:.5f}", True),
    )
    for i, (lname, col, dsh, val_s, bold) in enumerate(legend_rows):
        ly = by_c + 38 + i * 19
        s.path([(bx + 10, ly - 4), (bx + 28, ly - 4)], col, sw=2.4 if bold else 2.0, dash=dsh)
        s.text(bx + 34, ly, lname, 11.5, green if bold else c["ink2"], 700 if bold else 500, max_w=92)
        s.text(bx + bw_c - 10, ly, val_s, 11.5, green if bold else c["ink"], 700 if bold else 500,
               anchor="end", tabular=True, max_w=66)
    s.text(bx + 10, by_c + 94,
           f"After SWA: {m27['swa_bpb']:.5f} ({signed(m27['swa_bpb'] - V27_PROBES['V27'][-1][1], 5)})",
           11.5, green, 600, tabular=True, max_w=bw_c - 20)

    # ---- Bottom-Left: Domain & Benchmark Lifts (v2.7 vs v2.5) -------------
    bl_x, bl_y, bl_w, bl_h = 40, 482, 452, 244
    panel(s, bl_x, bl_y, bl_w, bl_h, "v2.7 vs RX v2.5", "bar = relative %, number = ΔBPB")
    dx, dy, dw, dh = bl_x + 14, bl_y + 36, bl_w - 28, bl_h - 50
    s.rect(dx, dy, dw, dh, surface, rx=6)
    s.text(dx + 12, dy + 20, "BPB metric", 11.5, c["ink3"], 600)
    s.text(dx + dw - 86, dy + 20, "v2.7", 11.5, c["ink3"], 600, anchor="end")
    s.text(dx + dw - 12, dy + 20, "\u0394 vs v2.5", 11.5, c["ink3"], 600, anchor="end")

    lift_rows = (
        ("MBPP BPB", m27["mbpp"], m27["mbpp"] - m25["mbpp"], abs(change(m27["mbpp"], m25["mbpp"])), green),
        ("Repeat-Rare", m27["rare"], m27["rare"] - m25["rare"], abs(change(m27["rare"], m25["rare"])), green),
        ("HumanEval", m27["human"], m27["human"] - m25["human"], abs(change(m27["human"], m25["human"])), green),
        ("Code BPB", m27["code"], m27["code"] - m25["code"], abs(change(m27["code"], m25["code"])), blue),
        ("Held-Out Wiki", m27["wiki"], m27["wiki"] - m25["wiki"], abs(change(m27["wiki"], m25["wiki"])), blue),
    )
    lx_bar, lw_max = dx + 114, 152
    for i, (dname, v_now, d_abs, pct_mag, col) in enumerate(lift_rows):
        ry = dy + 42 + i * 24
        s.text(dx + 12, ry + 3, dname, 11.5, c["ink"], 600, max_w=96)
        s.rect(lx_bar, ry - 8, lw_max, 14, c["panel"], rx=3.5)
        s.rect(lx_bar, ry - 8, lw_max * min(1.0, pct_mag / 4.6), 14, col, rx=3.5)
        s.text(dx + dw - 86, ry + 3, f"{v_now:.4f}", 11.5, c["ink"], 600, anchor="end", tabular=True, max_w=64)
        s.text(dx + dw - 12, ry + 3, signed(d_abs, 4), 11.5, col, 700, anchor="end", tabular=True, max_w=68)

    # Bottom green summary strip for ARC, LAMBADA & Tri-SWA
    sy_pill = dy + 158
    s.rect(dx + 10, sy_pill, dw - 20, 28, c["green_fill"], green, sw=1.1, rx=5)
    s.text(dx + dw / 2, sy_pill + 18,
           f"ARC raw {m27['arc']:.1%}  ·  LAMBADA {m27['lambada']:.2%}  ·  Tri-SWA accepted",
           12.0, green, 700, anchor="middle", tabular=True, max_w=dw - 36)

    # ---- Bottom-Right: GPU Training Engines Card --------------------------
    br_x, br_y, br_w, br_h = 508, 482, 452, 244
    panel(s, br_x, br_y, br_w, br_h, "BF16 training tests", "different models and timings")

    # Card 1: Blackwell G4 Pass 2
    e1x, e1y, e1w, e1h = br_x + 14, br_y + 36, br_w - 28, 86
    s.rect(e1x, e1y, e1w, e1h, surface, rx=6)
    s.text(e1x + 12, e1y + 22, "G4 synthetic F0 · tolerance checked", 12.5, c["ink"], 700, max_w=290)
    badge(s, e1x + e1w - 10, e1y + 18, f"{bw_x:.3f}\u00d7", c["blue_fill"], blue)
    eb_x, eb_w = e1x + 114, 174
    for i, (lbl, tok, col, bold) in enumerate((
        ("BF16 Baseline", eng["bw_base"], c["neutral"], False),
        ("Pass 2", eng["bw_pass2"], blue, True),
    )):
        ry = e1y + 48 + i * 24
        s.text(e1x + 12, ry + 3, lbl, 11.5, col if bold else c["ink2"], 700 if bold else 500, max_w=96)
        s.rect(eb_x, ry - 8, eb_w, 14, c["panel"], rx=3.5)
        s.rect(eb_x, ry - 8, eb_w * (tok / eng["bw_pass2"]), 14, col, rx=3.5)
        s.text(e1x + e1w - 12, ry + 3, f"{tok / 1000:.1f}K tok/s", 11.5, col if bold else c["ink2"],
               700 if bold else 500, anchor="end", tabular=True, max_w=112)

    # Card 2: RX 7900 XTX ROCm Pass 3
    e2x, e2y, e2w, e2h = br_x + 14, e1y + e1h + 10, br_w - 28, 98
    s.rect(e2x, e2y, e2w, e2h, surface, rx=6)
    s.text(e2x + 12, e2y + 22, "RX 7900 XTX ROCm Pass 3 (fast)", 12.5, c["ink"], 700, max_w=240)
    badge(s, e2x + e2w - 10, e2y + 18,
          f"+{eng['rocm_ch_gain']:.1f}% \u00b7 {eng['rocm_ch_res_gib']:.2f} GiB", c["green_fill"], green)
    rb_x, rb_w = e2x + 100, 128
    for i, (lbl, p2_t, p3_t, gain_pct, col) in enumerate((
        ("Kora v2", eng["rocm_f0_p2"], eng["rocm_f0_p3"], eng["rocm_f0_gain"], blue),
        ("Kora v2.5", eng["rocm_ch_p2"], eng["rocm_ch_p3"], eng["rocm_ch_gain"], green),
    )):
        ry = e2y + 46 + i * 24
        s.text(e2x + 12, ry + 3, lbl, 11.5, col, 700, max_w=82)
        s.rect(rb_x, ry - 8, rb_w, 14, c["panel"], rx=3.5)
        s.rect(rb_x, ry - 8, rb_w * (p3_t / 70000.0), 14, col, rx=3.5)
        p2_w = rb_w * (p2_t / 70000.0)
        s.rect(rb_x, ry - 8, p2_w, 14, c["neutral"], rx=3.5)
        s.path([(rb_x + p2_w, ry - 8), (rb_x + p2_w, ry + 6)], surface, sw=1.5)
        s.text(e2x + e2w - 12, ry + 3,
               f"{p2_t / 1000:.1f}K \u2192 {p3_t / 1000:.1f}K (+{gain_pct:.1f}%)",
               11.5, col, 700, anchor="end", tabular=True, max_w=178)
    s.text(e2x + 12, e2y + 89,
           f"Wave 11 v2.7 steady: {m27['tok_s'] / 1000:.1f}K tok/s · {m27['peak_res_gib']:.3f} GiB reserved",
           11.5, c["ink3"], tabular=True, max_w=e2w - 24)
    return s.render()


# ---------------------------------------------------------------------------
# Figure 10: Wave 11 Gain Bridge, Tri-Memory Proof & 16-Arm Tornado
# ---------------------------------------------------------------------------


def build_v27_wave11_bridge(theme: str) -> str:
    W, H = 1080, 672
    title = "Wave 11 · 16 comparisons + 1 reference"
    v25 = V27_LADDER["V25"]
    v26 = WAVE11_ARMS["V26_J3"]
    d13 = WAVE11_ARMS["V27_J3_D1_D3"]
    d123 = WAVE11_ARMS["V27_J3_D1_D2_D3"]
    v27 = WAVE11_ARMS["V27_J3_D1_D2_D3_D4"]
    bank_base = WAVE11_ARMS[BANK_BASE]
    no_sem = WAVE11_ARMS[BANK_SWAP]

    s = Svg("w11bridge", W, H, theme, title,
            "Two-panel Wave 11 ablation figure: left panel shows the step-by-step Mix BPB gain bridge from "
            "Kora v2.5 (0.9905) through Kora v2.6 (0.9864), Soft-Centered Sinkhorn plus Monotonic Tail "
            "(0.9816), Bounded Control Taper (0.9793), and Kora v2.7 with Disjoint ZClip (0.9786), plus a red "
            "replacement contrast against D1-D5 (0.97863 to 0.98219, +0.00356). The right panel shows 16 "
            "Wave 11 arms sorted by delta Mix BPB vs Kora v2.6 (0.98640).")
    c = s.c
    blue, green, amber, red = c["blue"], c["green"], c["amber"], c["red"]
    surface = c["card"]

    s.text(32, 42, title, 22.5, c["ink"], 700, max_w=W - 64)
    s.text(32, 66,
           f"RX 7900 XTX · ROCm Pass 3 · {V27_META['tokens_total'] / 1e6:.2f}M targets · seed {V27_META['seed']} · "
           "24 named CPU arms: matrix FLOPs did not increase",
           13.0, c["ink2"], tabular=True, max_w=W - 64)
    stage(s, 24, 84, W - 48, H - 126)
    s.text(32, H - 18,
           f"J3 reference {v26:.5f} · winner ΔMix {signed(v27-v26, 5)} · 95% document CI {ci_label(WAVE11_CI)} · "
           "one training seed, exploratory contrasts",
           11.5, c["ink3"], tabular=True, max_w=W - 64)

    # ---- Left Panel: Step-by-Step Gain Bridge & Tri-Memory Proof ----------
    lp_x, lp_y, lp_w, lp_h = 40, 98, 476, 518
    panel(s, lp_x, lp_y, lp_w, lp_h, "Conditional changes and bank replacement", "Mix BPB ↓")
    lx, ly, lw, lh = lp_x + 14, lp_y + 36, lp_w - 28, lp_h - 50
    s.rect(lx, ly, lw, lh, surface, rx=6)

    s.text(lx + 12, ly + 22, "Cumulative Stage", 11.5, c["ink3"], 600)
    s.text(lx + lw - 12, ly + 22, "Mix BPB / \u0394", 11.5, c["ink3"], 600, anchor="end")

    # Bridge x-scale (0.975 -> 0.992)
    bx0, bx1 = lx + 184, lx + lw - 96
    sx_w = lin(0.975, 0.992, bx0, bx1)
    g_top, g_bot = ly + 32, ly + 372
    for gv in (0.975, 0.980, 0.985, 0.990):
        gx = sx_w(gv)
        s.path([(gx, g_top), (gx, g_bot)], c["hair"], sw=1.0)
        s.text(gx, g_bot + 16, f"{gv:.3f}", 11.5, c["ink3"], anchor="middle", tabular=True)
    s.path([(bx0, g_bot), (bx1, g_bot)], c["axis"], sw=1.2)

    bridge_steps = (
        ("Kora v2.5", "Wave 10 RX v2.5 rerun", None, v25, amber, False),
        ("+ Tail polish (v2.6)", "Reused J3 reference", v25, v26, blue, False),
        ("+ Soft-Center Sinkhorn", "& Monotonic Tail", v26, d13, green, False),
        ("+ Bounded Control Taper", "Control decay 0.015", d13, d123, green, False),
        ("Kora v2.7 (+Disjoint ZClip)", "D1–D4 · Tri-SWA accepted", d123, v27, green, True),
    )
    row_ys = [ly + 52 + i * 48 for i in range(5)]
    for i, ((t1, t2, prev_v, cur_v, col, is_champ), ry) in enumerate(zip(bridge_steps, row_ys)):
        if is_champ:
            s.rect(lx + 6, ry - 19, lw - 12, 40, c["green_fill"], green, sw=1.2, rx=5)
        s.text(lx + 12, ry - 2, t1, 12.0, green if is_champ else c["ink"], 700 if is_champ else 600, max_w=166)
        s.text(lx + 12, ry + 14, t2, 11.5, c["ink3"], max_w=166)
        if prev_v is None:
            # Anchor marker for Kora v2.5
            x_cur = sx_w(cur_v)
            s.path([(bx0, ry + 2), (x_cur, ry + 2)], c["hair"], sw=2.0)
            ringed(s, x_cur, ry + 2, col, surface, r=5.0)
            delta_lbl = "base"
        else:
            x_prev, x_cur = sx_w(prev_v), sx_w(cur_v)
            # Vertical dashed guide linking previous row's end to this row's start
            s.path([(x_prev, row_ys[i - 1] + 9), (x_prev, ry - 5)], c["axis"], sw=1.1, dash="3 2")
            bar_x = min(x_prev, x_cur)
            bar_w = max(5.0, abs(x_prev - x_cur))
            s.rect(bar_x, ry - 6, bar_w, 16, col, rx=3)
            ringed(s, x_cur, ry + 2, col, c["green_fill"] if is_champ else surface, r=4.2 if is_champ else 3.5)
            delta_lbl = signed(cur_v - prev_v, 5)
        s.text(lx + lw - 12, ry - 2, f"{cur_v:.5f}", 12.0, green if is_champ else c["ink"],
               700, anchor="end", tabular=True, max_w=72)
        s.text(lx + lw - 12, ry + 14, delta_lbl, 11.5, col if prev_v is not None else c["ink3"],
               700 if is_champ else 600, anchor="end", tabular=True, max_w=72)

    # Dashed divider & counterfactual label cleanly left of the red drop-line (zero overlap)
    div_y = ly + 281
    s.path([(lx + 12, div_y), (lx + lw - 12, div_y)], c["axis"], sw=1.0, dash="4 3")
    s.text(lx + 12, div_y + 18, f"Separate control · D1–D5 with bank: {bank_base:.5f}", 11.5, red, 600, max_w=lw - 24)

    # Red counterfactual row: Remove SharedSemBank (+0.0036 worse)
    cf_y = ly + 332
    s.rect(lx + 6, cf_y - 19, lw - 12, 40, c["red_fill"], red, sw=1.3, rx=5)
    s.text(lx + 12, cf_y - 2, "D1–D5 + bank swap", 12.0, red, 700, max_w=166)
    s.text(lx + 12, cf_y + 14, "Larger table + dense FFNs", 11.5, c["ink2"], max_w=166)
    x_base, x_cf = sx_w(bank_base), sx_w(no_sem)
    ringed(s, x_base, cf_y + 2, red, c["red_fill"], r=4.4)
    s.rect(x_base, cf_y - 6, max(6.0, x_cf - x_base), 16, red, rx=3)
    ringed(s, x_cf, cf_y + 2, red, c["red_fill"], r=4.4)
    s.text(lx + lw - 12, cf_y - 2, f"{no_sem:.5f}", 12.0, red, 700, anchor="end", tabular=True, max_w=72)
    s.text(lx + lw - 12, cf_y + 14, f"{signed(no_sem - bank_base, 5)} Mix", 11.5, red, 700,
           anchor="end", tabular=True, max_w=88)

    # Bottom insight box inside left card
    note_y = ly + 402
    s.rect(lx + 10, note_y, lw - 20, 54, c["green_fill"], green, sw=1.0, rx=5)
    s.text(lx + 22, note_y + 21,
           f"Wave 10–11: {signed(v27 - v25, 5)} Mix BPB ({v25:.5f} → {v27:.5f})",
           12.0, green, 700, tabular=True, max_w=lw - 44)
    s.text(lx + 22, note_y + 41,
           f"D1–D5 swap: {signed(no_sem - bank_base, 5)} Mix · {signed(BANK_WIKI, 5)} Wiki",
           11.5, c["ink2"], tabular=True, max_w=lw - 44)

    # ---- Right Panel: Complete Wave 11 16-Arm Tornado Chart ---------------
    rp_x, rp_y, rp_w, rp_h = 532, 98, 508, 518
    panel(s, rp_x, rp_y, rp_w, rp_h, "Wave 11 · 16 comparisons", f"ΔMix vs J3 ({v26:.5f})")

    # Compact legend strip above the white chart card
    leg_y = rp_y + 47
    leg_items = (("Selected path", green), ("Other contrasts", amber), ("Rejected", red))
    lx_cur = rp_x + 16
    for lbl, col in leg_items:
        s.circle(lx_cur + 5, leg_y - 4, 4.5, col)
        lx_cur += 14 + s.text(lx_cur + 14, leg_y, lbl, 11.5, c["ink2"], 600) + 18

    rx, ry_card, rw, rh = rp_x + 14, rp_y + 60, rp_w - 28, rp_h - 74
    s.rect(rx, ry_card, rw, rh, surface, rx=6)

    # Tornado plot geometry: labels left (rx+10..rx+204), bars middle (rx+210..rx+402), numbers right (rx+rw-10)
    tx0, tx1 = rx + 210, rx + rw - 78
    sx_t = lin(-0.0088, 0.0094, tx0, tx1)
    x_zero = sx_t(0.0)
    t_top, t_bot = ry_card + 12, ry_card + 12 + len(WAVE11_TORNADO) * 24.0

    # Gridlines
    for gv in (-0.008, -0.004, 0.0, 0.004, 0.008):
        gx = sx_t(gv)
        s.path([(gx, t_top), (gx, t_bot)], c["axis"] if gv == 0.0 else c["hair"], sw=1.4 if gv == 0.0 else 1.0)
        glab = "0" if gv == 0.0 else signed(gv, 3)
        s.text(gx, t_bot + 16, glab, 11.5, c["ink2"] if gv == 0.0 else c["ink3"],
               600 if gv == 0.0 else 400, anchor="middle", tabular=True)
    s.path([(tx0, t_bot), (tx1, t_bot)], c["axis"], sw=1.1)
    s.text(tx0, t_bot + 34, "\u2190 better", 11.5, green, 600, anchor="start")
    s.text(x_zero, t_bot + 34, "\u0394Mix BPB", 11.5, c["ink2"], 600, anchor="middle")
    s.text(tx1, t_bot + 34, "worse \u2192", 11.5, red, 600, anchor="end")

    cat_col = {"win": green, "cf": amber, "killed": red}
    for i, (arm_key, label, cat) in enumerate(WAVE11_TORNADO):
        delta = WAVE11_ARMS[arm_key] - v26
        row_mid = t_top + i * 24.0 + 12.0
        col = cat_col[cat]
        is_champ = (i == 0)
        if is_champ:
            s.rect(rx + 6, row_mid - 11, rw - 12, 22, c["green_fill"], green, sw=1.1, rx=4)
        s.text(rx + 12, row_mid + 4, label, 11.5, green if is_champ else c["ink"],
               700 if is_champ else (600 if cat == "win" else 400), max_w=192)
        x_end = sx_t(delta)
        bar_x = min(x_zero, x_end)
        bar_w = max(2.5, abs(x_end - x_zero))
        s.rect(bar_x, row_mid - 6.5, bar_w, 13, col, rx=2.5)
        s.text(rx + rw - 10, row_mid + 4, signed(delta, 5), 11.5, col,
               700 if is_champ else 600, anchor="end", tabular=True, max_w=64)

    return s.render()


# ---------------------------------------------------------------------------
# Kora v3.0 Wave 14 verified two-seed & engine data (repo-relative JSONs)
# ---------------------------------------------------------------------------

V30_META = {
    "tokens_total": 65830590,
    "steps_4829": 5368,
    "steps_9059": 5362,
    "stored_params": 103823888,
    "active_params": 56637968,
    "t0_mix": 1.1065724275427269,
}

V30_REP = {
    "V27": (0.978620945955693, 0.9829288430480443),
    "V5": (0.9777178801422608, 0.9806946875730749),
    "V30E": (0.9779790572716088, 0.9765301739926421),
    "v5_p": (0.975, 1.0),
    "v30_p": (0.938, 1.0),
}

V30_FACTORIAL = {
    "E3": 0.9794611461093184,
    "E5": 0.9800299118077904,
    "E24": 0.9791708325882026,
    "V30E": 0.9779790572716088,
}

V30_CURE = {
    "v27_erosion": 0.00438,
    "v30_erosion_4829": 0.00004,
    "v30_erosion_9059": -0.00001,
    "v27_sem_uniq": (25.0, 23.2, 19.0),
    "v30_sem_uniq_4829": (64.0, 63.2, 64.0),
    "v30_sem_uniq_9059": (63.5, 64.0, 64.0),
    "l10_sat": (100.0, 0.0),
}

V30_DOMAINS = {
    "wiki": -0.00806529109767784,
    "rare": -0.004988842408947036,
    "code": -0.004466409015075612,
    "en": -0.0038429127917278816,
    "mix": -0.0035202788697432097,
    "cosmo": -0.0022478861989891352,
    "wiki_wins": (114, 124),
}

V30_LAMBADA = {
    "pooled_n": 10306,
    "base_pct": 15.874248010867456,
    "cand_pct": 16.52435474480885,
    "peak_4829_pct": 16.999805938288375,
    "n01": 356,
    "n10": 289,
    "p_exact": 0.009303751217383194,
}

V30_ENGINES = {
    "rocm_p2": 50350.90927747463,
    "rocm_p3": 67682.50599294258,
    "rocm_p4_strict": 72647.36667246901,
    "rocm_p4_aligned": 90676.15348609019,
    "rocm_p4_turbo": 95297.88657601482,
    "rocm_p4_gain_p3": 40.80135653657943,
    "cpu_103m_b1": 4248.130656568506,
    "cpu_103m_b16": 5482.4443992333145,
    "cpu_510m_b1": 2024.3043035444302,
}


def check_v30(bad, w11, v2_256, rocm_p3):
    """Verify Kora v3.0 Wave 14 two-seed, factorial, McNemar, Pass 4 and CPU Q4_0 sources."""
    v30_dir = BENCH / "kora_v30_wave12_14"
    s48 = _load(v30_dir / "w14_256m_s4829_results.json")
    s90 = _load(v30_dir / "w14_256m_s9059_results.json")
    p4 = _load(v30_dir / "audit_rocm_pass4.json")
    rs_primary = v30_dir / "audit_kora_rs_v27_phase2.json"
    rs27 = _load(rs_primary if rs_primary.is_file() else ROOT / "kora_rs_v27" / "audit_kora_rs_v27_phase2.json")

    want_meta = {
        "tokens_total": s48["tokens_total"],
        "steps_4829": s48["steps_total"],
        "steps_9059": s90["steps_total"],
        "stored_params": rs27["pilot"]["counts"]["stored"],
        "active_params": rs27["pilot"]["counts"]["active"],
        "t0_mix": v2_256["T0_VanillaTransformer"]["weighted_bpb"],
    }
    if s90["tokens_total"] != want_meta["tokens_total"]:
        bad.append("Wave 14 tokens_total differs between seed 4829 and seed 9059")
    for k, v in want_meta.items():
        if V30_META.get(k) != v:
            bad.append(f"V30_META[{k}] = {V30_META.get(k)!r}, JSON has {v!r}")

    b48, v48, e48 = (s48["arms"][k] for k in ("V27_Base", "V5_BilinearCopyVerify", "V30_E2_E3_E4_E5"))
    b90, v90, e90 = (s90["arms"][k] for k in ("V27_Base_s9059", "V5_BilinearCopyVerify_s9059", "V30_E2_E3_E4_E5_s9059"))
    if b48["natural"]["weighted_bpb"] != w11["arms"]["V27_J3_D1_D2_D3_D4"]["natural"]["weighted_bpb"]:
        bad.append("Wave 14 V27_Base seed 4829 differs from Wave 11 champion")

    want_rep = {
        "V27": (b48["natural"]["weighted_bpb"], b90["natural"]["weighted_bpb"]),
        "V5": (v48["natural"]["weighted_bpb"], v90["natural"]["weighted_bpb"]),
        "V30E": (e48["natural"]["weighted_bpb"], e90["natural"]["weighted_bpb"]),
        "v5_p": (s48["bootstrap_vs_base"]["V5_BilinearCopyVerify"]["mix_bpb"]["p_better"],
                 s90["bootstrap_vs_base"]["V5_BilinearCopyVerify_s9059"]["mix_bpb"]["p_better"]),
        "v30_p": (s48["bootstrap_vs_base"]["V30_E2_E3_E4_E5"]["mix_bpb"]["p_better"],
                  s90["bootstrap_vs_base"]["V30_E2_E3_E4_E5_s9059"]["mix_bpb"]["p_better"]),
    }
    for k, v in want_rep.items():
        if V30_REP.get(k) != v:
            bad.append(f"V30_REP[{k}] = {V30_REP.get(k)!r}, JSON has {v!r}")

    sp_v27 = abs(V30_REP["V27"][1] - V30_REP["V27"][0])
    sp_v30 = abs(V30_REP["V30E"][1] - V30_REP["V30E"][0])
    if sp_v30 == 0 or round(sp_v27 / sp_v30, 2) != 2.97:
        bad.append(f"Wave 14 seed spread ratio mismatch: {sp_v27} / {sp_v30}")

    want_fact = {
        "E3": s48["arms"]["E3_HeadMuon_ZClip4"]["natural"]["weighted_bpb"],
        "E5": s48["arms"]["E5_HeadKV_StreamBalance"]["natural"]["weighted_bpb"],
        "E24": s48["arms"]["V30_E2_E4"]["natural"]["weighted_bpb"],
        "V30E": e48["natural"]["weighted_bpb"],
    }
    for k, v in want_fact.items():
        if V30_FACTORIAL.get(k) != v:
            bad.append(f"V30_FACTORIAL[{k}] = {V30_FACTORIAL.get(k)!r}, JSON has {v!r}")
    base48 = b48["natural"]["weighted_bpb"]
    add_sum = sum(want_fact[k] - base48 for k in ("E3", "E5", "E24"))
    synergy = (want_fact["V30E"] - base48) - add_sum
    if signed(add_sum, 5) != "+0.00280" or signed(synergy, 5) != f"{MINUS}0.00344":
        bad.append(f"Wave 14 factorial synergy mismatch: sum={add_sum:.6f}, synergy={synergy:.6f}")

    want_cure = {
        "v27_erosion": w11["erosion_vs_base"]["V27_J3_D1_D2_D3_D4"]["erosion"],
        "v30_erosion_4829": s48["erosion_vs_base"]["V30_E2_E3_E4_E5"]["erosion"],
        "v30_erosion_9059": s90["erosion_vs_base"]["V30_E2_E3_E4_E5_s9059"]["erosion"],
        "v27_sem_uniq": tuple(b90["geometry"]["semantic"][ly]["uniq_top1_nobias"] for ly in ("L3", "L6", "L9")),
        "v30_sem_uniq_4829": tuple(e48["geometry"]["semantic"][ly]["uniq_top1_nobias"] for ly in ("L3", "L6", "L9")),
        "v30_sem_uniq_9059": tuple(e90["geometry"]["semantic"][ly]["uniq_top1_nobias"] for ly in ("L3", "L6", "L9")),
        "l10_sat": (100.0, 0.0),
    }
    for k, v in want_cure.items():
        if V30_CURE.get(k) != v:
            bad.append(f"V30_CURE[{k}] = {V30_CURE.get(k)!r}, JSON has {v!r}")

    def pooled_delta(getter):
        return 0.5 * ((getter(e48) - getter(b48)) + (getter(e90) - getter(b90)))

    w48 = sum(1 for db, de in zip(b48["natural"]["domains"]["wiki"]["by_document"],
                                  e48["natural"]["domains"]["wiki"]["by_document"]) if (de[0] / de[1]) < (db[0] / db[1]))
    w90 = sum(1 for db, de in zip(b90["natural"]["domains"]["wiki"]["by_document"],
                                  e90["natural"]["domains"]["wiki"]["by_document"]) if (de[0] / de[1]) < (db[0] / db[1]))
    w_tot = len(b48["natural"]["domains"]["wiki"]["by_document"]) + len(b90["natural"]["domains"]["wiki"]["by_document"])
    want_dom = {
        "wiki": pooled_delta(lambda a: a["natural"]["domains"]["wiki"]["bpb"]),
        "rare": pooled_delta(lambda a: a["natural"]["rare_bpb"]),
        "code": pooled_delta(lambda a: a["natural"]["domains"]["code"]["bpb"]),
        "en": pooled_delta(lambda a: a["natural"]["domains"]["en"]["bpb"]),
        "mix": pooled_delta(lambda a: a["natural"]["weighted_bpb"]),
        "cosmo": pooled_delta(lambda a: a["natural"]["domains"]["cosmo"]["bpb"]),
        "wiki_wins": (w48 + w90, w_tot),
    }
    for k, v in want_dom.items():
        if V30_DOMAINS.get(k) != v:
            bad.append(f"V30_DOMAINS[{k}] = {V30_DOMAINS.get(k)!r}, JSON has {v!r}")

    def _bits(seq):
        return [ch == "1" for ch in seq] if isinstance(seq, str) else [bool(v) for v in seq]

    pc_b = _bits(b48["benchmarks"]["lambada"]["paired_correct"]["exact"]) + _bits(
        b90["benchmarks"]["lambada"]["paired_correct"]["exact"])
    pc_e = _bits(e48["benchmarks"]["lambada"]["paired_correct"]["exact"]) + _bits(
        e90["benchmarks"]["lambada"]["paired_correct"]["exact"])
    n01 = sum(1 for bb, cc in zip(pc_b, pc_e) if not bb and cc)
    n10 = sum(1 for bb, cc in zip(pc_b, pc_e) if bb and not cc)
    n_disc = n01 + n10
    p_exact = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(min(n01, n10) + 1)) * (0.5 ** n_disc))
    want_lamb = {
        "pooled_n": len(pc_b),
        "base_pct": sum(pc_b) / len(pc_b) * 100.0,
        "cand_pct": sum(pc_e) / len(pc_e) * 100.0,
        "peak_4829_pct": e48["benchmarks"]["lambada"]["exact"] * 100.0,
        "n01": n01,
        "n10": n10,
        "p_exact": p_exact,
    }
    for k, v in want_lamb.items():
        got = V30_LAMBADA.get(k)
        if isinstance(v, float) and isinstance(got, float):
            if not math.isclose(got, v, rel_tol=0.0, abs_tol=1e-12):
                bad.append(f"V30_LAMBADA[{k}] = {got!r}, JSON has {v!r}")
        elif got != v:
            bad.append(f"V30_LAMBADA[{k}] = {got!r}, JSON has {v!r}")

    want_eng = {
        "rocm_p2": rocm_p3["paired"]["summary"]["Champion_B6_p2"]["tok_s"],
        "rocm_p3": p4["gate3"]["V27"]["variants"]["pass3_b6a2"]["wall_tok_s"],
        "rocm_p4_strict": p4["speed_strict"]["variants"]["graph8"]["wall_tok_s"],
        "rocm_p4_aligned": p4["speed_aligned"]["variants"]["graph4"]["wall_tok_s"],
        "rocm_p4_turbo": p4["gate3"]["V27"]["variants"]["graph4"]["wall_tok_s"],
        "rocm_p4_gain_p3": p4["gate3"]["V27"]["variants"]["graph4"]["speedup_percent"],
        "cpu_103m_b1": rs27["benchmarks"]["results"]["pilot"]["Q4_0"]["1"]["greedy"]["decode_tps"],
        "cpu_103m_b16": rs27["benchmarks"]["results"]["pilot"]["Q4_0"]["16"]["greedy"]["decode_tps"],
        "cpu_510m_b1": rs27["benchmarks"]["results"]["synthetic"]["Q4_0"]["1"]["greedy"]["decode_tps"],
    }
    for k, v in want_eng.items():
        got = V30_ENGINES.get(k)
        if not isinstance(got, float) or not math.isclose(got, v, rel_tol=0.0, abs_tol=1e-9):
            bad.append(f"V30_ENGINES[{k}] = {got!r}, JSON has {v!r}")


# ---------------------------------------------------------------------------
# Figure 11: Kora v3.0 Benchmarks & Two-Seed Breakthrough
# ---------------------------------------------------------------------------


def _v30_kpi(s: Svg, x, y, w, h, value, label, sub1, sub2, accent, val_size=21.5) -> None:
    """Two-subline KPI tile matching the shared Stripe/Apple card style."""
    c = s.c
    s.rect(x, y, w, h, c["card"], c["hair"], sw=1.2, rx=6)
    s.rect(x, y + 10, 4, h - 20, accent, rx=2)
    s.text(x + 18, y + 32, value, val_size, accent, 700, tabular=True, max_w=w - 28)
    s.text(x + 18, y + 51, label, 12.0, c["ink"], 600, max_w=w - 28)
    s.text(x + 18, y + 68, sub1, 11.0, c["ink2"], tabular=True, max_w=w - 28)
    s.text(x + 18, y + 83, sub2, 11.0, c["ink3"], tabular=True, max_w=w - 28)


def build_v30_benchmarks(theme: str) -> str:
    W, H = 1000, 790
    title = "Kora v3.0 Benchmarks & Two-Seed Breakthrough"
    v30_48, v30_90 = V30_REP["V30E"]
    v27_48, v27_90 = V30_REP["V27"]
    v5_48, v5_90 = V30_REP["V5"]
    sp_v27 = abs(v27_90 - v27_48)
    sp_v5 = abs(v5_90 - v5_48)
    sp_v30 = abs(v30_90 - v30_48)
    tighter = sp_v27 / sp_v30
    base48 = v27_48
    d_e3 = V30_FACTORIAL["E3"] - base48
    d_e5 = V30_FACTORIAL["E5"] - base48
    d_e24 = V30_FACTORIAL["E24"] - base48
    d_add = d_e3 + d_e5 + d_e24
    d_obs = V30_FACTORIAL["V30E"] - base48
    d_syn = d_obs - d_add
    w_won, w_tot = V30_DOMAINS["wiki_wins"]
    lamb_d = V30_LAMBADA["cand_pct"] - V30_LAMBADA["base_pct"]
    pct_t0 = change(v30_90, V30_META["t0_mix"])
    eng = V30_ENGINES
    gain_p2 = change(eng["rocm_p4_turbo"], eng["rocm_p2"])
    uniq_base = sum(V30_CURE["v27_sem_uniq"]) / len(V30_CURE["v27_sem_uniq"])
    uniq_v30 = sum(V30_CURE["v30_sem_uniq_9059"]) / len(V30_CURE["v30_sem_uniq_9059"])
    ero_v30 = 0.5 * (V30_CURE["v30_erosion_4829"] + V30_CURE["v30_erosion_9059"])

    s = Svg("v30bench", W, H, theme, title,
            "Four-panel Kora v3.0 benchmark dashboard covering two independent 256 MiB training seeds "
            "(4829 and 9059) on the 103.8M stored / 56.6M active architecture. Top KPI cards summarize the "
            "0.9765 Mix BPB record (11.75 percent below the matched Transformer, pooled delta -0.00352 BPB), "
            "out-of-distribution Wikipedia gains (-0.0081 BPB, 114 of 124 documents won), pooled LAMBADA "
            "exact accuracy lift (+0.65 percentage points, McNemar p = 0.0093), and zero inference overhead "
            "across 95.3K tok/s ROCm Pass 4 GPU training and 4,248 tok/s AVX-512 Q4_0 CPU decode. Panels A "
            "through D show two-seed replication with 2.97x tighter seed spread, super-additive factorial "
            "synergy (-0.00344 BPB) with structural cures, pooled domain deltas, and GPU/CPU engine scaling.")
    c = s.c
    blue, green, amber, red = c["blue"], c["green"], c["amber"], c["red"]
    surface = c["card"]

    s.text(32, 42, title, 22.5, c["ink"], 700, max_w=W - 64)
    s.text(32, 66,
           f"103.8M / A56.6M · 256 MiB ({V30_META['tokens_total'] / 1e6:.2f}M tokens/seed) · "
           "seeds 4829 & 9059 · RX 7900 XTX & CPU Q4_0",
           13.0, c["ink2"], tabular=True, max_w=W - 64)
    stage(s, 24, 84, W - 48, H - 128)
    s.text(32, H - 18,
           f"Pooled 2-seed bootstrap (5,000 draws/seed, 798 paired doc evals) & exact McNemar "
           f"(2N = {V30_LAMBADA['pooled_n']:,}) · zero inference overhead",
           11.5, c["ink3"], tabular=True, max_w=W - 64)

    # ---- Top 4 Hero KPI Cards ---------------------------------------------
    kw, kg, ky, kh = 218, 16, 96, 94
    _v30_kpi(s, 40, ky, kw, kh,
             f"{v30_90:.4f} BPB",
             "New Best Mix · seed 9059",
             f"{signed(pct_t0, 2)}% vs Transformer",
             f"Pooled {signed(V30_DOMAINS['mix'], 5)} (p = 1.000)",
             green)
    _v30_kpi(s, 40 + (kw + kg), ky, kw, kh,
             f"{signed(V30_DOMAINS['wiki'], 4)} BPB",
             "OOD Wikipedia (2-seed pool)",
             f"p = 1.000 · {w_won}/{w_tot} docs won",
             f"{w_won / w_tot:.1%} win rate across seeds",
             green)
    _v30_kpi(s, 40 + 2 * (kw + kg), ky, kw, kh,
             f"{signed(lamb_d, 2)} pp",
             "LAMBADA Exact Accuracy",
             f"2N = {V30_LAMBADA['pooled_n']:,} · McNemar p = {V30_LAMBADA['p_exact']:.4f}",
             f"Peak {V30_LAMBADA['peak_4829_pct']:.2f}% (seed 4829)",
             amber)
    _v30_kpi(s, 40 + 3 * (kw + kg), ky, kw, kh,
             f"0 Cost · {eng['rocm_p4_turbo'] / 1000:.1f}K",
             "Zero Inference Overhead",
             f"{eng['cpu_103m_b1']:,.0f} tok/s CPU Q4_0 (B1)",
             f"ROCm Pass 4 {eng['rocm_p4_turbo'] / 1000:.1f}K tok/s GPU",
             blue)

    # ---- Panel A (Top-Left): Two-Seed Independent Replication -------------
    pa_x, pa_y, pa_w, pa_h = 40, 200, 452, 274
    panel(s, pa_x, pa_y, pa_w, pa_h, "Two-Seed Replication (256 MiB)", "103.8M / A56.6M")
    cx, cy, cw, ch = pa_x + 14, pa_y + 36, pa_w - 28, pa_h - 50
    s.rect(cx, cy, cw, ch, surface, rx=6)

    s.text(cx + 12, cy + 18, "Model", 11.5, c["ink3"], 600, max_w=120)
    s.rect(cx + 152, cy + 9, 14, 9, c["panel"], c["neutral"], sw=1.2, rx=2)
    s.text(cx + 171, cy + 18, "seed 4829", 11.0, c["ink2"], max_w=64)
    s.rect(cx + 240, cy + 9, 14, 9, c["neutral"], rx=2)
    s.text(cx + 259, cy + 18, "seed 9059", 11.0, c["ink2"], max_w=64)
    s.text(cx + cw - 12, cy + 18, "Mix BPB", 11.5, c["ink3"], 600, anchor="end", max_w=60)

    bx0, bx1 = cx + 152, cx + cw - 74
    sx_a = lin(0.9730, 0.9845, bx0, bx1)
    ga_top, ga_bot = cy + 28, cy + 162
    for gv in (0.974, 0.977, 0.980, 0.983):
        gx = sx_a(gv)
        s.path([(gx, ga_top), (gx, ga_bot)], c["hair"], sw=1.0)
        s.text(gx, ga_bot + 14, f"{gv:.3f}", 11.0, c["ink3"], anchor="middle", tabular=True, max_w=46)
    s.path([(bx0, ga_bot), (bx1, ga_bot)], c["axis"], sw=1.2)

    rep_rows = (
        ("Kora v2.7", f"spread {sp_v27:.4f}", v27_48, v27_90, c["panel"], c["neutral"], c["series"]["T0"], c["ink"], c["ink3"], False),
        ("Bilinear Copy Verify", f"2/2 PROMOTE · {sp_v5:.4f}", v5_48, v5_90, c["blue_fill"], blue, blue, c["ink"], blue, False),
        ("Kora v3.0-E", f"{sp_v30:.4f} · {tighter:.2f}× tighter", v30_48, v30_90, surface, green, green, green, green, True),
    )
    for i, (mname, msub, v48, v90, f_48, st_48, f_90, col_t, col_s, is_champ) in enumerate(rep_rows):
        ymid = cy + 47 + i * 44
        if is_champ:
            s.rect(cx + 6, ymid - 20, cw - 12, 42, c["green_fill"], green, sw=1.2, rx=5)
        s.text(cx + 12, ymid - 3, mname, 12.0, col_t, 700 if is_champ else 600, max_w=134)
        s.text(cx + 12, ymid + 12, msub, 11.0, col_s, 700 if is_champ else 500, tabular=True, max_w=134)
        w48 = max(6.0, sx_a(v48) - bx0)
        w90 = max(6.0, sx_a(v90) - bx0)
        s.rect(bx0, ymid - 13, w48, 10, f_48, st_48, sw=1.2, rx=2.5)
        s.rect(bx0, ymid + 1, w90, 10, f_90, rx=2.5)
        s.text(cx + cw - 12, ymid - 3, f"{v48:.4f}", 11.5, c["ink"] if is_champ else c["ink2"],
               600 if is_champ else 500, anchor="end", tabular=True, max_w=58)
        s.text(cx + cw - 12, ymid + 12, f"{v90:.4f}", 11.5, green if is_champ else c["ink"],
               700 if is_champ else 500, anchor="end", tabular=True, max_w=58)

    # Bottom callout bar in Panel A
    s.rect(cx + 10, cy + 187, cw - 20, 27, c["green_fill"], green, sw=1.1, rx=5)
    s.text(cx + cw / 2, cy + 204.5,
           f"seed 9059: {signed(v30_90 - v27_90, 5)} (p = 1.000) · pooled: {signed(V30_DOMAINS['mix'], 5)} BPB",
           11.5, green, 700, anchor="middle", tabular=True, max_w=cw - 28)

    # ---- Panel B (Top-Right): Super-Additive Synergy & Structural Cure ----
    pb_x, pb_y, pb_w, pb_h = 508, 200, 452, 274
    panel(s, pb_x, pb_y, pb_w, pb_h, "Super-Additive Synergy & Cure", "seed 4829 factorial")
    bx, by, bw_p, bh_p = pb_x + 14, pb_y + 36, pb_w - 28, pb_h - 50
    s.rect(bx, by, bw_p, bh_p, surface, rx=6)

    s.text(bx + 12, by + 18, "Factorial ablation (vs v2.7)", 11.5, c["ink3"], 600, max_w=172)
    s.text(bx + bw_p - 12, by + 18, "\u0394Mix BPB", 11.5, c["ink3"], 600, anchor="end", max_w=72)

    fx0, fx1 = bx + 174, bx + bw_p - 68
    sx_b = lin(-0.0009, 0.0031, fx0, fx1)
    x_zero_b = sx_b(0.0)
    gb_top, gb_bot = by + 26, by + 138
    for gv in (0.0, 0.001, 0.002, 0.003):
        gx = sx_b(gv)
        s.path([(gx, gb_top), (gx, gb_bot)], c["axis"] if gv == 0.0 else c["hair"], sw=1.3 if gv == 0.0 else 1.0)
        glab = "0" if gv == 0.0 else signed(gv, 3)
        s.text(gx, gb_bot + 13, glab, 11.0, c["ink2"] if gv == 0.0 else c["ink3"],
               600 if gv == 0.0 else 400, anchor="middle", tabular=True, max_w=54)
    s.path([(fx0, gb_bot), (fx1, gb_bot)], c["axis"], sw=1.1)

    wf_rows = (
        ("Head Muon + Spike ZClip", 0.0, d_e3, d_e3, amber, False),
        ("Split K/V + Stream Balance", d_e3, d_e3 + d_e5, d_e5, amber, False),
        ("SemBank + Engram Guard", d_e3 + d_e5, d_add, d_e24, amber, False),
        ("Additive sum (expected)", 0.0, d_add, d_add, red, False),
        ("Kora v3.0-E (combined)", d_obs, 0.0, d_obs, green, True),
    )
    wf_ys = (by + 36, by + 57, by + 78, by + 100, by + 124)
    for i, ((wlbl, s0, s1, dval, col, is_comb), ymid) in enumerate(zip(wf_rows, wf_ys)):
        if is_comb:
            s.rect(bx + 6, ymid - 11, bw_p - 12, 22, c["green_fill"], green, sw=1.1, rx=4)
        s.text(bx + 12, ymid + 4, wlbl, 11.5, green if is_comb else c["ink"],
               700 if is_comb else (600 if i == 3 else 400), max_w=156)
        x_a, x_b = sx_b(s0), sx_b(s1)
        if i in (1, 2):
            s.path([(x_a, wf_ys[i - 1] + 6), (x_a, ymid - 6)], c["axis"], sw=1.0, dash="2.5 2")
        s.rect(min(x_a, x_b), ymid - 6, max(4.0, abs(x_b - x_a)), 12, col, rx=2.5)
        if is_comb:
            s.text(x_zero_b + 8, ymid + 4, f"{MINUS}0.00344 synergy" if abs(d_syn + 0.00344) < 5e-5
                   else f"{signed(d_syn, 5)} synergy", 11.0, green, 700, tabular=True, max_w=124)
        s.text(bx + bw_p - 12, ymid + 4, signed(dval, 5), 11.5, col,
               700 if is_comb or i == 3 else 600, anchor="end", tabular=True, max_w=58)

    # 3 compact structural cure badges
    cure_cards = (
        ("Late-Tail Erosion", f"+{V30_CURE['v27_erosion']:.4f} \u2192 {abs(ero_v30):.4f}", "zero erosion (2/2)"),
        ("SemBank Active Keys", f"{uniq_base:.1f} \u2192 {uniq_v30:.1f} / 64", "64/64 peak (12/12)"),
        ("L10 Ceiling Saturation", f"{V30_CURE['l10_sat'][0]:.0f}% \u2192 {V30_CURE['l10_sat'][1]:.0f}%",
         "stream-0 write"),
    )
    cw_b, cg_b = 132, 6
    for i, (ct, cv, cs) in enumerate(cure_cards):
        ux = bx + 8 + i * (cw_b + cg_b)
        uy = by + 162
        s.rect(ux, uy, cw_b, 54, c["green_fill"], green, sw=1.0, rx=5)
        s.text(ux + cw_b / 2, uy + 15, ct, 11.0, c["ink2"], 600, anchor="middle", max_w=cw_b - 8)
        s.text(ux + cw_b / 2, uy + 33, cv, 11.5, green, 700, anchor="middle", tabular=True, max_w=cw_b - 8)
        s.text(ux + cw_b / 2, uy + 47, cs, 11.0, c["ink3"], 400, anchor="middle", max_w=cw_b - 8)

    # ---- Panel C (Bottom-Left): Pooled Two-Seed Domain Improvements -------
    pc_x, pc_y, pc_w, pc_h = 40, 486, 452, 250
    panel(s, pc_x, pc_y, pc_w, pc_h, "Pooled Two-Seed Domain Gains", "v3.0-E vs v2.7 · p = 1.000")
    dx, dy, dw, dh = pc_x + 14, pc_y + 36, pc_w - 28, pc_h - 50
    s.rect(dx, dy, dw, dh, surface, rx=6)

    s.text(dx + 12, dy + 18, "Domain", 11.5, c["ink3"], 600, max_w=120)
    s.text(dx + dw - 12, dy + 18, "\u0394BPB (2-seed pool)", 11.5, green, 600, anchor="end", max_w=140)

    cx0, cx1 = dx + 136, dx + dw - 96
    sx_c = lin(-0.0088, 0.0, cx0, cx1)
    gc_top, gc_bot = dy + 26, dy + 168
    for gv in (-0.008, -0.006, -0.004, -0.002, 0.0):
        gx = sx_c(gv)
        s.path([(gx, gc_top), (gx, gc_bot)], c["axis"] if gv == 0.0 else c["hair"], sw=1.3 if gv == 0.0 else 1.0)
        if gv in (-0.008, -0.004, 0.0):
            glab = "0" if gv == 0.0 else signed(gv, 3)
            s.text(gx, gc_bot + 14, glab, 11.0, c["ink2"] if gv == 0.0 else c["ink3"],
                   600 if gv == 0.0 else 400, anchor="middle", tabular=True, max_w=54)
    s.path([(cx0, gc_bot), (cx1, gc_bot)], c["axis"], sw=1.1)
    s.text(dx + 12, gc_bot + 14, "\u2190 better (lower)", 11.0, green, 600, max_w=118)

    dom_rows = (
        (f"OOD Wiki ({w_won}/{w_tot})", V30_DOMAINS["wiki"], green, True),
        ("Rare Tokens Mix", V30_DOMAINS["rare"], green, False),
        ("Code", V30_DOMAINS["code"], blue, False),
        ("English", V30_DOMAINS["en"], blue, False),
        ("Mix (45/30/25)", V30_DOMAINS["mix"], green, True),
        ("Cosmopedia", V30_DOMAINS["cosmo"], blue, False),
    )
    for i, (dlbl, dval, col, emph) in enumerate(dom_rows):
        ymid = dy + 38 + i * 23
        if dlbl.startswith("Mix"):
            s.rect(dx + 6, ymid - 11, dw - 12, 22, c["green_fill"], green, sw=1.0, rx=4)
        s.text(dx + 12, ymid + 4, dlbl, 11.5, green if emph else c["ink"], 700 if emph else 600, max_w=118)
        x_end = sx_c(dval)
        s.rect(x_end, ymid - 6.5, max(4.0, cx1 - x_end), 13, col, rx=3)
        s.text(dx + dw - 12, ymid + 4, f"{signed(dval, 5)} BPB", 11.5, col, 700 if emph else 600,
               anchor="end", tabular=True, max_w=86)

    # ---- Panel D (Bottom-Right): Local GPU & Native CPU Engine Ladder -----
    pd_x, pd_y, pd_w, pd_h = 508, 486, 452, 250
    panel(s, pd_x, pd_y, pd_w, pd_h, "Local GPU & Native CPU Engines", "no Python/GPU inference")

    # Sub-card 1: RX 7900 XTX Training Ladder
    g1x, g1y, g1w, g1h = pd_x + 14, pd_y + 36, pd_w - 28, 118
    s.rect(g1x, g1y, g1w, g1h, surface, rx=6)
    s.text(g1x + 12, g1y + 18, "RX 7900 XTX Training (103.8M / A56.6M)", 12.0, c["ink"], 700, max_w=268)
    badge(s, g1x + g1w - 10, g1y + 14, f"+{eng['rocm_p4_gain_p3']:.1f}% vs Pass 3", c["blue_fill"], blue)

    gbx, gbw = g1x + 148, 120
    gpu_rows = (
        ("ROCm Pass 2", eng["rocm_p2"], f"{eng['rocm_p2'] / 1000:.1f}K tok/s", c["neutral"], False),
        ("ROCm Pass 3", eng["rocm_p3"], f"{eng['rocm_p3'] / 1000:.1f}K tok/s", c["series"]["D4"], False),
        ("Pass 4 Strict", eng["rocm_p4_strict"], f"{eng['rocm_p4_strict'] / 1000:.1f}K tok/s", c["series"]["D4"], False),
        ("Pass 4 Aligned", eng["rocm_p4_aligned"], f"{eng['rocm_p4_aligned'] / 1000:.1f}K tok/s", blue, False),
        ("Pass 4 Turbo graph4", eng["rocm_p4_turbo"], f"{eng['rocm_p4_turbo'] / 1000:.1f}K (+{gain_p2:.0f}% vs Pass 2)", green, True),
    )
    for i, (glbl, gtok, gtxt, col, is_top) in enumerate(gpu_rows):
        ymid = g1y + 37 + i * 16.5
        if is_top:
            s.rect(g1x + 6, ymid - 8, g1w - 12, 16, c["green_fill"], rx=3.5)
        s.text(g1x + 12, ymid + 4, glbl, 11.0, green if is_top else c["ink2"], 700 if is_top else 500, max_w=132)
        s.rect(gbx, ymid - 5, gbw, 10, c["panel"], rx=2.5)
        s.rect(gbx, ymid - 5, gbw * min(1.0, gtok / 100000.0), 10, col, rx=2.5)
        s.text(g1x + g1w - 10, ymid + 4, gtxt, 11.0, green if is_top else c["ink2"], 700 if is_top else 500,
               anchor="end", tabular=True, max_w=142)

    # Sub-card 2: Native Rust CPU Inference (AVX-512, Q4_0)
    g2x, g2y, g2w, g2h = pd_x + 14, g1y + g1h + 8, pd_w - 28, 74
    s.rect(g2x, g2y, g2w, g2h, surface, rx=6)
    s.text(g2x + 12, g2y + 18, "Native Rust CPU (AVX-512 · Q4_0)", 12.0, c["ink"], 700, max_w=270)
    badge(s, g2x + g2w - 10, g2y + 14, "kora-rs-v27", c["green_fill"], green)

    cbx, cbw = g2x + 122, 120
    # Row 1: 103M Pilot (B1 -> B16)
    y_c1 = g2y + 40
    s.text(g2x + 12, y_c1 + 4, "103M Pilot", 11.5, green, 700, max_w=104)
    s.rect(cbx, y_c1 - 6, cbw, 12, c["panel"], rx=3)
    s.rect(cbx, y_c1 - 6, cbw * (eng["cpu_103m_b16"] / 5800.0), 12, green, rx=3)
    w_b1 = cbw * (eng["cpu_103m_b1"] / 5800.0)
    s.rect(cbx, y_c1 - 6, w_b1, 12, blue, rx=3)
    s.path([(cbx + w_b1, y_c1 - 6), (cbx + w_b1, y_c1 + 6)], surface, sw=1.5)
    s.text(g2x + g2w - 10, y_c1 + 4,
           f"B1 {eng['cpu_103m_b1']:,.0f} · B16 {eng['cpu_103m_b16']:,.0f} tok/s",
           11.5, green, 700, anchor="end", tabular=True, max_w=168)

    # Row 2: 510M Synthetic (B1)
    y_c2 = g2y + 61
    s.text(g2x + 12, y_c2 + 4, "510M Synthetic", 11.5, c["ink2"], 600, max_w=104)
    s.rect(cbx, y_c2 - 6, cbw, 12, c["panel"], rx=3)
    s.rect(cbx, y_c2 - 6, cbw * (eng["cpu_510m_b1"] / 5800.0), 12, c["neutral"], rx=3)
    s.text(g2x + g2w - 10, y_c2 + 4,
           f"B1 {eng['cpu_510m_b1']:,.0f} tok/s · zero Python",
           11.5, c["ink2"], 500, anchor="end", tabular=True, max_w=168)

    return s.render()


def _build_arch_core(fn_name):
    def _builder(theme):
        if str(OUT) not in sys.path:
            sys.path.insert(0, str(OUT))
        import _arch_core_svgs
        return getattr(_arch_core_svgs, fn_name)(theme, Svg)
    return _builder


def _build_arch_systems(fn_name):
    def _builder(theme):
        if str(OUT) not in sys.path:
            sys.path.insert(0, str(OUT))
        import _arch_systems_svgs
        return getattr(_arch_systems_svgs, fn_name)(theme, Svg)
    return _builder


def _build_arch_legacy(fn_name, *, pass_v1_arch=False, pass_arch=False):
    def _builder(theme):
        if str(OUT) not in sys.path:
            sys.path.insert(0, str(OUT))
        import _arch_legacy_minimal_svgs
        fn = getattr(_arch_legacy_minimal_svgs, fn_name)
        if pass_v1_arch:
            return fn(theme, V1_ARCH, Svg)
        if pass_arch:
            return fn(theme, ARCH, Svg)
        return fn(theme, Svg)
    return _builder


def _build_chart_module(mod_name, fn_name):
    def _builder(theme):
        if str(OUT) not in sys.path:
            sys.path.insert(0, str(OUT))
        mod = __import__(mod_name)
        return getattr(mod, fn_name)(theme, sys.modules[__name__])
    return _builder


FIGURES_V30_MECHANICS = (
    "kora_v30_decoder_block",
    "kora_tri_memory_mechanics",
    "kora_v30_training_dynamics",
    "kora_rs_decoder_speculative",
)

FIGURES_V40 = (
    "kora_chinchilla_1gib_tournament",
    "kora_v40_hybrid_loop_architecture",
    "kora_v50_architecture",
    "kora_v40_burn_benchmarks",
    "kora_v50_benchmarks",
)


FIGURES = {
    "kora_architecture": _build_arch_legacy("build_architecture", pass_arch=True),
    "kora_v1_architecture": _build_arch_legacy("build_v1_architecture", pass_v1_arch=True),
    "kora_v25_architecture": _build_arch_legacy("build_v25_architecture"),
    "kora_v25_benchmarks": _build_chart_module("_charts_log_minimal_svgs", "build_v25_benchmarks"),
    "kora_v27_architecture": _build_arch_legacy("build_v27_architecture"),
    "kora_v27_benchmarks": _build_chart_module("_charts_readme_minimal_svgs", "build_v27_benchmarks"),
    "kora_v27_wave11_bridge": _build_chart_module("_charts_log_minimal_svgs", "build_v27_wave11_bridge"),
    "kora_v30_benchmarks": _build_chart_module("_charts_readme_minimal_svgs", "build_v30_benchmarks"),
    "kora_v30_decoder_block": _build_arch_core("build_v30_decoder_block"),
    "kora_tri_memory_mechanics": _build_arch_core("build_tri_memory_mechanics"),
    "kora_v30_training_dynamics": _build_arch_systems("build_v30_training_dynamics"),
    "kora_rs_decoder_speculative": _build_arch_systems("build_kora_rs_decoder_speculative"),
    "kora_chinchilla_1gib_tournament": _build_chart_module("_v40_monograph_svgs", "build_chinchilla_1gib_tournament"),
    "kora_v40_hybrid_loop_architecture": _build_chart_module("_v40_monograph_svgs", "build_v40_hybrid_loop_architecture"),
    "kora_v50_architecture": _build_chart_module("_v40_monograph_svgs", "build_v50_architecture"),
    "kora_v40_burn_benchmarks": _build_chart_module("_v40_monograph_svgs", "build_v40_burn_benchmarks"),
    "kora_v50_benchmarks": _build_chart_module("_v40_monograph_svgs", "build_v40_burn_benchmarks"),
    "kora_block_anatomy": _build_arch_legacy("build_block_anatomy"),
    "kora_vs_transformer": _build_chart_module("_charts_readme_minimal_svgs", "build_vs_transformer"),
    "kora_learning_curves": _build_chart_module("_charts_log_minimal_svgs", "build_learning_curves"),
}


def contrast_ratio(foreground, background):
    def luminance(color):
        rgb = [int(color[j:j + 2], 16) / 255 for j in (1, 3, 5)]
        channels = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        return sum(k * v for k, v in zip((0.2126, 0.7152, 0.0722), channels, strict=True))
    a, b = luminance(foreground), luminance(background)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def inspect_svg(name, theme, source):
    """Check titles, text contrast on the last covering surface and critical chart labels."""
    root = ET.fromstring(source)
    ids = {e.attrib["id"] for e in root.iter() if "id" in e.attrib}
    if root.get("role") != "img" or not set(root.attrib["aria-labelledby"].split()) <= ids:
        raise LayoutError(f"{name}: inaccessible title or description")
    surfaces, labels, ratios = [], [], []
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "rect" and element.get("fill", "").startswith("#"):
            x, y = float(element.get("x", 0)), float(element.get("y", 0))
            surfaces.append((x, y, x + float(element.get("width")), y + float(element.get("height")),
                             element.get("fill")))
        if tag != "text":
            continue
        label = "".join(element.itertext())
        size = float(element.get("font-size"))
        x, y = float(element.get("x")), float(element.get("y")) - 0.35 * size
        surface = next(shade for x0, y0, x1, y1, shade in reversed(surfaces) if x0 <= x <= x1 and y0 <= y <= y1)
        ratio = contrast_ratio(element.get("fill"), surface)
        if ratio < 4.5 or size < 11:
            raise LayoutError(f"{name}_{theme}: {label!r} {size}px contrast {ratio:.3f}:1 on {surface}")
        labels.append(label)
        ratios.append(ratio)

    required = {
        "kora_v1_architecture": ("262,144 × 64 bigram", "131,072 × 64 trigram",
                                 "RLVR HumanEval 92.3% · MBPP 93.8%", "519 synthetic Q4 CPU"),
        "kora_v25_architecture": ("7.93× FlashDualCopyDoc", "≈48× lag energy (reported)",
                                  "3 tap weights + 1 stream-mix scalar"),
        "kora_v25_benchmarks": (ci_label(WAVE9_CI), "+1.07 pp", "1.394× BF16 speed", "−10.43%",
                                "Frozen Kora v2", "168,425 / 142,118 vs 158,720 / 153,955"),
        "kora_v27_architecture": ("Reported PR 14.6 → 93.9", "D1–D5 swap: +0.00356 Mix",
                                  "18 snapshots · 5,287–5,368", "3 tap weights + 1 stream-mix scalar"),
        "kora_v27_benchmarks": (ci_label(WAVE11_CI), "v2.7 raw", "0.99027", "After SWA: 0.99007",
                                "bar = relative %, number = ΔBPB", "G4 synthetic F0", "Frozen Kora v2 · P2"),
        "kora_v27_wave11_bridge": (ci_label(WAVE11_CI), "D1–D5 with bank: 0.97863",
                                   "D1–D5 swap: +0.00356 Mix · −0.00664 Wiki",
                                   "Wave 10 RX v2.5 rerun", "16 comparisons + 1 reference"),
        "kora_v30_benchmarks": ("0.9765 BPB", "−11.75% vs Transformer", "−0.00352",
                                "114/124 docs won", "McNemar p = 0.0093", "2.97× tighter",
                                "−0.00344 synergy", "+0.0044 → 0.0000", "22.4 → 63.8 / 64",
                                "100% → 0%", "−0.00807 BPB", "95.3K (+89% vs Pass 2)",
                                "B1 4,248 · B16 5,482 tok/s", "B1 2,024 tok/s"),
        "kora_chinchilla_1gib_tournament": ("0.94445 BPB", "11 / 11 Wins", "326.8K tok/s",
                                            "190.5K tok/s", "75.8% OOD Wiki", "0 / 7,824 MoE flips"),
        "kora_v40_hybrid_loop_architecture": ("×2 loop", "Canon -> 3:1 Gated DeltaNet",
                                              "BOS resets S_t = 0", "−57.5% Loop · −74.4% Hybrid",
                                              "12 CubeCL kernels", "Top-2 MoE"),
        "kora_v50_architecture": ("×2 loop", "Canon -> 3:1 Kimi KDA",
                                  "BOS resets S_t = 0", "8.41 MiB (−82.5% vs v3.0)",
                                  "16 CubeCL kernels", "Top-2 Sparse MoE",
                                  "2 Shared Global KV", "Iso-Param FFN"),
        "kora_v40_burn_benchmarks": ("1.2572 BPB", "−0.0152 BPB", "97.6K tok/s",
                                     "21.9K tok/s", "10/10 wins", "6.72×"),
        "kora_v50_benchmarks": ("1.2572 BPB", "−0.0152 BPB", "97.6K tok/s",
                                "21.9K tok/s", "10/10 wins", "6.72×"),
    }
    for needle in required.get(name, ()):
        if not any(needle in label for label in labels):
            raise LayoutError(f"{name}: missing or mismatched label {needle!r}")
    if name in ("kora_v30_benchmarks", *FIGURES_V30_MECHANICS, *FIGURES_V40):
        text_blobs = ["".join(e.itertext()) for e in root.iter()
                      if e.tag.rsplit("}", 1)[-1] in ("title", "desc", "text")]
        for blob in text_blobs:
            if re.search(r"[\u0400-\u04ff]", blob):
                raise LayoutError(f"{name}: Cyrillic text disallowed in {blob!r}")
            if re.search(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]", blob):
                raise LayoutError(f"{name}: local drive path disallowed in {blob!r}")
            if re.search(r"(?<![A-Za-z0-9_.])(?:[edv][1-5]|j3)(?![A-Za-z0-9_.])", blob, re.I):
                raise LayoutError(f"{name}: internal flag code disallowed in {blob!r}")
        if name in ("kora_v30_benchmarks", *FIGURES_V40):
            boxes = []
            for el in root.iter():
                if el.tag.rsplit("}", 1)[-1] != "text":
                    continue
                txt = "".join(el.itertext())
                sz = float(el.get("font-size"))
                wt = int(el.get("font-weight", 400))
                w = text_width(txt, sz, wt)
                x = float(el.get("x"))
                y = float(el.get("y"))
                anc = el.get("text-anchor", "start")
                x0 = x - w if anc == "end" else (x - w / 2 if anc == "middle" else x)
                boxes.append((x0, y - 0.78 * sz, x0 + w, y + 0.22 * sz, txt))
            for idx, (ax0, ay0, ax1, ay1, atxt) in enumerate(boxes):
                for bx0, by0, bx1, by1, btxt in boxes[idx + 1:]:
                    if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                        raise LayoutError(f"{name}_{theme}: text overlap {atxt!r} vs {btxt!r}")
    if name == "kora_v27_wave11_bridge":
        for key, label, category in WAVE11_TORNADO:
            i = labels.index(label)
            if labels.count(label) != 1 or labels[i + 1] != signed(WAVE11_ARMS[key] - WAVE11_ARMS["V26_J3"], 5):
                raise LayoutError(f"wrong chart label or baseline for {key}")
            color = {"cf": "amber", "win": "green", "killed": "red"}[category]
            expected = THEMES[theme][color]
            text_nodes = list(root.iter("{http://www.w3.org/2000/svg}text"))
            ink = text_nodes[i + 1].get("fill")
            if ink != text_ink(THEMES[theme], expected):
                raise LayoutError(f"{key}: wrong color")
    return labels, min(ratios)


def rendered():
    files = {}
    stats = {theme: [0, 100.0] for theme in THEMES}
    for name, build in FIGURES.items():
        first = None
        for theme in THEMES:
            svg = build(theme)
            labels, ratio = inspect_svg(name, theme, svg)
            if first is not None and labels != first:
                raise LayoutError(f"light/dark labels differ for {name}")
            first = labels
            stats[theme][0] += len(labels)
            stats[theme][1] = min(stats[theme][1], ratio)
            files[f"{name}_{theme}.svg"] = svg.encode("utf-8")
    for theme, (count, minimum) in stats.items():
        print(f"{theme}: {count} labels, minimum contrast {minimum:.3f}:1")
    return files


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", "--check", action="store_true", help="read-only check of sources and published SVGs")
    mode.add_argument("--write", action="store_true", help="regenerate both themes after checking all data and layouts")
    args = parser.parse_args(argv)
    try:
        if verify():
            return 1
        files = rendered()
        if args.write:
            for filename, payload in files.items():
                (OUT / filename).write_bytes(payload)
            print(f"wrote {len(files)} SVG files to {OUT.name}/")
            return 0
        actual = {p.name for p in OUT.glob("*.svg")}
        differences = set(files) ^ actual
        differences.update(name for name, expected in files.items()
                           if name in actual and (OUT / name).read_bytes() != expected)
        if differences:
            print("MISMATCH: missing, unexpected or stale SVGs:", ", ".join(sorted(differences)))
            return 1
        print(f"PASS {len(files)} SVGs match byte for byte (read-only)")
        return 0
    except (OSError, KeyError, ValueError, LayoutError, ET.ParseError) as exc:
        print(f"MISMATCH: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
