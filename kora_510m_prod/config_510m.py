"""Shape contract and planning arithmetic for Kora v2.7+ 510M-A160M."""

from __future__ import annotations

import math
from dataclasses import dataclass

GLOBAL_TOKENS = 131_072
CONTEXTS = (1024, 2048, 4096)
CU_PER_HOUR = 12.35
DUTY = 0.92
# Planning assumptions from the BF16 multiplier worksheet. Replace after measurement.
BF16_RATES = (180_789, 167_504, 146_367)
SPECIAL = ("<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>",
           "<|end|>", "<think>", "</think>")
BOS, EOS, IGNORE = 0, 1, -100
MILESTONES = tuple(b * 10**9 for b in (1, 5, 10, 20, 30, 45))


@dataclass(frozen=True)
class Config510M:
    vocab: int = 32768
    d: int = 768
    layers: int = 14
    heads: int = 12
    kv: int = 4
    context: int = 4096
    theta: int = 500_000
    dense_layers: int = 2
    ff: int = 3168
    shared: int = 1440
    experts: int = 24
    top_k: int = 2
    expert_width: int = 864
    # Four independently salted 16-wide slices in each physical N2 table.
    bi: int = 262144
    tri: int = 262144
    mem: int = 64
    static_layers: tuple[int, ...] = (1, 10)
    readers: tuple[int, ...] = (3, 7, 10)
    sem_heads: int = 4
    sem_side: int = 128
    sem_key: int = 32
    sem_value: int = 128
    sem_lambda: float = 0.5
    depth_stride: int = 3
    dropout: float = 0.15
    pointer_dropout: float = 0.10
    base_anchor: float = 0.08
    z_loss: float = 1e-4
    mtp_weight: float = 0.30
    chunk_tokens: int = 4096
    enable_mtp: bool = False
    sigreg: str = "auto"
    v30_dynamics: bool = True
    blackwell_triton: bool = False
    checkpoint_blocks: bool = False

    def __post_init__(self):
        if self.sigreg == "auto":
            object.__setattr__(self, "sigreg", "e2" if self.v30_dynamics else "off")
        if min(self.d, self.heads, self.kv, self.ff, self.shared, self.expert_width,
               self.context, self.depth_stride, self.bi, self.tri, self.mem,
               self.sem_heads, self.sem_value, self.chunk_tokens) < 1:
            raise ValueError("Nonpositive model dimension")
        if self.d % self.heads or self.head % 4 or self.heads % self.kv:
            raise ValueError("Incompatible GQA or partial RoPE dimensions")
        if not (0 < self.dense_layers < self.layers and self.experts >= self.top_k == 2):
            raise ValueError("Expected dense layers followed by top-two MoE")
        if self.sem_side < 4 or self.sem_side & (self.sem_side - 1) or self.sem_key < 8:
            raise ValueError("LatinXOR needs a power-of-two side and at least eight key channels")
        if (self.mem % 4 or len(self.anchors) < 4
                or self.sigreg not in ("off", "sem", "depth", "both", "e2", "e2_depth")):
            raise ValueError("Invalid N2, G3 or SIGReg configuration")
        if not len(SPECIAL) < self.vocab <= 32768 or self.theta < 1:
            raise ValueError("Invalid vocabulary or RoPE base")
        for sites in (self.static_layers, self.readers):
            if not sites or tuple(sorted(set(sites))) != sites or not 0 <= sites[0] <= sites[-1] < self.layers:
                raise ValueError("Injection sites must be ordered, unique and in range")
        if any(not 0 <= p < 1 for p in (self.dropout, self.pointer_dropout)):
            raise ValueError("Invalid dropout probability")
        if self.shared + self.top_k * self.expert_width != self.ff:
            raise ValueError("The active ReLU-squared widths must match")

    @property
    def head(self):
        return self.d // self.heads

    @property
    def anchors(self):
        return tuple(range(0, self.layers, self.depth_stride))

    @property
    def sites(self):
        return tuple(range(self.dense_layers, self.layers))

    @property
    def inactive(self):
        return len(self.sites) * (self.experts - self.top_k) * 2 * self.d * self.expert_width

    def kv_bytes(self, context=None, *, lanes=1, element_bytes=2):
        """Logical KV storage only. Excludes IDs, history stencils and scratch."""
        t = self.context if context is None else context
        if not 0 < t <= self.context or lanes < 1 or element_bytes < 1:
            raise ValueError("Invalid KV request")
        pair = 2 * element_bytes * t * lanes
        trunk = pair * self.layers * self.kv * self.head
        copy = pair * 64  # two specialists, 32 channels each for K and V
        draft = pair * self.kv * self.head if self.enable_mtp else 0
        return dict(trunk=trunk, copydoc=copy, mtp=draft, total=trunk + copy + draft)

    def expected_counts(self):
        """Independent closed-form count, including affine gains and scalar priors."""
        d, h, g = self.d, self.head, self.kv * self.head
        n, a, k, v = self.sem_side, self.sem_heads, self.sem_key, self.sem_value
        l, j = self.layers, len(self.sites)
        att = 2*d*d + 2*d*g
        prefix = {
            "tied_vocab": self.vocab*d,
            "gqa_norm_gate": l*(att + 2*d + 2*h + d*self.heads),
            "mhc2": l*16*d, "canon": l*8*d,
            "dense_ffn": self.dense_layers*2*d*self.ff,
            "shared_ffn": j*2*d*self.shared,
            "routers": j*d*self.experts,
            "experts": j*self.experts*2*d*self.expert_width,
            "static_engram": (self.bi + self.tri)*self.mem,
            "static_injection": len(self.static_layers)*(d + 2*self.mem + 1 + 2*self.mem*d),
            "bank": a*(n*n*v + 2*n*k + 16*n),
            "readers": len(self.readers)*(d + 2*a*k*d + a + a*v + a*v*d + d + a*v + 1),
            "depth": (l-1)*(d + 1 + self.kv),
            "final_backout": d + 4,
            "pointer": 3*64*d + 2*64 + 6 + 4 + d + 65 + 1 + 1 + 4*d + 4 + 2 + 3 + 1,
            "mtp": (2*d*d + att + 2*d*self.ff + 5*d + 2*h) if self.enable_mtp else 0,
        }
        stored = sum(prefix.values())
        return dict(stored=stored, active=stored-self.inactive, inactive=self.inactive, by_group=prefix)

    def matrix_flops(self, context):
        """Per-position logical matrix work for one full causal document.

        A multiply-add costs two FLOPs. Count K/V projections once per KV head.
        A causal row has (T+1)/2 visible positions on average. Charge attention
        backward for QK reconstruction. The pointer accounting is a mathematical
        lower bound and excludes kernel-specific recomputation and scalar work.
        """
        d, l, g = self.d, self.layers, self.kv*self.head
        a, n, k, v = self.sem_heads, self.sem_side, self.sem_key, self.sem_value
        reads = sum(1 + i // self.depth_stride for i in range(1, l))
        mac = {
            "gqa_projections": l*(2*d*d + 2*d*g + self.heads*d),
            "mhc2": l*16*d,
            "dense_ffn": self.dense_layers*2*d*self.ff,
            "shared_ffn": len(self.sites)*2*d*self.shared,
            "routed_ffn": len(self.sites)*self.top_k*2*d*self.expert_width,
            "routers": len(self.sites)*d*self.experts,
            "static": len(self.static_layers)*(d + 2*self.mem + 2*self.mem*d),
            "semantic": len(self.readers)*(2*a*k*d + 2*a*k*n + 16*a*n + a*v*d + d + a*v),
            "depth": 2*d*reads,
            "copy_projections": 3*64*d + d + 65 + 4*d,
            "lm_head": d*self.vocab,
        }
        if self.enable_mtp:
            mac["mtp"] = 2*d*d + 2*d*d + 2*d*g + 2*d*self.ff + d*self.vocab
        causal = 2*(l + int(self.enable_mtp))*d*(context + 1)
        pointer = 2*64*(context + 1)
        forward = 2*sum(mac.values()) + causal + pointer
        train = 6*sum(mac.values()) + 7*causal//2 + 3*pointer
        return dict(forward=forward, train=train, linear_macs=mac, attention_forward=causal,
                    copy_forward=pointer, canon_forward_equivalent=16*l*d)


def mini_510m(**kwargs):
    """Use the production code paths, including five depth anchors and three readers."""
    spec = dict(vocab=128, d=64, layers=5, heads=2, kv=1, context=128,
                ff=192, shared=64, experts=4, expert_width=64, bi=64, tri=64,
                mem=16, static_layers=(1, 3), readers=(1, 2, 3), sem_heads=2,
                sem_side=8, sem_key=32, sem_value=16, depth_stride=1,
                chunk_tokens=17)
    spec.update(kwargs)
    return Config510M(**spec)


@dataclass(frozen=True)
class Curriculum:
    steps: int
    batch_tokens: int = GLOBAL_TOKENS
    contexts: tuple[int, ...] = CONTEXTS
    shares: tuple[float, ...] = (0.50, 0.30, 0.20)

    def __post_init__(self):
        if self.steps < 1 or len(self.contexts) != 3 or len(self.shares) != 3:
            raise ValueError("Expected three context phases and positive steps")
        if self.batch_tokens < 1 or any(t < 2 or self.batch_tokens % t for t in self.contexts):
            raise ValueError("All contexts must divide the global batch")
        if any(p < 0 for p in self.shares) or not math.isclose(sum(self.shares), 1.0, abs_tol=1e-9):
            raise ValueError("Expected nonnegative context fractions summing to one")

    @property
    def boundaries(self):
        return (round(self.steps*self.shares[0]), round(self.steps*sum(self.shares[:2])), self.steps)

    def context(self, step):
        """Optimizer steps are one-based throughout training and checkpointing."""
        if not 1 <= step <= self.steps:
            raise ValueError("Step outside curriculum")
        first, second, _ = self.boundaries
        return self.contexts[int(step > first) + int(step > second)]

    def phases(self):
        start = 0
        for t, end in zip(self.contexts, self.boundaries, strict=True):
            yield dict(context=t, batch=self.batch_tokens//t, steps=end-start,
                       tokens=(end-start)*self.batch_tokens, first_step=start+1, last_step=end)
            start = end

