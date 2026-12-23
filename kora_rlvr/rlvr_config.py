"""Shared configuration for offline plans, cloud workers and CPU integration tests."""
from dataclasses import dataclass, fields
import math
from pathlib import PurePosixPath
import re

DRIVE = PurePosixPath("/content/drive/MyDrive/Kora-150M")
SFT = DRIVE / "sft_01/sft"
RUN_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}")


@dataclass(frozen=True)
class Settings:
    steps: int = 200
    prompts: int = 8
    group_size: int = 8
    max_tokens: int = 256
    max_prompt: int = 768
    batch: int = 32
    micro_batch: int = 4
    epochs: int = 2
    resample_rounds: int = 1
    max_empty: int = 8
    temperature: float = 0.8
    top_p: float = 0.95
    code_fraction: float = 0.5
    lr: float = 1e-5
    warmup: float = 0.05
    grad_clip: float = 1.0
    clip_low: float = 0.20
    clip_high: float = 0.28
    beta: float = 0.015
    mtp_anchor: float = 0.0
    sft_anchor: float = 0.0
    checkpoint_every: int = 50
    seed: int = 42
    pool_per_split: int = 512
    max_scan: int = 20000
    workers: int = 4
    timeout: float = 2.5
    eval_batch: int = 4
    gsm8k_eval: int = 256
    rollout_engine: str = "kora-rs"
    cuda_arch: str = "auto"
    normalization: str = "fixed"
    use_kodcode: bool = True
    evaluate: bool = True

    def validate(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if f.type in (float, int) and not math.isfinite(value):
                raise ValueError("nonfinite option " + f.name)
        if not (1 <= self.batch <= 64 and 2 <= self.group_size <= 64 and self.prompts >= 1
                and 0 <= self.resample_rounds <= 16 and self.max_empty > 0 and self.epochs >= 1
                and 0 < self.temperature and 0 < self.top_p <= 1 and 0 <= self.code_fraction <= 1
                and self.lr > 0 and 0 <= self.warmup < 1 and self.grad_clip > 0
                and 0 < self.clip_low < 1 and self.clip_high > 0 and 0 <= self.seed < 2**64
                and min(self.mtp_anchor, self.sft_anchor, self.beta) >= 0
                and min(self.steps, self.max_tokens, self.max_prompt, self.micro_batch, self.eval_batch,
                        self.pool_per_split, self.max_scan, self.checkpoint_every) > 0
                and 1 <= self.workers <= 32 and 0 < self.timeout <= 3 and 0 <= self.gsm8k_eval <= 1319
                and self.rollout_engine in ("torch", "kora-rs")
                and self.cuda_arch in ("auto", "80", "89", "90", "120")
                and self.normalization in ("fixed", "tokens")):
            raise ValueError("invalid RLVR dimensions, sampling, hardware or optimizer settings")
        return self


def training_options(parser):
    import argparse
    choices = {"rollout_engine": ["torch", "kora-rs"], "cuda_arch": ["auto", "80", "89", "90", "120"],
               "normalization": ["fixed", "tokens"]}
    for field in fields(Settings):
        name = "--" + field.name.replace("_", "-")
        kwargs = dict(default=field.default)
        if field.type is bool:
            kwargs.update(action=argparse.BooleanOptionalAction)
        else:
            kwargs.update(type=field.type, choices=choices.get(field.name))
        if field.name in ("mtp_anchor", "sft_anchor"):
            kwargs.update(nargs="?", const=0.02)
        parser.add_argument(name, **kwargs)
    return parser


def settings_from(args):
    return Settings(**{f.name: getattr(args, f.name) for f in fields(Settings)}).validate()


def mirror_for(run_id):
    if not RUN_ID.fullmatch(run_id) or run_id == "sft_01":
        raise ValueError("use a new alphanumeric run ID with optional underscores and dashes")
    return DRIVE / run_id / "rlvr"
