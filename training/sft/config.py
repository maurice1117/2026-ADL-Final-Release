"""SFT configuration: the fixed round-1 settings (EXPERIMENT_PLAN §6.3) and the rules that
reject anything the submission would not accept.  No hyper-parameter search lives here."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3.5-4B"
MAX_RANK = 32
# LM linear layers a LoRA may touch.  Vision / embedding / output head are never allowed.
ROUND1_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# Every LM module name that may appear in an adapter (L1 adds the linear-attention projections).
ALLOWED_TARGETS = ROUND1_TARGETS + ("in_proj_qkv", "in_proj_z", "out_proj")
# A plain name list must not contain `out_proj`: the name is too generic and could also match a
# vision module.  Linear attention is only reachable through L1_TARGET_REGEX.
NAME_LIST_TARGETS = tuple(t for t in ALLOWED_TARGETS if t != "out_proj")
# The TA's fixed regex (identical to agents/_ta/*/checkpoint/adapter_config.json).  It is the only
# regex accepted; scripts/target_check verifies on the real architecture that it never touches
# visual / embed / lm_head.
L1_TARGET_REGEX = (r"model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                   r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")
FORBIDDEN_FRAGMENTS = ("visual", "vision", "embed", "lm_head")
ROLES = ("seller", "buyer")
MODES = ("smoke", "full")
MAX_LEN_CAP = 28672
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "sft_round1.json"


class ConfigRejected(ValueError):
    """The configuration violates a submission rule or the fixed round-1 design."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


@dataclass(frozen=True)
class SFTConfig:
    base_model: str = BASE_MODEL
    base_revision: str = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: "tuple | str" = ROUND1_TARGETS
    use_dora: bool = False
    lr: float = 1e-4
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    epochs: int = 1
    batch_tokens: int = 32768          # effective batch: ~32k tokens per optimizer step
    max_len: int = MAX_LEN_CAP
    window_turns: int = 6
    ce_chunk: int = 1024               # target positions per chunk of the lm_head + CE
    gradient_checkpointing: bool = True
    seed: int = 0
    # GPU-memory engineering switches (sft/memory.py; refine-logs/L1_MEMORY_ENGINEERING_RESEARCH.md).
    # All OFF by default.  They change where / how activations are kept, never the data, rank,
    # context length, loss or optimizer.
    offload_activations: bool = False  # checkpoint-boundary activations -> host memory until backward
    offload_pin: str = "auto"          # host buffers: auto (pinned, fall back to pageable) | on | off
    mlp_tile: int = 0                  # MLP computed in sequence tiles of this many tokens (0 = off)
    mem_cap_gib: float = 0.0           # per-process caching-allocator cap in GiB (0 = off)

    def to_dict(self) -> dict:
        d = asdict(self)
        if not isinstance(self.target_modules, str):
            d["target_modules"] = list(self.target_modules)
        # memory switches at their defaults are left out, so a baseline config keeps the hash it
        # had before these switches existed (resume checks compare config hashes)
        for k, v in MEMORY_DEFAULTS.items():
            if d.get(k) == v:
                d.pop(k)
        return d


MEMORY_DEFAULTS = {"offload_activations": False, "offload_pin": "auto", "mlp_tile": 0, "mem_cap_gib": 0.0}
OFFLOAD_PIN_MODES = ("auto", "on", "off")


@dataclass(frozen=True)
class RunSpec:
    """What one invocation does: config + role + mode (+ the smoke / full presets)."""
    config: SFTConfig
    role: str
    mode: str
    max_records: int | None = None     # smoke: first N train records of the role
    max_steps: int | None = None       # smoke: stop after N optimizer steps
    eval_every: int = 50
    val_max_samples: int = 200
    ckpt_every: int = 50

    def to_dict(self) -> dict:
        return {"config": self.config.to_dict(), "role": self.role, "mode": self.mode,
                "max_records": self.max_records, "max_steps": self.max_steps,
                "eval_every": self.eval_every, "val_max_samples": self.val_max_samples,
                "ckpt_every": self.ckpt_every}


SMOKE_PRESET = dict(max_records=64, max_steps=30, eval_every=10, val_max_samples=16, ckpt_every=10)
FULL_PRESET = dict(max_records=None, max_steps=None, eval_every=50, val_max_samples=200, ckpt_every=50)


def validate(cfg: SFTConfig) -> list[str]:
    """Problems with `cfg` (empty list = acceptable)."""
    p: list[str] = []
    if isinstance(cfg.r, bool) or not isinstance(cfg.r, int) or not 1 <= cfg.r <= MAX_RANK:
        p.append(f"rank r={cfg.r!r}: must be an integer in 1..{MAX_RANK} (submission rule)")
    if cfg.use_dora:
        p.append("use_dora=true: DoRA cannot be served by vLLM (submission rule)")
    if isinstance(cfg.target_modules, str):
        if cfg.target_modules != L1_TARGET_REGEX:
            p.append(f"target_modules regex {cfg.target_modules!r}: only the fixed TA regex "
                     f"{L1_TARGET_REGEX!r} is accepted")
        targets = []
    else:
        targets = list(cfg.target_modules or [])
        if not targets:
            p.append("target_modules is empty")
    for t in targets:
        low = str(t).lower()
        if any(f in low for f in FORBIDDEN_FRAGMENTS):
            p.append(f"target {t!r}: vision / embedding / lm_head layers are forbidden "
                     "(language-model layers only)")
        elif t == "out_proj":
            p.append("target 'out_proj' is too generic for a name list (may match vision modules); "
                     "use the fixed L1 regex form to train linear attention")
        elif t not in NAME_LIST_TARGETS:
            p.append(f"target {t!r} is not one of the LM attention / MLP projections {NAME_LIST_TARGETS}")
    if cfg.base_model != BASE_MODEL:
        p.append(f"base_model={cfg.base_model!r}: must be {BASE_MODEL}")
    if not 0 <= cfg.lora_dropout < 1:
        p.append(f"lora_dropout={cfg.lora_dropout}: must be in [0, 1)")
    if cfg.lora_alpha <= 0:
        p.append("lora_alpha must be positive")
    if cfg.lr_scheduler != "cosine":
        p.append(f"lr_scheduler={cfg.lr_scheduler!r}: round 1 fixes cosine")
    if not 0 <= cfg.warmup_ratio < 1:
        p.append("warmup_ratio must be in [0, 1)")
    if cfg.epochs < 1:
        p.append("epochs must be >= 1")
    if not 1 <= cfg.max_len <= MAX_LEN_CAP:
        p.append(f"max_len={cfg.max_len}: must be in 1..{MAX_LEN_CAP}")
    if cfg.batch_tokens < cfg.max_len:
        p.append(f"batch_tokens={cfg.batch_tokens} is smaller than max_len={cfg.max_len}")
    if cfg.window_turns < 0 or cfg.ce_chunk < 1 or cfg.lr <= 0:
        p.append("window_turns >= 0, ce_chunk >= 1 and lr > 0 are required")
    if not isinstance(cfg.offload_activations, bool):
        p.append("offload_activations must be true or false")
    elif cfg.offload_activations and not cfg.gradient_checkpointing:
        p.append("offload_activations needs gradient_checkpointing (otherwise every activation is copied)")
    if cfg.offload_pin not in OFFLOAD_PIN_MODES:
        p.append(f"offload_pin={cfg.offload_pin!r}: must be one of {OFFLOAD_PIN_MODES}")
    if isinstance(cfg.mlp_tile, bool) or not isinstance(cfg.mlp_tile, int) or cfg.mlp_tile < 0:
        p.append("mlp_tile must be an integer >= 0 (0 = off)")
    if isinstance(cfg.mem_cap_gib, bool) or not isinstance(cfg.mem_cap_gib, (int, float)) or cfg.mem_cap_gib < 0:
        p.append("mem_cap_gib must be a number >= 0 (0 = off)")
    return p


def config_from_dict(d: dict) -> SFTConfig:
    known = {f.name for f in fields(SFTConfig)}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ConfigRejected([f"unknown config keys: {unknown} (no extra training options in round 1)"])
    d = dict(d)
    if "target_modules" in d:
        tm = d["target_modules"]
        d["target_modules"] = tm if isinstance(tm, str) else tuple(tm)
    cfg = SFTConfig(**d)
    problems = validate(cfg)
    if problems:
        raise ConfigRejected(problems)
    return cfg


def load_config(path=DEFAULT_CONFIG) -> SFTConfig:
    return config_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def make_run_spec(cfg: SFTConfig, role: str, mode: str) -> RunSpec:
    if role not in ROLES:
        raise ConfigRejected([f"role={role!r}: must be one of {ROLES}"])
    if mode not in MODES:
        raise ConfigRejected([f"mode={mode!r}: must be one of {MODES}"])
    return RunSpec(cfg, role, mode, **(SMOKE_PRESET if mode == "smoke" else FULL_PRESET))


def config_hash(obj) -> str:
    d = obj.to_dict() if hasattr(obj, "to_dict") else obj
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
