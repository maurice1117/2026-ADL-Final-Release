"""CPU check of which modules a LoRA `target_modules` setting touches (EXPERIMENT_PLAN_LORA_L1 §6.1).

Builds the full Qwen3.5-4B architecture (vision tower included) on the meta device from its
config.json -- no weights are downloaded -- and applies the same matching rule PEFT uses.
    python -m sft.target_check --config-json <config.json> --sft-config training/configs/sft_l1.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .config import FORBIDDEN_FRAGMENTS, load_config


def _meta_linears(config_json: Path, auto_cls: str) -> dict[str, tuple[int, int]]:
    import torch
    import torch.nn as nn
    import transformers
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(Path(config_json).parent))
    with torch.device("meta"):
        model = getattr(transformers, auto_cls).from_config(cfg)
    return {n: (m.in_features, m.out_features) for n, m in model.named_modules()
            if isinstance(m, nn.Linear)}


def _linear_shapes(config_json: Path) -> dict[str, tuple[int, int]]:
    """nn.Linear shapes of the class train.py trains (AutoModelForCausalLM: text tower only,
    names `model.layers.N...` -- the names the TA regex is written for)."""
    return _meta_linears(config_json, "AutoModelForCausalLM")


def full_model_linears(config_json: Path) -> dict[str, tuple[int, int]]:
    """Same, for the complete multimodal model (vision tower included, names
    `model.language_model.layers.N...` / `model.visual...`)."""
    return _meta_linears(config_json, "AutoModelForImageTextToText")


def _matches(name: str, target_modules) -> bool:
    # same rule as peft.tuners.tuners_utils.check_target_module_exists
    if isinstance(target_modules, str):
        return re.fullmatch(target_modules, name) is not None
    return any(name == t or name.endswith("." + t) for t in target_modules)


def match_modules(config_json: Path, target_modules) -> list[str]:
    """Names of the nn.Linear modules `target_modules` (name list or regex) would wrap."""
    return [n for n in _linear_shapes(config_json) if _matches(n, target_modules)]


def _group(name: str) -> str:
    if ".linear_attn." in name:
        return "linear_attn"
    if ".self_attn." in name:
        return "full_attn"
    if ".mlp." in name:
        return "mlp"
    return "other"


def lora_param_count(config_json: Path, target_modules, r: int) -> dict[str, int]:
    """LoRA parameters per module group and total: sum of r * (in_features + out_features)."""
    shapes = _linear_shapes(config_json)
    out = {"full_attn": 0, "linear_attn": 0, "mlp": 0, "other": 0}
    for n, (i, o) in shapes.items():
        if _matches(n, target_modules):
            out[_group(n)] += r * (i + o)
    out["total"] = sum(out.values())
    return out


def match_in_full_model(config_json: Path, target_modules) -> dict:
    """Apply the rule to the multimodal model, both with its own names and with the vLLM-style
    rename (`model.language_model.layers.` -> `model.layers.`).  Shows whether anything outside
    the language-model layers can be reached."""
    names = list(full_model_linears(config_json))
    raw = [n for n in names if _matches(n, target_modules)]
    renamed = [n for n in names
               if _matches(n.replace("model.language_model.layers.", "model.layers."), target_modules)]
    bad = lambda xs: [n for n in xs if any(f in n.lower() for f in FORBIDDEN_FRAGMENTS)]
    return {"n_full_model_linears": len(names), "raw_matches": len(raw), "raw_forbidden": bad(raw),
            "renamed_matches": len(renamed), "renamed_forbidden": bad(renamed)}


def report(config_json: Path, target_modules, r: int) -> dict:
    matched = match_modules(config_json, target_modules)
    groups: dict[str, int] = {}
    for n in matched:
        groups[_group(n)] = groups.get(_group(n), 0) + 1
    return {
        "n_modules": len(matched), "n_by_group": groups,
        "forbidden": [n for n in matched if any(f in n.lower() for f in FORBIDDEN_FRAGMENTS)],
        "prefixes": sorted({re.sub(r"\d+", "N", n.rsplit(".", 1)[0]) for n in matched}),
        "params": lora_param_count(config_json, target_modules, r),
        "full_model": match_in_full_model(config_json, target_modules),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-json", type=Path, required=True)
    ap.add_argument("--sft-config", type=Path, required=True)
    a = ap.parse_args(argv)
    cfg = load_config(a.sft_config)
    rep = report(a.config_json, cfg.target_modules, cfg.r)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["n_modules"] and not rep["forbidden"] else 1


if __name__ == "__main__":
    sys.exit(main())
