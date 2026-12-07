"""Check a PEFT adapter folder against the submission rules (stdlib only).

    python -m sft.adapter_check PATH [--max-rank 32]

Mirrors the LoRA part of scripts/check_submission.py (rank, base model, DoRA, vision /
embedding / lm_head) and adds what only we know: the folder holds exactly the two files, the
weight names are `...model.layers.*` or `...model.language_model.layers.*`, and every target is
an LM projection.  Exit status 1 on errors.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .config import ALLOWED_TARGETS, BASE_MODEL, MAX_RANK

FILES = ("adapter_config.json", "adapter_model.safetensors")
# LoRA weight key: (base_model.model.)model.[language_model.]layers.N.<module path>.lora_{A,B}.weight
KEY_RE = re.compile(r"(?:^|\.)model\.(?:language_model\.)?layers\.(\d+)\.(.+)\.lora_([AB])(?:\.[^.]+)?\.weight$")


@dataclass
class AdapterReport:
    path: str
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"path": self.path, "ok": self.ok, "errors": self.errors,
                "warnings": self.warnings, "info": self.info}


def read_safetensors_header(path: Path) -> dict:
    with Path(path).open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    return {k: v for k, v in header.items() if k != "__metadata__"}


def lora_tensor_rank(header: dict) -> int:
    ranks = [v["shape"][0] for k, v in header.items() if "lora_A" in k and v.get("shape")]
    ranks += [v["shape"][-1] for k, v in header.items() if "lora_B" in k and v.get("shape")]
    return max(ranks, default=0)


def check_adapter(path, max_rank: int = MAX_RANK, strict_files: bool = True) -> AdapterReport:
    folder = Path(path)
    rep = AdapterReport(str(folder))
    err, warn = rep.errors.append, rep.warnings.append
    cfg_file, weights = folder / FILES[0], folder / FILES[1]
    if not cfg_file.is_file():
        err(f"{FILES[0]} is missing")
    if not weights.is_file():
        err(f"{FILES[1]} is missing" + (" (adapter_model.bin found; need safetensors)"
                                        if (folder / "adapter_model.bin").is_file() else ""))
    if strict_files and folder.is_dir():
        extra = sorted(p.name for p in folder.iterdir() if p.name not in FILES)
        if extra:
            err(f"unexpected files in the adapter folder (only {FILES} are exported): {extra}")
    if rep.errors and (not cfg_file.is_file() or not weights.is_file()):
        return rep
    try:
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    except ValueError as exc:
        err(f"{FILES[0]} is not valid JSON: {exc}")
        return rep
    if cfg.get("peft_type", "LORA") != "LORA":
        err(f"peft_type={cfg.get('peft_type')!r}: only LORA is accepted")
    r = cfg.get("r")
    if isinstance(r, bool) or not isinstance(r, int) or not 1 <= r <= max_rank:
        err(f"rank r={r!r}: must be 1..{max_rank}")
    high = {k: v for k, v in (cfg.get("rank_pattern") or {}).items() if int(v) > max_rank}
    if high:
        err(f"rank_pattern exceeds {max_rank}: {high}")
    base = cfg.get("base_model_name_or_path") or ""
    if Path(base).name.lower() != Path(BASE_MODEL).name.lower():
        err(f"base_model_name_or_path={base!r}: must be {BASE_MODEL}")
    if cfg.get("use_dora"):
        err("use_dora=true: DoRA cannot be served by vLLM")
    if cfg.get("modules_to_save"):
        err(f"modules_to_save={cfg['modules_to_save']}: only LoRA layers are allowed")
    if cfg.get("use_rslora"):
        warn("use_rslora is set: check that vLLM behaves the same")
    targets = cfg.get("target_modules")
    tlist = [targets] if isinstance(targets, str) else list(targets or [])
    if not tlist:
        err("target_modules is empty")
    for t in tlist:
        if isinstance(targets, str):       # a regex: cannot be verified here, only by the keys
            warn(f"target_modules is a regex ({t!r}); relying on the weight-name check")
        elif t not in ALLOWED_TARGETS:
            err(f"target {t!r} is not an LM attention / MLP projection {ALLOWED_TARGETS}")
    try:
        header = read_safetensors_header(weights)
    except (OSError, ValueError) as exc:
        err(f"{FILES[1]} cannot be read: {exc}")
        return rep
    keys = list(header)
    if not keys:
        err("adapter_model.safetensors holds no tensors")
        return rep
    tr = lora_tensor_rank(header)
    if tr > max_rank:
        err(f"the LoRA weights have rank {tr}; must be at most {max_rank}")
    elif tr and isinstance(r, int) and tr != r and not cfg.get("rank_pattern"):
        warn(f"adapter_config says r={r} but the weights have rank {tr}")
    if not any("lora_A" in k for k in keys) or not any("lora_B" in k for k in keys):
        err("no lora_A / lora_B tensors: not a LoRA adapter")
    bad = [k for k in keys if any(f in k for f in ("visual", "vision", "embed_tokens", "lm_head"))]
    if bad:
        err(f"adapts vision / embeddings / lm_head ({bad[0]} ...): language-model layers only")
    unnamed = [k for k in keys if not KEY_RE.search(k)]
    if unnamed:
        err(f"{len(unnamed)} weight names are not `model.layers.N...` / `model.language_model.layers.N...` "
            f"(e.g. {unnamed[0]})")
    modules = {m.group(2).split(".")[-1] for k in keys if (m := KEY_RE.search(k))}
    stray = sorted(modules - set(ALLOWED_TARGETS))
    if stray:
        warn(f"adapted modules outside attention/MLP projections: {stray}")
    naming = ("model.language_model.layers" if any("language_model.layers" in k for k in keys)
              else "model.layers")
    layers = {int(m.group(1)) for k in keys if (m := KEY_RE.search(k))}
    rep.info.update(rank=tr or r, r_config=r, lora_alpha=cfg.get("lora_alpha"), n_tensors=len(keys),
                    naming=naming, n_layers=len(layers), modules=sorted(modules),
                    target_modules=tlist, size_mb=round(weights.stat().st_size / 1e6, 2))
    if rep.info["size_mb"] > 800:
        warn(f"adapter_model.safetensors is {rep.info['size_mb']} MB: unusually large for rank <= 32")
    return rep


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="sft.adapter_check")
    ap.add_argument("path")
    ap.add_argument("--max-rank", type=int, default=MAX_RANK)
    ap.add_argument("--allow-extra-files", action="store_true")
    a = ap.parse_args(argv)
    rep = check_adapter(a.path, a.max_rank, strict_files=not a.allow_extra_files)
    print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
