"""Pre-launch gate: holdout opt-in, frozen/pinned hashes, GPU-h budget."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .budget import BudgetLedger
from .config import ArtifactRef, ExperimentConfig
from .errors import ArtifactMissing, FrozenArtifactMismatch, HoldoutNotAllowed
from .hashing import hash_path
from .registry import FrozenRegistry


@dataclass
class LaunchPlan:
    artifacts: dict[str, dict] = field(default_factory=dict)  # label -> {path, sha256, frozen_as?}
    remaining_gpu_h: float = 0.0


def _resolve(ref: ArtifactRef, label: str, base: Path, registry: FrozenRegistry | None) -> dict:
    found = registry.find(ref.path) if registry else None
    if found:
        name, entry = found
        registry.verify(name)  # FrozenArtifactMismatch / ArtifactMissing
        path = registry._abs(entry["path"])
        digest = entry["sha256"]
        info = {"path": entry["path"], "sha256": digest, "frozen_as": name}
    else:
        path = Path(ref.path) if Path(ref.path).is_absolute() else base / ref.path
        if not path.exists():
            raise ArtifactMissing(f"{label}: {ref.path} does not exist")
        digest = hash_path(path)
        info = {"path": ref.path, "sha256": digest}
    if ref.sha256 and ref.sha256 != digest:
        raise FrozenArtifactMismatch(
            f"{label}: pinned {ref.sha256} but {ref.path} hashes to {digest}")
    return info


STRATEGY_PERSONA_DIR = "personas/"   # strategy personas live here; they must be frozen before a run


def _require_frozen_persona(ref: ArtifactRef, label: str, registry: FrozenRegistry | None) -> None:
    """A persona under ``personas/`` is a frozen experimental variable (plan §3.1): refuse a run
    whose persona is not registered (kind persona). A modified one is refused by ``_resolve``."""
    rel = ref.path.replace("\\", "/")
    if not rel.startswith(STRATEGY_PERSONA_DIR):
        return
    found = registry.find(ref.path) if registry else None
    if not found or found[1].get("kind") != "persona":
        raise FrozenArtifactMismatch(
            f"{label}: {ref.path} is not frozen in the registry (kind persona); register it first: "
            f"python -m adlresearch.registry register <name> {ref.path} --kind persona")


def check_launch(
    cfg: ExperimentConfig,
    *,
    ledger: BudgetLedger,
    registry: FrozenRegistry | None = None,
    base_dir: str | Path = ".",
) -> LaunchPlan:
    """Raise a ResearchError subclass if the run must not start; else return hashes."""
    base = Path(base_dir)
    plan = LaunchPlan()

    # 1. holdout opt-in (by registry flag, or by content hash so copies can't bypass it)
    if registry:
        found = registry.find(cfg.item_list.path)
        is_holdout = bool(found and found[1]["holdout"])
        if not is_holdout:
            p = Path(cfg.item_list.path)
            p = p if p.is_absolute() else base / p
            if p.exists() and hash_path(p) in registry.holdout_hashes():
                is_holdout = True
        if is_holdout and not cfg.allow_holdout:
            raise HoldoutNotAllowed(
                f"item list {cfg.item_list.path!r} is a frozen holdout; set allow_holdout: true "
                "in the config only with the user's explicit approval (AGENTS.md #10)")

    # 2. frozen / pinned hashes
    plan.artifacts["item_list"] = _resolve(cfg.item_list, "item_list", base, registry)
    for v in cfg.variants:
        _require_frozen_persona(v.persona_ref, f"{v.name}.persona_ref", registry)
        plan.artifacts[f"{v.name}.lora"] = _resolve(v.lora_ref, f"{v.name}.lora_ref", base, registry)
        plan.artifacts[f"{v.name}.persona"] = _resolve(v.persona_ref, f"{v.name}.persona_ref", base, registry)

    for g in (cfg.buyer_mix.groups if cfg.buyer_mix else []):     # the student buyers next to a seller under test
        _require_frozen_persona(g.persona_ref, f"{g.name}.persona_ref", registry)
        plan.artifacts[f"{g.name}.lora"] = _resolve(g.lora_ref, f"{g.name}.lora_ref", base, registry)
        plan.artifacts[f"{g.name}.persona"] = _resolve(g.persona_ref, f"{g.name}.persona_ref", base, registry)

    # 3. budget (last: cheapest to fix is the config, but report integrity problems first)
    plan.remaining_gpu_h = ledger.check(cfg.compute_budget_gpu_h)
    return plan
