"""GPU-h ledger: the sum over all run manifests is the only source of truth."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from .errors import BudgetExceeded, ConfigError
from .manifest import MANIFEST_SCHEMA

DEFAULT_GPU_H_LIMIT = 25.0  # round-1 cap (EXPERIMENT_PLAN §6.4); configurable
DEFAULT_LAB_CAPS_PATH = "experiments/lab_caps.yaml"  # per-milestone lab caps; the USER edits this file


def is_lab_gpu(gpu_model: str | None) -> bool:
    """Lab RTX 3090 (free, bounded per milestone) vs Colab / unlabelled (counts toward 25 GPU-h)."""
    return bool(gpu_model) and "3090" in str(gpu_model)


def load_lab_caps(path: str | Path) -> dict[str, float]:
    """milestone -> cap (GPU-h). Missing file / malformed content -> empty or ConfigError; code never
    invents or raises a cap."""
    p = Path(path)
    if not p.exists():
        return {}
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        caps = data.get("milestones") or {}
        return {str(k): float(v) for k, v in caps.items()}
    except (yaml.YAMLError, AttributeError, TypeError, ValueError) as e:
        raise ConfigError(f"{p}: cannot parse lab caps ({e}); expected `milestones: {{<name>: <gpu_h>}}`")


class BudgetLedger:
    def __init__(self, runs_dir: str | Path, limit_gpu_h: float = DEFAULT_GPU_H_LIMIT,
                 exclude_run_ids: tuple[str, ...] = (), hardware: str = "colab"):
        """``exclude_run_ids``: runs left out of ``spent`` -- used when resuming a run, whose
        declared budget already covers what it has spent so far (no double counting)."""
        self.runs_dir = Path(runs_dir)
        self.limit = float(limit_gpu_h)
        self.exclude = set(exclude_run_ids)
        if hardware not in ("colab", "lab"):
            raise ValueError("hardware must be 'colab' or 'lab'")
        self.hardware = hardware

    def manifests(self) -> list[dict]:
        return [m for _, m in self.manifest_paths()]

    def manifest_paths(self) -> list[tuple[Path, dict]]:
        """(manifest.json path, manifest) of every ledger-counted manifest (this ledger's hardware)."""
        return [(f, m) for f, m in self._all_paths() if is_lab_gpu(m.get("gpu_model")) == (self.hardware == "lab")]

    def _all_paths(self) -> list[tuple[Path, dict]]:
        out = []
        if self.runs_dir.exists():
            for f in sorted(self.runs_dir.rglob("manifest.json")):
                try:
                    m = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if (isinstance(m, dict) and m.get("schema") == MANIFEST_SCHEMA
                        and m.get("run_id") not in self.exclude):
                    out.append((f, m))
        return out

    def spent(self) -> float:
        return sum(float(m.get("gpu_h") or 0.0) for m in self.manifests())

    def remaining(self) -> float:
        return self.limit - self.spent()

    def check(self, declared_gpu_h: float) -> float:
        """Refuse if spent + declared > limit. Returns remaining budget on success."""
        remaining = self.remaining()
        if declared_gpu_h > remaining + 1e-9:
            raise BudgetExceeded(
                f"declared {declared_gpu_h:g} GPU-h exceeds remaining {remaining:g} GPU-h "
                f"(spent {self.spent():g} of {self.limit:g}); stop and report to the user",
                remaining=remaining,
                declared=declared_gpu_h,
            )
        return remaining


class LabLedger(BudgetLedger):
    """Lab-3090 ledger for ONE milestone, capped by the user-set value in the caps file."""

    def __init__(self, runs_dir: str | Path, milestone: str, caps_path: str | Path = DEFAULT_LAB_CAPS_PATH,
                 exclude_run_ids: tuple[str, ...] = ()):
        super().__init__(runs_dir, 0.0, exclude_run_ids, hardware="lab")
        self.milestone, self.caps_path = milestone, Path(caps_path)
        cap = load_lab_caps(self.caps_path).get(milestone)
        self.cap = cap
        self.limit = cap if cap is not None else 0.0

    def manifest_paths(self) -> list[tuple[Path, dict]]:
        return [(f, m) for f, m in super().manifest_paths() if m.get("milestone") == self.milestone]

    def check(self, declared_gpu_h: float) -> float:
        if self.cap is None:
            raise BudgetExceeded(
                f"no lab-3090 cap for milestone {self.milestone!r} in {self.caps_path}; the user must set "
                f"`milestones: {{{self.milestone}: <GPU-h>}}` there (code never sets or raises a cap)",
                remaining=0.0, declared=declared_gpu_h)
        return super().check(declared_gpu_h)


def ledger_for(gpu_model: str | None, milestone: str, runs_dir: str | Path, *,
               caps_path: str | Path = DEFAULT_LAB_CAPS_PATH, limit_gpu_h: float = DEFAULT_GPU_H_LIMIT,
               exclude_run_ids: tuple[str, ...] = ()) -> BudgetLedger:
    """The ledger a run on ``gpu_model`` must be checked against."""
    if is_lab_gpu(gpu_model):
        return LabLedger(runs_dir, milestone, caps_path, exclude_run_ids)
    return BudgetLedger(runs_dir, limit_gpu_h, exclude_run_ids)


def ledger_summary(runs_dir: str | Path, caps_path: str | Path = DEFAULT_LAB_CAPS_PATH,
                   limit_gpu_h: float = DEFAULT_GPU_H_LIMIT) -> dict:
    """Both ledgers for display (ticket 04): {"colab": {spent, limit, remaining},
    "lab": {milestone: {spent, cap, remaining}}}. A lab milestone with spend but no cap has cap/remaining None;
    capped milestones with no spend are listed too."""
    colab = BudgetLedger(runs_dir, limit_gpu_h)
    caps = load_lab_caps(caps_path)
    spent: dict[str, float] = {}
    for _, m in BudgetLedger(runs_dir, hardware="lab").manifest_paths():
        k = str(m.get("milestone"))
        spent[k] = spent.get(k, 0.0) + float(m.get("gpu_h") or 0.0)
    lab = {}
    for k in sorted(set(caps) | set(spent)):
        cap = caps.get(k)
        lab[k] = {"spent": spent.get(k, 0.0), "cap": cap,
                  "remaining": None if cap is None else cap - spent.get(k, 0.0)}
    return {"colab": {"spent": colab.spent(), "limit": colab.limit, "remaining": colab.remaining()}, "lab": lab}
