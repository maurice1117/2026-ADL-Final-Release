"""GPU-h ledger: the sum over all run manifests is the only source of truth."""
from __future__ import annotations

import json
from pathlib import Path

from .errors import BudgetExceeded
from .manifest import MANIFEST_SCHEMA

DEFAULT_GPU_H_LIMIT = 25.0  # round-1 cap (EXPERIMENT_PLAN §6.4); configurable


class BudgetLedger:
    def __init__(self, runs_dir: str | Path, limit_gpu_h: float = DEFAULT_GPU_H_LIMIT,
                 exclude_run_ids: tuple[str, ...] = ()):
        """``exclude_run_ids``: runs left out of ``spent`` -- used when resuming a run, whose
        declared budget already covers what it has spent so far (no double counting)."""
        self.runs_dir = Path(runs_dir)
        self.limit = float(limit_gpu_h)
        self.exclude = set(exclude_run_ids)

    def manifests(self) -> list[dict]:
        return [m for _, m in self.manifest_paths()]

    def manifest_paths(self) -> list[tuple[Path, dict]]:
        """(manifest.json path, manifest) of every ledger-counted manifest."""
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
