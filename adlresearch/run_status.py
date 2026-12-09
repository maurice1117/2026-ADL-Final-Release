"""Run state from artifacts only (Phase A ticket 03).

``run_status(run_id, experiments_dir=..., runs_dir=..., now=...)`` is a pure function: it reads the
experiment config names and the run manifests, the injected ``now`` is the only clock, and it never
writes. It understands both manifest shapes (market evaluation = ``materialize``, SFT =
``sft_run``); both carry ``status``, ``sessions`` and a ``written_at`` that is rewritten on every
heartbeat. GPU-h is summed over the run's manifests exactly like ``BudgetLedger.spent``.

States
------
pending      experiments/ has a config for the run, no manifest yet
running      manifest status running and the heartbeat is fresh (<= 3 x heartbeat interval)
interrupted  status interrupted, or last exit code 130, or running/lost with a stale heartbeat
             (a ``lost`` manifest is never trusted as running)
failed       status failed
completed    status completed; a mock run (status "mock") is completed with ``mock=True`` and is NOT a
             real result (``RunStatus.real_result`` is False)
not_found    no config and no manifest
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .budget import BudgetLedger
from .materialize import HEARTBEAT_S

STALE_FACTOR = 3
STATES = ("pending", "running", "interrupted", "failed", "completed", "not_found")
INTERRUPTED_EXIT = 130


@dataclass(frozen=True)
class RunStatus:
    run_id: str
    state: str
    reason: str
    mock: bool = False
    kind: str | None = None                 # "sft" for SFT manifests, else None (market eval)
    gpu_h: float = 0.0
    wall_time_s: float = 0.0
    sessions: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    last_heartbeat: str | None = None
    manifest_dir: str | None = None

    @property
    def real_result(self) -> bool:
        return self.state == "completed" and not self.mock


def _parse_time(s: Any) -> datetime | None:
    if not isinstance(s, str) or not s:
        return None
    try:
        t = datetime.fromisoformat(s)
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _has_config(run_id: str, experiments_dir: Path) -> bool:
    if not experiments_dir.is_dir():
        return False
    for p in sorted(experiments_dir.glob("*.y*ml")):
        if p.stem == run_id or p.stem.startswith(run_id + "_"):
            return True
        try:
            d = yaml.safe_load(p.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(d, dict) and d.get("run_id") == run_id:
            return True
    return False


def _heartbeat(m: dict) -> str | None:
    if m.get("written_at"):
        return m["written_at"]
    ends = [s.get("ended_at") for s in m.get("sessions") or [] if s.get("ended_at")]
    return ends[-1] if ends else None


def run_status(run_id: str, *, experiments_dir: str | Path, runs_dir: str | Path, now: datetime,
               heartbeat_s: float = HEARTBEAT_S) -> RunStatus:
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    found = [(p, m) for p, m in BudgetLedger(runs_dir).manifest_paths() if m.get("run_id") == run_id]
    mine = [m for _, m in found]
    if not mine:
        if _has_config(run_id, Path(experiments_dir)):
            return RunStatus(run_id, "pending", "config in experiments/, no manifest yet")
        return RunStatus(run_id, "not_found", "no config in experiments/ and no manifest")

    path, m = max(found, key=lambda pm: str(pm[1].get("written_at") or ""))
    common = dict(
        manifest_dir=str(path.parent),
        kind=m.get("kind"), gpu_h=sum(float(x.get("gpu_h") or 0.0) for x in mine),
        wall_time_s=sum(float(x.get("wall_time_s") or 0.0) for x in mine),
        sessions=tuple(m.get("sessions") or ()), last_heartbeat=_heartbeat(m))
    sessions = list(common["sessions"])
    last_exit = sessions[-1].get("exit_code") if sessions else None
    status = m.get("status")

    def make(state: str, reason: str, mock: bool = False) -> RunStatus:
        return RunStatus(run_id, state, reason, mock=mock, **common)

    if status == "mock":
        return make("completed", "mock run (status mock): not a real result", mock=True)
    if status == "completed":
        return make("completed", "manifest status completed")
    if status == "interrupted":
        return make("interrupted", "manifest status interrupted")
    if status == "failed":
        if last_exit == INTERRUPTED_EXIT:
            return make("interrupted", f"status failed but last exit code {INTERRUPTED_EXIT} (Ctrl-C)")
        return make("failed", "manifest status failed")
    if status in ("running", "lost"):
        if last_exit == INTERRUPTED_EXIT:
            return make("interrupted", f"last exit code {INTERRUPTED_EXIT}")
        if status == "lost":
            return make("interrupted", "manifest status lost (writer died)")
        beat = _parse_time(common["last_heartbeat"])
        if beat is None:
            return make("interrupted", "status running but no readable heartbeat")
        age = (now - beat).total_seconds()
        limit = STALE_FACTOR * heartbeat_s
        if age > limit:
            return make("interrupted", f"heartbeat {age:.0f}s old > {limit:.0f}s ({STALE_FACTOR} x interval)")
        return make("running", f"heartbeat {max(age, 0):.0f}s old <= {limit:.0f}s")
    return make("failed", f"unknown manifest status {status!r}")
