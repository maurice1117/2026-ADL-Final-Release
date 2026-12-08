"""Run manifest: everything needed to trace a number back to code, data and hardware."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .config import ExperimentConfig, config_hash

MANIFEST_SCHEMA = "adlresearch.manifest/1"
TRACKED_PACKAGES = ("adlmarket", "adlresearch", "vllm", "torch", "transformers", "peft", "trl",
                    "datasets", "accelerate", "safetensors", "pydantic", "pyyaml")


def git_state(repo_dir: str | Path) -> dict:
    """{'commit': sha|None, 'dirty': bool}. Untracked files count as dirty."""
    def run(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(repo_dir), *args], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout if r.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {
        "commit": commit.strip() if commit else None,
        "dirty": bool(status.strip()) if status is not None else True,  # unknown => treat as dirty
    }


def package_versions() -> dict:
    out = {"python": platform.python_version()}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def detect_gpu() -> str | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [l.strip() for l in r.stdout.splitlines() if l.strip()] if r.returncode == 0 else []
    return lines[0] if lines else None


def build_manifest(
    cfg: ExperimentConfig,
    *,
    repo_dir: str | Path = ".",
    artifact_hashes: dict[str, dict] | None = None,
    wall_time_s: float = 0.0,
    gpu_h: float = 0.0,
    gpu_model: str | None = None,
    extra_hashes: dict[str, str] | None = None,
    status: str = "completed",
    started_at: str | None = None,
) -> dict:
    """``artifact_hashes``: {label: {"path":..., "sha256":...}} (see LaunchPlan.artifacts).
    ``extra_hashes``: e.g. {"data_hash": ...} for training runs."""
    git = git_state(repo_dir)
    return {
        "schema": MANIFEST_SCHEMA,
        "run_id": cfg.run_id,
        "milestone": cfg.milestone,
        "role": cfg.role,
        "phase": cfg.phase,
        "status": status,
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "config_hash": config_hash(cfg),
        "config": cfg.model_dump(mode="json"),
        "artifact_hashes": artifact_hashes or {},
        "extra_hashes": extra_hashes or {},
        "seeds": {"seed": cfg.seed},
        "package_versions": package_versions(),
        "gpu_model": gpu_model,
        "wall_time_s": float(wall_time_s),
        "gpu_h": float(gpu_h),
        "started_at": started_at,
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def write_manifest(run_dir: str | Path, manifest: dict) -> Path:
    d = Path(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "manifest.json"
    p.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return p
