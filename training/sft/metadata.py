"""Sidecar metadata written next to the exported adapter (never inside the adapter folder)."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "adlsft.metadata/1"
REQUIRED_FIELDS = (
    "schema", "role", "mode", "data_hash", "config_hash", "git_commit", "steps", "val_loss",
    "hardware", "wall_time_s", "safetensors_sha256", "gpu_h", "peak_mem_gb", "tokens_per_s",
    "kernels", "config", "data_files", "adapter_check",
)


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def git_commit(repo_dir) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() or None if r.returncode == 0 else None


def hardware_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(gpu=p.name, gpu_count=torch.cuda.device_count(),
                        gpu_mem_gb=round(p.total_memory / 2**30, 1))
    except ImportError:
        pass
    from importlib import metadata
    for pkg in ("transformers", "peft", "accelerate", "safetensors", "flash-linear-attention",
                "causal-conv1d"):
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return info


def build_metadata(*, role, mode, data_hash, config_hash, git, steps, val_loss, hardware,
                   wall_time_s, safetensors_sha256, peak_mem_gb, tokens_per_s, kernels, config,
                   data_files, adapter_check, gpu_count=1, extra=None) -> dict:
    md = {
        "schema": SCHEMA, "role": role, "mode": mode, "data_hash": data_hash,
        "config_hash": config_hash, "git_commit": git, "steps": steps, "val_loss": val_loss,
        "hardware": hardware, "wall_time_s": float(wall_time_s),
        "gpu_h": float(wall_time_s) / 3600.0 * gpu_count,
        "safetensors_sha256": safetensors_sha256, "peak_mem_gb": peak_mem_gb,
        "tokens_per_s": tokens_per_s, "kernels": kernels, "config": config,
        "data_files": data_files, "adapter_check": adapter_check,
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    md.update(extra or {})
    return md


def write_metadata(out_dir, md: dict) -> Path:
    missing = [k for k in REQUIRED_FIELDS if k not in md]
    if missing:
        raise ValueError(f"metadata is missing fields: {missing}")
    p = Path(out_dir) / "metadata.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(md, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return p
