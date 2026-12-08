"""Report whether Qwen3.5's linear-attention fast path is available (without importing torch
unless a model module is passed)."""
from __future__ import annotations

import importlib
import importlib.util
from importlib import metadata


def _version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def kernel_status(model=None) -> dict:
    """{'flash_linear_attention': ver|None, 'causal_conv1d': ver|None, 'fast_path': bool|None,
    'fla_importable': bool, 'conv1d_importable': bool}.

    fast_path = the flag the transformers modeling file itself computes (`is_fast_path_available`),
    read from the loaded model's module when given; None when it cannot be determined."""
    st = {
        "flash_linear_attention": _version("flash-linear-attention"),
        "causal_conv1d": _version("causal-conv1d"),
        "fla_importable": importlib.util.find_spec("fla") is not None,
        "conv1d_importable": importlib.util.find_spec("causal_conv1d") is not None,
        "fast_path": None,
    }
    if model is not None:
        mod = importlib.import_module(type(model).__module__)
        for name in ("is_fast_path_available", "is_flash_linear_attention_available"):
            if hasattr(mod, name):
                v = getattr(mod, name)
                st["fast_path"] = bool(v() if callable(v) else v)
                st["fast_path_flag"] = name
                break
    st["enabled"] = bool(st["fast_path"]) if st["fast_path"] is not None else (
        st["fla_importable"] and st["conv1d_importable"])
    return st
