"""Local research toolkit for the ADL 2026 final project (not part of the submission).

Independent of ``adlmarket``: it never imports or modifies the TA engine.
Public surface (see the ticket-01 comments for details)::

    from adlresearch import (
        load_config, config_hash, hash_path, write_manifest,
        BudgetLedger, FrozenRegistry, check_launch,
    )
"""
from .budget import DEFAULT_GPU_H_LIMIT, BudgetLedger
from .config import ArtifactRef, ExperimentConfig, Variant, config_hash, load_config
from .errors import (
    ArtifactMissing,
    BudgetExceeded,
    ConfigError,
    FrozenArtifactMismatch,
    HoldoutNotAllowed,
    ResearchError,
)
from .hashing import hash_bytes, hash_dir, hash_file, hash_obj, hash_path
from .launch import LaunchPlan, check_launch
from .manifest import build_manifest, write_manifest
from .registry import FrozenRegistry

__all__ = [
    "DEFAULT_GPU_H_LIMIT", "BudgetLedger",
    "ArtifactRef", "ExperimentConfig", "Variant", "config_hash", "load_config",
    "ArtifactMissing", "BudgetExceeded", "ConfigError", "FrozenArtifactMismatch",
    "HoldoutNotAllowed", "ResearchError",
    "hash_bytes", "hash_dir", "hash_file", "hash_obj", "hash_path",
    "LaunchPlan", "check_launch", "build_manifest", "write_manifest", "FrozenRegistry",
]
