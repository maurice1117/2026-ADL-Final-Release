"""Experiment config: one YAML per Run ID, with the AGENTS.md #4 fields required."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator, model_validator

from .errors import ConfigError
from .hashing import hash_obj

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

REQUIRED_FIELDS = (
    "run_id", "milestone", "hypothesis", "baseline", "variables", "metrics",
    "compute_budget_gpu_h", "success_criteria", "role", "phase", "item_list",
    "rotate", "seed", "variants",
)


class ArtifactRef(BaseModel):
    """Reference to a file/dir by path or registry name; optionally pinned by hash.

    YAML shorthand: a bare string is ``{path: <string>}``.
    """

    model_config = ConfigDict(extra="forbid")
    path: NonEmpty
    sha256: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _shorthand(cls, v):
        return {"path": v} if isinstance(v, str) else v

    @field_validator("sha256")
    @classmethod
    def _prefix(cls, v):
        if v is not None and not v.startswith("sha256:"):
            raise ValueError("sha256 pin must look like 'sha256:<hex>'")
        return v


class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: NonEmpty
    lora_ref: ArtifactRef
    persona_ref: ArtifactRef
    replicas: int = Field(ge=1)


def _listish(v):
    return [v] if isinstance(v, str) else v


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: Annotated[str, StringConstraints(pattern=r"^R\d{3}[a-z]?$")]
    milestone: NonEmpty
    hypothesis: NonEmpty
    baseline: NonEmpty
    variables: Annotated[list[NonEmpty], Field(min_length=1)]
    metrics: Annotated[list[NonEmpty], Field(min_length=1)]
    compute_budget_gpu_h: float = Field(ge=0)
    success_criteria: NonEmpty
    role: Literal["seller", "buyer"]
    phase: Literal[1, 2]
    item_list: ArtifactRef
    rotate: bool
    seed: int
    variants: Annotated[list[Variant], Field(min_length=1)]
    # explicit opt-in required to use a holdout item list (AGENTS.md #10)
    allow_holdout: bool = False

    @field_validator("variables", "metrics", mode="before")
    @classmethod
    def _wrap(cls, v):
        return _listish(v)

    @model_validator(mode="after")
    def _unique_variants(self):
        names = [v.name for v in self.variants]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate variant names: {dupes}")
        return self


def _format_errors(e: ValidationError) -> tuple[str, list[str]]:
    fields, lines = [], []
    for err in e.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        fields.append(loc)
        lines.append(f"  - {loc}: {err['msg']}")
    return "invalid experiment config:\n" + "\n".join(lines), fields


def parse_config(data: dict) -> ExperimentConfig:
    if not isinstance(data, dict):
        raise ConfigError("experiment config must be a YAML mapping")
    try:
        return ExperimentConfig.model_validate(data)
    except ValidationError as e:
        msg, fields = _format_errors(e)
        raise ConfigError(msg, fields) from None


def load_config(path: str | Path) -> ExperimentConfig:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: YAML parse error: {e}") from None
    return parse_config(data)


def config_hash(cfg: ExperimentConfig) -> str:
    """Hash of the validated content: insensitive to YAML formatting and comments."""
    return hash_obj(cfg.model_dump(mode="json"))
