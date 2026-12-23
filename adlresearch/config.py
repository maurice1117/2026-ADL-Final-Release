"""Experiment config: one YAML per Run ID, with the AGENTS.md #4 fields required."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator, model_serializer,
                      model_validator)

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
    # Seat (owner) name in the market; default = ``name``. Matched-market sets (R045) give every
    # condition the same seat names, so agent ids -- which the engine sorts, shuffles and shows to
    # other agents -- do not differ between conditions; ``name`` stays the persona label.
    seat_name: Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9]*$")] | None = None
    # Whether the seat's ``agent.yaml`` says ``reasoning: true`` (thinking on). Default false = what every config written
    # before the field produced; materialize writes the same file for it (R103 is the first to set true).
    reasoning: bool = False

    @model_serializer(mode="wrap")
    def _omit_default_reasoning(self, handler):
        """``reasoning: false`` is left out of the dump, so configs written before the field keep their dump, their
        manifest ``config`` and their config hash."""
        d = handler(self)
        if d.get("reasoning") is False:
            d.pop("reasoning")
        return d


class BuyerGroup(BaseModel):
    """Buyer seats of one kind that play next to the sellers under test (``buyer_mix``); they are not under test."""
    model_config = ConfigDict(extra="forbid")
    name: NonEmpty
    seat_name: Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9]*$")]
    lora_ref: ArtifactRef
    persona_ref: ArtifactRef
    replicas: int = Field(ge=1)


class BuyerMix(BaseModel):
    """Who fills the 10 buyer seats of a Phase 1 seller market instead of "10 TA buyers": ``ta_buyers`` TA buyer seats plus
    the given student buyer groups (R106, NEXT_PHASE_04 §3.5)."""
    model_config = ConfigDict(extra="forbid")
    ta_buyers: int = Field(ge=1)
    groups: Annotated[list[BuyerGroup], Field(min_length=1)]


BUYER_SEATS = 10                  # buyers per market (configs/economy.yaml)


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
    # Optional override of the economy copy's ``ta_anchors`` (None = the base economy's value, today's behaviour).
    # False: no TA seller anchors play among the students (R096 needs 5 student sellers alone in a market).
    ta_anchors: bool | None = None
    # Optional buyer composition of a Phase 1 seller market (None = 10 TA buyers, today's behaviour).
    buyer_mix: BuyerMix | None = None

    def model_dump(self, *args, **kwargs):
        """An unset ``ta_anchors`` / ``buyer_mix`` is left out, so configs written before the field keep their dump and hash."""
        d = super().model_dump(*args, **kwargs)
        for k in ("ta_anchors", "buyer_mix"):
            if d.get(k) is None:
                d.pop(k, None)
        return d

    @field_validator("variables", "metrics", mode="before")
    @classmethod
    def _wrap(cls, v):
        return _listish(v)

    @model_validator(mode="after")
    def _buyer_mix_rules(self):
        mix = self.buyer_mix
        if mix is None:
            return self
        if self.role != "seller" or self.phase != 1:
            raise ValueError("buyer_mix is only for a Phase 1 seller config")
        total = mix.ta_buyers + sum(g.replicas for g in mix.groups)
        if total != BUYER_SEATS:
            raise ValueError(f"buyer_mix fills {total} buyer seats, a market has {BUYER_SEATS}")
        for what, taken, new in (("name", [v.name for v in self.variants], [g.name for g in mix.groups]),
                                 ("seat name", [v.seat_name or v.name for v in self.variants],
                                  [g.seat_name for g in mix.groups])):
            both = taken + new
            dupes = sorted({n for n in both if both.count(n) > 1})
            if dupes:
                raise ValueError(f"duplicate {what}s between variants and buyer_mix: {dupes}")
        if any(g.seat_name.lower() == "ta" for g in mix.groups):
            raise ValueError("buyer_mix seat name 'ta' is reserved for the TA buyers")
        return self

    @model_validator(mode="after")
    def _unique_variants(self):
        names = [v.name for v in self.variants]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate variant names: {dupes}")
        seats = [v.seat_name or v.name for v in self.variants]
        dupes = sorted({n for n in seats if seats.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate seat names: {dupes}")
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
    """Hash of the validated content: insensitive to YAML formatting and comments. An unset
    ``seat_name`` is left out, so configs written before that field keep their hash."""
    data = cfg.model_dump(mode="json")
    for v in data["variants"]:
        if v.get("seat_name") is None:
            v.pop("seat_name", None)
    return hash_obj(data)
