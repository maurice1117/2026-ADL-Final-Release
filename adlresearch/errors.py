"""Exception types. Every refusal the toolkit makes is a ResearchError subclass."""


class ResearchError(Exception):
    """Base class: the run must not start / continue."""


class ConfigError(ResearchError):
    """Experiment config is missing required fields or has invalid values."""

    def __init__(self, message: str, fields: list[str] | None = None):
        super().__init__(message)
        self.fields = fields or []


class ArtifactMissing(ResearchError):
    """A referenced persona / LoRA / item list does not exist on disk."""


class FrozenArtifactMismatch(ResearchError):
    """A pinned or frozen artifact's content hash differs from the recorded one."""


class HoldoutNotAllowed(ResearchError):
    """A holdout item list was referenced without explicit opt-in."""


class BudgetExceeded(ResearchError):
    """Declared GPU-h would exceed the remaining round budget."""

    def __init__(self, message: str, remaining: float, declared: float):
        super().__init__(message)
        self.remaining = remaining
        self.declared = declared
