"""Guards against the silent WSL slowdown seen in R082 (2026-12-13).

On the lab machine (Windows + WSL) a CUDA allocation that does not fit in the 3090's dedicated
memory is not refused: the driver backs it with shared system memory ("sysmem fallback") and every
later step runs ~17x slower (R082 smoke: ~1,400 tok/s for 14 steps, then ~80 tok/s for good, with
reserved memory 24.2-24.5 GiB on a 24.0 GiB card).  Two engineering measures, neither of which
changes the training numbers:

* `set_alloc_conf` turns on PyTorch's expandable segments (less fragmentation, so reserved memory
  stays close to allocated memory).  It must run before torch initialises CUDA.
* `ThroughputGuard` stops a run whose step speed falls far below its own early steps, so a slowdown
  costs minutes instead of the milestone's GPU-h.  The step that tripped it finished normally;
  train.py checkpoints it, and re-running the same command resumes in a fresh process.

Pure Python (no torch) so it is unit-tested on CPU.
"""
from __future__ import annotations

import os
import statistics

ALLOC_CONF = "expandable_segments:True"
REF_STEPS = 5          # the reference speed is the median of the first REF_STEPS steps
SLOW_RATIO = 0.3       # a step slower than SLOW_RATIO x reference trips the guard


def set_alloc_conf(environ=None) -> str:
    """Set PYTORCH_CUDA_ALLOC_CONF unless the caller already chose one; return the value in force."""
    env = os.environ if environ is None else environ
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", ALLOC_CONF)
    return env["PYTORCH_CUDA_ALLOC_CONF"]


class Slowdown(RuntimeError):
    """Step throughput fell below SLOW_RATIO x the run's own reference speed."""


class ThroughputGuard:
    def __init__(self, ref: float | None = None, ref_steps: int = REF_STEPS, ratio: float = SLOW_RATIO):
        if ref_steps < 1 or not 0 < ratio < 1:
            raise ValueError("ref_steps >= 1 and 0 < ratio < 1")
        self.ref, self.ref_steps, self.ratio = ref, ref_steps, ratio
        self._early: list[float] = []

    def observe(self, tok_per_s: float) -> str | None:
        """Feed one step's tok/s.  Returns a message when the step is too slow, else None.
        Until the reference exists the first `ref_steps` steps only build it."""
        if self.ref is None:
            self._early.append(float(tok_per_s))
            if len(self._early) == self.ref_steps:
                self.ref = statistics.median(self._early)
            return None
        if tok_per_s < self.ratio * self.ref:
            return (f"step speed {tok_per_s:.0f} tok/s < {self.ratio:g} x reference {self.ref:.0f} tok/s "
                    "(likely CUDA memory spilling to system memory on WSL)")
        return None
