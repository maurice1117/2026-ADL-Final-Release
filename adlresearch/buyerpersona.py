"""NEXT_PHASE_04 plan §3.7 / ticket 12: the R105 buyer persona B-S (``personas/np_bp_s.md``): the official
``agents/example_student/buyer/persona_1.md`` sentence plus one rule about listings with one unit left. Not frozen:
``register`` runs only after the user has seen the text.

    python -m adlresearch.buyerpersona generate [--out personas]     # CPU: writes np_bp_s.md
    python -m adlresearch.buyerpersona register                      # only after the user has approved the text
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

from .errors import ResearchError

PERSONA_DIR = "personas"
OFFICIAL_PATH = "agents/example_student/buyer/persona_1.md"
BS_FILE = "np_bp_s.md"
BS_REGISTRY_NAME = "np_bp_s"
MAX_CHARS = 8000
# plan 04 §3.7, verbatim
BS_TEXT = (
    "You are a careful buyer: compare sellers and buy only below what an item is worth to you. When two or more "
    "listings are worth buying, prefer one whose in_stock is 2 or more: a listing with 1 unit left is often gone "
    "before your purchase goes through.\n"
)


class BuyerPersonaError(ResearchError):
    pass


def generate(repo_root: Path, out_dir: str = PERSONA_DIR) -> Path:
    """Write B-S to ``out_dir`` (never under agents/); the official sentence must still open the text."""
    out = Path(out_dir)
    if "agents" in out.parts:
        raise BuyerPersonaError("personas are written under personas/, never under agents/")
    official = (repo_root / OFFICIAL_PATH).read_text(encoding="utf-8").strip()
    if not BS_TEXT.startswith(official + " "):
        raise BuyerPersonaError(f"B-S must start with the official sentence of {OFFICIAL_PATH}")
    if len(BS_TEXT) > MAX_CHARS:
        raise BuyerPersonaError(f"B-S: {len(BS_TEXT)} characters > {MAX_CHARS}")
    out = out if out.is_absolute() else repo_root / out
    out.mkdir(parents=True, exist_ok=True)
    (out / BS_FILE).write_text(BS_TEXT, encoding="utf-8", newline="\n")
    return out / BS_FILE


def register(repo_root: Path, registry: str = "experiments/frozen_registry.json") -> dict[str, Any]:
    """Freeze ``personas/np_bp_s.md`` (add-only). Call it only after the user has approved the text."""
    from .registry import FrozenRegistry
    reg = FrozenRegistry(repo_root / registry, base_dir=repo_root)
    return reg.register(BS_REGISTRY_NAME, f"{PERSONA_DIR}/{BS_FILE}", kind="persona")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("generate", "register"))
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--out", default=PERSONA_DIR)
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    try:
        if a.cmd == "generate":
            p = generate(root, a.out)
            print(f"[bp] wrote B-S: {p} ({len(p.read_text(encoding='utf-8'))} chars)")
        else:
            e = register(root)
            print(f"[bp] froze B-S as {BS_REGISTRY_NAME}: {e['path']} {e['sha256']}")
        return 0
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
