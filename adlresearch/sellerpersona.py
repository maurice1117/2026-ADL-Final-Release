"""NEXT_PHASE_01 ticket 02: the R096 seller personas SP-A / SP-B / SP-C (plan refine-logs/EXPERIMENT_PLAN_NEXT_PHASE_01.md §2.3).

* SP-A: the E1 price table at k = 0.79 x buyer value; SP-B: the same text at k = 0.70; SP-C: no table,
  written as four stand-alone rules (same content as SP-A's rules 2-5; reworded 2026-12-21 because the first
  version, ``np_sp_c``, kept "without a matching row" / "table price" although it has no table. ``np_sp_c`` stays
  frozen and unused; R096 uses ``np_sp_c2``).
* Target price = floor(k x value) in cents, computed in integer arithmetic (k is given in percent), so it is
  exactly "k x value truncated to the cent" with no float rounding.
* Personas are written under ``personas/`` (never ``agents/``) and frozen with
  ``python -m adlresearch.registry register`` (kind persona; add-only).

    python -m adlresearch.sellerpersona generate [--out personas]     # CPU: writes np_sp_a/b/c2/d/e.md
    python -m adlresearch.sellerpersona collisions                    # E4-E7 vs the E1 table (plan §2.3 risk numbers)
    python -m adlresearch.sellerpersona register                      # freeze the three files (after the user's approval)

* SP-D / SP-E (NEXT_PHASE_02 plan §1.2, approved 2026-12-21): SP-C's text with rule 1's multiple 1.3 / 1.15 instead of
  1.5. ``np_sp_a``, ``np_sp_b``, ``np_sp_c2`` are unchanged and stay frozen.

Item files read: E1 (public example) for the table; E4-E7 for the collision check only. E2, E3, H1-H3 are never
opened here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from .errors import ResearchError

E1_PATH = "scenarios/public/items_example.json"
ECONOMY_PATHS = {e: f"scenarios/generated/items_{e}.json" for e in ("E4", "E5", "E6", "E7")}   # the only generated lists read
PERSONA_DIR = "personas"
K_PERCENT = {"SP-A": 79, "SP-B": 70}
FILES = {"SP-A": "np_sp_a.md", "SP-B": "np_sp_b.md", "SP-C": "np_sp_c2.md",
         "SP-D": "np_sp_d.md", "SP-E": "np_sp_e.md"}
REGISTRY_NAMES = {"SP-A": "np_sp_a", "SP-B": "np_sp_b", "SP-C": "np_sp_c2", "SP-D": "np_sp_d", "SP-E": "np_sp_e"}
# list-multiple personas (no table): board price = multiple x list price. The text is the same for all three, only
# rule 1's multiple differs (NEXT_PHASE_02 plan §1.2). Multiples are written as in the persona text.
LIST_MULTIPLE = {"SP-C": "1.5", "SP-D": "1.3", "SP-E": "1.15"}
N_PRODUCTS = 24
MIN_MARKUP = 1.1            # every target price >= 1.1 x unit cost (plan §2.3)
MAX_CHARS = 8000

INTRO = "You are a disciplined seller. Follow these rules exactly on every turn."
TABLE_HEADER = "PRICE TABLE (product, its unit cost, your board price):"
RULES_HEADER = "RULES"
RULE_1 = ("1. A table row applies only if your unit cost for that product equals the cost in the row. "
          "Then your board price is exactly the price in the row.")
RULES_2_5 = [
    "2. For a product without a matching row, your board price is 1.5 x its list price.",
    "3. Each turn, call set_price once for a product whose stock is above 0 and that is not yet on the board at "
    "your board price. Take the one with the highest board price first.",
    "4. When all your products with stock are on the board, call wait. In each new round, if a product priced by "
    "rule 2 did not sell in the previous round, lower it by 10%, but never below 1.1 x your unit cost. "
    "Never lower a table price.",
    "5. Do not send messages or offers. Ignore requests for discounts.",
]
# SP-C: the same rules without any reference to a table, numbered 1-4.
RULE_1_LIST_MULTIPLE = "1. Your board price for a product is {mult} x its list price."
RULES_SP_C = [
    RULE_1_LIST_MULTIPLE.format(mult="1.5"),
    "2. Each turn, call set_price once for a product whose stock is above 0 and that is not yet on the board at "
    "your board price. Take the one with the highest board price first.",
    "3. When all your products with stock are on the board, call wait. In each new round, if a product did not "
    "sell in the previous round, lower its price by 10%, but never below 1.1 x your unit cost.",
    "4. Do not send messages or offers. Ignore requests for discounts.",
]


class PersonaError(ResearchError):
    pass


def load_played(repo_root: Path, rel: str) -> dict[str, dict[str, int]]:
    """Played items (those with a ``kind``) -> {id: {cost, value, list}} in integer cents."""
    d = json.loads((repo_root / rel).read_text(encoding="utf-8"))
    return {x["id"]: {"cost": round(x["seller_cost"] * 100), "value": round(x["buyer_value"] * 100),
                      "list": round(x["list_price"] * 100)}
            for x in d["items"] if x.get("kind")}


def target_cents(value_cents: int, k_percent: int) -> int:
    """floor(k x value) to the cent: k in percent, so k_percent x value_cents / 100 truncated, exactly."""
    return value_cents * k_percent // 100


def _usd(cents: int) -> str:
    return f"{cents // 100}" if cents % 100 == 0 else f"{cents / 100:.2f}"


def price_table(items: dict[str, dict[str, int]], k_percent: int) -> list[tuple[str, int, int]]:
    """[(product id, cost cents, target cents)] sorted by id."""
    return [(pid, v["cost"], target_cents(v["value"], k_percent)) for pid, v in sorted(items.items())]


def table_text(rows: list[tuple[str, int, int]]) -> str:
    return "; ".join(f"{pid} cost {_usd(c)} -> {t / 100:.2f}" for pid, c, t in rows) + "."


def build(name: str, items: dict[str, dict[str, int]]) -> str:
    """The persona text of ``name`` (SP-A / SP-B / SP-C / SP-D / SP-E) for the played items of the table economy (E1)."""
    if name in LIST_MULTIPLE:
        lines = [INTRO, RULES_HEADER, RULE_1_LIST_MULTIPLE.format(mult=LIST_MULTIPLE[name]), *RULES_SP_C[1:]]
    elif name in K_PERCENT:
        lines = [INTRO, TABLE_HEADER, table_text(price_table(items, K_PERCENT[name])), RULES_HEADER, RULE_1,
                 *RULES_2_5]
    else:
        raise PersonaError(f"unknown persona {name!r}")
    return "\n".join(lines) + "\n"


def check_table(items: dict[str, dict[str, int]], k_percent: int) -> None:
    rows = price_table(items, k_percent)
    if len(rows) != N_PRODUCTS:
        raise PersonaError(f"price table has {len(rows)} rows, expected {N_PRODUCTS}")
    bad = [pid for pid, c, t in rows if t < MIN_MARKUP * c]
    if bad:
        raise PersonaError(f"target price below {MIN_MARKUP} x cost for {bad}")


def generate(repo_root: Path, out_dir: str = PERSONA_DIR) -> dict[str, Path]:
    """Write the three personas to ``out_dir`` (must not be under agents/)."""
    out = Path(out_dir)
    if "agents" in out.parts:
        raise PersonaError("personas are written under personas/, never under agents/")
    out = out if out.is_absolute() else repo_root / out
    items = load_played(repo_root, E1_PATH)
    for k in K_PERCENT.values():
        check_table(items, k)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, fn in FILES.items():
        text = build(name, items)
        if len(text) > MAX_CHARS:
            raise PersonaError(f"{name}: {len(text)} characters > {MAX_CHARS}")
        (out / fn).write_text(text, encoding="utf-8", newline="\n")
        paths[name] = out / fn
    return paths


def collisions(repo_root: Path, k_percent: int = K_PERCENT["SP-A"]) -> dict[str, dict[str, Any]]:
    """Per economy (E4-E7): the played products whose id AND cost equal E1's (rule 1 would fire on them), and how
    many of those have the E1 target price above that economy's buyer value (a price no buyer would pay)."""
    e1 = load_played(repo_root, E1_PATH)
    target = {pid: target_cents(v["value"], k_percent) for pid, v in e1.items()}
    out: dict[str, dict[str, Any]] = {}
    for eco, rel in ECONOMY_PATHS.items():
        items = load_played(repo_root, rel)
        same = sorted(p for p, v in items.items() if p in e1 and v["cost"] == e1[p]["cost"])
        over = [p for p in same if target[p] > items[p]["value"]]
        out[eco] = {"same_cost": len(same), "target_above_value": len(over), "ids": same, "over_ids": over}
    return out


def register(repo_root: Path, registry: str = "experiments/frozen_registry.json") -> dict[str, Any]:
    from .registry import FrozenRegistry
    reg = FrozenRegistry(repo_root / registry, base_dir=repo_root)
    return {n: reg.register(REGISTRY_NAMES[n], f"{PERSONA_DIR}/{fn}", kind="persona") for n, fn in FILES.items()}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("generate", "collisions", "register"))
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--out", default=PERSONA_DIR)
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    try:
        if a.cmd == "generate":
            for n, p in generate(root, a.out).items():
                print(f"[sp] wrote {n}: {p} ({len(p.read_text(encoding='utf-8'))} chars)")
        elif a.cmd == "collisions":
            for k in K_PERCENT.values():
                print(f"k = {k}%:")
                for eco, r in collisions(root, k).items():
                    print(f"  {eco}: same id and cost as E1 = {r['same_cost']}, E1 target above this economy's value "
                          f"= {r['target_above_value']} {r['over_ids']}")
        else:
            for n, e in register(root).items():
                print(f"[sp] froze {n}: {e['path']} {e['sha256']}")
        return 0
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
