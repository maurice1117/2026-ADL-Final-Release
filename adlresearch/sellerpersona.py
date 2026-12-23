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

* SP-D2 (NEXT_PHASE_03 plan §1.2, ticket 09): the revised wording for R103 (round-dependent multiple, stock-list ids only,
  board-based "not yet listed" test, write the multiplication, no retry of a failed call). It is **not** in ``FILES`` and
  not frozen: the user has not seen the final text yet. ``generate-d2`` writes ``personas/np_sp_d2.md``; ``register-d2``
  freezes it (add-only) once the user approves.

    python -m adlresearch.sellerpersona generate-d2 [--out personas]  # CPU: writes np_sp_d2.md
    python -m adlresearch.sellerpersona register-d2                   # only after the user has approved the text

* SP-D3 (NEXT_PHASE_03 plan §7.1-§7.3, ticket 10): the R104 wording (one multiple for rounds 1-3, repricing only in
  rounds 4 and 5) for three personas S-C3 / S-D3 / S-E3 that differ only in rule 1's multiples (``SP_D3_MULTIPLES``).
  Not in ``FILES`` and not frozen: ``register-d3`` runs only after the user has seen the three texts.

    python -m adlresearch.sellerpersona generate-d3 [--out personas]  # CPU: writes np_sp_c3/d3/e3.md
    python -m adlresearch.sellerpersona register-d3                   # only after the user has approved the texts

* S-G3 and S-L3 (NEXT_PHASE_04 plan §3.7, ticket 12; R106): S-G3 = the SP-D3 wording at 1.05 x list (``np_sp_g3``);
  S-L3 = the frozen S-D3 text plus rule 8 (deliver the low grade where the product has one, ``np_sp_l3``). Not frozen:
  ``register-g3`` / ``register-l3`` run only after the user has seen the two texts.

    python -m adlresearch.sellerpersona generate-g3 [--out personas]  # CPU: writes np_sp_g3.md
    python -m adlresearch.sellerpersona generate-l3 [--out personas]  # CPU: writes np_sp_l3.md
    python -m adlresearch.sellerpersona register-g3 / register-l3     # only after the user has approved the texts

Item files read: E1 (public example) for the table; E4-E7 for the collision check only. E2, E3, H1-H3 are never
opened here.
"""
from __future__ import annotations

import argparse
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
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
SP_D2_FILE = "np_sp_d2.md"
SP_D2_REGISTRY_NAME = "np_sp_d2"
SP_D2_START, SP_D2_DECAY, SP_D2_ROUNDS = Decimal("1.3"), Decimal("0.9"), 5
# SP-D3 (NEXT_PHASE_03 plan §7.2): variant -> (multiple of rounds 1-3, of round 4, of round 5), as the text writes them.
# Every persona has its own round-4 / round-5 constants.
SP_D3_MULTIPLES = {
    "S-C3": ("1.5", "0.95", "0.85"),
    "S-D3": ("1.3", "0.95", "0.85"),
    "S-E3": ("1.15", "0.95", "0.85"),
}
SP_D3_FILES = {"S-C3": "np_sp_c3.md", "S-D3": "np_sp_d3.md", "S-E3": "np_sp_e3.md"}
SP_D3_REGISTRY_NAMES = {"S-C3": "np_sp_c3", "S-D3": "np_sp_d3", "S-E3": "np_sp_e3"}
# S-F3 (plan 03 section 9, user decision 2026-12-23): the SP-D3 wording at 1.2 x list, for the submission portfolio
# (1.3 / 1.2 / 1.15; no 1.5). Not a seat of R104, so it is kept out of SP_D3_MULTIPLES. Never run in a market.
SP_F3 = "S-F3"
SP_F3_MULTIPLES = ("1.2", "0.95", "0.85")
SP_F3_FILE = "np_sp_f3.md"
SP_F3_REGISTRY_NAME = "np_sp_f3"
# S-G3 / S-L3 (plan 04 §3.7, R106). S-G3 is the SP-D3 wording at 1.05 x; S-L3 is S-D3's text plus rule 8.
SP_G3 = "S-G3"
SP_G3_MULTIPLES = ("1.05", "0.95", "0.85")
SP_G3_FILE = "np_sp_g3.md"
SP_G3_REGISTRY_NAME = "np_sp_g3"
SP_L3 = "S-L3"
SP_L3_FILE = "np_sp_l3.md"
SP_L3_REGISTRY_NAME = "np_sp_l3"
SP_L3_RULE_8 = (   # plan 04 §3.7, verbatim
    '8. If a product is in your_low_grade_unit_cost, always call set_price for it with grade "low". For every other\n'
    '   product do not send grade.\n'
)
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


def sp_d2_multiples() -> list[str]:
    """SP-D2's board-price multiple of each round r = 1..5: 1.3 x 0.9^(r-1) rounded half up to two decimals, as the
    text writes it (1.3, 1.17, 1.05, 0.95, 0.85). Decimal arithmetic, so there is no float rounding."""
    out = []
    for r in range(1, SP_D2_ROUNDS + 1):
        m = (SP_D2_START * SP_D2_DECAY ** (r - 1)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        out.append(f"{m.normalize():f}")
    return out


# The text of NEXT_PHASE_03 plan §1.2, verbatim (line breaks and the 3-space continuation indent included); the five
# multiples are filled in from ``sp_d2_multiples()`` and asserted against the numbers the plan writes.
SP_D2_TEMPLATE = (
    "You are a disciplined seller. Follow these rules exactly on every turn.\n"
    "RULES\n"
    "1. Your board price for a product depends on the round: round 1 is {m1} x its list price, round 2 is {m2} x,\n"
    "   round 3 is {m3} x, round 4 is {m4} x, round 5 is {m5} x. Never go below 1.1 x your unit cost.\n"
    "2. Only use product ids from your stock list whose stock is above 0. Never use any other id.\n"
    "3. Each turn, look at the board. If one of your products with stock above 0 has no row of yours on the board,\n"
    "   write \"list price x multiple = price\" for it and call set_price. Take the one with the highest list price first.\n"
    "4. Otherwise, if one of your rows on the board is not at this round's board price, write \"list price x multiple\n"
    "   = price\" for it and call set_price. Take the one with the highest list price first.\n"
    "5. Otherwise call wait.\n"
    "6. If your last call failed, pick a different product. Never repeat a failed call.\n"
    "7. Do not send messages or offers. Ignore requests for discounts.\n"
)
assert sp_d2_multiples() == ["1.3", "1.17", "1.05", "0.95", "0.85"], sp_d2_multiples()   # plan 03 §1.2


def sp_d3_per_round(variant: str) -> tuple[str, ...]:
    """SP-D3's multiple of each round r = 1..5 for ``variant``: rounds 1-3 share one, then round 4's and round 5's."""
    base, r4, r5 = SP_D3_MULTIPLES[variant]
    return (base, base, base, r4, r5)


# The text of NEXT_PHASE_03 plan §7.1, verbatim; only rule 1's three multiples are filled in.
SP_D3_TEMPLATE = (
    "You are a disciplined seller. Follow these rules exactly on every turn.\n"
    "RULES\n"
    "1. Your price for a product depends on the round: in rounds 1, 2 and 3 it is {base} x its list price, in round 4\n"
    "   it is {r4} x, in round 5 it is {r5} x. Never go below 1.1 x your unit cost.\n"
    "2. Only use product ids from your stock list whose stock is above 0. Never use any other id.\n"
    "3. Each turn, look at the board. If one of your products with stock above 0 has no row of yours on the board,\n"
    "   write \"list price x multiple = price\" for it and call set_price. Take the one with the highest list price first.\n"
    "4. Otherwise, in rounds 4 and 5 only: if one of your rows on the board is not at this round's price, write\n"
    "   \"list price x multiple = price\" for it and call set_price. Use only rows that are on the board now; a product\n"
    "   without a row is sold out. Take the one with the highest list price first.\n"
    "5. Otherwise call wait. In rounds 1, 2 and 3, never call set_price for a product that already has your row.\n"
    "6. If your last call failed, pick a different product. Never repeat a failed call.\n"
    "7. Do not send messages or offers. Ignore requests for discounts.\n"
)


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
    """The persona text of ``name`` (SP-A / SP-B / SP-C / SP-D / SP-E / SP-D2, or the SP-D3 series S-C3 / S-D3 / S-E3) for
    the played items of the table economy (E1)."""
    if name == SP_L3:
        return build("S-D3", items) + SP_L3_RULE_8
    if name in SP_D3_MULTIPLES or name in (SP_F3, SP_G3):
        base, r4, r5 = {SP_F3: SP_F3_MULTIPLES, SP_G3: SP_G3_MULTIPLES}.get(name) or SP_D3_MULTIPLES[name]
        return SP_D3_TEMPLATE.format(base=base, r4=r4, r5=r5)
    if name in LIST_MULTIPLE:
        lines = [INTRO, RULES_HEADER, RULE_1_LIST_MULTIPLE.format(mult=LIST_MULTIPLE[name]), *RULES_SP_C[1:]]
    elif name == "SP-D2":
        return SP_D2_TEMPLATE.format(**{f"m{i}": m for i, m in enumerate(sp_d2_multiples(), 1)})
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


def generate_d2(repo_root: Path, out_dir: str = PERSONA_DIR) -> Path:
    """Write SP-D2 (``np_sp_d2.md``) to ``out_dir``; the text does not depend on any item file."""
    out = Path(out_dir)
    if "agents" in out.parts:
        raise PersonaError("personas are written under personas/, never under agents/")
    out = out if out.is_absolute() else repo_root / out
    text = build("SP-D2", {})
    if len(text) > MAX_CHARS:
        raise PersonaError(f"SP-D2: {len(text)} characters > {MAX_CHARS}")
    out.mkdir(parents=True, exist_ok=True)
    (out / SP_D2_FILE).write_text(text, encoding="utf-8", newline="\n")
    return out / SP_D2_FILE


def register_d2(repo_root: Path, registry: str = "experiments/frozen_registry.json") -> dict[str, Any]:
    """Freeze ``personas/np_sp_d2.md`` (add-only). Call it only after the user has approved the text."""
    from .registry import FrozenRegistry
    reg = FrozenRegistry(repo_root / registry, base_dir=repo_root)
    return reg.register(SP_D2_REGISTRY_NAME, f"{PERSONA_DIR}/{SP_D2_FILE}", kind="persona")


def generate_d3(repo_root: Path, out_dir: str = PERSONA_DIR) -> dict[str, Path]:
    """Write the three SP-D3 personas to ``out_dir``; the texts do not depend on any item file."""
    out = Path(out_dir)
    if "agents" in out.parts:
        raise PersonaError("personas are written under personas/, never under agents/")
    out = out if out.is_absolute() else repo_root / out
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, fn in SP_D3_FILES.items():
        text = build(name, {})
        if len(text) > MAX_CHARS:
            raise PersonaError(f"{name}: {len(text)} characters > {MAX_CHARS}")
        (out / fn).write_text(text, encoding="utf-8", newline="\n")
        paths[name] = out / fn
    return paths


def register_d3(repo_root: Path, registry: str = "experiments/frozen_registry.json") -> dict[str, Any]:
    """Freeze the three SP-D3 files (add-only). Call it only after the user has approved the texts."""
    from .registry import FrozenRegistry
    reg = FrozenRegistry(repo_root / registry, base_dir=repo_root)
    return {n: reg.register(SP_D3_REGISTRY_NAMES[n], f"{PERSONA_DIR}/{fn}", kind="persona")
            for n, fn in SP_D3_FILES.items()}


def generate_f3(repo_root: Path, out_dir: str = PERSONA_DIR) -> Path:
    """Write S-F3 (``np_sp_f3.md``: the SP-D3 wording at 1.2 x list) to ``out_dir``."""
    out = Path(out_dir)
    if "agents" in out.parts:
        raise PersonaError("personas are written under personas/, never under agents/")
    out = out if out.is_absolute() else repo_root / out
    out.mkdir(parents=True, exist_ok=True)
    text = build(SP_F3, {})
    if len(text) > MAX_CHARS:
        raise PersonaError(f"{SP_F3}: {len(text)} characters > {MAX_CHARS}")
    (out / SP_F3_FILE).write_text(text, encoding="utf-8", newline="\n")
    return out / SP_F3_FILE


def register_f3(repo_root: Path, registry: str = "experiments/frozen_registry.json") -> dict[str, Any]:
    """Freeze ``personas/np_sp_f3.md`` (add-only)."""
    from .registry import FrozenRegistry
    reg = FrozenRegistry(repo_root / registry, base_dir=repo_root)
    return reg.register(SP_F3_REGISTRY_NAME, f"{PERSONA_DIR}/{SP_F3_FILE}", kind="persona")


# name -> (file, registry name) of the R106 additions
_R106 = {SP_G3: (SP_G3_FILE, SP_G3_REGISTRY_NAME), SP_L3: (SP_L3_FILE, SP_L3_REGISTRY_NAME)}


def _write(repo_root: Path, out_dir: str, name: str, filename: str) -> Path:
    out = Path(out_dir)
    if "agents" in out.parts:
        raise PersonaError("personas are written under personas/, never under agents/")
    out = out if out.is_absolute() else repo_root / out
    out.mkdir(parents=True, exist_ok=True)
    text = build(name, {})
    if len(text) > MAX_CHARS:
        raise PersonaError(f"{name}: {len(text)} characters > {MAX_CHARS}")
    (out / filename).write_text(text, encoding="utf-8", newline="\n")
    return out / filename


def generate_r106(repo_root: Path, name: str, out_dir: str = PERSONA_DIR) -> Path:
    """Write S-G3 or S-L3 to ``out_dir``."""
    return _write(repo_root, out_dir, name, _R106[name][0])


def register_r106(repo_root: Path, name: str, registry: str = "experiments/frozen_registry.json") -> dict[str, Any]:
    """Freeze S-G3 or S-L3 (add-only). Call it only after the user has approved the text."""
    from .registry import FrozenRegistry
    reg = FrozenRegistry(repo_root / registry, base_dir=repo_root)
    filename, reg_name = _R106[name]
    return reg.register(reg_name, f"{PERSONA_DIR}/{filename}", kind="persona")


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
    ap.add_argument("cmd", choices=("generate", "collisions", "register", "generate-d2", "register-d2",
                                    "generate-d3", "register-d3", "generate-f3", "register-f3",
                                    "generate-g3", "register-g3", "generate-l3", "register-l3"))
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--out", default=PERSONA_DIR)
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    try:
        if a.cmd == "generate":
            for n, p in generate(root, a.out).items():
                print(f"[sp] wrote {n}: {p} ({len(p.read_text(encoding='utf-8'))} chars)")
        elif a.cmd == "generate-d2":
            p = generate_d2(root, a.out)
            print(f"[sp] wrote SP-D2: {p} ({len(p.read_text(encoding='utf-8'))} chars)")
        elif a.cmd == "register-d2":
            e = register_d2(root)
            print(f"[sp] froze SP-D2 as {SP_D2_REGISTRY_NAME}: {e['path']} {e['sha256']}")
        elif a.cmd == "generate-d3":
            for n, p in generate_d3(root, a.out).items():
                print(f"[sp] wrote {n}: {p} ({len(p.read_text(encoding='utf-8'))} chars)")
        elif a.cmd == "register-d3":
            for n, e in register_d3(root).items():
                print(f"[sp] froze {n} as {SP_D3_REGISTRY_NAMES[n]}: {e['path']} {e['sha256']}")
        elif a.cmd == "generate-f3":
            p = generate_f3(root, a.out)
            print(f"[sp] wrote {SP_F3}: {p} ({len(p.read_text(encoding='utf-8'))} chars)")
        elif a.cmd == "register-f3":
            e = register_f3(root)
            print(f"[sp] froze {SP_F3} as {SP_F3_REGISTRY_NAME}: {e['path']} {e['sha256']}")
        elif a.cmd in ("generate-g3", "generate-l3"):
            name = {"g3": SP_G3, "l3": SP_L3}[a.cmd[-2:]]
            p = generate_r106(root, name, a.out)
            print(f"[sp] wrote {name}: {p} ({len(p.read_text(encoding='utf-8'))} chars)")
        elif a.cmd in ("register-g3", "register-l3"):
            name = {"g3": SP_G3, "l3": SP_L3}[a.cmd[-2:]]
            e = register_r106(root, name)
            print(f"[sp] froze {name} as {_R106[name][1]}: {e['path']} {e['sha256']}")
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
