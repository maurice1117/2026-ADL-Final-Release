"""NEXT_PHASE_01 ticket 02: seller persona generator (SP-A / SP-B / SP-C) and the E4-E7 collision check.

Expected prices are computed in the tests from E1's own cost / value fields with Decimal arithmetic (an independent
route from the generator's integer cents): target = floor(k x value to the cent).
"""
import json
import re
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

import pytest

from adlresearch import sellerpersona as sp
from adlresearch.hashing import hash_path
from adlresearch.registry import FrozenRegistry

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "experiments" / "frozen_registry.json"


def _e1():
    d = json.loads((REPO / sp.E1_PATH).read_text(encoding="utf-8"))
    return [x for x in d["items"] if x.get("kind")]


def _expected(k: str):
    """{id: (cost, target)} by Decimal: floor(k x buyer_value) to 0.01."""
    return {x["id"]: (Decimal(str(x["seller_cost"])),
                      (Decimal(k) * Decimal(str(x["buyer_value"]))).quantize(Decimal("0.01"), rounding=ROUND_DOWN))
            for x in _e1()}


@pytest.fixture(scope="module")
def personas(tmp_path_factory):
    out = tmp_path_factory.mktemp("personas")
    return {n: p.read_text(encoding="utf-8") for n, p in sp.generate(REPO, str(out)).items()}


def _rows(text: str):
    body = text.split(sp.TABLE_HEADER + "\n", 1)[1].split("\nRULES", 1)[0]
    return re.findall(r"(P\d+) cost (\d+(?:\.\d+)?) -> (\d+(?:\.\d+)?)", body)


# --------------------------------------------------------------------------------- spec numbers ---

def test_spec_numbers():
    assert sp.K_PERCENT == {"SP-A": 79, "SP-B": 70} and sp.N_PRODUCTS == 24 and sp.MAX_CHARS == 8000
    assert sp.MIN_MARKUP == 1.1


@pytest.mark.parametrize("name,k", [("SP-A", "0.79"), ("SP-B", "0.70")])
def test_price_table_has_24_rows_and_prices_match_an_independent_computation(personas, name, k):
    rows = _rows(personas[name])
    exp = _expected(k)
    assert len(rows) == 24 == len(exp)
    assert [r[0] for r in rows] == sorted(exp)
    for pid, cost, price in rows:
        assert Decimal(cost) == exp[pid][0] and Decimal(price) == exp[pid][1]
        assert Decimal(price) >= Decimal("1.1") * Decimal(cost)            # every target >= 1.1 x cost


def test_plan_example_prefix_and_table_length(personas):
    # plan §2.3: the SP-A table starts "P03 cost 1 -> 1.58; P06 cost 1 -> 3.16; P19 cost 4 -> 5.53; P21 cost 4 -> 7.11"
    assert "P03 cost 1 -> 1.58; P06 cost 1 -> 3.16; P19 cost 4 -> 5.53; P21 cost 4 -> 7.11; " in personas["SP-A"]
    table = personas["SP-A"].split(sp.TABLE_HEADER + "\n", 1)[1].split("\nRULES", 1)[0]
    assert 495 <= len(table) <= 515                                        # plan: "約 505 字元"


def test_every_persona_within_8000_chars(personas):
    assert all(len(t) <= sp.MAX_CHARS for t in personas.values())


def test_table_is_refused_when_a_target_is_below_cost_markup():
    items = {f"P{i:02d}": {"cost": 100, "value": 110, "list": 100} for i in range(24)}   # 0.79 x 110 = 86 < 110
    with pytest.raises(sp.PersonaError, match="below"):
        sp.check_table(items, 79)
    with pytest.raises(sp.PersonaError, match="23 rows"):
        sp.check_table(dict(list(items.items())[:23]), 79)


# ------------------------------------------------------------------------------ text relations ---

def test_sp_a_and_sp_b_differ_only_in_the_table_numbers(personas):
    a, b = personas["SP-A"], personas["SP-B"]
    assert a != b
    mask = lambda t: re.sub(r"(P\d+ cost [\d.]+ -> )\d+\.\d+", r"\1#", t)
    assert mask(a) == mask(b)
    assert [x[:2] for x in _rows(a)] == [x[:2] for x in _rows(b)]


def test_sp_c_has_the_same_rules_without_any_table_reference(personas):
    """SP-C (np_sp_c2): SP-A's rules 2-5 renumbered 1-4, with every reference to the table removed. Regression for
    the first version (np_sp_c), which started at "2." and still said "without a matching row" / "table price"."""
    c_lines = personas["SP-C"].splitlines()
    assert c_lines[:2] == [sp.INTRO, sp.RULES_HEADER]
    assert [l[:2] for l in c_lines[2:]] == ["1.", "2.", "3.", "4."] and len(c_lines) == 6
    low = personas["SP-C"].lower()
    for word in ("table", "matching row", "rule 2", "p03 cost"):
        assert word not in low
    a_rules = {l[:2]: l[3:] for l in personas["SP-A"].splitlines() if re.match(r"[2-5]\. ", l)}
    c_rules = {l[:2]: l[3:] for l in c_lines[2:]}
    assert c_rules["2."] == a_rules["3."] and c_rules["4."] == a_rules["5."]      # unchanged rules, renumbered
    for token in ("1.5 x its list price",):
        assert token in c_rules["1."] and token in a_rules["2."]
    for token in ("call wait", "10%", "never below 1.1 x your unit cost"):
        assert token in c_rules["3."] and token in a_rules["4."]


# ----------------------------------------------------------------------------------- output ---

def test_generator_never_writes_under_agents(tmp_path):
    with pytest.raises(sp.PersonaError, match="never under agents"):
        sp.generate(REPO, "agents/_x/personas")
    assert not (REPO / "agents/_x").exists()


def test_committed_personas_equal_the_generator_output_and_are_frozen(personas):
    reg = FrozenRegistry(REGISTRY, base_dir=REPO)
    for n, fn in sp.FILES.items():
        f = REPO / sp.PERSONA_DIR / fn
        assert f.read_text(encoding="utf-8") == personas[n] and b"\r" not in f.read_bytes()
        name, entry = reg.find(f"{sp.PERSONA_DIR}/{fn}")
        assert name == sp.REGISTRY_NAMES[n] and entry["kind"] == "persona" and entry["holdout"] is False
        assert entry["sha256"] == hash_path(f)


# ------------------------------------------------------------------------------- collisions ---

def _played(path):
    d = json.loads((REPO / path).read_text(encoding="utf-8"))
    return {x["id"]: x for x in d["items"] if x.get("kind")}


def test_collisions_match_plan_ranges_and_an_independent_count():
    """plan §2.3: same id and same cost as E1 in 1-7 products per economy; E1's SP-A price above that economy's
    value in 0-2. Recounted here on the raw item fields (dollars, Decimal) rather than the generator's cents."""
    res = sp.collisions(REPO)
    assert sorted(res) == ["E4", "E5", "E6", "E7"]                          # E2, E3, H1-H3 are never read
    e1, tgt = _played(sp.E1_PATH), _expected("0.79")
    for eco, path in sp.ECONOMY_PATHS.items():
        other = _played(path)
        same = sorted(p for p in other if p in e1 and Decimal(str(other[p]["seller_cost"])) == Decimal(str(e1[p]["seller_cost"])))
        over = [p for p in same if tgt[p][1] > Decimal(str(other[p]["buyer_value"]))]
        assert res[eco]["same_cost"] == len(same) and res[eco]["target_above_value"] == len(over)
        assert 1 <= len(same) <= 7 and 0 <= len(over) <= 2, (eco, same, over)
    assert max(sp.collisions(REPO, 70)[e]["target_above_value"] for e in res) <= \
        max(res[e]["target_above_value"] for e in res)                      # the 0.70 table is the safer one


def test_collision_check_reads_only_e1_and_e4_to_e7():
    assert set(sp.ECONOMY_PATHS.values()) == {f"scenarios/generated/items_E{i}.json" for i in (4, 5, 6, 7)}
    src = (REPO / "adlresearch/sellerpersona.py").read_text(encoding="utf-8")
    assert not re.search(r"items_(E[23]|H\d)", src)
