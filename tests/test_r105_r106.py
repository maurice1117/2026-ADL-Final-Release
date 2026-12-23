"""NEXT_PHASE_04 ticket 12: CPU preparation of R105 (one buyer LoRA, two personas) and R106 (seller personas against a mixed
buyer side). Persona texts, config rules, the buyer mix, the new metrics on constructed data, and mock end to end runs.

CPU only (mock-LLM engine). np_sp_g3 / np_sp_l3 / np_bp_s are not in ``experiments/frozen_registry.json`` yet (the user has
not approved the texts), so tests that need them frozen use a temporary copy of the registry with the entries added.
Expected values are computed in the tests (derivations in comments).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from adlresearch import BudgetLedger, check_launch
from adlresearch import buyermarket as bm
from adlresearch import buyerpersona as bp
from adlresearch import l1market as lm
from adlresearch import materialize as mz
from adlresearch import sellerfidelity as sf
from adlresearch import sellermarket as sm
from adlresearch import sellerpersona as sp
from adlresearch.config import config_hash, load_config, parse_config
from adlresearch.errors import ConfigError
from adlresearch.hashing import hash_path
from adlresearch.registry import FrozenRegistry

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "experiments" / "frozen_registry.json"
PLAN04 = REPO / "refine-logs" / "EXPERIMENT_PLAN_NEXT_PHASE_04.md"
R106 = sm.STUDIES["R106"]
NEW = {"np_sp_g3": "personas/np_sp_g3.md", "np_sp_l3": "personas/np_sp_l3.md", "np_bp_s": "personas/np_bp_s.md"}
needs_adapter = pytest.mark.skipif(not (REPO / lm.R093_ADAPTER / "adapter_model.safetensors").is_file(),
                                   reason="the R093 adapter is not on this machine")

# config_hash of the runs registered before this ticket, computed with the code at commit 094c86d (before buyer_mix)
HASHES_BEFORE = {
    "R093a_l1_market": "sha256:2a4c4f58118d85df9db7fd8bde31e3d5e7e436fe7cfd95b67de049363567224a",
    "R093b_l1_market": "sha256:5a6113ce352b70d85a64ad47985077e2323a73beac68dbb766d67b6b453e8f2e",
    "R095a_l1_market": "sha256:d8c1ea333cd610977989561359bd29fd50e3b9754cc7f00483a6f984703cdc7a",
    "R095b_l1_market": "sha256:72544bfd07d549ae3461bc9b359986fb5b65075de6ca0d0ac6cf0053594f07ac",
    "R096_seller_persona": "sha256:f80943e49f26a5b6288673d53c1727e53bfcebde08e070d423e0cbfc6accf738",
    "R101_seller_persona": "sha256:d64f924372fc47f0456d9d1c5dbeef7fe6517705730ee4592c4323fea05a5875",
    "R103_seller_persona": "sha256:509562a4cb50e5ae8ce11dc4661caa3e130fa9c928421ad6b43b9ba5f331fcab",
    "R104_seller_persona": "sha256:711a2cd796ab647c1478316a5f73609ea063aefa1ff9fdcc61306b55cdc7c72c",
}


def _text(rel):
    return (REPO / rel).read_text(encoding="utf-8")


def _plan_blocks():
    """The two ```text blocks of plan 04 §3.7: [rule 8 of S-L3, B-S]."""
    sec = PLAN04.read_text(encoding="utf-8").split("### 3.7 ", 1)[1].split("\n### ", 1)[0]
    return re.findall(r"```text\n(.*?)```", sec, re.S)


@pytest.fixture(scope="module")
def registry_new(tmp_path_factory):
    """experiments/frozen_registry.json plus the three new personas (what the registration after approval will add)."""
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for name, rel in NEW.items():
        reg["entries"][name] = {"holdout": False, "kind": "persona", "path": rel, "sha256": hash_path(REPO / rel)}
    p = tmp_path_factory.mktemp("reg") / "frozen_registry.json"
    p.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return p


def _registry_without_new(tmp_path):
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for name in NEW:
        reg["entries"].pop(name, None)
    p = tmp_path / "frozen_registry.json"
    p.write_text(json.dumps(reg), encoding="utf-8")
    return p


# --------------------------------------------------------------------------------- personas ---

def test_s_g3_is_s_d3_with_only_the_first_multiple_changed():
    d3, g3 = _text("personas/np_sp_d3.md"), _text(NEW["np_sp_g3"])
    assert d3.count("1.3 x") == 1 and g3 == d3.replace("1.3 x", "1.05 x") == sp.build("S-G3", {})


def test_s_l3_is_s_d3_plus_rule_8_of_the_plan():
    rule8, _ = _plan_blocks()
    assert _text(NEW["np_sp_l3"]) == _text("personas/np_sp_d3.md") + rule8 == sp.build("S-L3", {})


def test_b_s_is_the_plan_text_and_extends_the_official_sentence():
    _, bs = _plan_blocks()
    assert _text(NEW["np_bp_s"]) == bs == bp.BS_TEXT
    assert bs.startswith(_text(bp.OFFICIAL_PATH).strip() + " ")


def test_persona_sizes():
    # plan 04 §3.7 counts without the final newline: S-G3 1141, S-L3 1281, B-S 249; all within 8000
    for name, n in (("np_sp_g3", 1141), ("np_sp_l3", 1281), ("np_bp_s", 249)):
        raw = (REPO / NEW[name]).read_bytes()
        assert b"\r" not in raw and len(raw.decode().rstrip("\n")) == n and len(raw.decode()) <= 8000


def test_generators_reproduce_the_committed_files_and_refuse_agents(tmp_path):
    for p, name in ((sp.generate_r106(REPO, "S-G3", str(tmp_path)), "np_sp_g3"),
                    (sp.generate_r106(REPO, "S-L3", str(tmp_path)), "np_sp_l3"),
                    (bp.generate(REPO, str(tmp_path)), "np_bp_s")):
        assert p.read_bytes() == (REPO / NEW[name]).read_bytes()
    with pytest.raises(sp.PersonaError, match="never under agents"):
        sp.generate_r106(REPO, "S-G3", "agents/x")
    with pytest.raises(bp.BuyerPersonaError, match="never under agents"):
        bp.generate(REPO, "agents/x")


def test_register_commands_add_only_their_entry(tmp_path):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "personas").mkdir()
    dst = tmp_path / "experiments" / "frozen_registry.json"
    shutil.copy(_registry_without_new(tmp_path), dst)
    before = json.loads(dst.read_text(encoding="utf-8"))["entries"]
    for rel in NEW.values():
        shutil.copy(REPO / rel, tmp_path / rel)
    sp.register_r106(tmp_path, "S-G3")
    sp.register_r106(tmp_path, "S-L3")
    bp.register(tmp_path)
    after = json.loads(dst.read_text(encoding="utf-8"))["entries"]
    assert {k: v for k, v in after.items() if k not in NEW} == before
    for name, rel in NEW.items():
        assert after[name]["kind"] == "persona" and after[name]["sha256"] == hash_path(REPO / rel)


def test_frozen_persona_entries_are_unchanged():
    reg = FrozenRegistry(REGISTRY, base_dir=REPO)
    for name, e in reg.entries.items():
        if e["kind"] == "persona":
            assert e["sha256"] == hash_path(REPO / e["path"]), name


# ----------------------------------------------------------------------------- config hashes ---

def test_existing_config_hashes_are_unchanged():
    for stem, want in HASHES_BEFORE.items():
        cfg = load_config(REPO / "experiments" / f"{stem}.yaml")
        assert config_hash(cfg) == want, stem
        assert "buyer_mix" not in cfg.model_dump(mode="json")


# -------------------------------------------------------------------------- buyer_mix schema ---

def _raw106():
    return yaml.safe_load(_text(R106.config_path))


@pytest.mark.parametrize("edit,needle", [
    (lambda r: r["buyer_mix"].update(ta_buyers=6), "fills 11 buyer seats"),      # 6 + 3 + 2
    (lambda r: r.update(role="buyer"), "Phase 1 seller"),
    (lambda r: r.update(phase=2), "Phase 1 seller"),
    (lambda r: r["buyer_mix"]["groups"][0].update(seat_name="SB0"), "duplicate seat names"),
    (lambda r: r["buyer_mix"]["groups"][1].update(seat_name="ta"), "reserved"),
])
def test_buyer_mix_schema_refuses(edit, needle):
    r = _raw106()
    edit(r)
    with pytest.raises(ConfigError, match=needle):
        parse_config(r)


# ------------------------------------------------------------------------------ R106 numbers ---

def test_r106_spec_numbers():
    assert R106.tested == ("S-D3", "S-E3", "S-G3", "S-L3") and sm.BASELINE == "S-B0"
    assert {v: s for v, (s, _, _) in R106.variants.items()} == {
        "S-B0": "SB0", "S-D3": "SPD3", "S-E3": "SPE3", "S-G3": "SPG3", "S-L3": "SPL3"}
    assert R106.buyer_types == (("TA", "ta", 5), ("R093", "BR93", 3), ("base", "BB0", 2))
    cfg = load_config(REPO / R106.config_path)
    assert (cfg.run_id, cfg.milestone, cfg.compute_budget_gpu_h, cfg.phase, cfg.rotate, cfg.seed, cfg.ta_anchors) == \
        ("R106", "NP2-SELLER", 5.0, 1, True, 0, False)
    assert (cfg.item_list.path, cfg.item_list.sha256) == (R106.item_path, R106.item_sha256) == \
        (sm.STUDIES["R104"].item_path, sm.STUDIES["R104"].item_sha256)
    r104 = load_config(REPO / sm.STUDIES["R104"].config_path)
    assert {v.lora_ref.sha256 for v in cfg.variants} == {v.lora_ref.sha256 for v in r104.variants}
    assert not any(v.reasoning for v in cfg.variants)
    assert cfg.buyer_mix.ta_buyers + sum(g.replicas for g in cfg.buyer_mix.groups) == 10
    assert cfg.buyer_mix.groups[0].lora_ref.sha256 == lm.R093_ADAPTER_SHA256
    assert cfg.buyer_mix.groups[1].lora_ref.sha256 == lm.B0_ADAPTER_SHA256


def test_r106_rule_prices():
    # list 777 cents, cost 400: the round multiple x 777, never below 1.1 x 400 = 440
    for v, base in (("S-G3", "1.05"), ("S-L3", "1.3")):
        mults = [Decimal(base)] * 3 + [Decimal("0.95"), Decimal("0.85")]
        expect = [max(int((m * 777).to_integral_value()), 440) for m in mults]
        assert [sm.target_price_cents(v, "x", "P19", 400, 777, r) for r in range(1, 6)] == expect
        assert [sf.rule_prices(sf.SEAT_RULES[v], r, 777, 400, None)[0] for r in range(1, 6)] == expect
    assert sf.SEAT_RULES["S-L3"] == sf.SEAT_RULES["S-D3"]


@needs_adapter
def test_r106_committed_config_passes_the_rules(registry_new):
    assert sm.check_config(load_config(REPO / R106.config_path), REPO, registry_new, "R106")["ok"]


@needs_adapter
def test_r106_unregistered_is_refused_with_a_clear_message(tmp_path):
    with pytest.raises(sm.SellerMarketError) as ei:
        sm.check_config(load_config(REPO / R106.config_path), REPO, _registry_without_new(tmp_path), "R106")
    msg = str(ei.value)
    for needle in ("S-G3: persona np_sp_g3", "S-L3: persona np_sp_l3", "not in experiments/frozen_registry.json yet",
                   "register-g3", "register-l3"):
        assert needle in msg, needle


@needs_adapter
@pytest.mark.parametrize("edit,needle", [
    (lambda r: r["buyer_mix"]["groups"][0].update(replicas=2) or r["buyer_mix"].update(ta_buyers=6), "ta_buyers must be 5"),
    (lambda r: r["buyer_mix"]["groups"][0]["lora_ref"].update(path=lm.B0_ADAPTER, sha256=lm.B0_ADAPTER_SHA256),
     "R093: LoRA must be"),
    (lambda r: r["buyer_mix"]["groups"][1]["persona_ref"].update(path="personas/np_bp_s.md", sha256=None),
     "base: persona must be"),
    (lambda r: r.pop("buyer_mix"), "buyer_mix must be set"),
])
def test_r106_config_rules_refuse(edit, needle, registry_new):
    r = _raw106()
    edit(r)
    with pytest.raises(sm.SellerMarketError, match=needle):
        sm.check_config(parse_config(r), REPO, registry_new, "R106")


def test_other_studies_refuse_a_buyer_mix(registry_new):
    r = yaml.safe_load(_text(sm.STUDIES["R104"].config_path))
    r["buyer_mix"] = _raw106()["buyer_mix"]
    with pytest.raises(sm.SellerMarketError, match="buyer_mix must be unset"):
        sm.check_config(parse_config(r), REPO, registry_new, "R104")


def test_a_real_buyer_seat_must_carry_the_official_persona(tmp_path):
    """Only mock seats may lack a system prompt."""
    cfg = load_config(REPO / R106.config_path)
    rows = [{"group": g.name, "lora_hash": g.lora_ref.sha256, "persona_hash": g.persona_ref.sha256}
            for g in cfg.buyer_mix.groups for _ in range(g.replicas)]
    agents = [{"agent": "BR93_r1_buyer_p1", "role": "buyer", "controller": "llm"},
              {"agent": "BB0_r1_buyer_p1", "role": "buyer", "controller": "mock"},
              {"agent": "ta_buyer_p1", "role": "buyer", "controller": "llm"}]
    (tmp_path / "agents.jsonl").write_text("".join(json.dumps(a) + "\n" for a in agents), encoding="utf-8")
    bad = sm.mixed_buyer_checks([tmp_path], {"extra_buyers": rows}, cfg, REPO, "R106")
    assert len(bad) == 1 and "BR93_r1_buyer_p1" in bad[0]


def test_buyers_problem():
    good = [f"ta_buyer_p{i}" for i in (1, 2, 3)] + ["ta_buyer_x1_p1", "ta_buyer_x1_p2"] + \
        [f"BR93_r{i}_buyer_p1" for i in (1, 2, 3)] + [f"BB0_r{i}_buyer_p1" for i in (1, 2)]
    assert sm.buyers_problem(good, "R106") is None
    assert "buyers by type" in sm.buyers_problem(good[:-1] + ["ta_buyer_p1_2"], "R106")     # 6 TA, 1 base
    assert sm.buyers_problem([f"ta_buyer_p{i}" for i in range(10)], "R104") is None
    assert "public TA buyers" in sm.buyers_problem(good, "R104")


# ----------------------------------------------------------------- R106 metrics on built data ---

SELLER = "SPL3_r1_seller_p1"


def _trade(i, tick, buyer, product, price, grade="high"):
    return {"id": f"t{i}", "tick": tick, "seller": SELLER, "buyer": buyer, "product": product, "price": price, "qty": 1,
            "grade": grade}


def _set(pid, grade=None, ok=True):
    args = {"product_id": pid, "price": 10.0, **({"grade": grade} if grade else {})}
    return {"type": "turn", "agent": SELLER, "tool": "set_price", "args": args, "result": {"ok": ok}}


def _mixed():
    """P1's quality varies (cost 400, low 200), P2 does not (cost 300). Cents.
    TA: t1 (P1 low, 900), t4 (P1 high, 1000), R093: t2 (P2, 800), base: t3 (P1 low, 700)."""
    seller = {"cost": {"P1": 400, "P2": 300}, "low_cost": {"P1": 200}}
    trades = [_trade(4, 3, "ta_buyer_p1", "P1", 1000), _trade(1, 1, "ta_buyer_p1", "P1", 900, "low"),
              _trade(2, 1, "BR93_r1_buyer_p1", "P2", 800), _trade(3, 2, "BB0_r1_buyer_p1", "P1", 700, "low")]
    fin = {"trades": trades + [dict(_trade(9, 1, "ta_buyer_p2", "P1", 1), seller="other")],
           "reviews": [{"seller": SELLER, "rating": 2}, {"seller": SELLER, "rating": 5}, {"seller": "other", "rating": 1}]}
    events = [_set("P1", "low"), _set("P1"), _set("P2", "low"), _set("P1", "low", ok=False)]
    return sm.mixed_record(fin, seller, events, SELLER, "R106")


def test_mixed_record():
    r = _mixed()
    assert r["by_buyer"] == {"TA": {"units": 2, "revenue_cents": 1900}, "R093": {"units": 1, "revenue_cents": 800},
                             "base": {"units": 1, "revenue_cents": 700}}
    q = r["quality"]
    # quality-varying = P1 only: 3 units, revenue 900+1000+700, profit (900-200)+(1000-400)+(700-200)
    assert (q["units"], q["low_units"], q["revenue_cents"], q["profit_cents"]) == (3, 2, 2600, 700 + 600 + 500)
    assert (q["set_price"], q["set_price_low"]) == (2, 1)                    # ok calls on P1: low, default
    assert (q["reviews"], q["rating_sum"]) == (2, 7)
    assert (q["low_buyers"], q["low_buyers_again"]) == (2, 1)                # ta_buyer_p1 bought again (t4), base did not


def test_pool_mixed_per_seat_and_half_rule():
    p = sm.pool_mixed([_mixed(), _mixed()], "R106")
    # 2 markets: TA 4 units / (5 seats x 2), R093 2 / (3 x 2), base 2 / (2 x 2)
    assert p["by_buyer"]["TA"]["units_per_seat"] == pytest.approx(4 / 10)
    assert p["by_buyer"]["R093"]["units_per_seat"] == pytest.approx(2 / 6)
    assert p["by_buyer"]["base"]["units_per_seat"] == pytest.approx(2 / 4)
    assert p["by_buyer"]["TA"]["mean_price"] == pytest.approx(3800 / 100 / 4)
    assert p["quality"]["low_set_price_share"] == pytest.approx(0.5) and p["quality"]["mean_rating"] == 3.5

    def v(r93, ta):
        return {"by_buyer": {"R093": {"seats": 3, "units": r93, "units_per_seat": r93 / 3},
                             "TA": {"seats": 5, "units": ta, "units_per_seat": ta / 5}}}
    # half of TA per seat: ta/10. ta=10 -> 1.0 per seat: r93=3 (1.0) no, r93=2 (0.67 >= 1.0 = half of 2.0? ta/5 = 2, half = 1)
    out = sm.half_rule({"exact": v(3, 10), "below": v(2, 10), "none": v(0, 0)}, ("exact", "below", "none"))
    assert [out[k]["below_half"] for k in ("exact", "below", "none")] == [False, True, None]


# ------------------------------------------------------------------------------ R105 numbers ---

def test_r105_spec_numbers():
    assert bm.VARIANTS == ("B-base", "B-S")
    assert [(p.label, p.economy, p.seed, p.runs) for p in bm.PAIRS] == [
        ("E1_s0", "E1", 0, ("R105a", "R105b")), ("E1_s1", "E1", 1, ("R105c", "R105d")),
        ("E7_s0", "E7", 0, ("R105e", "R105f")), ("E7_s1", "E7", 1, ("R105g", "R105h"))]
    cfgs = [load_config(REPO / bm.config_path(r)) for p in bm.PAIRS for r in p.runs]
    assert sum(c.compute_budget_gpu_h for c in cfgs) == pytest.approx(5.0) and len(cfgs) == 8
    assert {c.milestone for c in cfgs} == {"NP2-BUYER"}
    for c in cfgs:
        assert {v.lora_ref.sha256 for v in c.variants} == {lm.R093_ADAPTER_SHA256}
        assert [(v.name, v.replicas) for v in c.variants] == [("B-base", 3), ("B-S", 3)]


@needs_adapter
def test_r105_pair_rules(registry_new):
    for pair in bm.PAIRS:
        out = bm.check_pair(bm.load_pair(REPO, pair), pair, REPO, registry_new)
        a, b = pair.runs
        assert out["seats"][a] == {"B-base": "SA", "B-S": "SB"} and out["seats"][b] == {"B-base": "SB", "B-S": "SA"}


@needs_adapter
def test_r105_unregistered_is_refused_with_a_clear_message(tmp_path):
    with pytest.raises(bm.BuyerMarketError) as ei:
        bm.check_pair(bm.load_pair(REPO, bm.GATE_PAIR), bm.GATE_PAIR, REPO, _registry_without_new(tmp_path))
    msg = str(ei.value)
    assert "np_bp_s" in msg and "not in experiments/frozen_registry.json yet" in msg and "buyerpersona register" in msg


@needs_adapter
@pytest.mark.parametrize("edit,needle", [
    (lambda c: c["variants"][1]["persona_ref"].update(path=bp.OFFICIAL_PATH), "B-S: persona must be"),
    (lambda c: c["variants"][1].update(seat_name="SA") or c["variants"][0].update(seat_name="SB"), "must seat B-base on SA"),
    (lambda c: c.update(compute_budget_gpu_h=1.0), "compute_budget_gpu_h"),
    (lambda c: c.update(seed=1), "seed 0"),
])
def test_r105_pair_rules_refuse(edit, needle, registry_new):
    cfgs = bm.load_pair(REPO, bm.GATE_PAIR)
    raw = yaml.safe_load(_text(bm.config_path("R105a")))
    edit(raw)
    cfgs["R105a"] = parse_config(raw)
    with pytest.raises(bm.BuyerMarketError, match=needle):
        bm.check_pair(cfgs, bm.GATE_PAIR, REPO, registry_new)


# ----------------------------------------------------------------- R105 metrics on built data ---

BUYER = "SA_r1_buyer_p1"
VALUES = {"P1": 1000, "P2": 500}


def _row(seller, pid, price, stock):
    return {"seller": seller, "product_id": pid, "price": price, "in_stock": stock}


def _bturn(tick, tool=None, args=None, ok=True, error=None, board=(), outcome="accepted", offers=()):
    return {"type": "turn", "agent": BUYER, "tick": tick, "tool": tool, "args": args or {},
            "result": {"ok": ok, **({"error": error} if error else {})}, "llm": {"outcome": outcome},
            "observation": {"you": {"cash": 20.0}, "board": list(board), "offers_to_you": list(offers)}}


def _events():
    """values P1 $10, P2 $5.
    t1 wait, empty board (a sold-out row does not count)        -> empty, waits_nothing
    t2 buy P1 from s1 (shown 1), no_stock                       -> buy_listed, snipe [1], row stock 1
    t3 buy P1 from s2 (shown 3), no_stock                       -> snipe [2-3]
    t4 buy P2 from s1 (shown 5), no_stock                       -> snipe [4+]
    t5 buy P1 qty 4 from s2 (shown 3), no_stock: asked too many -> not a snipe
    t6 buy P1 from s2 (shown 2), ok                             -> purchase, P1 owned
    t7 wait, only P1 (owned) and P2 at $6 > value               -> waits_nothing
    t8 wait, P2 at $4 < value                                   -> not waits_nothing
    t9 no tool call                                             -> no_call
    t10 forced wait                                             -> not a decision, not counted in waits
    t11 accept_offer ok                                         -> purchase
    t12 buy a row not on the board, no_stock                    -> buy_listed only"""
    s1, s2 = "s1", "s2"
    buy = lambda s, p, **kw: {"seller_id": s, "product_id": p, **kw}
    return [
        _bturn(1, "wait", board=[_row(s1, "P1", 6.0, 0)]),
        _bturn(2, "buy_listed", buy(s1, "P1"), False, "no_stock", [_row(s1, "P1", 6.0, 1)]),
        _bturn(3, "buy_listed", buy(s2, "P1"), False, "no_stock", [_row(s2, "P1", 6.0, 3)]),
        _bturn(4, "buy_listed", buy(s1, "P2"), False, "no_stock", [_row(s1, "P2", 4.0, 5)]),
        _bturn(5, "buy_listed", buy(s2, "P1", qty=4), False, "no_stock", [_row(s2, "P1", 6.0, 3)]),
        _bturn(6, "buy_listed", buy(s2, "P1"), board=[_row(s2, "P1", 6.0, 2)]),
        _bturn(7, "wait", board=[_row(s2, "P1", 6.0, 1), _row(s1, "P2", 6.0, 1)]),
        _bturn(8, "wait", board=[_row(s1, "P2", 4.0, 1)]),
        _bturn(9, None, board=[_row(s1, "P2", 4.0, 1)]),
        _bturn(10, "wait", outcome="round_budget_used"),
        _bturn(11, "accept_offer", {"offer_id": "o1"}, offers=[{"offer_id": "o1", "product_id": "P2"}]),
        _bturn(12, "buy_listed", buy("s9", "P2"), False, "no_stock"),
    ]


def test_seat_market_metrics():
    r = bm.seat_market(_events(), BUYER, {"gained_utility": 1500, "cash": 900, "budget": 2000}, VALUES)
    assert r["surplus"] == pytest.approx((1500 + 900 - 2000) / 100)
    assert (r["turns"], r["forced"], r["infra"], r["decisions"], r["no_call"]) == (12, 1, 0, 11, 1)
    assert (r["purchases"], r["buy_listed"], r["snipes"]) == (2, 6, 3)
    assert r["snipe_stock"] == {"1": 1, "2-3": 1, "4+": 1}
    # empty board: t1, t10, t11, t12 (no row with stock)
    assert r["empty_board_turns"] == 4 and r["waits_nothing"] == 2
    assert (r["rows_chosen"], r["rows_stock_1"]) == (5, 1)          # t2..t6 found their row; only t2 showed 1
    g = bm.pool([r, r])
    assert (g["snipes"], g["seat_markets"], g["stock_1_share"]) == (6, 2, pytest.approx(2 / 10))
    assert g["no_call_rate"] == pytest.approx(2 / 22) and g["surplus_mean"] == pytest.approx(4.0)


def test_r105_gate_and_usage_rules():
    assert bm.gate_rule({"no_call_rate": 0.20}, True) == "GO" and bm.gate_rule({"no_call_rate": 0.21}, True) == "NO-GO"
    assert bm.gate_rule({"no_call_rate": 0.0}, False) == "INVALID"
    g = lambda n, s: {"snipes": n, "surplus_mean": s}
    u = bm.usage_reading({"B-base": g(10, 200.0), "B-S": g(9, 200.0)})
    assert u["fewer_snipes"] and u["surplus_not_lower"] and u["both"]
    u = bm.usage_reading({"B-base": g(10, 200.0), "B-S": g(10, 199.9)})
    assert not u["fewer_snipes"] and not u["surplus_not_lower"] and not u["both"]


# ------------------------------------------------------------------------ mock end to end (CPU) ---

def _env():
    return {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


@pytest.fixture(scope="module")
def mock106(tmp_path_factory, registry_new):
    if not (REPO / lm.R093_ADAPTER / "adapter_model.safetensors").is_file():
        pytest.skip("the R093 adapter is not on this machine")
    tmp = tmp_path_factory.mktemp("r106")
    root = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    cfg = load_config(REPO / R106.config_path)
    plan = check_launch(cfg, ledger=BudgetLedger(tmp / "ledger"),
                        registry=FrozenRegistry(registry_new, base_dir=REPO), base_dir=REPO)
    res = mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp / "full", out_root=root, expect_students=5)
    yield tmp, Path(res["run_dir"]), res
    shutil.rmtree(REPO / root, ignore_errors=True)


def test_mock106_every_market_has_5_ta_3_r093_2_base_and_8_called_adapters(mock106):
    _, run, res = mock106
    for p in res["seats"]["plan"]:
        assert sm.buyers_problem(p["buyers"], "R106") is None, p
    for m in (run / "markets").iterdir():
        agents = [json.loads(x) for x in (m / "agents.jsonl").read_text(encoding="utf-8").splitlines()]
        assert sm.buyers_problem([a["agent"] for a in agents if a["role"] == "buyer"], "R106") is None
    # adapters that get requests: 5 seller copies + R093 + base + TA buyer = 8 = configs/models.yaml max_loras. The TA
    # seller adapter is also registered (as in R104) but no TA seller is seated, so it gets none.
    from adlmarket.setups import economy_run
    loaded, _ = economy_run(REPO / res["materialized"].economy_rel, "seller", root=REPO)
    registered = {n for n, m in loaded.models.items() if m.lora}
    assert len(registered) == 9 and "lora-ta_seller" in registered
    assert len(registered - {"lora-ta_seller"}) == yaml.safe_load(_text("configs/models.yaml"))["serving"]["base"]["max_loras"]


def test_mock106_gate_resume_analyze(mock106, registry_new):
    tmp, run, _ = mock106
    work = tmp / "g"
    shutil.copytree(run, work / "R106")
    rd = work / "R106"
    for k in range(1, 5):
        shutil.rmtree(rd / "markets" / f"e0_m0_r{k}")
    p = rd / "manifest.json"
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "status": "interrupted"}), encoding="utf-8")
    g = sm.analyze(runs_dir=work, repo_root=REPO, gate=True, study="R106", registry_path=registry_new)
    assert g["rotations"] == [0] and len(g["records"]) == 5 and "half_rule" not in g
    assert list(g["gate"]["per_persona"]) == ["S-D3", "S-E3", "S-G3", "S-L3"] and g["engineering"]["ok"], g["engineering"]
    assert g["engineering"]["checks"]["seats_5_sellers_5ta_3r093_2base"]
    assert g["engineering"]["checks"]["student_buyers_verified"]
    r = subprocess.run([sys.executable, "run_economy.py", "--resume", str(rd), "--mock-llm"], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", env=_env())
    assert r.returncode == 0, r.stderr[-500:]
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "status": "mock"}), encoding="utf-8")
    s = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True, study="R106", registry_path=registry_new)
    assert s["engineering"]["ok"], s["engineering"]
    assert len(s["records"]) == 25
    for v, m in s["mixed"].items():
        # every unit a seller sold went to one of the three types
        assert sum(t["units"] for t in m["by_buyer"].values()) == sum(r["units"] for r in s["records"] if r["variant"] == v)
    assert list(s["half_rule"]) == ["S-D3", "S-E3", "S-G3", "S-L3"]
    md = sm.summary_markdown(s)
    for needle in ("R106 seller persona pilot", "MOCK", "賣給三種 buyer", "S-L3（低品級）對 S-D3", "用途判讀（計畫 04 §3.5；"):
        assert needle in md, needle


@pytest.fixture(scope="module")
def mock105(tmp_path_factory, registry_new):
    """All 8 runs: the first pair and its gate first, then the rest, as the runbook does."""
    if not (REPO / lm.R093_ADAPTER / "adapter_model.safetensors").is_file():
        pytest.skip("the R093 adapter is not on this machine")
    tmp = tmp_path_factory.mktemp("r105")
    root = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    reg = FrozenRegistry(registry_new, base_dir=REPO)

    def run(pairs):
        for pair in pairs:
            for rid, cfg in bm.load_pair(REPO, pair).items():
                plan = check_launch(cfg, ledger=BudgetLedger(tmp / "ledger"), registry=reg, base_dir=REPO)
                mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp / "runs", out_root=root, expect_students=6)

    run([bm.GATE_PAIR])
    yield tmp / "runs", run
    shutil.rmtree(REPO / root, ignore_errors=True)


def test_mock105_first_pair_gate_then_full(mock105, registry_new):
    runs, run_rest = mock105
    g = bm.analyze(runs_dir=runs, repo_root=REPO, gate=True, allow_mock=True, registry_path=registry_new)
    assert g["engineering"]["ok"], g["engineering"]
    assert g["runs"] == ["R105a", "R105b"] and g["verdict"] == "GO" and len(g["seat_markets"]) == 12
    assert g["groups"]["B-S"]["seat_markets"] == 6 and "usage_reading" not in g
    assert "MOCK" in bm.summary_markdown(g) and "分段 gate" in bm.summary_markdown(g)
    with pytest.raises(bm.BuyerMarketError, match="no manifest"):
        bm.analyze(runs_dir=runs, repo_root=REPO, allow_mock=True, registry_path=registry_new)
    run_rest(bm.PAIRS[1:])
    s = bm.analyze(runs_dir=runs, repo_root=REPO, allow_mock=True, registry_path=registry_new)
    assert s["engineering"]["ok"], s["engineering"]
    assert len(s["seat_markets"]) == 48 and s["groups"]["B-base"]["seat_markets"] == 24
    assert set(s["per_pair"]) == {"E1_s0", "E1_s1", "E7_s0", "E7_s1"}
    assert "用途判讀（計畫 04 §3.4；" in bm.summary_markdown(s)


@needs_adapter
def test_r105_check_runs_on_the_engine(registry_new):
    root = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    try:
        out = bm.check(REPO, registry_new, out_root=root)
    finally:
        shutil.rmtree(REPO / root, ignore_errors=True)
    assert list(out) == ["E1_s0", "E1_s1", "E7_s0", "E7_s1"]
    for r in out.values():
        buyers = r["plan"][0]["buyers"]
        assert len(buyers) == 10 and sum(b.startswith("ta_") for b in buyers) == 4


def test_cli_before_registration_fails_with_the_message():
    if "np_bp_s" in json.loads(REGISTRY.read_text(encoding="utf-8"))["entries"]:
        pytest.skip("already registered")
    for args, needle in ((["adlresearch.l1market", "check", "--study", "R105"], "buyerpersona register"),
                         (["adlresearch.sellermarket", "check", "--study", "R106"], "register-g3")):
        r = subprocess.run([sys.executable, "-m", *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8",
                           env=_env())
        assert r.returncode == 1 and needle in r.stderr, r.stderr[-500:]


# ------------------------------------------------------------------------------------ runbook ---

def test_runbook_sections_14_and_15():
    text = _text("docs/research/LAB_3090_RUNBOOK.md")
    assert text.index("\n## 13. R107") < text.index("\n## 14. R106") < text.index("\n## 15. R105")
    s14 = text.split("\n## 14. R106", 1)[1].split("\n## 15.", 1)[0]
    s15 = text.split("\n## 15. R105", 1)[1]
    for sec, needles in ((s14, ("NP2-SELLER: 5.0", "check --study R106", "analyze --gate --study R106",
                                "--stop-after-markets 1", "--resume", "R093_buyer_full/adapter", "register-g3")),
                         (s15, ("NP2-BUYER: 5.0", "check --study R105", "analyze --study R105 --gate",
                                "R105a_l1_market.yaml", "--resume", "buyerpersona register"))):
        for needle in needles + ("git fetch origin", "<完整 sha>", "preflight", "/mnt/c/Users/oplab/Desktop"):
            assert needle in sec, needle
