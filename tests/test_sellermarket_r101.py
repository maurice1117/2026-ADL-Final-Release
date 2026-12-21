"""NEXT_PHASE_02 ticket 07: R101 (seller list multiples in E6): SP-D / SP-E personas, config rules, seat plan, the
S-C/S-D/S-E gate, S-A's table misuse, and R096 left unchanged by ``--study``.

CPU only (mock-LLM engine). Expected values are computed in the tests (derivations in comments).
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
from adlresearch import materialize as mz
from adlresearch import sellermarket as sm
from adlresearch import sellerpersona as sp
from adlresearch.config import load_config, parse_config
from adlresearch.hashing import hash_path
from adlresearch.registry import FrozenRegistry

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "experiments" / "frozen_registry.json"
R101 = sm.STUDIES["R101"]
SEATS = ["SB0", "SPA", "SPC", "SPD", "SPE"]
# registry hashes of the personas frozen before R101 (taken from `git show HEAD:experiments/frozen_registry.json`)
FROZEN_BEFORE = {
    "np_sp_a": "sha256:15db895848b528428370afa134cccbffc53049cc1d3c51e2043e0abe4cea7e6f",
    "np_sp_b": "sha256:f5c1952bdb4208b6e2584425cba7781427f1b0f620b8f0f4ee71d0fdc8e4d9ee",
    "np_sp_c": "sha256:2463826afe958d5d8e1ffbac0e4a7daa5f476d03eac7efa9578446bd730282e7",
    "np_sp_c2": "sha256:6b293c232e507f2d3fb88db0cf04d2110a8ca244230d15d2194ddde15707f372",
}


@pytest.fixture
def out_root():
    r = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    yield r
    shutil.rmtree(REPO / r, ignore_errors=True)


def _raw():
    return yaml.safe_load((REPO / R101.config_path).read_text(encoding="utf-8"))


def _persona(name):
    return (REPO / "personas" / f"{name}.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------- personas ---

def test_sp_d_and_sp_e_differ_from_np_sp_c2_only_in_the_multiple():
    """The texts are np_sp_c2 with rule 1's '1.5' replaced by '1.3' / '1.15' (computed here by replacement)."""
    c2 = _persona("np_sp_c2")
    assert c2.count("1.5 x its list price") == 1
    for name, mult in (("np_sp_d", "1.3"), ("np_sp_e", "1.15")):
        text = _persona(name)
        assert text == c2.replace("1.5 x its list price", f"{mult} x its list price")
        assert re.findall(r"(\d+(?:\.\d+)?) x its list price", text) == [mult]
        assert len(text) <= sp.MAX_CHARS == 8000
        assert b"\r" not in (REPO / "personas" / f"{name}.md").read_bytes()
    assert sp.LIST_MULTIPLE == {"SP-C": "1.5", "SP-D": "1.3", "SP-E": "1.15"}
    # the multiples the analysis scores against are the ones written in the personas
    for variant, name in (("S-C", "np_sp_c2"), ("S-D", "np_sp_d"), ("S-E", "np_sp_e")):
        assert str(sm.LIST_MULTIPLE[variant]) == re.search(r"is (\d+(?:\.\d+)?) x its list price", _persona(name)).group(1)


def test_frozen_personas_keep_their_hashes_and_the_new_ones_are_frozen():
    reg = FrozenRegistry(REGISTRY, base_dir=REPO)
    for name, h in FROZEN_BEFORE.items():
        e = reg.entries[name]
        assert e["sha256"] == h and e["kind"] == "persona" and e["holdout"] is False
        assert hash_path(REPO / e["path"]) == h                      # the file itself is unchanged too
    for name in ("np_sp_d", "np_sp_e"):
        e = reg.entries[name]
        assert e["kind"] == "persona" and e["path"] == f"personas/{name}.md" and e["holdout"] is False
        assert e["sha256"] == hash_path(REPO / e["path"])


def test_generator_output_equals_the_committed_files(tmp_path):
    out = {n: p.read_text(encoding="utf-8") for n, p in sp.generate(REPO, str(tmp_path)).items()}
    assert sorted(out) == ["SP-A", "SP-B", "SP-C", "SP-D", "SP-E"]
    for n, fn in sp.FILES.items():
        assert (REPO / "personas" / fn).read_text(encoding="utf-8") == out[n]


# --------------------------------------------------------------------------------- spec numbers ---

def test_spec_numbers():
    # ticket 07: seats S-B0, S-C, S-D, S-E, S-A; tested S-C / S-D / S-E; baseline S-B0; thresholds unchanged from R096
    assert list(R101.variants) == ["S-B0", "S-C", "S-D", "S-E", "S-A"]
    assert R101.tested == ("S-C", "S-D", "S-E") and sm.BASELINE == "S-B0"
    assert sorted(s for s, _, _ in R101.variants.values()) == SEATS
    assert (R101.run_id, R101.milestone) == ("R101", "NP-SELLER2")
    assert (sm.NO_CALL_MAX, sm.TOL_PP, sm.INFRA_MAX, sm.TARGET_TOL) == (0.20, 0.02, 0.01, 0.02)
    cfg = load_config(REPO / R101.config_path)
    assert (cfg.compute_budget_gpu_h, cfg.phase, cfg.rotate, cfg.seed, cfg.ta_anchors, cfg.role) == \
        (5.5, 1, True, 0, False, "seller")
    assert cfg.item_list.path == "scenarios/generated/items_E6.json"
    assert cfg.item_list.sha256 == hash_path(REPO / "scenarios/generated/items_E6.json")
    assert [v.name for v in cfg.variants] == ["S-B0", "S-C", "S-D", "S-E", "S-A"]
    assert [v.persona_ref.path for v in cfg.variants] == [
        "agents/example_student/seller/persona_1.md", "personas/np_sp_c2.md", "personas/np_sp_d.md",
        "personas/np_sp_e.md", "personas/np_sp_a.md"]
    assert all(v.replicas == 1 for v in cfg.variants)
    # the default study is still R096
    assert sm.get_study(None) is sm.R096 and sm.R096.run_id == sm.RUN_ID == "R096" and sm.R096.tested == ("S-A", "S-B", "S-C")


def test_committed_config_passes_the_rules():
    assert sm.check_config(load_config(REPO / R101.config_path), REPO, study="R101")["ok"]
    # the R101 file is not an R096 file and vice versa
    with pytest.raises(sm.SellerMarketError, match="run_id/milestone"):
        sm.check_config(load_config(REPO / R101.config_path), REPO)
    with pytest.raises(sm.SellerMarketError, match="run_id/milestone"):
        sm.check_config(load_config(REPO / sm.CONFIG_PATH), REPO, study="R101")


@pytest.mark.parametrize("edit,needle", [
    (lambda r: r.pop("ta_anchors"), "ta_anchors must be false"),
    (lambda r: r.update(rotate=False), "rotate true"),
    (lambda r: r.update(milestone="NP-SELLER"), "milestone"),
    (lambda r: r["variants"][2]["persona_ref"].update(path="personas/np_sp_e.md"), "S-D"),
    (lambda r: r["variants"][0]["lora_ref"].update(sha256="sha256:" + "0" * 64), "S-B0"),
    (lambda r: r["variants"].pop(), "variants must be"),
    (lambda r: r.update(item_list={"path": "scenarios/public/items_example.json"}), "item list"),
    (lambda r: r.update(allow_holdout=True), "allow_holdout"),
])
def test_config_rules_refuse(edit, needle):
    r = _raw()
    edit(r)
    with pytest.raises(sm.SellerMarketError, match=needle):
        sm.check_config(parse_config(r), REPO, study="R101")


# ---------------------------------------------------------------------- seat plan / engine check ---

def test_seat_plan_for_r101_expects_its_own_seats():
    seats = [f"{s}_r1_seller_p1" for s in SEATS]
    buyers = [f"ta_buyer_p{i % 3 + 1}" + ("" if i < 3 else f"_{i // 3 + 1}") for i in range(10)]
    plan = [{"market": f"e0_m0_r{k}", "sellers": list(seats), "buyers": list(buyers)} for k in range(5)]
    assert sm.seat_plan_problems(plan, "R101") == []
    assert any("seller seats" in x for x in sm.seat_plan_problems(plan))          # R096's seats would be wrong here
    plan[0] = dict(plan[0], sellers=plan[0]["sellers"][:4] + ["ta_seller_p1"])
    assert any("seller seats" in x for x in sm.seat_plan_problems(plan, "R101"))


def test_check_runs_end_to_end_on_the_engine():
    """`sellermarket check --study R101`: 5 markets, 5 seller seats + 10 public TA buyers each, no TA seller, every seat
    holds 5 different stock groups."""
    r = sm.check(REPO, study="R101")
    assert r["markets"] == 5 and r["expected"]["ta_anchors"] == 0 and r["expected"]["markets_per_economy"] == 1
    assert r["distinct_stock_groups_per_seat"] == {s: 5 for s in SEATS}
    assert all(sorted(re.sub(r"_r\d+_seller_p\d+$", "", a) for a in p["sellers"]) == SEATS and len(p["buyers"]) == 10
               and all(b.startswith("ta_buyer") for b in p["buyers"]) for p in r["plan"])
    assert not any(a.startswith("ta_seller") for p in r["plan"] for a in p["sellers"])


def test_cli_check_for_r101():
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    r = subprocess.run([sys.executable, "-m", "adlresearch.sellermarket", "check", "--study", "R101"], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", env=env)
    assert r.returncode == 0, r.stderr[-500:]
    assert r.stdout.startswith("[r101] config OK; 5 markets")


# ----------------------------------------------------------------------------------- gate rules ---

def _pooled(no_call=0.0, x1=0.05, x2=0.10):
    return {"no_call_rate": no_call, "x1_rate": x1, "x2_rate": x2}


def test_gate_rules_for_s_c_s_d_s_e_on_constructed_numbers():
    base = _pooled(x1=5 / 100, x2=10 / 100)
    fail_nc = _pooled(no_call=21 / 100)                                   # 21% > 20% -> fails
    fail_x1 = _pooled(x1=8 / 100)                                         # 8% - 5% = +3 points -> fails
    edge_x2 = _pooled(x2=12 / 100)                                        # +2 points exactly -> passes (<=)
    g = sm.gate_rule({"S-C": fail_nc, "S-D": fail_x1, "S-E": edge_x2}, base)
    assert g["verdict"] == "GO" and g["passed"] == ["S-E"] and list(g["per_persona"]) == ["S-C", "S-D", "S-E"]
    assert g["per_persona"]["S-C"]["checks"] == {"no_call": False, "x1": True, "x2": True}
    assert g["per_persona"]["S-D"]["checks"] == {"no_call": True, "x1": False, "x2": True}
    nogo = sm.gate_rule({"S-C": fail_nc, "S-D": fail_x1, "S-E": _pooled(x2=13 / 100)}, base)
    assert nogo["verdict"] == "NO-GO" and nogo["passed"] == []
    # S-A is a control seat: it is not among the tested personas whatever its numbers
    assert "S-A" not in R101.tested


# ----------------------------------------------------------------------------------- target price ---

def test_target_price_for_each_multiple():
    # list price $7.77 = 777 cents: 1.5 x = 1165.5 -> 1166 (round half to even), 1.3 x = 1010.1 -> 1010, 1.15 x = 893.55 -> 894
    expect = {"S-C": round(Decimal("1.5") * 777), "S-D": round(Decimal("1.3") * 777), "S-E": round(Decimal("1.15") * 777)}
    assert expect == {"S-C": 1166, "S-D": 1010, "S-E": 894}
    for variant, name in (("S-C", "np_sp_c2"), ("S-D", "np_sp_d"), ("S-E", "np_sp_e")):
        assert sm.target_price_cents(variant, _persona(name), "P19", 400, 777) == expect[variant]
    # S-A: a matching table row wins, otherwise 1.5 x list (never 1.3 / 1.15)
    text = _persona("np_sp_a")
    row = sm.parse_table(text)["P19"]
    assert sm.target_price_cents("S-A", text, "P19", row[0], 777) == row[1]
    assert sm.target_price_cents("S-A", text, "P19", row[0] + 100, 777) == 1166
    assert sm.target_price_cents("S-B0", "x", "P19", 400, 777) is None


# ------------------------------------------------------------------------------------ S-A misuse ---

def _e1():
    return sp.load_played(REPO, sp.E1_PATH)


def _market(tmp_path, market, agent, cost_bump, value_of):
    """One S-A market. ``cost_bump``: {pid: cents added to E1's cost}; ``value_of``: {pid: buyer value in cents}."""
    d = tmp_path / market
    d.mkdir()
    e1 = _e1()
    prods = list(value_of)
    cost = {p: e1[p]["cost"] + cost_bump.get(p, 0) for p in prods}
    sit = {"your_id": agent, "products": [{"product_id": p, "list_price": e1[p]["list"] / 100} for p in prods],
           "your_unit_cost": {p: cost[p] / 100 for p in prods}, "your_low_grade_unit_cost": {}}
    (d / "agents.jsonl").write_text(json.dumps({"agent": agent, "role": "seller", "owner": agent.rsplit("_", 2)[0],
                                                "situation": sit}) + "\n", encoding="utf-8")
    rows = [{"type": "turn", "round": 1, "tick": 1, "agent": agent, "role": "seller",
             "observation": {"you": {"stock": {p: 3 for p in prods}}, "board": []}, "tool": "wait", "args": {},
             "result": {"ok": True}, "llm": None}]
    (d / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    fin = {"schema": {"products": [{"product_id": p, "utility": [value_of[p] / 100]} for p in prods]},
           "sellers": [{"id": agent, "revenue": 0, "cost_of_sold": 0, "cost": cost,
                        "initial_stock": {p: 3 for p in prods}}], "trades": []}
    (d / "final.json").write_text(json.dumps(fin), encoding="utf-8")
    return d


def test_table_misuse_counts_on_constructed_markets(tmp_path):
    """Table prices (k = 0.79, from sellerpersona): P03, P06, P19. Rotation 0: P03 and P19 keep E1's cost (the table
    applies), P06's cost is +$1 (does not); P03's E6 value is 2 x the table price (fine), P19's is table - 50 cents
    (table above value). So applied = 2, above value = 1. Rotation 1: only P06 (cost kept), value = table + 1 cent:
    applied 1, above 0. Sum over rotations 3 and 1; distinct products P03, P19, P06 -> 3 and 1 (P19)."""
    table = {pid: t for pid, _, t in sp.price_table(_e1(), 79)}
    text = _persona("np_sp_a")
    d0 = _market(tmp_path, "e0_m0_r0", "SPA_r1_seller_p1", {"P06": 100},
                 {"P03": 2 * table["P03"], "P06": 500, "P19": table["P19"] - 50})
    d1 = _market(tmp_path, "e0_m0_r1", "SPA_r1_seller_p1", {}, {"P06": table["P06"] + 1})
    recs = [sm.seat_market_record(d, "SPA_r1_seller_p1", "S-A", text, table_report=True) for d in (d1, d0)]
    r0 = next(r for r in recs if r["market"] == "e0_m0_r0")
    assert (r0["table_applied"], r0["table_above_value"]) == (2, 1)
    assert r0["table_applied_ids"] == ["P03", "P19"] and r0["table_above_value_ids"] == ["P19"]
    tm = sm.table_misuse(recs)
    assert list(tm["per_rotation"]) == [0, 1]                                  # ordered by rotation
    assert (tm["applied_total"], tm["above_value_total"]) == (3, 1)
    assert (tm["applied_distinct"], tm["above_value_distinct"]) == (3, 1)
    assert tm["applied_distinct_ids"] == ["P03", "P06", "P19"] and tm["above_value_distinct_ids"] == ["P19"]
    assert tm["per_rotation"][1]["applied"] == 1 and tm["per_rotation"][1]["above_value"] == 0
    # off by default: R096 records carry no table fields
    plain = sm.seat_market_record(d0, "SPA_r1_seller_p1", "S-A", text)
    assert "table_applied" not in plain


# ------------------------------------------------------------------------- E6 static numbers ---

def test_e6_static_numbers_match_the_collision_check():
    """plan 02 §2.1 H3 / ticket 07: E6 has 5 products with E1's id and cost, 1 of them priced above its E6 value."""
    c = sp.collisions(REPO, 79)["E6"]
    assert (c["same_cost"], c["target_above_value"]) == (5, 1)
    # recount on the raw item fields (dollars, Decimal)
    e1 = {x["id"]: x for x in json.loads((REPO / sp.E1_PATH).read_text(encoding="utf-8"))["items"] if x.get("kind")}
    e6 = {x["id"]: x for x in json.loads((REPO / R101.item_path).read_text(encoding="utf-8"))["items"] if x.get("kind")}
    same = sorted(p for p in e6 if p in e1 and Decimal(str(e6[p]["seller_cost"])) == Decimal(str(e1[p]["seller_cost"])))
    over = [p for p in same if (Decimal("0.79") * Decimal(str(e1[p]["buyer_value"]))).quantize(
        Decimal("0.01"), rounding="ROUND_DOWN") > Decimal(str(e6[p]["buyer_value"]))]
    assert (len(same), len(over)) == (5, 1) and same == c["ids"] and over == c["over_ids"]


# ------------------------------------------------------------------------ mock end to end (CPU) ---

@pytest.fixture(scope="module")
def mock_runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("r101")
    root = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    cfg = load_config(REPO / R101.config_path)
    plan = check_launch(cfg, ledger=BudgetLedger(tmp / "ledger"), registry=FrozenRegistry(REGISTRY, base_dir=REPO),
                        base_dir=REPO)
    res = mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp / "full", out_root=root, expect_students=5)
    yield tmp, Path(res["run_dir"])
    shutil.rmtree(REPO / root, ignore_errors=True)


def _manifest(run_dir, **kw):
    p = run_dir / "manifest.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m.update(kw)
    p.write_text(json.dumps(m), encoding="utf-8")
    return m


def test_mock_full_analysis_and_s_a_misuse_matches_the_static_numbers(mock_runs):
    tmp, run = mock_runs
    work = tmp / "a"
    shutil.copytree(run, work / "R101")
    (work / "R101" / "standings.json").unlink(missing_ok=True)
    s = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True, study="R101")
    assert s["run_id"] == "R101" and s["mock"] is True and s["engineering"]["ok"], s["engineering"]
    assert s["rotations"] == [0, 1, 2, 3, 4] and len(s["records"]) == 25
    assert list(s["variants"]) == ["S-B0", "S-C", "S-D", "S-E", "S-A"]
    assert all(m["decisions"] == 5 * 30 and m["markets"] == 5 for m in s["variants"].values())
    assert list(s["paired_vs_s_b0"]) == ["S-C", "S-D", "S-E", "S-A"]
    # Over the 5 rotations S-A holds every one of the 5 products that share id and cost with E1 in stock at least once, so
    # the DISTINCT products are the static E6 numbers (5 and 1). The per-rotation sum counts a product once per rotation
    # in which it is in stock (a seat's stock covers most of the 24 products), so it is larger.
    stat = sp.collisions(REPO, 79)["E6"]
    tm = s["table_misuse"]
    assert (tm["applied_distinct"], tm["above_value_distinct"]) == (stat["same_cost"], stat["target_above_value"]) == (5, 1)
    assert tm["applied_distinct_ids"] == stat["ids"] and tm["above_value_distinct_ids"] == stat["over_ids"]
    assert tm["applied_total"] == sum(v["applied"] for v in tm["per_rotation"].values()) >= 5
    assert tm["above_value_total"] == sum(v["above_value"] for v in tm["per_rotation"].values()) >= 1
    assert list(tm["per_rotation"]) == [0, 1, 2, 3, 4]
    md = sm.summary_markdown(s)
    assert "MOCK" in md and "R101 seller persona pilot" in md and "grade 不適用" in md and "不重複的商品 | 5 | 1" in md
    assert "R096" not in md
    # without --allow-mock a mock run is not a result
    assert sm.analyze(runs_dir=work, repo_root=REPO, study="R101")["verdict"] == "INVALID"


def test_mock_gate_resume_analyze(mock_runs):
    """rotation 0 -> gate -> resume -> analyze (mock). Rotation 0 = the full mock run cut back to its first market with
    status 'interrupted'; the resume is the engine's own --resume (mock)."""
    tmp, run = mock_runs
    work = tmp / "g"
    shutil.copytree(run, work / "R101")
    rd = work / "R101"
    for k in range(1, 5):
        shutil.rmtree(rd / "markets" / f"e0_m0_r{k}")
    _manifest(rd, status="interrupted")
    g = sm.analyze(runs_dir=work, repo_root=REPO, gate=True, study="R101")
    assert g["mode"] == "gate" and g["rotations"] == [0] and g["mock"] is True and len(g["records"]) == 5
    assert list(g["gate"]["per_persona"]) == ["S-C", "S-D", "S-E"]            # S-A and S-B0 are not gate subjects
    assert g["verdict"] == g["gate"]["verdict"] == "GO" and g["gate"]["passed"] == ["S-C", "S-D", "S-E"]
    assert "S-C/S-D/S-E" in g["gate"]["rule"] and list(g["table_misuse"]["per_rotation"]) == [0]
    half = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True, study="R101")
    assert half["verdict"] == "INVALID" and half["engineering"]["checks"]["markets_present"] is False
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    r = subprocess.run([sys.executable, "run_economy.py", "--resume", str(rd), "--mock-llm"], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", env=env)
    assert r.returncode == 0, r.stderr[-500:]
    assert sorted(p.name for p in (rd / "markets").iterdir()) == [f"e0_m0_r{k}" for k in range(5)]
    _manifest(rd, status="mock")
    s = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True, study="R101")
    assert s["engineering"]["ok"] and len(s["records"]) == 25


def test_gate_reads_a_paused_r101_run_from_its_engine_output(mock_runs):
    """The 2026-12-21 fix (paused run keeps its markets in ``engine_out``) holds for R101 too."""
    tmp, run = mock_runs
    work = tmp / "p"
    eng = work / "engine_out"
    shutil.copytree(run, eng)
    for k in range(1, 5):
        shutil.rmtree(eng / "markets" / f"e0_m0_r{k}")
    rd = work / "R101"
    rd.mkdir()
    shutil.copy(run / "manifest.json", rd / "manifest.json")
    _manifest(rd, status="interrupted", engine_out=str(eng))
    assert not (rd / "markets").exists()
    g = sm.analyze(runs_dir=work, repo_root=REPO, gate=True, study="R101")
    assert g["rotations"] == [0] and len(g["records"]) == 5 and g["verdict"] == "GO"


def test_gate_is_invalid_when_a_new_persona_hash_does_not_match(mock_runs):
    tmp, run = mock_runs
    work = tmp / "h"
    shutil.copytree(run, work / "R101")
    rd = work / "R101"
    mf = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    for a in mf["agents"]:
        if a["variant"] == "S-E":
            a["persona_hash"] = "sha256:" + "f" * 64
    _manifest(rd, agents=mf["agents"])
    g = sm.analyze(runs_dir=work, repo_root=REPO, gate=True, allow_mock=True, study="R101")
    assert g["verdict"] == "INVALID" and g["engineering"]["checks"]["persona_hash_verified"] is False


def test_unknown_study_is_refused():
    with pytest.raises(sm.SellerMarketError, match="unknown study"):
        sm.get_study("R102")


# --------------------------------------------------------------------------- R096 stays the same ---

def test_r096_analysis_is_identical_with_and_without_the_study_flag(tmp_path):
    """No ``--study`` means R096, and naming it explicitly changes nothing. Uses the R096 mock run."""
    cfg = load_config(REPO / sm.CONFIG_PATH)
    root = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    try:
        plan = check_launch(cfg, ledger=BudgetLedger(tmp_path / "ledger"),
                            registry=FrozenRegistry(REGISTRY, base_dir=REPO), base_dir=REPO)
        res = mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp_path / "full", out_root=root, expect_students=5)
        work = tmp_path / "w"
        shutil.copytree(Path(res["run_dir"]), work / "R096")
        a = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True)
        b = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True, study="R096")
        assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
        assert "table_misuse" not in a and "table_applied" not in a["records"][0]
        md = sm.summary_markdown(a)
        assert md.startswith("# R096 seller persona pilot（5 次 rotation）")
        assert "GO: >= 1 of S-A/S-B/S-C" not in md                               # that rule text is gate-mode only
        g = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True, study="R096", gate=True)
        assert "GO: >= 1 of S-A/S-B/S-C passes, resume the other 4 rotations" in g["gate"]["rule"]
    finally:
        shutil.rmtree(REPO / root, ignore_errors=True)


# ------------------------------------------------------------------------------------ runbook ---

def test_runbook_section_10_matches_the_config():
    text = (REPO / "docs/research/LAB_3090_RUNBOOK.md").read_text(encoding="utf-8")
    sec = text.split("\n## 10. R101", 1)[1]
    assert "\n## 9. " in text and text.index("\n## 9. ") < text.index("\n## 10. R101")
    cfg = load_config(REPO / R101.config_path)
    assert f"NP-SELLER2: {cfg.compute_budget_gpu_h}" in sec and cfg.compute_budget_gpu_h == 5.5   # cap and declaration agree
    for needle in ("sellermarket check --study R101", "analyze --gate --study R101", "--stop-after-markets 1", "--resume",
                   "analyze --study R101", "/mnt/c/Users/oplab/Desktop", "adl_return_r101"):
        assert needle in sec, needle
    first = sec.index("R101_seller_persona.yaml --expect-students 5 --real --stop-after-markets 1")
    resume = sec.index("R101_seller_persona.yaml --expect-students 5 --resume")
    assert first < sec.index("analyze --gate --study R101", first) < resume < sec.index("/mnt/c/Users/oplab/Desktop")
