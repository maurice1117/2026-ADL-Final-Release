"""NEXT_PHASE_01 ticket 03: R096 seller persona market (config rules, seat plan, analysis, the rotation-0 gate).

CPU only (mock-LLM engine). Expected values are computed in the tests from the fixture's inputs; derivations in comments.
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
import yaml

from adlresearch import BudgetLedger, check_launch
from adlresearch import materialize as mz
from adlresearch import sellermarket as sm
from adlresearch import sellerpersona as sp
from adlresearch.config import load_config, parse_config
from adlresearch.registry import FrozenRegistry

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "experiments" / "frozen_registry.json"
SEATS = ["SB0", "SB0t", "SPA", "SPB", "SPC"]


@pytest.fixture
def out_root():
    r = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    yield r
    shutil.rmtree(REPO / r, ignore_errors=True)


def _raw():
    return yaml.safe_load((REPO / sm.CONFIG_PATH).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------- spec numbers ---

def test_spec_numbers():
    # plan §2.2 / §2.5: 5 seller seats, 10 public TA buyers, 5 rotations, 30 decisions (5 rounds x 6 turns) per seller
    assert (sm.N_SELLERS, sm.N_BUYERS, sm.N_ROTATIONS, sm.DECISIONS_PER_SELLER_MARKET) == (5, 10, 5, 30)
    assert (sm.NO_CALL_MAX, sm.TOL_PP, sm.INFRA_MAX, sm.TARGET_TOL) == (0.20, 0.02, 0.01, 0.02)
    assert sm.MILESTONE == "NP-SELLER" and sm.TESTED == ("S-A", "S-B", "S-C") and sm.BASELINE == "S-B0"
    assert sorted(s for s, _, _ in sm.VARIANTS.values()) == SEATS
    cfg = load_config(REPO / sm.CONFIG_PATH)
    assert (cfg.compute_budget_gpu_h, cfg.phase, cfg.rotate, cfg.seed, cfg.ta_anchors) == (4.5, 1, True, 0, False)
    assert 5 * 6 == sm.DECISIONS_PER_SELLER_MARKET                       # rounds x turns_per_round of configs/economy.yaml
    eco = yaml.safe_load((REPO / "configs/economy.yaml").read_text(encoding="utf-8"))["market"]["rounds"]
    assert eco["total"] * eco["turns_per_round"] == sm.DECISIONS_PER_SELLER_MARKET


def test_committed_config_passes_the_rules():
    assert sm.check_config(load_config(REPO / sm.CONFIG_PATH), REPO)["ok"]


@pytest.mark.parametrize("edit,needle", [
    (lambda r: r.pop("ta_anchors"), "ta_anchors must be false"),
    (lambda r: r.update(rotate=False), "rotate true"),
    (lambda r: r.update(milestone="L1"), "milestone"),
    (lambda r: r["variants"][2]["persona_ref"].update(path="personas/np_sp_b.md"), "S-A"),
    (lambda r: r["variants"][0]["lora_ref"].update(sha256="sha256:" + "0" * 64), "S-B0"),
    (lambda r: r["variants"].pop(), "variants must be"),
    (lambda r: r.update(item_list={"path": "scenarios/generated/items_E6.json"}), "item list"),
])
def test_config_rules_refuse(edit, needle):
    r = _raw()
    edit(r)
    with pytest.raises(sm.SellerMarketError, match=needle):
        sm.check_config(parse_config(r), REPO)


# ---------------------------------------------------------------------------- seat plan / stock ---

def _plan(**over):
    seats = [f"{s}_r1_seller_p1" for s in SEATS]
    buyers = [f"ta_buyer_p{i % 3 + 1}" + ("" if i < 3 else f"_{i // 3 + 1}") for i in range(10)]
    return [{"market": f"e0_m0_r{k}", "sellers": list(seats), "buyers": list(buyers), **over} for k in range(5)]


def test_seat_plan_accepts_5_markets_of_5_sellers_and_10_ta_buyers():
    assert sm.seat_plan_problems(_plan()) == []


def test_seat_plan_flags_the_default_ten_market_layout():
    ten = _plan() + _plan()                                              # 2 partitions x 5 rotations
    ten = [dict(p, market=f"e0_m{i // 5}_r{i % 5}") for i, p in enumerate(ten)]
    assert any("10 markets, expected 5" in x for x in sm.seat_plan_problems(ten))
    with_ta = _plan()
    with_ta[0] = dict(with_ta[0], sellers=with_ta[0]["sellers"][:4] + ["ta_seller_p1"])
    assert any("seller seats" in x for x in sm.seat_plan_problems(with_ta))
    few = _plan()
    few[1] = dict(few[1], buyers=few[1]["buyers"][:9])
    assert any("9 buyers" in x for x in sm.seat_plan_problems(few))


def test_stock_groups_problems():
    groups = [{"P03": k + 1} for k in range(5)]
    ok = {s: {f"e0_m0_r{k}": groups[(i + k) % 5] for k in range(5)} for i, s in enumerate(SEATS)}
    assert sm.stock_groups_problems(ok) == []
    bad = copy.deepcopy(ok)
    bad["SB0"]["e0_m0_r1"] = bad["SB0"]["e0_m0_r0"]
    assert any("SB0" in x for x in sm.stock_groups_problems(bad))


def test_check_runs_end_to_end_on_the_engine():
    """The CPU check of ticket 03: 5 markets (rotation 0-4), each seat holds 5 different stock groups."""
    r = sm.check(REPO)
    assert r["markets"] == 5 and r["expected"]["ta_anchors"] == 0 and r["expected"]["markets_per_economy"] == 1
    assert r["distinct_stock_groups_per_seat"] == {s: 5 for s in SEATS}
    assert all(len(p["sellers"]) == 5 and len(p["buyers"]) == 10 for p in r["plan"])
    assert not any(a.startswith("ta_seller") for p in r["plan"] for a in p["sellers"])


# ------------------------------------------------------------------------------ gate rules ---

def _pooled(no_call=0.0, x1=0.05, x2=0.10):
    return {"no_call_rate": no_call, "x1_rate": x1, "x2_rate": x2}


def test_gate_rules_on_constructed_numbers():
    base = _pooled(x1=5 / 100, x2=10 / 100)
    fail_nc = _pooled(no_call=21 / 100, x1=5 / 100, x2=10 / 100)          # 21% > 20% -> fails
    edge_nc = _pooled(no_call=20 / 100, x1=5 / 100, x2=10 / 100)          # exactly 20% -> passes (<=)
    fail_x1 = _pooled(x1=8 / 100, x2=10 / 100)                            # 8% - 5% = +3 points -> fails
    edge_x2 = _pooled(x1=5 / 100, x2=12 / 100)                            # +2 points exactly -> passes (<=)
    g = sm.gate_rule({"S-A": fail_nc, "S-B": fail_x1, "S-C": edge_x2}, base)
    assert g["verdict"] == "GO" and g["passed"] == ["S-C"]
    assert g["per_persona"]["S-A"]["checks"] == {"no_call": False, "x1": True, "x2": True}
    assert g["per_persona"]["S-B"]["checks"] == {"no_call": True, "x1": False, "x2": True}
    assert g["per_persona"]["S-B"]["x1_diff"] == pytest.approx(8 / 100 - 5 / 100)
    assert sm.gate_rule({"S-A": edge_nc}, base)["verdict"] == "GO"
    nogo = sm.gate_rule({"S-A": fail_nc, "S-B": fail_x1, "S-C": _pooled(x2=13 / 100)}, base)   # +3 points on X2
    assert nogo["verdict"] == "NO-GO" and nogo["passed"] == []


# ------------------------------------------------------------------- target-price match rate ---

def _e1():
    return sp.load_played(REPO, sp.E1_PATH)


def _market(tmp_path, agent, events, products):
    """One seller market. ``events``: [(pid, price dollars)] successful set_price turns."""
    d = tmp_path / "e0_m0_r0"
    d.mkdir()
    e1 = _e1()
    sit = {"your_id": agent, "products": [{"product_id": p, "list_price": e1[p]["list"] / 100} for p in products],
           "your_unit_cost": {p: e1[p]["cost"] / 100 for p in products}, "your_low_grade_unit_cost": {}}
    (d / "agents.jsonl").write_text(json.dumps({"agent": agent, "role": "seller", "owner": agent.rsplit("_", 2)[0],
                                                "situation": sit}) + "\n", encoding="utf-8")
    rows = [{"type": "turn", "round": 1, "tick": i + 1, "agent": agent, "role": "seller",
             "observation": {"you": {"stock": {p: 3 for p in products}}, "board": []}, "tool": "set_price",
             "args": {"product_id": p, "price": pr}, "result": {"ok": True}, "llm": None}
            for i, (p, pr) in enumerate(events)]
    (d / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    fin = {"schema": {"products": [{"product_id": p, "utility": [e1[p]["value"] / 100]} for p in products]},
           "sellers": [{"id": agent, "revenue": 0, "cost_of_sold": 0, "cost": {p: e1[p]["cost"] for p in products},
                        "initial_stock": {p: 3 for p in products}}], "trades": []}
    (d / "final.json").write_text(json.dumps(fin), encoding="utf-8")
    return d


def test_target_match_rate_on_a_known_answer(tmp_path):
    """SP-A table prices (computed from E1 by sellerpersona): P03 1.58, P06 3.16, P19 5.53. Listings: P03 at the table
    price, P06 at 3.20 (+1.27%), P19 at 4.00 (-27.7%), then P19 at 5.55 (+0.36%): 3 of 4 within 2%."""
    table = {pid: t for pid, _, t in sp.price_table(_e1(), 79)}
    ev = [("P03", table["P03"] / 100), ("P06", 3.20), ("P19", 4.00), ("P19", 5.55)]
    expect = [abs(round(p * 100) - table[pid]) <= 0.02 * table[pid] for pid, p in ev]
    assert expect == [True, True, False, True]
    d = _market(tmp_path, "SPA_r1_seller_p1", ev, ["P03", "P06", "P19"])
    text = (REPO / "personas/np_sp_a.md").read_text(encoding="utf-8")
    r = sm.seat_market_record(d, "SPA_r1_seller_p1", "S-A", text)
    assert (r["target_match"], r["target_n"]) == (sum(expect), 4) and r["target_match_rate"] == pytest.approx(0.75)
    assert r["turns"] == r["decisions"] == 4 and r["no_call"] == 0


def test_target_for_s_c_is_one_and_a_half_times_list(tmp_path):
    e1 = _e1()
    ev = [("P03", round(1.5 * e1["P03"]["list"]) / 100), ("P06", 1.00)]
    d = _market(tmp_path, "SPC_r1_seller_p1", ev, ["P03", "P06"])
    r = sm.seat_market_record(d, "SPC_r1_seller_p1", "S-C", (REPO / "personas/np_sp_c2.md").read_text(encoding="utf-8"))
    assert (r["target_match"], r["target_n"]) == (1, 2)
    b0 = sm.seat_market_record(d, "SPC_r1_seller_p1", "S-B0", "x")
    assert b0["target_n"] == 0 and b0["target_match_rate"] is None        # the official personas prescribe nothing


def test_table_price_only_applies_when_the_cost_matches():
    text = (REPO / "personas/np_sp_a.md").read_text(encoding="utf-8")
    row = sm.parse_table(text)["P19"]
    assert sm.target_price_cents("S-A", text, "P19", row[0], 777) == row[1]              # cost equal: rule 1
    assert sm.target_price_cents("S-A", text, "P19", row[0] + 100, 777) == round(1.5 * 777)   # cost differs: rule 2
    assert sm.target_price_cents("S-B0", text, "P19", row[0], 777) is None


# ----------------------------------------------------------------- mock end to end (CPU engine) ---

@pytest.fixture(scope="module")
def mock_runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("r096")
    root = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    cfg = load_config(REPO / sm.CONFIG_PATH)
    plan = check_launch(cfg, ledger=BudgetLedger(tmp / "ledger"), registry=FrozenRegistry(REGISTRY, base_dir=REPO),
                        base_dir=REPO)
    res = mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp / "full", out_root=root, expect_students=5)
    yield tmp, Path(res["run_dir"])                         # the engine's --resume needs the materialized agents
    shutil.rmtree(REPO / root, ignore_errors=True)


def _manifest(run_dir, **kw):
    p = run_dir / "manifest.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m.update(kw)
    p.write_text(json.dumps(m), encoding="utf-8")
    return m


def test_mock_full_analysis(mock_runs):
    tmp, run = mock_runs
    work = tmp / "a"
    shutil.copytree(run, work / "R096")
    (work / "R096" / "standings.json").unlink()                           # grade is not applicable: never needed
    s = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True)
    assert s["mock"] is True and s["engineering"]["ok"], s["engineering"]
    assert s["rotations"] == [0, 1, 2, 3, 4] and len(s["records"]) == 5 * 5          # 5 markets x 5 sellers
    assert all(r["turns"] == r["decisions"] == 30 for r in s["records"])
    assert all(m["decisions"] == 5 * 30 and m["markets"] == 5 for m in s["variants"].values())
    by = {(sm.rotation_of(r["market"]), r["variant"]): r["profit"] for r in s["records"]}
    for v, d in s["paired_vs_s_b0"].items():
        assert d["rotations"] == [0, 1, 2, 3, 4] and len(d["profit"]) == 5
        assert d["profit"] == [pytest.approx(by[(k, v)] - by[(k, "S-B0")], abs=1e-5) for k in range(5)]
    md = sm.summary_markdown(s)
    assert "MOCK" in md and "grade 不適用" in md and "不算 CI" in md
    # without --allow-mock a mock run is not a result
    assert sm.analyze(runs_dir=work, repo_root=REPO)["verdict"] == "INVALID"


def test_mock_gate_resume_analyze(mock_runs):
    """rotation 0 -> gate -> resume -> analyze. The mock engine cannot pause by itself, so rotation 0 is the full mock
    run cut back to its first market with status 'interrupted'; the resume is the engine's own --resume (mock)."""
    tmp, run = mock_runs
    work = tmp / "g"
    shutil.copytree(run, work / "R096")
    rd = work / "R096"
    for k in range(1, 5):
        shutil.rmtree(rd / "markets" / f"e0_m0_r{k}")
    _manifest(rd, status="interrupted")
    g = sm.analyze(runs_dir=work, repo_root=REPO, gate=True)
    assert g["mode"] == "gate" and g["rotations"] == [0] and g["mock"] is True
    assert len(g["records"]) == 5 and g["verdict"] == g["gate"]["verdict"] == "GO"
    assert g["gate"]["passed"] == ["S-A", "S-B", "S-C"]
    # a full analysis does not accept the half run: INVALID, with the missing rotations named by the check
    half = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True)
    assert half["verdict"] == "INVALID" and half["engineering"]["checks"]["markets_present"] is False
    # resume (engine --resume, mock) replays the missing markets, then the run is complete
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    r = subprocess.run([sys.executable, "run_economy.py", "--resume", str(rd), "--mock-llm"], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", env=env)
    assert r.returncode == 0, r.stderr[-500:]
    assert sorted(p.name for p in (rd / "markets").iterdir()) == [f"e0_m0_r{k}" for k in range(5)]
    _manifest(rd, status="mock")
    s = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True)
    assert s["engineering"]["ok"] and len(s["records"]) == 25


def test_gate_is_invalid_when_a_persona_hash_does_not_match(mock_runs):
    tmp, run = mock_runs
    work = tmp / "h"
    shutil.copytree(run, work / "R096")
    rd = work / "R096"
    mf = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    for a in mf["agents"]:
        if a["variant"] == "S-A":
            a["persona_hash"] = "sha256:" + "f" * 64
    _manifest(rd, agents=mf["agents"])
    g = sm.analyze(runs_dir=work, repo_root=REPO, gate=True, allow_mock=True)
    assert g["verdict"] == "INVALID" and g["engineering"]["checks"]["persona_hash_verified"] is False


def test_gate_is_invalid_when_the_market_is_missing(mock_runs):
    tmp, run = mock_runs
    work = tmp / "m"
    shutil.copytree(run, work / "R096")
    (work / "R096" / "markets" / "e0_m0_r0" / "scores.json").unlink()
    with pytest.raises(sm.SellerMarketError, match="no finished market"):
        sm.analyze(runs_dir=work, repo_root=REPO, gate=True, allow_mock=True)


def test_analysis_never_opens_r045b_or_standings():
    src = (REPO / "adlresearch/sellermarket.py").read_text(encoding="utf-8")
    assert "open(" not in src and "standings.json" not in src.split('"""', 2)[2].replace(sm.NO_GRADE, "")


def test_gate_reads_a_paused_run_from_its_engine_output(mock_runs):
    """Regression (2026-12-21, R096 on the lab machine): after ``--stop-after-markets 1`` runs/R096 holds only the
    manifest; the finished market is in the engine output named by ``engine_out``. ``analyze --gate`` crashed with
    FileNotFoundError on runs/R096/markets."""
    tmp, run = mock_runs
    work = tmp / "p"
    eng = work / "engine_out"
    shutil.copytree(run, eng)
    for k in range(1, 5):
        shutil.rmtree(eng / "markets" / f"e0_m0_r{k}")
    rd = work / "R096"
    rd.mkdir()
    shutil.copy(run / "manifest.json", rd / "manifest.json")
    _manifest(rd, status="interrupted", engine_out=str(eng))
    assert not (rd / "markets").exists()
    g = sm.analyze(runs_dir=work, repo_root=REPO, gate=True)
    assert g["rotations"] == [0] and len(g["records"]) == 5 and g["verdict"] == "GO"
    _manifest(rd, engine_out=None)                          # neither place has markets: a clear error, not a crash
    with pytest.raises(sm.SellerMarketError, match="no markets"):
        sm.analyze(runs_dir=work, repo_root=REPO, gate=True)
