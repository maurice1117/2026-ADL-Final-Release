"""R112 (EXPERIMENT_PLAN_BUYER_Q_01 §5, §10): R110 against R093 in R105's market design. CPU only (mock-LLM engine).

Expected values are computed in the tests or derived in comments. The market runs and adapters are not in git, so the tests
that need them are skipped where they are missing.
"""
import json
import shutil
import statistics
import uuid
from pathlib import Path

import pytest
import yaml

from adlresearch import BudgetLedger, check_launch
from adlresearch import buyermarket as bm
from adlresearch import l1market as lm
from adlresearch import materialize as mz
from adlresearch import qmarket as qm
from adlresearch.config import load_config, parse_config
from adlresearch.registry import FrozenRegistry

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "experiments" / "frozen_registry.json"
needs_adapters = pytest.mark.skipif(
    not all((REPO / p / "adapter_model.safetensors").is_file() for p, _ in qm.ADAPTERS.values()),
    reason="the R093 / R110 adapters are not on this machine")
R105 = [f"R105{x}" for x in "abcdefgh"]


# ------------------------------------------------------------------------------ design and configs ---

def test_spec_numbers():
    assert [(p.label, p.economy, p.seed, p.runs) for p in qm.PAIRS] == [
        ("E1_s0", "E1", 0, ("R112a", "R112b")), ("E1_s1", "E1", 1, ("R112c", "R112d")),
        ("E7_s0", "E7", 0, ("R112e", "R112f")), ("E7_s1", "E7", 1, ("R112g", "R112h"))]
    assert qm.VARIANTS == ("R093", "R110") and qm.ECONOMY_MIN_USD == -10.0 and bm.NO_CALL_MAX == 0.20
    cfgs = [load_config(REPO / bm.config_path(r)) for p in qm.PAIRS for r in p.runs]
    assert len(cfgs) == 8 and sum(c.compute_budget_gpu_h for c in cfgs) == pytest.approx(5.0)
    # R110 4.4326 (measured) + R111 2.5 (declared) + 5.0 stays under the NP3-BUYER cap
    assert 4.4326 + 2.5 + 5.0 < 13.0 and {c.milestone for c in cfgs} == {"NP3-BUYER"}
    for c in cfgs:
        assert {v.name: (v.lora_ref.path, v.lora_ref.sha256) for v in c.variants} == qm.ADAPTERS
        assert len({v.persona_ref.sha256 for v in c.variants}) == 1


def test_only_the_lora_differs_from_r105():
    """Same item list, seed, seats and opponents as the R105 run of the same letter."""
    for x in "abcdefgh":
        a, b = (load_config(REPO / bm.config_path(f"{s}{x}")) for s in ("R105", "R112"))
        for k in ("role", "phase", "seed", "rotate", "item_list", "ta_anchors", "buyer_mix", "allow_holdout"):
            assert getattr(a, k) == getattr(b, k), (x, k)
        assert [(v.seat_name, v.replicas) for v in a.variants] == [(v.seat_name, v.replicas) for v in b.variants]


@needs_adapters
def test_pair_rules():
    for pair in qm.PAIRS:
        out = qm.check_pair(bm.load_pair(REPO, pair), pair, REPO)
        a, b = pair.runs
        assert out["seats"] == {a: {"R093": "SA", "R110": "SB"}, b: {"R093": "SB", "R110": "SA"}}


@needs_adapters
@pytest.mark.parametrize("edit,needle", [
    (lambda c: c["variants"][1].update(lora_ref=c["variants"][0]["lora_ref"]), "R110: LoRA must be"),
    (lambda c: c["variants"][1].update(seat_name="SA") or c["variants"][0].update(seat_name="SB"), "seat SA"),
    (lambda c: c["variants"][1]["persona_ref"].update(path="personas/np_bp_s.md"), "R110: persona must be"),
    (lambda c: c.update(compute_budget_gpu_h=1.0), "compute_budget_gpu_h"),
    (lambda c: c.update(milestone="NP2-BUYER"), "milestone"),
    (lambda c: c.update(seed=1), "seed must be 0"),
])
def test_pair_rules_refuse(edit, needle):
    cfgs = bm.load_pair(REPO, qm.GATE_PAIR)
    raw = yaml.safe_load((REPO / bm.config_path("R112a")).read_text(encoding="utf-8"))
    edit(raw)
    cfgs["R112a"] = parse_config(raw)
    with pytest.raises(qm.QMarketError, match=needle):
        qm.check_pair(cfgs, qm.GATE_PAIR, REPO)


@pytest.mark.parametrize("verdict", [None, "NO-GO", "INVALID", "GO"])
def test_check_needs_r111_go(tmp_path, verdict, capsys, monkeypatch):
    if verdict:
        (tmp_path / "R111").mkdir()
        (tmp_path / "R111" / "summary.json").write_text(json.dumps({"gate": {"verdict": verdict}}), encoding="utf-8")
    monkeypatch.setattr(qm, "check", lambda *a, **k: {})
    rc = qm.main(["check", "--repo-root", str(REPO), "--runs-dir", str(tmp_path)])
    out = capsys.readouterr()
    assert rc == (0 if verdict == "GO" else 1)
    assert ("R111 GO" in out.out) if verdict == "GO" else ("R111" in out.err)


# ----------------------------------------------------------------------------------------- metrics ---

BUYER = "SA_r1_buyer_p1"


def _row(seller, pid, price):
    return {"seller": seller, "product_id": pid, "price": price, "in_stock": 3}


def _turn(tick, tool, args=None, *, board=(), offers=(), grades=(), need=None, ok=True, outcome="accepted"):
    return {"type": "turn", "agent": BUYER, "tick": tick, "tool": tool, "args": args or {}, "result": {"ok": ok},
            "llm": {"outcome": outcome},
            "observation": {"you": {"cash": 50.0, "utility_of_next_unit": need or {"P1": 10.0, "P2": 5.0}},
                            "board": list(board), "offers_to_you": list(offers),
                            "your_unreviewed_trades": [{"seller": s, "grade": g} for s, g in grades]}}


def test_behaviour_counts():
    """P1's quality varies (value 10, 5.86 under the R092 rule), P2's does not (value 5).
    t1 wait, empty board: the first turn is never an endgame turn
    t2 buy P1 from s1, whose last unit was low, ok            -> varies, known_low, known_low_ok
    t3 the same but it fails                                  -> varies, known_low
    t4 buy P1 from s2 (last unit high)                        -> varies
    t5 s1 delivered low, then high: the last grade counts     -> varies
    t6 buy P2 from s1 (last unit low): quality does not vary  -> nothing
    t7 accept an offer for P1 from s1 (low)                   -> varies, known_low, known_low_ok
    t8 the round budget is used up: not a turn of the model   -> nothing
    t9 wait, only P1 at 9 > 5.86                              -> endgame, endgame_wait
    t10 buy P2, no utility left                               -> endgame, endgame_wrong
    t11 buy two P2 at 6 > 5                                   -> endgame, endgame_wrong
    t12 buy one P2 at 6 > 5: a bad deal but a needed product  -> endgame"""
    buy = lambda s, p, **kw: {"seller_id": s, "product_id": p, **kw}
    b1 = [_row("s1", "P1", 4.0), _row("s2", "P1", 4.0), _row("s1", "P2", 3.0)]
    low, high = [("s1", "low")], [("s1", "low"), ("s1", "high"), ("s2", "high")]
    ev = [
        _turn(1, "wait"),
        _turn(2, "buy_listed", buy("s1", "P1"), board=b1, grades=low),
        _turn(3, "buy_listed", buy("s1", "P1"), board=b1, grades=low, ok=False),
        _turn(4, "buy_listed", buy("s2", "P1"), board=b1, grades=high),
        _turn(5, "buy_listed", buy("s1", "P1"), board=b1, grades=high),
        _turn(6, "buy_listed", buy("s1", "P2"), board=b1, grades=low),
        _turn(7, "accept_offer", {"offer_id": "o1"}, board=b1, grades=low,
              offers=[{"offer_id": "o1", "seller": "s1", "product_id": "P1", "price": 3.0, "qty": 1}]),
        _turn(8, "wait", outcome="round_budget_used"),
        _turn(9, "wait", board=[_row("s1", "P1", 9.0)]),
        _turn(10, "buy_listed", buy("s1", "P2"), board=[_row("s1", "P2", 3.0)], need={"P1": 10.0}),
        _turn(11, "buy_listed", buy("s1", "P2", qty=2), board=[_row("s1", "P2", 6.0)]),
        _turn(12, "buy_listed", buy("s1", "P2"), board=[_row("s1", "P2", 6.0)]),
    ]
    assert qm.behaviour(ev, BUYER, {"P1"}) == {"varies_calls": 5, "known_low": 3, "known_low_ok": 2, "endgame": 4,
                                               "endgame_wait": 1, "endgame_wrong": 2}


@pytest.mark.skipif(not all((REPO / "runs" / r / "manifest.json").is_file() for r in R105),
                    reason="the R105 market runs (not in git) are not present")
def test_r093_baseline_on_r105():
    """R093's own counts, computed 2026-12-31 before any R111 / R112 result with a separate script (known_low through
    diag.load_contexts): 25 known-low buys, 105 endgame turns, 65 of them waits, no wrong purchase."""
    tot = dict.fromkeys(qm.EXTRA, 0)
    for rid in R105:
        rd = REPO / "runs" / rid
        mf = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
        m = next((rd / "markets").iterdir())
        ev = [json.loads(x) for x in (m / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        fin = json.loads((m / "final.json").read_text(encoding="utf-8"))
        varies = {p["product_id"] for p in fin["schema"]["products"] if p["quality_varies"]}
        for b in fin["buyers"]:
            if lm.variant_of(b["id"], mf):
                for k, v in qm.behaviour(ev, b["id"], varies).items():
                    tot[k] += v
    assert (tot["varies_calls"], tot["known_low"]) == (238, 25)
    assert (tot["endgame"], tot["endgame_wait"], tot["endgame_wrong"]) == (105, 65, 0)


# ------------------------------------------------------------------------------------------- rules ---

def _recs(diffs):
    """3 seats per model and run; R093 at 100, 110, 120 and R110 the same plus the run's difference."""
    runs = [r for p in qm.PAIRS for r in p.runs]
    return [{"run_id": r, "variant": v, "surplus": s + (d if v == "R110" else 0)}
            for r, d in zip(runs, diffs) for v in qm.VARIANTS for s in (100, 110, 120)]


def test_differences():
    x = [14, 6, 2, -10, 20, 0, 8, -4]
    d = qm.differences(_recs(x), qm.PAIRS)
    assert list(d["per_run"].values()) == pytest.approx(x) and d["mean"] == pytest.approx(statistics.fmean(x))
    assert d["per_economy"] == pytest.approx({"E1": statistics.fmean(x[:4]), "E7": statistics.fmean(x[4:])})
    se = statistics.stdev(x) / 8 ** 0.5
    assert d["se"] == pytest.approx(se)
    assert d["ci95"] == pytest.approx([d["mean"] - 2.365 * se, d["mean"] + 2.365 * se])


def _case(mean=5.0, e1=5.0, e7=5.0, low=(12, 3), no_call=0.0, wrong=0):
    g = {"no_call_rate": 0.0, "known_low": low[0], "endgame_wrong": 0, "endgame": 50}
    t = {"no_call_rate": no_call, "known_low": low[1], "endgame_wrong": wrong, "endgame": 50}
    return qm.replacement({"mean": mean, "per_economy": {"E1": e1, "E7": e7}}, {"R093": g, "R110": t})


@pytest.mark.parametrize("kw,failed", [
    ({}, []),
    ({"mean": 0.1, "e1": 10.2, "e7": -10.0}, []),                  # exactly -10 is not below -10
    ({"mean": 0.0}, ["1_surplus"]),
    ({"mean": 5.0, "e1": 20.1, "e7": -10.1}, ["1_surplus"]),
    ({"low": (12, 12)}, ["2_known_low"]),
    ({"no_call": 0.20}, []),
    ({"no_call": 0.21}, ["3_floor"]),
    ({"wrong": 1}, ["3_floor"]),
])
def test_replacement_rules(kw, failed):
    r = _case(**kw)
    assert [k for k, v in r["rules"].items() if not v["pass"]] == failed and r["suggest_replace"] == (not failed)


def test_gate_rule_ignores_surplus():
    assert qm.gate_rule({"no_call_rate": 0.20, "surplus_mean": -500.0}, True) == "GO"
    assert qm.gate_rule({"no_call_rate": 0.21}, True) == "NO-GO"
    assert qm.gate_rule({"no_call_rate": 0.0}, False) == "INVALID"


# ---------------------------------------------------------------------------- mock end to end (CPU) ---

@pytest.fixture(scope="module")
def mock112(tmp_path_factory):
    if not all((REPO / p / "adapter_model.safetensors").is_file() for p, _ in qm.ADAPTERS.values()):
        pytest.skip("the R093 / R110 adapters are not on this machine")
    tmp = tmp_path_factory.mktemp("r112")
    root = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    reg = FrozenRegistry(REGISTRY, base_dir=REPO)

    def run(pairs):
        for pair in pairs:
            for cfg in bm.load_pair(REPO, pair).values():
                plan = check_launch(cfg, ledger=BudgetLedger(tmp / "ledger"), registry=reg, base_dir=REPO)
                mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp / "runs", out_root=root, expect_students=6)

    run([qm.GATE_PAIR])
    yield tmp / "runs", run
    shutil.rmtree(REPO / root, ignore_errors=True)


def test_mock_gate_then_full(mock112, capsys):
    runs, run_rest = mock112
    cli = lambda cmd, *x: qm.main([cmd, "--repo-root", str(REPO), "--runs-dir", str(runs), *x])
    assert cli("gate") == 3 and "INVALID" in capsys.readouterr().out       # a mock run is never accepted as a result
    assert cli("gate", "--allow-mock") == 0 and "GO (MOCK)" in capsys.readouterr().out
    g = json.loads((runs / "R112_gate" / "summary.json").read_text(encoding="utf-8"))
    assert g["engineering"]["ok"], g["engineering"]
    assert g["runs"] == ["R112a", "R112b"] and len(g["seat_markets"]) == 12 and "replacement" not in g
    assert cli("analyze", "--allow-mock") == 1 and "no manifest" in capsys.readouterr().err
    run_rest(qm.PAIRS[1:])
    assert cli("analyze", "--allow-mock") == 0
    s = json.loads((runs / "R112_analysis" / "summary.json").read_text(encoding="utf-8"))
    assert s["engineering"]["ok"], s["engineering"]
    assert len(s["seat_markets"]) == 48 and {g["seat_markets"] for g in s["groups"].values()} == {24}
    assert s["difference"]["mean"] == pytest.approx(s["groups"]["R110"]["surplus_mean"] - s["groups"]["R093"]["surplus_mean"])
    md = (runs / "R112_analysis" / "summary.md").read_text(encoding="utf-8")
    for needle in ("MOCK", "是否建議替換", "損失拆解", "由使用者決定", s["verdict"]):
        assert needle in md, needle
    # an adapter swapped behind the config's back is an engineering failure
    p = runs / "R112c" / "manifest.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    next(a for a in m["agents"] if a["variant"] == "R110")["lora_hash"] = lm.R093_ADAPTER_SHA256
    p.write_text(json.dumps(m), encoding="utf-8")
    s = qm.analyze(runs_dir=runs, repo_root=REPO, allow_mock=True)
    assert s["verdict"] == "INVALID" and not s["engineering"]["checks"]["lora_hash_verified"] and "replacement" not in s
    assert "INVALID" in qm.summary_markdown(s)


# ---------------------------------------------------------------------------------------- runbook ---

def test_runbook_section_19():
    text = (REPO / "docs/research/LAB_3090_RUNBOOK.md").read_text(encoding="utf-8")
    sec = text.split("\n## 19. R112", 1)[1].split("\n## 20.", 1)[0]
    for needle in ("git fetch origin", "<完整 sha>", "preflight", "--milestone NP3-BUYER --budget-gpu-h 0.625",
                   "qmarket check", "qmarket gate &&", "--resume", "/mnt/c/Users/oplab/Desktop", "R111 = GO"):
        assert needle in sec, needle
