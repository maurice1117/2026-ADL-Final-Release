"""Metrics / export tests (CPU only). Small hand-built tables plus the mock run."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from adlresearch import metrics as mt

MOCK = Path(__file__).parent / "fixtures" / "mock_run_p1"


def row(agent, owner, role, raw, variant="TA", market="m0", repeat=0, replica=None, run="R"):
    return {"run_id": run, "repeat": repeat, "market_id": market, "role": role, "variant": variant,
            "replica": replica, "owner": owner, "agent_id": agent, "raw_score": raw}


def tas(vals, market="m0", repeat=0, role="seller"):
    return [row(f"ta_{role}_p{i+1}", "ta", role, v, market=market, repeat=repeat)
            for i, v in enumerate(vals)]


def test_hand_computed_anchor_and_uncapped():
    # TA raws 10, 20, 40: P10 -> floor(.2)=0 -> 10; P80 -> floor(1.6)=1 -> 20.
    rows = tas([40, 10, 20]) + [row("B0_r1_seller_p1", "B0_r1", "seller", 30, "B0", replica=1),
                                row("B1_r1_seller_p1", "B1_r1", "seller", 0, "B1", replica=1)]
    b = mt.compute_metrics(rows, boot=50)
    a = b.anchors[0]
    assert (a["low_raw"], a["high_raw"], a["tas"]) == (10, 20, 3)
    by = {r["agent_id"]: r for r in b.rows}
    # line: 0.15 + (x-10)*0.7/10  -> 30 gives 1.55 (above 0.85, not capped), 0 gives -0.55
    assert by["B0_r1_seller_p1"]["anchor_score"] == pytest.approx(1.55)
    assert by["B1_r1_seller_p1"]["anchor_score"] == pytest.approx(-0.55)
    assert by["ta_seller_p2"]["anchor_score"] == pytest.approx(0.15)
    assert by["ta_seller_p1"]["anchor_score"] == pytest.approx(0.85 + 20 * 0.07)  # 40 -> 2.25
    assert by["B0_r1_seller_p1"]["rel_ta_diff"] == pytest.approx(30 - 70 / 3)


def test_ta_copies_count_as_one_ta():
    rows = tas([10, 20, 40]) + [row("ta_seller_p1_2", "ta", "seller", 12, market="m1")]
    a = mt.compute_anchors(rows)[("seller", "R:0")]
    # ta_seller_p1 mean = (10+12)/2 = 11 -> sorted 11, 20, 40; anchors 11 and 20
    assert a["tas"] == 3 and (a["low_raw"], a["high_raw"]) == (11, 20)


def test_equal_anchors_give_missing_score():
    rows = tas([5, 5, 5]) + [row("B0_r1_seller_p1", "B0_r1", "seller", 9, "B0", replica=1)]
    b = mt.compute_metrics(rows, boot=10)
    assert all(r["anchor_score"] is None for r in b.rows)


def test_matches_official_report_on_mock_run():
    b = mt.metrics_from_runs([MOCK], boot=20)
    official = json.loads((MOCK / "standings.json").read_text(encoding="utf-8"))
    for s in official["students"]:
        v = [r for r in b.rows if r["owner"] == s["owner"] and r["role"] == s["role"]]
        assert sum(r["anchor_score"] for r in v) / len(v) == pytest.approx(s["grade"], abs=1e-3)
    for role, per in official["anchors"].items():
        for e, anc in per.items():
            mine = next(a for a in b.anchors if a["role"] == role and a["economy"].endswith(f":{e}"))
            assert mine["low_raw"] == pytest.approx(anc["low"]["raw"], abs=0.01)
            assert mine["high_raw"] == pytest.approx(anc["high"]["raw"], abs=0.01)


def test_matches_report_module_standings():
    from adlmarket import report
    rows = [json.loads(l) for l in (MOCK / "scores.jsonl").read_text(encoding="utf-8").splitlines() if l]
    g = SimpleNamespace(low_percentile=10.0, low_score=0.15, high_percentile=80.0, high_score=0.85,
                        model_dump=lambda: {})
    stand = report.standings(rows, g, ("seller", "buyer"))
    b = mt.metrics_from_runs([MOCK], boot=20)
    for ag in stand["agents"]:
        if ag["owner"] == "ta":
            continue
        mine = [r["anchor_score"] for r in b.rows if r["agent_id"] == ag["agent"]]
        assert sum(mine) / len(mine) == pytest.approx(ag["grade"], abs=1e-3)


def test_mock_run_export_and_cli(tmp_path):
    out = tmp_path / "o"
    assert mt.main([str(MOCK), "--out", str(out), "--boot", "20"]) == 0
    for f in ["agent_market_scores.csv", "anchors.csv", "variant_summary.csv", "paired_comparisons.csv",
              "results.json", "SCHEMA.md", "result_summary.md"]:
        assert (out / f).exists(), f
    header = (out / "paired_comparisons.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == mt.PAIRED_COLUMNS
    md = (out / "result_summary.md").read_text(encoding="utf-8")
    for h in ["## 已驗證的事實", "## 可能的解釋", "## 尚未回答的問題", "## 可貼入 tracker 的列"]:
        assert h in md
    out2 = tmp_path / "o2"
    mt.main([str(MOCK), "--out", str(out2), "--boot", "20"])
    for f in ["results.json", "result_summary.md", "paired_comparisons.csv"]:
        assert (out / f).read_bytes() == (out2 / f).read_bytes()


def _synthetic(n_econ=4, markets=2, effect=None, anchors=(0, 50, 100)):
    """Seller table, variants B0-B3, 3 TAs per economy; `effect` is a raw dollar shift per variant;
    per-block noise (+-2 dollars) is deterministic."""
    effect = effect or {"B0": 0.0, "B1": 0.0, "B2": 0.0, "B3": 0.0}
    rows = []
    for e in range(n_econ):
        for m in range(markets):
            mk = f"e{e}_m{m}"
            rows += tas(list(anchors), market=mk, repeat=e)   # anchors 0 and 50 -> 0.15 / 0.85
            for v, eff in effect.items():
                noise = ((e * 7 + m * 3 + len(v) * ord(v[1]) * 3) % 11 - 5) * 0.8
                rows.append(row(f"{v}_r1_seller_p1", f"{v}_r1", "seller", 25 + eff + noise, v, mk, e, 1))
    return rows


def test_bootstrap_reproducible_and_different_seed():
    rows = _synthetic(effect={"B0": 0, "B1": 30, "B2": 0, "B3": 30})
    a = mt.compute_metrics(rows, seed=1, boot=300).paired
    b = mt.compute_metrics(rows, seed=1, boot=300).paired
    c = mt.compute_metrics(rows, seed=2, boot=300).paired
    assert a == b
    assert [p["ci_low_usd"] for p in a] != [p["ci_low_usd"] for p in c]


def test_paired_effects_and_interaction_in_dollars():
    rows = _synthetic(effect={"B0": 0.0, "B1": 30.0, "B2": 0.0, "B3": 5.0})
    p = {x["comparison"]: x for x in mt.compute_metrics(rows, boot=300).paired}
    assert p["B1-B0"]["delta_usd"] == pytest.approx(30, abs=3)
    assert p["B1-B0"]["verdict"] == "effect" and p["B1-B0"]["direction"] == "positive"
    # anchor-score delta is still reported as a reference: 30 dollars * 0.7 / 50 = 0.42
    assert p["B1-B0"]["delta"] == pytest.approx(0.42, abs=0.05)
    assert p["B2-B0"]["verdict"] == "indistinguishable"
    assert p["B3-B2"]["delta_usd"] == pytest.approx(5, abs=3)
    assert p["B3-B2"]["verdict"] == "indistinguishable"            # |5| < $20
    assert p["interaction"]["delta_usd"] == pytest.approx(5 - 30, abs=3)
    assert p["interaction"]["verdict"] == "effect" and p["interaction"]["direction"] == "negative"
    assert p["B1-B0"]["blocks"] == 8 and p["B1-B0"]["blocks_usd"] == 8 and p["B1-B0"]["economies"] == 4
    assert p["B1-B0"]["sd_basis"] == "economy_sd" and p["B1-B0"]["required_economies"] >= 1
    assert p["B1-B0"]["threshold_usd"] == 20.0


def test_negative_effect_in_dollars():
    rows = _synthetic(effect={"B0": 0.0, "B1": 0.0, "B2": -40.0, "B3": 0.0})
    p = {x["comparison"]: x for x in mt.compute_metrics(rows, boot=300).paired}
    assert p["B2-B0"]["verdict"] == "effect" and p["B2-B0"]["direction"] == "negative"
    assert p["B2-B0"]["ci_high_usd"] < 0


def test_verdict_follows_dollars_not_anchor_score():
    # TA anchors 0 and 5 are only $5 apart: a +$10 shift is +1.4 anchor-score (>> 0.10) but only
    # $10 (< $20), so the verdict is indistinguishable; the anchor delta is kept as reference.
    rows = _synthetic(effect={"B0": 0.0, "B1": 10.0, "B2": 0.0, "B3": 0.0}, anchors=(0, 5, 100))
    p = {x["comparison"]: x for x in mt.compute_metrics(rows, boot=200).paired}["B1-B0"]
    assert p["delta"] > 0.10 and p["ci_low"] > 0
    assert p["delta_usd"] == pytest.approx(10, abs=3) and p["verdict"] == "indistinguishable"
    assert "< 20" in p["reason"]


def test_anchor_none_still_gives_dollar_verdict():
    rows = _synthetic(effect={"B0": 0.0, "B1": 30.0, "B2": 0.0, "B3": 0.0}, anchors=(40, 40, 40))
    b = mt.compute_metrics(rows, boot=200)
    assert all(r["anchor_score"] is None for r in b.rows)
    p = {x["comparison"]: x for x in b.paired}["B1-B0"]
    assert p["delta"] is None and p["ci_low"] is None and p["blocks"] == 0
    assert p["blocks_usd"] == 8 and p["verdict"] == "effect" and p["direction"] == "positive"
    assert p["required_economies"] >= 1
    md = b.markdown()
    assert "美元" in md and "2026-12-09" in md and "錨點無法計算" in md


def test_missing_variant_not_estimable():
    rows = [r for r in _synthetic() if not r["agent_id"].startswith("B3")]
    p = {x["comparison"]: x for x in mt.compute_metrics(rows, boot=20).paired}
    assert p["B3-B2"]["delta"] is None and p["B3-B2"]["verdict"] == "indistinguishable"
    assert p["interaction"]["blocks"] == 0


def test_decision_rule_boundaries():
    d = mt.decide
    assert d(20.0, 2.0, 40.0)["verdict"] == "effect"             # delta exactly $20
    assert d(19.99, 2.0, 40.0)["verdict"] == "indistinguishable"
    assert d(30.0, 0.0, 50.0)["verdict"] == "indistinguishable"   # CI just touches 0
    assert d(30.0, -0.0001, 50.0)["verdict"] == "indistinguishable"
    assert d(30.0, 0.0001, 50.0)["verdict"] == "effect"
    assert d(-20.0, -30.0, -1.0) == {"verdict": "effect", "direction": "negative",
                                     "reason": "|delta| >= 20 and CI excludes 0"}
    assert d(-25.0, -30.0, 0.0)["verdict"] == "indistinguishable"  # negative, CI touches 0
    assert d(50.0, None, None)["verdict"] == "indistinguishable"
    assert mt.DOLLAR_THRESHOLD == 20.0 and mt.SCHEMA_VERSION == "4"


def test_required_economies_formula():
    assert mt.required_economies(2.0) == math.ceil((1.959964 + 0.841621) ** 2 * 4 / 400)  # 1
    assert mt.required_economies(20.0) == math.ceil((1.959964 + 0.841621) ** 2)           # 8
    assert mt.required_economies(0.0) == 1
    rows = _synthetic(effect={"B0": 0, "B1": 0, "B2": 0, "B3": 0}, n_econ=3)
    assert all(p["gate"] in ("ok", "report_to_user", "unknown") for p in mt.compute_metrics(rows, boot=20).paired)


def test_schema_only_adds_columns():
    old = ["role", "comparison", "formula", "blocks", "economies", "delta", "ci_low", "ci_high",
           "boot", "seed", "verdict", "direction", "reason", "sd_block", "sd_economy", "sd_basis",
           "required_economies", "gate"]
    assert mt.PAIRED_COLUMNS[:len(old)] == old
    assert {"delta_usd", "ci_low_usd", "ci_high_usd", "blocks_usd", "threshold_usd"} <= set(mt.PAIRED_COLUMNS)


def test_best_of_replicas_flagged_and_primary_is_mean():
    rows = tas([0, 50, 100]) + [
        row("B0_r1_seller_p1", "B0_r1", "seller", 50, "B0", replica=1),    # score .85
        row("B0_r2_seller_p1", "B0_r2", "seller", 0, "B0", replica=2)]     # score .15
    v = mt.compute_metrics(rows, boot=10).variants[0]
    assert v["anchor_score_mean"] == pytest.approx(0.5)
    assert v["anchor_score_best_of_replicas"] == pytest.approx(0.85)
    assert v["best_of_replicas_biased"] is True and v["replicas"] == 2


def test_bad_rows_rejected():
    with pytest.raises(mt.MetricsError):
        mt.compute_metrics([{"run_id": "R"}])


# ------------------------------------------------------------- mechanism comparisons (Round 2) --
def _buyer_rows(dup_delta, miss_delta, n_blocks=4):
    """Buyer table with B0/B1 plus per-block wasted_cash / m_miss / m_negbuy / no_call_rate."""
    rows = []
    for m in range(n_blocks):
        mk = f"e0_m{m}"
        rows += tas([10, 20, 40], market=mk, role="buyer")
        for v, d, ms in (("B0", 0.0, 0.0), ("B1", dup_delta, miss_delta)):
            r = row(f"{v}_r1_buyer_p1", f"{v}_r1", "buyer", 5.0, v, mk, 0, 1)
            wobble = m * 3.0                         # blocks differ so the CI has width
            r.update(m_fail=0.3, m_qv=0.2 + (0.05 + wobble / 100 if v == "B1" else 0.0),
                     wasted_cash=60.0 + (d + wobble if v == "B1" else 0.0),
                     m_miss=0.6 + (ms + wobble / 100 if v == "B1" else 0.0), m_negbuy=5 + m,
                     no_call_rate=0.1)
            rows.append(r)
    return rows


def _mech(rows, **kw):
    return {(x["metric"], x["role"]): x for x in mt.compute_metrics(rows, boot=200, **kw).mechanism}


def test_mechanism_decide_boundaries():
    d = mt.decide_mechanism
    assert d(-20.0, -30.0, -1.0, -20.0)["status"] == "success"           # exactly -$20
    assert d(-19.99, -30.0, -1.0, -20.0)["status"] == "not_success"
    assert d(-0.15, -0.3, -0.01, -0.15)["status"] == "success"           # exactly -0.15
    assert d(-0.1499, -0.3, -0.01, -0.15)["status"] == "not_success"
    assert d(-25.0, -30.0, 0.0, -20.0)["status"] == "not_success"        # CI touches 0
    assert d(-25.0, -30.0, 0.0001, -20.0)["status"] == "not_success"
    assert d(30.0, 20.0, 40.0, -20.0)["status"] == "not_success"         # wrong direction
    assert d(-25.0, None, None, -20.0)["status"] == "not_estimable"      # < 2 blocks
    assert d(-5.0, -9.0, -1.0, None)["status"] == "report_only"


def test_mechanism_comparisons_end_to_end_and_not_in_verdict():
    rows = _buyer_rows(dup_delta=-30.0, miss_delta=-0.2)
    b = mt.compute_metrics(rows, boot=200)
    m = _mech(rows)
    assert m[("M_dup", "buyer")]["status"] == "success" and m[("M_dup", "buyer")]["blocks"] == 4
    assert m[("M_miss", "buyer")]["status"] == "success"
    assert m[("M_negbuy", "buyer")]["status"] == "report_only" and m[("M_negbuy", "buyer")]["delta"] == 0
    assert m[("no_call_rate", "buyer")]["status"] == "report_only"
    # Round 2 D6/D7: descriptive metrics report delta + CI only, never a verdict
    assert m[("M_fail", "buyer")]["status"] == "report_only" and m[("M_fail", "buyer")]["delta"] == 0
    assert m[("M_fail", "buyer")]["threshold"] is None
    assert m[("M_qv", "buyer")]["status"] == "report_only" and m[("M_qv", "buyer")]["delta"] > 0
    assert m[("M_qv", "buyer")]["ci_low"] is not None
    # primary verdict is untouched: raw scores are identical between variants -> indistinguishable
    assert all(p["verdict"] == "indistinguishable" for p in b.paired)
    assert b.results()["mechanism_comparisons"] == b.mechanism
    weak = _mech(_buyer_rows(dup_delta=-10.0, miss_delta=-0.05))
    assert weak[("M_dup", "buyer")]["status"] == "not_success" and weak[("M_miss", "buyer")]["status"] == "not_success"


def test_mechanism_few_blocks_and_missing_and_seed():
    one = _mech(_buyer_rows(-30.0, -0.2, n_blocks=1))
    assert one[("M_dup", "buyer")]["status"] == "not_estimable" and one[("M_dup", "buyer")]["blocks"] == 1
    none = _mech(_synthetic())                           # seller rows carry no mechanism columns
    assert none[("M_miss", "buyer")]["status"] == "not_estimable" and none[("M_miss", "buyer")]["blocks"] == 0
    rows = _buyer_rows(-30.0, -0.2)
    a, c = _mech(rows, seed=1), _mech(rows, seed=2)
    assert a == _mech(rows, seed=1)
    ci = lambda x: (x[("M_dup", "buyer")]["ci_low"], x[("M_dup", "buyer")]["ci_high"])
    assert ci(a) != ci(c)


def test_mechanism_files_written(tmp_path):
    out = mt.compute_metrics(_buyer_rows(-30.0, -0.2), boot=50).write(tmp_path / "o")
    assert json.loads((out / "mechanism_comparisons.json").read_text(encoding="utf-8"))
    head = (out / "mechanism_comparisons.csv").read_text(encoding="utf-8").splitlines()[0]
    assert head == ",".join(mt.MECHANISM_COLUMNS)
    assert "mechanism_comparisons" in json.loads((out / "results.json").read_text(encoding="utf-8"))
