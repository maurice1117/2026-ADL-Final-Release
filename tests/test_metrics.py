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


def _synthetic(n_econ=4, markets=2, effect=None):
    """Seller table, variants B0-B3, 3 TAs per economy; per-block noise is deterministic."""
    effect = effect or {"B0": 0.0, "B1": 0.0, "B2": 0.0, "B3": 0.0}
    rows = []
    for e in range(n_econ):
        for m in range(markets):
            mk = f"e{e}_m{m}"
            rows += tas([0, 50, 100], market=mk, repeat=e)   # anchors: 0 and 50 -> score 0.15/0.85
            for v, eff in effect.items():
                noise = ((e * 7 + m * 3 + len(v) * ord(v[1]) * 3) % 5 - 2) * 0.01
                raw = 0 + (0.15 + eff + noise - 0.15) * 50 / 0.7  # anchor score = 0.15 + eff + noise
                rows.append(row(f"{v}_r1_seller_p1", f"{v}_r1", "seller", raw, v, mk, e, 1))
    return rows


def test_bootstrap_reproducible_and_different_seed():
    rows = _synthetic(effect={"B0": 0, "B1": 0.3, "B2": 0, "B3": 0.3})
    a = mt.compute_metrics(rows, seed=1, boot=300).paired
    b = mt.compute_metrics(rows, seed=1, boot=300).paired
    c = mt.compute_metrics(rows, seed=2, boot=300).paired
    assert a == b
    assert [p["ci_low"] for p in a] != [p["ci_low"] for p in c]


def test_paired_effects_and_interaction():
    rows = _synthetic(effect={"B0": 0.0, "B1": 0.3, "B2": 0.0, "B3": 0.1})
    p = {x["comparison"]: x for x in mt.compute_metrics(rows, boot=300).paired}
    assert p["B1-B0"]["delta"] == pytest.approx(0.3, abs=0.05)
    assert p["B1-B0"]["verdict"] == "effect" and p["B1-B0"]["direction"] == "positive"
    assert p["B2-B0"]["verdict"] == "indistinguishable"
    assert p["B3-B2"]["delta"] == pytest.approx(0.1, abs=0.05)
    assert p["interaction"]["delta"] == pytest.approx(0.1 - 0.3, abs=0.05)
    assert p["interaction"]["verdict"] == "effect" and p["interaction"]["direction"] == "negative"
    assert p["B1-B0"]["blocks"] == 8 and p["B1-B0"]["economies"] == 4
    assert p["B1-B0"]["sd_basis"] == "economy_sd" and p["B1-B0"]["required_economies"] >= 1


def test_missing_variant_not_estimable():
    rows = [r for r in _synthetic() if not r["agent_id"].startswith("B3")]
    p = {x["comparison"]: x for x in mt.compute_metrics(rows, boot=20).paired}
    assert p["B3-B2"]["delta"] is None and p["B3-B2"]["verdict"] == "indistinguishable"
    assert p["interaction"]["blocks"] == 0


def test_decision_rule_boundaries():
    d = mt.decide
    assert d(0.10, 0.02, 0.2)["verdict"] == "effect"            # delta exactly 0.10
    assert d(0.0999, 0.02, 0.2)["verdict"] == "indistinguishable"
    assert d(0.15, 0.0, 0.3)["verdict"] == "indistinguishable"   # CI touches 0
    assert d(0.15, -0.0001, 0.3)["verdict"] == "indistinguishable"
    assert d(0.15, 0.0001, 0.3)["verdict"] == "effect"
    assert d(-0.12, -0.2, -0.01) == {"verdict": "effect", "direction": "negative",
                                     "reason": "|delta| >= 0.10 and CI excludes 0"}
    assert d(0.5, None, None)["verdict"] == "indistinguishable"


def test_required_economies_formula():
    assert mt.required_economies(0.1) == math.ceil((1.959964 + 0.841621) ** 2)  # 8
    assert mt.required_economies(0.0) == 1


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
