"""Trajectory analyzer tests (CPU only). The synthetic run is hand-built, see
tests/fixtures/make_synthetic_analyzer_run.py."""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from make_synthetic_analyzer_run import B, S, build  # noqa: E402

from adlresearch import analyzer as an  # noqa: E402

MOCK = Path(__file__).parent / "fixtures" / "mock_run_p1"


@pytest.fixture
def syn(tmp_path):
    return build(tmp_path / "syn")


def _labels(bundle, agent):
    return {l["class"] for l in bundle.labels if l["agent_id"] == agent}


def _row(bundle, agent):
    return next(r for r in bundle.agent_markets if r["agent_id"] == agent)


def test_mock_fixture_end_to_end(tmp_path):
    b = an.analyze(MOCK)
    out = b.write(tmp_path / "out")
    for f in ("turns.csv", "agent_markets.csv", "failure_distribution.csv", "failure_labels.csv",
              "annotation_sample.csv", "analysis_summary.json"):
        assert (out / f).exists()
    assert len(list((out / "excerpts").glob("F*.md"))) == 7
    assert {r["variant"] for r in b.agent_markets} == {"B0", "B1", "TA"}
    s = _row(b, "B0_r1_seller_p1")
    assert s["lora_hash"].startswith("sha256:") and s["persona_hash"].startswith("sha256:")
    assert s["truncation_rate"] is None            # no inference.jsonl in a mock run
    assert s["anchor_score"] is None and s["rel_ta_diff"] is not None
    assert len(b.turns) == 450


def test_missing_is_not_zero(tmp_path):
    b = an.analyze(MOCK)
    b.write(tmp_path / "o")
    text = (tmp_path / "o" / "agent_markets.csv").read_text(encoding="utf-8")
    assert "missing" in text
    rows = list(csv.DictReader(text.splitlines()))
    assert {c for c in an.METRIC_COLUMNS} == set(rows[0])
    assert rows[0]["truncation_rate"] == "missing"


def test_deterministic(tmp_path):
    for n in ("a", "b"):
        an.analyze(MOCK, seed=3).write(tmp_path / n)
    names = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    assert names
    for rel in names:
        assert (tmp_path / "a" / rel).read_bytes() == (tmp_path / "b" / rel).read_bytes(), rel


def test_seller_failures_labelled(syn):
    b = an.analyze(syn)
    assert {"F1", "F3", "F6"} <= _labels(b, S)
    r = _row(b, S)
    assert r["no_call_turns"] == 1 and r["below_cost_units"] == 2
    assert r["low_grade_delivered"] == 1 and r["variant"] == "B0" and r["persona_hash"] == "sha256:p"
    assert r["turns_before_first_sale"] == 1
    assert r["private_state_usage"] == 0.25


def test_buyer_failures_labelled(syn):
    b = an.analyze(syn)
    assert {"F3", "F4", "F6"} <= _labels(b, B)
    r = _row(b, B)
    assert r["duplicate_units"] == 1 and r["wasted_cash"] == 3.0
    assert r["overpay_count"] == 1 and r["overpay_amount"] == 5.0
    assert r["low_grade_received"] == 1 and r["turns_before_first_purchase"] == 0


def test_inference_metrics(syn):
    b = an.analyze(syn)
    r = _row(b, S)
    assert r["truncation_rate"] == 0.25 and r["json_repair_rate"] == 0.25
    t = [t for t in b.turns if t["agent_id"] == S]
    assert t[1]["no_call"] and t[1]["truncated"] and t[1]["output_tokens"] == 512
    assert t[2]["json_repaired"] is True
    assert _row(b, B)["truncation_rate"] is None     # no model calls logged for the buyer


def test_clean_agent_not_flagged():
    b = an.analyze(MOCK)
    assert not (_labels(b, "B0_r1_seller_p1") & {"F1", "F3", "F4", "F6"})


def test_sampling_and_annotations(tmp_path, syn):
    b = an.analyze(MOCK, seed=1)
    assert b.sample and all(r["variant"] != "TA" for r in b.sample)
    assert b.sample == an.analyze(MOCK, seed=1).sample
    ann = tmp_path / "ann.csv"
    ann.write_text("market_id,agent_id,label\ne0_m0,B0_r1_seller_p1,F5\ne0_m0,B1_r1_seller_p1,none\n",
                   encoding="utf-8")
    d = an.analyze(MOCK, annotations=ann).distribution
    b0 = next(x for x in d if x["variant"] == "B0")
    assert b0["F5_n"] == 1 and b0["manual_labelled"] == 1 and b0["F7_n"] == 0
    bad = tmp_path / "bad.csv"
    bad.write_text("market_id,agent_id,label\ne0_m0,x,F9\n", encoding="utf-8")
    with pytest.raises(an.AnnotationError):
        an.analyze(MOCK, annotations=bad)


def test_excerpts_at_most_three(syn):
    b = an.analyze(syn)
    for cls, text in b.excerpts.items():
        assert text.count("## Excerpt") <= an.EXCERPTS_PER_CLASS
    assert "## Excerpt 1" in b.excerpts["F1"] and "NO CALL" in b.excerpts["F1"]


def test_cli(tmp_path):
    assert an.main([str(MOCK), "--out", str(tmp_path / "cli")]) == 0
    assert (tmp_path / "cli" / "turns.csv").exists()


# ------------------------------------------------------------ mechanism metrics (M_miss, M_negbuy) --

def _obs(util, board):
    return {"you": {"utility_of_next_unit": util},
            "board": [{"seller": s, "product_id": p, "price": pr, "in_stock": q} for s, p, pr, q in board]}


def _t(obs, tool="wait", args=None, res=None):
    return (obs, tool, args or {}, res or {"ok": True})


def test_mechanism_gap_exactly_threshold_is_miss():
    o = _obs({"A": 30.0, "B": 25.0}, [("s", "A", 5.0, 1), ("s", "B", 5.0, 1)])
    buy = _t(o, "buy_listed", {"seller_id": "s", "product_id": "B", "qty": 1},
             {"ok": True, "data": {"total": 15.0}})          # realised 10 vs best 25 -> gap 15
    near = _t(_obs({"A": 20.0, "B": 25.0}, [("s", "A", 5.0, 1), ("s", "B", 10.0, 1)]),
              "buy_listed", {"seller_id": "s", "product_id": "B", "qty": 1},
              {"ok": True, "data": {"total": 10.0}})          # realised 15 vs best 15 -> gap 0
    exact = _t(_obs({"A": 20.0, "B": 10.0}, [("s", "A", 5.0, 1), ("s", "B", 5.0, 1)]),
               "buy_listed", {"seller_id": "s", "product_id": "B", "qty": 1},
               {"ok": True, "data": {"total": 5.0}})          # realised 5 vs best 15 -> gap exactly 10
    assert an.mechanism_metrics([buy]) == (1.0, 0)
    assert an.mechanism_metrics([near]) == (0.0, 0)
    assert an.mechanism_metrics([exact]) == (1.0, 0)


def test_mechanism_missing_key_wait_and_failed_buy():
    # missing utility key = 0: the item is not a candidate, and buying it is a negative buy
    o = _obs({"A": 12.0}, [("s", "A", 1.0, 1), ("s", "Z", 1.0, 1)])
    dup = _t(o, "buy_listed", {"seller_id": "s", "product_id": "Z", "qty": 1},
             {"ok": True, "data": {"total": 1.0}})
    assert an.mechanism_metrics([dup]) == (1.0, 1)             # best 11, realised -1
    wait = _t(o)                                               # best 11, realised 0 -> miss
    failed = _t(o, "buy_listed", {"seller_id": "s", "product_id": "A", "qty": 1},
                {"ok": False, "error": "x"})
    assert an.mechanism_metrics([wait, failed]) == (1.0, 0)
    small = _t(_obs({"A": 12.0}, [("s", "A", 5.0, 1)]))        # best 7 < 10
    out_of_stock = _t(_obs({"A": 50.0}, [("s", "A", 1.0, 0)]))
    assert an.mechanism_metrics([small, out_of_stock]) == (0.0, 0)


def test_mechanism_qty_and_no_events():
    o = _obs({"A": 4.0}, [("s", "A", 5.0, 3)])
    multi = _t(o, "buy_listed", {"seller_id": "s", "product_id": "A", "qty": 2},
               {"ok": True, "data": {"total": 10.0}})
    assert an.mechanism_metrics([multi]) == (0.0, 2)           # unit 5 > utility 4 -> 2 negative units
    assert an.mechanism_metrics([(None, "wait", {}, {"ok": True})]) == (None, None)
    assert an.mechanism_metrics([]) == (None, None)


def test_mechanism_columns_buyer_vs_seller(syn):
    b = an.analyze(syn)
    assert _row(b, S)["m_miss"] is None and _row(b, S)["m_negbuy"] is None
    b = an.analyze(MOCK)
    buyers = [r for r in b.agent_markets if r["role"] == "buyer"]
    assert all(r["m_miss"] is None or 0 <= r["m_miss"] <= 1 for r in buyers)
