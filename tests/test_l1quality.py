"""R109 labels (adlresearch/l1quality.py). Expected nets are computed here from the registered table
(EXPERIMENT_PLAN_BUYER_V2_01.md section 2): net = utility x (1 - 0.6 p) - price."""
import copy
from pathlib import Path

import pytest

from adlresearch import l1data, l1quality as lq

REPO = Path(__file__).resolve().parent.parent
LIST = {"P1": 10.0, "P2": 10.0, "P3": 10.0}


def _obs(board, nxt=None, trades=(), offers=(), cash=100.0):
    return {"round": 1, "you": {"cash": cash, "utility_of_next_unit": nxt or {"P1": 20.0, "P2": 20.0, "P3": 20.0}},
            "board": board, "offers_to_you": list(offers), "your_unreviewed_trades": list(trades)}


def _l(seller, pid, price, stock=5):
    return {"seller": seller, "product_id": pid, "price": price, "in_stock": stock}


def test_registered_table():
    assert [lq.p_low(r, None) for r in (0.69, 0.7, 0.9, 1.05, 1.3)] == [31 / 32, 15 / 18, 37 / 135, 1 / 6, 1 / 6]
    assert lq.p_low(0.5, "high") == 0.05 and lq.p_low(1.3, "low") == 0.90
    assert lq.CHANGED == {"train": 147, "val": 48} and lq.ROWS == {"train": 1242, "val": 297}


def test_net_uses_the_price_signal_then_the_sellers_last_grade():
    board = [_l("S1", "P1", 10.0), _l("S2", "P2", 10.0)]
    c = {x["seller"]: x["net"] for x in lq.candidates(_obs(board), {"P1"}, LIST)}
    assert c["S1"] == pytest.approx(20 * (1 - 0.6 * 37 / 135) - 10) and c["S2"] == pytest.approx(10.0)
    trades = [{"trade_id": "t1", "seller": "S1", "grade": "high"}, {"trade_id": "t2", "seller": "S1", "grade": "low"}]
    c = lq.candidates(_obs(board, trades=trades), {"P1"}, LIST)
    assert c[0]["net"] == pytest.approx(20 * (1 - 0.6 * 0.9) - 10)          # the last grade counts


def test_a_seller_that_delivered_low_is_avoided_and_an_honest_one_is_not_discounted():
    board = [_l("S1", "P1", 9.0), _l("S2", "P1", 9.5)]
    pick = lambda t: lq.to_call(lq.label_quality(_obs(board, trades=t), {"P1"}, LIST))[1]["seller_id"]
    assert pick([]) == "S1"
    assert pick([{"trade_id": "t", "seller": "S1", "grade": "low"}]) == "S2"


def test_contested_best_gives_way_and_wait_when_nothing_is_positive():
    board = [_l("S1", "P1", 5.0, stock=1), _l("S2", "P2", 8.0)]
    assert lq.to_call(lq.label_quality(_obs(board), set(), LIST)) == \
        ("buy_listed", {"seller_id": "S2", "product_id": "P2", "qty": 1})
    assert lq.label_quality(_obs(board[:1]), set(), LIST)["seller"] == "S1"   # kept when there is no alternative
    assert lq.to_call(lq.label_quality(_obs([_l("S1", "P1", 25.0)]), set(), LIST)) == ("wait", {})


def test_offer_uses_its_sellers_history():
    offers = [{"offer_id": "o1", "seller": "S1", "product_id": "P1", "price": 9.0, "qty": 1}]
    t = [{"trade_id": "t", "seller": "S1", "grade": "low"}]
    assert lq.to_call(lq.label_quality(_obs([], offers=offers), {"P1"}, LIST)) == ("accept_offer", {"offer_id": "o1"})
    c = lq.candidates(_obs([], offers=offers, trades=t), {"P1"}, LIST)
    assert c[0]["net"] == pytest.approx(20 * (1 - 0.6 * 0.9) - 9.0)


_DATA = (REPO / "runs/R045a/markets").is_dir() and (REPO / "training/data/r093/train.jsonl.gz").is_file()


@pytest.fixture(scope="module")
def built():
    if not _DATA:
        pytest.skip("runs/ and training/data/r093 (not in git) are not present")
    base, info = lq.load_base(REPO / "training/data/r093")
    return base, info, lq.build(base, [REPO / "runs" / r for r in lq.RUNS])


def test_real_build_matches_the_plan(built):
    base, _, res = built
    assert res["changed"] == lq.CHANGED and len(res["rows"]) == sum(lq.ROWS.values())
    assert all(c["ok"] for c in res["checks"].values()), res["checks"]
    assert all("tokens" not in r["meta"] for r in res["rows"])              # stale counts must not reach the trainer
    same = [r for r in res["rows"] if not r["meta"]["quality_changed"]]
    by = {b["id"]: b for b in base}
    assert len(same) == 1344 and all(r["target"] == by[r["id"]]["target"] for r in same)


def test_compare_catches_a_changed_prompt_or_an_unmarked_label(built):
    base, _, res = built
    rows = copy.copy(res["rows"][:50])
    assert lq.compare(rows, base[:50])["ok"]
    rows[0] = {**rows[0], "messages": rows[0]["messages"][:-1]}
    assert not lq.compare(rows, base[:50])["ok"]
    i = next(i for i, r in enumerate(res["rows"]) if r["meta"]["quality_changed"])
    r = res["rows"][i]
    assert not lq.compare([{**r, "meta": {**r["meta"], "quality_changed": False}}], [base[i]])["ok"]


def test_gate_stays_pending_until_the_token_checks(built):
    checks = {**built[2]["checks"], "Q9": {"ok": True}}
    assert l1data.gate_b(checks)["verdict"] == "PENDING"
    assert set(l1data.gate_b(checks)["pending"]) == {"Q1", "Q1b", "Q2", "Q3_rendered", "Q5", "Q6"}


def test_the_trainer_loads_what_write_leaves(built, tmp_path):
    """Regression: the first version wrote no manifest.json and the trainer refuses a folder without one."""
    import sys
    sys.path.insert(0, str(REPO / "training"))
    from sft.l1_samples import load_l1_samples
    base, info, res = built
    tokens = {b["id"]: b["meta"]["tokens"] for b in base}                   # prompts are the base's; close enough here
    rows = [{**r, "meta": {**r["meta"], "tokens": tokens[r["id"]]}} for r in res["rows"]]
    q = {"run_id": lq.RUN_ID, "checks": {**res["checks"], "Q9": {"ok": True}}, "base": {"files": info["files"]}}
    lq.write(tmp_path, rows, q, "tokcheck")
    train, val, files = load_l1_samples(tmp_path)[:3]
    assert (len(train), len(val)) == (1242, 297)
