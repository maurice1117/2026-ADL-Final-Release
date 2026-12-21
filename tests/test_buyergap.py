"""NEXT_PHASE_02 ticket 08: the static replay of adlresearch.buyergap on a constructed two-product market."""
import pytest

from adlresearch import buyergap as bg


def _market():
    """Seller s lists A (value 10, price 4, 1 unit) and B (value 8, price 3, 5 units) at tick 1. Another buyer takes
    the only A at tick 2. Expected values below are computed from these numbers in the test, not by hand."""
    fin = {"schema": {"low_utility": 0.4, "products": []},
           "sellers": [{"id": "s", "initial_stock": {"A": 1, "B": 5}}],
           "buyers": [{"id": "me", "budget": 10000}],
           "trades": [{"tick": 2, "seller": "s", "buyer": "x", "product": "A", "qty": 1, "price": 400, "via": "board"}]}
    tr = [{"tick": 1, "agent": "s", "tool": "set_price", "args": {"product_id": "A", "price": 4.0}, "result": {"ok": True}},
          {"tick": 1, "agent": "s", "tool": "set_price", "args": {"product_id": "B", "price": 3.0}, "result": {"ok": True}}]
    return {"fin": fin, "tr": tr, "ev": [], "val": {"A": 1000, "B": 800}, "cost": {"A": 100, "B": 100}, "low_u": 0.4}


def test_max_net_loses_the_race_then_buys_the_other_product():
    r = bg.replay(_market(), "me")
    # tick 2: A (net 6) beats B (net 5) but the other buyer takes the only unit -> fail; tick 3: buys B
    assert (r["bought"], r["failed"]) == (1, 1) and r["surplus"] == pytest.approx((800 - 300) / 100)
    assert r["idle"] == bg.TICKS - 2                      # tick 1 (empty board) and every tick after B is owned


def test_oracle_and_stock_weighting_avoid_the_lost_race():
    m = _market()
    for r in (bg.replay(m, "me", oracle=True), bg.replay(m, "me", bg.make_stock_weighted(2))):
        # A scores 6 x min(1, 1/2) = 3 < B's 5 x 1, so B is taken at tick 2; A is gone afterwards
        assert (r["bought"], r["failed"]) == (1, 0) and r["surplus"] == pytest.approx(5.0)


def test_forbidden_sources_are_refused(tmp_path):
    with pytest.raises(ValueError):
        bg.load_market(tmp_path / "R045b" / "markets" / "e0_m0")
