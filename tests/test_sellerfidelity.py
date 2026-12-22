"""NEXT_PHASE_03 ticket 09: F1-F5, T1, T2 (``adlresearch.sellerfidelity``) on constructed markets, and the R101 numbers of
plan 02 §8.1 on the real ``runs/R101`` (skipped when the run is not on this machine; ``runs/`` is not in version control).

CPU only. Expected values are computed in the tests from the same arithmetic the plan states (derivations in comments).
"""
import json
from pathlib import Path

import pytest

from adlresearch import sellerfidelity as sf
from adlresearch import sellermarket as sm

REPO = Path(__file__).resolve().parent.parent
AGENT = "SPD_r1_seller_p1"
# product -> (list price $, unit cost $); the seat's initial stock in units
PRODUCTS = {"P01": (10.0, 4.0), "P02": (20.0, 8.0), "P03": (5.0, 2.0)}
INIT = {"P01": 2, "P02": 3, "P03": 4}


def _situation():
    return {"products": [{"product_id": p, "list_price": lp} for p, (lp, _) in PRODUCTS.items()],
            "your_unit_cost": {p: c for p, (_, c) in PRODUCTS.items()}}


def _seller(init=None):
    return {"id": AGENT, "initial_stock": dict(init or INIT)}


def _turn(tick, rnd, tool=None, pid=None, price=None, ok=True, stock=None, board=(), out=0, reasoning=0, outcome="accepted",
          usage=True, think=""):
    args = {"product_id": pid, "price": price} if tool == "set_price" else {}
    llm = {"outcome": outcome, "reasoning": think or None}
    if usage and outcome == "accepted":
        llm["usage"] = {"output_tokens": out, "reasoning_tokens": reasoning}
    return {"type": "turn", "round": rnd, "tick": tick, "agent": AGENT, "role": "seller", "tool": tool, "args": args,
            "result": {"ok": ok}, "llm": llm,
            "observation": {"you": {"stock": dict(INIT if stock is None else stock)},
                            "board": [{"seller": AGENT, "product_id": p, "price": pr, "in_stock": 1} for p, pr in board]}}


def _events():
    """Round 1 (6 turns) and round 2 (2 turns) of the list-multiple seat (1.3 x list):
    rule prices: P01 13.00, P02 26.00, P03 6.50; floors 1.1 x cost: 4.40, 8.80, 2.20.
    t1 P02 26.00 ok (rule price)                        -> listed
    t2 P99 13.00 fails (not in the product list)        -> F1 (unknown)
    t3 P03 6.50 fails, the observation shows stock 0    -> F1 (zero stock)
    t4 P02 26.00 again, own board row P02 at 26.00      -> F2
    t5 P01 26.00 ok: not P01's rule price 13.00, equals the previous successful price 26.00 of another product -> F3
    t6 wait
    round 2: t7 P01 23.40 = 26.00 x 0.9 ok (markdown, follows the rule); t8 forced wait (round budget used)"""
    zero_p03 = {"P01": 2, "P02": 3, "P03": 0}
    return [
        _turn(1, 1, "set_price", "P02", 26.0, out=100),
        _turn(2, 1, "set_price", "P99", 13.0, ok=False, out=200),
        _turn(3, 1, "set_price", "P03", 6.5, ok=False, stock=zero_p03, out=300),
        _turn(4, 1, "set_price", "P02", 26.0, board=[("P02", 26.0)], out=400),
        _turn(5, 1, "set_price", "P01", 26.0, board=[("P02", 26.0)], out=500, reasoning=50),
        _turn(6, 1, "wait", out=600),
        _turn(7, 2, "set_price", "P01", 23.4, board=[("P02", 26.0), ("P01", 26.0)], out=700),
        _turn(8, 2, "wait", outcome="round_budget_used"),
    ]


LIST13 = sf.Rule("list", 1.3)


def test_constructed_market_f1_to_f5_t1_t2():
    r = sf.classify_seat_market(_events(), AGENT, _situation(), _seller(), LIST13)
    assert (r["f1_unknown"], r["f1_zero_stock"], r["f1"], r["f1_ids"]) == (1, 1, 2, ["P03", "P99"])
    assert r["f2"] == 1
    assert r["f3"] == 1                                   # only t5; t2/t3 are F1, t7 follows the markdown rule
    # F4: P01 and P02 were listed, P03 never (its only call failed): its 4 initial units out of 2 + 3 + 4
    assert (r["f4"], r["f4_of"]) == (INIT["P03"], sum(INIT.values())) == (4, 9)
    # F5: round-1 prices P02 26.00, P01 26.00 (t5). Round 2's last observation: P01, P02 in stock (P03 had no round-1 price).
    # After round 2 P01 is 23.40 < 26.00, P02 still 26.00 -> 1 of 2.
    assert (r["f5_num"], r["f5_den"], r["f5"]) == (1, 2, 0.5)
    assert (r["turns"], r["forced"], r["t1_rate"]) == (8, 1, 1 / 8)
    # T2: turns that reached the model = 7 (the forced one has no usage): output tokens + reasoning tokens
    toks = [100, 200, 300, 400, 500 + 50, 600, 700]
    assert r["t2_turns"] == len(toks) and r["t2_max"] == max(toks) == 700
    assert r["t2_mean"] == pytest.approx(sum(toks) / len(toks))
    assert r["reasoning_mean"] == pytest.approx(50 / 7)


def test_f3_is_only_defined_with_a_rule_and_for_a_different_product():
    assert sf.classify_seat_market(_events(), AGENT, _situation(), _seller(), sf.NO_RULE)["f3"] is None
    # the same price on the SAME product twice is F2 territory, never F3
    ev = [_turn(1, 1, "set_price", "P01", 26.0), _turn(2, 1, "set_price", "P01", 26.0)]
    assert sf.classify_seat_market(ev, AGENT, _situation(), _seller(), LIST13)["f3"] == 0


def test_a_copied_price_on_a_zero_stock_product_is_f1_not_f3():
    """The plan-02 numbers (S-C rotation 4: 10, not 11) come from counting such a call as F1 only."""
    ev = [_turn(1, 1, "set_price", "P02", 26.0),
          _turn(2, 1, "set_price", "P03", 26.0, stock={"P01": 2, "P02": 3, "P03": 0})]
    r = sf.classify_seat_market(ev, AGENT, _situation(), _seller(), LIST13)
    assert (r["f1_zero_stock"], r["f3"]) == (1, 0)


def test_rule_prices_list_multiple():
    lst_c, cost_c = 1000, 400
    t = round(1.3 * lst_c)                                        # 1300
    floor = 1.1 * cost_c                                          # 440
    acc = sf.rule_prices(LIST13, 1, lst_c, cost_c, None)
    assert acc[0] == t and acc[1:] == [max(t * 0.9 ** k, floor) for k in range(1, 6)]
    last = 1170
    acc = sf.rule_prices(LIST13, 2, lst_c, cost_c, last)
    assert acc == [float(t)] + [max(last * 0.9 ** k, floor) for k in range(1, 6)]
    # the floor binds: with cost 1000 cents the 5th markdown of 1300 (767.6) is accepted only as 1.1 x cost = 1100
    assert sf.rule_prices(LIST13, 5, lst_c, 1000, None)[-1] == pytest.approx(1100.0)
    assert 1300 * 0.9 ** 5 < 1100
    assert sf.rule_prices(sf.NO_RULE, 1, lst_c, cost_c, None) == []


def test_rule_prices_sp_d2_follow_the_round_and_the_floor():
    mults = [1.3 * 0.9 ** k for k in range(5)]
    assert [round(m, 2) for m in mults] == [1.3, 1.17, 1.05, 0.95, 0.85] == list(sf.SP_D2_RULE.per_round)
    for rnd, m in enumerate(sf.SP_D2_RULE.per_round, 1):
        assert sf.rule_prices(sf.SP_D2_RULE, rnd, 1000, 400, None) == [max(round(m * 1000), 1.1 * 400)]
        # SP-D2 does not depend on what was listed before
        assert sf.rule_prices(sf.SP_D2_RULE, rnd, 1000, 400, 1234) == sf.rule_prices(sf.SP_D2_RULE, rnd, 1000, 400, None)
    # round 5 with list 5.00 and cost 4.00: 0.85 x 500 = 425 < 1.1 x 400 = 440 -> the floor
    assert sf.rule_prices(sf.SP_D2_RULE, 5, 500, 400, None) == [pytest.approx(440.0)]
    assert sf.rule_prices(sf.SP_D2_RULE, 99, 1000, 400, None) == sf.rule_prices(sf.SP_D2_RULE, 5, 1000, 400, None)


def test_follows_rule_tolerance_is_two_percent():
    assert sf.follows_rule(1326, [1300.0]) and sf.follows_rule(1274, [1300.0])         # 2% of 1300 = 26
    assert not sf.follows_rule(1327, [1300.0]) and not sf.follows_rule(1273, [1300.0])
    assert not sf.follows_rule(1300, [])


def test_sp_d2_copied_price_is_f3_in_the_wrong_round():
    """Round 3's rule price for list 10.00 is 1.05 x = 10.50; 13.00 (round 1's) copied from another product is F3."""
    ev = [_turn(1, 3, "set_price", "P02", 21.0),             # 1.05 x 20.00 = 21.00, follows the round 3 rule
          _turn(2, 3, "set_price", "P01", 21.0)]             # not 10.50, equals the previous price of another product
    r = sf.classify_seat_market(ev, AGENT, _situation(), _seller(), sf.SP_D2_RULE)
    assert r["f3"] == 1


def test_pool_sums_counts_and_weights_tokens_by_turns():
    a = sf.classify_seat_market(_events(), AGENT, _situation(), _seller(), LIST13)
    b = dict(a, f1=0, f1_unknown=0, f1_zero_stock=0, f2=0, f3=0, f4=0, forced=0, turns=10, t2_turns=10, t2_mean=100.0,
             t2_max=900, reasoning_mean=0.0, f5_num=0, f5_den=3)
    p = sf.pool([a, b])
    assert (p["f1"], p["f2"], p["f3"], p["f4"], p["f4_of"]) == (2, 1, 1, 4, 18)
    assert p["t2_mean"] == pytest.approx((a["t2_mean"] * a["t2_turns"] + 100.0 * 10) / (a["t2_turns"] + 10))
    assert p["t2_max"] == 900 and p["t1_rate"] == 1 / 18 and p["markets_with_failure"] == 1
    assert p["f5"] == 1 / 5
    assert sf.pool([dict(a, f3=None)])["f3"] is None


def _write_market(tmp_path, events, name="e0_m0_r0"):
    d = tmp_path / name
    d.mkdir()
    (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return d


def test_thinking_problems(tmp_path):
    """Thinking is read from the reasoning text, not from ``usage.reasoning_tokens``: vLLM leaves that at 0 with thinking
    on (R101: 0 in all 1,496 accepted decisions of the thinking-on TA buyers, 1,467 of them with reasoning text) and R103's
    rotation 0 was judged INVALID by the token-based check. On: >= 90% of the accepted decisions have text. Off: none.
    Forced waits and infrastructure failures are not decisions."""
    assert sf.THINKING_ON_MIN_SHARE == 0.9
    # regression: thinking really on as vLLM reports it -- reasoning text, reasoning_tokens 0 -- is not a problem
    real = [_turn(t, 1, "wait", out=900, reasoning=0, think="I should list P01.") for t in range(1, 11)]
    d = _write_market(tmp_path, real)
    assert sf.thinking_problems(d, AGENT, True) == []
    assert sf.thinking_problems(d, AGENT, False) == [
        f"{d.name}/{AGENT}: thinking off but reasoning text in 10 of 10 decisions (ticks [1, 2, 3, 4, 5])"]
    # 9 of 10 with text = 90%: passes; 8 of 10 does not. Forced / infra turns are not counted. Whitespace is not text.
    extra = [_turn(11, 2, outcome="round_budget_used"), _turn(12, 2, "wait", outcome="infra_error")]
    nine = _write_market(tmp_path, real[:9] + [_turn(10, 1, "wait", think="  ")] + extra, "e0_m0_r1")
    assert sf.thinking_problems(nine, AGENT, True) == []
    eight = _write_market(tmp_path, real[:8] + [_turn(9, 1, "wait"), _turn(10, 1, "wait")] + extra, "e0_m0_r2")
    assert sf.thinking_problems(eight, AGENT, True) == [
        f"{eight.name}/{AGENT}: thinking on but reasoning text in 8 of 10 decisions (need >= 90%)"]
    # thinking off, reasoning tokens reported or not: no text -> fine; and "on" with no text at all is a problem
    off = _write_market(tmp_path, [_turn(1, 1, "wait", reasoning=10), _turn(2, 1, "wait")], "e0_m0_r3")
    assert sf.thinking_problems(off, AGENT, False) == []
    assert sf.thinking_problems(off, AGENT, True) == [
        f"{off.name}/{AGENT}: thinking on but reasoning text in 0 of 2 decisions (need >= 90%)"]


def test_classify_counts_decisions_with_reasoning_text():
    ev = [_turn(1, 1, "wait", think="x"), _turn(2, 1, "wait"), _turn(3, 1, outcome="round_budget_used")]
    r = sf.classify_seat_market(ev, AGENT, _situation(), _seller(), LIST13)
    assert (r["decisions"], r["reasoning_text"]) == (2, 1)
    assert (sf.pool([r, r])["decisions"], sf.pool([r, r])["reasoning_text"]) == (4, 2)


# ----------------------------------------------------------------------------- R101 (real run) ---

R101_DIR = REPO / "runs" / "R101"
needs_r101 = pytest.mark.skipif(not (R101_DIR / "markets").is_dir(), reason="runs/R101 is not on this machine")


def _r101(rot, variant):
    seat = sm.STUDIES["R101"].variants[variant][0]
    return sf.seat_market_fidelity(R101_DIR / "markets" / f"e0_m0_r{rot}", f"{seat}_r1_seller_p1", sf.SEAT_RULES[variant])


@needs_r101
def test_r101_s_e_rotation_3_non_existent_ids_and_never_listed_units():
    r = _r101(3, "S-E")
    # plan 02 §8.1: 22 consecutive `unknown_product` calls (P41 x 21, P40 x 1) and 34 initial units never listed
    assert r["f1_unknown"] == 22 and r["f1_ids"].count("P41") == 1 and {"P40", "P41"} <= set(r["f1_ids"])
    assert r["f4"] == 34
    # F1 as the plan defines it also counts one set_price on a product whose stock the observation shows as 0 (P65, tick 3)
    assert (r["f1_zero_stock"], r["f1"]) == (1, 23)


@needs_r101
def test_r101_s_e_rotation_1_units_never_listed():
    assert _r101(1, "S-E")["f4"] == 19                      # plan 02 §8.1: 19 units never listed


@needs_r101
def test_r101_s_c_rotation_4_copied_price():
    r = _r101(4, "S-C")
    # plan 02 §8.1: from tick 8 on, 10 products listed at 19.43 (the price of the product before it)
    assert r["f3"] == 10 and r["f4"] == 6


@needs_r101
def test_r101_forced_waits_and_no_thinking():
    for rot in range(5):
        for v in ("S-B0", "S-C", "S-D", "S-E"):
            r = _r101(rot, v)
            assert r["forced"] == 0 and r["reasoning_mean"] == 0 and r["turns"] == 30
