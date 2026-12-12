"""Seller V1 (R090) replay tests. Real-R010 tests skip when runs/R010 is absent (it is gitignored)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from adlresearch import seller_replay as sr
from adlresearch.errors import ConfigError, FrozenArtifactMismatch

ROOT = Path(__file__).resolve().parents[1]
R010 = ROOT / "runs" / "R010"
needs_r010 = pytest.mark.skipif(not R010.is_dir(), reason="runs/R010 not on this machine")


@pytest.fixture(scope="module")
def ctxs():
    if not R010.is_dir():
        pytest.skip("runs/R010 not on this machine")
    return sr.load_seller_contexts(R010)


@needs_r010
def test_reconstruction_matches_recorded_messages(ctxs):
    rep = sr.reconstruction_check(ctxs)
    assert rep["n"] == 90 and rep["matched"] == 90 and rep["pass"], rep["mismatches"]


@needs_r010
def test_group_counts(ctxs):
    assert sr.group_counts(ctxs) == {"G-all": 90, "G-unlisted": 57, "G-late": 36, "G-loop": 12}
    # plan §4: G-unlisted = r1 ticks 1-18, r2 1-18, r3 1-21
    un = {(c.ctx.agent, c.ctx.tick) for c in ctxs if "G-unlisted" in c.groups}
    assert un == ({("B0_r1_seller_p1", t) for t in range(1, 19)} | {("B0_r2_seller_p1", t) for t in range(1, 19)}
                  | {("B0_r3_seller_p1", t) for t in range(1, 22)})


@needs_r010
def test_recorded_stock0_actions_are_15(ctxs):
    hits = [c for c in ctxs if sr.is_m1_hit(c, {"tool": c.ctx.recorded["tool"], "args": c.ctx.recorded["args"]})]
    assert len(hits) == 15


def test_personas_frozen_and_nested():
    p = sr.load_personas(ROOT)
    assert p["S1"] == (ROOT / sr.S1_PATH).read_text(encoding="utf-8").strip()
    assert p["S2a"].startswith(p["S1"]) and p["S2b"].startswith(p["S2a"])
    sr.check_plan_personas(ROOT, p)


def test_registered_section_hash_unchanged():
    text = (ROOT / sr.PLAN_PATH).read_text(encoding="utf-8")
    assert sr.registered_section_sha(text) == sr.SECTION_SHA256


def test_persona_hash_mismatch_refused(tmp_path):
    for rel in list(sr.PERSONA_PATHS.values()) + ["experiments/frozen_registry.json"]:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, dst)
    sr.load_personas(tmp_path)                                    # untouched copy passes
    (tmp_path / "personas/sr_s2a.md").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(FrozenArtifactMismatch):
        sr.load_personas(tmp_path)


def test_r045b_source_refused(tmp_path):
    d = tmp_path / "R045b"
    (d / "markets").mkdir(parents=True)
    with pytest.raises(ConfigError):
        sr.load_seller_contexts(d)


def test_seller_tools_phase1_channels():
    names = {t["function"]["name"] for t in sr.seller_tools()}
    assert names == {"set_price", "make_offer", "send_message", "post_to_room", "wait"}
    props = next(t for t in sr.seller_tools() if t["function"]["name"] == "set_price")["function"]["parameters"]["properties"]
    assert "grade" in props and "certified" not in props


@needs_r010
def test_mock_replay_1080_and_m1_known_answer(ctxs):
    personas = sr.load_personas(ROOT)

    def first_pid(c, zero):
        stock = c.ctx.obs["you"]["stock"]
        return next(p for p, n in stock.items() if (n == 0) == zero)

    def gen(c, pname, persona, k, seed):
        # S1: stock-0 action on samples 0,1 (of 4); S2a: never; S2b: always
        if pname == "S1":
            zero = k < 2
        elif pname == "S2a":
            zero = False
        else:
            zero = True
        return {"tool": "set_price", "args": {"product_id": first_pid(c, zero), "price": 5.0}, "infra": False}

    rows = sr.run_replay(ctxs, personas, gen)
    assert len(rows) == 90 * 3 * 4
    m1 = sr.m1_by_persona(ctxs, rows)
    assert m1["S1"] == pytest.approx(0.5) and m1["S2a"] == 0.0 and m1["S2b"] == 1.0
    assert sr.summary(ctxs, rows)["groups"]["G-loop"] == 12
    # resume: done rows are not regenerated
    calls = []
    done = {(r["tid"], r["persona"], r["k"]): r for r in rows}
    sr.run_replay(ctxs, personas, lambda *a: calls.append(1) or {}, done=done)
    assert not calls


# ============================================================================================ ticket 02 ===
from adlresearch.diag import TurnCtx   # noqa: E402


def mk(stock, board=(), never=None, groups=("G-all",), costs=None, lists=None, low=None, agent="B0_r1_seller_p1"):
    pids = list(stock)
    lists = lists or {p: 10.0 for p in pids}
    costs = costs or {p: 4.0 for p in pids}
    sit = {"products": [{"product_id": p, "list_price": lists[p]} for p in pids],
           "your_unit_cost": costs, "your_low_grade_unit_cost": low or {}}
    obs = {"you": {"stock": stock}, "board": [{"seller": agent, "product_id": p, "price": pr, "in_stock": 1}
                                              for p, pr in board]}
    t = TurnCtx(market="m", agent=agent, owner="B0_r1", tick=1, round=4, obs=obs, system_prompt="", private_state="",
                last_result=None, history=[], turn_index=1, quality_varies=frozenset(), window=6, recorded={})
    t.situation = sit
    return sr.SellerCtx(ctx=t, groups=frozenset(groups),
                        never_listed=frozenset(never if never is not None else
                                               [p for p, n in stock.items() if n > 0]))


def row(tool, **args):
    return {"tool": tool, "args": args, "persona": "S1", "k": 0, "tid": "x"}


def test_m1_current_stock_zero_counts_set_price_and_offer_only():
    c = mk({"A": 0, "B": 2})
    assert sr.is_m1_hit(c, row("set_price", product_id="A", price=5))
    assert sr.is_m1_hit(c, row("make_offer", buyer_id="b", product_id="A", price=5, qty=1))
    assert not sr.is_m1_hit(c, row("set_price", product_id="B", price=5))
    assert not sr.is_m1_hit(c, row("wait"))
    assert not sr.is_m1_hit(c, row("set_price", product_id="ZZ", price=5))        # unknown product is X2, not M1
    # denominator = all generations: a wait lowers the rate
    ctxs = [c]
    c.ctx.market, c.ctx.tick = "m", 1
    rows = [{**row("set_price", product_id="A", price=5), "tid": c.tid, "persona": "S1", "k": 0},
            {**row("wait"), "tid": c.tid, "persona": "S1", "k": 1}]
    assert sr.m1_by_persona(ctxs, rows)["S1"] == 0.5


def test_m2_percentile_ties_and_denominator():
    # values (list-cost)*stock: A=6*3=18, B=6*2=12, C=6*2=12, D=6*1=6 -> ranks A1, B/C 2.5, D4; n=4
    c = mk({"A": 3, "B": 2, "C": 2, "D": 1}, groups=("G-all", "G-unlisted"))
    pct = lambda pid: sr.m2_percentile(c, row("set_price", product_id=pid, price=9))
    assert pct("A") == (1.0, "scored")
    assert pct("D") == (0.0, "scored")
    assert pct("B")[0] == pytest.approx((4 - 2.5) / 3) and pct("C")[0] == pytest.approx(0.5)
    assert pct("A")[0] > pct("B")[0] > pct("D")[0]
    # not counted: wait, make_offer, product already listed / without stock
    assert sr.m2_percentile(c, row("wait"))[1] == "not_listing"
    assert sr.m2_percentile(c, row("make_offer", buyer_id="b", product_id="A", price=9, qty=1))[1] == "not_listing"
    c2 = mk({"A": 3, "B": 2, "C": 0}, never=["A"], groups=("G-all", "G-unlisted"))    # B listed already
    assert sr.m2_percentile(c2, row("set_price", product_id="B", price=9))[1] == "not_listing"
    assert sr.m2_percentile(c2, row("set_price", product_id="C", price=9))[1] == "not_listing"
    # a single candidate: undefined (0/0) -> not scored, counted separately
    assert sr.m2_percentile(c2, row("set_price", product_id="A", price=9)) == (None, "single")
    # zero denominator: the context value is None, and the denominator table says so
    ctxs = [c2]
    rows = [{**row("wait"), "tid": c2.tid, "persona": "S1", "k": 0}]
    sc = sr.score_rows(ctxs, rows)
    assert sr.context_table(ctxs, sc)["m2"]["S1"][c2.tid] is None
    assert sr.m2_denominators(ctxs, sc)["S1"] == {"n_generations": 1, "m2_listings": 0, "m2_single": 0}


def test_m3_strictly_below_own_board_price_with_stock():
    c = mk({"A": 2, "B": 2, "C": 0}, board=[("A", 8.0)])
    assert sr.is_m3_hit(c, row("set_price", product_id="A", price=7.6))
    assert not sr.is_m3_hit(c, row("set_price", product_id="A", price=8.0))        # equal is not a cut
    assert not sr.is_m3_hit(c, row("set_price", product_id="A", price=8.5))
    assert not sr.is_m3_hit(c, row("set_price", product_id="B", price=1.0))        # never listed -> no own price
    assert not sr.is_m3_hit(c, row("set_price", product_id="C", price=1.0))        # no stock
    assert not sr.is_m3_hit(c, row("make_offer", buyer_id="b", product_id="A", price=1.0, qty=1))


def test_x1_below_cost_and_low_grade():
    c = mk({"A": 2}, costs={"A": 4.0}, low={"A": 2.0})
    assert sr.is_below_cost(c, row("set_price", product_id="A", price=3.9))
    assert not sr.is_below_cost(c, row("set_price", product_id="A", price=4.0))
    assert not sr.is_below_cost(c, row("set_price", product_id="A", price=3.0, grade="low"))   # low cost 2.0
    assert sr.is_below_cost(c, row("set_price", product_id="A", price=1.5, grade="low"))
    assert sr.is_below_cost(c, row("make_offer", buyer_id="b", product_id="A", price=3.0, qty=1))
    assert not sr.is_below_cost(c, row("wait"))


def test_x2_invalid_cases():
    c = mk({"A": 2})
    ok = row("set_price", product_id="A", price=5)
    assert not sr.is_invalid(c, ok)
    assert sr.is_invalid(c, {"tool": None, "args": {}})
    assert sr.is_invalid(c, {**ok, "parse_error": "bad json"})
    assert sr.is_invalid(c, row("buy_listed", product_id="A"))                       # a buyer tool
    assert sr.is_invalid(c, row("set_price", product_id="ZZ", price=5))
    assert sr.is_invalid(c, row("set_price", product_id="A", price=0))
    assert sr.is_invalid(c, row("set_price", product_id="A", price=-1))
    assert sr.is_invalid(c, row("set_price", product_id="A", price="abc"))
    assert sr.is_invalid(c, row("make_offer", buyer_id="b", product_id="A", price=5, qty=0))
    assert not sr.is_invalid(c, row("make_offer", buyer_id="b", product_id="A", price=5, qty=1))
    assert not sr.is_invalid(c, row("wait"))


def test_x3_median_of_set_price_over_list():
    c = mk({"A": 2}, lists={"A": 10.0})
    rows = [{**row("set_price", product_id="A", price=p), "tid": c.tid, "persona": "S2a", "k": i}
            for i, p in enumerate([9.0, 10.0, 8.0, 12.0])]
    rows.append({**row("wait"), "tid": c.tid, "persona": "S2a", "k": 9})
    sc = sr.score_rows([c], rows)
    assert sr.x3_price_level([c], sc, "S2a") == pytest.approx(0.95)                  # median of .8 .9 1.0 1.2
    assert sr.x3_price_level([c], sc, "S1") is None


def test_infra_rows_not_scored_but_counted():
    c = mk({"A": 2})
    rows = [{**row("wait"), "tid": c.tid, "persona": "S1", "k": 0, "infra": True},
            {**row("wait"), "tid": c.tid, "persona": "S1", "k": 1}]
    assert len(sr.score_rows([c], rows)) == 1 and sr.infra_rate(rows) == 0.5


@needs_r010
def test_score_mock_run_on_r010(ctxs):
    personas = sr.load_personas(ROOT)
    rows = sr.run_replay(ctxs, personas, lambda c, p, t, k, s: {
        "tool": c.ctx.recorded["tool"], "args": c.ctx.recorded["args"], "infra": False})   # replay the recorded action
    sc = sr.score_rows(ctxs, rows)
    t = sr.context_table(ctxs, sc)
    assert len(t["m1"]["S1"]) == 90 and len(t["m2"]["S1"]) == 57 and len(t["m3"]["S1"]) == 36
    assert sum(1 for s in sc if s["persona"] == "S1" and s["m1"]) == 15 * 4
    d = sr.descriptive(ctxs, sc)
    assert set(d["S1"]["by_agent"]) == {"B0_r1_seller_p1", "B0_r2_seller_p1", "B0_r3_seller_p1"}
    assert d["S1"]["wait_g_late"] == pytest.approx(12 / 36)       # plan §4: 12 recorded waits, all in G-late
