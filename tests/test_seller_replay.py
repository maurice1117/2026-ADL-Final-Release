"""Seller V1 (R090) replay tests. Real-R010 tests skip when runs/R010 is absent (it is gitignored)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from adlresearch import diag, seller_replay as sr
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


# ============================================================================================ ticket 03 ===
def _tab(**per):
    """table {metric: {persona: {tid: value}}} from {metric: (s1_values, s2a_values, s2b_values)}."""
    t = {}
    for m, (a, b, c) in per.items():
        t[m] = {p: {f"m/B0_r{i % 3 + 1}_seller_p1/{i}": v for i, v in enumerate(vals)}
                for p, vals in (("S1", a), ("S2a", b), ("S2b", c))}
    return t


ENG_OK = {"checks": {}, "pass": True, "c0_drift_share": 1.0, "infra_rate": 0.0}
N = 30
Z = [0.0] * N
HALF = [0.5 if i % 2 else 0.4 for i in range(N)]      # always 0.4-0.5
GOOD_M1 = [0.1] * N
LOW = [0.1 + 0.01 * (i % 3) for i in range(N)]


def judge_(m1=(HALF, GOOD_M1, GOOD_M1), m2=(HALF, [0.9] * N, [0.9] * N), m3=(Z, Z, [0.5] * N),
           x1=(Z, Z, Z), x2=(Z, Z, Z), x3=0.97, eng=ENG_OK):
    t = _tab(m1=m1, m2=m2, m3=m3, x1=x1, x2=x2, w_unl=(Z, Z, Z))
    return sr.judge(t, {"S2a": x3}, eng, n_boot=500)


def test_verdict_both_pass():
    j = judge_()
    assert j["verdicts"]["S2a"]["status"] == "PASS" and j["verdicts"]["S2b"]["status"] == "PASS"
    assert j["composition"] == ["S1", "S2a", "S2b"]


def test_verdict_only_one_passes():
    j = judge_(m3=(Z, Z, Z))                                   # S2b has no M3 improvement
    assert [j["verdicts"][p]["status"] for p in ("S2a", "S2b")] == ["PASS", "FAIL"]
    assert j["composition"] == ["S1", "S2a", "B0 copy"]


def test_verdict_both_fail_gives_b0x3():
    j = judge_(m1=(HALF, HALF, HALF), m2=(HALF, HALF, HALF))
    assert j["verdicts"]["S2a"]["status"] == "FAIL" and j["composition"] == ["B0 copy"] * 3


def test_verdict_target_either_m1_or_m2_suffices():
    j = judge_(m1=(HALF, HALF, HALF))                          # only M2 improves
    assert j["verdicts"]["S2a"]["status"] == "PASS"


def test_verdict_invalid_engineering():
    bad = {"checks": {}, "pass": False, "c0_drift_share": 0.5, "infra_rate": 0.0}
    j = judge_(eng=bad)
    assert {v["status"] for v in j["verdicts"].values()} == {"INVALID"}
    assert j["composition"] == ["B0 copy"] * 3 and "重跑" in j["composition_note"]


def test_engineering_checks_each_condition():
    ok = dict(reconstruction_ok=True, c0_drift_share=0.96, infra=0.0, persona_hash_ok=True)
    assert sr.engineering_checks(**ok)["pass"]
    for k, v in (("reconstruction_ok", False), ("c0_drift_share", 0.94), ("c0_drift_share", None),
                 ("infra", 0.01), ("persona_hash_ok", False)):
        assert not sr.engineering_checks(**{**ok, k: v})["pass"], k


def test_m1_floor_makes_m1_invalid_and_uses_m2_only():
    tiny = [0.0] * N
    j = judge_(m1=(tiny, [0.0] * N, [0.0] * N))                # S1 M1 = 0 < 0.02, M2 still improves
    assert j["m1_invalid"] and j["verdicts"]["S2a"]["status"] == "PASS"
    assert any("M1 INVALID" in f for f in j["verdicts"]["S2a"]["flags"])
    j2 = judge_(m1=(tiny, tiny, tiny), m2=(HALF, HALF, HALF))  # nothing left to pass on
    assert j2["verdicts"]["S2a"]["status"] == "FAIL"
    # an M1 improvement is ignored when M1 is INVALID
    j3 = judge_(m1=([0.01] * N, [0.0] * N, [0.0] * N), m2=(HALF, HALF, HALF))
    assert j3["m1_invalid"] and not j3["verdicts"]["S2a"]["parts"]["m1_improves"]


def test_safety_uses_ci_upper_bound_and_x3_point_estimate():
    up = [0.0 if i % 2 else 0.04 for i in range(N)]            # +2pp mean, CI upper > 0.02 
    assert judge_(x1=(Z, up, Z))["verdicts"]["S2a"]["status"] == "FAIL"
    assert judge_(x2=(Z, Z, up))["verdicts"]["S2b"]["status"] == "FAIL"
    tiny = [0.001] * N                                         # +0.1pp, CI upper well below +2pp
    assert judge_(x1=(Z, tiny, Z))["verdicts"]["S2a"]["status"] == "PASS"
    assert judge_(x3=0.94)["verdicts"]["S2a"]["status"] == "FAIL"
    assert judge_(x3=0.95)["verdicts"]["S2a"]["status"] == "PASS"
    assert judge_(x3=0.94)["verdicts"]["S2b"]["status"] == "PASS"     # X3 is S2a only


def test_single_agent_effect_is_flagged():
    only_r1 = [0.1 if i % 3 == 0 else HALF[i] for i in range(N)]       # agent r1 (i%3==0) improves, others unchanged
    j = judge_(m1=(HALF, only_r1, only_r1), m2=(HALF, HALF, HALF))
    assert any("單一 agent" in f for f in j["verdicts"]["S2a"]["flags"])


def test_bootstrap_reproducible_and_seed_sensitive():
    a = {f"m/B0_r1_seller_p1/{i}": 0.1 * (i % 5) for i in range(40)}
    b = {k: 0.2 for k in a}
    r1, r2 = sr.paired_bootstrap(a, b, n_boot=300), sr.paired_bootstrap(a, b, n_boot=300)
    assert r1 == r2 and r1["n_pairs"] == 40
    assert sr.paired_bootstrap(a, b, n_boot=300, seed=1)["ci"] != r1["ci"]
    assert sr.BOOT_N == 10_000 and sr.BOOT_SEED == 20261213
    a2 = {**a, "m/B0_r2_seller_p1/99": None}                    # None pairs dropped
    assert sr.paired_bootstrap(a2, {**b, "m/B0_r2_seller_p1/99": 0.1}, n_boot=50)["n_pairs"] == 40


@needs_r010
def test_report_end_to_end_on_r010_mock(ctxs):
    personas = sr.load_personas(ROOT)
    rows = sr.run_replay(ctxs, personas, lambda c, p, t, k, s: {
        "tool": c.ctx.recorded["tool"], "args": c.ctx.recorded["args"], "infra": False})
    eng = sr.engineering_checks(reconstruction_ok=True, c0_drift_share=1.0, infra=0.0, persona_hash_ok=True)
    rep = sr.build_report(ctxs, rows, eng=eng, n_boot=200)
    json.dumps(rep)                                            # JSON-serialisable
    md = sr.report_markdown(rep)
    assert "M2 分母" in md and "依 agent 分開" in md and "不代表利潤提升" in md and "偏窄" in md
    assert rep["verdicts"]["S2a"]["status"] == "FAIL"          # identical behaviour in all personas: no improvement
    assert rep["m2_denominators"]["S1"]["n_generations"] == 57 * 4


# ============================================================================================ ticket 04 ===
from adlmarket.client import CallResult, ToolCall   # noqa: E402
from adlresearch.errors import BudgetExceeded, ResearchError   # noqa: E402


class FakeSellerClient:
    """Stands in for ModelClient: always `wait` (valid for a seller); can fail like a dead server."""

    def __init__(self, dead_after=None, tokens=100):
        self.n, self.dead_after, self.tokens, self.personas = 0, dead_after, tokens, set()

    def complete(self, *, messages, **kw):
        self.n += 1
        if self.dead_after is not None and self.n > self.dead_after:
            return CallResult(text="", reasoning=None, stop_reason="error", stop_sequence_hit=None, usage={},
                              timing={}, outcome="infra_error", error="connection refused")
        tc = ToolCall(name="wait", arguments={}, raw_arguments="{}")
        return CallResult(text="", reasoning=None, stop_reason="tool_calls", stop_sequence_hit=None,
                          usage={"input_tokens": self.tokens, "output_tokens": 10, "total_tokens": self.tokens + 10},
                          timing={"wall_ms": 1}, outcome="accepted", tool_call=tc)


@pytest.fixture
def lab(tmp_path):
    caps = tmp_path / "lab_caps.yaml"
    caps.write_text("milestones:\n  SR-V1: 1.5\n", encoding="utf-8")
    return {"caps": caps, "runs": tmp_path / "runs", "out": tmp_path / "runs" / "R090"}


def _run(lab, client, **kw):
    return sr.run(repo_root=ROOT, out_dir=lab["out"], vllm_cmd="vllm serve fake", caps_path=lab["caps"],
                  runs_dir=lab["runs"], gpu_model="NVIDIA GeForce RTX 3090", client=client, require_precheck=False,
                  workers=4, startup_min=0.0, log=lambda *_: None, **kw)


@needs_r010
def test_prepare_report(tmp_path):
    rep = sr.prepare(repo_root=ROOT, out_dir=tmp_path, log=lambda *_: None)
    assert rep["pass"] and rep["planned_generations"] == 1080 and rep["groups_match_plan"]
    assert (tmp_path / "prepare.json").is_file()


@needs_r010
def test_refuses_without_sr_v1_cap_and_never_writes_caps(tmp_path):
    caps = tmp_path / "lab_caps.yaml"
    caps.write_text("milestones:\n  M2-diag: 1.8\n", encoding="utf-8")        # no SR-V1
    before = caps.read_bytes()
    real_before = (ROOT / "experiments" / "lab_caps.yaml").read_bytes()
    with pytest.raises(BudgetExceeded):
        sr.run(repo_root=ROOT, out_dir=tmp_path / "runs" / "R090", vllm_cmd="x", caps_path=caps,
               runs_dir=tmp_path / "runs", gpu_model="RTX 3090", client=FakeSellerClient(), require_precheck=False)
    assert caps.read_bytes() == before and (ROOT / "experiments" / "lab_caps.yaml").read_bytes() == real_before
    assert not (tmp_path / "runs" / "R090" / "generations.jsonl").exists()


@needs_r010
def test_precheck_required_by_default(lab):
    with pytest.raises(ConfigError, match="precheck"):
        sr.run(repo_root=ROOT, out_dir=lab["out"], vllm_cmd="x", caps_path=lab["caps"], runs_dir=lab["runs"],
               gpu_model="RTX 3090", client=FakeSellerClient())


@needs_r010
def test_precheck_with_counter(lab, ctxs):
    want = {sr.diag.build_messages(c.ctx)[-1]["content"]: sr.input_tokens_of(c) for c in ctxs}
    ok = sr.precheck(repo_root=ROOT, out_dir=lab["out"], count=lambda req: want[req["messages"][-1]["content"]],
                     log=lambda *_: None)
    assert ok["pass"] and ok["matched"] == 90
    bad = sr.precheck(repo_root=ROOT, out_dir=lab["out"], count=lambda req: 1, log=lambda *_: None)
    assert not bad["pass"]


@needs_r010
def test_mock_run_1080_feeds_summarize(lab):
    cl = FakeSellerClient()
    out = _run(lab, cl)
    assert out["n_rows"] == 1080 and cl.n == 1080
    raw = sr.read_generations(lab["out"] / "generations.jsonl")
    assert len(raw) == 1080 and {r["persona"] for r in raw} == {"S1", "S2a", "S2b"}
    mf = json.loads((lab["out"] / "manifest.json").read_text(encoding="utf-8"))
    assert mf["milestone"] == "SR-V1" and mf["role"] == "seller" and mf["plan_section_5_6_sha256"] == sr.SECTION_SHA256
    assert any(k.startswith("persona:S2a") for k in mf["extra_hashes"]) or "persona:S2a" in json.dumps(mf)
    rep = sr.summarize(repo_root=ROOT, out_dir=lab["out"], n_boot=100, log=lambda *_: None)
    assert rep["n_rows"] == 1080 and rep["engineering"]["checks"]["all_generations_present"]
    assert not rep["engineering"]["checks"]["c0_drift_input_tokens_ge_95pct"]    # fake tokens != recorded
    assert {v["status"] for v in rep["verdicts"].values()} == {"INVALID"}
    assert (lab["out"] / "summary.md").is_file()
    # existing manifest without --resume is refused
    with pytest.raises(ConfigError, match="--resume"):
        _run(lab, FakeSellerClient())


@needs_r010
def test_resume_does_not_duplicate_or_skip_and_counts_infra(lab):
    with pytest.raises(ResearchError):
        _run(lab, FakeSellerClient(dead_after=40))                  # dies: 10 infra rows in a row -> abort
    part = sr.read_generations(lab["out"] / "generations.jsonl")
    good = {(r["tid"], r["persona"], r["k"]) for r in part if not r["infra"]}
    assert 0 < len(good) < 1080 and any(r["infra"] for r in part)
    cl = FakeSellerClient()
    _run(lab, cl, resume=True)
    assert cl.n == 1080 - len(good)                                 # only the missing ones, no repeats
    rows, infra = sr.dedupe_rows(sr.read_generations(lab["out"] / "generations.jsonl"))
    assert len(rows) == 1080 and not any(r["infra"] for r in rows)
    assert infra > 0                                                # the failed attempts are still counted
    cl2 = FakeSellerClient()
    assert _run(lab, cl2, resume=True)["gpu_h"] == 0.0 and cl2.n == 0


def test_c0_drift_share_and_dedupe():
    rows = [{"tid": "a", "persona": "S1", "k": 0, "infra": True},
            {"tid": "a", "persona": "S1", "k": 0, "infra": False}, {"tid": "a", "persona": "S2a", "k": 0, "infra": True}]
    out, rate = sr.dedupe_rows(rows)
    assert len(out) == 2 and rate == pytest.approx(2 / 3)
    assert [r["infra"] for r in out if r["persona"] == "S1"] == [False]


@needs_r010
def test_c0_drift_share_exact_match(ctxs):
    rows = [{"tid": c.tid, "persona": "S1", "k": 0, "infra": False, "usage": {"input_tokens": sr.input_tokens_of(c)}}
            for c in ctxs]
    assert sr.c0_drift_share(ctxs, rows) == 1.0
    rows[0]["usage"]["input_tokens"] += 1
    assert sr.c0_drift_share(ctxs, rows) == pytest.approx(89 / 90)


# ============================================================================================ ticket 05 ===
import re   # noqa: E402

RUNBOOK = ROOT / "docs" / "research" / "LAB_3090_RUNBOOK.md"


def _section8() -> str:
    t = RUNBOOK.read_text(encoding="utf-8")
    s = t[t.index("## 8. R090"):]
    nxt = re.search(r"^## ", s[4:], re.M)               # section 8 only: later sections (## 9. ...) are not R090's
    return s[:4 + nxt.start()] if nxt else s


def test_runbook_rules_agents_14_15_and_deadline():
    s = _section8()
    blocks = re.findall(r"```(\w+)\n(.*?)```", s, re.S)
    assert blocks
    # AGENTS #14: the last command block copies the archives to the desktop, with xdg-user-dir and cp (not mv)
    tars = [b for b in blocks if "adl_return_r090" in b[1] and "xdg-user-dir DESKTOP" in b[1]]
    assert tars and "cp ~/adl_return_r090" in tars[0][1] and "mv " not in tars[0][1]
    # ...and it is the last lab (bash) block, before the local unpack block
    bash_blocks = [b for b in blocks if b[0] == "bash"]
    assert bash_blocks[-1] is tars[0]
    # AGENTS #15: push first, full sha, fetch + checkout (never pull), run-state check, one machine per block
    assert "git push fork" in s and "<完整 sha>" in s and "git ls-remote fork" in s
    assert "git fetch origin && git checkout <完整 sha>" in s
    assert not re.search(r"^\s*git pull", s, re.M)
    assert "runs/R090/manifest.json" in s and "--resume" in s
    for lang, body in blocks:
        assert lang in ("powershell", "bash")
        assert not ("git push" in body and "vllm" in body)                       # no mixed machines
        if lang == "powershell":
            assert "source .venv" not in body and "nvidia-smi" not in body
        else:
            assert "Copy-Item" not in body and ".venv-cpu" not in body
    assert "實驗室 WSL bash" in s and "本機 PowerShell" in s
    # deadline and fallback
    assert "12-17" in s and "B0 × 3" in s and "SR-V1: 1.5" in s


def test_runbook_commands_exist_in_cli():
    s = _section8()
    for sub in re.findall(r"adlresearch\.seller_replay (\w+)", s):
        assert sub in ("prepare", "precheck", "run", "summarize", "compare"), sub
    assert "adlresearch.sync pack runs/R090" in s


@needs_r010
def test_runbook_flow_end_to_end_with_mock(lab, tmp_path, ctxs):
    """prepare -> precheck -> run -> summarize -> pack/unpack -> local recompute -> compare, all on CPU with mocks."""
    from adlresearch import sync
    sr.prepare(repo_root=ROOT, out_dir=lab["out"], log=lambda *_: None)
    want = {sr.diag.build_messages(c.ctx)[-1]["content"]: sr.input_tokens_of(c) for c in ctxs}
    sr.precheck(repo_root=ROOT, out_dir=lab["out"], count=lambda req: want[req["messages"][-1]["content"]],
                log=lambda *_: None)
    sr.run(repo_root=ROOT, out_dir=lab["out"], vllm_cmd="vllm serve fake", caps_path=lab["caps"], runs_dir=lab["runs"],
           gpu_model="NVIDIA GeForce RTX 3090", client=FakeSellerClient(), workers=4, startup_min=0.0,
           log=lambda *_: None)                                     # precheck is REQUIRED here and passes
    lab_sum = sr.summarize(repo_root=ROOT, out_dir=lab["out"], n_boot=200, log=lambda *_: None)
    archive = tmp_path / "adl_return_r090.tar.gz"
    sync.pack([lab["out"]], archive)
    local_runs = tmp_path / "local_runs"
    sync.unpack(archive, local_runs)
    assert (local_runs / "R090" / "manifest.json").is_file() and (local_runs / "R090" / "summary.json").is_file()
    # the second archive (generations etc.) lands next to it, as `tar xzf ... -C runs` would
    shutil.copy(lab["out"] / "generations.jsonl", local_runs / "R090" / "generations.jsonl")
    shutil.copy(local_runs / "R090" / "summary.json", local_runs / "R090" / "summary_lab.json")
    sr.summarize(repo_root=ROOT, out_dir=local_runs / "R090", n_boot=200, log=lambda *_: None)
    a = json.loads((local_runs / "R090" / "summary_lab.json").read_text(encoding="utf-8"))
    b = json.loads((local_runs / "R090" / "summary.json").read_text(encoding="utf-8"))
    assert sr.compare_summaries(a, b) == [] and a["composition_note"] == lab_sum["composition_note"]
    assert sr.main(["compare", str(local_runs / "R090" / "summary_lab.json"),
                    str(local_runs / "R090" / "summary.json")]) == 0
    b["engineering"]["infra_rate"] = 0.5
    assert sr.compare_summaries(a, b)


# ---- plan §12 revision 3: the engine logs the seller's live stock dict after earlier same-tick trades ----

def _turn(tick, agent, role, tool=None, args=None, ok=True, data=None, stock=None):
    e = {"type": "turn", "tick": tick, "agent": agent, "role": role, "tool": tool, "args": args or {},
         "result": {"ok": ok, "data": data or {}}}
    if stock is not None:
        e["observation"] = {"you": {"stock": stock}}
    return e


def test_same_tick_sales_counts_only_earlier_ok_trades_in_the_same_tick():
    rows = [
        _turn(1, "S", "seller", "make_offer", {"buyer_id": "b2", "product_id": "P2", "qty": 2}, data={"offer_id": "o1"}),
        _turn(2, "b1", "buyer", "buy_listed", {"seller_id": "S", "product_id": "P1", "qty": 1}),
        _turn(2, "b2", "buyer", "accept_offer", {"offer_id": "o1"}),
        _turn(2, "b3", "buyer", "buy_listed", {"seller_id": "S", "product_id": "P1", "qty": 1}, ok=False),
        _turn(2, "b4", "buyer", "buy_listed", {"seller_id": "T", "product_id": "P1", "qty": 1}),
        _turn(2, "S", "seller", "wait"),                                   # index 5: P1 +1, P2 +2
        _turn(2, "b5", "buyer", "buy_listed", {"seller_id": "S", "product_id": "P1", "qty": 1}),  # after S: not added
        _turn(3, "S", "seller", "wait"),                                   # new tick: nothing
    ]
    assert sr.same_tick_sales(rows) == {5: {"P1": 1, "P2": 2}}


def test_restore_stock_copies_and_adds():
    obs = {"you": {"stock": {"P1": 0, "P2": 9}}, "board": []}
    out = sr.restore_stock(obs, {"P1": 1, "P2": 1})
    assert out["you"]["stock"] == {"P1": 1, "P2": 10}
    assert obs["you"]["stock"] == {"P1": 0, "P2": 9}                   # the recorded event is not mutated


@needs_r010
def test_r010_turn22_stock_restored(ctxs):
    """Regression (lab precheck 2026-12-13: 83/90, tids e0_m0/B0_r1_seller_p1/22-28 each rebuilt 1 token short).
    Expected values from an independent CPU replay of R010 e0_m0 events: at tick of tid 22, ta buyers bought
    1 x P48 and 1 x P71 from B0_r1 earlier in the same tick, so the log shows P48 9 / P71 0 where the seller
    saw 10 / 1 (10 -> 9 is the 1-token difference). 32 of the 90 contexts have same-tick sales added back."""
    c = next(c for c in ctxs if c.tid == "e0_m0/B0_r1_seller_p1/22")
    assert c.ctx.recorded["stock_restored"] == {"P48": 1, "P71": 1}
    assert c.ctx.obs["you"]["stock"]["P48"] == 10 and c.ctx.obs["you"]["stock"]["P71"] == 1
    assert '"P48": 10' in diag.build_messages(c.ctx)[-1]["content"]
    assert sum(1 for c in ctxs if c.ctx.recorded["stock_restored"]) == 32
