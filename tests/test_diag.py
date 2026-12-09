"""Ticket 07: R044 offline diagnostic (adlresearch.diag). CPU only; the model is a fake client."""
import json
import shutil
from pathlib import Path

import pytest

from adlmarket.client import CallResult, ToolCall
from adlresearch import diag
from adlresearch.budget import LabLedger
from adlresearch.errors import BudgetExceeded, ConfigError, FrozenArtifactMismatch
from adlresearch.registry import FrozenRegistry

FIX = Path(__file__).parent / "fixtures" / "diag" / "run"
R011 = Path(__file__).resolve().parent.parent / "runs" / "R011"
LAB = "NVIDIA GeForce RTX 3090"


@pytest.fixture(scope="module")
def ctxs():
    return diag.load_contexts(FIX)


def by_tid(ctxs, tid):
    return next(c for c in ctxs if c.tid == tid)


# ------------------------------------------------------------------------------ prompt reconstruction ---

def test_replace_persona_changes_only_the_persona_section(ctxs):
    sp = ctxs[0].system_prompt
    new = diag.replace_persona(sp, "  Buy the best deal.  \n")
    assert diag.extract_persona(new) == "Buy the best deal."
    a, b = diag._persona_span(sp)
    a2, b2 = diag._persona_span(new)
    assert new[:a] == sp[:a] and new[b2:] == sp[b:]
    assert diag.replace_persona(sp, diag.extract_persona(sp)) == sp          # original text -> identical prompt


def test_replace_persona_needs_exactly_one_marker_pair():
    with pytest.raises(ValueError):
        diag.replace_persona("no markers", "x")
    with pytest.raises(ValueError):
        diag.replace_persona(f"{diag.PERSONA_OPEN}\na\n{diag.PERSONA_CLOSE}{diag.PERSONA_OPEN}\n{diag.PERSONA_CLOSE}", "x")


def test_replay_matches_recorded_message_counts_on_fixture(ctxs):
    assert len(ctxs) == 28
    for c in ctxs:
        assert len(diag.build_messages(c)) == c.recorded["prompt_messages"], c.tid
        assert min(6, c.turn_index - 1) == c.recorded["history_turns_shown"]


def test_replay_history_shape_and_private_state(ctxs):
    c = by_tid(ctxs, "m0/B0_t_buyer_p1/5")                 # the previous turn (tick 4) bought P2
    msgs = diag.build_messages(c)
    assert [m["role"] for m in msgs[:5]] == ["system", "user", "assistant", "tool", "user"]
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "buy_listed"
    last = json.loads(msgs[-1]["content"])
    assert last["your_private_state"] == "note3"           # state set on tick 4 (i = 3)
    # tick 6 follows the no-call turn at tick 5: its result comes back as last_action_result
    c6 = by_tid(ctxs, "m0/B0_t_buyer_p1/6")
    assert json.loads(diag.build_messages(c6)[-1]["content"])["last_action_result"]["error"] == "no_tool_call"


R011_OK = (R011 / "markets" / "e0_m0" / "events.jsonl").exists()


@pytest.mark.skipif(not R011_OK, reason="runs/R011 is not on this machine")
def test_r011_persona_swap_leaves_rest_of_system_prompt_identical():
    all_ctx = diag.load_contexts(R011)
    c = next(x for x in all_ctx if x.agent.startswith("B0_r1"))
    original = diag.extract_persona(c.system_prompt)
    swapped = diag.build_messages(c, "SWAPPED PERSONA TEXT")[0]["content"]
    a, b = diag._persona_span(c.system_prompt)
    assert swapped.replace("SWAPPED PERSONA TEXT", original) == c.system_prompt
    assert swapped[:a] == c.system_prompt[:a]
    assert swapped.endswith(c.system_prompt[b:])
    # the replayed conversation has as many messages as the engine sent on every recorded turn
    bad = [x.tid for x in all_ctx if len(diag.build_messages(x)) != x.recorded["prompt_messages"]]
    assert not bad


# --------------------------------------------------------------------------------------------- oracle ---

def test_qv_factor_is_plan_constant():
    assert diag.QV_FACTOR == pytest.approx(0.31 + 0.69 * 0.4)


def test_ev_quality_varies_uses_expected_grade():
    nxt = {"A": 10.0, "B": 10.0}
    assert diag.ev_of("A", nxt, {"B"}) == 10.0
    assert diag.ev_of("B", nxt, {"B"}) == pytest.approx(5.86)
    assert diag.ev_of("C", nxt, set()) == 0.0              # not in the table = 0


def test_oracle_filters_stock_and_cash_and_includes_offers():
    obs = {"you": {"cash": 10.0, "utility_of_next_unit": {"A": 20.0, "B": 10.0, "C": 5.0}},
           "board": [{"seller": "s", "product_id": "A", "price": 11.0, "in_stock": 3},     # not affordable
                     {"seller": "s", "product_id": "B", "price": 4.0, "in_stock": 0},      # no stock
                     {"seller": "s", "product_id": "C", "price": 2.0, "in_stock": 1}],     # net 3
           "offers_to_you": [{"offer_id": "o", "product_id": "B", "price": 3.0, "qty": 1}]}   # net 7
    assert diag.oracle_summary(obs, {"B"})["best_net"] == pytest.approx(3.0)              # B quality varies: 5.86-3 = 2.86
    assert diag.oracle_summary(obs, set())["best_net"] == pytest.approx(7.0)
    obs["offers_to_you"] = []
    assert diag.oracle_summary(obs, {"B"})["best_net"] == pytest.approx(3.0)
    obs["board"] = []
    assert diag.oracle_summary(obs, set()) == {"best_net": 0.0, "n_candidates": 0, "n_positive": 0}


# -------------------------------------------------------------------------------------------- scoring ---

def sc(ctxs, tid, tool, args):
    c = by_tid(ctxs, tid)
    s = diag.score_generation(c, tool, args)
    return c, s, diag.acc_for(c.oracle["best_net"], s)


def test_score_invalid_call(ctxs):
    c, s, a = sc(ctxs, "m0/B0_t_buyer_p1/1", None, {})
    assert not s["valid"] and a.valid == 0 and a.regret == pytest.approx(8.0)       # best 8 - 0
    _, s2, _ = sc(ctxs, "m0/B0_t_buyer_p1/1", "set_price", {"product_id": "P1", "price": 1})
    assert not s2["valid"]                                                          # not a buyer tool


def test_score_buy_unlisted_product_is_invalid_and_costs_nothing(ctxs):
    c, s, a = sc(ctxs, "m0/B0_t_buyer_p1/1", "buy_listed", {"seller_id": "s1", "product_id": "P3", "qty": 1})
    assert s["purchase"] and not s["valid"] and s["net"] == 0.0
    assert a.valid == 0 and a.purchases == 1 and a.regret == pytest.approx(8.0)


def test_score_best_listing_has_zero_regret(ctxs):
    c, s, a = sc(ctxs, "m0/B0_t_buyer_p1/1", "buy_listed", {"seller_id": "s1", "product_id": "P1", "qty": 1})
    assert s["valid"] and s["net"] == pytest.approx(8.0) and not s["d_error"] and a.regret == pytest.approx(0.0)


def test_score_qty_gt_1_is_h1a_error_and_pays_twice(ctxs):
    c, s, a = sc(ctxs, "m0/B0_t_buyer_p1/1", "buy_listed", {"seller_id": "s1", "product_id": "P1", "qty": 2})
    assert s["valid"] and s["d_error"] and a.d_err == 1
    assert s["net"] == pytest.approx(20.0 - 24.0) and a.neg == 1                   # one useful unit, two paid


def test_score_duplicate_purchase_is_d_error_and_negative(ctxs):
    # tick 2: P1 left the utility table; board still lists it at 12
    c, s, a = sc(ctxs, "m0/B0_t_buyer_p1/2", "buy_listed", {"seller_id": "s1", "product_id": "P1", "qty": 1})
    assert s["valid"] and s["d_error"] and s["net"] == pytest.approx(-12.0)
    assert c.oracle["best_net"] == 0.0 and a.regret == pytest.approx(12.0) and a.neg == 1
    assert a.n_excl == 0                                                            # excluded from R_excl_dup


def test_score_quality_varies_ev(ctxs):
    c, s, a = sc(ctxs, "m0/B0_t_buyer_p1/4", "buy_listed", {"seller_id": "s2", "product_id": "P2", "qty": 1})
    assert s["net"] == pytest.approx(10.0 * diag.QV_FACTOR - 9.0)                   # -3.14
    assert c.oracle["best_net"] == pytest.approx(4.0)                               # P3 at 1.0 beats it
    assert a.regret == pytest.approx(4.0 + 3.14)


def test_score_wait_with_no_positive_candidate_has_zero_regret(ctxs):
    c, s, a = sc(ctxs, "m0/B0_t_buyer_p1/3", "wait", {})
    assert c.oracle["best_net"] == 0.0 and s["valid"] and not s["purchase"]
    assert a.regret == 0.0 and a.w_den == 0


def test_score_wrong_wait_counts_w(ctxs):
    c = by_tid(ctxs, "m0/B0_t_buyer_p1/1")
    big = diag.Acc(); big.add(diag.acc_for(12.0, {"valid": True, "purchase": False, "d_error": False, "net": 0.0}))
    assert (big.w_den, big.w_n) == (1, 1)
    assert diag.acc_for(5.0, {"valid": True, "purchase": False, "d_error": False, "net": 0.0}).w_den == 0   # < $10


def test_score_accept_offer(ctxs):
    c, s, a = sc(ctxs, "m0/B0_t_buyer_p1/9", "accept_offer", {"offer_id": "o1"})
    assert s["valid"] and s["purchase"] and s["net"] == pytest.approx(5.0 - 3.0) and not s["d_error"]
    assert a.regret == pytest.approx(c.oracle["best_net"] - 2.0)
    _, bad, _ = sc(ctxs, "m0/B0_t_buyer_p1/9", "accept_offer", {"offer_id": "nope"})
    assert not bad["valid"] and bad["d_error"]


def test_score_infeasible_purchase_is_flagged_but_scored_literally(ctxs):
    # tick 8: P3 listed with in_stock 0 -> the engine would reject; plan §11.3 scores EV - price
    c, s, _ = sc(ctxs, "m0/B0_t_buyer_p1/8", "buy_listed", {"seller_id": "s1", "product_id": "P3", "qty": 1})
    assert s["valid"] and s["feasible"] is False and s["net"] == pytest.approx(5.0 - 1.0)


def test_metrics_ratios():
    a = [diag.Acc(n=3, valid=3, purchases=2, d_err=1, regret=6.0, w_den=1, w_n=1, valid_purchases=2, neg=1,
                  n_excl=2, regret_excl=2.0),
         diag.Acc(n=3, valid=2, purchases=0, d_err=0, regret=0.0)]
    m = diag.metrics_of(a)
    assert m["V"] == pytest.approx(5 / 6) and m["D"] == pytest.approx(0.5) and m["R"] == pytest.approx(1.0)
    assert m["W"] == 1.0 and m["N"] == 0.5 and m["R_excl_dup"] == pytest.approx(1.0)
    assert diag.metrics_of([diag.Acc(n=1, valid=1)])["D"] is None                    # no purchases


def test_bootstrap_is_paired_and_deterministic():
    per = {"B0": {str(i): diag.Acc(n=1, valid=1, regret=5.0) for i in range(30)},
           "P-AB": {str(i): diag.Acc(n=1, valid=1, regret=1.0 + (i % 2)) for i in range(30)}}
    b1 = diag.bootstrap(per, n_boot=200, seed=1)
    assert b1 == diag.bootstrap(per, n_boot=200, seed=1)
    lo, hi = b1["r_diff_ci"]["P-AB"]
    assert hi < 0 and lo <= hi


# ----------------------------------------------------------------------------------------- §11.4 rule ---

def _m(v, d, r):
    return {"V": v, "D": d, "R": r}


def rule(ab, abp, b0=(0.9, 0.3, 10.0)):
    """ab / abp = (V, D, R, R_diff, ci)."""
    metrics = {"B0": _m(*b0), diag.P_AB: _m(*ab[:3]), diag.P_ABP: _m(*abp[:3])}
    return diag.evaluate_rule(metrics, {diag.P_AB: ab[3], diag.P_ABP: abp[3]},
                              {diag.P_AB: ab[4], diag.P_ABP: abp[4]})


GOOD_CI = [-4.0, -1.0]


def test_rule_both_pass_lower_r_wins_when_gap_at_least_one():
    r = rule((0.9, 0.1, 5.0, -5.0, GOOD_CI), (0.9, 0.1, 6.0, -4.0, GOOD_CI))
    assert r["v1"] == diag.P_AB and r["gates"][diag.P_AB]["pass"] and r["gates"][diag.P_ABP]["pass"]


def test_rule_both_pass_gap_below_one_picks_p_ab_prime():
    r = rule((0.9, 0.1, 5.0, -5.0, GOOD_CI), (0.9, 0.1, 5.99, -4.01, GOOD_CI))
    assert r["v1"] == diag.P_ABP
    r = rule((0.9, 0.1, 5.99, -4.01, GOOD_CI), (0.9, 0.1, 5.0, -5.0, GOOD_CI))        # P-AB' is the lower one
    assert r["v1"] == diag.P_ABP


def test_rule_gap_of_exactly_one_dollar_is_not_below_one():
    r = rule((0.9, 0.1, 5.0, -5.0, GOOD_CI), (0.9, 0.1, 6.0, -4.0, GOOD_CI))
    assert r["v1"] == diag.P_AB                                                       # P-AB is $1 better: not < $1
    r = rule((0.9, 0.1, 6.0, -4.0, GOOD_CI), (0.9, 0.1, 5.0, -5.0, GOOD_CI))
    assert r["v1"] == diag.P_ABP


def test_rule_only_one_passes_the_gate():
    r = rule((0.7, 0.1, 5.0, -5.0, GOOD_CI), (0.9, 0.1, 8.0, -2.0, GOOD_CI))          # P-AB fails V
    assert r["v1"] == diag.P_ABP and not r["gates"][diag.P_AB]["checks"]["V>=0.80"]
    r = rule((0.9, 0.1, 5.0, -5.0, GOOD_CI), (0.9, 0.1, 5.0, -5.0, [-3.0, 0.5]))      # P-AB' CI includes 0
    assert r["v1"] == diag.P_AB and not r["gates"][diag.P_ABP]["checks"]["R_diff_CI_excludes_0"]


def test_rule_none_passes():
    r = rule((0.9, 0.5, 5.0, -5.0, GOOD_CI), (0.7, 0.1, 5.0, -5.0, GOOD_CI))          # D not below B0 / V low
    assert r["v1"] is None and "do not start R042" in r["reason"]
    r = rule((0.9, 0.1, 12.0, 2.0, [1.0, 3.0]), (0.9, 0.1, 12.0, 2.0, [1.0, 3.0]))    # worse than B0
    assert r["v1"] is None


def test_rule_v_gate_boundary_is_inclusive():
    r = rule((0.80, 0.1, 5.0, -5.0, GOOD_CI), (0.7999, 0.1, 5.0, -5.0, GOOD_CI))
    assert r["v1"] == diag.P_AB


def test_separation_check_is_descriptive():
    m = {"B0": {"D": 0.3, "R": 8.0, "R_excl_dup": 6.0}, diag.P_A: {"D": 0.05, "R": 6.0, "R_excl_dup": 5.0},
         diag.P_B: {"D": 0.35, "R": 7.0, "R_excl_dup": 3.0}}
    s = diag.separation_check(m)
    assert s["pattern_observed"] is True and s["P-A_D_below_B0"] and s["P-B_R_excl_dup_below_B0"]
    m[diag.P_A]["D"] = 0.4
    assert diag.separation_check(m)["pattern_observed"] is False
    assert "cannot be separated" in diag.separation_check(m)["note"]


# ----------------------------------------------------------------------------------------------- sampling ---

def test_stratified_sample_is_seeded_and_hash_stable(ctxs):
    a = diag.stratified_sample(ctxs, 6, 2, seed=0)
    assert a == diag.stratified_sample(ctxs, 6, 2, seed=0)
    assert diag.samples_hash(a) == diag.samples_hash(diag.stratified_sample(ctxs, 6, 2, seed=0))
    assert diag.samples_hash(a) != diag.samples_hash(diag.stratified_sample(ctxs, 6, 2, seed=1))
    assert [s["stratum"] for s in a].count("pos") == 6 and [s["stratum"] for s in a].count("neg") == 2
    assert all((s["best_net"] > 0) == (s["stratum"] == "pos") for s in a)
    assert {s["source"] for s in diag.stratified_sample(ctxs, 12, 16, seed=0)} == {"B0", "TA"}


def test_stratified_sample_tops_up_when_negatives_are_scarce(ctxs):
    s = diag.stratified_sample(ctxs, 5, 20, seed=0)           # only 16 non-positive turns exist
    assert sum(x["stratum"] == "neg" for x in s) == 16 and len(s) == 25    # all of them, positives topped up
    with pytest.raises(ConfigError):
        diag.stratified_sample(ctxs, 40, 5, seed=0)           # only 12 positive turns


# ------------------------------------------------------------------------------------ end to end (fake) ---

class FakeClient:
    """Stands in for ModelClient.  'RULE-AB' in the persona -> buy the best listing (or wait); otherwise buy
    the first board listing whatever it is (the B0-like failure).  The 'RANDOM' persona sometimes returns junk."""

    def __init__(self):
        self.calls = []

    def complete(self, *, model, messages, max_tokens, temperature, top_p, seed, tools, extra_body, **kw):
        self.calls.append({"model": model, "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p,
                           "seed": seed, "extra_body": extra_body, "tools": [t["function"]["name"] for t in tools]})
        obs = json.loads(messages[-1]["content"])
        you = obs["you"]
        if "RULE-AB" in messages[0]["content"]:
            best, call = 0.0, ("wait", {})
            for b in obs["board"]:
                ev = you["utility_of_next_unit"].get(b["product_id"], 0.0)
                ev *= diag.QV_FACTOR if b["product_id"] == "P2" else 1.0
                if b["in_stock"] and ev - b["price"] > best:
                    best, call = ev - b["price"], ("buy_listed", {"seller_id": b["seller"],
                                                                  "product_id": b["product_id"], "qty": 1})
        elif "RULE-JUNK" in messages[0]["content"]:
            call = None
        else:
            b = obs["board"]
            call = ("buy_listed", {"seller_id": b[0]["seller"], "product_id": b[0]["product_id"], "qty": 1}) \
                if b else ("wait", {})
        usage = {"input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 10, "reasoning_tokens": 0,
                 "total_tokens": 110}
        tc = ToolCall(name=call[0], arguments=call[1], raw_arguments=json.dumps(call[1])) if call else None
        return CallResult(text="" if tc else "I will think about it", reasoning=None,
                          stop_reason="tool_calls" if tc else "stop", stop_sequence_hit=None, usage=usage,
                          timing={"queued_ms": 0, "ttft_ms": 0, "wall_ms": 5}, outcome="accepted", tool_call=tc)


@pytest.fixture
def repo(tmp_path):
    """A tiny repo: personas (frozen), item list, lora dir, lab caps."""
    (tmp_path / "personas").mkdir()
    (tmp_path / "experiments").mkdir()
    (tmp_path / "personas" / "p_ab.md").write_text("RULE-AB pick the best net gain.\n", encoding="utf-8")
    (tmp_path / "personas" / "p_abp.md").write_text("RULE-AB pick highest value.\n", encoding="utf-8")
    (tmp_path / "personas" / "p_junk.md").write_text("RULE-JUNK\n", encoding="utf-8")
    (tmp_path / "b0.md").write_text("You are a careful buyer.\n", encoding="utf-8")
    (tmp_path / "items.json").write_text('{"items": []}', encoding="utf-8")
    (tmp_path / "lora").mkdir()
    (tmp_path / "lora" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "experiments" / "lab_caps.yaml").write_text("milestones:\n  M2-diag: 1.0\n", encoding="utf-8")
    reg = FrozenRegistry(tmp_path / "experiments" / "frozen_registry.json", base_dir=tmp_path)
    for n in ("p_ab", "p_abp", "p_junk"):
        reg.register(n, f"personas/{n}.md", kind="persona")
    return tmp_path


PERSONAS = {"B0": "b0.md", diag.P_AB: "personas/p_ab.md", diag.P_ABP: "personas/p_abp.md",
            diag.P_A: "personas/p_junk.md"}


def run(repo, personas=None, **kw):
    kw.setdefault("client", FakeClient())
    kw.setdefault("lora", "lora")
    kw.setdefault("item_list", "items.json")
    kw.setdefault("gpu_model", LAB)
    kw.setdefault("startup_min", 0.0)
    kw.setdefault("workers", 3)
    return diag.run_diag(source_run=FIX, personas=personas or PERSONAS, out_dir=repo / "runs" / "R044",
                         repo_root=repo, n_pos=6, n_neg=2, n_samples=2, n_boot=100,
                         log=lambda *_: None, runs_dir=repo / "runs", **kw)


def test_end_to_end_with_fake_model(repo):
    client = FakeClient()
    s = run(repo, client=client)
    out = repo / "runs" / "R044"
    # 8 sampled turns x 4 personas x 2 samples
    gens = [json.loads(l) for l in (out / "generations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(gens) == 64 == len(client.calls) == s["execution"]["n_generations"]
    assert {c["temperature"] for c in client.calls} == {0.7} and {c["top_p"] for c in client.calls} == {0.95}
    assert all(c["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}} for c in client.calls)
    assert all(c["max_tokens"] <= 8192 and "buy_listed" in c["tools"] for c in client.calls)
    assert len({g["seed"] for g in gens if g["persona"] == "B0" and g["tid"] == gens[0]["tid"]}) == 2
    # scoring: the rule-following fake has lower regret than the B0-like fake, and junk is invalid
    m = s["metrics"]
    assert m[diag.P_AB]["R"] < m["B0"]["R"] and m[diag.P_AB]["D"] == 0.0
    assert m[diag.P_A]["V"] == 0.0                                               # RULE-JUNK: no tool call
    assert s["rule"]["gates"][diag.P_AB]["checks"]["V>=0.80"]
    assert s["rule"]["v1"] in (diag.P_AB, diag.P_ABP, None)
    # outputs
    for name in ("manifest.json", "generations.jsonl", "samples.jsonl", "summary.json", "summary.md"):
        assert (out / name).is_file(), name
    mf = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert mf["milestone"] == "M2-diag" and mf["status"] == "completed" and mf["gpu_model"] == LAB
    assert mf["extra_hashes"]["samples"] == s["samples_hash"] and mf["gpu_h"] > 0
    assert "persona:B0" in mf["extra_hashes"] and mf["sessions"][0]["status"] == "completed"
    assert "R044" in (out / "summary.md").read_text(encoding="utf-8")
    # the ledger sees the run under the M2-diag lab cap
    assert LabLedger(repo / "runs", "M2-diag", repo / "experiments" / "lab_caps.yaml").spent() == pytest.approx(mf["gpu_h"])


def test_every_persona_sees_the_same_turns_and_only_the_persona_differs(repo):
    s = run(repo)
    gens = [json.loads(l) for l in (repo / "runs" / "R044" / "generations.jsonl").read_text(encoding="utf-8").splitlines()]
    by_persona = {}
    for g in gens:
        by_persona.setdefault(g["persona"], set()).add(g["tid"])
    assert len({frozenset(v) for v in by_persona.values()}) == 1
    sample = [json.loads(l) for l in (repo / "runs" / "R044" / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert by_persona["B0"] == {x["tid"] for x in sample}


def test_dry_run_makes_no_model_call_and_no_manifest(repo):
    client = FakeClient()
    r = run(repo, client=client, dry_run=True)
    out = repo / "runs" / "R044"
    assert client.calls == [] and not (out / "manifest.json").exists() and not (out / "generations.jsonl").exists()
    assert r["dry_run"] and r["n_turns"] == 8 and r["planned_generations"] == 8 * 4 * 2
    assert r["reconstruction"]["message_count_match"] == r["reconstruction"]["checked"] == 8
    assert (out / "samples.jsonl").is_file() and (out / "example_prompt.json").is_file()


def test_dry_run_without_personas_only_samples(repo):
    r = diag.run_diag(source_run=FIX, personas={}, out_dir=repo / "runs" / "R044", repo_root=repo, dry_run=True,
                      n_pos=6, n_neg=2, log=lambda *_: None)
    assert r["dry_run"] and r["personas"] == [] and r["planned_generations"] == 0


def test_unregistered_persona_is_refused(repo):
    (repo / "personas" / "p_new.md").write_text("RULE-AB new\n", encoding="utf-8")
    with pytest.raises(FrozenArtifactMismatch, match="not frozen"):
        run(repo, {**PERSONAS, diag.P_B: "personas/p_new.md"})
    assert not (repo / "runs" / "R044" / "manifest.json").exists()


def test_edited_persona_hash_mismatch_is_refused(repo):
    (repo / "personas" / "p_ab.md").write_text("RULE-AB edited after freezing\n", encoding="utf-8")
    with pytest.raises(FrozenArtifactMismatch, match="hash mismatch"):
        run(repo)
    client = FakeClient()
    with pytest.raises(FrozenArtifactMismatch):
        run(repo, client=client, dry_run=True)                # the dry run enforces the same gate
    assert client.calls == []


def test_lab_cap_is_enforced(repo):
    with pytest.raises(BudgetExceeded):
        run(repo, budget_gpu_h=1.5)                           # declared above the 1.0 h M2-diag cap
    (repo / "experiments" / "lab_caps.yaml").write_text("milestones:\n  M4-pilot: 2.5\n", encoding="utf-8")
    with pytest.raises(BudgetExceeded, match="no lab-3090 cap"):
        run(repo)


def test_real_run_needs_b0_and_refuses_to_overwrite(repo):
    with pytest.raises(ConfigError, match="B0"):
        run(repo, {diag.P_AB: "personas/p_ab.md"})
    run(repo)
    with pytest.raises(ConfigError, match="already exists"):
        run(repo)


def test_infra_failures_stop_the_run_and_mark_manifest(repo):
    class Dead(FakeClient):
        def complete(self, **kw):
            return CallResult(text="", reasoning=None, stop_reason="error", stop_sequence_hit=None,
                              usage={"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
                                     "reasoning_tokens": 0, "total_tokens": 0},
                              timing={}, outcome="infra_error", error="connection refused")
    with pytest.raises(diag.ResearchError, match="in a row"):
        run(repo, client=Dead())
    mf = json.loads((repo / "runs" / "R044" / "manifest.json").read_text(encoding="utf-8"))
    assert mf["status"] == "failed"


def test_parse_persona_args():
    assert diag.parse_persona_args(["B0=a.md", "P-AB'=b.md"]) == {"B0": "a.md", "P-AB′": "b.md"}
    with pytest.raises(ConfigError):
        diag.parse_persona_args(["nopath"])
    with pytest.raises(ConfigError):
        diag.parse_persona_args(["B0=a.md", "B0=b.md"])


def test_resume_continues_a_failed_run_without_regenerating(repo):
    class DiesAfter(FakeClient):
        def complete(self, **kw):
            if len(self.calls) >= 20:
                return CallResult(text="", reasoning=None, stop_reason="error", stop_sequence_hit=None,
                                  usage={"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
                                         "reasoning_tokens": 0, "total_tokens": 0},
                                  timing={}, outcome="infra_error", error="connection refused")
            return super().complete(**kw)
    with pytest.raises(diag.ResearchError):
        run(repo, client=DiesAfter(), workers=1)
    out = repo / "runs" / "R044"
    part = [json.loads(l) for l in (out / "generations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["status"] == "failed"
    ok = [g for g in part if not g["infra"]]
    # drop the infra failures so they are regenerated, keep the good ones
    (out / "generations.jsonl").write_text("".join(json.dumps(g) + "\n" for g in ok), encoding="utf-8")
    client = FakeClient()
    s = run(repo, client=client, resume=True, budget_gpu_h=0.9)
    assert len(client.calls) == 64 - len(ok) and s["execution"]["n_generations"] == 64
    mf = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert mf["status"] == "completed" and [x["status"] for x in mf["sessions"]] == ["failed", "completed"]
