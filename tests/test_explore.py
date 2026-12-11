"""R045 (= R042-E) matched-market tooling: CPU only, mock-LLM engine, no GPU, no network.

Tests that need the lab's R011 run (runs/R011, not in git) are skipped when it is absent.
"""
import copy
import json
import shutil
import uuid
from pathlib import Path

import pytest
import yaml

from adlresearch import BudgetLedger, check_launch, config_hash, load_config
from adlresearch import explore as ex
from adlresearch import materialize as mz
from adlresearch.registry import FrozenRegistry

REPO = Path(__file__).resolve().parent.parent
SET = REPO / "experiments" / "R045_set.yaml"
R011 = REPO / "runs" / "R011"
needs_r011 = pytest.mark.skipif(not (R011 / "markets" / "e0_m0" / "events.jsonl").is_file(),
                                reason="runs/R011 (lab run, not in git) is not present")


@pytest.fixture
def out_root():
    r = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    yield r
    shutil.rmtree(REPO / r, ignore_errors=True)


def _set_copy(tmp_path, edit=None, which="R045b"):
    """A copy of the R045 set whose config `which` is edited by `edit(dict)`."""
    d = yaml.safe_load(SET.read_text(encoding="utf-8"))
    for rid, cpath in list(d["runs"].items()):
        c = yaml.safe_load((REPO / cpath).read_text(encoding="utf-8"))
        if edit and rid == which:
            edit(c)
        p = tmp_path / f"{rid}.yaml"
        p.write_text(yaml.safe_dump(c, sort_keys=False, allow_unicode=True), encoding="utf-8")
        d["runs"][rid] = str(p)
    sp = tmp_path / "set.yaml"
    sp.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return ex.load_set(sp, REPO)


# ------------------------------------------------------------------------------- config / set --

def test_old_config_hash_unchanged_by_seat_name_field():
    # R011's manifest recorded this hash before `seat_name` existed
    assert config_hash(load_config(REPO / "experiments" / "R011_buyer.yaml")) == \
        "sha256:2ddef802e53d81b24890043d60a72fced7ee8346f6f70b963a5ec527adb8dbcd"


def test_seat_name_sets_owner_and_duplicates_rejected(tmp_path, out_root):
    es = ex.load_set(SET, REPO)
    cfg = es.configs["R045b"]
    plan = check_launch(cfg, ledger=BudgetLedger(tmp_path / "runs"),
                        registry=FrozenRegistry(REPO / "experiments" / "frozen_registry.json", base_dir=REPO),
                        base_dir=REPO)
    m = mz.materialize(cfg, plan, repo_root=REPO, out_root=out_root)
    assert [a["owner"] for a in m.agents] == ["B0_r1", "B0_r2", "B0_r3"]
    assert {a["variant"] for a in m.agents} == {"P-AB"}                    # label stays the persona
    assert {a["persona_hash"] for a in m.agents} == {cfg.variants[0].persona_ref.sha256}
    d = cfg.model_dump(mode="json")
    d["variants"].append({**d["variants"][0], "name": "X"})                 # same seat_name twice
    with pytest.raises(Exception, match="duplicate seat names"):
        type(cfg).model_validate(d)


def test_matched_set_validates():
    es = ex.load_set(SET, REPO)
    rep = ex.validate_set(es, registry=FrozenRegistry(REPO / "experiments" / "frozen_registry.json",
                                                       base_dir=REPO), repo_root=REPO)
    assert rep["runs"] == {"R045a": "B0", "R045b": "P-AB", "R045c": "P-AB′"}
    assert len(set(rep["persona_hashes"].values())) == 3
    assert es.baseline_run == "R045a"


@pytest.mark.parametrize("edit,match", [
    (lambda c: c.update(seed=1), "differs from"),
    (lambda c: c["variants"][0].update(replicas=2), "differs from"),
    (lambda c: c["variants"][0].update(seat_name="F"), "differs from"),
    (lambda c: c.update(compute_budget_gpu_h=9.0), "differs from"),
    (lambda c: c["variants"][0].pop("seat_name"), "seat_name must be set"),
    (lambda c: c.update(item_list={"path": "scenarios/generated/items_E2.json",
                                   "sha256": "sha256:52b6e33e976c8ce37612b4591dc5c6d7b822479b46e36017157fe792f7891151"}),
     "not in allowed_item_lists"),
    (lambda c: c["variants"][0].update(persona_ref={
        "path": "agents/example_student/buyer/persona_1.md",
        "sha256": "sha256:2fe1d997c410d18e46d42ae868be43b6b26d72d1f44a3df943c0b2cdaa4a4652"}), "same persona file"),
    (lambda c: c["variants"][0].update(name="B0"), "labels must be distinct"),
])
def test_matched_set_rejects(tmp_path, edit, match):
    es = _set_copy(tmp_path, edit)
    with pytest.raises(ex.ExploreError, match=match):
        ex.validate_set(es, repo_root=REPO)


def test_holdout_item_list_rejected(tmp_path):
    def edit(c):
        c["item_list"] = {"path": "scenarios/generated/items_H1.json",
                          "sha256": "sha256:de2138df933bb38b3c7de64ccda6618524cc43bed9167f0813a541113da8c5b5"}
    es = _set_copy(tmp_path, edit)
    reg = FrozenRegistry(REPO / "experiments" / "frozen_registry.json", base_dir=REPO)
    with pytest.raises(ex.ExploreError, match="holdout"):
        ex.validate_set(es, registry=reg, repo_root=REPO)


def test_compare_plans_detects_seat_difference():
    p = [{"market": "e0_m0", "sellers": ["s1", "s2"], "buyers": ["a", "b"]}]
    q = copy.deepcopy(p)
    assert ex.compare_plans({"A": p, "B": q})["identical"]
    q[0]["buyers"] = ["b", "a"]                                              # order matters (seat order)
    with pytest.raises(ex.ExploreError, match="seat plans differ"):
        ex.compare_plans({"A": p, "B": q})


def test_dry_run_seat_plans_identical(out_root):
    es = ex.load_set(SET, REPO)
    plans = ex.dry_run_plans(es, repo_root=REPO, registry_path=REPO / "experiments" / "frozen_registry.json",
                             out_root=out_root)
    cmp = ex.compare_plans(plans)
    assert cmp["markets"] == ["e0_m0", "e1_m0", "e2_m0"]
    # the three matched configurations really differ from each other
    seats = [(p["sellers"], p["buyers"]) for p in plans["R045a"]]
    assert len({json.dumps(s) for s in seats}) == 3
    if (R011 / "markets" / "e0_m0" / "agents.jsonl").is_file():           # e0 = R011's market, seat by seat
        ref = ex.plan_of_run(R011)
        assert (plans["R045a"][0]["sellers"], plans["R045a"][0]["buyers"]) == (ref[0]["sellers"], ref[0]["buyers"])


# ------------------------------------------------------------------------------- metrics --

def _row(**kw):
    base = {"decision": True, "forced_wait": False, "infra_failure": False, "V": 1, "purchase": 0, "d_error": 0,
            "regret": 0.0, "w_den": 0, "w_n": 0, "neg_buy": 0, "qty_gt1": 0, "no_call": 0, "tool": "wait",
            "history_turns_shown": 0, "private_state_out": 0, "input_tokens": 10, "output_tokens": 2,
            "text_chars": 5, "category": "no_buy"}
    base.update(kw)
    return base


def test_decision_metrics_hand_computed():
    rows = [
        _row(tool="buy_listed", purchase=1, d_error=1, regret=10.0),                       # duplicate buy
        _row(tool="buy_listed", purchase=1, regret=2.0, neg_buy=1, qty_gt1=1),               # valid, net < 0
        _row(tool="wait", regret=12.0, w_den=1, w_n=1),                                       # missed opportunity
        _row(tool=None, V=0, no_call=1),                                                      # no tool call
        _row(decision=False, forced_wait=True, regret=99.0),                                 # not a decision
    ]
    m = ex.decision_metrics(rows)
    assert m["decisions"] == 4 and m["forced_waits"] == 1
    assert m["V"] == 0.75 and m["D"] == 0.5 and m["R"] == 6.0
    assert m["R_excl_dup"] == pytest.approx(14.0 / 3)
    assert m["W"] == 1.0 and m["N"] == 0.5                     # N: 1 negative of 2 valid purchases (§11.3)
    assert m["unreasonable_buys"] == 2 and m["missed_opportunities"] == 1 and m["qty_gt1"] == 1
    assert m["no_call_rate"] == 0.25 and m["wait_share"] == 0.25


def test_comparisons_per_config_and_noise_floor():
    mk = lambda rid, p, c, s, r: {"run_id": rid, "persona": p, "config": c, "focal_surplus_mean": s, "R": r}
    markets = [mk("A", "B0", "e0", 100.0, 10.0), mk("A", "B0", "e1", 50.0, 8.0),
               mk("B", "P", "e0", 130.0, 9.0), mk("B", "P", "e1", 40.0, 7.0)]
    comps = {c["metric"]: c for c in ex.comparisons(markets, "B0") if c["comparison"] == "P − B0"}
    s = comps["focal_surplus_mean"]
    assert s["per_config"] == {"e0": 30.0, "e1": -10.0} and s["mean"] == 10.0
    assert s["n_positive"] == 1 and s["n_negative"] == 1
    assert comps["R"]["mean"] == -1.0
    nf = ex.noise_floor(markets, [mk("REF", "B0", "e0", 90.0, 11.0)], "B0", "e0")
    assert nf["focal_surplus_mean"]["diff"] == 10.0 and nf["R"]["diff"] == -1.0
    sizing = ex.extension_sizing(ex.comparisons(markets, "B0"))
    assert sizing and sizing[0]["configs_for_20usd"] >= sizing[0]["configs_for_50usd"] >= 1


# ------------------------------------------------------------------------- end-to-end (mock) --

@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    """Three mock-LLM matched runs (persona has no effect under --mock-llm) + the analysis."""
    tmp = tmp_path_factory.mktemp("r045")
    out_root = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    try:
        es = ex.load_set(SET, REPO)
        reg = FrozenRegistry(REPO / "experiments" / "frozen_registry.json", base_dir=REPO)
        for rid, cfg in es.configs.items():
            plan = check_launch(cfg, ledger=BudgetLedger(tmp / "runs"), registry=reg, base_dir=REPO)
            mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp / "runs", out_root=out_root,
                       repeats=es.repeats, expect_students=3)
        s = ex.analyze_set(es, runs_dir=tmp / "runs", repo_root=REPO, allow_mock=True, use_reference=False)
        yield es, tmp, s
    finally:
        shutil.rmtree(REPO / out_root, ignore_errors=True)


def test_smoke_matched_runs_identical_under_mock(smoke):
    es, tmp, s = smoke
    assert s["runs_present"] == ["R045a", "R045b", "R045c"] and s["seat_plans"]["identical"]
    assert s["same_commit"]
    # mock agents ignore the persona: matched configurations must then give EXACTLY the same markets
    for c in s["comparisons"]:
        assert c["n_configs"] == 3 and all(abs(v) < 1e-9 for v in c["per_config"].values()), c
    by_cfg = {m["config"]: m["focal_surplus_mean"] for m in s["markets"] if m["persona"] == "B0"}
    assert len(set(by_cfg.values())) == 3                     # ... while the configurations differ
    for rid in s["runs_present"]:
        assert s["persona_checks"][rid]["ok"] and s["history_checks"][rid]["ok"]
        assert s["persona_checks"][rid]["manifest_persona_hashes"] == [es.configs[rid].variants[0].persona_ref.sha256]


def test_smoke_logging_complete(smoke):
    es, tmp, s = smoke
    turns = s["_turns"]
    # 3 runs x 3 markets x 3 focal buyers x 30 turns, every one with observation -> action -> result fields
    assert len(turns) == 3 * 3 * 3 * 30
    keys = {(t["run_id"], t["market_id"], t["agent_id"]) for t in turns}
    assert len(keys) == 27
    for t in turns:
        assert t["round"] in range(1, 6) and t["tick"] in range(1, 31)
        assert t["cash"] is not None and t["best_net"] is not None and t["category"]
    for rid in s["runs_present"]:
        for m in (tmp / "runs" / rid / "markets").iterdir():
            for f in ("events.jsonl", "agents.jsonl", "transcript.jsonl", "scores.json", "final.json"):
                assert (m / f).is_file(), (rid, m.name, f)
    # every focal agent-market has its analyzer outcome (final surplus) and the §11.3 aggregates
    assert all(r["final_surplus"] is not None and r["decisions"] == 30 for r in s["_agent_markets"])
    assert {r["round"] for r in s["rounds"]} == {1, 2, 3, 4, 5}


def test_smoke_outputs_reproducible(smoke, tmp_path):
    es, tmp, s = smoke
    a = ex.write_outputs(ex.analyze_set(es, runs_dir=tmp / "runs", repo_root=REPO, allow_mock=True,
                                        use_reference=False), tmp_path / "a")
    b = ex.write_outputs(ex.analyze_set(es, runs_dir=tmp / "runs", repo_root=REPO, allow_mock=True,
                                        use_reference=False), tmp_path / "b")
    ja = json.loads((a / "summary.json").read_text(encoding="utf-8"))
    jb = json.loads((b / "summary.json").read_text(encoding="utf-8"))
    assert ja["outputs_hash"] == jb["outputs_hash"]
    assert (a / "turns.csv").read_bytes() == (b / "turns.csv").read_bytes()
    assert "探索性" in (a / "summary.md").read_text(encoding="utf-8")


def test_analyze_refuses_incomplete_or_changed_runs(smoke, tmp_path):
    es, tmp, s = smoke
    runs = tmp_path / "runs"
    shutil.copytree(tmp / "runs", runs)
    with pytest.raises(ex.ExploreError, match="status 'mock'"):
        ex.analyze_set(es, runs_dir=runs, repo_root=REPO, use_reference=False)
    shutil.rmtree(runs / "R045c")
    with pytest.raises(ex.ExploreError, match="runs missing"):
        ex.analyze_set(es, runs_dir=runs, repo_root=REPO, allow_mock=True, use_reference=False)
    part = ex.analyze_set(es, runs_dir=runs, repo_root=REPO, allow_mock=True, use_reference=False,
                          allow_partial=True)
    assert part["runs_missing"] == ["R045c"]
    mf = json.loads((runs / "R045b" / "manifest.json").read_text(encoding="utf-8"))
    mf["config_hash"] = "sha256:" + "0" * 64
    (runs / "R045b" / "manifest.json").write_text(json.dumps(mf), encoding="utf-8")
    with pytest.raises(ex.ExploreError, match="config_hash"):
        ex.analyze_set(es, runs_dir=runs, repo_root=REPO, allow_mock=True, use_reference=False, allow_partial=True)


# ------------------------------------------------------------------------ go / no-go (§13.7a) --

def _self_ref(es):
    """The smoke set with R045a (mock B0) as the reference instead of the lab's R011."""
    import dataclasses
    return dataclasses.replace(es, reference={"run_id": "R045a", "persona": "B0", "economy": "e0"})


def test_gate_identical_behaviour_is_no_go(smoke, tmp_path):
    es, tmp, s = smoke
    r = ex.gate(_self_ref(es), "R045b", runs_dir=tmp / "runs", repo_root=REPO, out=tmp_path / "g", allow_mock=True)
    assert all(r["checks"].values()), r["checks"]
    assert r["persona_side"]["markets"] == ["e0_m0"] and r["persona_side"]["focal_agent_markets"] == 3
    assert all(v == 0 for v in r["deltas"].values() if v is not None)
    assert r["verdict"] == "NO-GO"                      # no change must never pass the screen
    assert (tmp_path / "g" / "gate.md").is_file() and not (tmp_path / "g" / "_view").exists()
    with pytest.raises(ex.ExploreError, match="not the baseline"):
        ex.gate(_self_ref(es), "R045a", runs_dir=tmp / "runs", repo_root=REPO, out=tmp_path / "g2",
                allow_mock=True)


def test_gate_reads_paused_run_from_engine_output(smoke, tmp_path):
    es, tmp, s = smoke
    runs = tmp_path / "runs"
    shutil.copytree(tmp / "runs", runs)
    eng = tmp_path / "engine_out"
    shutil.copytree(runs / "R045b", eng)
    shutil.rmtree(eng / "markets" / "e2_m0")             # never started
    (eng / "markets" / "e1_m0" / "scores.json").unlink()  # half-played when the pause landed
    for f in ("scores.jsonl", "summary.json"):
        (eng / f).unlink(missing_ok=True)
    shutil.rmtree(runs / "R045b" / "markets")             # a paused run has nothing copied to runs/
    mf = json.loads((runs / "R045b" / "manifest.json").read_text(encoding="utf-8"))
    mf.update(status="interrupted", engine_out=str(eng))
    (runs / "R045b" / "manifest.json").write_text(json.dumps(mf), encoding="utf-8")
    r = ex.gate(_self_ref(es), "R045b", runs_dir=runs, repo_root=REPO, out=tmp_path / "g", allow_mock=True)
    assert r["run_status"] == "interrupted" and r["persona_side"]["markets"] == ["e0_m0"]
    assert r["verdict"] == "NO-GO" and all(r["checks"].values())
    (eng / "markets" / "e0_m0" / "scores.json").unlink()
    with pytest.raises(ex.ExploreError, match="e0 not finished"):
        ex.gate(_self_ref(es), "R045b", runs_dir=runs, repo_root=REPO, out=tmp_path / "g", allow_mock=True)


@pytest.mark.parametrize("dup, miss, no_call, verdict", [
    (-20.0, 0.0, 0.10, "GO"),          # M_dup threshold met exactly
    (-19.99, -0.149, 0.10, "NO-GO"),    # both just short
    (0.0, -0.15, 0.20, "GO"),          # M_miss threshold met; no_call at the limit
    (-50.0, -0.5, 0.21, "NO-GO"),       # format broken: no_call > 20% stops it regardless
    (None, None, 0.0, "NO-GO"),         # missing mechanism metrics never pass
])
def test_gate_rule_thresholds(smoke, tmp_path, monkeypatch, dup, miss, no_call, verdict):
    es, tmp, s = smoke
    real = ex._gate_side

    def fake(rd):
        x = real(rd)
        if not rd.run_id.startswith("REF_"):
            ref = 100.0
            x.update(M_dup_mean=None if dup is None else ref + dup, no_call_rate=no_call,
                     M_miss_mean=None if miss is None else 0.5 + miss)
        else:
            x.update(M_dup_mean=100.0, M_miss_mean=0.5, no_call_rate=0.0)
        return x
    monkeypatch.setattr(ex, "_gate_side", fake)
    r = ex.gate(_self_ref(es), "R045b", runs_dir=tmp / "runs", repo_root=REPO, out=tmp_path / "g", allow_mock=True)
    assert r["verdict"] == verdict, r["reason"]


def test_gate_invalid_when_engineering_check_fails(smoke, tmp_path, monkeypatch):
    es, tmp, s = smoke
    monkeypatch.setattr(ex, "history_check", lambda turns, window=6: {"ok": False, "n_violations": 1,
                                                                      "violations": ["x"], "turns_with_history_info": 1})
    r = ex.gate(_self_ref(es), "R045b", runs_dir=tmp / "runs", repo_root=REPO, out=tmp_path / "g", allow_mock=True)
    assert r["verdict"] == "INVALID" and "history_check" in r["reason"]


@needs_r011
def test_gate_reference_side_on_r011(tmp_path):
    """The real reference side: R011 e0 read through the gate path equals the analyze path."""
    es = ex.load_set(SET, REPO)
    bp = REPO / es.configs[es.baseline_run].variants[0].persona_ref.path
    rd = ex.load_run(R011, "REF_R011", "B0", persona_text=bp.read_text(encoding="utf-8"),
                     expect_config_hash=None, allow_mock=False)
    side = ex._gate_side(rd)
    assert side["focal_agent_markets"] == 3
    assert [round(v, 2) for v in side["focal_surplus"]] == [-24.53, 80.29, -146.58]
    assert [round(v, 2) for v in side["M_dup"]] == [93.35, 23.0, 212.43]


# ------------------------------------------------------------------- real data (lab R011) --

@needs_r011
def test_turn_scores_equal_diag_definitions_on_r011():
    """explore reuses §11.3 unchanged: its per-turn scores of the recorded actions equal diag's own pipeline."""
    from adlresearch import diag
    mf = json.loads((R011 / "manifest.json").read_text(encoding="utf-8"))
    turns = ex.extract_turns(R011, "R011", "B0", mf)
    ctxs = {(c.market, c.agent, c.tick): c for c in diag.load_contexts(R011)}
    checked = 0
    for t in turns:
        if t["forced_wait"]:
            continue
        c = ctxs[(t["market_id"], t["agent_id"], t["tick"])]
        sc = diag.score_generation(c, c.recorded["tool"], c.recorded["args"] or {})
        acc = diag.acc_for(c.oracle["best_net"], sc)
        assert (t["V"], t["d_error"], t["w_n"]) == (int(sc["valid"]), int(sc["purchase"] and sc["d_error"]), acc.w_n)
        assert t["regret"] == pytest.approx(acc.regret) and t["best_net"] == pytest.approx(c.oracle["best_net"])
        assert t["history_turns_shown"] == c.recorded["history_turns_shown"]
        checked += 1
    assert checked >= 80
    hc = ex.history_check(turns)
    assert hc["ok"] and hc["turns_with_history_info"] >= 80


@needs_r011
def test_persona_verification_on_r011_prompts():
    mf = json.loads((R011 / "manifest.json").read_text(encoding="utf-8"))
    b0 = (REPO / "agents/example_student/buyer/persona_1.md").read_text(encoding="utf-8")
    pab = (REPO / "personas/diag_p_ab.md").read_text(encoding="utf-8")
    ok = ex.verify_personas(R011, mf, b0)
    assert ok["ok"] and ok["system_prompts_checked"] == 3
    bad = ex.verify_personas(R011, mf, pab)
    assert not bad["ok"] and len(bad["mismatched"]) == 3
