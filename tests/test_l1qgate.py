"""R111 (adlresearch/l1qgate.py): offline gate of R110 against R093 (EXPERIMENT_PLAN_BUYER_Q_01 §5).

Expected values are computed here from the registered table (net = utility x (1 - 0.6 p) - price). No GPU, no model:
generations are synthetic."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from adlresearch import diag, l1data, l1eval, l1qgate as g, l1quality as lq
from adlresearch.errors import ConfigError
from adlresearch.hashing import hash_file

REPO = Path(__file__).resolve().parent.parent
_DIFF = all((REPO / "runs" / r / "markets").is_dir() for r in g.DIFF_SOURCES)
_ALL = _DIFF and all((REPO / "runs" / r / "markets").is_dir() for r in (*g.l1endgame.ENDGAME_SOURCES, "R045a")) and \
    all((REPO / p).is_file() for p in ("runs/R081/val.jsonl.gz",
                                       "runs/sft/R093_buyer_full/adapter/adapter_model.safetensors"))


def test_registered_numbers_plan_5():
    assert g.SETS == {"main": 120, "endgame": 108, "diff": 120} and g.K == 3 and g.PERSONA == "B0"
    assert g.N_GENERATIONS == 2 * 3 * (120 + 108 + 120) == 2088
    assert g.DIFF_SOURCES == ("R105a", "R105b", "R105c", "R105d", "R105e", "R105f", "R105g", "R105h")
    assert (g.N_PER_RUN, g.N_DIFF_ALL, g.V_SAFETY_PP, g.INFRA_MAX) == (15, 527, 0.03, 0.01)
    assert g.MILESTONE == "NP3-BUYER" and len(set(g.SERVED.values())) == 2


SYSTEM = 'x\nYOUR SITUATION (fixed):\n{"products": [{"product_id": "P1", "list_price": 10.0}, ' \
         '{"product_id": "P2", "list_price": 10.0}]}\ntail'


def _ctx(trades=(), offers=(), board=None):
    board = board or [{"seller": "S1", "product_id": "P1", "price": 9.0, "in_stock": 5},
                      {"seller": "S2", "product_id": "P2", "price": 13.0, "in_stock": 5}]
    obs = {"you": {"utility_of_next_unit": {"P1": 20.0, "P2": 20.0}, "cash": 100.0}, "board": board,
           "offers_to_you": list(offers), "your_unreviewed_trades": list(trades)}
    c = diag.TurnCtx(market="m", agent="a", owner="SA_r1", tick=20, round=3, obs=obs, system_prompt=SYSTEM,
                     private_state="", last_result=None, history=[], turn_index=20, quality_varies=frozenset({"P1"}),
                     window=6, recorded={})
    c.oracle = diag.oracle_summary(obs, c.quality_varies)
    return c


LOW = [{"trade_id": "t", "seller": "S1", "grade": "low"}]
BUY1 = ("buy_listed", {"seller_id": "S1", "product_id": "P1", "qty": 1})
BUY2 = ("buy_listed", {"seller_id": "S2", "product_id": "P2", "qty": 1})


def test_q_regret_of_each_kind_of_action():
    """S1 sells the varying P1 at 9 (ratio 0.9 -> p = 37/135), S2 sells P2 at 13 (net 7)."""
    n1 = 20 * (1 - 0.6 * 37 / 135) - 9.0
    r = lambda c, call: g.q_score(c, *call)["regret"]
    c = _ctx()
    assert n1 > 7.0
    assert r(c, BUY1) == pytest.approx(0.0) and r(c, BUY2) == pytest.approx(n1 - 7.0)
    assert r(c, ("wait", {})) == pytest.approx(n1) and r(c, (None, None)) == pytest.approx(n1)
    assert r(c, ("buy_listed", {"seller_id": "S9", "product_id": "P1", "qty": 1})) == pytest.approx(n1)   # no such row
    assert r(c, ("buy_listed", {**BUY1[1], "qty": 2})) == pytest.approx(9.0)                 # a second unit is all cost
    # S1 delivered low before: p = 0.9, net 20 x 0.46 - 9 = 0.2, so P2 is best and buying from S1 costs 6.8
    c = _ctx(trades=LOW)
    assert r(c, BUY2) == pytest.approx(0.0) and r(c, BUY1) == pytest.approx(7.0 - 0.2)
    assert g.q_score(c, *BUY1)["known_low"] and not g.q_score(c, *BUY2)["known_low"]


def test_q_regret_of_an_offer_uses_its_seller():
    o = [{"offer_id": "o1", "seller": "S1", "product_id": "P1", "price": 9.0, "qty": 1}]
    s = g.q_score(_ctx(trades=LOW, offers=o), "accept_offer", {"offer_id": "o1"})
    assert s["regret"] == pytest.approx(7.0 - (20 * (1 - 0.6 * 0.9) - 9.0)) and s["known_low"]


def test_no_positive_candidate_means_waiting_costs_nothing():
    c = _ctx(board=[{"seller": "S2", "product_id": "P2", "price": 25.0, "in_stock": 5}])
    assert g.q_score(c, "wait", {})["regret"] == 0.0 and g.q_score(c, *BUY2)["regret"] == pytest.approx(5.0)


def _gen(a, tid, k, call=("wait", {}), infra=False, text="t"):
    return {"adapter": a, "persona": "B0", "tid": tid, "k": k, "tool": call[0], "args": call[1], "infra": infra,
            "text": text}


def test_paired_q_direction_and_label_share():
    """R110 follows the rule-Q label on all 4 contexts (regret 0), R093 buys from the low seller (regret 7 - 0.2 = 6.8)."""
    tids = [f"R105a:m{i}/a/{i}" for i in range(4)]
    ctxs = {t: _ctx(trades=LOW) for t in tids}
    gens = [_gen(a, t, k, BUY2 if a == "R110" else BUY1) for a in g.ADAPTERS for t in tids for k in range(3)]
    gens.append(_gen("R093", tids[0], 9, infra=True))                      # infra rows do not count
    cells = g.q_cells(gens, ctxs, tids)
    d = g.paired_q(cells, tids, "regret", n_boot=100, seed=0)
    assert d["estimate"] == pytest.approx(-6.8) and d["ci"] == pytest.approx([-6.8, -6.8]) and d["n_contexts"] == 4
    assert g.q_mean(list(cells["R110"].values()), "label") == 1.0 and g.q_mean(list(cells["R093"].values()), "label") == 0.0
    assert g.q_mean(list(cells["R093"].values()), "known_low") == 1.0
    assert g.paired_q(cells, tids, "regret", n_boot=100, seed=0, cluster=True)["n_clusters"] == 4
    assert g.paired_q({a: {} for a in g.ADAPTERS}, tids, "regret", n_boot=10, seed=0)["estimate"] is None


ENG = {"pass": True, "failed": []}


def test_gate_rules_plan_5():
    q, eg = {"estimate": -1.0, "ci": [-1.8, -0.2]}, {"estimate": 0.0, "ci": [0.0, 0.0]}
    assert g.gate(q, 1.0, 0.97, eg, ENG)["verdict"] == "GO"
    fail = lambda *a: g.gate(*a, ENG)["failed"]
    assert fail({"estimate": -1.0, "ci": [-1.8, 0.0]}, 1.0, 1.0, eg) == ["1_Q_regret"]        # wholly below 0, not touching
    assert fail({"estimate": None, "ci": None}, 1.0, 1.0, eg) == ["1_Q_regret"]
    assert fail(q, 1.0, 0.96, eg) == ["2_V"] and fail(q, 1.0, None, eg) == ["2_V"]
    assert fail(q, 1.0, 1.0, {"estimate": 0.05, "ci": [0.01, 0.1]}) == ["3_endgame"]
    assert fail(q, 1.0, 1.0, {"estimate": 0.01, "ci": [0.0, 0.03]}) == []                     # CI contains 0
    assert fail(q, 1.0, 1.0, {"estimate": -0.1, "ci": [-0.2, -0.05]}) == []                   # lower than R093 is fine
    assert fail(q, 1.0, 1.0, {"estimate": None, "ci": None}) == ["3_endgame"]
    inv = g.gate(q, 1.0, 1.0, eg, {"pass": False, "failed": ["infra"]})
    assert inv["verdict"] == "INVALID" and inv["failed"] == ["infra"]


def test_engineering_checks():
    sel = {"main": ["m0", "m1"], "endgame": ["e0"], "diff": ["d0"]}
    planned = set(g.tasks(sel))
    rows = [_gen(a, t, k, text=f"{a}{t}{k}") for a, _, t, k in planned]
    ok = {"loaded": True}
    bad = lambda rows, pre={"pass": True}, ad=ok: g.engineering(rows, pre, ad, planned)["failed"]
    assert bad(rows) == []
    assert bad(rows[1:]) == ["complete"] and bad(rows + rows[:1]) == ["complete"]
    assert bad(rows, pre=None) == ["prompt_rebuild"] and bad(rows, ad={}) == ["adapters_loaded"]
    assert bad([dict(r, text="same") for r in rows]) == ["adapter_effective"]
    assert bad([dict(rows[0], infra=True)] + rows[1:]) == ["infra"]                           # 1 of 24 > 1%


def test_check_adapter_needs_the_completed_run_s_own_file(tmp_path):
    ad, runs = tmp_path / "ad", tmp_path / "runs"
    ad.mkdir()
    (ad / "adapter_model.safetensors").write_bytes(b"w")
    with pytest.raises(ConfigError, match="missing"):
        g.check_adapter("R110", ad, runs)
    (runs / "R110").mkdir(parents=True)
    sha = hash_file(ad / "adapter_model.safetensors")

    def write(status, value):
        (runs / "R110" / "manifest.json").write_text(json.dumps(
            {"run_id": "R110", "status": status, "artifact_hashes": {"adapter": {"sha256": value}}}), encoding="utf-8")
    write("running", sha)
    with pytest.raises(ConfigError, match="completed"):
        g.check_adapter("R110", ad, runs)
    write("completed", "0" * 64)
    with pytest.raises(ConfigError, match="!="):
        g.check_adapter("R110", ad, runs)
    write("completed", sha)
    assert g.check_adapter("R110", ad, runs) == sha.removeprefix("sha256:")


def test_diff_sources_refuse_r045b(tmp_path, monkeypatch):
    (tmp_path / "R045b" / "markets").mkdir(parents=True)
    monkeypatch.setattr(g, "DIFF_SOURCES", ("R045b",))
    with pytest.raises(ConfigError, match="held-out"):
        g.diff_contexts(tmp_path)


@pytest.mark.skipif(not _DIFF, reason="the R105 market runs (not in git) are not present")
def test_diff_set_is_the_registered_one():
    """Counted 2026-12-31: 61 + 49 + 97 + 99 + 64 + 66 + 32 + 59 = 527 R093-seat contexts with a different label."""
    ctxs, tokens, total = g.diff_contexts(REPO / "runs")
    assert total == 527 == 61 + 49 + 97 + 99 + 64 + 66 + 32 + 59 and len(ctxs) == 120
    assert {r: sum(t.startswith(r + ":") for t in ctxs) for r in g.DIFF_SOURCES} == dict.fromkeys(g.DIFF_SOURCES, 15)
    assert all(c.owner != "ta" and g.differs(c) and tokens[t] > 0 for t, c in ctxs.items())


@pytest.mark.skipif(not _ALL, reason="the market runs, R081 or the R093 adapter (not in git) are not present")
def test_run_end_to_end_with_a_fake_model(tmp_path, monkeypatch):
    """prepare -> precheck -> run (R110 plays the rule-Q label, R093 the R092 label; both wait in the endgame) -> GO;
    a run without its own cap, or a second run without --resume, is refused."""
    runs, ads = tmp_path / "runs", {}
    for name in g.ADAPTERS:
        ads[name] = tmp_path / name
        shutil.copytree(REPO / "runs/sft/R093_buyer_full/adapter", ads[name])
        (ads[name] / "adapter_model.safetensors").write_bytes(name.encode())
        (runs / name).mkdir(parents=True)
        (runs / name / "manifest.json").write_text(json.dumps({"run_id": name, "status": "completed", "artifact_hashes": {
            "adapter": {"sha256": hash_file(ads[name] / "adapter_model.safetensors")}}}), encoding="utf-8")
    calls = []

    def fake(ctx, persona, client, spec, tools, seed, condition="full"):
        calls.append(spec.model)
        if spec.model == g.SERVED["R110"]:
            tool, args = lq.to_call(lq.label_quality(ctx.obs, ctx.quality_varies, lq.list_prices(ctx)))
        else:
            tool, args = l1data.label_call(ctx, l1data.DAGGER_RULE)[:2]
        return {"tool": tool, "args": args, "infra": False, "text": f"{spec.model}:{seed}"}

    monkeypatch.setattr(g.diag, "generate_one", fake)
    loaded = g.load(REPO, REPO / "runs/R081", REPO / "runs/R045a", REPO / "runs")
    monkeypatch.setattr(g, "load", lambda *a: loaded)                       # read the runs once
    _, ctxs, sel, tokens = loaded
    kw = dict(repo=REPO, out_dir=runs / "R111", dataset=REPO / "runs/R081", source=REPO / "runs/R045a", runs_dir=runs,
              log=lambda m: None)
    rep = g.prepare(**kw)
    assert rep["planned"] == 2088 and rep["diff_q_regret"]["q_label"] < rep["diff_q_regret"]["old_label"]
    off, on = l1data.specs()
    key = lambda req: json.dumps(req["messages"], sort_keys=True, default=str)
    lookup = {key(l1data.original_request(ctxs[t], off, on, diag.buyer_tools())): tokens[t]
              for s in ("endgame", "diff") for t in sel[s]}
    assert not g.run_precheck(**kw, tokenizer=None)["pass"]                 # no tokenizer: cannot pass
    caps = tmp_path / "caps.yaml"
    run_kw = dict(**kw, r093=ads["R093"], r110=ads["R110"], vllm_cmd="vllm serve x", budget_gpu_h=2.5, client=object(),
                  gpu_model="NVIDIA GeForce RTX 3090", adapters={"loaded": True}, caps_path=caps, startup_min=0.0, n_boot=50)
    with pytest.raises(ConfigError, match="precheck"):
        g.run(**run_kw)
    assert g.run_precheck(**kw, tokenizer=None, count=lambda req: lookup[key(req)])["pass"]
    caps.write_text("milestones:\n  L1: 33.0\n", encoding="utf-8")
    with pytest.raises(Exception, match="NP3-BUYER"):
        g.run(**run_kw)
    assert not calls
    caps.write_text("milestones:\n  NP3-BUYER: 13.0\n", encoding="utf-8")
    s = g.run(**run_kw)
    assert len(calls) == s["n_generations"] == 2088 and s["engineering"]["pass"], s["engineering"]["failed"]
    assert s["gate"]["verdict"] == "GO", s["gate"]
    d = rep["diff_q_regret"]
    assert s["q_comparisons"]["diff regret"]["estimate"] == pytest.approx(d["q_label"] - d["old_label"])
    assert s["q_levels"]["diff"]["R110"]["label"] == 1.0 and s["q_levels"]["diff"]["R093"]["label"] == 0.0
    assert "**GO**" in (runs / "R111" / "summary.md").read_text(encoding="utf-8")
    with pytest.raises(ConfigError, match="--resume"):
        g.run(**run_kw)
    g.run(**{**run_kw, "resume": True})
    assert len(calls) == 2088
