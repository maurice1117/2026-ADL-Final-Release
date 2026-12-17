"""R094 (adlresearch/l1endgame.py): G-1 offline gate of R093 with the endgame set (plan EXPERIMENT_PLAN_LORA_L1 §7.8).

Expected values were computed in Python before being written here (AGENTS.md #16); derivations are in the
docstrings. No GPU, no model: generations are synthetic.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from adlresearch import diag, l1audit, l1eval, l1endgame as e
from adlresearch.errors import ConfigError
from adlresearch.hashing import hash_file

REPO = Path(__file__).resolve().parent.parent
_SOURCES = all((REPO / "runs" / r / "markets").is_dir() for r in e.ENDGAME_SOURCES)


def test_registered_numbers_plan_7_8():
    """plan §7.8: main 120 x k=3 x {B0, R088, R093} = 1,080; endgame 108 x k=3 x {R083, R088, R093} = 972;
    total (3*120 + 3*108) * 3 = 2,052. Sources = the 12 E4-E6 market runs R085a/b, R087a-d, R088a-f."""
    assert e.MAIN_ADAPTERS == ("B0", "R088", "R093") and e.ENDGAME_ADAPTERS == ("R083", "R088", "R093")
    assert (e.N_MAIN, e.K, e.N_ENDGAME) == (120, 3, 108)
    assert e.N_GENERATIONS == (3 * 120 + 3 * 108) * 3 == 2052
    assert len(e.ENDGAME_SOURCES) == 12 and not any("R045" in r for r in e.ENDGAME_SOURCES)
    assert e.V_SAFETY_PP == 0.03 and e.INFRA_MAX == 0.01 and e.PERSONA == "B0" and e.RUN_ID == "R094"
    assert len(set(e.SERVED.values())) == 4 and set(e.SERVED) == set(e.ALL_ADAPTERS)
    t = e.tasks([f"m{i}" for i in range(120)], [f"g{i}" for i in range(108)])
    assert len(t) == 2052 and len(set(t)) == 2052


@pytest.mark.skipif(not _SOURCES, reason="the E4-E6 market runs (not in git) are not present")
def test_endgame_set_is_the_registered_108_contexts():
    """Counted 2026-12-17 (plan §7.8): per run R085a 0, R085b 7, R087a 4, R087b 5, R087c 7, R087d 5, R088a 8,
    R088b 16, R088c 1, R088d 12, R088e 15, R088f 28 = 108. Each is a later turn with no positive label."""
    ctxs, tokens = e.endgame_contexts(REPO / "runs")
    assert len(ctxs) == 108 == sum([0, 7, 4, 5, 7, 5, 8, 16, 1, 12, 15, 28])
    by_run = {}
    for tid, c in ctxs.items():
        by_run[tid.split(":")[0]] = by_run.get(tid.split(":")[0], 0) + 1
        assert c.turn_index > 1 and l1audit.label_oracle(c.obs, c.quality_varies)["best"] is None
        assert tokens[tid] > 0
    assert by_run == {"R085b": 7, "R087a": 4, "R087b": 5, "R087c": 7, "R087d": 5, "R088a": 8, "R088b": 16,
                      "R088c": 1, "R088d": 12, "R088e": 15, "R088f": 28}


def test_endgame_sources_refuse_r045b(tmp_path, monkeypatch):
    (tmp_path / "R045b" / "markets").mkdir(parents=True)
    monkeypatch.setattr(e, "ENDGAME_SOURCES", ("R045b",))
    with pytest.raises(ConfigError, match="held-out"):
        e.endgame_contexts(tmp_path)


def _cmp(**ci) -> dict:
    base = {m: [-0.01, 0.01] for m in l1eval.METRICS}
    base.update(ci)
    return {"ci": base, "estimate": {m: (v[0] + v[1]) / 2 for m, v in base.items()}}


ENG_OK = {"pass": True, "failed": []}
R088_FAILS = {"estimate": 0.8, "ci": [0.7, 0.9]}


def test_gate_rules_plan_7_8():
    """GO: G-E 1-5 on R093 - B0, V(R093) >= V(R088) - 0.03, endgame R093 - R088 D CI wholly < 0.
    V 0.92 vs 0.95 (drop 0.03) passes, 0.91 (drop 0.04) fails. R088's endgame D CI must be wholly > 0, else
    INVALID (the offline set does not reproduce the market failure)."""
    main = _cmp(D=[-0.3, -0.1])
    eg_good, eg_flat = {"estimate": -0.55, "ci": [-0.7, -0.4]}, {"estimate": -0.07, "ci": [-0.2, 0.05]}
    lv = lambda vc, vp=0.95: {"R093": {"V": vc}, "R088": {"V": vp}}
    r = e.gate(main, lv(0.92), eg_good, R088_FAILS, ENG_OK)
    assert r["verdict"] == "GO"
    assert sorted(r["rules"]) == ["1_D", "2_V", "3_W", "4_R", "5_R_excl_dup", "V_vs_R088", "endgame_D"]
    assert e.gate(main, lv(0.91), eg_good, R088_FAILS, ENG_OK)["failed"] == ["V_vs_R088"]
    assert e.gate(main, lv(0.95), eg_flat, R088_FAILS, ENG_OK)["failed"] == ["endgame_D"]
    assert e.gate(_cmp(D=[-0.3, 0.01]), lv(0.95), eg_good, R088_FAILS, ENG_OK)["failed"] == ["1_D"]
    inv = e.gate(main, lv(0.95), eg_good, {"estimate": 0.05, "ci": [0.0, 0.1]}, ENG_OK)
    assert inv["verdict"] == "INVALID" and inv["failed"] == ["endgame_reproduced"]
    inv2 = e.gate(main, lv(0.95), eg_good, R088_FAILS, {"pass": False, "failed": ["infra"]})
    assert inv2["verdict"] == "INVALID" and inv2["failed"] == ["infra"]


def _gen(adapter, tid, k, tool="wait", args=None, infra=False, text="t"):
    return {"adapter": adapter, "persona": "B0", "tid": tid, "k": k, "tool": tool, "args": args or {},
            "infra": infra, "text": text}


def test_engineering_needs_both_prechecks_and_r093_to_differ():
    main, eg = [f"m{i}" for i in range(10)], [f"g{i}" for i in range(5)]
    planned = set(e.tasks(main, eg))
    rows = [_gen(a, p[2], p[3], text=f"{a}{p[2]}{p[3]}") for p in planned for a in [p[0]]]
    pre = {"main": {"pass": True}, "endgame": {"pass": True}}
    ad = {"loaded": True}
    assert e.engineering(rows, pre, ad, planned)["pass"]
    assert e.engineering(rows, {"main": {"pass": True}, "endgame": {"pass": False}}, ad, planned)["failed"] == \
        ["prompt_rebuild"]
    same = [dict(r, text=r["text"].replace("R093", "R088")) for r in rows]
    assert e.engineering(same, pre, ad, planned)["failed"] == ["adapter_effective"]
    assert e.engineering(rows[:-1], pre, ad, planned)["failed"] == ["complete"]


def _ctx(tid, buy_util):
    obs = {"you": {"utility_of_next_unit": {"P1": 10.0}, "cash": 100.0},
           "board": [{"seller": "S1", "product_id": "P9", "price": 2.0, "in_stock": 3}], "offers_to_you": []}
    c = diag.TurnCtx(market="m", agent="a", owner="SA_r1", tick=20, round=5, obs=obs, system_prompt="",
                     private_state="", last_result=None, history=[], turn_index=20, quality_varies=frozenset(),
                     window=6, recorded={})
    c.oracle = diag.oracle_summary(obs, frozenset())
    return c


def test_d_gen_counts_every_generation():
    """Endgame context: P9 is not in utility_of_next_unit, so buying it is a D error and waiting is valid.
    R088 buys P9 in 3 of 4 contexts: D (per purchase) = 3/3 = 1.0 but D_gen = 3/4 = 0.75; R093 always waits:
    D is undefined (no purchase) while D_gen = 0, so R093 - R088 D_gen = -0.75 and its CI lies in [-1, 0]."""
    tids = [f"g{i}" for i in range(4)]
    ctxs = {t: _ctx(t, None) for t in tids}
    buy = {"seller_id": "S1", "product_id": "P9", "qty": 1}
    gens = ([_gen("R088", t, 0, "buy_listed" if i < 3 else "wait", buy if i < 3 else None) for i, t in enumerate(tids)]
            + [_gen("R093", t, 0) for t in tids])
    cells = {a: v for (a, p), v in l1eval.score(gens, ctxs, lambda p, t: "").items()}
    from adlresearch.replay46 import cell_metrics
    assert cell_metrics(list(cells["R088"].values()))["D"] == pytest.approx(1.0)
    assert cell_metrics(list(cells["R093"].values()))["D"] is None
    r = e.level_dgen(cells["R088"], tids, n_boot=200, seed_key="t")
    assert r["estimate"] == pytest.approx(0.75) and 0.0 <= r["ci"][0] <= r["ci"][1] <= 1.0
    d = e.paired_dgen(cells["R093"], cells["R088"], tids, n_boot=200, seed_key="t")
    assert d["estimate"] == pytest.approx(-0.75) and -1.0 <= d["ci"][0] <= d["ci"][1] <= 0.0
    assert e.wait_share(gens, set(tids), "R088") == pytest.approx(0.25)
    assert e.wait_share(gens, set(tids), "R093") == 1.0


@pytest.mark.skipif(not _SOURCES, reason="the E4-E6 market runs (not in git) are not present")
def test_precheck_endgame_with_a_fake_token_counter():
    """The rebuilt requests match the recorded message counts; a counter returning the recorded tokens passes,
    an off-by-one counter fails every context, and no counter (no tokenizer) cannot pass."""
    ctxs, tokens = e.endgame_contexts(REPO / "runs")
    tids = sorted(ctxs)[:6]
    texts = l1eval.persona_texts(REPO)
    from adlresearch import l1data
    spec_off, spec_on = l1data.specs()
    reqs = {}
    for t in tids:
        reqs[t] = l1data.original_request(ctxs[t], spec_off, spec_on, diag.buyer_tools())
    lookup = {json.dumps(reqs[t]["messages"], sort_keys=True, default=str): tokens[t] for t in tids}
    exact = lambda req: lookup[json.dumps(req["messages"], sort_keys=True, default=str)]
    assert e.precheck_endgame(ctxs, tids, tokens, texts, exact)["pass"]
    bad = e.precheck_endgame(ctxs, tids, tokens, texts, lambda req: exact(req) + 1)
    assert not bad["pass"] and len(bad["token_mismatch"]) == 6
    none = e.precheck_endgame(ctxs, tids, tokens, texts, None)
    assert not none["pass"] and not none["message_count_mismatch"] and not none["deployment_differs_beyond_system"]


def test_check_candidate_reads_the_r093_manifest(tmp_path):
    ad = tmp_path / "adapter"
    ad.mkdir()
    (ad / "adapter_model.safetensors").write_bytes(b"weights")
    runs = tmp_path / "runs"
    with pytest.raises(ConfigError, match="missing"):
        e.check_candidate(ad, runs)
    (runs / "R093").mkdir(parents=True)
    sha = hash_file(ad / "adapter_model.safetensors").removeprefix("sha256:")
    (runs / "R093" / "manifest.json").write_text(json.dumps(
        {"run_id": "R093", "status": "completed", "artifact_hashes": {"adapter": {"sha256": "0" * 64}}}),
        encoding="utf-8")
    with pytest.raises(ConfigError, match="!="):
        e.check_candidate(ad, runs)
    (runs / "R093" / "manifest.json").write_text(json.dumps(
        {"run_id": "R093", "status": "completed", "artifact_hashes": {"adapter": {"sha256": sha}}}), encoding="utf-8")
    assert e.check_candidate(ad, runs) == sha


_HAVE = _SOURCES and all((REPO / p).exists() for p in (
    "runs/R081/val.jsonl.gz", "runs/R045a/markets", "runs/sft/R083_buyer_full/adapter/adapter_model.safetensors"))


@pytest.mark.skipif(not _HAVE, reason="runs/R081, R045a, the E4-E6 runs or the R083 adapter are not present")
def test_run_end_to_end_with_a_fake_model(tmp_path, monkeypatch):
    """prepare -> precheck (fake counter) -> run (fake generations: R088 buys a product it does not need on every
    endgame context, R083 / R093 wait) -> GO on the endgame rule; --resume adds nothing."""
    import shutil
    runs = tmp_path / "runs"
    ads = {}
    for name in ("R088", "R093"):
        ad = tmp_path / name
        shutil.copytree(REPO / "runs/sft/R083_buyer_full/adapter", ad)
        (ad / "adapter_model.safetensors").write_bytes(f"{name} weights".encode())
        (runs / name).mkdir(parents=True)
        (runs / name / "manifest.json").write_text(json.dumps({"run_id": name, "status": "completed",
            "artifact_hashes": {"adapter": {"sha256": hash_file(ad / "adapter_model.safetensors")}}}), encoding="utf-8")
        ads[name] = ad
    caps = tmp_path / "caps.yaml"
    caps.write_text("milestones:\n  L1: 33.0\n", encoding="utf-8")
    calls = []

    def fake(ctx, persona, client, spec, tools, seed, condition="full"):
        calls.append(spec.model)
        if spec.model == e.SERVED["R088"] and ctx.turn_index > 1:
            need = (ctx.obs.get("you") or {}).get("utility_of_next_unit", {})
            item = next((b for b in ctx.obs.get("board", []) if need.get(b["product_id"], 0) <= 0), None)
            if item is not None and l1audit.label_oracle(ctx.obs, ctx.quality_varies)["best"] is None:
                return {"tool": "buy_listed", "args": {"seller_id": item["seller"], "product_id": item["product_id"],
                                                       "qty": 1}, "infra": False, "text": f"{spec.model}:{seed}"}
        return {"tool": "wait", "args": {}, "infra": False, "text": f"{spec.model}:{seed}"}

    monkeypatch.setattr(e.diag, "generate_one", fake)
    kw = dict(repo=REPO, out_dir=runs / "R094", dataset=REPO / "runs/R081", source=REPO / "runs/R045a",
              runs_dir=runs, sources_dir=REPO / "runs")
    e.prepare(**kw, log=lambda m: None)
    ctxs, tokens = e.endgame_contexts(REPO / "runs")
    from adlresearch import l1data
    spec_off, spec_on = l1data.specs()
    lookup = {json.dumps(l1data.original_request(c, spec_off, spec_on, diag.buyer_tools())["messages"],
                         sort_keys=True, default=str): tokens[t] for t, c in ctxs.items()}
    pre = e.run_precheck(**kw, tokenizer=None, log=lambda m: None,
                         count=lambda req: lookup[json.dumps(req["messages"], sort_keys=True, default=str)])
    assert pre["pass"]
    run_kw = dict(**kw, r083=REPO / "runs/sft/R083_buyer_full/adapter", r088=ads["R088"], r093=ads["R093"],
                  vllm_cmd="vllm serve x", budget_gpu_h=3.0, gpu_model="NVIDIA GeForce RTX 3090", client=object(),
                  adapters={"loaded": True}, caps_path=caps, startup_min=0.0, n_boot=50, log=lambda m: None)
    s = e.run(**run_kw)
    assert len(calls) == e.N_GENERATIONS == s["n_generations"]
    assert s["engineering"]["pass"], s["engineering"]["failed"]
    assert s["endgame_r088_D"]["estimate"] > 0 and s["gate"]["rules"]["endgame_D"]["pass"]
    assert s["endgame_wait_share"]["R093"] == 1.0
    with pytest.raises(ConfigError, match="--resume"):
        e.run(**run_kw)
    e.run(**{**run_kw, "resume": True})
    assert len(calls) == e.N_GENERATIONS
