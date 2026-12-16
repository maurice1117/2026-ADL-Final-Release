"""R089 (adlresearch/l1gate1.py): the G-1 offline gate of R088 (plan EXPERIMENT_PLAN_LORA_L1 §7.7).

Expected values were computed in Python before being written here (AGENTS.md #16); derivations are in the
docstrings. No GPU, no model: contexts are minimal stand-ins, generations are synthetic.
"""
from __future__ import annotations

import json

import pytest

from adlresearch import diag, l1eval, l1gate1 as g
from adlresearch.errors import ConfigError
from adlresearch.hashing import hash_file


def test_registered_numbers_plan_7_7():
    """plan §7.7: 120 contexts x k=3 x 3 adapters = 1,080; persona B0; V safety 3 pp; R084's seeds."""
    assert g.ADAPTERS == ("B0", "R083", "R088") and (g.N_CONTEXTS, g.K) == (120, 3)
    assert g.N_GENERATIONS == 120 * 3 * 3 == 1080
    assert g.PERSONA == "B0" and g.V_SAFETY_PP == 0.03 and g.INFRA_MAX == 0.01
    assert g.RUN_ID == "R089" and g.CANDIDATE_RUN == "R088"
    t = g.tasks([f"t{i}" for i in range(120)])
    assert len(t) == 1080 and len(set(t)) == 1080 and {x[1] for x in t} == {"B0"}


def test_check_candidate_reads_the_r088_manifest(tmp_path):
    ad = tmp_path / "adapter"
    ad.mkdir()
    (ad / "adapter_model.safetensors").write_bytes(b"weights")
    runs = tmp_path / "runs"
    with pytest.raises(ConfigError, match="missing"):
        g.check_candidate(ad, runs)
    (runs / "R088").mkdir(parents=True)
    sha = hash_file(ad / "adapter_model.safetensors")

    def manifest(status, s):
        (runs / "R088" / "manifest.json").write_text(json.dumps(
            {"run_id": "R088", "status": status, "artifact_hashes": {"adapter": {"sha256": s}}}), encoding="utf-8")

    manifest("running", sha)
    with pytest.raises(ConfigError, match="not a completed"):
        g.check_candidate(ad, runs)
    manifest("completed", "sha256:" + "0" * 64)
    with pytest.raises(ConfigError, match="!="):
        g.check_candidate(ad, runs)
    manifest("completed", sha.removeprefix("sha256:"))          # sft_run records the bare hex
    assert g.check_candidate(ad, runs) == sha.removeprefix("sha256:")


def _cmp(**ci) -> dict:
    base = {m: [-0.01, 0.01] for m in l1eval.METRICS}
    base.update(ci)
    return {"ci": base, "estimate": {m: (v[0] + v[1]) / 2 for m, v in base.items()}}


ENG_OK = {"pass": True, "failed": []}


def test_gate_1_rules_1_to_5_and_v_against_r083():
    """GO needs G-E rules 1-5 on R088 - B0 (no rule 6) and V(R088) >= V(R083) - 0.03.
    0.92 vs 0.95: drop 0.03 -> passes (not more than 3 pp); 0.91: drop 0.04 -> NO-GO."""
    good = _cmp(D=[-0.3, -0.1])
    lv = lambda v88, v83=0.95: {"R088": {"V": v88}, "R083": {"V": v83}}
    r = g.gate_1(good, lv(0.92), ENG_OK)
    assert r["verdict"] == "GO" and "6_persona" not in r["rules"]
    assert sorted(r["rules"]) == ["1_D", "2_V", "3_W", "4_R", "5_R_excl_dup", "V_vs_R083"]
    assert g.gate_1(good, lv(0.91), ENG_OK)["failed"] == ["V_vs_R083"]
    assert g.gate_1(_cmp(D=[-0.3, 0.01]), lv(0.95), ENG_OK)["failed"] == ["1_D"]
    assert g.gate_1(_cmp(D=[-0.3, -0.1], R=[0.5, 2.0]), lv(0.95), ENG_OK)["failed"] == ["4_R"]
    assert g.gate_1(good, lv(0.79, 0.80), ENG_OK)["failed"] == ["2_V"]          # V >= 0.80 (rule 2)
    inv = g.gate_1(good, lv(0.95), {"pass": False, "failed": ["infra"]})
    assert inv["verdict"] == "INVALID" and inv["failed"] == ["infra"]


def _gen(adapter, tid, k, tool="wait", args=None, infra=False, text="t"):
    return {"adapter": adapter, "persona": "B0", "tid": tid, "k": k, "tool": tool, "args": args or {},
            "infra": infra, "text": text}


def test_engineering_needs_r088_to_differ_from_b0_and_r083():
    tids = [f"t{i}" for i in range(40)]
    planned = set(g.tasks(tids))
    rows = [_gen(a, t, k, text=f"{a}{t}{k}") for a in g.ADAPTERS for t in tids for k in range(3)]
    ok, ad = {"pass": True}, {"loaded": True}
    assert g.engineering(rows, ok, ad, planned)["pass"]
    same83 = [dict(r, text=r["text"].replace("R088", "R083")) for r in rows]    # R088 == R083 everywhere
    assert g.engineering(same83, ok, ad, planned)["failed"] == ["adapter_effective"]
    assert g.engineering(rows[:-1], ok, ad, planned)["failed"] == ["complete"]
    infra = [dict(r, infra=(i < 4)) for i, r in enumerate(rows)]                # 4 / 360 = 1.1% > 1%
    assert "infra" in g.engineering(infra, ok, ad, planned)["failed"]


def _ctx(board, tid="t0"):
    obs = {"you": {"utility_of_next_unit": {"P1": 10.0, "P2": 7.0}, "cash": 100.0}, "board": board,
           "offers_to_you": []}
    c = diag.TurnCtx(market="m", agent="a", owner="B0_r1", tick=3, round=1, obs=obs, system_prompt="",
                     private_state="", last_result=None, history=[], turn_index=2, quality_varies=frozenset(),
                     window=6, recorded={})
    c.oracle = diag.oracle_summary(obs, frozenset())
    return c


def test_contested_choices_shares():
    """t0: best P1 (net 8) shows stock 1 -> contested; R088 label = S2/P2 (stock 2). t1 is uncontested (ignored).
    R083 buys S1/P1 twice and waits once -> contested 2/3, no purchase 1/3; R088 buys S2/P2 3x -> uncontested 1,
    label match 1."""
    cont = [{"seller": "S1", "product_id": "P1", "price": 2.0, "in_stock": 1},
            {"seller": "S2", "product_id": "P2", "price": 1.0, "in_stock": 2}]
    free = [{"seller": "S1", "product_id": "P1", "price": 2.0, "in_stock": 5}]
    ctxs = {"t0": _ctx(cont), "t1": _ctx(free, "t1")}
    p1 = {"seller_id": "S1", "product_id": "P1", "qty": 1}
    p2 = {"seller_id": "S2", "product_id": "P2", "qty": 1}
    gens = ([_gen("R083", "t0", 0, "buy_listed", p1), _gen("R083", "t0", 1, "buy_listed", p1), _gen("R083", "t0", 2)]
            + [_gen("R088", "t0", k, "buy_listed", p2) for k in range(3)]
            + [_gen("R088", "t1", k, "buy_listed", p1) for k in range(3)])
    c = g.contested_choices(gens, ctxs, ["t0", "t1"])
    assert c["n_contexts"] == 1 and c["with_alternative"] == 1
    r83, r88 = c["by_adapter"]["R083"], c["by_adapter"]["R088"]
    assert r83["n"] == 3 and r83["contested"] == pytest.approx(2 / 3) and r83["no_purchase"] == pytest.approx(1 / 3)
    assert r83["r088_label"] == 0
    assert r88 == {"n": 3, "uncontested": 1.0, "contested": 0.0, "no_purchase": 0.0, "r088_label": 1.0}
    assert c["by_adapter"]["B0"] == {"n": 0}


REPO = __import__("pathlib").Path(__file__).resolve().parent.parent
_HAVE = all((REPO / p).exists() for p in ("runs/R081/val.jsonl.gz", "runs/R045a/markets",
                                          "runs/sft/R083_buyer_full/adapter/adapter_model.safetensors"))


@pytest.mark.skipif(not _HAVE, reason="runs/R081, runs/R045a or the R083 adapter (not in git) are not present")
def test_run_end_to_end_with_a_fake_model(tmp_path, monkeypatch):
    """prepare -> precheck -> run (fake generations, budget gate on a tmp L1 cap) -> summary; then --resume
    is required and generates nothing more."""
    import shutil
    runs = tmp_path / "runs"
    ad = tmp_path / "r088"
    shutil.copytree(REPO / "runs/sft/R083_buyer_full/adapter", ad)
    (ad / "adapter_model.safetensors").write_bytes(b"r088 weights")
    (runs / "R088").mkdir(parents=True)
    (runs / "R088" / "manifest.json").write_text(json.dumps({"run_id": "R088", "status": "completed",
        "artifact_hashes": {"adapter": {"sha256": hash_file(ad / "adapter_model.safetensors")}}}), encoding="utf-8")
    caps = tmp_path / "caps.yaml"
    caps.write_text("milestones:\n  L1: 25.0\n", encoding="utf-8")
    calls = []

    def fake(ctx, persona, client, spec, tools, seed, condition="full"):
        calls.append(spec)
        return {"tool": "wait", "args": {}, "infra": False, "text": f"{spec.model}:{seed}", "out_tokens": 1,
                "in_tokens": 1}

    monkeypatch.setattr(g.diag, "generate_one", fake)
    kw = dict(repo=REPO, out_dir=runs / "R089", dataset=REPO / "runs/R081", source=REPO / "runs/R045a")
    g.prepare(**kw, runs_dir=runs, log=lambda m: None)
    assert g.run_precheck(**kw, log=lambda m: None)["pass"]
    run_kw = dict(**kw, runs_dir=runs, r083=REPO / "runs/sft/R083_buyer_full/adapter", r088=ad, vllm_cmd="vllm serve x",
                  budget_gpu_h=2.0, gpu_model="NVIDIA GeForce RTX 3090", client=object(), adapters={"loaded": True},
                  caps_path=caps, startup_min=0.0, n_boot=50, log=lambda m: None)
    s = g.run(**run_kw)
    assert len(calls) == g.N_GENERATIONS and s["n_generations"] == g.N_GENERATIONS
    assert s["engineering"]["checks"]["complete"]["pass"] and s["gate"]["verdict"] in ("GO", "NO-GO")
    m = json.loads((runs / "R089" / "manifest.json").read_text(encoding="utf-8"))
    assert m["run_id"] == "R089" and m["status"] == "completed"
    with pytest.raises(ConfigError, match="--resume"):
        g.run(**run_kw)
    g.run(**{**run_kw, "resume": True})
    assert len(calls) == g.N_GENERATIONS
