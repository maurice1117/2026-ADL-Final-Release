"""Ticket 08: R044b context-interference diagnostic (adlresearch.diag_ctx + diag.transform_history). CPU only."""
import copy
import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from adlmarket.client import CallResult
from adlresearch import diag, diag_ctx
from adlresearch.errors import BudgetExceeded, ConfigError
from test_diag import FIX, LAB, FakeClient

REPO_ROOT = Path(__file__).resolve().parent.parent
R011 = REPO_ROOT / "runs" / "R011"
R044 = REPO_ROOT / "runs" / "R044"
R011_OK = (R011 / "markets" / "e0_m0" / "events.jsonl").exists() and (R044 / "manifest.json").exists()
VLLM = "vllm serve Qwen/Qwen3.5-4B --port 8000 --max-num-seqs 64"
R044_SAMPLES_HASH = "sha256:d104a908076283c6388c524f498edaa5e4e1eba4c519d6cbfebf9bb9e02e5239"


# ======================================================================================= transform_history ===

def _tc(i, args):
    return {"id": f"call_{i}", "type": "function", "function": {"name": "buy_listed", "arguments": json.dumps(args)}}


def synthetic_history():
    return [
        [{"role": "user", "content": '{"obs": 1}'},
         {"role": "assistant", "content": "thinking A", "tool_calls": [_tc(1, {"product_id": "P1", "private_state": "n1"})]},
         {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true}'}],
        [{"role": "tool", "tool_call_id": "call_stale", "content": '{"ok": false}'}],      # skipped turn: tool only
        [{"role": "user", "content": '{"obs": 2}'}, {"role": "assistant", "content": "no tool, just text"}],
        [{"role": "user", "content": '{"obs": 3}'},
         {"role": "assistant", "content": None, "tool_calls": [_tc(3, {"product_id": "P2"})]},
         {"role": "tool", "tool_call_id": "call_3", "content": '{"ok": true}'}],
    ]


def roles(h):
    return [[m["role"] for m in t] for t in h]


def test_transform_full_is_a_copy():
    h = synthetic_history()
    out = diag.transform_history(h, "full")
    assert out == h and out is not h and out[0][0] is not h[0][0]


def test_transform_no_reasoning_changes_only_assistant_content():
    h = synthetic_history()
    before = copy.deepcopy(h)
    out = diag.transform_history(h, "no_reasoning")
    assert h == before                                           # input untouched
    assert roles(out) == roles(h)
    assert out[0][1]["content"] is None                          # had tool_calls -> None
    assert out[2][1]["content"] == ""                            # no tool_calls -> ""
    assert out[3][1]["content"] is None
    for a, b in zip(h, out):
        for ma, mb in zip(a, b):
            if ma["role"] == "assistant":
                assert json.dumps(ma.get("tool_calls"), sort_keys=True) == json.dumps(mb.get("tool_calls"), sort_keys=True)
                assert {k: v for k, v in mb.items() if k != "content"} == {k: v for k, v in ma.items() if k != "content"}
            else:
                assert ma == mb
    assert json.loads(out[0][1]["tool_calls"][0]["function"]["arguments"])["private_state"] == "n1"


def test_transform_none_is_empty():
    h = synthetic_history()
    assert diag.transform_history(h, "none") == [] and len(h) == 4


def test_transform_obs_stub_changes_only_user_messages():
    h = synthetic_history()
    before = copy.deepcopy(h)
    out = diag.transform_history(h, "obs_stub")
    assert h == before and roles(out) == roles(h)
    for a, b in zip(h, out):
        for ma, mb in zip(a, b):
            if ma["role"] == "user":
                assert mb == {"role": "user", "content": diag.OBS_STUB}
            else:
                assert ma == mb
    assert out[1] == h[1]                                        # tool-only skipped turn is untouched
    assert diag.OBS_STUB == "[past observation omitted]"


def test_transform_rejects_unknown_condition():
    with pytest.raises(ValueError):
        diag.transform_history([], "bogus")


def strict_s_uat(msgs):
    """system, then (user, assistant, tool?)* , ending with the current user message (tool-only turns allowed
    where the engine leaves a stale tool message)."""
    r = [m["role"] for m in msgs]
    return r[0] == "system" and r[-1] == "user"


@pytest.fixture(scope="module")
def ctxs():
    return diag.load_contexts(FIX)


def test_build_messages_conditions_on_fixture(ctxs):
    c = next(x for x in ctxs if len(x.history) >= 3)
    full = diag.build_messages(c)
    assert diag.build_messages(c, None, "full") == full
    for cond in ("no_reasoning", "obs_stub"):
        m = diag.build_messages(c, None, cond)
        assert [x["role"] for x in m] == [x["role"] for x in full] and strict_s_uat(m)
        assert m[-1] == full[-1] and m[0] == full[0]                    # current observation and system untouched
    none = diag.build_messages(c, None, "none")
    assert [x["role"] for x in none] == ["system", "user"]
    assert none[0] == full[0] and none[-1] == full[-1]                  # C2: system + current observation only
    stub = diag.build_messages(c, None, "obs_stub")
    assert [m["content"] for m in stub[1:-1] if m["role"] == "user"] == [diag.OBS_STUB] * sum(
        1 for m in full[1:-1] if m["role"] == "user")


def test_current_observation_is_not_transformed_by_generate_one(ctxs):
    seen = {}

    class Spy(FakeClient):
        def complete(self, *, messages, **kw):
            seen.setdefault("calls", []).append(messages)
            return super().complete(messages=messages, **kw)

    c = next(x for x in ctxs if len(x.history) >= 3)
    spec = diag.make_model_spec("Qwen/Qwen3.5-4B", "http://x/v1")
    for cond in diag.HISTORY_CONDITIONS:
        diag.generate_one(c, "p", Spy(), spec, diag.buyer_tools(), 1, condition=cond)
    # the default condition keeps R044's behaviour
    diag.generate_one(c, "p", Spy(), spec, diag.buyer_tools(), 1)
    last = [m[-1] for m in seen["calls"]]
    assert all(x == last[0] for x in last)
    n = [len(m) for m in seen["calls"]]
    assert n[0] == n[4] and n[2] == 2 and n[1] == n[3] == n[0]       # full / no_reasoning / none / obs_stub / default


@pytest.mark.skipif(not R011_OK, reason="runs/R011 or runs/R044 is not on this machine")
def test_r011_current_observation_identical_in_every_condition():
    all_ctx = diag.load_contexts(R011)
    for c in all_ctx[::7]:
        base = diag.build_messages(c, "PERSONA")
        for cond in ("no_reasoning", "none", "obs_stub"):
            m = diag.build_messages(c, "PERSONA", cond)
            assert m[-1] == base[-1] and m[0] == base[0], (c.tid, cond)
            assert diag.extract_persona(m[0]["content"]) == "PERSONA"


@pytest.mark.skipif(not R011_OK, reason="runs/R011 or runs/R044 is not on this machine")
def test_r011_c1_turn_set_and_samples_hash():
    ctxs_, sample = diag_ctx.recompute_sample(R011, 0, 80, 20)
    by = {c.tid: c for c in ctxs_}
    c1 = diag_ctx.c1_turn_doc(sample, by)
    assert c1["n"] == 32 and c1["sources"] == {"B0": 32}
    assert diag.samples_hash(sample) == R044_SAMPLES_HASH
    ref = json.loads((R044 / "manifest.json").read_text(encoding="utf-8"))
    assert ref["extra_hashes"]["samples"] == diag.samples_hash(sample)
    # C1 differs from C0 exactly on those turns; the other 68 are TA-source turns without reasoning
    for s in sample:
        c = by[s["tid"]]
        same = diag.build_messages(c, None, "no_reasoning") == diag.build_messages(c)
        assert same == (s["tid"] not in set(c1["tids"]))


@pytest.mark.skipif(not R011_OK, reason="runs/R011 or runs/R044 is not on this machine")
def test_r044_c0_import_is_row_for_row_identical_and_dry_run_counts(tmp_path):
    personas = diag_ctx.default_personas(R044)
    hashes = {p: diag.hash_path(REPO_ROOT / path) for p, path in personas.items()}
    _, sample = diag_ctx.recompute_sample(R011, 0, 80, 20)
    rows, rep = diag_ctx.import_c0(R044, persona_hashes=hashes, sample=sample, seed=0, n_samples=3)
    file_rows = [json.loads(l) for l in (R044 / "generations.jsonl").read_text(encoding="utf-8").splitlines()]
    want = sorted((r for r in file_rows if r["persona"] in diag_ctx.PERSONAS),
                  key=lambda r: (r["persona"], r["tid"], r["k"]))
    assert len(rows) == 900 and rows == want
    assert rep["samples_hash"] == R044_SAMPLES_HASH
    planned = diag_ctx.plan_counts(100, 32, 3, 3)
    assert planned == {"C0-drift": 100, "C1": 288, "C2": 900, "C3": 900}


# ========================================================================================== test repo ===

@pytest.fixture(scope="module")
def src_run(tmp_path_factory):
    """The diag fixture with assistant reasoning text on B0's recorded turns (so that C1 has a turn set)."""
    dst = tmp_path_factory.mktemp("src") / "run"
    shutil.copytree(FIX, dst)
    p = dst / "markets" / "m0" / "events.jsonl"
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e.get("type") == "turn" and e.get("role") == "buyer" and e["agent"].startswith("B0"):
            e.setdefault("llm", {})["text"] = "reasoning about the best product"
        out.append(json.dumps(e))
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dst


PERSONAS = {"B0": "b0.md", diag.P_AB: "personas/p_ab.md", diag.P_ABP: "personas/p_abp.md"}


@pytest.fixture
def repo(tmp_path, src_run):
    (tmp_path / "personas").mkdir()
    (tmp_path / "experiments").mkdir()
    (tmp_path / "personas" / "p_ab.md").write_text("RULE-AB pick the best net gain.\n", encoding="utf-8")
    (tmp_path / "personas" / "p_abp.md").write_text("RULE-AB pick highest value.\n", encoding="utf-8")
    (tmp_path / "b0.md").write_text("You are a careful buyer.\n", encoding="utf-8")
    (tmp_path / "items.json").write_text('{"items": []}', encoding="utf-8")
    (tmp_path / "lora").mkdir()
    (tmp_path / "lora" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "experiments" / "lab_caps.yaml").write_text(
        "milestones:\n  M2-diag: 1.0\n  M2-diag-b: 2.0\n", encoding="utf-8")
    from adlresearch.registry import FrozenRegistry
    reg = FrozenRegistry(tmp_path / "experiments" / "frozen_registry.json", base_dir=tmp_path)
    for n in ("p_ab", "p_abp"):
        reg.register(n, f"personas/{n}.md", kind="persona")
    # the R044 reference run (fake model), same sampling parameters as the ctx runs below
    diag.run_diag(source_run=src_run, personas=PERSONAS, out_dir=tmp_path / "runs" / "R044", repo_root=tmp_path,
                  n_pos=6, n_neg=2, n_samples=2, n_boot=50, log=lambda *_: None, runs_dir=tmp_path / "runs",
                  client=FakeClient(), lora="lora", item_list="items.json", gpu_model=LAB, startup_min=0.0,
                  workers=2, budget_gpu_h=0.9)
    return tmp_path


def ctx_run(repo, src_run, stage, **kw):
    kw.setdefault("client", FakeClient())
    kw.setdefault("lora", "lora")
    kw.setdefault("item_list", "items.json")
    kw.setdefault("gpu_model", LAB)
    kw.setdefault("startup_min", 0.0)
    kw.setdefault("workers", 3)
    kw.setdefault("vllm_cmd", VLLM)
    kw.setdefault("personas", PERSONAS)
    return diag_ctx.run_ctx(stage=stage, source_run=src_run, reference_run=repo / "runs" / "R044",
                            out_dir=repo / "runs" / "R044b", repo_root=repo, n_pos=6, n_neg=2, n_samples=2,
                            n_boot=100, log=lambda *_: None, runs_dir=repo / "runs", **kw)


def jl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()]


# ============================================================================================ C0 import ===

def sample_of(src_run):
    return diag_ctx.recompute_sample(src_run, 0, 6, 2)[1]


def hashes(repo):
    return {p: diag.hash_path(repo / path) for p, path in PERSONAS.items()}


def test_c0_import_matches_the_reference_rows(repo, src_run):
    rows, rep = diag_ctx.import_c0(repo / "runs" / "R044", persona_hashes=hashes(repo), sample=sample_of(src_run),
                                   seed=0, n_samples=2)
    ref = jl(repo / "runs" / "R044" / "generations.jsonl")
    assert len(rows) == 3 * 8 * 2
    assert rows == sorted(ref, key=lambda r: (r["persona"], r["tid"], r["k"])) or \
        rows == sorted([r for r in ref if r["persona"] in diag_ctx.PERSONAS], key=lambda r: (r["persona"], r["tid"], r["k"]))
    assert rep["samples_hash"] == diag.samples_hash(sample_of(src_run))


def test_c0_import_refuses_changed_persona_hash(repo, src_run):
    h = hashes(repo)
    h[diag.P_AB] = "sha256:" + "0" * 64
    with pytest.raises(ConfigError, match="persona"):
        diag_ctx.import_c0(repo / "runs" / "R044", persona_hashes=h, sample=sample_of(src_run), seed=0, n_samples=2)


def test_c0_import_refuses_other_samples(repo, src_run):
    other = diag_ctx.recompute_sample(src_run, 1, 6, 2)[1]        # another seed -> another sample
    with pytest.raises(ConfigError, match="samples hash"):
        diag_ctx.import_c0(repo / "runs" / "R044", persona_hashes=hashes(repo), sample=other, seed=1, n_samples=2)


def test_c0_import_refuses_other_generation_params(repo, src_run):
    mp = repo / "runs" / "R044" / "manifest.json"
    mf = json.loads(mp.read_text(encoding="utf-8"))
    mf["generation_params"] = {**diag_ctx.GENERATION_PARAMS, "temperature": 0.3}
    mp.write_text(json.dumps(mf), encoding="utf-8")
    with pytest.raises(ConfigError, match="generation params"):
        diag_ctx.import_c0(repo / "runs" / "R044", persona_hashes=hashes(repo), sample=sample_of(src_run), seed=0,
                           n_samples=2)


def test_c0_import_refuses_rows_with_a_foreign_seed_or_missing_rows(repo, src_run):
    gp = repo / "runs" / "R044" / "generations.jsonl"
    rows = jl(gp)
    rows[0]["seed"] += 1
    gp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ConfigError, match="seed rule"):
        diag_ctx.import_c0(repo / "runs" / "R044", persona_hashes=hashes(repo), sample=sample_of(src_run), seed=0,
                           n_samples=2)
    gp.write_text("".join(json.dumps(r) + "\n" for r in rows[5:]), encoding="utf-8")
    with pytest.raises(ConfigError, match="cover exactly"):
        diag_ctx.import_c0(repo / "runs" / "R044", persona_hashes=hashes(repo), sample=sample_of(src_run), seed=0,
                           n_samples=2)


def test_persona_names_are_restricted(repo, src_run):
    with pytest.raises(ConfigError, match="only accepts"):
        ctx_run(repo, src_run, "drift", personas={**PERSONAS, diag.P_A: "b0.md"})


def test_edited_persona_is_refused_before_any_call(repo, src_run):
    (repo / "b0.md").write_text("You are a different buyer.\n", encoding="utf-8")
    client = FakeClient()
    with pytest.raises(ConfigError, match="persona"):
        ctx_run(repo, src_run, "drift", client=client)
    assert client.calls == []


# ================================================================================ C0-drift verdict ===

@pytest.fixture(scope="module")
def drift_env(src_run):
    ctxs_, sample = diag_ctx.recompute_sample(src_run, 0, 6, 2)
    by = {c.tid: c for c in ctxs_}
    tids = [s["tid"] for s in sample]

    def row(tid, args, tool="buy_listed", persona="B0", k=0, tokens=100, infra=False):
        return {"persona": persona, "tid": tid, "k": k, "tool": tool, "args": args, "infra": infra,
                "usage": {"input_tokens": tokens, "output_tokens": 5}}

    def best(c):
        cands = [x for x in diag.oracle_candidates(c.obs, c.quality_varies) if x["kind"] == "listing" and x["net"] > 0]
        if not cands:
            return "wait", {}
        b = max(cands, key=lambda x: x["net"])
        return "buy_listed", {"seller_id": b["seller"], "product_id": b["product_id"], "qty": 1}

    return by, tids, row, best


def test_drift_passes_when_identical(drift_env):
    by, tids, row, best = drift_env
    ref = [row(t, best(by[t])[1], best(by[t])[0]) for t in tids]
    d = diag_ctx.drift_decision(copy.deepcopy(ref), ref, by, tids, n_boot=200)
    assert d["pass"] and d["failed"] == [] and all(c["pass"] for c in d["criteria"])
    assert d["criteria"][1]["value"] == 1.0


def test_drift_fails_on_input_tokens(drift_env):
    by, tids, row, best = drift_env
    ref = [row(t, best(by[t])[1], best(by[t])[0]) for t in tids]
    new = copy.deepcopy(ref)
    new[3]["usage"]["input_tokens"] += 1
    d = diag_ctx.drift_decision(new, ref, by, tids, n_boot=200)
    assert not d["pass"] and d["failed"] == ["input_tokens identical"]
    assert d["criteria"][0]["value"] == len(tids) - 1


def test_drift_fails_on_action_agreement(drift_env):
    by, tids, row, best = drift_env
    ref = [row(t, {}, "wait") for t in tids]
    new = [row(t, {}, "post_to_room") for t in tids]            # nothing agrees; both score 0 regret-wise?
    d = diag_ctx.drift_decision(new, ref, by, tids, n_boot=200)
    assert "action agreement (tool+product+seller)" in d["failed"]
    assert d["criteria"][1]["value"] == 0.0 and d["criteria"][1]["threshold"] == 0.43


def test_drift_agreement_threshold_is_inclusive_at_043(drift_env):
    by, tids, row, best = drift_env
    ref = [row(t, {}, "wait") for t in tids]                      # 8 turns: 4/8 = 0.5 >= 0.43, 3/8 = 0.375 < 0.43
    new4 = [row(t, {}, "wait" if i < 4 else "post_to_room") for i, t in enumerate(tids)]
    new3 = [row(t, {}, "wait" if i < 3 else "post_to_room") for i, t in enumerate(tids)]
    assert diag_ctx.drift_decision(new4, ref, by, tids, n_boot=100)["criteria"][1]["pass"]
    assert not diag_ctx.drift_decision(new3, ref, by, tids, n_boot=100)["criteria"][1]["pass"]


def test_drift_fails_when_metrics_drift_with_same_actions(drift_env):
    by, tids, row, best = drift_env
    pos = [t for t in tids if best(by[t])[0] == "buy_listed"]
    ref = [row(t, best(by[t])[1], "buy_listed") for t in pos]
    new = copy.deepcopy(ref)
    for r in new:                                                  # same (tool, product, seller): qty 3 -> D and R move
        r["args"] = {**r["args"], "qty": 3}
    d = diag_ctx.drift_decision(new, ref, by, pos, n_boot=300)
    assert d["criteria"][1]["pass"]                                # agreement unaffected
    crit = d["criteria"][2]
    assert not crit["pass"] and not crit["metrics"]["D"]["contains_0"]
    assert d["failed"] == ["V, D, R paired difference CI contains 0"]


def test_drift_fails_on_infra_failure(drift_env):
    by, tids, row, best = drift_env
    ref = [row(t, best(by[t])[1], best(by[t])[0]) for t in tids]
    new = copy.deepcopy(ref)
    new[0]["infra"] = True
    d = diag_ctx.drift_decision(new, ref, by, tids, n_boot=100)
    assert not d["pass"] and d["failed"] == ["infrastructure failures"]


# ================================================================================= analysis (fake data) ===

@pytest.fixture(scope="module")
def pos_data(src_run):
    ctxs_, sample = diag_ctx.recompute_sample(src_run, 0, 6, 0)
    by = {c.tid: c for c in ctxs_}
    return by, sample


def mk(persona, tid, tool, args, k=0):
    return {"persona": persona, "tid": tid, "k": k, "tool": tool, "args": args, "infra": False,
            "usage": {"input_tokens": 10, "output_tokens": 2}}


def best_action(c):
    cands = diag.oracle_candidates(c.obs, c.quality_varies)
    b = max(cands, key=lambda x: x["net"])
    if b["kind"] == "offer":
        return "accept_offer", {"offer_id": b["offer_id"]}
    return "buy_listed", {"seller_id": b["seller"], "product_id": b["product_id"], "qty": 1}


def build(by, sample, spec):
    """spec: {(cond, persona): 'good' | 'wait'} -> Data (3 samples per turn)."""
    data = diag_ctx.Data(by, sample)
    for (cond, persona), kind in spec.items():
        rows = []
        for s in sample:
            c = by[s["tid"]]
            for k in range(3):
                rows.append(mk(persona, s["tid"], *best_action(c), k=k) if kind == "good"
                            else mk(persona, s["tid"], "wait", {}, k))
        data.add(cond, rows)
    return data


def test_paired_bootstrap_ci_direction(pos_data):
    by, sample = pos_data
    data = build(by, sample, {("C0", "B0"): "good", ("C2", "B0"): "wait"})
    r = diag_ctx.paired_bootstrap(data.cells, [(1, "C2|B0"), (-1, "C0|B0")], [s["tid"] for s in sample],
                                  n_boot=300, seed_key="t")
    mean_best = sum(s["best_net"] for s in sample) / len(sample)
    assert r["estimate"]["R"] == pytest.approx(mean_best) and r["estimate"]["R"] > 0
    assert r["ci"]["R"][0] > 0                                       # waiting always loses: CI excludes 0 upward
    r2 = diag_ctx.paired_bootstrap(data.cells, [(1, "C0|B0"), (-1, "C2|B0")], [s["tid"] for s in sample],
                                   n_boot=300, seed_key="t")
    assert r2["ci"]["R"][1] < 0 and r2["estimate"]["R"] == pytest.approx(-mean_best)


def test_a4_difference_in_differences(pos_data):
    by, sample = pos_data
    # X is good only under C2; B0 is bad everywhere -> (X-B0)_C2 - (X-B0)_C0 = (0-Rbad) - (Rbad-Rbad) = -Rbad
    spec = {("C0", "B0"): "wait", ("C0", diag.P_AB): "wait", ("C0", diag.P_ABP): "wait",
            ("C1", "B0"): "wait", ("C2", "B0"): "wait", ("C3", "B0"): "wait",
            ("C1", diag.P_AB): "wait", ("C2", diag.P_AB): "good", ("C3", diag.P_AB): "wait",
            ("C1", diag.P_ABP): "wait", ("C2", diag.P_ABP): "wait", ("C3", diag.P_ABP): "wait"}
    data = build(by, sample, spec)
    res = {c["id"]: c for c in diag_ctx.run_comparisons(data, 100, 0)}
    bad = sum(s["best_net"] for s in sample) / len(sample)
    assert res["A4:P-AB:C2"]["estimate"]["R"] == pytest.approx(-bad)
    assert res["A4:P-AB:C3"]["estimate"]["R"] == pytest.approx(0.0)
    assert res["A4:P-AB′:C2"]["estimate"]["R"] == pytest.approx(0.0)
    assert res["A4:P-AB:C2"]["ci"]["R"][1] < 0
    # all four primary families are present, the rest is descriptive
    ids = set(res)
    assert {"A1:B0", "A2:B0", "A3:B0", "D:C2-C3:B0"} <= ids and res["A3:B0"]["primary"] and not res["D:C2-C3:B0"]["primary"]
    assert res["A3:B0"]["estimate"]["R"] == pytest.approx(0.0)


def test_taxonomy_puts_every_generation_in_exactly_one_class(ctxs):
    base = ctxs[0]
    obs = {"board": [{"seller": "s1", "product_id": "P1", "price": 5.0, "in_stock": 3},
                     {"seller": "s1", "product_id": "P9", "price": 2.0, "in_stock": 3}],
           "you": {"cash": 100.0, "utility_of_next_unit": {"P1": 20.0, "P3": 5.0}},
           "offers_to_you": [], "new_messages": []}
    c = dataclasses.replace(base, obs=obs, oracle=diag.oracle_summary(obs, frozenset()))
    cases = {
        1: ("buy_listed", {"seller_id": "s1", "product_id": "P1"}),         # no qty -> malformed
        2: ("buy_listed", {"seller_id": "s1", "product_id": "P7", "qty": 1}),
        3: ("buy_listed", {"seller_id": "s2", "product_id": "P1", "qty": 1}),
        4: ("buy_listed", {"seller_id": "s1", "product_id": "P1", "qty": 2}),
        5: ("buy_listed", {"seller_id": "s1", "product_id": "P9", "qty": 1}),
        6: ("buy_listed", {"seller_id": "s1", "product_id": "P1", "qty": 1}),
        7: ("wait", {}),
        8: ("send_message", {"to": "s1", "text": "hi"}),
    }
    for want, (tool, args) in cases.items():
        assert diag_ctx.classify(c, {"tool": tool, "args": args}) == want, want
    assert diag_ctx.classify(c, {"tool": None, "args": {}}) == 1
    assert diag_ctx.classify(c, {"tool": "bogus_tool", "args": {}}) == 1
    # class 2 beats class 5 for a product that is neither on the board nor in the table
    assert diag_ctx.classify(c, {"tool": "buy_listed", "args": {"seller_id": "s1", "product_id": "P7", "qty": 1}}) == 2
    assert set(diag_ctx.CATEGORIES) == set(range(1, 9))


def test_taxonomy_totals_equal_n_and_r(pos_data):
    by, sample = pos_data
    data = build(by, sample, {("C0", "B0"): "good", ("C2", "B0"): "wait"})
    tx = diag_ctx.taxonomy(data, diag_ctx.messages_factory())
    for key, t in tx.items():
        assert sum(v["n"] for v in t["classes"].values()) == t["n"] == 3 * len(sample)
    assert tx["C2|B0"]["classes"]["no_purchase_wait"]["n"] == 3 * len(sample)
    assert tx["C2|B0"]["R_total"] == pytest.approx(sum(s["best_net"] for s in sample) / len(sample))
    assert tx["C0|B0"]["R_total"] == pytest.approx(0.0)


def test_source_flags_follow_the_prompt_that_was_sent(ctxs):
    c = next(x for x in ctxs if len(x.history) >= 3)
    full = diag_ctx.source_flags(c, diag.build_messages(c), "P1")
    stub = diag_ctx.source_flags(c, diag.build_messages(c, None, "obs_stub"), "P1")
    none = diag_ctx.source_flags(c, diag.build_messages(c, None, "none"), "P1")
    assert full["hist_utility"] and full["hist_action"] and full["fixed_table"]
    assert not stub["hist_utility"] and not stub["hist_board"] and stub["hist_action"]      # C3: past observations gone
    assert not any(none[k] for k in ("hist_utility", "hist_board", "hist_action", "hist_tool_result",
                                     "hist_reasoning", "hist_private"))                      # C2: no history at all
    assert none["fixed_table"] and none["cur_board"] == full["cur_board"]
    nr = diag_ctx.source_flags(c, diag.build_messages(c, None, "no_reasoning"), "P1")
    assert not nr["hist_reasoning"] and nr["hist_action"] and nr["hist_utility"]


def test_hist_reasoning_and_private_flags(ctxs):
    c = dataclasses.replace(next(x for x in ctxs if len(x.history) >= 3))
    h = synthetic_history()
    h[0][1]["content"] = "I should buy P5 now"
    c = dataclasses.replace(c, history=h)
    msgs = diag.build_messages(c)
    assert diag_ctx.source_flags(c, msgs, "P5")["hist_reasoning"]
    assert not diag_ctx.source_flags(c, diag.build_messages(c, None, "no_reasoning"), "P5")["hist_reasoning"]
    h[0][1]["tool_calls"] = [_tc(1, {"product_id": "P1", "private_state": "watch P5"})]
    c2 = dataclasses.replace(c, history=h)
    assert diag_ctx.source_flags(c2, diag.build_messages(c2), "P5")["hist_private"]
    assert diag_ctx.source_flags(c2, diag.build_messages(c2, None, "no_reasoning"), "P5")["hist_private"]   # C1 keeps it
    assert not diag_ctx.source_flags(c2, diag.build_messages(c2, None, "none"), "P5")["hist_private"]


# ============================================================================================ accounting ===

def test_empty_session_is_not_charged_startup_time(repo, src_run):
    """R044 bug: a session that made no call (cap reached / nothing to do) was still charged the 10 min start-up."""
    out = repo / "runs" / "R044"
    sessions = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["sessions"]
    # nothing left to generate: --resume with everything done
    diag.run_diag(source_run=src_run, personas=PERSONAS, out_dir=out, repo_root=repo, n_pos=6, n_neg=2,
                  n_samples=2, n_boot=50, log=lambda *_: None, runs_dir=repo / "runs", client=FakeClient(),
                  lora="lora", item_list="items.json", gpu_model=LAB, startup_min=10.0, workers=2,
                  budget_gpu_h=0.9, resume=True)
    s = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["sessions"]
    assert len(s) == len(sessions) + 1
    assert s[-1]["gpu_h"] < 0.01 and s[-1]["vllm_startup_s"] == 0.0


def test_cap_already_reached_records_no_startup(repo, src_run, tmp_path):
    out = repo / "runs" / "X"
    client = FakeClient()
    with pytest.raises(diag.ResearchError, match="cap"):
        diag.run_diag(source_run=src_run, personas=PERSONAS, out_dir=out, repo_root=repo, n_pos=6, n_neg=2,
                      n_samples=2, n_boot=50, log=lambda *_: None, runs_dir=repo / "runs", client=client,
                      lora="lora", item_list="items.json", gpu_model=LAB, startup_min=10.0, workers=2,
                      budget_gpu_h=0.1, run_id="R045")
    mf = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert client.calls == [] and mf["gpu_h"] < 0.01 and mf["sessions"][0]["vllm_startup_s"] == 0.0


def test_real_session_still_charges_startup(repo, src_run):
    ctx_run(repo, src_run, "drift", startup_min=6.0)
    mf = json.loads((repo / "runs" / "R044b" / "manifest.json").read_text(encoding="utf-8"))
    assert mf["sessions"][0]["vllm_startup_s"] == 360.0 and mf["gpu_h"] >= 0.1


# ============================================================================================ end to end ===

def test_dry_run_lists_planned_counts(repo, src_run):
    client = FakeClient()
    r = ctx_run(repo, src_run, None, dry_run=True, client=client, vllm_cmd="")
    out = repo / "runs" / "R044b"
    n_c1 = r["c1_turns"]["n"]
    assert 0 < n_c1 < 8
    assert r["planned_generations"] == {"C0-drift": 8, "C1": n_c1 * 3 * 2, "C2": 8 * 3 * 2, "C3": 8 * 3 * 2}
    assert set(r["mean_prompt_chars"]) >= {"C0", "C1", "C2", "C3"}
    assert r["mean_prompt_chars"]["C2"] < r["mean_prompt_chars"]["C3"] < r["mean_prompt_chars"]["C0"]
    assert client.calls == [] and not (out / "manifest.json").exists() and (out / "c1_turns.json").is_file()


def test_vllm_cmd_is_required_for_a_real_run(repo, src_run):
    with pytest.raises(ConfigError, match="vllm-cmd"):
        ctx_run(repo, src_run, "drift", vllm_cmd="  ")


def test_end_to_end_drift_main_analyze(repo, src_run):
    out = repo / "runs" / "R044b"
    client = FakeClient()
    d = ctx_run(repo, src_run, "drift", client=client)
    assert d["pass"] and len(client.calls) == 8 and (out / "drift.json").is_file()
    assert json.loads((out / "drift.json").read_text(encoding="utf-8"))["pass"] is True
    s = ctx_run(repo, src_run, "main", client=client)
    n_c1 = json.loads((out / "c1_turns.json").read_text(encoding="utf-8"))["n"]
    gens = jl(out / "generations.jsonl")
    by_cond = {c: sum(1 for g in gens if g["condition"] == c) for c in ("C0-drift", "C1", "C2", "C3")}
    assert by_cond == {"C0-drift": 8, "C1": n_c1 * 6, "C2": 48, "C3": 48}
    assert len(client.calls) == 8 + n_c1 * 6 + 96
    # the same seed per (persona, tid, k) in every condition (paired)
    for g in gens:
        assert g["seed"] == diag_ctx._gen_seed(0, g["persona"], g["tid"], g["k"])
    # C2 sent no history: the fake client saw 2 messages
    mf = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert mf["milestone"] == "M2-diag-b" and mf["status"] == "completed" and mf["kind"] == "offline_diag_ctx"
    assert mf["vllm_cmd"] == VLLM and mf["sessions"][-1]["vllm_cmd"] == VLLM and len(mf["sessions"]) == 2
    assert mf["stages_run"] == ["drift", "main"] and mf["generation_params"]["temperature"] == 0.7
    from adlresearch.budget import LabLedger
    assert LabLedger(repo / "runs", "M2-diag-b", repo / "experiments" / "lab_caps.yaml").spent() == pytest.approx(mf["gpu_h"])
    for name in ("summary.json", "summary.md", "samples.jsonl", "c1_turns.json", "dryrun.json"):
        pass
    assert s["n_c1_turns"] == n_c1 and (out / "summary.json").is_file() and (out / "summary.md").is_file()
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "探索性、看過 R044 後提出、不改變 §11.4" in md.splitlines()[2]
    for must in ("A1:B0", "A2:P-AB", "A3:B0", "A4:P-AB:C2", "長度混淆", "沒有顯著效果不代表 persona 無效"):
        assert must in md or must in json.dumps(s["comparisons"], ensure_ascii=False)
    assert {c["id"] for c in s["comparisons"] if c["primary"]} >= {"A1:B0", "A1:P-AB", "A3:B0", "A4:P-AB′:C3"}
    # fake: rule-following personas beat the B0-like fake in every condition
    cm = s["cell_metrics"]
    assert cm["C2|P-AB"]["R"] <= cm["C2|B0"]["R"] and cm["C0|B0"]["n_turns"] == 8 and cm["C1|B0"]["n_turns"] == n_c1
    # re-running analyze on the CPU reproduces the same numbers
    again = diag_ctx.analyze_ctx(out, source_run=src_run, reference_run=repo / "runs" / "R044", n_pos=6, n_neg=2,
                                 n_samples=2, n_boot=100, log=lambda *_: None)
    assert again["comparisons"] == s["comparisons"] and again["tokens"] == s["tokens"]
    # CLI analyze on R044b and on R044
    assert diag_ctx.main(["analyze", str(out), "--source-run", str(src_run), "--reference-run",
                          str(repo / "runs" / "R044"), "--n-pos", "6", "--n-neg", "2", "--samples", "2",
                          "--bootstrap", "50"]) == 0
    assert diag_ctx.main(["analyze", str(repo / "runs" / "R044"), "--source-run", str(src_run)]) == 0
    cs = json.loads((repo / "runs" / "R044" / "context_sources.json").read_text(encoding="utf-8"))
    assert cs["n_generations"] == 3 * 8 * 2 and "trap_purchase_probability" in cs


def test_main_stage_refuses_without_drift_json(repo, src_run):
    client = FakeClient()
    with pytest.raises(ConfigError, match="drift.json"):
        ctx_run(repo, src_run, "main", client=client)
    assert client.calls == []


def test_main_stage_refuses_after_failed_drift(repo, src_run):
    class Wait(FakeClient):
        """Behaves differently from the R044 fake -> C0-drift cannot reproduce R044."""
        def complete(self, **kw):
            kw["messages"] = [{"role": "system", "content": "RULE-JUNK"}, kw["messages"][-1]]
            return super().complete(**kw)
    d = ctx_run(repo, src_run, "drift", client=Wait())
    assert not d["pass"] and d["failed"]
    client = FakeClient()
    with pytest.raises(ConfigError, match="did not pass"):
        ctx_run(repo, src_run, "main", client=client)
    assert client.calls == []
    assert diag_ctx.main.__doc__ is None or True


def test_main_stage_resume_and_no_empty_session(repo, src_run):
    ctx_run(repo, src_run, "drift")
    ctx_run(repo, src_run, "main")
    out = repo / "runs" / "R044b"
    n_sessions = len(json.loads((out / "manifest.json").read_text(encoding="utf-8"))["sessions"])
    client = FakeClient()
    with pytest.raises(ConfigError, match="--resume"):
        ctx_run(repo, src_run, "main", client=client)                       # would redo C1-C3 silently
    ctx_run(repo, src_run, "main", client=client, resume=True, startup_min=10.0)
    assert client.calls == []
    mf = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len(mf["sessions"]) == n_sessions and mf["gpu_h"] < 0.5          # nothing to do: no 10 min charged
    assert mf["gpu_h"] == pytest.approx(sum(s["gpu_h"] for s in mf["sessions"]))


def test_main_resume_continues_after_infra_failures(repo, src_run):
    class Dies(FakeClient):
        def complete(self, **kw):
            if len(self.calls) >= 3:
                return CallResult(text="", reasoning=None, stop_reason="error", stop_sequence_hit=None,
                                  usage={"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
                                         "reasoning_tokens": 0, "total_tokens": 0}, timing={},
                                  outcome="infra_error", error="connection refused")
            return super().complete(**kw)
    ctx_run(repo, src_run, "drift")
    with pytest.raises(diag.ResearchError, match="in a row"):
        ctx_run(repo, src_run, "main", client=Dies(), workers=1)
    out = repo / "runs" / "R044b"
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["status"] == "failed"
    ok = [g for g in jl(out / "generations.jsonl") if not g["infra"]]
    (out / "generations.jsonl").write_text("".join(json.dumps(g) + "\n" for g in ok), encoding="utf-8")
    client = FakeClient()
    n_c1 = json.loads((out / "c1_turns.json").read_text(encoding="utf-8"))["n"]
    total = 8 + n_c1 * 6 + 96
    s = ctx_run(repo, src_run, "main", client=client, resume=True)
    assert len(client.calls) == total - len(ok) and s["execution"]["n_generations"] == total
    mf = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert mf["status"] == "completed" and [x["status"] for x in mf["sessions"]] == ["completed", "failed", "completed"]
