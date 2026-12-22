"""NEXT_PHASE_03 ticket 09: R103 (persona text x thinking, E7): SP-D2, the per-variant ``reasoning`` option, config rules, seat
plan, the S-D2 / S-D-T / S-D2-T gate, F1-F5 / T1 / T2 in the analysis, and R096 / R101 left unchanged.

CPU only (mock-LLM engine). SP-D2 is not in ``experiments/frozen_registry.json`` yet (the user has not seen the final text),
so every test that needs it frozen uses a temporary copy of the registry with the entry added.
Expected values are computed in the tests (derivations in comments).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest
import yaml

from adlresearch import BudgetLedger, check_launch
from adlresearch import materialize as mz
from adlresearch import sellerfidelity as sf
from adlresearch import sellermarket as sm
from adlresearch import sellerpersona as sp
from adlresearch.config import config_hash, load_config, parse_config
from adlresearch.hashing import hash_path
from adlresearch.registry import FrozenRegistry

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "experiments" / "frozen_registry.json"
PLAN03 = REPO / "refine-logs" / "EXPERIMENT_PLAN_NEXT_PHASE_03.md"
R103 = sm.STUDIES["R103"]
SEATS = ["SB0", "SPD", "SPD2", "SPD2T", "SPDT"]
VARIANTS = ["S-B0", "S-D", "S-D2", "S-D-T", "S-D2-T"]
THINKING_ON = {"S-D-T", "S-D2-T"}
# registry hashes of the personas frozen before R103 (from experiments/frozen_registry.json at HEAD, commit 8994c1a)
FROZEN_BEFORE = {
    "np_sp_a": "sha256:15db895848b528428370afa134cccbffc53049cc1d3c51e2043e0abe4cea7e6f",
    "np_sp_b": "sha256:f5c1952bdb4208b6e2584425cba7781427f1b0f620b8f0f4ee71d0fdc8e4d9ee",
    "np_sp_c": "sha256:2463826afe958d5d8e1ffbac0e4a7daa5f476d03eac7efa9578446bd730282e7",
    "np_sp_c2": "sha256:6b293c232e507f2d3fb88db0cf04d2110a8ca244230d15d2194ddde15707f372",
    "np_sp_d": "sha256:32efd27e1bc05d7c4065d7be10fb77278f56df2f98cd081bad29ec333cdfeada",
    "np_sp_e": "sha256:b220f6d449bbe6a467650446a7ed8922210c7155a40c2810e0b52232fd4d711a",
}
# config hashes of the configs written before the ``reasoning`` field, computed with HEAD's adlresearch/config.py
CONFIG_HASH_BEFORE = {
    "R096_seller_persona.yaml": "sha256:f80943e49f26a5b6288673d53c1727e53bfcebde08e070d423e0cbfc6accf738",
    "R101_seller_persona.yaml": "sha256:d64f924372fc47f0456d9d1c5dbeef7fe6517705730ee4592c4323fea05a5875",
    "R095a_l1_market.yaml": "sha256:d8c1ea333cd610977989561359bd29fd50e3b9754cc7f00483a6f984703cdc7a",
    "R095b_l1_market.yaml": "sha256:72544bfd07d549ae3461bc9b359986fb5b65075de6ca0d0ac6cf0053594f07ac",
}


@pytest.fixture(scope="module")
def registry_with_d2(tmp_path_factory):
    """experiments/frozen_registry.json plus np_sp_d2 (what the registration after the user's approval will add)."""
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    reg["entries"]["np_sp_d2"] = {"holdout": False, "kind": "persona", "path": "personas/np_sp_d2.md",
                                  "sha256": hash_path(REPO / "personas/np_sp_d2.md")}
    p = tmp_path_factory.mktemp("reg") / "frozen_registry.json"
    p.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return p


@pytest.fixture
def out_root():
    r = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    yield r
    shutil.rmtree(REPO / r, ignore_errors=True)


def _raw():
    return yaml.safe_load((REPO / R103.config_path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------- SP-D2 ---

def _plan_text_block():
    """The code block of plan 03 §1.2, verbatim."""
    sec = PLAN03.read_text(encoding="utf-8").split("### 1.2 ", 1)[1]
    return re.search(r"```text\n(.*?)```", sec, re.S).group(1)


def test_sp_d2_text_is_the_plan_text_with_computed_multiples():
    text = (REPO / "personas" / "np_sp_d2.md").read_text(encoding="utf-8")
    assert text == _plan_text_block()                                    # verbatim, line breaks and indentation included
    assert sp.build("SP-D2", {}) == text
    assert len(text) <= sp.MAX_CHARS == 8000                             # spec: <= 8,000 characters
    assert b"\r" not in (REPO / "personas" / "np_sp_d2.md").read_bytes()
    # 1.3 x 0.9^(r-1) rounded half up to two decimals, computed here with Decimal, and the numbers the plan writes
    mults = [(Decimal("1.3") * Decimal("0.9") ** (r - 1)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
             for r in range(1, 6)]
    assert [str(m.normalize()) for m in mults] == ["1.3", "1.17", "1.05", "0.95", "0.85"] == sp.sp_d2_multiples()
    for r, m in enumerate(sp.sp_d2_multiples(), 1):
        assert f"round {r} is {m} x" in text
    assert [float(m) for m in sp.sp_d2_multiples()] == list(sf.SP_D2_RULE.per_round) == list(sm.ROUND_MULTIPLE["S-D2"])


def test_sp_d2_generator_output_equals_the_committed_file(tmp_path):
    p = sp.generate_d2(REPO, str(tmp_path))
    assert p.name == "np_sp_d2.md" and p.read_text(encoding="utf-8") == (REPO / "personas/np_sp_d2.md").read_text(encoding="utf-8")
    with pytest.raises(sp.PersonaError, match="never under agents"):
        sp.generate_d2(REPO, "agents/x")


def test_frozen_personas_keep_their_hashes_and_sp_d2_is_not_added_by_generate():
    reg = FrozenRegistry(REGISTRY, base_dir=REPO)
    for name, h in FROZEN_BEFORE.items():
        e = reg.entries[name]
        assert e["sha256"] == h and e["kind"] == "persona" and hash_path(REPO / e["path"]) == h
    # SP-D2 is not part of the five-persona generator or its registration; registration is a separate, explicit command
    assert "SP-D2" not in sp.FILES and "np_sp_d2" not in sp.REGISTRY_NAMES.values()
    # until the user approves, it is either absent or, once registered, pinned to the file's hash
    e = reg.entries.get("np_sp_d2")
    assert e is None or e["sha256"] == hash_path(REPO / "personas/np_sp_d2.md")


def test_register_d2_adds_only_that_entry(tmp_path):
    """register-d2 on a copy of the repo's registry: the new entry appears, no existing entry changes."""
    dst = tmp_path / "experiments"
    dst.mkdir()
    shutil.copy(REGISTRY, dst / "frozen_registry.json")
    (tmp_path / "personas").mkdir()
    shutil.copy(REPO / "personas/np_sp_d2.md", tmp_path / "personas/np_sp_d2.md")
    before = json.loads((dst / "frozen_registry.json").read_text(encoding="utf-8"))["entries"]
    sp.register_d2(tmp_path)
    after = json.loads((dst / "frozen_registry.json").read_text(encoding="utf-8"))["entries"]
    assert {k: v for k, v in after.items() if k != "np_sp_d2"} == {k: v for k, v in before.items() if k != "np_sp_d2"}
    assert after["np_sp_d2"]["sha256"] == hash_path(REPO / "personas/np_sp_d2.md") and after["np_sp_d2"]["kind"] == "persona"


# ------------------------------------------------------------------- config: reasoning option ---

def test_reasoning_default_keeps_config_dump_and_hash():
    for name, h in CONFIG_HASH_BEFORE.items():
        cfg = load_config(REPO / "experiments" / name)
        assert config_hash(cfg) == h, name
        assert all(v.reasoning is False for v in cfg.variants)
        assert all("reasoning" not in v for v in cfg.model_dump(mode="json")["variants"])
    # writing the default explicitly changes nothing either
    raw = yaml.safe_load((REPO / "experiments/R101_seller_persona.yaml").read_text(encoding="utf-8"))
    for v in raw["variants"]:
        v["reasoning"] = False
    assert config_hash(parse_config(raw)) == CONFIG_HASH_BEFORE["R101_seller_persona.yaml"]


def test_reasoning_true_is_in_the_dump_and_changes_the_hash():
    raw = yaml.safe_load((REPO / "experiments/R101_seller_persona.yaml").read_text(encoding="utf-8"))
    raw["variants"][1]["reasoning"] = True
    cfg = parse_config(raw)
    assert [v.get("reasoning") for v in cfg.model_dump(mode="json")["variants"]] == [None, True, None, None, None]
    assert config_hash(cfg) != CONFIG_HASH_BEFORE["R101_seller_persona.yaml"]


@pytest.mark.parametrize("cfg_name,variants_on", [("R096_seller_persona.yaml", set()), ("R101_seller_persona.yaml", set()),
                                                  ("R103_seller_persona.yaml", THINKING_ON)])
def test_materialize_writes_agent_yaml_reasoning(cfg_name, variants_on, registry_with_d2, tmp_path, out_root):
    cfg = load_config(REPO / "experiments" / cfg_name)
    plan = check_launch(cfg, ledger=BudgetLedger(tmp_path / "ledger"), registry=FrozenRegistry(registry_with_d2, base_dir=REPO),
                        base_dir=REPO)
    res = mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp_path / "runs", out_root=out_root, expect_students=5)
    agents = json.loads((Path(res["run_dir"]) / "manifest.json").read_text(encoding="utf-8"))["agents"]
    assert len(agents) == 5
    for a in agents:
        got = (REPO / a["folder"] / "agent.yaml").read_text(encoding="utf-8")        # (Windows writes CRLF, as before)
        assert got == ("reasoning: true\n" if a["variant"] in variants_on else "reasoning: false\n"), a["variant"]


# --------------------------------------------------------------------------------- spec numbers ---

def test_spec_numbers():
    # ticket 09: seats S-B0, S-D, S-D2, S-D-T, S-D2-T; gate subjects S-D2, S-D-T, S-D2-T; baseline S-B0; thresholds unchanged
    assert list(R103.variants) == VARIANTS and R103.tested == ("S-D2", "S-D-T", "S-D2-T") and sm.BASELINE == "S-B0"
    assert sorted(s for s, _, _ in R103.variants.values()) == SEATS
    assert (R103.run_id, R103.milestone) == ("R103", "NP-SELLER3") and set(R103.thinking_on) == THINKING_ON
    assert (sm.NO_CALL_MAX, sm.TOL_PP, sm.INFRA_MAX, sm.TARGET_TOL) == (0.20, 0.02, 0.01, 0.02)
    cfg = load_config(REPO / R103.config_path)
    assert (cfg.compute_budget_gpu_h, cfg.phase, cfg.rotate, cfg.seed, cfg.ta_anchors, cfg.role) == \
        (7.0, 1, True, 0, False, "seller")
    assert cfg.item_list.path == "scenarios/generated/items_E7.json"
    assert cfg.item_list.sha256 == hash_path(REPO / "scenarios/generated/items_E7.json") == R103.item_sha256
    assert [v.name for v in cfg.variants] == VARIANTS and all(v.replicas == 1 for v in cfg.variants)
    assert {v.name for v in cfg.variants if v.reasoning} == THINKING_ON
    assert [v.persona_ref.path for v in cfg.variants] == [
        "agents/example_student/seller/persona_1.md", "personas/np_sp_d.md", "personas/np_sp_d2.md", "personas/np_sp_d.md",
        "personas/np_sp_d2.md"]
    assert all(v.persona_ref.sha256 == hash_path(REPO / v.persona_ref.path) for v in cfg.variants)
    assert sm.get_study(None) is sm.R096 and sm.R096.thinking_on == () and sm.R101.thinking_on == ()


def test_committed_config_passes_the_rules(registry_with_d2):
    assert sm.check_config(load_config(REPO / R103.config_path), REPO, registry_with_d2, "R103")["ok"]
    with pytest.raises(sm.SellerMarketError, match="run_id/milestone"):
        sm.check_config(load_config(REPO / R103.config_path), REPO, registry_with_d2)           # not an R096 file
    with pytest.raises(sm.SellerMarketError, match="run_id/milestone"):
        sm.check_config(load_config(REPO / "experiments/R101_seller_persona.yaml"), REPO, registry_with_d2, "R103")


def test_unregistered_sp_d2_is_refused_with_a_clear_message(tmp_path):
    """The repo's registry has no np_sp_d2 until the user approves the text; the check must say so, not 'hash mismatch'."""
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    reg["entries"].pop("np_sp_d2", None)
    p = tmp_path / "frozen_registry.json"
    p.write_text(json.dumps(reg), encoding="utf-8")
    with pytest.raises(sm.SellerMarketError) as ei:
        sm.check_config(load_config(REPO / R103.config_path), REPO, p, "R103")
    msg = str(ei.value)
    assert "S-D2: persona np_sp_d2" in msg and "S-D2-T: persona np_sp_d2" in msg and "not in experiments/frozen_registry.json yet" in msg
    assert "approved" in msg and "register-d2" in msg
    assert "S-D:" not in msg and "S-D-T:" not in msg                                            # np_sp_d is frozen


@pytest.mark.parametrize("edit,needle", [
    (lambda r: r["variants"][3].pop("reasoning"), "S-D-T: reasoning must be True"),
    (lambda r: r["variants"][4].pop("reasoning"), "S-D2-T: reasoning must be True"),
    (lambda r: r["variants"][2].update(reasoning=True), "S-D2: reasoning must be False"),
    (lambda r: r["variants"][0].update(reasoning=True), "S-B0: reasoning must be False"),
    (lambda r: r.pop("ta_anchors"), "ta_anchors must be false"),
    (lambda r: r.update(rotate=False), "rotate true"),
    (lambda r: r.update(milestone="NP-SELLER2"), "milestone"),
    (lambda r: r["variants"][2]["persona_ref"].update(path="personas/np_sp_d.md"), "S-D2"),
    (lambda r: r["variants"][3]["persona_ref"].update(path="personas/np_sp_d2.md"), "S-D-T"),
    (lambda r: r["variants"][0]["lora_ref"].update(sha256="sha256:" + "0" * 64), "S-B0"),
    (lambda r: r["variants"].pop(), "variants must be"),
    (lambda r: r.update(item_list={"path": "scenarios/generated/items_E6.json"}), "item list"),
    (lambda r: r.update(allow_holdout=True), "allow_holdout"),
])
def test_config_rules_refuse(edit, needle, registry_with_d2):
    r = _raw()
    edit(r)
    with pytest.raises(sm.SellerMarketError, match=needle):
        sm.check_config(parse_config(r), REPO, registry_with_d2, "R103")


# ---------------------------------------------------------------------- seat plan / engine check ---

def test_seat_plan_for_r103_expects_its_own_seats():
    seats = [f"{s}_r1_seller_p1" for s in SEATS]
    buyers = [f"ta_buyer_p{i % 3 + 1}" + ("" if i < 3 else f"_{i // 3 + 1}") for i in range(10)]
    plan = [{"market": f"e0_m0_r{k}", "sellers": list(seats), "buyers": list(buyers)} for k in range(5)]
    assert sm.seat_plan_problems(plan, "R103") == []
    assert any("seller seats" in x for x in sm.seat_plan_problems(plan, "R101"))
    plan[0] = dict(plan[0], sellers=plan[0]["sellers"][:4] + ["ta_seller_p1"])
    assert any("seller seats" in x for x in sm.seat_plan_problems(plan, "R103"))


def test_check_runs_end_to_end_on_the_engine(registry_with_d2):
    """`sellermarket check --study R103`: 5 markets, 5 seller seats + 10 public TA buyers each, no TA seller, every seat
    holds 5 different stock groups (with SP-D2 registered; the repo's registry does not have it yet)."""
    r = sm.check(REPO, registry_path=registry_with_d2, study="R103")
    assert r["markets"] == 5 and r["expected"]["ta_anchors"] == 0 and r["expected"]["markets_per_economy"] == 1
    assert r["distinct_stock_groups_per_seat"] == {s: 5 for s in SEATS}
    assert all(sorted(re.sub(r"_r\d+_seller_p\d+$", "", a) for a in p["sellers"]) == SEATS and len(p["buyers"]) == 10
               and all(b.startswith("ta_buyer") for b in p["buyers"]) for p in r["plan"])
    assert not any(a.startswith("ta_seller") for p in r["plan"] for a in p["sellers"])


def test_cli_check_for_r103_before_registration_fails_with_the_message():
    if "np_sp_d2" in json.loads(REGISTRY.read_text(encoding="utf-8"))["entries"]:
        pytest.skip("np_sp_d2 is already registered")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    r = subprocess.run([sys.executable, "-m", "adlresearch.sellermarket", "check", "--study", "R103"], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", env=env)
    assert r.returncode == 1 and "np_sp_d2" in r.stderr and "not in experiments/frozen_registry.json yet" in r.stderr


# ----------------------------------------------------------------------------------- gate rules ---

def test_gate_rules_for_the_three_tested_seats_on_constructed_numbers():
    base = {"no_call_rate": 0.0, "x1_rate": 0.05, "x2_rate": 0.10}
    ok = dict(base, x2_rate=0.12)                                                 # +2 points exactly -> passes (<=)
    bad = dict(base, no_call_rate=0.21)
    g = sm.gate_rule({"S-D2": bad, "S-D-T": bad, "S-D2-T": ok}, base)
    assert g["verdict"] == "GO" and g["passed"] == ["S-D2-T"] and list(g["per_persona"]) == list(R103.tested)
    assert sm.gate_rule({v: bad for v in R103.tested}, base)["verdict"] == "NO-GO"
    assert "S-D" not in R103.tested and "S-B0" not in R103.tested


# ----------------------------------------------------------------------------------- target price ---

def test_target_price_for_sp_d2_follows_the_round():
    # list price $7.77 = 777 cents, cost 400: round r multiple x 777 rounded, never below 1.1 x 400 = 440
    mults = [Decimal("1.3"), Decimal("1.17"), Decimal("1.05"), Decimal("0.95"), Decimal("0.85")]
    expect = [max(round(m * 777), 440) for m in mults]
    assert expect == [1010, 909, 816, 738, 660]
    for variant in ("S-D2", "S-D2-T"):
        assert [sm.target_price_cents(variant, "x", "P19", 400, 777, r) for r in range(1, 6)] == expect
    # the floor binds: list 5.00, cost 4.00, round 5: 0.85 x 500 = 425 < 440
    assert sm.target_price_cents("S-D2", "x", "P19", 400, 500, 5) == 440
    with pytest.raises(sm.SellerMarketError, match="round"):
        sm.target_price_cents("S-D2", "x", "P19", 400, 777)
    # S-D-T is S-D's rule: 1.3 x list, whatever the round
    assert sm.target_price_cents("S-D-T", "x", "P19", 400, 777, 3) == sm.target_price_cents("S-D", "x", "P19", 400, 777) == 1010


# ------------------------------------------------------------------------ mock end to end (CPU) ---

@pytest.fixture(scope="module")
def mock_runs(tmp_path_factory, registry_with_d2):
    tmp = tmp_path_factory.mktemp("r103")
    root = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    cfg = load_config(REPO / R103.config_path)
    plan = check_launch(cfg, ledger=BudgetLedger(tmp / "ledger"), registry=FrozenRegistry(registry_with_d2, base_dir=REPO),
                        base_dir=REPO)
    res = mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp / "full", out_root=root, expect_students=5)
    yield tmp, Path(res["run_dir"])
    shutil.rmtree(REPO / root, ignore_errors=True)


def _manifest(run_dir, **kw):
    p = run_dir / "manifest.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m.update(kw)
    p.write_text(json.dumps(m), encoding="utf-8")
    return m


def test_mock_full_analysis(mock_runs, registry_with_d2):
    tmp, run = mock_runs
    work = tmp / "a"
    shutil.copytree(run, work / "R103")
    (work / "R103" / "standings.json").unlink(missing_ok=True)
    s = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True, study="R103", registry_path=registry_with_d2)
    assert s["run_id"] == "R103" and s["mock"] is True and s["engineering"]["ok"], s["engineering"]
    assert s["rotations"] == [0, 1, 2, 3, 4] and len(s["records"]) == 25
    assert list(s["variants"]) == VARIANTS and "table_misuse" not in s
    assert all(m["decisions"] == 5 * 30 and m["markets"] == 5 for m in s["variants"].values())
    assert list(s["paired_vs_s_b0"]) == ["S-D", "S-D2", "S-D-T", "S-D2-T"]
    # F1-F5, T1, T2 per seat-market and pooled per variant
    assert all("fidelity" in r for r in s["records"]) and list(s["fidelity"]["per_variant"]) == VARIANTS
    assert all(m["markets"] == 5 and m["turns"] == 150 for m in s["fidelity"]["per_variant"].values())
    assert s["fidelity"]["thinking_on"] == ["S-D-T", "S-D2-T"]
    assert "thinking_matches_config" in s["engineering"]["checks"]
    md = sm.summary_markdown(s)
    for needle in ("R103 seller persona pilot", "MOCK", "grade 不適用", "F1 不存在或無庫存的編號", "T1 強制 wait", "逐席位市場",
                   "thinking_matches_config"):
        assert needle in md, needle
    assert "R096" not in md and "R101" not in md
    assert sm.analyze(runs_dir=work, repo_root=REPO, study="R103", registry_path=registry_with_d2)["verdict"] == "INVALID"


def test_mock_gate_resume_analyze(mock_runs, registry_with_d2):
    """rotation 0 -> gate -> resume -> analyze (mock), as the runbook runs it."""
    tmp, run = mock_runs
    work = tmp / "g"
    shutil.copytree(run, work / "R103")
    rd = work / "R103"
    for k in range(1, 5):
        shutil.rmtree(rd / "markets" / f"e0_m0_r{k}")
    _manifest(rd, status="interrupted")
    g = sm.analyze(runs_dir=work, repo_root=REPO, gate=True, study="R103", registry_path=registry_with_d2)
    assert g["mode"] == "gate" and g["rotations"] == [0] and g["mock"] is True and len(g["records"]) == 5
    assert list(g["gate"]["per_persona"]) == ["S-D2", "S-D-T", "S-D2-T"]
    assert g["verdict"] == g["gate"]["verdict"] == "GO" and g["gate"]["passed"] == ["S-D2", "S-D-T", "S-D2-T"]
    assert "S-D2/S-D-T/S-D2-T" in g["gate"]["rule"]
    half = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True, study="R103", registry_path=registry_with_d2)
    assert half["verdict"] == "INVALID" and half["engineering"]["checks"]["markets_present"] is False
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    r = subprocess.run([sys.executable, "run_economy.py", "--resume", str(rd), "--mock-llm"], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", env=env)
    assert r.returncode == 0, r.stderr[-500:]
    assert sorted(p.name for p in (rd / "markets").iterdir()) == [f"e0_m0_r{k}" for k in range(5)]
    _manifest(rd, status="mock")
    s = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True, study="R103", registry_path=registry_with_d2)
    assert s["engineering"]["ok"] and len(s["records"]) == 25


def test_gate_reads_a_paused_r103_run_from_its_engine_output(mock_runs, registry_with_d2):
    tmp, run = mock_runs
    work = tmp / "p"
    eng = work / "engine_out"
    shutil.copytree(run, eng)
    for k in range(1, 5):
        shutil.rmtree(eng / "markets" / f"e0_m0_r{k}")
    rd = work / "R103"
    rd.mkdir()
    shutil.copy(run / "manifest.json", rd / "manifest.json")
    _manifest(rd, status="interrupted", engine_out=str(eng))
    g = sm.analyze(runs_dir=work, repo_root=REPO, gate=True, study="R103", registry_path=registry_with_d2)
    assert g["rotations"] == [0] and len(g["records"]) == 5 and g["verdict"] == "GO"


def test_gate_is_invalid_when_a_persona_hash_does_not_match(mock_runs, registry_with_d2):
    tmp, run = mock_runs
    work = tmp / "h"
    shutil.copytree(run, work / "R103")
    rd = work / "R103"
    mf = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    for a in mf["agents"]:
        if a["variant"] == "S-D2-T":
            a["persona_hash"] = "sha256:" + "f" * 64
    _manifest(rd, agents=mf["agents"])
    g = sm.analyze(runs_dir=work, repo_root=REPO, gate=True, allow_mock=True, study="R103", registry_path=registry_with_d2)
    assert g["verdict"] == "INVALID" and g["engineering"]["checks"]["persona_hash_verified"] is False


def _real_like_run(mock_run_dir, tmp, thinks):
    """The mock run's markets with ``llm`` records added to every focal seller turn, as a real run on vLLM has them: a
    decision with ``outcome: accepted``, ``usage`` (``reasoning_tokens`` always 0) and ``reasoning`` text.
    ``thinks(variant)`` -> whether that seat's decisions carry reasoning text."""
    work = tmp / "real"
    shutil.copytree(mock_run_dir, work / "R103")
    rd = work / "R103"
    _manifest(rd, status="completed", mock_llm=False)
    for mdir in (rd / "markets").iterdir():
        seat_of = {a["agent"]: str(a["owner"]).split("_")[0] for a in
                   map(json.loads, (mdir / "agents.jsonl").read_text(encoding="utf-8").splitlines())}
        out = []
        for line in (mdir / "events.jsonl").read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e.get("type") == "turn" and e.get("role") == "seller" and not str(e["agent"]).startswith("ta_"):
                v = sm._variant_of_seat(seat_of[e["agent"]], "R103")
                e["llm"] = {"outcome": "accepted", "reasoning": "list x multiple" if thinks(v) else None,
                            "usage": {"input_tokens": 1, "output_tokens": 5, "reasoning_tokens": 0}}
            out.append(json.dumps(e))
        (mdir / "events.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")
    return tmp / "real"


def test_thinking_check_in_the_analysis(mock_runs, registry_with_d2):
    """Real-like run (llm records present, reasoning_tokens 0 everywhere as on vLLM): thinking-on seats with reasoning text
    and the others without pass (R103's rotation 0 was INVALID under the old token-based check); a thinking-on seat with no
    reasoning text (thinking not really on) is INVALID, and so is a thinking-off seat with reasoning text."""
    tmp, run = mock_runs
    good = _real_like_run(run, tmp, lambda v: v in THINKING_ON)
    s = sm.analyze(runs_dir=good, repo_root=REPO, study="R103", registry_path=registry_with_d2, gate=False)
    assert s["engineering"]["checks"]["thinking_matches_config"] is True and s["engineering"]["ok"], s["engineering"]
    for v, m in s["fidelity"]["per_variant"].items():
        assert m["decisions"] > 0 and m["reasoning_text"] == (m["decisions"] if v in THINKING_ON else 0), v
    shutil.rmtree(good)
    for name, fn, who in (("not on", lambda v: False, "thinking on but reasoning text in 0 of"),
                          ("not off", lambda v: True, "thinking off but reasoning text in")):
        bad = _real_like_run(run, tmp, fn)
        s = sm.analyze(runs_dir=bad, repo_root=REPO, study="R103", registry_path=registry_with_d2)
        assert s["engineering"]["checks"]["thinking_matches_config"] is False and s["verdict"] == "INVALID", name
        assert who in " ".join(s["engineering"]["thinking_problems"]), name
        assert who.split(" but")[0] in sm.summary_markdown(s)
        shutil.rmtree(bad)


def test_unknown_study_is_refused():
    with pytest.raises(sm.SellerMarketError, match="unknown study"):
        sm.get_study("R999")


# --------------------------------------------------------------- R096 / R101 stay the same ---

def test_r101_analysis_is_unchanged_without_fidelity(tmp_path):
    """R101 records carry no fidelity fields and its engineering checks have no thinking check."""
    cfg = load_config(REPO / sm.STUDIES["R101"].config_path)
    root = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    try:
        plan = check_launch(cfg, ledger=BudgetLedger(tmp_path / "ledger"), registry=FrozenRegistry(REGISTRY, base_dir=REPO),
                            base_dir=REPO)
        res = mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp_path / "full", out_root=root, expect_students=5)
        work = tmp_path / "w"
        shutil.copytree(Path(res["run_dir"]), work / "R101")
        s = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True, study="R101")
        assert "fidelity" not in s and "fidelity" not in s["records"][0]
        assert "thinking_matches_config" not in s["engineering"]["checks"] and "thinking_problems" not in s["engineering"]
        assert "執行失誤" not in sm.summary_markdown(s)
    finally:
        shutil.rmtree(REPO / root, ignore_errors=True)


# ------------------------------------------------------------------------------------ runbook ---

def test_runbook_section_11_matches_the_config():
    text = (REPO / "docs/research/LAB_3090_RUNBOOK.md").read_text(encoding="utf-8")
    assert "\n## 10. R101" in text and "\n## 11. R103" in text and text.index("\n## 10. R101") < text.index("\n## 11. R103")
    sec = text.split("\n## 11. R103", 1)[1].split("\n## 12. ", 1)[0]          # section 11 only (R104 is section 12)
    cfg = load_config(REPO / R103.config_path)
    assert f"NP-SELLER3: {cfg.compute_budget_gpu_h}" in sec and cfg.compute_budget_gpu_h == 7.0   # cap and declaration agree
    for needle in ("sellermarket check --study R103", "analyze --gate --study R103", "--stop-after-markets 1", "--resume",
                   "analyze --study R103", "/mnt/c/Users/oplab/Desktop", "adl_return_r103", "register-d2", "7.0"):
        assert needle in sec, needle
    first = sec.index("R103_seller_persona.yaml --expect-students 5 --real --stop-after-markets 1")
    resume = sec.index("R103_seller_persona.yaml --expect-students 5 --resume")
    assert first < sec.index("analyze --gate --study R103", first) < resume < sec.index("/mnt/c/Users/oplab/Desktop")
    assert "R103_seller_persona.yaml" in sec and "R101" not in sec.split("**4. ", 1)[1]
