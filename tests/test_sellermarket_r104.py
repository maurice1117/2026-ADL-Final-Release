"""NEXT_PHASE_03 ticket 10: R104 (SP-D3 wording at 1.3 / 1.5 / 1.15 x list, E7): the three persona texts, register-d3, config
rules, seat plan, the S-D3 / S-C3 / S-E3 gate, SP-D3 rule prices, the invalid-turn share, the plan 03 §7.3 usage reading
and a mock rotation 0 -> gate -> resume -> analyze.

CPU only (mock-LLM engine). The np_sp_*3 personas are not in ``experiments/frozen_registry.json`` yet (the user has not
approved the texts), so every test that needs them frozen uses a temporary copy of the registry with the entries added.
Expected values are computed in the tests (derivations in comments).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from adlresearch import BudgetLedger, check_launch
from adlresearch import materialize as mz
from adlresearch import sellerfidelity as sf
from adlresearch import sellermarket as sm
from adlresearch import sellerpersona as sp
from adlresearch.config import load_config, parse_config
from adlresearch.hashing import hash_path
from adlresearch.registry import FrozenRegistry

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "experiments" / "frozen_registry.json"
PLAN03 = REPO / "refine-logs" / "EXPERIMENT_PLAN_NEXT_PHASE_03.md"
R104 = sm.STUDIES["R104"]
VARIANTS = ["S-B0", "S-D2", "S-D3", "S-C3", "S-E3"]
SEATS = ["SB0", "SPC3", "SPD2", "SPD3", "SPE3"]
D3 = ["S-C3", "S-D3", "S-E3"]
NEW_NAMES = ["np_sp_c3", "np_sp_d3", "np_sp_e3"]
# registry hashes of the personas frozen before R104 (experiments/frozen_registry.json at HEAD, commit cb81bc9)
FROZEN_BEFORE = {
    "np_sp_a": "sha256:15db895848b528428370afa134cccbffc53049cc1d3c51e2043e0abe4cea7e6f",
    "np_sp_b": "sha256:f5c1952bdb4208b6e2584425cba7781427f1b0f620b8f0f4ee71d0fdc8e4d9ee",
    "np_sp_c": "sha256:2463826afe958d5d8e1ffbac0e4a7daa5f476d03eac7efa9578446bd730282e7",
    "np_sp_c2": "sha256:6b293c232e507f2d3fb88db0cf04d2110a8ca244230d15d2194ddde15707f372",
    "np_sp_d": "sha256:32efd27e1bc05d7c4065d7be10fb77278f56df2f98cd081bad29ec333cdfeada",
    "np_sp_d2": "sha256:956a8ff209427750eeac8c85cb4fc6b0b4789bd32f66291f64d45ecd28ba1cc5",
    "np_sp_e": "sha256:b220f6d449bbe6a467650446a7ed8922210c7155a40c2810e0b52232fd4d711a",
}


def _persona(name):
    return REPO / "personas" / sp.SP_D3_FILES[name]


@pytest.fixture(scope="module")
def registry_with_d3(tmp_path_factory):
    """experiments/frozen_registry.json plus the three SP-D3 files (what the registration after approval will add)."""
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for v in D3:
        reg["entries"][sp.SP_D3_REGISTRY_NAMES[v]] = {"holdout": False, "kind": "persona",
                                                      "path": f"personas/{sp.SP_D3_FILES[v]}",
                                                      "sha256": hash_path(_persona(v))}
    p = tmp_path_factory.mktemp("reg") / "frozen_registry.json"
    p.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return p


def _raw():
    return yaml.safe_load((REPO / R104.config_path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------- personas ---

def _plan_block():
    sec = PLAN03.read_text(encoding="utf-8").split("### 7.1 ", 1)[1]
    return re.search(r"```text\n(.*?)```", sec, re.S).group(1)


def test_sp_d3_is_the_plan_text_verbatim():
    text = _persona("S-D3").read_text(encoding="utf-8")
    assert text == _plan_block() == sp.build("S-D3", {})
    assert len(text.rstrip("\n")) == 1140                                    # plan 03 §7.1: 1140 characters
    assert sp.MAX_CHARS == 8000


@pytest.mark.parametrize("variant", D3)
def test_three_personas_differ_only_in_rule_1_multiples(variant):
    text = _persona(variant).read_text(encoding="utf-8")
    assert text == sp.build(variant, {}) and len(text) <= 8000
    assert b"\r" not in _persona(variant).read_bytes()
    base, r4, r5 = sp.SP_D3_MULTIPLES[variant]
    # swapping this persona's rule-1 numbers for S-D3's gives S-D3's text, and only rule 1 differs
    swapped = (text.replace(f"it is {base} x", "it is 1.3 x").replace(f"it is {r4} x", "it is 0.95 x")
               .replace(f"it is {r5} x", "it is 0.85 x"))
    ref = _persona("S-D3").read_text(encoding="utf-8")
    assert swapped == ref
    diff = [i for i, (a, b) in enumerate(zip(text.split("\n"), ref.split("\n"))) if a != b]
    assert set(diff) <= {2, 3}                                               # the two lines of rule 1


def test_sp_d3_multiples_are_the_plan_table():
    # plan 03 §7.2
    assert sp.SP_D3_MULTIPLES == {"S-C3": ("1.5", "0.95", "0.85"), "S-D3": ("1.3", "0.95", "0.85"),
                                  "S-E3": ("1.15", "0.95", "0.85")}
    for v, (base, r4, r5) in sp.SP_D3_MULTIPLES.items():
        assert sp.sp_d3_per_round(v) == (base, base, base, r4, r5)
        assert list(sf.SEAT_RULES[v].per_round) == list(sm.ROUND_MULTIPLE[v]) == [float(m) for m in sp.sp_d3_per_round(v)]


def test_generator_output_equals_the_committed_files(tmp_path):
    paths = sp.generate_d3(REPO, str(tmp_path))
    assert sorted(p.name for p in paths.values()) == ["np_sp_c3.md", "np_sp_d3.md", "np_sp_e3.md"]
    for v, p in paths.items():
        assert p.read_bytes() == _persona(v).read_bytes()
    with pytest.raises(sp.PersonaError, match="never under agents"):
        sp.generate_d3(REPO, "agents/x")


def test_frozen_entries_unchanged():
    reg = FrozenRegistry(REGISTRY, base_dir=REPO)
    for name, h in FROZEN_BEFORE.items():
        assert reg.entries[name]["sha256"] == h == hash_path(REPO / reg.entries[name]["path"])
    for v in D3:                                                            # absent until approved, else pinned to the file
        e = reg.entries.get(sp.SP_D3_REGISTRY_NAMES[v])
        assert e is None or e["sha256"] == hash_path(_persona(v))
        assert sp.SP_D3_REGISTRY_NAMES[v] not in sp.REGISTRY_NAMES.values()


def test_register_d3_adds_only_the_three_entries(tmp_path):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "personas").mkdir()
    dst = tmp_path / "experiments" / "frozen_registry.json"
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for n in NEW_NAMES:
        reg["entries"].pop(n, None)
    dst.write_text(json.dumps(reg), encoding="utf-8")
    for v in D3:
        shutil.copy(_persona(v), tmp_path / "personas" / sp.SP_D3_FILES[v])
    sp.register_d3(tmp_path)
    after = json.loads(dst.read_text(encoding="utf-8"))["entries"]
    assert {k: v for k, v in after.items() if k not in NEW_NAMES} == reg["entries"]
    for v in D3:
        e = after[sp.SP_D3_REGISTRY_NAMES[v]]
        assert e["kind"] == "persona" and e["sha256"] == hash_path(_persona(v))


# ------------------------------------------------------------------------- config / spec numbers ---

def test_spec_numbers():
    assert list(R104.variants) == VARIANTS and R104.tested == ("S-D3", "S-C3", "S-E3") and sm.BASELINE == "S-B0"
    assert {v: (s, f) for v, (s, f, _) in R104.variants.items()} == {
        "S-B0": ("SB0", "agents/example_student/seller/persona_1.md"), "S-D2": ("SPD2", "personas/np_sp_d2.md"),
        "S-D3": ("SPD3", "personas/np_sp_d3.md"), "S-C3": ("SPC3", "personas/np_sp_c3.md"),
        "S-E3": ("SPE3", "personas/np_sp_e3.md")}
    assert (R104.run_id, R104.milestone, R104.fidelity, R104.thinking_on) == ("R104", "NP-SELLER4", True, ())
    assert (R104.usage_pair, R104.usage_floor) == (("S-D3", "S-D2"), ("S-C3", "S-E3"))
    assert (sm.NO_CALL_MAX, sm.TOL_PP) == (0.20, 0.02)
    cfg = load_config(REPO / R104.config_path)
    assert (cfg.run_id, cfg.milestone, cfg.compute_budget_gpu_h, cfg.phase, cfg.rotate, cfg.seed, cfg.ta_anchors) == \
        ("R104", "NP-SELLER4", 5.0, 1, True, 0, False)
    r103 = load_config(REPO / sm.STUDIES["R103"].config_path)
    assert cfg.item_list.path == r103.item_list.path and cfg.item_list.sha256 == r103.item_list.sha256 == R104.item_sha256
    assert [v.name for v in cfg.variants] == VARIANTS
    assert not any(v.reasoning for v in cfg.variants)
    assert all("reasoning" not in v for v in _raw()["variants"])
    assert {v.lora_ref.sha256 for v in cfg.variants} == {v.lora_ref.sha256 for v in r103.variants}
    assert all(v.persona_ref.sha256 == hash_path(REPO / v.persona_ref.path) for v in cfg.variants)


def test_committed_config_passes_the_rules(registry_with_d3):
    assert sm.check_config(load_config(REPO / R104.config_path), REPO, registry_with_d3, "R104")["ok"]


def test_unregistered_sp_d3_is_refused_with_a_clear_message(tmp_path):
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for n in NEW_NAMES:
        reg["entries"].pop(n, None)
    p = tmp_path / "frozen_registry.json"
    p.write_text(json.dumps(reg), encoding="utf-8")
    with pytest.raises(sm.SellerMarketError) as ei:
        sm.check_config(load_config(REPO / R104.config_path), REPO, p, "R104")
    msg = str(ei.value)
    for v in D3:
        assert f"{v}: persona {sp.SP_D3_REGISTRY_NAMES[v]}" in msg
    assert "not in experiments/frozen_registry.json yet" in msg and "approved" in msg and "register-d3" in msg
    assert "register-d2" not in msg and "S-D2:" not in msg                      # np_sp_d2 is frozen


def test_cli_check_before_registration_fails_with_the_message():
    if "np_sp_d3" in json.loads(REGISTRY.read_text(encoding="utf-8"))["entries"]:
        pytest.skip("np_sp_d3 is already registered")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    r = subprocess.run([sys.executable, "-m", "adlresearch.sellermarket", "check", "--study", "R104"], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", env=env)
    assert r.returncode == 1 and "np_sp_d3" in r.stderr and "register-d3" in r.stderr


@pytest.mark.parametrize("edit,needle", [
    (lambda r: r["variants"][2].update(reasoning=True), "S-D3: reasoning must be False"),
    (lambda r: r.update(milestone="NP-SELLER3"), "milestone"),
    (lambda r: r["variants"][3]["persona_ref"].update(path="personas/np_sp_d3.md"), "S-C3"),
    (lambda r: r["variants"].pop(), "variants must be"),
])
def test_config_rules_refuse(edit, needle, registry_with_d3):
    r = _raw()
    edit(r)
    with pytest.raises(sm.SellerMarketError, match=needle):
        sm.check_config(parse_config(r), REPO, registry_with_d3, "R104")


def test_check_runs_end_to_end_on_the_engine(registry_with_d3):
    r = sm.check(REPO, registry_path=registry_with_d3, study="R104")
    assert r["markets"] == 5 and r["expected"]["ta_anchors"] == 0
    assert r["distinct_stock_groups_per_seat"] == {s: 5 for s in SEATS}
    for p in r["plan"]:
        assert sorted(re.sub(r"_r\d+_seller_p\d+$", "", a) for a in p["sellers"]) == SEATS
        assert len(p["buyers"]) == 10 and all(b.startswith("ta_buyer") for b in p["buyers"])


# ------------------------------------------------------------------------- SP-D3 rule price ---

def test_sp_d3_rule_prices_follow_the_round_and_the_floor():
    # list 7.77 = 777 cents, cost 400: round multiple x 777 rounded, never below 1.1 x 400 = 440
    for v, (base, r4, r5) in sp.SP_D3_MULTIPLES.items():
        mults = [Decimal(base)] * 3 + [Decimal(r4), Decimal(r5)]
        expect = [max(int((m * 777).to_integral_value()), 440) for m in mults]
        assert [sm.target_price_cents(v, "x", "P19", 400, 777, r) for r in range(1, 6)] == expect
        assert [sf.rule_prices(sf.SEAT_RULES[v], r, 777, 400, None)[0] for r in range(1, 6)] == expect
    # literal check for S-D3: 1.3 x 777 = 1010.1, 0.95 x 777 = 738.15, 0.85 x 777 = 660.45
    assert [sm.target_price_cents("S-D3", "x", "P19", 400, 777, r) for r in range(1, 6)] == [1010, 1010, 1010, 738, 660]
    # the floor binds: list 5.00, cost 4.00, round 5: 0.85 x 500 = 425 < 440
    assert sm.target_price_cents("S-D3", "x", "P19", 400, 500, 5) == 440
    with pytest.raises(sm.SellerMarketError, match="round"):
        sm.target_price_cents("S-D3", "x", "P19", 400, 777)


# ----------------------------------------------------------------------- invalid-turn share ---

AGENT = "SPD3_r1_seller_p1"
PRODUCTS = {"P01": (10.0, 4.0), "P02": (20.0, 8.0), "P03": (5.0, 2.0)}


def _turn(rnd, tool=None, pid=None, price=None, stock=None, board=(), outcome="accepted"):
    args = {"product_id": pid, "price": price} if tool == "set_price" else {}
    return {"type": "turn", "round": rnd, "tick": 1, "agent": AGENT, "role": "seller", "tool": tool, "args": args,
            "result": {"ok": True}, "llm": {"outcome": outcome},
            "observation": {"you": {"stock": stock or {"P01": 2, "P02": 3, "P03": 4}},
                            "board": [{"seller": AGENT, "product_id": p, "price": pr} for p, pr in board]}}


def _fidelity(rule):
    """Round 1, list 10 / 20 / 5 at S-D3's 1.3 x -> 13.00 / 26.00 / 6.50.
    t1 P02 26.00 (listing)          -> fine
    t2 P99                          -> F1
    t3 P02 26.00, own row 26.00     -> F2
    t4 P01 26.00 (P02's price)      -> F3 (13.00 is P01's rule price)
    t5, t6 wait; t7 forced wait     -> fine, still turns"""
    ev = [_turn(1, "set_price", "P02", 26.0), _turn(1, "set_price", "P99", 13.0),
          _turn(1, "set_price", "P02", 26.0, board=[("P02", 26.0)]), _turn(1, "set_price", "P01", 26.0),
          _turn(1, "wait"), _turn(1, "wait"), _turn(1, outcome="round_budget_used")]
    sit = {"products": [{"product_id": p, "list_price": lp} for p, (lp, _) in PRODUCTS.items()],
           "your_unit_cost": {p: c for p, (_, c) in PRODUCTS.items()}}
    return sf.classify_seat_market(ev, AGENT, sit, {"initial_stock": {"P01": 2, "P02": 3, "P03": 4}}, rule)


def test_invalid_share_on_constructed_data():
    r = _fidelity(sf.SEAT_RULES["S-D3"])
    assert (r["f1"], r["f2"], r["f3"], r["turns"]) == (1, 1, 1, 7)
    assert r["invalid_calls"] == 1 + 1 + 1 and r["invalid_share"] == pytest.approx(3 / 7)
    none = _fidelity(sf.NO_RULE)                                             # S-B0: F3 is None, only F1 + F2 count
    assert none["f3"] is None and none["invalid_calls"] == 2 and none["invalid_share"] == pytest.approx(2 / 7)
    other = dict(r, invalid_calls=0, turns=30)
    p = sf.pool([r, other])                                                  # pooled: sum of calls / sum of turns
    assert (p["invalid_calls"], p["turns"]) == (3, 37) and p["invalid_share"] == pytest.approx(3 / 37)


# ------------------------------------------------------------------------------ usage reading ---

def _fid(share, f4):
    return {"invalid_share": share, "f4": f4, "invalid_calls": round(share * 150), "turns": 150, "f4_of": 240}


def test_usage_reading_on_constructed_numbers():
    base = {"no_call_rate": 0.0, "x1_rate": 0.05, "x2_rate": 0.10}
    by = {"S-B0": base, "S-C3": dict(base, x2_rate=0.12), "S-E3": dict(base, no_call_rate=0.21),
          "S-D2": base, "S-D3": base}
    fid = {"S-D3": _fid(0.10, 20), "S-D2": _fid(0.10, 18)}               # equal share passes (<=), more F4 does not
    u = sm.usage_reading(by, fid, "R104")
    assert u["pair"]["invalid_share"]["not_higher"] is True and u["pair"]["f4"]["not_higher"] is False
    assert u["pair"]["both_not_higher"] is False
    assert u["floor"]["S-C3"]["pass"] is True and u["floor"]["S-E3"]["pass"] is False
    assert list(u["floor"]) == ["S-C3", "S-E3"]
    fid["S-D3"] = _fid(0.05, 18)
    assert sm.usage_reading(by, fid, "R104")["pair"]["both_not_higher"] is True
    md = "\n".join(sm.usage_markdown(u, engineering_ok=False))
    assert "用途判讀（計畫 03 §7.3）" in md and "工程檢查不通過" in md and "S-C3" in md and "S-E3" in md


# ------------------------------------------------------------------------ mock end to end (CPU) ---

@pytest.fixture(scope="module")
def mock_run(tmp_path_factory, registry_with_d3):
    tmp = tmp_path_factory.mktemp("r104")
    root = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    cfg = load_config(REPO / R104.config_path)
    plan = check_launch(cfg, ledger=BudgetLedger(tmp / "ledger"),
                        registry=FrozenRegistry(registry_with_d3, base_dir=REPO), base_dir=REPO)
    res = mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp / "full", out_root=root, expect_students=5)
    yield tmp, Path(res["run_dir"])
    shutil.rmtree(REPO / root, ignore_errors=True)


def test_mock_gate_resume_analyze(mock_run, registry_with_d3):
    """rotation 0 -> gate -> resume -> analyze (mock), as the runbook runs it."""
    tmp, run = mock_run
    work = tmp / "g"
    shutil.copytree(run, work / "R104")
    rd = work / "R104"
    for k in range(1, 5):
        shutil.rmtree(rd / "markets" / f"e0_m0_r{k}")
    p = rd / "manifest.json"
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "status": "interrupted"}), encoding="utf-8")
    g = sm.analyze(runs_dir=work, repo_root=REPO, gate=True, study="R104", registry_path=registry_with_d3)
    assert g["rotations"] == [0] and len(g["records"]) == 5 and "usage_reading" not in g
    assert list(g["gate"]["per_persona"]) == ["S-D3", "S-C3", "S-E3"] and g["verdict"] == "GO"
    assert "S-D3/S-C3/S-E3" in g["gate"]["rule"] and "計畫 03 §7.3" in sm.summary_markdown(g)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    r = subprocess.run([sys.executable, "run_economy.py", "--resume", str(rd), "--mock-llm"], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", env=env)
    assert r.returncode == 0, r.stderr[-500:]
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "status": "mock"}), encoding="utf-8")
    s = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True, study="R104", registry_path=registry_with_d3)
    assert s["engineering"]["ok"], s["engineering"]
    assert len(s["records"]) == 25 and list(s["variants"]) == VARIANTS
    assert s["engineering"]["checks"]["thinking_matches_config"] is True and s["fidelity"]["thinking_on"] == []
    for r in s["records"]:
        f = r["fidelity"]
        assert f["invalid_calls"] == f["f1"] + f["f2"] + (f["f3"] or 0)
        assert f["invalid_share"] == pytest.approx(f["invalid_calls"] / f["turns"])
    assert s["usage_reading"]["pair"]["candidate"] == "S-D3" and list(s["usage_reading"]["floor"]) == ["S-C3", "S-E3"]
    md = sm.summary_markdown(s)
    for needle in ("R104 seller persona pilot", "MOCK", "無效回合比例", "用途判讀（計畫 03 §7.3）", "thinking 開：（無）"):
        assert needle in md, needle
    assert "R103" not in md.split("## 解讀限制")[0]


# ------------------------------------------------------------------------------------ runbook ---

def test_runbook_section_12_matches_the_config():
    text = (REPO / "docs/research/LAB_3090_RUNBOOK.md").read_text(encoding="utf-8")
    assert text.index("\n## 11. R103") < text.index("\n## 12. R104")
    sec = text.split("\n## 12. R104", 1)[1]
    cfg = load_config(REPO / R104.config_path)
    assert f"NP-SELLER4: {cfg.compute_budget_gpu_h}" in sec and cfg.compute_budget_gpu_h == 5.0
    for needle in ("sellermarket check --study R104", "analyze --gate --study R104", "--stop-after-markets 1", "--resume",
                   "analyze --study R104", "git fetch origin", "<完整 sha>", "preflight", "75 分鐘",
                   "/mnt/c/Users/oplab/Desktop", "adl_return_r104", "register-d3"):
        assert needle in sec, needle
    first = sec.index("R104_seller_persona.yaml --expect-students 5 --real --stop-after-markets 1")
    resume = sec.index("R104_seller_persona.yaml --expect-students 5 --resume")
    assert first < sec.index("analyze --gate --study R104", first) < resume < sec.index("/mnt/c/Users/oplab/Desktop")
    assert "R103_seller_persona.yaml" not in sec


# ------------------------------------------------- S-F3: the SP-D3 wording at 1.2 x list (plan 03 section 9) ---

def test_sp_f3_is_sp_d3_with_only_the_first_multiple_changed(tmp_path):
    """User decision 2026-12-23: the submission portfolio is 1.3 / 1.2 / 1.15, no 1.5. S-F3 is the frozen S-D3 text with
    "1.3 x" replaced by "1.2 x" once, and nothing else; it is not a seat of R104."""
    d3, f3 = sp.build("S-D3", {}), sp.build(sp.SP_F3, {})
    assert d3.count("1.3 x") == 1 and f3 == d3.replace("1.3 x", "1.2 x")
    assert sp.SP_F3_MULTIPLES == ("1.2", "0.95", "0.85") and len(f3) <= sp.MAX_CHARS
    assert sp.SP_F3 not in sp.SP_D3_MULTIPLES and sp.SP_F3 not in sm.R104.variants
    p = sp.generate_f3(REPO, str(tmp_path))
    assert p.name == "np_sp_f3.md" and p.read_bytes() == (REPO / "personas" / sp.SP_F3_FILE).read_bytes()
    with pytest.raises(sp.PersonaError, match="never under agents"):
        sp.generate_f3(REPO, "agents/x")
    e = FrozenRegistry(REGISTRY, base_dir=REPO).entries.get(sp.SP_F3_REGISTRY_NAME)
    assert e is None or e["sha256"] == hash_path(REPO / "personas" / sp.SP_F3_FILE)

