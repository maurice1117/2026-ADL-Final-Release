"""NEXT_PHASE_01 ticket 01 (R095 buyer calibration): configs, pair rules and the buyer surplus decomposition.

CPU only. Expected numbers are computed in the tests from the fixture's own inputs (derivations in comments),
never typed by hand.
"""
import json
import shutil
import uuid
from pathlib import Path

import pytest
import yaml

from adlresearch import BudgetLedger, check_launch
from adlresearch import buyerdecomp as bd
from adlresearch import l1market as lm
from adlresearch import materialize as mz
from adlresearch.config import load_config, parse_config
from adlresearch.hashing import hash_path
from adlresearch.registry import FrozenRegistry

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "experiments" / "frozen_registry.json"
E1 = "scenarios/public/items_example.json"
needs_adapter = pytest.mark.skipif(not (REPO / lm.R093_ADAPTER / "adapter_model.safetensors").is_file(),
                                   reason=f"{lm.R093_ADAPTER} (not in git) is not present")


@pytest.fixture
def out_root():
    r = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    yield r
    shutil.rmtree(REPO / r, ignore_errors=True)


def _raw(rid):
    return yaml.safe_load((REPO / f"experiments/{rid}_l1_market.yaml").read_text(encoding="utf-8"))


def _pair(edit_b=None):
    a, b = _raw("R095a"), _raw("R095b")
    if edit_b:
        edit_b(b)
    return {"R095a": parse_config(a), "R095b": parse_config(b)}


# ------------------------------------------------------------------------------ spec numbers ---

def test_registered_design():
    # plan §1: one seat-swapped pair on E1, milestone NP-CAL, 1.0 GPU-h per run (1.5 GPU-h total cap), no G-1 gate
    assert lm.STUDIES["R095"] == {"E1": ("R095a", "R095b")}
    assert lm.STUDY_MILESTONE == {"R095": "NP-CAL"} and lm.DECOMP_STUDIES == ("R095",)
    assert "R095" not in lm.G1_RUNS and "R095" not in lm.STUDY_BASE
    assert lm.study_adapter("R095") == (lm.R093_ADAPTER, lm.R093_ADAPTER_SHA256)
    assert lm.R095_NEXT_STEP_USD == 200.0                                  # plan §1.5
    for rid, cfg in _pair().items():
        assert cfg.milestone == "NP-CAL" and cfg.compute_budget_gpu_h == 1.0
        assert {v.name: v.replicas for v in cfg.variants} == {"L1": 3, "B0": 3}
        assert cfg.role == "buyer" and cfg.phase == 2 and cfg.rotate is False and cfg.seed == 0
        assert cfg.run_id == rid


def test_item_list_sha_is_the_real_sha_of_items_example():
    actual = hash_path(REPO / E1)                      # the repo's own content hash (CRLF-normalised for text)
    assert lm.E1_SHA256 == actual and lm.economy_spec("E1") == (None, E1, actual) and "E1" not in lm.ECONOMIES
    for cfg in _pair().values():
        assert cfg.item_list.path == E1 and cfg.item_list.sha256 == actual
    assert FrozenRegistry(REGISTRY, base_dir=REPO).find(E1) is None       # E1 is pinned by hash, not registered


def test_e1_plays_24_products():
    """The engine plays the items that carry a `kind` (items_example.json note); plan §2.3 says 24."""
    items = json.loads((REPO / E1).read_text(encoding="utf-8"))["items"]
    assert sum(1 for x in items if x.get("kind")) == 24


@pytest.mark.parametrize("a,b", [("R093a", "R095a"), ("R093b", "R095b")])
def test_r095_differs_from_r093_only_in_item_list_run_id_milestone(a, b):
    """Every field equal except item_list, run_id, milestone; the free-text fields differ only by the run-id swap
    R093 -> R095 (and the hypothesis, which is rewritten for the new question)."""
    ca, cb = (load_config(REPO / f"experiments/{r}_l1_market.yaml").model_dump(mode="json") for r in (a, b))
    differ = {k for k in ca if ca[k] != cb[k]}
    assert differ == {"run_id", "milestone", "hypothesis", "baseline", "variables", "success_criteria", "item_list"}
    assert ca["milestone"] == "L1" and cb["milestone"] == "NP-CAL"
    assert cb["item_list"] == {"path": E1, "sha256": lm.E1_SHA256}
    for k in ("baseline", "success_criteria"):
        assert ca[k].replace("R093", "R095") == cb[k]
    assert [x.replace("R093a", "R095a").replace("R093b", "R095b") for x in ca["variables"]] == cb["variables"]
    assert ca["variants"] == cb["variants"]                                # adapter path / sha, personas, seats


def test_r095_adapter_is_the_r093_adapter():
    for cfg in _pair().values():
        l1 = next(v for v in cfg.variants if v.name == "L1")
        assert (l1.lora_ref.path, l1.lora_ref.sha256) == (lm.R093_ADAPTER, lm.R093_ADAPTER_SHA256)


# ------------------------------------------------------------------------------- pair rules ---

def test_pair_rules_accept_the_committed_configs():
    r = lm.check_pair(_pair(), "E1")
    assert r["seats"] == {"R095a": {"L1": "SA", "B0": "SB"}, "R095b": {"L1": "SB", "B0": "SA"}}


@pytest.mark.parametrize("edit,needle", [
    (lambda b: b.update(milestone="L1"), "NP-CAL"),
    (lambda b: b.update(item_list={"path": "scenarios/generated/items_E6.json"}), "E1"),
    (lambda b: b.update(seed=1), "seed"),
    (lambda b: [v.update(seat_name={"SA": "SB", "SB": "SA"}[v["seat_name"]]) for v in b["variants"]], "not swapped"),
])
def test_pair_rules_refuse(edit, needle):
    with pytest.raises(lm.L1MarketError, match=needle):
        lm.check_pair(_pair(edit), "E1")


def test_r093_pair_still_wants_milestone_l1():
    a, b = (parse_config({**_raw(r), }) for r in ("R093a", "R093b"))
    assert lm.check_pair({"R093a": a, "R093b": b}, "E6")["ok"]
    raw = _raw("R093b")
    raw["milestone"] = "NP-CAL"
    with pytest.raises(lm.L1MarketError, match="milestone L1"):
        lm.check_pair({"R093a": a, "R093b": parse_config(raw)}, "E6")


# -------------------------------------------------------------------------- engine (mock, CPU) ---

@needs_adapter
def test_check_study_dry_run_and_mock_end_to_end(tmp_path, out_root):
    cfgs = lm.load_pair(REPO, lm.study_runs("R095"))
    plans = lm.dry_run_plans(cfgs, repo_root=REPO, registry_path=REGISTRY, out_root=out_root, economy="E1")
    assert plans["markets"] == ["e0_m0"] and len(plans["plan"][0]["buyers"]) == 10
    reg = FrozenRegistry(REGISTRY, base_dir=REPO)
    for rid, cfg in cfgs.items():
        plan = check_launch(cfg, ledger=BudgetLedger(tmp_path / "ledger"), registry=reg, base_dir=REPO)
        mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp_path / "runs", out_root=out_root, expect_students=6)
    s = lm.analyze(runs_dir=tmp_path / "runs", repo_root=REPO, allow_mock=True, study="R095")
    assert s["mock"] is True and s["engineering"]["ok"], s["engineering"]
    md = lm.summary_markdown(s)
    assert "MOCK" in md and "不可引用" in md and "買方損失拆解" in md
    # the mock LLM ignores the LoRA: swapping seats swaps the numbers, so L1 - B0 balances to 0
    assert s["diffs"]["final_surplus_mean"]["seat_balanced"] == pytest.approx(0.0)
    for rid in ("R095a", "R095b"):
        for g in ("L1", "B0", "TA"):
            d = s["runs"][rid]["decomp"]["groups"][g]
            assert d["resid"] == pytest.approx(0.0)                         # the accounting identity closes
    cal = s["calibration"]
    assert cal["l1_agent_markets"] == 6 and cal["threshold"] == 200.0


# --------------------------------------------------------------------- buyer decomposition ---

def _market(tmp_path):
    """One buyer, one seller, cents. Products: P1 value 500 cost 100; P2 value 600 cost 200; P3 value 400 cost 100
    (never listed); P4 value 300 cost 100 (listed at 200, never bought). low_utility 0.5.
    Buyer buys P1 at 300 (tick 2), P1 again at 350 (tick 3), P2 at 400 as a low grade unit (tick 3)."""
    prod = lambda pid, v, c: {"product_id": pid, "kind": "balanced", "utility": [v / 100], "cost": c / 100,
                              "quality_varies": False, "low_cost": None}
    products = [prod("P1", 500, 100), prod("P2", 600, 200), prod("P3", 400, 100), prod("P4", 300, 100)]
    budget, trades = 2000, [(1, 2, "P1", 300, "high"), (2, 3, "P1", 350, "high"), (3, 3, "P2", 400, "low")]
    spent = sum(p for _, _, _, p, _ in trades)
    gained = 500 + round(600 * 0.5)                       # the second P1 adds nothing; P2 counts at low utility
    fin = {"schema": {"low_utility": 0.5, "products": products},
           "sellers": [{"id": "S", "initial_stock": {"P1": 5, "P2": 5, "P4": 5}}],
           "buyers": [{"id": "B", "budget": budget, "cash": budget - spent, "gained_utility": gained,
                       "held": {"P1": ["high", "high"], "P2": ["low"], "P3": [], "P4": []}}],
           "trades": [{"id": f"t{i}", "tick": t, "seller": "S", "buyer": "B", "product": pid, "qty": 1, "price": pr,
                       "grade": g} for i, t, pid, pr, g in trades]}
    rows = [{"tick": 1, "agent": "S", "tool": "set_price", "args": {"product_id": pid, "price": f"${pr / 100:.2f}"},
             "result": {"ok": True}} for pid, pr in (("P1", 300), ("P2", 400), ("P4", 200))]
    rows += [{"tick": 3, "agent": "B", "tool": "wait", "args": {}, "result": {"ok": True}}]
    d = tmp_path / "e0_m0"
    d.mkdir()
    (d / "final.json").write_text(json.dumps(fin), encoding="utf-8")
    (d / "transcript.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return d


def test_decompose_market_known_answer_and_identity(tmp_path):
    m = bd.decompose_market(_market(tmp_path))
    # C* = (500-100)+(600-200)+(400-100)+(300-100) = 1300 cents
    c_star = (500 - 100) + (600 - 200) + (400 - 100) + (300 - 100)
    margin = (300 - 100) + (400 - 200)            # first unit of P1 and of P2 over cost
    waste = 350                                   # the second P1
    lowloss = 600 - round(600 * 0.5)              # P2 held only as low grade
    miss_avail = 300 - 100                        # P4: listed at 200 < value 300 but never bought
    miss_unavail = 400 - 100                      # P3: never on a board
    surplus = (500 + round(600 * 0.5)) + (2000 - (300 + 350 + 400)) - 2000
    b = m["buyers"][0]
    assert m["c_star"] == c_star / 100
    assert b["surplus"] == surplus / 100 and b["margin"] == margin / 100 and b["waste"] == waste / 100
    assert b["lowloss"] == lowloss / 100 and b["miss_avail"] == miss_avail / 100
    assert b["miss_unavail"] == miss_unavail / 100
    assert (b["units"], b["first_units"]) == (3, 2)
    # identity: C* - surplus = margin + waste + lowloss + miss_avail + miss_unavail (+ resid, which must be 0 here)
    assert c_star - surplus == margin + waste + lowloss + miss_avail + miss_unavail
    assert b["resid"] == 0.0


def test_decompose_refuses_r045b(tmp_path):
    d = tmp_path / "R045b" / "markets" / "e0_m0"
    d.mkdir(parents=True)
    with pytest.raises(bd.DecompError, match="R045b"):
        bd.decompose_market(d)


def test_decompose_run_groups_by_callback(tmp_path):
    run = tmp_path / "run"
    (run / "markets").mkdir(parents=True)
    shutil.copytree(_market(tmp_path), run / "markets" / "e0_m0")
    r = bd.decompose_run(run, lambda a: "L1" if a == "B" else None)
    assert r["c_star"] == [13.0] and r["groups"]["L1"]["agent_markets"] == 1
    assert r["groups"]["L1"]["waste"] == 3.5


def test_calibration_applies_the_registered_200_rule():
    def run(surplus):
        g = {"agent_markets": 3, "lowloss": 10.0, "first_units": 12.0}
        return {"groups": {"L1": {"final_surplus": surplus}}, "decomp": {"groups": {"L1": g}}}
    hi = lm.calibration({"a": run([210.0, 200.0, 190.0]), "b": run([200.0, 200.0, 200.0])})
    lo = lm.calibration({"a": run([210.0, 200.0, 190.0]), "b": run([199.0, 199.0, 199.0])})
    assert hi["l1_surplus_mean"] == pytest.approx((210 + 200 + 190 + 600) / 6) and "不動 buyer" in hi["next_step"]
    assert lo["l1_surplus_mean"] == pytest.approx((210 + 200 + 190 + 597) / 6) and "CPU 工作" in lo["next_step"]
    assert hi["lowloss_mean"] == 10.0 and hi["species_bought_mean"] == 12.0
