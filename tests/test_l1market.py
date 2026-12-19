"""R085 (LoRA L1) market validation tooling: CPU only, mock-LLM engine, no GPU, no network.

Expected values: the registered numbers come from plan §7.5 / ticket 06; the D2 statistics are counted by hand
from the short synthetic sequences written next to each assert (no arithmetic beyond counting).
"""
import copy
import json
import shutil
import uuid
from pathlib import Path

import pytest

from adlresearch import BudgetLedger, check_launch
from adlresearch import itemgen as ig
from adlresearch import l1market as lm
from adlresearch import materialize as mz
from adlresearch.config import parse_config
from adlresearch.hashing import hash_path
from adlresearch.registry import FrozenRegistry

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "experiments" / "frozen_registry.json"
needs_adapter = pytest.mark.skipif(not (REPO / lm.L1_ADAPTER / "adapter_model.safetensors").is_file(),
                                   reason=f"{lm.L1_ADAPTER} (R083 adapter, not in git) is not present")


@pytest.fixture
def out_root():
    r = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    yield r
    shutil.rmtree(REPO / r, ignore_errors=True)


def _raw(rid):
    import yaml
    return yaml.safe_load((REPO / lm.RUNS[rid]).read_text(encoding="utf-8"))


def _pair(edit_b=None):
    a, b = _raw("R085a"), _raw("R085b")
    if edit_b:
        edit_b(b)
    return {"R085a": parse_config(a), "R085b": parse_config(b)}


# ----------------------------------------------------------------------------------- spec numbers --

def test_registered_numbers():
    # plan §7.5: 2 markets (R085a/b), L1 x 3, B0 x 3, TA x 3 anchors + 1 padding; floor no_call <= 20%
    assert sorted(lm.RUNS) == ["R085a", "R085b"]
    assert lm.REPLICAS == 3 and lm.STUDENTS == 6 and lm.MARKETS_PER_RUN == 1
    assert lm.NO_CALL_MAX == 0.20
    assert (lm.E4_NAME, lm.E4_SEED) == ("E4", 104)                       # plan §3.2
    for rid in lm.RUNS:
        cfg = _pair()[rid]
        assert cfg.compute_budget_gpu_h == 1.0                          # plan §8: R085 1.8 for both
        assert {v.name: v.replicas for v in cfg.variants} == {"L1": 3, "B0": 3}


def test_e4_is_itemgen_seed_104_and_registered_not_holdout(tmp_path):
    p = tmp_path / "items_E4.json"
    ig.write_item_list(p, lm.E4_SEED, REPO / ig.CATALOG, name_in_file=lm.E4_PATH)
    assert p.read_bytes() == (REPO / lm.E4_PATH).read_bytes()
    assert ig.validate_item_list(REPO / lm.E4_PATH, ig.load_catalog(REPO / ig.CATALOG))["ok"]
    assert hash_path(REPO / lm.E4_PATH) == lm.E4_SHA256
    name, entry = FrozenRegistry(REGISTRY, base_dir=REPO).find(lm.E4_PATH)
    assert name == "E4" and entry["holdout"] is False and entry["sha256"] == lm.E4_SHA256


# ------------------------------------------------------------------------------------- pair rules --

def test_pair_rules_accept_the_committed_configs():
    r = lm.check_pair(_pair())
    assert r["seats"] == {"R085a": {"L1": "SA", "B0": "SB"}, "R085b": {"L1": "SB", "B0": "SA"}}


@pytest.mark.parametrize("edit,needle", [
    (lambda b: [v.update(seat_name={"SA": "SB", "SB": "SA"}[v["seat_name"]]) for v in b["variants"]], "not swapped"),
    (lambda b: b.update(seed=1), "seed"),
    (lambda b: b["variants"][0]["lora_ref"].update(sha256=None), "L1 LoRA"),
    (lambda b: b.update(item_list={"path": "scenarios/public/items_example.json"}), "E4"),
    (lambda b: b["variants"][1].update(replicas=2), "replicas"),
])
def test_pair_rules_refuse(edit, needle):
    with pytest.raises(lm.L1MarketError, match=needle):
        lm.check_pair(_pair(edit))


# ----------------------------------------------------------------------------------- D2 / floor --

def _t(tool, err=None, decision=True):
    return {"decision": decision, "tool": tool, "result_ok": err is None and tool in lm.PURCHASE_TOOLS,
            "result_error": err}


def test_purchase_stats_counts_streaks_in_decision_order():
    rows = [_t("buy_listed", "no_stock"), _t("buy_listed", "no_stock"), _t("wait"),
            _t("buy_listed", "no_stock"), _t("accept_offer", "no_stock"), _t("buy_listed", "no_stock"),
            _t("buy_listed"), _t("buy_listed", "not_listed"),
            _t("buy_listed", "no_stock", decision=False)]          # forced/infra: not a decision
    s = lm.purchase_stats(rows)
    # purchase decisions: 7 (positions 1,2,4,5,6,7,8); no_stock: 5; ok: 1; longest run: 4,5,6 -> 3
    assert s == {"purchase_calls": 7, "no_stock": 5, "no_stock_rate": 5 / 7, "no_stock_streak_max": 3,
                 "purchase_success_rate": 1 / 7}
    assert lm.purchase_stats([_t("wait")])["no_stock_rate"] is None


def _runs_for_floor(l1):
    return {rid: {"groups": {"L1": {"decisions": n, "no_call_rate": r}}} for rid, (n, r) in l1.items()}


def test_floor_is_pooled_over_both_runs_and_inclusive():
    # 20/100 + 10/50 = 30/150 = 0.20 -> pass (<= 20%)
    assert lm.floor_check(_runs_for_floor({"R085a": (100, 0.20), "R085b": (50, 0.20)}))["pass"]
    # 30/100 + 2/50 = 32/150 = 0.2133 -> fail, though R085b alone is 0.04
    f = lm.floor_check(_runs_for_floor({"R085a": (100, 0.30), "R085b": (50, 0.04)}))
    assert not f["pass"] and f["l1_no_call_rate"] == pytest.approx(32 / 150)


def test_stale_copy_uses_only_the_history_window_the_engine_showed(tmp_path):
    m = tmp_path / "markets" / "e0_m0"
    m.mkdir(parents=True)
    (m / "agents.jsonl").write_text(json.dumps({"agent": "SA_r1_buyer_p1", "owner": "SA_r1", "role": "buyer"}) + "\n",
                                    encoding="utf-8")
    need = {"you": {"utility_of_next_unit": {"P02": 5}}}
    ev = [  # turn 1 mentions P01; turn 3 buys P01 (not needed) with window 1 -> sees only turn 2: not stale
        {"llm": {"text": "P01 looks good", "history_turns_shown": 0}, "tool": "wait", "args": {}},
        {"llm": {"text": "nothing", "history_turns_shown": 1}, "tool": "wait", "args": {}},
        {"llm": {"text": "", "history_turns_shown": 1}, "tool": "buy_listed", "args": {"product_id": "P01"}},
        # turn 4: window 3 -> sees turns 1-3: P01 mentioned and not needed -> stale
        {"llm": {"text": "", "history_turns_shown": 3}, "tool": "buy_listed", "args": {"product_id": "P01"}},
        # turn 5: P02 is needed -> never stale
        {"llm": {"text": "", "history_turns_shown": 6}, "tool": "buy_listed", "args": {"product_id": "P02"}},
        # turn 6: P011 is another product (word boundary) -> not stale
        {"llm": {"text": "", "history_turns_shown": 6}, "tool": "buy_listed", "args": {"product_id": "P011"}},
    ]
    with open(m / "events.jsonl", "w", encoding="utf-8") as f:
        for e in ev:
            f.write(json.dumps({"type": "turn", "role": "buyer", "agent": "SA_r1_buyer_p1", "observation": need,
                                "result": {"ok": True}, **e}) + "\n")
    x = lm.turn_extras(tmp_path, {"agents": [{"owner": "SA_r1", "agent_id": "SA_r1_buyer"}]})
    assert [x[("e0_m0", "SA_r1_buyer_p1", i)]["stale_copy"] for i in range(1, 7)] == [0, 0, 0, 1, 0, 0]


def test_variant_of_maps_engine_ids_through_the_manifest():
    mf = {"agents": [{"agent_id": "SA_r1_buyer", "variant": "L1"}, {"agent_id": "SB_r1_buyer", "variant": "B0"}]}
    assert lm.variant_of("SA_r1_buyer_p1", mf) == "L1"
    assert lm.variant_of("SB_r1_buyer_p1", mf) == "B0"
    assert lm.variant_of("ta_buyer_p1", mf) is None


# ---------------------------------------------------------------------- engine (mock-LLM, CPU) --

@needs_adapter
def test_dry_run_plans_identical_and_swapped(out_root):
    r = lm.dry_run_plans(_pair(), repo_root=REPO, registry_path=REGISTRY, out_root=out_root)
    assert r["markets"] == ["e0_m0"]
    buyers = r["plan"][0]["buyers"]
    assert len(buyers) == 10 and sum(b.startswith("ta_") for b in buyers) == 4
    assert r["focal"]["R085a"] == {f"SA_r{k}_buyer": "L1" for k in (1, 2, 3)} | {f"SB_r{k}_buyer": "B0" for k in (1, 2, 3)}
    assert r["focal"]["R085b"] == {f"SB_r{k}_buyer": "L1" for k in (1, 2, 3)} | {f"SA_r{k}_buyer": "B0" for k in (1, 2, 3)}


@needs_adapter
def test_mock_pair_analysis_seat_balanced(tmp_path, out_root):
    cfgs = _pair()
    reg = FrozenRegistry(REGISTRY, base_dir=REPO)
    for rid, cfg in cfgs.items():
        plan = check_launch(cfg, ledger=BudgetLedger(tmp_path / "ledger"), registry=reg, base_dir=REPO)
        mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp_path / "runs", out_root=out_root, expect_students=6)
    s = lm.analyze(runs_dir=tmp_path / "runs", repo_root=REPO, allow_mock=True)
    assert s["engineering"]["ok"], s["engineering"]
    assert s["floor"]["pass"] and s["verdict"].startswith("L1 可提交")
    # the mock LLM ignores the LoRA, so the groups only differ by seat: swapping seats swaps the numbers and
    # the seat-balanced L1 - B0 is exactly 0
    a, b = s["runs"]["R085a"]["groups"], s["runs"]["R085b"]["groups"]
    assert a["L1"]["final_surplus"] == b["B0"]["final_surplus"]
    assert s["diffs"]["final_surplus_mean"]["seat_balanced"] == pytest.approx(0.0)
    assert s["diffs"]["final_surplus_mean"]["per_run"]["R085a"] == pytest.approx(
        -s["diffs"]["final_surplus_mean"]["per_run"]["R085b"])
    md = lm.summary_markdown(s)
    assert "R085a" in md and "底線" in md


def test_analyze_refuses_missing_runs(tmp_path):
    with pytest.raises(lm.L1MarketError, match="no manifest"):
        lm.analyze(runs_dir=tmp_path, repo_root=REPO)


# ================================================================================ R087 (E5, E6) ===

def _raw87(rid):
    import yaml
    return yaml.safe_load((REPO / lm.study_runs("R087")[rid]).read_text(encoding="utf-8"))


def test_r087_registered_numbers():
    # L1_PRE_FREEZE_PRIORITIES §2: 2 new economies (itemgen seeds 105, 106) x seat swap = 4 runs, 1.0 GPU-h each
    assert lm.STUDIES["R087"] == {"E5": ("R087a", "R087b"), "E6": ("R087c", "R087d")}
    assert lm.STUDIES["R085"] == {"E4": ("R085a", "R085b")} and lm.RUNS == lm.study_runs("R085")
    assert {e: v[0] for e, v in lm.ECONOMIES.items()} == {"E4": 104, "E5": 105, "E6": 106}
    for rid in lm.study_runs("R087"):
        cfg = parse_config(_raw87(rid))
        assert cfg.compute_budget_gpu_h == 1.0
        assert {v.name: v.replicas for v in cfg.variants} == {"L1": 3, "B0": 3}


@pytest.mark.parametrize("eco", ["E5", "E6"])
def test_new_economies_are_itemgen_and_registered_not_holdout(tmp_path, eco):
    seed, path, sha = lm.ECONOMIES[eco]
    p = tmp_path / f"items_{eco}.json"
    ig.write_item_list(p, seed, REPO / ig.CATALOG, name_in_file=path)
    assert p.read_bytes() == (REPO / path).read_bytes()
    assert ig.validate_item_list(REPO / path, ig.load_catalog(REPO / ig.CATALOG))["ok"]
    assert hash_path(REPO / path) == sha
    name, entry = FrozenRegistry(REGISTRY, base_dir=REPO).find(path)
    assert name == eco and entry["holdout"] is False and entry["sha256"] == sha


def test_r087_pairs_accept_the_committed_configs():
    r = lm.check_study(REPO, "R087")
    assert r["seats"] == {"R087a": {"L1": "SA", "B0": "SB"}, "R087b": {"L1": "SB", "B0": "SA"},
                          "R087c": {"L1": "SA", "B0": "SB"}, "R087d": {"L1": "SB", "B0": "SA"}}
    assert sorted(r["config_hashes"]) == ["R087a", "R087b", "R087c", "R087d"]


def test_r087_pair_rules_refuse_the_wrong_economy_or_seating():
    a, b = _raw87("R087a"), _raw87("R087b")
    e6 = _raw87("R087c")["item_list"]
    with pytest.raises(lm.L1MarketError, match="E5"):                    # R087b on E6's item list
        lm.check_pair({"R087a": parse_config(a), "R087b": parse_config({**b, "item_list": e6})}, "E5")
    sw = lambda d: {**d, "variants": [{**v, "seat_name": {"SA": "SB", "SB": "SA"}[v["seat_name"]]}
                                      for v in d["variants"]]}
    with pytest.raises(lm.L1MarketError, match="SA"):                    # a/b seatings exchanged
        lm.check_pair({"R087a": parse_config(sw(a)), "R087b": parse_config(sw(b))}, "E5")
    with pytest.raises(lm.L1MarketError, match="no registered pair"):    # a and c are not a pair
        lm.check_pair({"R087a": parse_config(a), "R087c": parse_config(_raw87("R087c"))}, "E5")


def test_stockout_breakdown_classifies_each_no_stock(tmp_path):
    m = tmp_path / "markets" / "e0_m0"
    m.mkdir(parents=True)
    (m / "agents.jsonl").write_text("", encoding="utf-8")
    board = [{"seller": "s1", "product_id": "P1", "price": 5.0, "in_stock": 1},     # net 20 - 5 = 15 (best)
             {"seller": "s2", "product_id": "P2", "price": 2.0, "in_stock": 3},     # net 6 - 2 = 4
             {"seller": "s3", "product_id": "P3", "price": 1.0, "in_stock": 0}]
    obs = {"board": board, "you": {"cash": 100.0, "utility_of_next_unit": {"P1": 20.0, "P2": 6.0, "P3": 9.0}}}
    buy = lambda agent, s, p, ok, tick=1: {"type": "turn", "role": "buyer", "agent": agent, "round": 1, "tick": tick,
                                           "tool": "buy_listed", "args": {"seller_id": s, "product_id": p, "qty": 1},
                                           "observation": obs,
                                           "result": {"ok": True} if ok else {"ok": False, "error": "no_stock"}}
    ev = [buy("ta_buyer_p1", "s1", "P1", True),            # TA takes the only P1
          buy("SA_r1_buyer_p1", "s1", "P1", False),        # L1: race, taken by TA, its best -> race/ta/best
          buy("SA_r1_buyer_p1", "s9", "P9", False),        # L1: not on the board -> absent
          buy("SA_r1_buyer_p1", "s3", "P3", False),        # L1: board showed 0 -> showed_zero
          buy("SA_r1_buyer_p1", "s1", "P1", False, 2),     # L1, next tick: same listing again -> repeat;
          # nobody bought it in tick 2 -> not a race (board still says 1: counted in no class but no_stock)
          buy("SB_r1_buyer_p1", "s2", "P2", True)]         # B0 ok
    (m / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev), encoding="utf-8")
    mf = {"agents": [{"agent_id": "SA_r1_buyer", "variant": "L1"}, {"agent_id": "SB_r1_buyer", "variant": "B0"}]}
    s = lm.stockout_breakdown(tmp_path, mf)
    assert s["L1"] == {"buy_listed": 4, "ok": 0, "no_stock": 4, "race": 1, "race_taken_by_ta": 1,
                       "race_target_best": 1, "absent": 1, "showed_zero": 1, "repeat": 1}
    assert s["TA"]["ok"] == 1 and s["B0"]["ok"] == 1


def test_pair_diffs_per_economy_and_overall():
    # per run L1 - B0: a 10, b -4 (E5 -> 3); c 6, d 2 (E6 -> 4); all 4 runs -> (10 - 4 + 6 + 2) / 4 = 3.5
    g = lambda l1, b0: {"groups": {"L1": {"final_surplus_mean": l1}, "B0": {"final_surplus_mean": b0}}}
    runs = {"R087a": g(20, 10), "R087b": g(6, 10), "R087c": g(7, 1), "R087d": g(5, 3)}
    d = lm.pair_diffs(runs, lm.STUDIES["R087"])["final_surplus_mean"]
    assert d["per_run"] == {"R087a": 10, "R087b": -4, "R087c": 6, "R087d": 2}
    assert d["per_economy"] == {"E5": 3.0, "E6": 4.0} and d["seat_balanced"] == 3.5


@needs_adapter
def test_r087_dry_run_plans_identical_and_swapped(out_root):
    for eco, (ra, rb) in lm.STUDIES["R087"].items():
        cfgs = lm.load_pair(REPO, {r: lm.study_runs("R087")[r] for r in (ra, rb)})
        r = lm.dry_run_plans(cfgs, repo_root=REPO, registry_path=REGISTRY, out_root=out_root, economy=eco)
        assert r["markets"] == ["e0_m0"] and len(r["plan"][0]["buyers"]) == 10
        assert r["focal"][ra] == {f"SA_r{k}_buyer": "L1" for k in (1, 2, 3)} | {f"SB_r{k}_buyer": "B0" for k in (1, 2, 3)}
        assert r["focal"][rb] == {f"SB_r{k}_buyer": "L1" for k in (1, 2, 3)} | {f"SA_r{k}_buyer": "B0" for k in (1, 2, 3)}


@needs_adapter
def test_r087_mock_analysis_seat_balanced_per_economy(tmp_path, out_root):
    reg = FrozenRegistry(REGISTRY, base_dir=REPO)
    for rid, path in lm.study_runs("R087").items():
        cfg = parse_config(_raw87(rid))
        plan = check_launch(cfg, ledger=BudgetLedger(tmp_path / "ledger"), registry=reg, base_dir=REPO)
        mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp_path / "runs", out_root=out_root, expect_students=6)
    s = lm.analyze(runs_dir=tmp_path / "runs", repo_root=REPO, allow_mock=True, study="R087")
    assert s["engineering"]["ok"], s["engineering"]
    assert s["floor"]["pass"] and sorted(s["runs"]) == ["R087a", "R087b", "R087c", "R087d"]
    d = s["diffs"]["final_surplus_mean"]
    # mock LLM ignores the LoRA: each economy's seat-balanced difference is exactly 0
    assert d["per_economy"]["E5"] == pytest.approx(0.0) and d["per_economy"]["E6"] == pytest.approx(0.0)
    md = lm.summary_markdown(s)
    assert "R087 L1 市場驗證（E5、E6" in md and "no_stock 分類" in md and "E6 席位平衡" in md


# ------------------------------------------------------------------------------- R088 G-2 (plan §7.7) ---

FAKE_SHA = "sha256:" + "a" * 64


def _r088_root(tmp_path):
    (tmp_path / "experiments").mkdir()
    for base in lm.R088_BASE.values():
        shutil.copy(REPO / f"experiments/{base}_l1_market.yaml", tmp_path / f"experiments/{base}_l1_market.yaml")
    return tmp_path


def test_r088_registered_design():
    """plan §7.7: 3 economies x seat swap = 6 runs, each the same config as one R083 run, same economy and seat
    order (the R088 run with L1 on SA is based on the R083 run with L1 on SA)."""
    assert lm.STUDIES["R088"] == {"E4": ("R088a", "R088b"), "E5": ("R088c", "R088d"), "E6": ("R088e", "R088f")}
    assert len(lm.study_runs("R088")) == 6 and lm.G1_RUN == "R089"
    for st in ("R088",):
        for eco, (ra, rb) in lm.STUDIES[st].items():
            ba, bb = lm.R088_BASE[ra], lm.R088_BASE[rb]
            bst = "R085" if ba.startswith("R085") else "R087"
            assert lm.STUDIES[bst][eco] == (ba, bb)
    assert lm.R088_ADAPTER == "runs/sft/R088_buyer_full/adapter"
    # pinned 2026-12-17 from the returned adapter: hash_path(runs/sft/R088_buyer_full/adapter); its
    # adapter_model.safetensors = 1ccd7266..ed0e = runs/R088/manifest.json artifact_hashes.adapter
    assert lm.R088_ADAPTER_SHA256 == "sha256:60d70743aa6c72839da0a5eee3ee95ff9c4fb73e2bdd4fe52826fbbfabdf2e0e"


def test_make_r088_configs_change_only_the_l1_adapter(tmp_path, monkeypatch):
    root = _r088_root(tmp_path)
    with pytest.raises(lm.L1MarketError):
        lm.make_r088_configs(root, "sha256:short")
    paths = lm.make_r088_configs(root, FAKE_SHA)
    assert sorted(paths) == sorted(lm.R088_BASE)
    monkeypatch.setattr(lm, "R088_ADAPTER_SHA256", None)
    with pytest.raises(lm.L1MarketError, match="not registered"):          # hash constant not set
        lm.check_study(root, "R088")
    monkeypatch.setattr(lm, "R088_ADAPTER_SHA256", FAKE_SHA)
    out = lm.check_study(root, "R088")
    assert out["seats"]["R088a"] == {"L1": "SA", "B0": "SB"} and out["seats"]["R088f"] == {"L1": "SB", "B0": "SA"}
    for rid, base in lm.R088_BASE.items():
        c88 = lm.load_pair(root, {rid: f"experiments/{rid}_l1_market.yaml"})[rid].model_dump(mode="json")
        c83 = lm.load_pair(REPO, {base: f"experiments/{base}_l1_market.yaml"})[base].model_dump(mode="json")
        assert c88["run_id"] == rid
        txt = (root / f"experiments/{rid}_l1_market.yaml").read_text(encoding="utf-8").split("run_id:", 1)[1]
        body = "\n".join(x.split("#")[0] for x in txt.splitlines())            # YAML values, comments dropped
        assert not any(b in body for b in lm.R088_BASE.values()) and "R083" not in body   # no base ids left
        l1 = next(v for v in c88["variants"] if v["name"] == "L1")
        assert l1["lora_ref"] == {"path": lm.R088_ADAPTER, "sha256": FAKE_SHA}
        for c in (c88, c83):
            for k in ("run_id", "hypothesis", "variables", "baseline", "success_criteria"):
                c.pop(k)
            next(v for v in c["variants"] if v["name"] == "L1").pop("lora_ref")
        assert c88 == c83                                                   # nothing else differs


def test_require_g1_go(tmp_path):
    with pytest.raises(lm.L1MarketError, match="missing"):
        lm.require_g1_go(tmp_path)
    (tmp_path / "R089").mkdir()
    for v in ("NO-GO", "INVALID"):
        (tmp_path / "R089" / "summary.json").write_text(json.dumps({"gate": {"verdict": v}}), encoding="utf-8")
        with pytest.raises(lm.L1MarketError, match="not GO"):
            lm.require_g1_go(tmp_path)
    (tmp_path / "R089" / "summary.json").write_text(json.dumps({"gate": {"verdict": "GO"}}), encoding="utf-8")
    assert lm.require_g1_go(tmp_path) == {"g1": "GO"}


def _vs_run(l1, b0, race):
    return {"groups": {"L1": {"no_stock_rate": l1[0], "purchase_success_rate": l1[1], "final_surplus_mean": l1[2],
                              "grade_mean": 1.0, "no_call_rate": 0.0},
                       "B0": {"final_surplus_mean": b0}}, "stockout": {"L1": {"race": race}}}


def test_vs_r083_pairs_each_run_with_its_base(tmp_path):
    """R088a vs R085a: no_stock 0.30 - 0.40 = -0.10; E4 seat-balanced L1 - B0 surplus:
    R088 ((150-100) + (160-120)) / 2 = 45; R083 ((120-100) + (130-110)) / 2 = 20."""
    for st, runs in (("R085", {"R085a": _vs_run((0.40, 0.60, 120.0), 100.0, 30),
                               "R085b": _vs_run((0.45, 0.55, 130.0), 110.0, 31)}),
                     ("R087", {r: _vs_run((0.3, 0.7, 100.0), 90.0, 20) for r in ("R087a", "R087b", "R087c", "R087d")})):
        (tmp_path / f"{st}_analysis").mkdir()
        (tmp_path / f"{st}_analysis" / "summary.json").write_text(json.dumps({"runs": runs}), encoding="utf-8")
    data = {"R088a": _vs_run((0.30, 0.70, 150.0), 100.0, 12), "R088b": _vs_run((0.35, 0.65, 160.0), 120.0, 14)}
    v = lm.vs_r083(data, tmp_path, {"E4": ("R088a", "R088b")})
    assert v["per_run"]["R088a"]["base"] == "R085a"
    assert v["per_run"]["R088a"]["no_stock_rate"]["diff"] == pytest.approx(-0.10)
    assert v["per_run"]["R088b"]["races"] == {"R088": 14, "R083": 31}
    assert v["per_economy_surplus_gap"]["E4"] == {"R088_minus_B0": pytest.approx(45.0),
                                                  "R083_minus_B0": pytest.approx(20.0)}


# ---------------------------------------------------------------------------- R093 small market (plan §7.8) ---

def test_r093_registered_design():
    """plan §7.8: one seat-swapped pair on E6 (R088 wasted most at the endgame there), each run compared with the
    R088 run of the same config; gated by R094."""
    assert lm.STUDIES["R093"] == {"E6": ("R093a", "R093b")}
    assert lm.R093_BASE == {"R093a": "R088e", "R093b": "R088f"} and lm.STUDIES["R088"]["E6"] == ("R088e", "R088f")
    assert lm.G1_RUNS == {"R088": "R089", "R093": "R094"} and lm.ENDGAME_STUDIES == ("R093",)
    assert lm.R093_ADAPTER == "runs/sft/R093_buyer_full/adapter"
    assert lm.study_adapter("R093") == (lm.R093_ADAPTER, lm.R093_ADAPTER_SHA256)


def test_make_r093_configs_change_only_the_l1_adapter(tmp_path, monkeypatch):
    (tmp_path / "experiments").mkdir()
    for base in lm.R093_BASE.values():
        shutil.copy(REPO / f"experiments/{base}_l1_market.yaml", tmp_path / f"experiments/{base}_l1_market.yaml")
    paths = lm.make_r093_configs(tmp_path, FAKE_SHA)
    assert sorted(paths) == ["R093a", "R093b"]
    monkeypatch.setattr(lm, "R093_ADAPTER_SHA256", None)
    with pytest.raises(lm.L1MarketError, match="not registered"):
        lm.check_study(tmp_path, "R093")
    monkeypatch.setattr(lm, "R093_ADAPTER_SHA256", FAKE_SHA)
    out = lm.check_study(tmp_path, "R093")
    assert out["seats"] == {"R093a": {"L1": "SA", "B0": "SB"}, "R093b": {"L1": "SB", "B0": "SA"}}
    for rid, base in lm.R093_BASE.items():
        cn = lm.load_pair(tmp_path, {rid: f"experiments/{rid}_l1_market.yaml"})[rid].model_dump(mode="json")
        cb = lm.load_pair(REPO, {base: f"experiments/{base}_l1_market.yaml"})[base].model_dump(mode="json")
        txt = (tmp_path / f"experiments/{rid}_l1_market.yaml").read_text(encoding="utf-8").split("run_id:", 1)[1]
        body = "\n".join(x.split("#")[0] for x in txt.splitlines())
        assert "R088" not in body and cn["run_id"] == rid                    # no base ids or R088 adapter left
        l1 = next(v for v in cn["variants"] if v["name"] == "L1")
        assert l1["lora_ref"] == {"path": lm.R093_ADAPTER, "sha256": FAKE_SHA}
        for c in (cn, cb):
            for k in ("run_id", "hypothesis", "variables", "baseline", "success_criteria"):
                c.pop(k)
            next(v for v in c["variants"] if v["name"] == "L1").pop("lora_ref")
        assert cn == cb


def test_require_g1_go_r093_reads_r094(tmp_path):
    (tmp_path / "R089").mkdir()
    (tmp_path / "R089" / "summary.json").write_text(json.dumps({"gate": {"verdict": "GO"}}), encoding="utf-8")
    with pytest.raises(lm.L1MarketError, match="R094"):
        lm.require_g1_go(tmp_path, "R093")
    (tmp_path / "R094").mkdir()
    (tmp_path / "R094" / "summary.json").write_text(json.dumps({"gate": {"verdict": "NO-GO"}}), encoding="utf-8")
    with pytest.raises(lm.L1MarketError, match="not GO"):
        lm.require_g1_go(tmp_path, "R093")
    (tmp_path / "R094" / "summary.json").write_text(json.dumps({"gate": {"verdict": "GO"}}), encoding="utf-8")
    assert lm.require_g1_go(tmp_path, "R093") == {"g1": "GO"}


def test_vs_base_r093_against_r088_with_endgame(tmp_path):
    """R093a vs R088e: no_stock 0.20 - 0.25 = -0.05; the R088 endgame counts come from the R088 analysis when it
    has them. E6 seat-balanced: R093 ((140-100) + (150-110)) / 2 = 40; R088 ((120-100) + (130-110)) / 2 = 20."""
    eg88 = {"L1": {"endgame_turns": 10, "wait": 0, "buy_zero_utility": 8}}
    base = {"R088e": dict(_vs_run((0.25, 0.75, 120.0), 100.0, 16), endgame=eg88),
            "R088f": dict(_vs_run((0.30, 0.70, 130.0), 110.0, 15), endgame=eg88)}
    (tmp_path / "R088_analysis").mkdir()
    (tmp_path / "R088_analysis" / "summary.json").write_text(json.dumps({"runs": base}), encoding="utf-8")
    eg93 = {"L1": {"endgame_turns": 9, "wait": 8, "buy_zero_utility": 0}}
    data = {"R093a": dict(_vs_run((0.20, 0.80, 140.0), 100.0, 12), endgame=eg93),
            "R093b": dict(_vs_run((0.22, 0.78, 150.0), 110.0, 13), endgame=eg93)}
    v = lm.vs_base(data, tmp_path, {"E6": ("R093a", "R093b")}, "R093")
    assert v["labels"] == ["R093", "R088"] and v["per_run"]["R093a"]["base"] == "R088e"
    assert v["per_run"]["R093a"]["no_stock_rate"]["diff"] == pytest.approx(-0.05)
    assert v["per_run"]["R093b"]["endgame"] == {"R093": eg93["L1"], "R088": eg88["L1"]}
    assert v["per_economy_surplus_gap"]["E6"] == {"R093_minus_B0": pytest.approx(40.0),
                                                  "R088_minus_B0": pytest.approx(20.0)}
    md = lm.summary_markdown({"study": "R093", "pairs": {"E6": ["R093a", "R093b"]}, "verdict": "x", "disclaimer": "d",
                              "gpu_h": 1.0, "floor": {"l1_no_call_rate": 0.0, "l1_decisions": 1, "max": 0.2,
                                                      "pass": True, "per_run": {}},
                              "runs": {}, "diffs": {}, "vs_base": v, "engineering": {"checks": {}}, "limits": []})
    assert "R093 對 R088" in md and "9／8／0；10／0／8" in md


@pytest.mark.skipif(not (REPO / "runs/R088f/markets").is_dir(), reason="runs/R088f (not in git) is not present")
def test_endgame_stats_on_r088f():
    """Recomputed 2026-12-17 from runs/R088f (the same rule as the R094 endgame set, per focal group):
    L1 = R088: 17 endgame turns, 0 waits, 10 zero-utility buys; B0: 8 turns, 7 waits, 1 zero-utility buy."""
    m = json.loads((REPO / "runs/R088f/manifest.json").read_text(encoding="utf-8"))
    assert lm.endgame_stats(REPO / "runs/R088f", m) == {
        "L1": {"endgame_turns": 17, "wait": 0, "buy_zero_utility": 10},
        "B0": {"endgame_turns": 8, "wait": 7, "buy_zero_utility": 1}}


def test_committed_r093_configs_pin_the_lab_adapter(tmp_path):
    """R093 adapter dir hash computed 2026-12-19 with hashing.hash_dir on the returned adapter (same method that
    reproduces R088's pinned 60d70743...2e0e); the committed R093a/b are exactly make_r093_configs' output."""
    assert lm.R093_ADAPTER_SHA256 == "sha256:a2a64764d2f4d7df60b43dfd56d3cf2cc6b8961c1b44cf47bf733f23c200418b"
    (tmp_path / "experiments").mkdir()
    for base in lm.R093_BASE.values():
        shutil.copy(REPO / f"experiments/{base}_l1_market.yaml", tmp_path / f"experiments/{base}_l1_market.yaml")
    for rid, p in lm.make_r093_configs(tmp_path, lm.R093_ADAPTER_SHA256).items():
        assert p.read_text(encoding="utf-8") == (REPO / f"experiments/{rid}_l1_market.yaml").read_text(encoding="utf-8")
