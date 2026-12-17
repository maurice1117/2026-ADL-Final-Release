"""R091 / R092 (adlresearch/l1dagger.py, l1data --add-runs): DAgger data collection for the endgame fix
(plan EXPERIMENT_PLAN_LORA_L1 §7.8, ticket 10).

Expected values were computed in Python before being written here (AGENTS.md #16); derivations are in the
docstrings. No GPU.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from adlresearch import diag, l1data, l1dagger as d, l1market as lm
from adlresearch.errors import ConfigError
from adlresearch.hashing import hash_file

REPO = Path(__file__).resolve().parent.parent


def test_registered_numbers_plan_7_8():
    """plan §7.8: 4 collection markets (seeds 0-3), R088 x 3 seats, 30 turns each -> 4 * 3 * 30 = 360 contexts
    before exclusions; E7 = itemgen seed 107; G-0 needs >= 20 endgame waits (Q9's wait minimum)."""
    assert d.COLLECT_RUNS == ("R091a", "R091b", "R091c", "R091d")
    assert d.COLLECT_SEEDS == {"R091a": 0, "R091b": 1, "R091c": 2, "R091d": 3}
    assert d.EXPECTED_NEW_CONTEXTS == 4 * 3 * 30 == 360 and d.BUDGET_PER_RUN == 1.0
    assert (d.E7_NAME, d.E7_SEED, d.E7_PATH) == ("E7", 107, "scenarios/generated/items_E7.json")
    assert l1data.G0_ENDGAME_WAIT_MIN == l1data.Q9_MIN["wait"] == 20
    assert (l1data.DAGGER_RUN_ID, l1data.DAGGER_BASE_ID, l1data.DAGGER_RULE) == ("R092", "R088D", "avoid_contested")


def test_e7_file_hash_and_registry_entry():
    """items_E7.json is the itemgen output for seed 107 (byte-identical per seed), pinned and registered as a
    non-holdout item list; the evaluation economies are different files."""
    from adlresearch import itemgen
    assert hash_file(REPO / d.E7_PATH) == d.E7_SHA256
    reg = json.loads((REPO / "experiments/frozen_registry.json").read_text(encoding="utf-8"))["entries"]
    assert reg["E7"] == {"holdout": False, "kind": "item_list", "path": d.E7_PATH, "sha256": d.E7_SHA256}
    assert d.E7_SHA256 not in {lm.ECONOMIES[e][2] for e in ("E4", "E5", "E6")}
    assert d.E7_PATH not in d.EVAL_ECONOMY_PATHS and "E7" not in lm.ECONOMIES     # never an evaluation economy
    v = itemgen.validate_item_list(REPO / d.E7_PATH, itemgen.load_catalog(REPO / itemgen.CATALOG))
    assert v["ok"], v["errors"]


def test_configs_are_reproduced_and_checked(tmp_path):
    """make_configs writes exactly the committed R091 configs; check_configs accepts them and refuses a config
    on an evaluation economy."""
    (tmp_path / "scenarios/generated").mkdir(parents=True)
    (tmp_path / "experiments").mkdir()
    shutil.copy(REPO / d.E7_PATH, tmp_path / d.E7_PATH)
    for rid, p in d.make_configs(tmp_path).items():
        assert p.read_text(encoding="utf-8") == (REPO / d.config_path(rid)).read_text(encoding="utf-8")
    cfgs = d.check_configs(REPO)
    assert sorted(cfgs) == list(d.COLLECT_RUNS) and [cfgs[r].seed for r in d.COLLECT_RUNS] == [0, 1, 2, 3]
    l1 = next(v for v in cfgs["R091a"].variants if v.name == "L1")
    assert (l1.lora_ref.path, l1.lora_ref.sha256) == (lm.R088_ADAPTER, lm.R088_ADAPTER_SHA256)
    p = tmp_path / d.config_path("R091b")
    p.write_text(p.read_text(encoding="utf-8").replace(d.E7_PATH, "scenarios/generated/items_E4.json"),
                 encoding="utf-8")
    with pytest.raises(d.L1DaggerError, match="E7"):
        d.check_configs(tmp_path)


def _run(tmp_path, rid="R091a", item=None, status="completed", lora=None, n=3):
    rd = tmp_path / rid
    rd.mkdir(parents=True, exist_ok=True)
    agents = [{"agent_id": f"SA_r{i}_buyer", "variant": "L1", "lora_hash": lora or lm.R088_ADAPTER_SHA256}
              for i in range(1, n + 1)] + [{"agent_id": "SB_r1_buyer", "variant": "B0", "lora_hash": "x"}]
    (rd / "manifest.json").write_text(json.dumps({
        "run_id": rid, "status": status, "agents": agents, "gpu_h": 0.7,
        "config": {"item_list": item or {"path": d.E7_PATH, "sha256": d.E7_SHA256}}}), encoding="utf-8")
    return rd


def test_check_collection_run_refuses_anything_but_a_finished_r091_on_e7(tmp_path):
    assert d.check_collection_run(_run(tmp_path))["agents"] == ["SA_r1_buyer", "SA_r2_buyer", "SA_r3_buyer"]
    with pytest.raises(d.L1DaggerError, match="not a completed"):
        d.check_collection_run(_run(tmp_path, status="running"))
    with pytest.raises(d.L1DaggerError, match="evaluation economy"):
        d.check_collection_run(_run(tmp_path, item={"path": "scenarios/generated/items_E5.json", "sha256": "x"}))
    with pytest.raises(d.L1DaggerError, match="did not all play R088"):
        d.check_collection_run(_run(tmp_path, lora="sha256:" + "0" * 64))
    with pytest.raises(d.L1DaggerError, match="not one of"):
        d.check_collection_run(_run(tmp_path, rid="R088e"))
    with pytest.raises(ConfigError, match="held-out"):
        d.check_collection_run(_run(tmp_path, rid="R045b"))
    assert d.is_collect_agent("SA_r1_buyer_p1", {"SA_r1_buyer"}) and not d.is_collect_agent("SA_r10_buyer_p1",
                                                                                              {"SA_r1_buyer"})


def _ctx(turn_index):
    return diag.TurnCtx(market="m", agent="a", owner="SA_r1", tick=turn_index, round=1, obs={}, system_prompt="",
                        private_state="", last_result=None, history=[], turn_index=turn_index,
                        quality_varies=frozenset(), window=6, recorded={})


def test_endgame_flag_and_g0():
    """Endgame = a wait label after the first turn. G-0: 19 endgame waits -> not ok (STOP), 20 -> ok."""
    assert l1data.is_endgame(_ctx(2), "wait") and not l1data.is_endgame(_ctx(1), "wait")
    assert not l1data.is_endgame(_ctx(5), "buy_listed")
    rows = lambda n: [{"meta": {"run": "R091a" if i % 2 else "R091b", "endgame": i < n}} for i in range(30)]
    assert not l1data.g0_check(rows(19))["ok"] and l1data.g0_check(rows(20))["ok"]
    assert l1data.g0_check(rows(20))["by_run"] == {"R091a": 10, "R091b": 10}
    checks = {c: {"ok": True} for c in l1data.INVALID_CHECKS}
    checks["Q9"] = {"ok": True}
    checks["G0"] = l1data.g0_check(rows(19))
    assert l1data.gate_b(checks) == {"verdict": "STOP", "failed": ["G0"], "pending": []}
    checks["G0"] = l1data.g0_check(rows(20))
    assert l1data.gate_b(checks)["verdict"] == "PASS"


def test_compare_dagger_base():
    base = [{"id": "R011:x/1", "meta": {"owner": "TA", "split": "train"}, "target": 1},
            {"id": "R045a:e2/1", "meta": {"owner": "B0", "split": "val"}, "target": 2}]
    added = [{"id": "R091a:m/a/3", "meta": {"owner": "R088", "split": "train"}, "target": 3}]
    ok = l1data.compare_dagger_base(base + added, base)
    assert ok["ok"] and (ok["base_rows"], ok["added_rows"]) == (2, 1)
    changed = [dict(base[0], target=9), base[1]] + added
    assert not l1data.compare_dagger_base(changed, base)["ok"]
    assert not l1data.compare_dagger_base(base[:1] + added, base)["ok"]                    # a base row dropped
    foreign = [{"id": "R091a:m/b/3", "meta": {"owner": "B0", "split": "train"}, "target": 3}]
    assert not l1data.compare_dagger_base(base + foreign, base)["ok"]
    assert not l1data.compare_dagger_base(base + added + added, base)["ok"]                # duplicate id


_SIM = (REPO / "runs/R088a/markets").is_dir() and (REPO / "tmp/R088D/train.jsonl.gz").is_file()


@pytest.mark.skipif(not _SIM, reason="runs/R088a and tmp/R088D (not in git) are not present")
def test_build_dagger_on_a_simulated_collection_run(tmp_path):
    """R088a re-labelled as a collection run (manifest run id R091a, item list E7): only its 3 L1 (SA) agents are
    added, every base row stays, and G-0 counts exactly the endgame waits among the added rows. The expected
    endgame count is recomputed here from the contexts (later turn, no positive training label)."""
    from adlresearch import l1audit
    run = tmp_path / "R091a"
    shutil.copytree(REPO / "runs/R088a", run)
    m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    m["run_id"], m["config"]["item_list"] = "R091a", {"path": d.E7_PATH, "sha256": d.E7_SHA256}
    (run / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    base = tmp_path / "R088D"
    shutil.copytree(REPO / "tmp/R088D", base)
    q = json.loads((base / "quality.json").read_text(encoding="utf-8"))
    q["gate"] = {"verdict": "PASS", "failed": [], "pending": [], "limitations": q["gate"].get("limitations", [])}
    (base / "quality.json").write_text(json.dumps(q, ensure_ascii=False), encoding="utf-8")
    res = l1data.build_dagger(base, [run], REPO)
    added = [r for r in res["rows"] if r["meta"]["run"] == "R091a"]
    assert {r["meta"]["agent"].split("_buyer")[0] for r in added} == {"SA_r1", "SA_r2", "SA_r3"}
    assert all(r["meta"]["owner"] == "R088" and r["meta"]["split"] == "train" for r in added)
    assert res["checks"]["Q10"]["ok"] and res["checks"]["Q10"]["added_rows"] == len(added)
    want = sum(1 for c in l1audit.load_run(run)["ctxs"] if c.agent.startswith("SA_") and c.turn_index > 1
               and l1audit.label_oracle(c.obs, c.quality_varies)["best"] is None)
    assert res["checks"]["G0"]["endgame_waits"] == want == res["dagger"]["endgame_waits"]
    assert sum(r["meta"]["label_tool"] == "wait" for r in added) >= want
