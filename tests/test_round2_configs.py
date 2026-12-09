"""Round 2 ticket 04: R042 / R043 configs, persona freezing, lab-ledger report section.
The real persona (personas/strategy_v1_buyer.md) is written by the user and is never touched here:
a stand-in with a unique name is created under personas/ and removed afterwards. CPU only."""
import json
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from adlresearch import BudgetLedger, check_launch, load_config
from adlresearch import materialize as mz
from adlresearch import registry as reg_cli
from adlresearch.errors import FrozenArtifactMismatch
from adlresearch.manifest import MANIFEST_SCHEMA
from adlresearch.registry import FrozenRegistry
from adlresearch.report import build_report, render_md

REPO = Path(__file__).resolve().parent.parent
CONFIGS = {"R042_buyer_pilot": (2, "M4-pilot", 2.5, "scenarios/public/items_example.json"),
           "R043a_buyer_main_E2": (8, "M4-main", 8.0, "scenarios/generated/items_E2.json"),
           "R043b_buyer_main_E3": (8, "M4-main", 8.0, "scenarios/generated/items_E3.json")}


@pytest.fixture
def standin():
    name = f"_pytest_standin_{uuid.uuid4().hex[:8]}.md"
    p = REPO / "personas" / name
    p.parent.mkdir(exist_ok=True)
    p.write_text("Stand-in persona for tests.\n", encoding="utf-8")
    yield p
    p.unlink(missing_ok=True)
    if not any(p.parent.iterdir()):
        p.parent.rmdir()


@pytest.fixture
def out_root():
    r = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    yield r
    shutil.rmtree(REPO / r, ignore_errors=True)


def swapped_cfg(name, standin, tmp_path):
    d = yaml.safe_load((REPO / "experiments" / f"{name}.yaml").read_text(encoding="utf-8"))
    d["variants"][1]["persona_ref"] = f"personas/{standin.name}"
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return load_config(p)


def tmp_registry(tmp_path):
    f = tmp_path / "frozen_registry.json"
    shutil.copy(REPO / "experiments" / "frozen_registry.json", f)
    return FrozenRegistry(f, base_dir=REPO)


@pytest.mark.parametrize("name", CONFIGS)
def test_config_fields_and_milestone(name):
    repeats, milestone, budget, items = CONFIGS[name]
    cfg = load_config(REPO / "experiments" / f"{name}.yaml")
    assert (cfg.milestone, cfg.compute_budget_gpu_h, cfg.item_list.path) == (milestone, budget, items)
    assert cfg.role == "buyer" and cfg.phase == 2 and cfg.rotate is False and not cfg.allow_holdout
    assert [(v.name, v.replicas) for v in cfg.variants] == [("B0", 3), ("B1", 3)]
    assert cfg.variants[1].persona_ref.path == "personas/strategy_v1_buyer.md"
    caps = yaml.safe_load((REPO / "experiments" / "lab_caps.yaml").read_text(encoding="utf-8"))["milestones"]
    assert caps[milestone] >= budget


def test_r043_halves_fit_the_main_cap():
    total = sum(CONFIGS[n][2] for n in CONFIGS if n.startswith("R043"))
    assert total == 16.0


@pytest.mark.parametrize("name", CONFIGS)
def test_dry_run_seats(name, standin, tmp_path, out_root):
    repeats = CONFIGS[name][0]
    reg = tmp_registry(tmp_path)
    reg.register("standin", f"personas/{standin.name}", kind="persona")
    cfg = swapped_cfg(name, standin, tmp_path)
    plan = check_launch(cfg, ledger=BudgetLedger(tmp_path / "runs"), registry=reg, base_dir=REPO)
    res = mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp_path / "runs", out_root=out_root,
                     repeats=repeats, mock_run=False)
    seats = res["seats"]
    assert seats["markets"] == repeats          # one buyer market (= block) per economy
    assert seats["expected"]["students"] == 6 and seats["expected"]["ta_anchors"] == 3
    for mk in seats["plan"]:
        b = mk["buyers"]
        assert len(b) == 10
        assert sum(1 for x in b if x.startswith("B0_")) == 3 and sum(1 for x in b if x.startswith("B1_")) == 3
        ta = [x for x in b if x.startswith("ta_")]
        assert len(ta) == 4 and len({re.sub(r"_\d+$", "", x) for x in ta}) >= 3   # 3 anchors + 1 padding


def test_unregistered_persona_refused(standin, tmp_path):
    cfg = swapped_cfg("R042_buyer_pilot", standin, tmp_path)
    with pytest.raises(FrozenArtifactMismatch, match="not frozen"):
        check_launch(cfg, ledger=BudgetLedger(tmp_path / "runs"), registry=tmp_registry(tmp_path), base_dir=REPO)


def test_modified_persona_refused(standin, tmp_path):
    reg = tmp_registry(tmp_path)
    reg.register("standin", f"personas/{standin.name}", kind="persona")
    standin.write_text("Edited after freezing.\n", encoding="utf-8")
    cfg = swapped_cfg("R042_buyer_pilot", standin, tmp_path)
    with pytest.raises(FrozenArtifactMismatch, match="hash mismatch"):
        check_launch(cfg, ledger=BudgetLedger(tmp_path / "runs"), registry=reg, base_dir=REPO)


def test_real_config_refused_until_persona_exists(tmp_path):
    cfg = load_config(REPO / "experiments" / "R042_buyer_pilot.yaml")
    if (REPO / "personas" / "strategy_v1_buyer.md").exists():
        pytest.skip("user already wrote the persona")
    with pytest.raises(Exception):
        check_launch(cfg, ledger=BudgetLedger(tmp_path / "runs"),
                     registry=FrozenRegistry(REPO / "experiments" / "frozen_registry.json", base_dir=REPO),
                     base_dir=REPO)


def test_register_cli_one_liner(standin, tmp_path, capsys):
    f = tmp_path / "r.json"
    rc = reg_cli.main(["register", "standin", f"personas/{standin.name}", "--kind", "persona",
                       "--registry", str(f), "--base-dir", str(REPO)])
    assert rc == 0 and "frozen standin" in capsys.readouterr().out
    assert json.loads(f.read_text(encoding="utf-8"))["entries"]["standin"]["kind"] == "persona"
    assert reg_cli.main(["register", "x", "personas/nope.md", "--registry", str(f), "--base-dir", str(REPO)]) == 1


def test_report_shows_both_ledgers(tmp_path):
    runs, exps = tmp_path / "runs", tmp_path / "experiments"
    exps.mkdir()
    (exps / "lab_caps.yaml").write_text("milestones:\n  M4-pilot: 2.5\n  M4-main: 16.0\n", encoding="utf-8")
    now = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
    for rid, gpu, h, ms in (("R042", "NVIDIA GeForce RTX 3090", 1.5, "M4-pilot"), ("R012", "A100", 0.5, "M1b")):
        d = runs / rid
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({
            "schema": MANIFEST_SCHEMA, "run_id": rid, "status": "completed", "gpu_h": h, "gpu_model": gpu,
            "wall_time_s": 0.0, "sessions": [], "written_at": now.isoformat(), "role": "buyer",
            "milestone": ms}), encoding="utf-8")
    rep = build_report(runs, experiments_dir=exps, now=now)
    assert rep["ledger"]["spent_gpu_h"] == 0.5          # 3090 hours are not in the 25 GPU-h ledger
    assert rep["ledger"]["lab"]["M4-pilot"] == {"spent_gpu_h": 1.5, "cap_gpu_h": 2.5,
                                                "remaining_gpu_h": 1.0, "gate": "pass"}
    assert rep["ledger"]["lab"]["M4-main"]["spent_gpu_h"] == 0
    assert {r["run_id"] for r in rep["runs"]} == {"R042", "R012"}      # lab runs are discovered too
    md = render_md(rep)
    assert "| M4-pilot | 1.50 | 2.5 | 1.00 | PASS |" in md and "Colab" in md
