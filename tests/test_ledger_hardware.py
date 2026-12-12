"""Ticket 03: Colab ledger (25 GPU-h) and lab-3090 per-milestone ledger are separate."""
import json

import pytest

from adlresearch import BudgetExceeded, BudgetLedger
from adlresearch.budget import LabLedger, ledger_for, ledger_summary
from adlresearch.errors import ConfigError
from adlresearch.manifest import MANIFEST_SCHEMA

LAB = "NVIDIA GeForce RTX 3090"


def _m(runs, name, gpu_h, gpu_model, milestone):
    d = runs / name
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({
        "schema": MANIFEST_SCHEMA, "run_id": name, "gpu_h": gpu_h, "gpu_model": gpu_model,
        "milestone": milestone}))


@pytest.fixture
def mixed(tmp_path):
    runs = tmp_path / "runs"
    _m(runs, "R010", 3.0, LAB, "M1a")            # round-1 lab run
    _m(runs, "C1", 10.0, "NVIDIA L4", "M3")      # colab
    _m(runs, "C2", 1.0, None, "M3")              # unlabelled -> colab
    _m(runs, "P1", 1.0, LAB, "M4-pilot")
    caps = tmp_path / "caps.yaml"
    caps.write_text("milestones:\n  M4-pilot: 2.5\n  M4-main: 16\n")
    return runs, caps


def test_lab_hours_not_in_colab_spent(mixed):
    runs, _ = mixed
    led = BudgetLedger(runs)
    assert led.spent() == 11.0 and led.remaining() == 14.0


def test_summary_both_ledgers(mixed):
    runs, caps = mixed
    s = ledger_summary(runs, caps)
    assert s["colab"] == {"spent": 11.0, "limit": 25.0, "remaining": 14.0}
    assert s["lab"]["M4-pilot"] == {"spent": 1.0, "cap": 2.5, "remaining": 1.5}
    assert s["lab"]["M4-main"] == {"spent": 0.0, "cap": 16.0, "remaining": 16.0}
    assert s["lab"]["M1a"] == {"spent": 3.0, "cap": None, "remaining": None}   # uncapped, still shown


def test_lab_milestone_over_cap_rejected(mixed):
    runs, caps = mixed
    led = LabLedger(runs, "M4-pilot", caps)
    assert led.check(1.5) == pytest.approx(1.5)
    with pytest.raises(BudgetExceeded):
        led.check(1.6)


def test_lab_milestone_without_cap_rejected(mixed):
    runs, caps = mixed
    with pytest.raises(BudgetExceeded, match="user must set"):
        LabLedger(runs, "M1a", caps).check(0.1)
    with pytest.raises(BudgetExceeded, match="user must set"):
        LabLedger(runs, "M4-pilot", runs.parent / "missing.yaml").check(0.1)


def test_ledger_for_picks_by_hardware(mixed):
    runs, caps = mixed
    assert type(ledger_for(LAB, "M4-main", runs, caps_path=caps)) is LabLedger
    colab = ledger_for("NVIDIA A100", "M4-main", runs, caps_path=caps)
    assert type(colab) is BudgetLedger and colab.remaining() == 14.0
    # huge lab declaration does not touch colab; huge colab declaration does not touch lab
    assert ledger_for(LAB, "M4-main", runs, caps_path=caps).check(16.0) == 16.0
    with pytest.raises(BudgetExceeded):
        colab.check(15.0)


def test_exclude_run_for_resume(mixed):
    runs, caps = mixed
    led = LabLedger(runs, "M4-pilot", caps, exclude_run_ids=("P1",))
    assert led.check(2.5) == pytest.approx(2.5)


def test_malformed_caps(tmp_path):
    (tmp_path / "c.yaml").write_text("milestones: [1, 2]\n")
    with pytest.raises(ConfigError):
        LabLedger(tmp_path / "runs", "M4-pilot", tmp_path / "c.yaml")


def test_repo_caps_file_is_user_approved_values():
    from adlresearch.budget import load_lab_caps
    # User-approved caps: M4-pilot/M4-main 2026-12-09, M2-diag 2026-12-10, raised 1.0 -> 1.8 the same day, M2-diag-b 2.0 on 2026-12-10, M4-explore 8.5 on 2026-12-11 (EXPERIMENT_PLAN Round 2 §5, §11.6.7, §12, §13.7), SR-V1 1.5 on 2026-12-13 (EXPERIMENT_PLAN_SELLER_V1 §7).
    assert load_lab_caps("experiments/lab_caps.yaml") == {"M2-diag": 1.8, "M2-diag-b": 2.0, "M4-pilot": 2.5, "M4-main": 16.0, "M4-explore": 8.5, "SR-V1": 1.5}
