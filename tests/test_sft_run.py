import json

import pytest

from adlresearch import sft_run
from adlresearch.budget import BudgetLedger
from adlresearch.errors import BudgetExceeded, ResearchError


def _run(tmp_path, steps=(), **kw):
    return sft_run.run("seller", "smoke", repo=tmp_path, cache_dir=tmp_path / "cache",
                       work_dir=tmp_path / "work", runs_dir=tmp_path / "runs",
                       declared_gpu_h=kw.pop("declared_gpu_h", 1.0), steps=steps, heartbeat_s=3600, **kw)


def _manifest(run_dir):
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


def test_completed_run_is_counted_by_the_ledger(tmp_path):
    run_dir = _run(tmp_path)
    m = _manifest(run_dir)
    assert run_dir.name == "R012_sft_seller_smoke"
    assert m["status"] == "completed" and m["kind"] == "sft" and m["run_id"] == "R012"
    assert m["sessions"][-1]["status"] == "completed"
    assert BudgetLedger(tmp_path / "runs").spent() == pytest.approx(m["gpu_h"])


def test_failed_step_still_records_gpu_hours_and_resume_adds_up(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise sft_run.StepFailed("train crashed")
    monkeypatch.setattr(sft_run, "_sh", boom)
    with pytest.raises(sft_run.StepFailed):
        _run(tmp_path, steps=("download",))
    run_dir = tmp_path / "runs" / "R012_sft_seller_smoke"
    first = _manifest(run_dir)
    assert first["status"] == "failed"
    first_wall = first["wall_time_s"]

    monkeypatch.undo()
    _run(tmp_path)  # same command again continues the same run
    m = _manifest(run_dir)
    assert m["status"] == "completed" and len(m["sessions"]) == 2
    assert m["wall_time_s"] >= first_wall


def test_crashed_session_is_marked_lost(tmp_path):
    run_dir = tmp_path / "runs" / "R012_sft_seller_smoke"
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(json.dumps({
        "schema": "adlresearch.manifest/1", "run_id": "R012", "status": "running", "gpu_h": 0.4,
        "wall_time_s": 1440.0, "sessions": [{"status": "running", "wall_time_s": 1440.0}]}))
    _run(tmp_path)
    m = _manifest(run_dir)
    assert m["sessions"][0]["status"] == "lost"
    assert m["gpu_h"] >= 0.4


def test_refusals(tmp_path):
    with pytest.raises(ResearchError):
        sft_run.run("seller", "full", repo=tmp_path, cache_dir=tmp_path / "c", work_dir=tmp_path / "w",
                    runs_dir=tmp_path / "runs", declared_gpu_h=5.0, steps=())
    with pytest.raises(BudgetExceeded):
        _run(tmp_path, declared_gpu_h=30.0)
    _run(tmp_path)
    with pytest.raises(ResearchError, match="already completed"):
        _run(tmp_path)


def test_default_run_id_mapping_unchanged():
    assert sft_run.run_id_for("seller", "smoke") == "R012"
    assert sft_run.run_id_for("buyer", "smoke") == "R012"
    assert sft_run.run_id_for("seller", "full") == "R030"
    assert sft_run.run_id_for("buyer", "full") == "R031"


def test_custom_run_id_is_written_to_manifest(tmp_path):
    run_dir = _run(tmp_path, run_id="R040")
    m = _manifest(run_dir)
    assert run_dir.name == "R040_sft_seller_smoke" and m["run_id"] == "R040" and m["status"] == "completed"
    assert BudgetLedger(tmp_path / "runs").spent() == pytest.approx(m["gpu_h"])


def test_custom_run_id_conflicts_are_refused(tmp_path):
    _run(tmp_path, run_id="R040")
    with pytest.raises(ResearchError, match="already completed"):          # same id, completed
        _run(tmp_path, run_id="R040")
    with pytest.raises(ResearchError, match="already used"):               # id used by another directory
        sft_run.run("buyer", "smoke", repo=tmp_path, cache_dir=tmp_path / "cache", work_dir=tmp_path / "work",
                    runs_dir=tmp_path / "runs", declared_gpu_h=1.0, steps=(), heartbeat_s=3600, run_id="R040")
    for bad in ("../x", "a b", "", "R04/0"):
        if bad:
            with pytest.raises(ResearchError, match="invalid --run-id"):
                sft_run.run_id_for("seller", "smoke", bad)


def test_cli_run_id_passes_through(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(sft_run, "run", lambda *a, **k: seen.update(k) or tmp_path)
    assert sft_run.main(["--role", "seller", "--mode", "smoke", "--cache-dir", str(tmp_path),
                         "--work-dir", str(tmp_path), "--run-id", "R041"]) == 0
    assert seen["run_id"] == "R041"
    seen.clear()
    sft_run.main(["--role", "seller", "--mode", "smoke", "--cache-dir", str(tmp_path), "--work-dir", str(tmp_path)])
    assert seen["run_id"] is None


def test_lab_gpu_needs_user_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: "NVIDIA GeForce RTX 3090")
    with pytest.raises(BudgetExceeded, match="no lab-3090 cap"):
        _run(tmp_path)           # tmp_path has no experiments/lab_caps.yaml
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "lab_caps.yaml").write_text("milestones:\n  M1b: 2\n")
    _run(tmp_path)
    assert BudgetLedger(tmp_path / "runs").spent() == 0.0   # lab hours leave the Colab ledger alone
