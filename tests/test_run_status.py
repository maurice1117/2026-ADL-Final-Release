"""Run state tests: synthetic manifests, fixed clock, eval and SFT manifest shapes."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from adlresearch.budget import BudgetLedger
from adlresearch.manifest import MANIFEST_SCHEMA
from adlresearch.run_status import RunStatus, run_status

NOW = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
MOCK = Path(__file__).parent / "fixtures" / "mock_run_p1"


def iso(dt):
    return dt.isoformat(timespec="seconds")


def write(runs, name, **kw):
    m = {"schema": MANIFEST_SCHEMA, "run_id": "R1", "status": "completed", "gpu_h": 0.0,
         "wall_time_s": 0.0, "sessions": [], "written_at": iso(NOW)}
    m.update(kw)
    d = runs / name
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    return d


@pytest.fixture
def dirs(tmp_path):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "runs").mkdir()
    return tmp_path / "experiments", tmp_path / "runs"


def st(dirs, run_id="R1", now=NOW, **kw):
    return run_status(run_id, experiments_dir=dirs[0], runs_dir=dirs[1], now=now, **kw)


def test_not_found(dirs):
    s = st(dirs)
    assert s.state == "not_found" and s.reason


def test_pending_by_filename_and_by_run_id_field(dirs):
    (dirs[0] / "R1_seller.yaml").write_text("run_id: R1\n", encoding="utf-8")
    (dirs[0] / "other.yaml").write_text("run_id: R2\n", encoding="utf-8")
    assert st(dirs).state == "pending"
    assert st(dirs, "R2").state == "pending"
    assert st(dirs, "R3").state == "not_found"


def test_running_fresh_heartbeat_and_boundary(dirs):
    write(dirs[1], "R1", status="running", written_at=iso(NOW - timedelta(seconds=60)))
    assert st(dirs).state == "running"
    s = st(dirs, now=NOW + timedelta(seconds=120))      # age exactly 180 s = 3 x 60 -> still running
    assert s.state == "running"
    assert st(dirs, now=NOW + timedelta(seconds=121)).state == "interrupted"


def test_running_stale_is_interrupted_and_lost(dirs):
    write(dirs[1], "R1", status="running", written_at=iso(NOW - timedelta(minutes=10)))
    s = st(dirs)
    assert s.state == "interrupted" and "heartbeat" in s.reason
    write(dirs[1], "R2", run_id="R2", status="lost", written_at=iso(NOW))
    assert st(dirs, "R2").state == "interrupted"


def test_interrupted_status_and_exit_130(dirs):
    write(dirs[1], "R1", status="interrupted")
    assert st(dirs).state == "interrupted"
    write(dirs[1], "R2", run_id="R2", status="failed", sessions=[{"status": "failed", "exit_code": 130}])
    assert st(dirs, "R2").state == "interrupted"
    write(dirs[1], "R3", run_id="R3", status="running", sessions=[{"status": "running", "exit_code": 130}])
    assert st(dirs, "R3").state == "interrupted"


def test_failed_and_completed_and_mock(dirs):
    write(dirs[1], "R1", status="failed", sessions=[{"status": "failed", "exit_code": 1}])
    assert st(dirs).state == "failed"
    write(dirs[1], "R2", run_id="R2", status="completed")
    s = st(dirs, "R2")
    assert s.state == "completed" and not s.mock and s.real_result
    write(dirs[1], "R3", run_id="R3", status="mock")
    s = st(dirs, "R3")
    assert s.state == "completed" and s.mock and not s.real_result


def test_offset_timestamp_formats(dirs):
    # materialize sessions use local %z ("+0800"); the manifest top level is UTC isoformat
    local = (NOW - timedelta(seconds=30)).astimezone(timezone(timedelta(hours=8)))
    write(dirs[1], "R1", status="running", written_at=local.strftime("%Y-%m-%dT%H:%M:%S%z"))
    assert st(dirs).state == "running"
    write(dirs[1], "R2", run_id="R2", status="running", written_at=None,
          sessions=[{"status": "running", "ended_at": iso(NOW - timedelta(seconds=10))}])
    assert st(dirs, "R2").state == "running"
    write(dirs[1], "R3", run_id="R3", status="running", written_at="garbage")
    assert st(dirs, "R3").state == "interrupted"


def test_sft_shape(dirs):
    write(dirs[1], "R012_sft_seller_smoke", run_id="R012", kind="sft", mode="smoke",
          status="running", written_at=iso(NOW - timedelta(seconds=5)), gpu_h=0.3,
          sessions=[{"started_at": iso(NOW), "status": "running", "wall_time_s": 1.0}])
    s = st(dirs, "R012")
    assert s.state == "running" and s.kind == "sft" and len(s.sessions) == 1


def test_gpu_h_matches_ledger_with_lost_sessions(dirs):
    sessions = [{"status": "lost", "wall_time_s": 3600.0, "gpu_h": 1.0},
                {"status": "interrupted", "wall_time_s": 1800.0, "gpu_h": 0.5, "exit_code": 130},
                {"status": "completed", "wall_time_s": 900.0, "gpu_h": 0.25, "exit_code": 0}]
    write(dirs[1], "R1", status="completed", gpu_h=1.75, wall_time_s=6300.0, sessions=sessions)
    write(dirs[1], "R9", run_id="R9", gpu_h=5.0)
    s = st(dirs)
    ledger = BudgetLedger(dirs[1])
    own = sum(float(m["gpu_h"]) for m in ledger.manifests() if m["run_id"] == "R1")
    assert s.gpu_h == pytest.approx(own) == pytest.approx(1.75)
    assert ledger.spent() == pytest.approx(6.75)
    assert s.wall_time_s == 6300.0 and len(s.sessions) == 3


def test_does_not_modify_manifests(dirs):
    d = write(dirs[1], "R1", status="running")
    before = (d / "manifest.json").read_bytes()
    st(dirs)
    assert (d / "manifest.json").read_bytes() == before
    assert sorted(p.name for p in dirs[1].rglob("*")) == ["R1", "manifest.json"]


def test_mock_fixture_is_completed_mock(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    import shutil
    shutil.copytree(MOCK, runs / "R000")
    run_id = json.loads((MOCK / "manifest.json").read_text(encoding="utf-8"))["run_id"]
    s = run_status(run_id, experiments_dir=tmp_path / "x", runs_dir=runs, now=NOW)
    assert s.state == "completed" and s.mock
