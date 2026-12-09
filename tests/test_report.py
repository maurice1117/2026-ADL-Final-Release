"""Report tests: golden files on the mock fixture and a synthetic mixed runs dir.
Regenerate the golden files with  UPDATE_GOLDEN=1 pytest tests/test_report.py"""
import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from adlresearch import analyzer, metrics, report
from adlresearch.manifest import MANIFEST_SCHEMA

MOCK = Path(__file__).parent / "fixtures" / "mock_run_p1"
GOLD = Path(__file__).parent / "fixtures" / "golden_report"
NOW = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
NOW_ARG = NOW.isoformat()


def iso(dt):
    return dt.isoformat(timespec="seconds")


def check_golden(name: str, text: str):
    p = GOLD / name
    if os.environ.get("UPDATE_GOLDEN"):
        p.write_text(text, encoding="utf-8", newline="\n")
    assert text == p.read_text(encoding="utf-8").replace("\r\n", "\n"), name


def mf(runs, name, **kw):
    m = {"schema": MANIFEST_SCHEMA, "run_id": name, "status": "completed", "gpu_h": 0.0,
         "wall_time_s": 0.0, "sessions": [], "written_at": iso(NOW), "role": "seller",
         "milestone": "M1a"}
    m.update(kw)
    d = runs / name
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    return d


def run_cli(capsys, *argv):
    rc = report.main(list(argv))
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


@pytest.fixture
def mock_runs(tmp_path):
    runs = tmp_path / "runs"
    shutil.copytree(MOCK, runs / "R000")
    return runs


@pytest.fixture
def mixed(tmp_path):
    runs, exps = tmp_path / "runs", tmp_path / "experiments"
    exps.mkdir()
    runs.mkdir()
    (exps / "R020_seller.yaml").write_text("run_id: R020\n", encoding="utf-8")       # pending
    mf(runs, "R021", status="running", gpu_h=0.5, wall_time_s=1800.0,
       written_at=iso(NOW - timedelta(seconds=30)),
       sessions=[{"status": "running", "started_at": "2026-12-09T11:30:00+00:00", "wall_time_s": 1800.0,
                  "gpu_h": 0.5, "exit_code": None}])
    mf(runs, "R022", status="completed", gpu_h=1.75, wall_time_s=6300.0,
       sessions=[{"status": "lost", "started_at": "2026-12-08T09:00:00+00:00", "wall_time_s": 3600.0,
                  "gpu_h": 1.0, "exit_code": None},
                 {"status": "completed", "started_at": "2026-12-08T11:00:00+00:00", "wall_time_s": 2700.0,
                  "gpu_h": 0.75, "exit_code": 0, "resume": True}])
    mf(runs, "R023", status="failed", gpu_h=0.1, wall_time_s=360.0,
       sessions=[{"status": "failed", "started_at": "2026-12-08T09:00:00+00:00", "wall_time_s": 360.0,
                  "gpu_h": 0.1, "exit_code": 1}])
    mf(runs, "R024_sft_seller_smoke", run_id="R024", kind="sft", mode="smoke", status="completed",
       gpu_h=0.3, wall_time_s=1080.0, sft={"steps": 30, "val_loss": 1.25},
       vllm_check={"passed": True, "parse_rate": 1.0})
    return runs, exps


def test_golden_mock_md_and_json(mock_runs, tmp_path, capsys):
    base = ["--runs-dir", str(mock_runs), "--experiments-dir", str(tmp_path / "none"), "--now", NOW_ARG]
    rc, md, _ = run_cli(capsys, *base)
    assert rc == 0
    check_golden("mock_run.md", md)
    rc, js, _ = run_cli(capsys, *base, "--format", "json")
    check_golden("mock_run.json", js)
    d = json.loads(js)
    assert d["schema_version"] == report.REPORT_SCHEMA
    r = d["runs"][0]
    assert r["state"] == "completed" and r["mock"] and r["failure_distribution"] is None
    assert r["verdicts"] is None


def test_golden_mixed_runs(mixed, capsys):
    runs, exps = mixed
    base = ["--runs-dir", str(runs), "--experiments-dir", str(exps), "--now", NOW_ARG]
    rc, md, _ = run_cli(capsys, *base)
    check_golden("mixed.md", md)
    rc, js, _ = run_cli(capsys, *base, "--format", "json")
    check_golden("mixed.json", js)
    d = json.loads(js)
    assert {r["run_id"]: r["state"] for r in d["runs"]} == {
        "R020": "pending", "R021": "running", "R022": "completed", "R023": "failed", "R024": "completed"}
    by = {r["run_id"]: r for r in d["runs"]}
    assert by["R022"]["gpu_h"] == 1.75 and len(by["R022"]["sessions"]) == 2
    assert d["ledger"]["spent_gpu_h"] == pytest.approx(0.5 + 1.75 + 0.1 + 0.3)
    assert d["ledger"]["remaining_gpu_h"] == pytest.approx(25 - 2.65)
    assert by["R024"]["kind"] == "sft" and by["R024"]["sft"]["steps"] == 30


def test_same_input_same_output(mixed, capsys):
    runs, exps = mixed
    args = ["--runs-dir", str(runs), "--experiments-dir", str(exps), "--now", NOW_ARG]
    a = run_cli(capsys, *args)[1]
    b = run_cli(capsys, *args)[1]
    assert a == b


def test_missing_artifacts_are_no_data_not_errors(mock_runs, tmp_path, capsys):
    rc, md, err = run_cli(capsys, "--runs-dir", str(mock_runs), "--experiments-dir", str(tmp_path),
                          "--run", "R000", "--metrics", str(tmp_path / "no_metrics"), "--now", NOW_ARG)
    assert rc == 0 and err == "" and report.NO_DATA in md
    rc, md, _ = run_cli(capsys, "--runs-dir", str(mock_runs), "--experiments-dir", str(tmp_path),
                        "--run", "R999", "--now", NOW_ARG)
    assert rc == 0 and "not_found" in md


def test_analyzer_metrics_report_chain(mock_runs, tmp_path, capsys):
    run = mock_runs / "R000"
    analyzer.analyze(run).write(run / "analysis")
    mdir = tmp_path / "metrics"
    assert metrics.main([str(run), "--out", str(mdir), "--boot", "50"]) == 0
    capsys.readouterr()
    rc, md, _ = run_cli(capsys, "--runs-dir", str(mock_runs), "--experiments-dir", str(tmp_path / "x"),
                        "--metrics", str(mdir), "--now", NOW_ARG)
    assert rc == 0
    assert "失敗分布" in md and "美元" in md and "B1-B0" in md and "PASS" in md
    assert "不參與主判定" in md and "no_call_rate" in md
    rc, js, _ = run_cli(capsys, "--runs-dir", str(mock_runs), "--experiments-dir", str(tmp_path / "x"),
                        "--metrics", str(mdir), "--now", NOW_ARG, "--format", "json")
    r = json.loads(js)["runs"][0]
    assert r["failure_distribution"] and r["verdicts"] and "delta_usd" in r["verdicts"][0]
    assert r["mechanism"] and {m["metric"] for m in r["mechanism"]} == {"no_call_rate"}
    assert all(m["role"] == r["role"] for m in r["mechanism"])
    assert r["gates"]["b0_no_call_rate"]["status"] in ("pass", "fail", "no_data")
    assert r["gates"]["market_time_min"]["status"] == "pass"


def test_gate_failures(tmp_path, capsys):
    runs = tmp_path / "runs"
    d = mf(runs, "R030", gpu_h=30.0, wall_time_s=100 * 60.0)
    (d / "metadata.json").write_text(json.dumps({"markets": 2, "duration_s": 100 * 60.0}), encoding="utf-8")
    (d / "analysis").mkdir()
    (d / "analysis" / "agent_markets.json").write_text(json.dumps(
        [{"variant": "B0", "turns": 100, "no_call_turns": 30}, {"variant": "B1", "turns": 100, "no_call_turns": 0}]),
        encoding="utf-8")
    rep = report.build_report(runs, experiments_dir=tmp_path / "x", now=NOW)
    g = rep["runs"][0]["gates"]
    assert g["market_time_min"]["status"] == "fail" and g["market_time_min"]["value"] == 50.0
    assert g["b0_no_call_rate"]["status"] == "fail" and g["b0_no_call_rate"]["value"] == 0.3
    assert rep["ledger"]["gate"] == "fail" and rep["ledger"]["remaining_gpu_h"] == -5.0


def test_tracker_out_and_no_overwrite(mixed, tmp_path, capsys):
    runs, exps = mixed
    out = tmp_path / "tracker_view.md"
    args = ["--runs-dir", str(runs), "--experiments-dir", str(exps), "--now", NOW_ARG]
    assert run_cli(capsys, *args, "--tracker-out", str(out))[0] == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith(report.TRACKER_MARKER) and "R022" in text and "R022/manifest.json" in text
    assert run_cli(capsys, *args, "--tracker-out", str(out))[0] == 0      # own output: ok
    hand = tmp_path / "EXPERIMENT_PLAN.md"
    hand.write_text("# hand written\n", encoding="utf-8")
    rc, _, err = run_cli(capsys, *args, "--tracker-out", str(hand))
    assert rc == 1 and "refusing" in err
    assert hand.read_text(encoding="utf-8") == "# hand written\n"


def test_run_filter(mixed, capsys):
    runs, exps = mixed
    rc, js, _ = run_cli(capsys, "--runs-dir", str(runs), "--experiments-dir", str(exps), "--run", "R022",
                        "--run", "R020", "--now", NOW_ARG, "--format", "json")
    assert [r["run_id"] for r in json.loads(js)["runs"]] == ["R020", "R022"]


def test_descriptive_mechanisms_are_labelled_no_threshold(mock_runs, tmp_path):
    rep = report.build_report(mock_runs, experiments_dir=tmp_path, run_ids=["R000"], now=NOW)
    base = {"role": "buyer", "comparison": "B1-B0", "blocks": 4, "delta": -0.1, "ci_low": -0.2,
            "ci_high": -0.01, "reason": ""}
    rep["runs"][0]["mechanism"] = [
        dict(base, metric="M_fail", threshold=None, status="report_only"),
        dict(base, metric="M_qv", threshold=None, status="report_only"),
        dict(base, metric="M_negbuy", threshold=None, status="report_only"),
        dict(base, metric="M_miss", threshold=-0.15, status="not_success")]
    rows = {l.split("|")[1].strip(): l for l in report.render_md(rep).splitlines() if l.startswith("| M_")}
    assert "描述性，無門檻" in rows["M_fail"] and "描述性，無門檻" in rows["M_qv"]
    assert "描述性" not in rows["M_negbuy"] and "僅報告" in rows["M_negbuy"]
    assert "≤ -0.15" in rows["M_miss"]
