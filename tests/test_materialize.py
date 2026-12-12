"""Materializer tests: CPU only, uses the TA engine in --mock-llm mode (no GPU, no network)."""
import json
import shutil
import uuid
from pathlib import Path

import pytest
import yaml

from adlresearch import BudgetLedger, check_launch, hash_dir, hash_file, load_config
from adlresearch import materialize as mz

REPO = Path(__file__).resolve().parent.parent
FIXTURE = REPO / "tests" / "fixtures" / "mock_run_p1"
EXAMPLE = REPO / "agents" / "example_student"


@pytest.fixture
def standins(tmp_path):
    """Stand-ins for the not-yet-existing Strategy persona / Official-SFT checkpoint (never in
    official locations)."""
    d = tmp_path / "standins"
    for role in ("seller", "buyer"):
        shutil.copytree(EXAMPLE / role / "checkpoint", d / "sft" / role)
        (d / f"strategy_{role}.md").write_text("Always price above cost.\n", encoding="utf-8")
    return d


def make_cfg(tmp_path, standins, role="seller", replicas=3, rotate=False, variants=None):
    ex = EXAMPLE / role
    names = variants or ["B0", "B1", "B2", "B3"]
    spec = {"B0": (ex / "checkpoint", ex / "persona_1.md"),
            "B1": (ex / "checkpoint", standins / f"strategy_{role}.md"),
            "B2": (standins / "sft" / role, ex / "persona_1.md"),
            "B3": (standins / "sft" / role, standins / f"strategy_{role}.md")}
    d = yaml.safe_load((REPO / "experiments" / ("R000_seller.yaml" if role == "seller"
                                                 else "R000b_buyer.yaml")).read_text(encoding="utf-8"))
    d["rotate"] = rotate
    d["variants"] = [{"name": n, "lora_ref": str(spec[n][0]), "persona_ref": str(spec[n][1]),
                      "replicas": replicas} for n in names]
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return load_config(p)


@pytest.fixture
def out_root():
    r = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    yield r
    shutil.rmtree(REPO / r, ignore_errors=True)


def launch(cfg, tmp_path):
    return check_launch(cfg, ledger=BudgetLedger(tmp_path / "runs"), base_dir=REPO)


def test_structure_and_hashes(tmp_path, standins, out_root):
    cfg = make_cfg(tmp_path, standins)
    plan = launch(cfg, tmp_path)
    m = mz.materialize(cfg, plan, repo_root=REPO, out_root=out_root)
    assert len(m.agents) == 12
    for a in m.agents:
        folder = REPO / a["folder"]
        assert folder.parent.name == f"{a['variant']}_r{a['replica']}"
        assert yaml.safe_load((folder / "agent.yaml").read_text(encoding="utf-8")) == {"reasoning": False}
        for i in (1, 2, 3):
            assert hash_file(folder / f"persona_{i}.md") == plan.artifacts[f"{a['variant']}.persona"]["sha256"]
        assert hash_dir(folder / "checkpoint") == a["lora_hash"] == plan.artifacts[f"{a['variant']}.lora"]["sha256"]
    econ = yaml.safe_load(m.economy_path.read_text(encoding="utf-8"))
    assert econ["market_count"] == "max" and econ["save_trajectories"] is True
    assert econ["rotate"] is False and econ["seed"] == 0
    assert econ["market"]["schema"]["items"] == "scenarios/public/items_example.json"


@pytest.mark.parametrize("role,phase,markets", [("seller", 1, 3), ("buyer", 2, 2)])
def test_dry_run_seats(tmp_path, standins, out_root, role, phase, markets):
    cfg = make_cfg(tmp_path, standins, role=role)
    assert cfg.phase == phase
    m = mz.materialize(cfg, launch(cfg, tmp_path), repo_root=REPO, out_root=out_root)
    res = mz.dry_run(m, mz.expected_seats(m, students=12))
    assert res["markets"] == markets


def test_wrong_replica_count_fails(tmp_path, standins, out_root):
    cfg = make_cfg(tmp_path, standins, replicas=2)          # 8 students, design says 12
    m = mz.materialize(cfg, launch(cfg, tmp_path), repo_root=REPO, out_root=out_root)
    with pytest.raises(mz.SeatMismatch):
        mz.dry_run(m, mz.expected_seats(m, students=12))


def test_check_seats_detects_tampered_plan(tmp_path, standins, out_root):
    cfg = make_cfg(tmp_path, standins)
    m = mz.materialize(cfg, launch(cfg, tmp_path), repo_root=REPO, out_root=out_root)
    r = mz._engine(m, ["--dry-run"])
    bad = r.stdout.replace("B0_r1_seller_p1", "ghost_p1")
    with pytest.raises(mz.SeatMismatch):
        mz.check_seats(m, bad)


def test_ta_configs_untouched(tmp_path, standins, out_root):
    before = {p.name: hash_file(p) for p in (REPO / "configs").glob("*.yaml")}
    cfg = make_cfg(tmp_path, standins)
    m = mz.materialize(cfg, launch(cfg, tmp_path), repo_root=REPO, out_root=out_root)
    mz.dry_run(m)
    assert before == {p.name: hash_file(p) for p in (REPO / "configs").glob("*.yaml")}


def test_materialize_rejects_outside_out_root(tmp_path, standins):
    cfg = make_cfg(tmp_path, standins)
    with pytest.raises(mz.MaterializeError):
        mz.materialize(cfg, launch(cfg, tmp_path), repo_root=REPO, out_root="../x")


@pytest.mark.parametrize("opponents", ["ta", "scripted"])
def test_mock_run(tmp_path, standins, out_root, opponents):
    cfg = make_cfg(tmp_path, standins, variants=["B0", "B1"], replicas=1)   # 2 + 3 anchors: 1 market
    plan = launch(cfg, tmp_path)
    res = mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp_path / "runs", out_root=out_root,
                     opponents=opponents)
    run = res["run_dir"]
    for f in ("scores.jsonl", "economy_stats.json", "manifest.json", "config.yaml"):
        assert (run / f).is_file(), f
    for f in ("transcript.jsonl", "agents.jsonl", "events.jsonl"):
        assert list((run / "markets").glob(f"*/{f}")), f
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert man["schema"] == "adlresearch.manifest/1" and man["status"] == "mock"
    assert man["opponents"] == opponents
    assert {(a["variant"], a["replica"]) for a in man["agents"]} == {("B0", 1), ("B1", 1)}
    assert all(a["persona_hash"].startswith("sha256:") and a["lora_hash"].startswith("sha256:")
               for a in man["agents"])
    assert BudgetLedger(tmp_path / "runs").spent() == 0.0   # manifest is ledger-readable


def test_fixture_present_and_consistent():
    man = json.loads((FIXTURE / "manifest.json").read_text(encoding="utf-8"))
    assert man["agents"] and man["status"] == "mock"
    for f in ("scores.jsonl", "economy_stats.json", "config.yaml"):
        assert (FIXTURE / f).is_file()
    assert list((FIXTURE / "markets").glob("*/transcript.jsonl"))
    assert sum(p.stat().st_size for p in FIXTURE.rglob("*") if p.is_file()) < 3_000_000


# ------------------------------------------------------------------ real-run path (ticket 09 gap) --
# The real path is exercised with the engine's --mock-llm flag and no vLLM launch: same code
# (session manifest, heartbeat, engine output detection, resume, GPU-h accumulation), CPU only.

@pytest.fixture
def engine_outs():
    """Engine output folders a test made (all under its own out_root, see isolate_engine_out)."""
    made = []
    yield made
    for d in made:
        shutil.rmtree(REPO / d, ignore_errors=True)


def isolate_engine_out(m) -> str:
    """Point the materialized economy config's output_dir at a folder inside this test's own
    materialized dir (repo-relative, since the manifest stores engine_out relative to the repo),
    so parallel pytest runs never share or delete each other's engine output under results/."""
    rel = m.out_dir.relative_to(REPO).as_posix() + "/engine_out"
    econ = yaml.safe_load(m.economy_path.read_text(encoding="utf-8"))
    if econ.get("output_dir") != rel:
        econ["output_dir"] = rel
        m.economy_path.write_text(yaml.safe_dump(econ, sort_keys=False, allow_unicode=True),
                                  encoding="utf-8")
    return rel


def _real(m, plan, tmp_path, engine_outs, **kw):
    isolate_engine_out(m)
    try:
        return mz.run_real(m, plan, runs_dir=tmp_path / "runs", launch_vllm=False,
                           engine_flags=("--mock-llm",), gpu_model="test-gpu",
                           heartbeat_s=0.05, **kw)
    finally:
        man = mz.read_manifest(tmp_path / "runs" / m.cfg.run_id)
        if man and man.get("engine_out") and man["engine_out"] not in engine_outs:
            engine_outs.append(man["engine_out"])


def test_engine_output_stays_in_the_tests_own_folder(tmp_path, standins, out_root, engine_outs):
    """Regression (2026-12-13): engine output went to the shared repo results/, so parallel
    pytest runs (Stop hook + other sessions) deleted each other's run folders. Each test's
    engine output must sit under its own materialized folder, never under results/."""
    cfg = make_cfg(tmp_path, standins, variants=["B0", "B1"], replicas=1)
    plan = launch(cfg, tmp_path)
    m = mz.materialize(cfg, plan, repo_root=REPO, out_root=out_root)
    run = _real(m, plan, tmp_path, engine_outs)
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert not man["engine_out"].startswith("results/")
    assert (REPO / man["engine_out"]).resolve().is_relative_to(m.out_dir.resolve())


def test_real_run_writes_session_manifest(tmp_path, standins, out_root, engine_outs):
    cfg = make_cfg(tmp_path, standins, variants=["B0", "B1"], replicas=1)
    plan = launch(cfg, tmp_path)
    m = mz.materialize(cfg, plan, repo_root=REPO, out_root=out_root)
    run = _real(m, plan, tmp_path, engine_outs)
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert man["status"] == "completed" and man["mock_llm"] is False
    assert man["engine_out"].startswith(isolate_engine_out(m) + "/run_economy_")
    assert len(man["sessions"]) == 1 and man["sessions"][0]["exit_code"] == 0
    assert man["gpu_h"] == pytest.approx(man["sessions"][0]["gpu_h"]) and man["gpu_h"] > 0
    assert (run / "scores.jsonl").is_file() and list((run / "markets").glob("*/transcript.jsonl"))
    assert BudgetLedger(tmp_path / "runs").spent() == pytest.approx(man["gpu_h"])
    with pytest.raises(mz.MaterializeError, match="already has a manifest"):
        _real(m, plan, tmp_path, engine_outs)
    with pytest.raises(mz.MaterializeError, match="already completed"):
        _real(m, plan, tmp_path, engine_outs, resume=True)


def test_resume_adds_gpu_hours(tmp_path, standins, out_root, engine_outs):
    cfg = make_cfg(tmp_path, standins, variants=["B0", "B1"], replicas=1)
    plan = launch(cfg, tmp_path)
    m = mz.materialize(cfg, plan, repo_root=REPO, out_root=out_root)
    with pytest.raises(mz.MaterializeError, match="no manifest"):
        _real(m, plan, tmp_path, engine_outs, resume=True)
    run = _real(m, plan, tmp_path, engine_outs)
    # simulate a Colab disconnect: last heartbeat said "running" after 1.5 GPU-h
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    man["status"] = "running"
    man["sessions"][0].update(status="running", gpu_h=1.5, exit_code=None)
    man["gpu_h"] = 1.5
    (run / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    assert BudgetLedger(tmp_path / "runs").spent() == pytest.approx(1.5)
    assert BudgetLedger(tmp_path / "runs", exclude_run_ids=(cfg.run_id,)).spent() == 0.0
    _real(m, plan, tmp_path, engine_outs, resume=True)
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert [s["status"] for s in man["sessions"]] == ["lost", "completed"]
    assert man["sessions"][1]["resume"] is True
    assert man["gpu_h"] == pytest.approx(1.5 + man["sessions"][1]["gpu_h"])
    assert BudgetLedger(tmp_path / "runs").spent() == pytest.approx(man["gpu_h"])


def test_resume_restarts_engine_that_never_wrote_its_run_folder(tmp_path, standins, out_root, engine_outs):
    """vLLM failed at startup: the engine folder has only vllm/ logs, so the engine's own
    --resume would refuse; our --resume starts the engine again and keeps the GPU-h."""
    cfg = make_cfg(tmp_path, standins, variants=["B0", "B1"], replicas=1)
    plan = launch(cfg, tmp_path)
    m = mz.materialize(cfg, plan, repo_root=REPO, out_root=out_root)
    stub = isolate_engine_out(m) + "/run_economy_19990101-000000"
    (REPO / stub / "vllm").mkdir(parents=True)
    engine_outs.append(stub)
    run = tmp_path / "runs" / cfg.run_id
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({
        "schema": "adlresearch.manifest/1", "run_id": cfg.run_id, "status": "failed",
        "config_hash": mz.config_hash(cfg), "engine_out": stub, "gpu_h": 0.25,
        "sessions": [{"status": "failed", "gpu_h": 0.25, "exit_code": 2}]}), encoding="utf-8")
    _real(m, plan, tmp_path, engine_outs, resume=True)
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert man["status"] == "completed" and man["engine_out"] != stub
    assert man["gpu_h"] == pytest.approx(0.25 + man["sessions"][-1]["gpu_h"])
    assert (run / "scores.jsonl").is_file()


def test_stop_after_markets_pauses_then_resume_finishes(tmp_path, standins, out_root, engine_outs):
    """R045 go/no-go: pause once 1 market is finished; --resume plays the rest, keeps the GPU-h."""
    cfg = make_cfg(tmp_path, standins, variants=["B0", "B1"], replicas=1)
    plan = launch(cfg, tmp_path)
    m = mz.materialize(cfg, plan, repo_root=REPO, out_root=out_root, repeats=3)
    run = _real(m, plan, tmp_path, engine_outs, stop_after_markets=1, stop_poll_s=0.01)
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert man["status"] == "interrupted"
    assert man["sessions"][0]["stopped_after_markets"] == 1
    done = mz.finished_markets(REPO / man["engine_out"])
    assert 1 <= len(done) < 3 and done[0].startswith("e0_")
    assert not (run / "scores.jsonl").exists()          # nothing copied until the run completes
    _real(m, plan, tmp_path, engine_outs, resume=True)
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert man["status"] == "completed" and len(man["sessions"]) == 2
    assert man["gpu_h"] == pytest.approx(sum(x["gpu_h"] for x in man["sessions"]))
    assert len(mz.finished_markets(run)) == 3


def test_stop_after_markets_must_be_positive(tmp_path, standins, out_root, engine_outs):
    cfg = make_cfg(tmp_path, standins, variants=["B0", "B1"], replicas=1)
    plan = launch(cfg, tmp_path)
    m = mz.materialize(cfg, plan, repo_root=REPO, out_root=out_root)
    with pytest.raises(mz.MaterializeError, match="must be >= 1"):
        _real(m, plan, tmp_path, engine_outs, stop_after_markets=0)
    assert mz.read_manifest(tmp_path / "runs" / cfg.run_id) is None   # refused before any GPU time


def test_cli_dry_run_only_with_real_runs_nothing(tmp_path, standins, out_root, monkeypatch):
    cfg = make_cfg(tmp_path, standins, variants=["B0", "B1"], replicas=1)
    plan = launch(cfg, tmp_path)
    monkeypatch.setattr(mz, "run_real", lambda *a, **k: pytest.fail("real run started"))
    res = mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp_path / "runs", out_root=out_root,
                     mock_run=False, real=True)
    assert res["run_dir"] is None


def test_ta_padding_copies_are_not_extra_anchors(tmp_path, standins, out_root):
    # M1a: 3 B0 sellers + 3 TA = 6 -> 2 markets of 5; the engine pads with a TA copy (_2)
    cfg = make_cfg(tmp_path, standins, variants=["B0"], replicas=3)
    m = mz.materialize(cfg, launch(cfg, tmp_path), repo_root=REPO, out_root=out_root)
    res = mz.dry_run(m, mz.expected_seats(m, students=3))
    assert res["markets"] == 2
