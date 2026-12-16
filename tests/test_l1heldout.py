"""R086 (adlresearch/l1heldout.py): freeze, hash verification, one-shot receipt, recovery rules.

NEVER reads R045b. Every "R045b" directory here is a synthetic copy of tests/fixtures/diag/run (one market,
focal seat B0_t_buyer_p1 with 14 accepted turns) with a manifest whose run_id is R045b and P-AB written into
the recorded system prompts. Expected values were computed in Python before being written here (AGENTS.md #16).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from adlresearch import diag, l1heldout as H
from adlresearch.errors import ConfigError, ResearchError
from adlresearch.replay46 import _gen_seed

REPO = Path(__file__).resolve().parents[1]
FIX = REPO / "tests" / "fixtures" / "diag" / "run"
FIX_FOCAL = 14        # B0_t_buyer_p1: ticks 1..14, all recorded outcome "accepted" (checked with diag.load_contexts)


# ================================================================================== registered numbers ===

def test_registered_numbers_plan_7_6():
    """plan §7.6: 263 focal decisions x {B0, candidate} x k = 2 = 1,052; persona P-AB; R045b only."""
    assert (H.N_FOCAL, H.K, H.ADAPTERS) == (263, 2, ("B0", "CAND"))
    assert H.N_GENERATIONS == 1052 == 263 * 2 * 2
    assert (H.HELDOUT_RUN, H.FOCAL_PREFIX, H.PERSONA) == ("R045b", "B0_", "P-AB")
    assert H.PERSONA_PATH == "personas/diag_p_ab.md"
    assert H.B0_LORA == "agents/example_student/buyer/checkpoint"
    assert (H.INFRA_MAX, H.INFRA_RETRIES, H.SAFETY_PP, H.V_MIN) == (0.01, 2, 0.03, 0.80)
    assert H.FREEZE_PATH == "experiments/R086_freeze.json"


def test_no_candidate_is_hard_coded():
    """User requirement 5: the candidate comes from the freeze file, never from the code."""
    src = (REPO / "adlresearch" / "l1heldout.py").read_text(encoding="utf-8")
    for s in ("cd8ee04d3312b0bcf49d", "4ac4791aa79b90110f91", "R083_buyer_full"):
        assert s not in src


def test_estimate_uses_the_r084_rate():
    """1052 x 1.266 / 1160 = 1.14812... -> 1.148 GPU-h (R084 incl. vLLM start)."""
    assert H.estimate_gpu_h() == round(1052 * 1.266 / 1160, 3) == 1.148


@pytest.mark.skipif(not (REPO / "runs" / "R045a" / "markets").is_dir(), reason="needs runs/R045a")
def test_focal_rule_gives_the_plans_270_on_r045a():
    """The rule R086 applies to R045b, applied to R045a (allowed: R045a is not the held-out), gives the 270
    focal decisions the plan counts (EXPERIMENT_PLAN.md: R045a 270, R045b 263)."""
    ctxs = [c for c in diag.load_contexts(REPO / "runs" / "R045a", state_args="engine")
            if c.agent.startswith(H.FOCAL_PREFIX) and c.recorded.get("outcome") == "accepted"]
    assert len(ctxs) == 270


def test_seed_has_no_adapter():
    assert H.seed_of("R045b:e0_m0/B0_r1_buyer_p1/3", 1) == _gen_seed(0, "P-AB", "R045b:e0_m0/B0_r1_buyer_p1/3", 1)
    tasks = H.plan_tasks(["t1", "t2"])
    assert len(tasks) == 2 * 2 * 2 and ("CAND", "P-AB", "t2", 1) in tasks


# =========================================================================================== fixtures ===

def _repo(tmp: Path) -> Path:
    """A minimal repo: the evaluator files, P-AB, the B0 identity LoRA, a candidate adapter."""
    r = tmp / "repo"
    for f in H.EVALUATOR_FILES + (H.PERSONA_PATH,):
        (r / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / f, r / f)
    shutil.copytree(REPO / H.B0_LORA, r / H.B0_LORA)
    cand = tmp / "cand"
    cand.mkdir()
    (cand / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
    (cand / "adapter_model.safetensors").write_bytes(b"candidate-weights")
    (r / "experiments").mkdir(exist_ok=True)
    return r


def _heldout(tmp: Path, persona: bool = True, run_id: str = "R045b", name: str = "R045b") -> Path:
    src = tmp / "runs_src" / name
    shutil.copytree(FIX, src)
    (src / "manifest.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    if persona:
        text = (REPO / H.PERSONA_PATH).read_text(encoding="utf-8")
        ap = src / "markets" / "m0" / "agents.jsonl"
        rows = [json.loads(x) for x in ap.read_text(encoding="utf-8").splitlines() if x.strip()]
        for a in rows:
            a["system_prompt"] = diag.replace_persona(a["system_prompt"], text)
        ap.write_text("".join(json.dumps(a) + "\n" for a in rows), encoding="utf-8")
    return src


def _freeze(r: Path, tmp: Path) -> dict:
    return H.write_freeze(r, tmp / "cand", label="TEST", decision="deliver TEST", source_run="R999")


# ============================================================================================= freeze ===

def test_freeze_verifies_and_names_what_changed(tmp_path):
    r = _repo(tmp_path)
    fz = _freeze(r, tmp_path)
    assert fz["design"]["n_generations"] == 1052 and fz["commitment"] == H.COMMITMENT
    assert H.verify_freeze(r, fz, tmp_path / "cand") == []
    (r / "adlresearch" / "replay46.py").write_text("# changed\n", encoding="utf-8")
    (tmp_path / "cand" / "adapter_model.safetensors").write_bytes(b"other")
    (r / H.PERSONA_PATH).write_text("other persona\n", encoding="utf-8")
    bad = H.verify_freeze(r, fz, tmp_path / "cand")
    assert any("adlresearch/replay46.py" in b for b in bad)
    assert any("safetensors_sha256" in b for b in bad) and any("dir_sha256" in b for b in bad)
    assert any("P-AB" in b for b in bad)


def test_freeze_hash_ignores_crlf(tmp_path):
    """Lab (LF) and Windows (CRLF) checkouts must give the same evaluator hash (hashing.py normalises)."""
    r = _repo(tmp_path)
    before = H.evaluator_hash(r)["sha256"]
    f = r / "adlresearch" / "l1eval.py"
    f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert H.evaluator_hash(r)["sha256"] == before


def test_freeze_is_written_once(tmp_path):
    r = _repo(tmp_path)
    _freeze(r, tmp_path)
    with pytest.raises(ConfigError, match="written once"):
        _freeze(r, tmp_path)
    runs = tmp_path / "runs"
    H.write_freeze(r, tmp_path / "cand", label="T2", decision="d", replace=True, runs_dir=runs)   # before R086: ok
    H._write_receipt(runs, {"attempts": [], "status": "opened"})
    with pytest.raises(ConfigError, match="cannot be replaced"):
        H.write_freeze(r, tmp_path / "cand", label="T3", decision="d", replace=True, runs_dir=runs)


def test_freeze_needs_label_and_decision(tmp_path):
    r = _repo(tmp_path)
    with pytest.raises(ConfigError):
        H.write_freeze(r, tmp_path / "cand", label="", decision="x")


# ============================================================================================ one-shot ===

FZ = {"candidate": {"dir_sha256": "A"}}


def _rc(status: str, freeze: str = "F1", cand: str = "A") -> dict:
    return {"status": status, "candidate_dir_sha256": cand, "attempts": [{"freeze_sha256": freeze, "resumes": []}]}


def test_one_shot_matrix():
    d = H.one_shot_decision
    assert d(None, "F1", FZ, resume=False, reissue=False) == "new"
    for kw in ({"resume": True, "reissue": False}, {"resume": False, "reissue": True}):
        with pytest.raises(ConfigError):
            d(None, "F1", FZ, **kw)
    with pytest.raises(ConfigError, match="--resume"):
        d(_rc("opened"), "F1", FZ, resume=False, reissue=False)
    assert d(_rc("opened"), "F1", FZ, resume=True, reissue=False) == "resume"
    with pytest.raises(ConfigError, match="freeze changed"):
        d(_rc("opened"), "F2", FZ, resume=True, reissue=False)
    with pytest.raises(ConfigError, match="closed"):
        d(_rc("reported"), "F1", FZ, resume=True, reissue=True)
    for st in ("invalid_withheld", "invalid_count", "invalid_persona"):
        assert d(_rc(st), "F2", FZ, resume=False, reissue=True) == "reissue"
    with pytest.raises(ConfigError, match="same candidate"):
        d(_rc("invalid_withheld", cand="B"), "F2", FZ, resume=False, reissue=True)
    with pytest.raises(ConfigError, match="engineering failure"):
        d(_rc("opened"), "F1", FZ, resume=False, reissue=True)


def test_guard_reads_r045b_only(tmp_path):
    with pytest.raises(ConfigError):
        H.guard_heldout_source(_heldout(tmp_path / "a", name="R045a", run_id="R045a"))
    with pytest.raises(ConfigError):
        H.guard_heldout_source(_heldout(tmp_path / "b", run_id="R045a"))      # dir R045b, manifest R045a
    H.guard_heldout_source(_heldout(tmp_path / "c"))


# ======================================================================================== generations ===

def test_truncated_last_line_is_dropped_but_middle_corruption_stops(tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text('{"a": 1}\n{"a": 2}\n{"a": 3, "b"', encoding="utf-8")
    assert H.read_generations(p, log=lambda _: None) == [{"a": 1}, {"a": 2}]
    p.write_text('{"a": 1}\n{"a"\n{"a": 3}\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="corrupted"):
        H.read_generations(p, log=lambda _: None)


def test_infra_failures_are_retried_at_most_twice():
    """attempt 1 infra -> retry as 2; attempt 3 infra (2 retries used) -> no more."""
    t = ("B0", "P-AB", "x", 0)
    row = lambda att, infra: {"adapter": "B0", "persona": "P-AB", "tid": "x", "k": 0, "attempt": att, "infra": infra}
    assert H.todo_tasks([t], []) == [(t, 1)]
    assert H.todo_tasks([t], [row(1, True)]) == [(t, 2)]
    assert H.todo_tasks([t], [row(1, True), row(2, True)]) == [(t, 3)]
    assert H.todo_tasks([t], [row(1, True), row(2, True), row(3, True)]) == []
    assert H.todo_tasks([t], [row(1, True), row(2, False)]) == []


# ===================================================================================== run (synthetic) ===

def _gen(ctxs_src: Path, same: bool = False, fail_after: int | None = None):
    """B0 repeats the recorded action; CAND waits (or repeats too when ``same``)."""
    ctxs = H.load_focal(ctxs_src)
    calls = [0]

    def g(task, seed):
        calls[0] += 1
        if fail_after is not None and calls[0] > fail_after:
            raise KeyboardInterrupt
        c = ctxs[task[2]]
        if task[0] == "B0" or same:
            tool, args = c.recorded.get("tool"), c.recorded.get("args") or {}
        else:
            tool, args = "wait", {}
        return {"tool": tool, "args": args, "infra": False, "usage": {"output_tokens": 5, "input_tokens": 100},
                "text": ""}

    g.calls = calls
    return g


def _run(r, tmp, src, gen, **kw):
    return H.run(repo=r, runs_dir=tmp / "runs", source=src, adapter=tmp / "cand", vllm_cmd="vllm serve x",
                 budget_gpu_h=99.0, workers=1, gate_fn=lambda cfg: SimpleNamespace(artifacts={}),
                 register_fn=lambda: {"loaded": True}, gen_fn=gen, n_boot=50, expect_focal=FIX_FOCAL,
                 log=lambda _: None, startup_min=0.0, **kw)


def _no_open(monkeypatch):
    def boom(_):
        raise AssertionError("R045b opened")
    monkeypatch.setattr(H, "load_focal", boom)


def test_run_refuses_before_opening_heldout(tmp_path, monkeypatch):
    r, src = _repo(tmp_path), _heldout(tmp_path)
    _no_open(monkeypatch)
    with pytest.raises(ConfigError, match="missing"):                     # no freeze yet
        _run(r, tmp_path, src, None)
    _freeze(r, tmp_path)
    (tmp_path / "cand" / "adapter_model.safetensors").write_bytes(b"swapped")
    with pytest.raises(ConfigError, match="NOT opened"):                  # adapter is not the frozen one
        _run(r, tmp_path, src, None)
    assert H.read_receipt(tmp_path / "runs") is None
    (tmp_path / "cand" / "adapter_model.safetensors").write_bytes(b"candidate-weights")
    with pytest.raises(ResearchError, match="NOT opened"):
        H.run(repo=r, runs_dir=tmp_path / "runs", source=src, adapter=tmp_path / "cand", vllm_cmd="v",
              budget_gpu_h=9, gate_fn=lambda c: None, register_fn=lambda: {"loaded": False}, log=lambda _: None)
    assert H.read_receipt(tmp_path / "runs") is None


def test_run_interrupt_resume_report_then_closed(tmp_path):
    """14 focal x 2 adapters x k 2 = 56 generations; interrupted after 20, resumed, reported, then closed."""
    r, src = _repo(tmp_path), _heldout(tmp_path)
    _freeze(r, tmp_path)
    with pytest.raises(ResearchError, match="--resume"):
        _run(r, tmp_path, src, _gen(src, fail_after=20))
    rc = H.read_receipt(tmp_path / "runs")
    assert rc["status"] == "opened" and len(rc["attempts"]) == 1
    with pytest.raises(ConfigError, match="--resume"):                     # a second opening is refused
        _run(r, tmp_path, src, _gen(src))
    g = _gen(src)
    s = _run(r, tmp_path, src, g, resume=True)
    assert g.calls[0] == 56 - 20
    assert s["metrics_withheld"] is False and s["n_generations"] == 56
    assert s["engineering"]["pass"]
    # CAND always waits: 14 x 2 = 28 generations, 0 purchases, every wait a valid call (V = 1)
    assert (s["levels"]["CAND"]["n_generations"], s["levels"]["CAND"]["n_purchases"], s["levels"]["CAND"]["V"]) == (28, 0, 1.0)
    assert s["levels"]["B0"]["n_generations"] == 28 and set(s["described"]["rules"]) == {"1_D", "2_V", "3_W", "4_R", "5_R_excl_dup"}
    rc = H.read_receipt(tmp_path / "runs")
    assert rc["status"] == "reported" and len(rc["attempts"][0]["resumes"]) == 1
    for kw in ({"resume": True}, {"reissue": True}, {}):
        with pytest.raises(ConfigError, match="closed"):
            _run(r, tmp_path, src, _gen(src), **kw)


def test_engineering_failure_withholds_metrics_and_allows_reissue(tmp_path):
    r, src = _repo(tmp_path), _heldout(tmp_path)
    _freeze(r, tmp_path)
    s = _run(r, tmp_path, src, _gen(src, same=True))                        # adapter "not effective"
    assert s["metrics_withheld"] is True and "levels" not in s
    assert s["engineering"]["failed"] == ["adapter_effective"]
    md = (tmp_path / "runs" / "R086" / "summary.md").read_text(encoding="utf-8")
    assert "指標不計算" in md and "| CAND |" not in md
    assert H.read_receipt(tmp_path / "runs")["status"] == "invalid_withheld"
    s2 = _run(r, tmp_path, src, _gen(src), reissue=True)
    assert s2["metrics_withheld"] is False
    assert (tmp_path / "runs" / "R086" / "generations.attempt1.jsonl").is_file()
    assert len(H.read_receipt(tmp_path / "runs")["attempts"]) == 2


def test_non_p_ab_prompts_stop_before_any_generation(tmp_path):
    r, src = _repo(tmp_path), _heldout(tmp_path, persona=False)
    _freeze(r, tmp_path)
    g = _gen(src)
    with pytest.raises(ResearchError, match="INVALID before any generation"):
        _run(r, tmp_path, src, g)
    assert g.calls[0] == 0
    assert H.read_receipt(tmp_path / "runs")["status"] == "invalid_persona"


def test_wrong_focal_count_stops_before_any_generation(tmp_path):
    r, src = _repo(tmp_path), _heldout(tmp_path)
    _freeze(r, tmp_path)
    g = _gen(src)
    with pytest.raises(ResearchError, match="registered 263"):
        H.run(repo=r, runs_dir=tmp_path / "runs", source=src, adapter=tmp_path / "cand", vllm_cmd="v",
              budget_gpu_h=9, gate_fn=lambda c: SimpleNamespace(artifacts={}), register_fn=lambda: {"loaded": True},
              gen_fn=g, log=lambda _: None)
    assert g.calls[0] == 0
    assert H.read_receipt(tmp_path / "runs")["status"] == "invalid_count"
