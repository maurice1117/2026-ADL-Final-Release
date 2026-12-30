"""R082 Gate 2 (ticket 03 B) pure logic + the L1 entry of sft_run (A7).  CPU only: no torch,
no vLLM; GPU phases are replaced by their JSON outputs."""
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training"))

from sft import gate2_l1 as g  # noqa: E402

from adlresearch import sft_run  # noqa: E402
from adlresearch.budget import BudgetLedger, LabLedger  # noqa: E402
from adlresearch.errors import BudgetExceeded, ResearchError  # noqa: E402

GPU = "NVIDIA GeForce RTX 3090"


# ------------------------------------------------------------------ fake adapter keys ---

def _layer_types():
    """Qwen3.5-4B: full attention every 4th layer (8 of 32), linear attention on the rest."""
    return ["full" if (i + 1) % 4 == 0 else "linear" for i in range(32)]


def _keys(prefix="base_model.model.model.layers"):
    keys = []
    for i, kind in enumerate(_layer_types()):
        mods = ([f"self_attn.{m}" for m in ("q_proj", "k_proj", "v_proj", "o_proj")] if kind == "full"
                else [f"linear_attn.{m}" for m in ("in_proj_qkv", "in_proj_z", "out_proj")])
        mods += [f"mlp.{m}" for m in ("gate_proj", "up_proj", "down_proj")]
        for m in mods:
            keys += [f"{prefix}.{i}.{m}.lora_A.weight", f"{prefix}.{i}.{m}.lora_B.weight"]
    return keys


def test_adapter_structure_counts_200_modules_by_group():
    s = g.adapter_structure(_keys(), {"r": 16})
    assert s["n_modules"] == 200
    assert s["modules_by_group"] == {"full_attn": 32, "linear_attn": 72, "mlp": 96}
    assert s["layers_by_group"] == {"full_attn": 8, "linear_attn": 24, "mlp": 32}
    assert not s["forbidden_keys"] and not s["unnamed_keys"] and not s["incomplete"]


def test_adapter_structure_flags_vision_and_half_modules():
    keys = _keys()[:-1] + ["base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight"]
    s = g.adapter_structure(keys, {"r": 16})
    assert s["n_modules"] == 199 and s["incomplete"] and s["forbidden_keys"] and s["unnamed_keys"]


# ------------------------------------------------------------------ G9 sub-adapters ---

def test_split_adapter_state_zeroes_only_other_groups_lora_B():
    state = {k: [1.0, 2.0] for k in _keys()}
    zeros = lambda v: [0.0] * len(v)  # noqa: E731
    for group in g.GROUPS:
        sub = g.split_adapter_state(state, group, zeros_like=zeros)
        assert set(sub) == set(state)
        for k, v in sub.items():
            if "lora_A" in k or g.module_group(k) == group:
                assert v == [1.0, 2.0], k           # kept
            else:
                assert v == [0.0, 0.0], k           # other group's B removed
        kept_B = [k for k, v in sub.items() if "lora_B" in k and v != [0.0, 0.0]]
        assert kept_B and all(g.module_group(k) == group for k in kept_B)
    with pytest.raises(ValueError):
        g.split_adapter_state(state, "visual", zeros_like=zeros)


def test_module_group():
    assert g.module_group("m.layers.3.self_attn.q_proj.lora_B.weight") == "full_attn"
    assert g.module_group("m.layers.0.linear_attn.out_proj.lora_B.weight") == "linear_attn"
    assert g.module_group("m.layers.0.mlp.down_proj.lora_A.weight") == "mlp"
    assert g.module_group("m.visual.blocks.0.attn.proj") == "other"


# ------------------------------------------------------------------ G8 / G9 / G10 numbers ---

def test_first_token_delta_and_noise_floor():
    a = {1: -0.1, 2: -2.5, 3: -4.0}
    assert g.first_token_delta(a, dict(a)) == 0.0
    assert g.first_token_delta(a, {1: -0.1, 2: -2.4, 3: -4.0}) == pytest.approx(0.1)
    assert g.first_token_delta(a, {1: -0.1, 2: -2.5, 9: -4.0}) == 0.0          # tail swap only
    assert g.first_token_delta(a, {2: -0.1, 1: -2.5}) == math.inf                # greedy token changed
    assert g.first_token_delta({}, a) == math.inf
    base1, base2 = [a, a], [a, {1: -0.1, 2: -2.5000001, 3: -4.0}]
    nf = g.noise_floor(base1, base2)
    assert nf == pytest.approx(1e-7)
    other = [dict(a), {1: -0.2, 2: -2.5, 3: -4.0}]
    assert g.count_differ(base1, other, nf) == 1
    assert g.count_differ(base1, base1, nf) == 0


def test_agreement_rate_and_max_logprob_diff():
    rows = [{"vllm_ids": [1, 2, 3, 4], "hf_argmax": [1, 2, 9, 4],
             "vllm_logprobs": [-0.1, -0.2, -0.3, -0.4], "hf_logprobs": [-0.1, -0.25, -0.3, -0.4]},
            {"vllm_ids": [5, 6], "hf_argmax": [5, 6], "vllm_logprobs": [None, -1.0], "hf_logprobs": [-0.5, -1.5]}]
    a = g.agreement(rows)
    assert a["tokens"] == 6 and a["matches"] == 5
    assert a["rate"] == pytest.approx(5 / 6)
    assert a["max_logprob_diff"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        g.agreement([{"vllm_ids": [1], "hf_argmax": []}])
    assert g.agreement([])["rate"] == 0.0


def test_token_id_parsing():
    assert g.parse_token_id("token_id:151645") == 151645
    with pytest.raises(ValueError):
        g.parse_token_id("Hello")
    entry = {"top_logprobs": [{"token": "token_id:5", "logprob": -0.1}, {"token": "token_id:7", "logprob": -3}]}
    assert g.top_logprob_dict(entry) == {5: -0.1, 7: -3.0}


def test_serve_argv_uses_graded_settings():
    import yaml
    serving = yaml.safe_load((REPO / "configs" / "models.yaml").read_text(encoding="utf-8"))["serving"]["base"]
    argv = g.serve_argv(serving, "/m/Qwen3.5-4B", 8012, "/venv/bin/vllm")
    s = " ".join(argv)
    assert argv[:3] == ["/venv/bin/vllm", "serve", "/m/Qwen3.5-4B"]
    assert f"--max-lora-rank {serving['max_lora_rank']}" in s
    assert f"--max-model-len {serving['max_model_len']}" in s
    assert "--tool-call-parser qwen3_coder" in s and "--enable-lora" in s
    assert all(str(x) in argv for x in serving["extra_args"])


# ------------------------------------------------------------------ GPU-h re-estimate ---

def test_reestimate_r083_from_measured_speed():
    r = g.reestimate_gpu_h(train_tokens=14_870_000, train_tok_s=1360.0, val_tokens=1_100_000,
                           fwd_tok_s=4400.0, r082_h=0.42)
    train_h = 14_870_000 / 1360 / 3600
    val_h = 3 * 1_100_000 / 4400 / 3600
    assert r["estimate_gpu_h"]["R083"] == pytest.approx(train_h + val_h, abs=1e-3)
    assert r["estimate_gpu_h"]["R082"] == 0.42
    assert r["estimate_gpu_h"]["R084"] == 1.5 and r["estimate_gpu_h"]["R085"] == 1.8 and r["estimate_gpu_h"]["R086"] == 1.2
    assert r["total_gpu_h"] == pytest.approx(sum(r["estimate_gpu_h"].values()), abs=1e-3)
    assert r["cap_gpu_h"] == 10.0 and r["stop_at_gpu_h"] == 9.0
    assert r["plan_total_gpu_h"] == pytest.approx(8.2)


def test_reestimate_without_speed_keeps_plan_and_flags_stop_line():
    r = g.reestimate_gpu_h(train_tokens=1, train_tok_s=None, val_tokens=1, fwd_tok_s=None)
    assert r["estimate_gpu_h"]["R083"] == 3.2 and not r["over_stop_line"]
    slow = g.reestimate_gpu_h(train_tokens=14_870_000, train_tok_s=600.0, val_tokens=1_100_000, fwd_tok_s=2000.0)
    assert slow["over_stop_line"]


# ------------------------------------------------------------------ verdict ---

def _hf1(**over):
    d = {
        "G1": {"theory": {"full_attn": 100, "linear_attn": 200, "mlp": 300, "other": 0, "total": 600},
               "actual": {"full_attn": 100, "linear_attn": 200, "mlp": 300}, "actual_total": 600,
               "wrapped_modules": 200},
        "G3": {"samples": [{"id": f"s{i}", "peak_gib": 20.0 + i, "reserved_gib": 20.5 + i, "oom": False}
                           for i in range(3)],
               "max_peak_gib": 22.0, "budget_gib": 23.0},
        "G4": {"rel_err": 1e-3},
        "G5_ref": {"loss": 1.0, "opt_step": 3.0, "sched_last_epoch": 3, "lr": 5e-5, "rng_before": "abc"},
        "G6": {"steps": 20, "losses": [1.0] * 20, "tok_per_s": 1400.0},
        "G7a": {"max_abs_diff": 0.0, "fwd_tok_s": 4000.0},
        "G7b": {"max_abs_diff": 0.3},
    }
    d.update(over)
    return d


def _g2(**over):
    s = g.adapter_structure(_keys(), {"r": 16})
    d = {"structure": s, "tensor_rank": 16, "adapter_check_ok": True, "adapter_check_errors": [],
         "official_errors": []}
    d.update(over)
    return d


def _vl(**over):
    d = {"G8": {"loaded": True, "noise_floor": 0.0, "n": 8, "n_differ": 8},
         "G9": {"noise_floor": 0.0, "n": 8, "groups": {grp: {"loaded": True, "smoke_B_max": 0.01, "n_differ": 3}
                                                       for grp in g.GROUPS}},
         "G11": {"n": 8, "parsed": 8}}
    d.update(over)
    return d


def _hf2(**over):
    d = {"G5": {"loss": 1.005, "opt_step": 3.0, "sched_last_epoch": 3, "lr": 5e-5, "rng_before": "abc"},
         "G10": {"tokens": 400, "matches": 396, "rate": 0.99, "max_logprob_diff": 0.05}}
    d.update(over)
    return d


def test_all_pass():
    checks = g.judge(_hf1(), _g2(), _vl(), _hf2())
    assert list(checks) == [f"G{i}" for i in range(1, 12)]
    assert {k: c["status"] for k, c in checks.items()} == {f"G{i}": "PASS" for i in range(1, 12)}
    assert g.overall(checks) == "PASS"


@pytest.mark.parametrize("name,args", [
    ("G1", dict(hf1=_hf1(G1={**_hf1()["G1"], "actual": {"full_attn": 100, "linear_attn": 0, "mlp": 300},
                              "actual_total": 400}))),
    ("G1", dict(hf1=_hf1(G1={**_hf1()["G1"], "theory": {"total": 0}, "actual": {}, "actual_total": 0}))),
    ("G2", dict(g2=_g2(tensor_rank=32))),
    ("G2", dict(g2=_g2(official_errors=["buyer/checkpoint: adapts the vision encoder"]))),
    ("G2", dict(g2=None)),
    ("G3", dict(hf1=_hf1(G3={"samples": [{"peak_gib": 20}, {"peak_gib": 23.0}, {"peak_gib": 21}], "max_peak_gib": 23.0}))),
    ("G3", dict(hf1=_hf1(G3={"samples": [{"oom": True, "peak_gib": None}, {"peak_gib": 20}, {"peak_gib": 20}],
                             "max_peak_gib": 20}))),
    ("G4", dict(hf1=_hf1(G4={"rel_err": 0.03}))),
    ("G5", dict(hf2=_hf2(G5={**_hf2()["G5"], "loss": 1.05}))),
    ("G5", dict(hf2=_hf2(G5={**_hf2()["G5"], "rng_before": "zzz"}))),
    ("G5", dict(hf2=_hf2(G5={**_hf2()["G5"], "opt_step": 2.0}))),
    ("G6", dict(hf1=_hf1(G6={"steps": 20, "losses": [1.0] * 19 + [float("nan")]}))),
    ("G6", dict(hf1=_hf1(G6={"steps": 15, "losses": [1.0] * 15, "slowdown": "step 15: step speed 189 tok/s"}))),
    # R082: allocated 22.36 < 23 but reserved 24.47 GiB > what the card could hold -> WSL spill
    ("G3", dict(hf1=_hf1(G3={"samples": [{"peak_gib": 22.1, "reserved_gib": 24.2}, {"peak_gib": 22.4, "reserved_gib": 24.5},
                                         {"peak_gib": 22.3, "reserved_gib": 24.3}], "max_peak_gib": 22.4,
                             "budget_gib": 22.6}))),
    ("G3", dict(hf1=_hf1(G3={**_hf1()["G3"], "budget_gib": None}))),
    ("G7", dict(hf1=_hf1(G7a={"max_abs_diff": 1e-6}))),
    ("G7", dict(hf1=_hf1(G7b={"max_abs_diff": 0.0}))),
    ("G8", dict(vl=_vl(G8={"loaded": True, "noise_floor": 0.0, "n": 8, "n_differ": 0}))),
    ("G8", dict(vl=_vl(G8={"loaded": True, "noise_floor": math.inf, "n": 8, "n_differ": 0}))),
    ("G9", dict(vl=_vl(G9={"noise_floor": 0.0, "n": 8, "groups": {
        "full_attn": {"n_differ": 2, "smoke_B_max": 0.1}, "linear_attn": {"n_differ": 0, "smoke_B_max": 0.1},
        "mlp": {"n_differ": 2, "smoke_B_max": 0.1}}}))),
    ("G9", dict(vl=_vl(G9={"noise_floor": 0.0, "n": 8, "groups": {
        "full_attn": {"n_differ": 2, "smoke_B_max": 0.1}, "linear_attn": {"n_differ": 1, "smoke_B_max": 0.0},
        "mlp": {"n_differ": 2, "smoke_B_max": 0.1}}}))),
    ("G10", dict(hf2=_hf2(G10={"tokens": 100, "matches": 94, "rate": 0.94, "max_logprob_diff": 0.1}))),
    ("G11", dict(vl=_vl(G11={"n": 8, "parsed": 7}))),
])
def test_each_failure_is_invalid(name, args):
    kw = {"hf1": _hf1(), "g2": _g2(), "vl": _vl(), "hf2": _hf2(), **args}
    checks = g.judge(kw["hf1"], kw["g2"], kw["vl"], kw["hf2"])
    assert checks[name]["status"] == "INVALID"
    assert g.overall(checks) == "INVALID"
    assert [k for k, c in checks.items() if c["status"] == "INVALID"] == [name]


def test_g10_threshold_is_inclusive_095():
    checks = g.judge(_hf1(), _g2(), _vl(), _hf2(G10={"tokens": 100, "matches": 95, "rate": 0.95, "max_logprob_diff": 0}))
    assert checks["G10"]["status"] == "PASS"


def test_missing_phases_and_errors_are_invalid():
    checks = g.judge(None, None, None, None)
    assert all(c["status"] == "INVALID" for c in checks.values()) and len(checks) == 11
    checks = g.judge(_hf1(G4={"error": "CUDA OOM"}), _g2(), {"_error": "vllm exited early"}, _hf2())
    assert checks["G4"]["status"] == "INVALID" and "CUDA OOM" in checks["G4"]["reason"]
    assert all(checks[k]["status"] == "INVALID" for k in ("G8", "G9", "G11"))
    assert checks["G1"]["status"] == "PASS"


def test_g3_oom_lists_alternatives_and_md_shows_them():
    hf1 = _hf1(G3={"samples": [{"oom": True, "peak_gib": None}] * 3, "max_peak_gib": None})
    checks = g.judge(hf1, _g2(), _vl(), _hf2())
    assert checks["G3"]["values"]["alternatives"] == g.OOM_ALTERNATIVES
    md = g.render_md({"verdict": g.overall(checks), "checks": checks,
                      "reestimate": g.reestimate_gpu_h(train_tokens=1, train_tok_s=None, val_tokens=1, fwd_tok_s=None)})
    assert "**判定：INVALID**" in md and "不自動降低 max_len" in md and "| R083 |" in md


def test_g2_on_a_written_adapter(tmp_path):
    """check_g2 reads a real safetensors header (zero-size tensors are enough)."""
    adapter = tmp_path / "smoke_adapter"
    adapter.mkdir()
    header = {}
    off = 0
    for k in _keys():
        shape = [16, 8] if "lora_A" in k else [8, 16]
        header[k] = {"dtype": "F32", "shape": shape, "data_offsets": [off, off + 4 * 128]}
        off += 4 * 128
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    (adapter / "adapter_model.safetensors").write_bytes(len(blob).to_bytes(8, "little") + blob + b"\0" * off)
    (adapter / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 16, "lora_alpha": 32, "base_model_name_or_path": "Qwen/Qwen3.5-4B",
        "target_modules": r"model\.layers\.\d+\.(self_attn|linear_attn|mlp)\..*"}), encoding="utf-8")
    d = g.check_g2(adapter)
    assert "error" not in d, d
    assert d["structure"]["n_modules"] == 200 and d["tensor_rank"] == 16
    assert d["adapter_check_ok"] and d["official_errors"] == []
    checks = g.judge(_hf1(), d, _vl(), _hf2())
    assert checks["G2"]["status"] == "PASS"


# ------------------------------------------------------------------ orchestration without GPU ---

def test_orchestrate_reuses_phase_json_and_writes_report(tmp_path, monkeypatch):
    out, work = tmp_path / "R082", tmp_path / "work"
    out.mkdir()
    (out / "hf1.json").write_text(json.dumps({**_hf1(), "plan": {"planned_tokens": 14_870_000}}))
    (out / "vllm.json").write_text(json.dumps(_vl()))
    (out / "hf2.json").write_text(json.dumps(_hf2()))
    monkeypatch.setattr(g, "check_g2", lambda p: _g2())
    (out / "smoke_adapter").mkdir()
    (out / "smoke_adapter" / "adapter_model.safetensors").write_bytes(b"x")
    rc = g.main(["--samples-dir", str(tmp_path / "missing"), "--model-dir", "m", "--out", str(out),
                 "--work-dir", str(work), "--phases", ""])
    assert rc == 0
    rep = json.loads((out / "gate2.json").read_text(encoding="utf-8"))
    assert rep["verdict"] == "PASS" and rep["run_id"] == "R082" and rep["milestone"] == "L1"
    assert rep["reestimate"]["estimate_gpu_h"]["R083"] != 3.2      # recomputed from G6 tok/s
    assert "PASS" in (out / "gate2.md").read_text(encoding="utf-8")

    (out / "hf2.json").write_text(json.dumps(_hf2(G10={"tokens": 10, "matches": 9, "rate": 0.9, "max_logprob_diff": 0})))
    assert g.main(["--samples-dir", "x", "--model-dir", "m", "--out", str(out), "--work-dir", str(work),
                   "--phases", ""]) == 1
    assert json.loads((out / "gate2.json").read_text(encoding="utf-8"))["verdict"] == "INVALID"


# ------------------------------------------------------------------ A7: sft_run L1 ---

def _l1(tmp_path, mode="gate", **kw):
    return sft_run.run_l1(mode, repo=tmp_path, cache_dir=tmp_path / "cache", work_dir=tmp_path / "work",
                          runs_dir=tmp_path / "runs", declared_gpu_h=kw.pop("declared_gpu_h", 1.0),
                          steps=kw.pop("steps", ()), heartbeat_s=3600, **kw)


def _caps(tmp_path, text):
    (tmp_path / "experiments").mkdir(exist_ok=True)
    (tmp_path / "experiments" / "lab_caps.yaml").write_text(text, encoding="utf-8")


def test_l1_refused_without_l1_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: GPU)
    with pytest.raises(BudgetExceeded, match="no lab-3090 cap for milestone 'L1'"):
        _l1(tmp_path)                                     # no caps file at all
    _caps(tmp_path, "milestones:\n  M4-main: 16.0\n")
    with pytest.raises(BudgetExceeded, match="'L1'"):
        _l1(tmp_path)                                     # caps file without L1
    assert not (tmp_path / "runs" / "R082" / "manifest.json").exists()   # refused before any manifest


def test_l1_gate_runs_as_r082_in_the_l1_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: GPU)
    _caps(tmp_path, "milestones:\n  L1: 10.0\n")
    run_dir = _l1(tmp_path)
    m = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert run_dir.name == "R082" and m["run_id"] == "R082" and m["milestone"] == "L1"
    assert m["status"] == "completed" and m["role"] == "buyer" and m["mode"] == "gate"
    led = LabLedger(tmp_path / "runs", "L1", tmp_path / "experiments" / "lab_caps.yaml")
    assert led.spent() == pytest.approx(m["gpu_h"])
    assert BudgetLedger(tmp_path / "runs").spent() == 0.0             # not the Colab ledger
    with pytest.raises(ResearchError, match="already completed"):
        _l1(tmp_path)


def test_l1_declared_over_cap_and_full_needs_approval(tmp_path, monkeypatch):
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: GPU)
    _caps(tmp_path, "milestones:\n  L1: 10.0\n")
    with pytest.raises(BudgetExceeded):
        _l1(tmp_path, declared_gpu_h=10.5)
    with pytest.raises(ResearchError, match="approved-full"):
        _l1(tmp_path, mode="full", declared_gpu_h=3.5, l1_config="offload")
    run_dir = _l1(tmp_path, mode="full", declared_gpu_h=3.5, approved_full=True, l1_config="offload")
    assert run_dir.name == "R083"
    assert json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["run_id"] == "R083"


def test_l1_refuses_non_lab_gpu(tmp_path, monkeypatch):
    _caps(tmp_path, "milestones:\n  L1: 10.0\n")
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: "NVIDIA A100-SXM4-40GB")
    with pytest.raises(ResearchError, match="lab RTX 3090"):
        _l1(tmp_path)


def test_l1_gate_step_calls_gate2_and_records_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: GPU)
    _caps(tmp_path, "milestones:\n  L1: 10.0\n")
    seen = []

    def fake_sh(argv, cwd, log):
        seen.append([str(a) for a in argv])
        if "sft.gate2_l1" in seen[-1]:
            out = Path(seen[-1][seen[-1].index("--out") + 1])
            (out / "gate2.json").write_text(json.dumps({"verdict": "INVALID", "checks": {"G3": {"status": "INVALID"}},
                                                        "reestimate": {"total_gpu_h": 8.4}}))
            raise sft_run.StepFailed("gate2 exit 1")
    monkeypatch.setattr(sft_run, "_sh", fake_sh)
    with pytest.raises(sft_run.StepFailed):
        _l1(tmp_path, steps=("download", "gate2"))
    assert seen[0][-1] == "--skip-data"                         # L1 needs only the model
    gate = seen[1]
    assert gate[1:3] == ["-m", "sft.gate2_l1"]
    assert gate[gate.index("--samples-dir") + 1] == str(tmp_path / "runs" / "R081")
    assert gate[gate.index("--config") + 1].endswith("sft_l1.json")
    m = json.loads((tmp_path / "runs" / "R082" / "manifest.json").read_text(encoding="utf-8"))
    assert m["status"] == "failed" and m["gate2"]["verdict"] == "INVALID" and m["gate2"]["checks"] == {"G3": "INVALID"}


def test_l1_cli(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(sft_run, "run_l1", lambda mode, **k: seen.update(mode=mode, **k) or tmp_path)
    base = ["--cache-dir", str(tmp_path), "--work-dir", str(tmp_path)]
    assert sft_run.main(["--milestone", "L1", "--mode", "gate", *base]) == 0
    assert seen["mode"] == "gate" and seen["declared_gpu_h"] == 1.0
    with pytest.raises(SystemExit):
        sft_run.main(["--milestone", "L1", "--mode", "full", *base])            # needs --declared-gpu-h
    with pytest.raises(SystemExit):
        sft_run.main(["--milestone", "L1", "--role", "seller", "--mode", "gate", *base])
    with pytest.raises(SystemExit):
        sft_run.main(["--milestone", "L1", "--mode", "smoke", *base])
    with pytest.raises(SystemExit):
        sft_run.main(["--mode", "gate", "--role", "buyer", *base])               # gate is L1-only
    with pytest.raises(SystemExit):
        sft_run.main(["--mode", "smoke", *base])                                 # role still required


# ------------------------------------------------------------------ R082 lessons: G3 budget, G6 guard, --scope hf1 ---

def test_g3_reserved_margin_is_inclusive():
    # budget 23.0 - margin 0.25 = 22.75: reserved 22.75 passes, 22.76 does not
    rows = [{"peak_gib": 20.0, "reserved_gib": 22.75, "oom": False}] * 3
    ok = g.judge(_hf1(G3={"samples": rows, "max_peak_gib": 20.0, "budget_gib": 23.0}), _g2(), _vl(), _hf2())
    assert ok["G3"]["status"] == "PASS"
    rows = [{"peak_gib": 20.0, "reserved_gib": 22.76, "oom": False}] * 3
    bad = g.judge(_hf1(G3={"samples": rows, "max_peak_gib": 20.0, "budget_gib": 23.0}), _g2(), _vl(), _hf2())
    assert bad["G3"]["status"] == "INVALID" and "spill" in bad["G3"]["reason"]


def test_scope_hf1_keeps_only_hf1_checks():
    checks = g.scoped(g.judge(_hf1(), None, None, None), "hf1")
    assert list(checks) == list(g.HF1_CHECKS)
    assert g.overall(checks) == "PASS"
    assert len(g.scoped(g.judge(_hf1(), None, None, None), "all")) == 11


def test_recheck_run_writes_r082b_report(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    out, work = tmp_path / "R082b", tmp_path / "work"
    out.mkdir()
    hf1 = json.dumps({**_hf1(), "plan": {"planned_tokens": 14_870_000}})
    monkeypatch.setattr(g, "_child", lambda args, ph: (out / f"{ph}.json").write_text(hf1) and 0)   # fake hf1 run
    rc = g.main(["--samples-dir", "x", "--model-dir", "m", "--out", str(out), "--work-dir", str(work),
                 "--phases", "hf1", "--scope", "hf1", "--run-id", "R082b"])
    rep = json.loads((out / "gate2.json").read_text(encoding="utf-8"))
    assert rc == 0 and rep["run_id"] == "R082b" and rep["scope"] == "hf1" and list(rep["checks"]) == list(g.HF1_CHECKS)
    assert (out / "gate2.md").read_text(encoding="utf-8").startswith("# R082b Gate 2")
    import os
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    with pytest.raises(SystemExit):
        g.main(["--samples-dir", "x", "--model-dir", "m", "--out", str(out), "--work-dir", str(work),
                "--scope", "hf1"])                                  # scope hf1 needs --phases hf1


def test_l1_recheck_runs_hf1_only_as_r082b(tmp_path, monkeypatch):
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: GPU)
    _caps(tmp_path, "milestones:\n  L1: 12.0\n")
    seen = []

    def fake_sh(argv, cwd, log):
        seen.append([str(a) for a in argv])
        if "sft.gate2_l1" in seen[-1]:
            out = Path(seen[-1][seen[-1].index("--out") + 1])
            (out / "gate2.json").write_text(json.dumps({"verdict": "PASS", "checks": {"G3": {"status": "PASS"}},
                                                        "reestimate": {"total_gpu_h": 8.9}}))
    monkeypatch.setattr(sft_run, "_sh", fake_sh)
    run_dir = _l1(tmp_path, mode="recheck", declared_gpu_h=0.6, steps=("gate2",))
    gate = seen[0]
    assert run_dir.name == "R082b"
    assert gate[gate.index("--phases") + 1] == "hf1" and gate[gate.index("--scope") + 1] == "hf1"
    assert gate[gate.index("--run-id") + 1] == "R082b" and gate[gate.index("--out") + 1] == str(run_dir)
    m = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m["run_id"] == "R082b" and m["mode"] == "recheck" and m["status"] == "completed"
    assert m["gate2"]["verdict"] == "PASS"


def test_l1_probe_runs_mem_probe_as_r082m(tmp_path, monkeypatch):
    """E1 (refine-logs/L1_MEMORY_E0_REPORT.md §4): --mode probe = R082m, default 0.15 GPU-h."""
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: GPU)
    _caps(tmp_path, "milestones:\n  L1: 12.0\n")
    seen = []

    def fake_sh(argv, cwd, log):
        seen.append([str(a) for a in argv])
        if "sft.mem_probe" in seen[-1]:
            out = Path(seen[-1][seen[-1].index("--out") + 1])
            (out / "mem_probe.json").write_text(json.dumps({"chosen": "offload",
                                                            "judged": {"offload": {"status": "PASS"}}}))
    monkeypatch.setattr(sft_run, "_sh", fake_sh)
    assert sft_run.L1_RUN_IDS["probe"] == "R082m" and sft_run.L1_DEFAULT_DECLARED["probe"] == 0.15
    run_dir = _l1(tmp_path, mode="probe", declared_gpu_h=0.15, steps=("probe",))
    probe = seen[0]
    assert run_dir.name == "R082m" and "sft.mem_probe" in probe and probe[probe.index("--out") + 1] == str(run_dir)
    m = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m["run_id"] == "R082m" and m["mode"] == "probe" and m["phase"] == "probe" and m["status"] == "completed"
    assert m["mem_probe"] == {"chosen": "offload", "judged": {"offload": "PASS"}}
    with pytest.raises(SystemExit):
        sft_run.main(["--mode", "probe", "--role", "buyer", "--cache-dir", "c", "--work-dir", "w"])  # L1 only


def _fake_gate2(seen):
    def fake_sh(argv, cwd, log):
        seen.append([str(a) for a in argv])
        if "sft.gate2_l1" in seen[-1]:
            out = Path(seen[-1][seen[-1].index("--out") + 1])
            (out / "gate2.json").write_text(json.dumps({"verdict": "PASS", "checks": {"G3": {"status": "PASS"}},
                                                        "reestimate": {"total_gpu_h": 8.9}}))
    return fake_sh


@pytest.mark.parametrize("which", ["offload", "tiled"])
def test_l1_recheck_mem_runs_hf1_only_as_r082c_with_chosen_config(tmp_path, monkeypatch, which):
    """R082c (not approved yet): R082b's hf1-only recheck, but with the 22 GiB memory config the
    user picks after R082m.  Gate thresholds stay those of R082/R082b."""
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: GPU)
    _caps(tmp_path, "milestones:\n  L1: 12.0\n")
    seen = []
    monkeypatch.setattr(sft_run, "_sh", _fake_gate2(seen))
    assert sft_run.L1_RUN_IDS["recheck_mem"] == "R082c" and sft_run.L1_DEFAULT_DECLARED["recheck_mem"] == 0.3
    assert sft_run.L1_CONFIGS == {"offload": "sft_l1_offload.json", "tiled": "sft_l1_tiled.json"}
    run_dir = _l1(tmp_path, mode="recheck_mem", declared_gpu_h=0.3, steps=("gate2",), l1_config=which)
    gate = seen[0]
    assert run_dir.name == "R082c" and "sft.gate2_l1" in gate
    assert gate[gate.index("--phases") + 1] == "hf1" and gate[gate.index("--scope") + 1] == "hf1"
    assert gate[gate.index("--run-id") + 1] == "R082c" and gate[gate.index("--out") + 1] == str(run_dir)
    cfg = tmp_path / "training" / "configs" / f"sft_l1_{which}.json"
    assert gate[gate.index("--config") + 1] == str(cfg)
    m = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m["run_id"] == "R082c" and m["mode"] == "recheck_mem" and m["phase"] == "gate2"
    assert m["status"] == "completed" and m["milestone"] == "L1"
    assert m["inputs"]["config"] == str(cfg) and m["inputs"]["l1_config"] == which
    assert m["gate2"]["verdict"] == "PASS"
    # G3 thresholds are the registered ones (plan / ticket 03), not relaxed for R082c
    assert (g.MEM_LIMIT_GIB, g.RESERVE_MARGIN_GIB, g.HF1_CHECKS) == (23.0, 0.25, ("G1", "G3", "G4", "G6", "G7"))
    # the referenced configs exist in this repo
    assert (REPO / "training" / "configs" / sft_run.L1_CONFIGS[which]).exists()


def test_l1_recheck_mem_needs_l1_config_and_other_modes_refuse_it(tmp_path, monkeypatch):
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: GPU)
    _caps(tmp_path, "milestones:\n  L1: 12.0\n")
    with pytest.raises(ResearchError, match="needs --l1-config"):
        _l1(tmp_path, mode="recheck_mem", declared_gpu_h=0.3, steps=("gate2",))
    with pytest.raises(ResearchError, match="needs --l1-config"):
        _l1(tmp_path, mode="recheck_mem", declared_gpu_h=0.3, steps=("gate2",), l1_config="both")
    assert not (tmp_path / "runs" / "R082c" / "manifest.json").exists()     # refused before any manifest
    with pytest.raises(ResearchError, match="only for --mode recheck_mem / full"):
        _l1(tmp_path, mode="recheck", declared_gpu_h=0.6, steps=("gate2",), l1_config="offload")
    # recheck (R082b) and the other modes keep sft_l1.json
    seen = []
    monkeypatch.setattr(sft_run, "_sh", _fake_gate2(seen))
    _l1(tmp_path, mode="recheck", declared_gpu_h=0.6, steps=("gate2",))
    assert seen[0][seen[0].index("--config") + 1] == str(tmp_path / "training" / "configs" / "sft_l1.json")


def test_l1_cli_recheck_mem(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(sft_run, "run_l1", lambda mode, **k: seen.update(mode=mode, **k) or tmp_path)
    base = ["--cache-dir", str(tmp_path), "--work-dir", str(tmp_path)]
    assert sft_run.main(["--milestone", "L1", "--mode", "recheck_mem", "--l1-config", "tiled", *base]) == 0
    assert seen["mode"] == "recheck_mem" and seen["l1_config"] == "tiled" and seen["declared_gpu_h"] == 0.3
    assert sft_run.main(["--milestone", "L1", "--mode", "gate", *base]) == 0
    assert seen["l1_config"] is None                                             # other modes unchanged
    for bad in (["--milestone", "L1", "--mode", "recheck_mem", *base],           # --l1-config missing
                ["--milestone", "L1", "--mode", "recheck_mem", "--l1-config", "both", *base],
                ["--milestone", "L1", "--mode", "recheck", "--l1-config", "offload", *base],
                ["--mode", "recheck_mem", "--role", "buyer", "--l1-config", "offload", *base],   # L1 only
                ["--mode", "smoke", "--role", "buyer", "--l1-config", "offload", *base]):
        with pytest.raises(SystemExit):
            sft_run.main(bad)


def test_l1_full_r083_needs_l1_config_and_trains_with_it(tmp_path, monkeypatch):
    """R083 must name its memory config: plain sft_l1.json exceeded the 22 GiB budget (R082b G3
    INVALID), the offload config passed R082c (refine-logs/L1_MEMORY_E0_REPORT.md §11)."""
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: GPU)
    _caps(tmp_path, "milestones:\n  L1: 12.0\n")
    # R088 (plan §7.7), R093 (plan §7.8) and R110 (plan BUYER_Q) = the R083 recipe on another dataset
    assert sft_run.L1_CONFIG_MODES == ("recheck_mem", "full", "relabel", "dagger", "quality")
    with pytest.raises(ResearchError, match="needs --l1-config"):
        _l1(tmp_path, mode="full", declared_gpu_h=3.5, approved_full=True)
    assert not (tmp_path / "runs" / "R083" / "manifest.json").exists()      # refused before any manifest
    seen = []

    def fake_sh(argv, cwd, log):
        seen.append([str(a) for a in argv])
    monkeypatch.setattr(sft_run, "_sh", fake_sh)
    with pytest.raises(FileNotFoundError):        # no metadata.json from the fake trainer; the call is what we check
        _l1(tmp_path, mode="full", declared_gpu_h=3.5, approved_full=True, l1_config="offload", steps=("train",))
    train = seen[0]
    assert train[1:3] == ["-m", "sft.train"]
    assert train[train.index("--config") + 1] == str(tmp_path / "training" / "configs" / "sft_l1_offload.json")
    m = json.loads((tmp_path / "runs" / "R083" / "manifest.json").read_text(encoding="utf-8"))
    assert m["inputs"]["l1_config"] == "offload" and m["inputs"]["config"].endswith("sft_l1_offload.json")


def test_l1_cli_full_needs_l1_config(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(sft_run, "run_l1", lambda mode, **k: seen.update(mode=mode, **k) or tmp_path)
    base = ["--cache-dir", str(tmp_path), "--work-dir", str(tmp_path)]
    with pytest.raises(SystemExit):
        sft_run.main(["--milestone", "L1", "--mode", "full", "--approved-full", "--declared-gpu-h", "3.5", *base])
    assert sft_run.main(["--milestone", "L1", "--mode", "full", "--l1-config", "offload", "--approved-full",
                         "--declared-gpu-h", "3.5", *base]) == 0
    assert seen["mode"] == "full" and seen["l1_config"] == "offload" and seen["declared_gpu_h"] == 3.5



def _r088d(tmp_path, verdict="PASS", run_id="R088D", dirname="R088D"):
    """A minimal dataset dir: quality.json with the files' real hashes (hash_file) and the given G-B verdict."""
    from adlresearch.hashing import hash_file
    d = tmp_path / "runs" / dirname
    d.mkdir(parents=True, exist_ok=True)
    files = {}
    for n in ("train", "val"):
        (d / f"{n}.jsonl.gz").write_bytes(n.encode())
        files[n] = {"sha256": hash_file(d / f"{n}.jsonl.gz"), "bytes": 5}
    (d / "quality.json").write_text(json.dumps({"run_id": run_id, "label_rule": "avoid_contested",
                                                "gate": {"verdict": verdict}, "files": files}), encoding="utf-8")
    return d


def test_l1_relabel_r088_trains_on_a_passed_r088d(tmp_path, monkeypatch):
    """R088 (plan §7.7) = R083's recipe on runs/R088D; refused unless R088D's G-B is PASS with unchanged files."""
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: GPU)
    _caps(tmp_path, "milestones:\n  L1: 25.0\n")
    assert sft_run.L1_RUN_IDS["relabel"] == "R088" and sft_run.L1_STEPS["relabel"] == sft_run.L1_STEPS["full"]
    kw = dict(mode="relabel", declared_gpu_h=3.6, l1_config="offload")
    with pytest.raises(ResearchError, match="approved-full"):
        _l1(tmp_path, **kw)
    with pytest.raises(ResearchError, match="no quality.json"):
        _l1(tmp_path, approved_full=True, **kw)
    _r088d(tmp_path, verdict="PENDING")
    with pytest.raises(ResearchError, match="not PASS"):
        _l1(tmp_path, approved_full=True, **kw)
    _r088d(tmp_path, run_id="R081")
    with pytest.raises(ResearchError, match="expected R088D"):
        _l1(tmp_path, approved_full=True, **kw)
    d = _r088d(tmp_path)
    (d / "train.jsonl.gz").write_bytes(b"changed")
    with pytest.raises(ResearchError, match="G-B's"):
        _l1(tmp_path, approved_full=True, **kw)
    assert not (tmp_path / "runs" / "R088" / "manifest.json").exists()      # all refused before any manifest
    _r088d(tmp_path)
    seen = []
    monkeypatch.setattr(sft_run, "_sh", lambda argv, cwd, log: seen.append([str(a) for a in argv]))
    with pytest.raises(FileNotFoundError):        # the fake trainer writes no metadata.json
        _l1(tmp_path, approved_full=True, steps=("train",), **kw)
    train = seen[0]
    assert train[train.index("--samples-dir") + 1] == str(tmp_path / "runs" / "R088D")
    assert train[train.index("--config") + 1] == str(tmp_path / "training" / "configs" / "sft_l1_offload.json")
    assert train[train.index("--out") + 1] == str(tmp_path / "work" / "sft" / "R088_buyer_full")
    m = json.loads((tmp_path / "runs" / "R088" / "manifest.json").read_text(encoding="utf-8"))
    assert m["run_id"] == "R088" and m["mode"] == "relabel" and m["inputs"]["dataset"]["run_id"] == "R088D"
    assert m["outputs"]["ckpt_dir"].endswith("R088_buyer_full")


def test_l1_cli_relabel_needs_declared_and_l1_config(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(sft_run, "run_l1", lambda mode, **k: seen.update(mode=mode, **k) or tmp_path)
    base = ["--cache-dir", str(tmp_path), "--work-dir", str(tmp_path)]
    with pytest.raises(SystemExit):
        sft_run.main(["--milestone", "L1", "--mode", "relabel", "--l1-config", "offload", "--approved-full", *base])
    with pytest.raises(SystemExit):
        sft_run.main(["--milestone", "L1", "--mode", "relabel", "--approved-full", "--declared-gpu-h", "3.6", *base])
    with pytest.raises(SystemExit):
        sft_run.main(["--role", "buyer", "--mode", "relabel", "--declared-gpu-h", "3.6", *base])
    assert sft_run.main(["--milestone", "L1", "--mode", "relabel", "--l1-config", "offload", "--approved-full",
                         "--declared-gpu-h", "3.6", *base]) == 0
    assert seen["mode"] == "relabel" and seen["l1_config"] == "offload" and seen["declared_gpu_h"] == 3.6


def test_l1_dagger_r093_trains_on_a_passed_r092(tmp_path, monkeypatch):
    """R093 (plan §7.8) = the R088 recipe on runs/R092 (R088D + R088's own E7 contexts); refused unless R092's
    G-B is PASS with unchanged files; a dataset that is not R092 (e.g. R088D) is refused."""
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: GPU)
    _caps(tmp_path, "milestones:\n  L1: 33.0\n")
    assert sft_run.L1_RUN_IDS["dagger"] == "R093" and sft_run.L1_SAMPLES["dagger"] == "R092"
    assert sft_run.L1_STEPS["dagger"] == sft_run.L1_STEPS["relabel"] and "dagger" in sft_run.L1_TRAIN_MODES
    kw = dict(mode="dagger", declared_gpu_h=5.0, l1_config="offload")
    with pytest.raises(ResearchError, match="approved-full"):
        _l1(tmp_path, **kw)
    _r088d(tmp_path, dirname="R092", verdict="STOP", run_id="R092")
    with pytest.raises(ResearchError, match="not PASS"):
        _l1(tmp_path, approved_full=True, **kw)
    _r088d(tmp_path, dirname="R092", run_id="R088D")
    with pytest.raises(ResearchError, match="expected R092"):
        _l1(tmp_path, approved_full=True, **kw)
    assert not (tmp_path / "runs" / "R093" / "manifest.json").exists()
    _r088d(tmp_path, dirname="R092", run_id="R092")
    seen = []
    monkeypatch.setattr(sft_run, "_sh", lambda argv, cwd, log: seen.append([str(a) for a in argv]))
    with pytest.raises(FileNotFoundError):        # the fake trainer writes no metadata.json
        _l1(tmp_path, approved_full=True, steps=("train",), **kw)
    train = seen[0]
    assert train[train.index("--samples-dir") + 1] == str(tmp_path / "runs" / "R092")
    assert train[train.index("--out") + 1] == str(tmp_path / "work" / "sft" / "R093_buyer_full")
    m = json.loads((tmp_path / "runs" / "R093" / "manifest.json").read_text(encoding="utf-8"))
    assert m["run_id"] == "R093" and m["mode"] == "dagger" and m["inputs"]["dataset"]["run_id"] == "R092"


def test_l1_cli_dagger(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(sft_run, "run_l1", lambda mode, **k: seen.update(mode=mode, **k) or tmp_path)
    base = ["--cache-dir", str(tmp_path), "--work-dir", str(tmp_path)]
    with pytest.raises(SystemExit):
        sft_run.main(["--milestone", "L1", "--mode", "dagger", "--approved-full", "--declared-gpu-h", "5.0", *base])
    with pytest.raises(SystemExit):
        sft_run.main(["--role", "buyer", "--mode", "dagger", "--declared-gpu-h", "5.0", *base])
    assert sft_run.main(["--milestone", "L1", "--mode", "dagger", "--l1-config", "offload", "--approved-full",
                         "--declared-gpu-h", "5.0", *base]) == 0
    assert seen["mode"] == "dagger" and seen["declared_gpu_h"] == 5.0


def test_l1_quality_r110_trains_on_a_passed_r109_under_its_own_milestone(tmp_path, monkeypatch):
    """R110 (EXPERIMENT_PLAN_BUYER_Q_01) = the R093 recipe on runs/R109; it spends the NP3-BUYER cap, not the L1 one."""
    monkeypatch.setattr(sft_run, "detect_gpu", lambda: GPU)
    assert sft_run.L1_RUN_IDS["quality"] == "R110" and sft_run.L1_SAMPLES["quality"] == "R109"
    assert sft_run.L1_STEPS["quality"] == sft_run.L1_STEPS["dagger"] and "quality" in sft_run.L1_TRAIN_MODES
    kw = dict(mode="quality", declared_gpu_h=5.0, l1_config="offload")
    _r088d(tmp_path, dirname="R109", run_id="R109")
    _caps(tmp_path, "milestones:\n  L1: 50.0\n")
    with pytest.raises(ResearchError, match="NP3-BUYER"):                  # an L1 cap does not cover it
        _l1(tmp_path, approved_full=True, **kw)
    _caps(tmp_path, "milestones:\n  NP3-BUYER: 13.0\n")
    with pytest.raises(ResearchError, match="approved-full"):
        _l1(tmp_path, **kw)
    _r088d(tmp_path, dirname="R109", verdict="PENDING", run_id="R109")
    with pytest.raises(ResearchError, match="not PASS"):
        _l1(tmp_path, approved_full=True, **kw)
    _r088d(tmp_path, dirname="R109", run_id="R092")
    with pytest.raises(ResearchError, match="expected R109"):
        _l1(tmp_path, approved_full=True, **kw)
    assert not (tmp_path / "runs" / "R110" / "manifest.json").exists()     # all refused before any manifest
    _r088d(tmp_path, dirname="R109", run_id="R109")
    seen = []
    monkeypatch.setattr(sft_run, "_sh", lambda argv, cwd, log: seen.append([str(a) for a in argv]))
    with pytest.raises(FileNotFoundError):        # the fake trainer writes no metadata.json
        _l1(tmp_path, approved_full=True, steps=("train",), **kw)
    train = seen[0]
    assert train[train.index("--samples-dir") + 1] == str(tmp_path / "runs" / "R109")
    assert train[train.index("--config") + 1] == str(tmp_path / "training" / "configs" / "sft_l1_offload.json")
    assert train[train.index("--out") + 1] == str(tmp_path / "work" / "sft" / "R110_buyer_full")
    m = json.loads((tmp_path / "runs" / "R110" / "manifest.json").read_text(encoding="utf-8"))
    assert m["run_id"] == "R110" and m["milestone"] == "NP3-BUYER" and m["inputs"]["dataset"]["run_id"] == "R109"


def test_l1_cli_quality_needs_its_own_milestone(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(sft_run, "run_l1", lambda mode, **k: seen.update(mode=mode, **k) or tmp_path)
    rest = ["--mode", "quality", "--l1-config", "offload", "--approved-full", "--declared-gpu-h", "5.0",
            "--cache-dir", str(tmp_path), "--work-dir", str(tmp_path)]
    with pytest.raises(SystemExit):
        sft_run.main(["--milestone", "L1", *rest])
    with pytest.raises(SystemExit):
        sft_run.main(["--role", "buyer", *rest])
    with pytest.raises(SystemExit):
        sft_run.main(["--milestone", "NP3-BUYER", "--mode", "dagger", *rest[2:]])
    assert sft_run.main(["--milestone", "NP3-BUYER", *rest]) == 0
    assert seen["mode"] == "quality" and seen["declared_gpu_h"] == 5.0
