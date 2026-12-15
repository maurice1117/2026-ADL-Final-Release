"""E1 memory probe (sft/mem_probe.py): the registered decision rules, tested on CPU.
The GPU measurement itself (run_probe after the config check) needs the 3090."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sft import mem_probe as P  # noqa: E402


def _rows(reserved, tok_s, oom=False):
    return [{"id": f"s{i}", "n_tokens": 27000, "reserved_gib": r, "tok_s": t, "oom": oom}
            for i, (r, t) in enumerate(zip(reserved, tok_s))]


BASE = _rows([22.9, 22.9, 22.8], [1400, 1390, 1410])          # baseline median 1400


def test_registered_numbers():
    # spec numbers from refine-logs/L1_MEMORY_E0_REPORT.md §4.3 and the user's E1 approval
    assert (P.CAP_GIB, P.IDEAL_GIB, P.TPUT_RATIO, P.R082B_TOK_S) == (22.0, 21.0, 0.85, 1402.0)
    assert (P.NOISE_MULT, P.TILE_ABS_TOL, P.N_LONGEST, P.TILE) == (2.0, 5e-3, 3, 4096)
    assert P.ORDER == ("baseline", "offload", "tiled")


def test_pick_samples():
    s = [{"id": "a", "n_tokens": 100}, {"id": "b", "n_tokens": 27272}, {"id": "c", "n_tokens": 8000},
         {"id": "d", "n_tokens": 27138}, {"id": "e", "n_tokens": 27128}, {"id": "f", "n_tokens": 8400}]
    assert [x["id"] for x in P.pick_longest(s)] == ["b", "d", "e"]
    # |8000 - 8192| = 192 < |8400 - 8192| = 208
    assert P.pick_numeric(s)["id"] == "c"


def test_rel_l2_lists_and_tensors():
    # ||(1,2)-(1,1)|| / ||(1,1)|| = 1 / sqrt(2) = 0.7071...
    assert P.rel_l2([1.0, 2.0], [1.0, 1.0]) == pytest.approx(0.7071067811865476)
    assert P.rel_l2([0.0], [0.0]) == 0.0
    torch = pytest.importorskip("torch")
    assert P.rel_l2(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 1.0])) == pytest.approx(0.7071067811865476)
    with pytest.raises(ValueError):
        P.rel_l2([1.0], [1.0, 2.0])


def test_offload_pass_and_each_failure_reason():
    ok = P.judge_variant("offload", _rows([18.4, 18.3, 18.3], [1300, 1310, 1290]), BASE, {"diff": 0.0, "noise": 0.0})
    # 0.85 x 1400 = 1190 <= median 1300
    assert ok["status"] == "PASS" and ok["tok_s_ref"] == 1400 and "ideal" in ok["reasons"][0]
    over = P.judge_variant("offload", _rows([22.01, 18, 18], [1300] * 3), BASE, {"diff": 0.0, "noise": 0.0})
    assert over["status"] == "FAIL" and "22.010 GiB > 22.0" in over["reasons"][0]
    edge = P.judge_variant("offload", _rows([22.0, 18, 18], [1300] * 3), BASE, {"diff": 0.0, "noise": 0.0})
    assert edge["status"] == "PASS"                                # <= 22.0 is inclusive
    slow = P.judge_variant("offload", _rows([18] * 3, [1189, 1189, 1189]), BASE, {"diff": 0.0, "noise": 0.0})
    assert slow["status"] == "FAIL" and "< 0.85 x 1400" in slow["reasons"][1]
    oom = P.judge_variant("offload", _rows([22.0] * 3, [1300] * 3, oom=True), BASE, {"diff": 0.0, "noise": 0.0})
    assert oom["status"] == "FAIL" and oom["reasons"][0] == "OOM on at least one sample"


def test_numerics_rules():
    rows = _rows([18] * 3, [1300] * 3)
    # offload, noise floor 0: any difference fails
    assert P.judge_variant("offload", rows, BASE, {"diff": 1e-9, "noise": 0.0})["status"] == "FAIL"
    # offload, noise floor 1e-4: limit 2e-4
    assert P.judge_variant("offload", rows, BASE, {"diff": 2e-4, "noise": 1e-4})["status"] == "PASS"
    assert P.judge_variant("offload", rows, BASE, {"diff": 2.1e-4, "noise": 1e-4})["status"] == "FAIL"
    # tiled: limit max(2 x noise, 5e-3)
    assert P.judge_variant("tiled", rows, BASE, {"diff": 5e-3, "noise": 1e-4})["status"] == "PASS"
    assert P.judge_variant("tiled", rows, BASE, {"diff": 5.1e-3, "noise": 1e-4})["status"] == "FAIL"
    assert P.judge_variant("tiled", rows, BASE, {"diff": 8e-3, "noise": 4e-3})["status"] == "PASS"   # 2 x 4e-3
    assert P.judge_variant("tiled", rows, BASE, {})["status"] == "FAIL"                              # not measured


def test_baseline_oom_uses_r082b_reference():
    base_oom = _rows([22.9] * 3, [1400] * 3, oom=True)
    j = P.judge_variant("offload", _rows([18] * 3, [1200] * 3), base_oom, {"diff": 0.0, "noise": 0.0})
    # 0.85 x 1402 = 1191.7 <= 1200
    assert j["status"] == "PASS" and j["tok_s_ref"] == 1402.0 and "R082b" in j["reasons"][1]


def test_decide_is_sequential():
    assert P.decide({"offload": {"status": "PASS"}}) == "offload"
    assert P.decide({"offload": {"status": "FAIL"}, "tiled": {"status": "PASS"}}) == "tiled"
    assert P.decide({"offload": {"status": "FAIL"}, "tiled": {"status": "FAIL"}}) is None
    assert P.decide({}) is None


def test_render_md_lists_rows_and_decision():
    rep = {"chosen": "offload", "variants": {"baseline": {"rows": BASE}, "offload": {"rows": _rows([18] * 3, [1300] * 3)}},
           "judged": {"offload": {"status": "PASS", "reasons": ["x"]}}}
    md = P.render_md(rep)
    assert md.startswith("# R082m") and "**選定：** offload" in md and md.count("| baseline |") == 3


def test_probe_refuses_a_config_with_switches_on(tmp_path):
    pytest.importorskip("torch")
    cfg = json.loads((ROOT / "configs" / "sft_l1.json").read_text(encoding="utf-8"))
    p = tmp_path / "c.json"
    p.write_text(json.dumps({**cfg, "mlp_tile": 4096}), encoding="utf-8")
    with pytest.raises(SystemExit, match="baseline config"):
        P.main(["--samples-dir", "x", "--model-dir", "m", "--config", str(p), "--out", str(tmp_path / "o"),
                "--work-dir", str(tmp_path / "w")])


# ------------------------------------------------------------------ CPU end-to-end (fake CUDA) ---
# Regression for the first R082m attempt (2026-12-13): HF from_pretrained leaves the model in eval
# mode, GradientCheckpointingLayer only checkpoints in training mode, and the probe never called
# pm.train() -> every activation was kept and the baseline OOMed in forward.  With expandable
# segments that OOM is a plain RuntimeError("CUDA driver error: out of memory"), which the probe did
# not catch.  The fake context below fails loudly if a gradient pass runs without checkpointing.

STATE = {"recording": False, "fractions": [], "calls": [], "fail_when_recording": None, "seen_in_snapshot": None}


def _fake_cuda(monkeypatch, torch, ooms):
    from sft.memory import GIB
    STATE.update(recording=False, fractions=[], calls=[], fail_when_recording=None, seen_in_snapshot=None)
    c = torch.cuda
    monkeypatch.setattr(c, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(c, "empty_cache", lambda: None)
    monkeypatch.setattr(c, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(c, "max_memory_allocated", lambda *a, **k: 17 * GIB)
    monkeypatch.setattr(c, "max_memory_reserved", lambda *a, **k: 18 * GIB)
    monkeypatch.setattr(c, "memory_stats", lambda *a, **k: {"num_alloc_retries": 0, "num_ooms": len(ooms)})
    monkeypatch.setattr(c.memory, "_record_memory_history",
                        lambda *a, **k: STATE.update(recording=k.get("enabled", "all") is not None))
    monkeypatch.setattr(c.memory, "_dump_snapshot", lambda path: Path(path).write_bytes(b"snap"))
    monkeypatch.setattr(c, "get_device_properties", lambda d: type("P", (), {"total_memory": 24 * GIB})())
    monkeypatch.setattr(c, "set_per_process_memory_fraction", lambda f, d: STATE["fractions"].append(f))


def _fake_ctx_factory(torch, ooms):
    import test_memory_options as T
    from sft.config import load_config
    from sft.losses import chunked_ce_sum, shift_for_loss
    from sft.memory import OffloadStats, backbone_context

    class FakeCtx:
        def __init__(self, args):
            self.cfg = load_config(ROOT / "configs" / "sft_l1.json")
            self.pm = T._build(0.05)
            self.pm.eval()                          # what from_pretrained hands back
            inner = self.pm.get_base_model()
            self.backbone, self.head_w = inner.model, inner.get_output_embeddings().weight
            self.params = [p for p in self.pm.parameters() if p.requires_grad]
            self.kernels, self.offload_stats = {"enabled": False}, OffloadStats()
            self.train = [{"id": f"t{n}", "n_tokens": n} for n in (120, 110, 100, 90, 60)]

        def encode(self, s):
            g = torch.Generator().manual_seed(s["n_tokens"])
            ids = torch.randint(0, 512, (s["n_tokens"],), generator=g).tolist()
            return {"input_ids": ids, "labels": [-100] * (len(ids) - 12) + ids[-12:]}

        def sample_loss(self, e):
            STATE["calls"].append(len(e["input_ids"]))
            if STATE["recording"]:
                STATE["seen_in_snapshot"] = {
                    "offload": self.cfg.offload_activations, "mlp_tile": self.cfg.mlp_tile,
                    "tiled": any(getattr(lay.mlp, "_tiled", False) for lay in self.backbone.layers),
                    "last_fraction": STATE["fractions"][-1] if STATE["fractions"] else None}
                if STATE["fail_when_recording"]:
                    raise STATE["fail_when_recording"]
            if torch.is_grad_enabled():
                bad = [i for i, lay in enumerate(self.backbone.layers)
                       if not (lay.training and lay.gradient_checkpointing)]
                assert not bad, f"gradient pass without checkpointing in layers {bad}"
            if ooms and ooms[0] == len(e["input_ids"]):
                ooms.pop(0)
                raise RuntimeError("CUDA driver error: out of memory")
            ids = torch.tensor([e["input_ids"]])
            with backbone_context(self.cfg, self.offload_stats):
                hidden = self.backbone(input_ids=ids, use_cache=False).last_hidden_state[0]
            h, y = shift_for_loss(hidden, torch.tensor(e["labels"]))
            return chunked_ce_sum(h, self.head_w, y, 1024)
    return FakeCtx


@pytest.mark.skipif(not __import__("glob").glob("D:/cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/config.json")
                    + __import__("glob").glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/config.json")),
                    reason="Qwen3.5-4B config.json not in local HF cache")
def test_probe_end_to_end_on_cpu_trains_with_checkpointing_and_records_driver_oom(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    sys.path.insert(0, str(ROOT / "tests"))
    ooms = [120]                                   # baseline's longest sample hits a driver OOM once
    _fake_cuda(monkeypatch, torch, ooms)
    monkeypatch.setattr(P, "NUM_TARGET_TOKENS", 60)   # numerics / warm-up sample = the 60-token one
    args = type("A", (), {"config": str(ROOT / "configs" / "sft_l1.json"), "out": str(tmp_path / "o"),
                          "work_dir": str(tmp_path / "w")})()
    rep = P.run_probe(args, ctx_factory=_fake_ctx_factory(torch, ooms))
    base = rep["variants"]["baseline"]
    assert [r["oom"] for r in base["rows"]] == [True, False, False]       # recorded, not a crash
    assert base["noise_floor"]["train"] == 0.0 and base["noise_floor"]["eval"] == 0.0
    off = rep["variants"]["offload"]
    assert off["numerics"]["mode"] == "train" and off["numerics"]["diff"] == 0.0
    assert [r["oom"] for r in off["rows"]] == [False, False, False]
    assert rep["judged"]["offload"]["tok_s_ref"] == P.R082B_TOK_S           # baseline OOM -> R082b reference
    assert (tmp_path / "o" / "mem_probe.json").exists() and (tmp_path / "w" / "baseline_snapshot.pickle").exists()


def test_dropout_off_keeps_checkpointing_on():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    sys.path.insert(0, str(ROOT / "tests"))
    import glob as _g
    if not (_g.glob("D:/cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/config.json")
            + _g.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/config.json"))):
        pytest.skip("Qwen3.5-4B config.json not in local HF cache")
    import test_memory_options as T
    pm = T._build(0.05)
    drops = [m for m in pm.modules() if isinstance(m, torch.nn.Dropout)]
    assert drops
    with P.dropout_off(pm):
        assert all(not m.training for m in drops)
        assert all(lay.training and lay.gradient_checkpointing for lay in pm.get_base_model().model.layers)
    assert all(m.training for m in drops)


def test_is_oom():
    torch = pytest.importorskip("torch")
    assert P.is_oom(RuntimeError("CUDA driver error: out of memory"))
    assert P.is_oom(torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate"))
    assert not P.is_oom(RuntimeError("shape mismatch"))
    assert not P.is_oom(ValueError("out of memory"))


def _run_fake(tmp_path, monkeypatch, torch, ooms=None, fail=None):
    sys.path.insert(0, str(ROOT / "tests"))
    ooms = ooms if ooms is not None else []
    _fake_cuda(monkeypatch, torch, ooms)
    monkeypatch.setattr(P, "NUM_TARGET_TOKENS", 60)
    STATE["fail_when_recording"] = fail
    args = type("A", (), {"config": str(ROOT / "configs" / "sft_l1.json"), "out": str(tmp_path / "o"),
                          "work_dir": str(tmp_path / "w")})()
    return P.run_probe(args, ctx_factory=_fake_ctx_factory(torch, ooms))


_needs_cfg = pytest.mark.skipif(
    not (__import__("glob").glob("D:/cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/config.json")
         + __import__("glob").glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/config.json"))),
    reason="Qwen3.5-4B config.json not in local HF cache")


@_needs_cfg
def test_probe_survives_a_crash_in_the_snapshot_pass(tmp_path, monkeypatch):
    """R082m attempt 2 (2026-12-15): the snapshot pass died with SystemError from the autograd
    engine and took every measurement with it.  Now the snapshot runs last and its failure is
    recorded only."""
    torch = pytest.importorskip("torch")
    rep = _run_fake(tmp_path, monkeypatch, torch,
                    fail=SystemError("run_backward returned NULL without setting an exception"))
    assert rep["snapshot"]["error"].startswith("SystemError") and rep["snapshot"]["dumped"] is True
    assert "offload" in rep["judged"] and "chosen" in rep
    saved = json.loads((tmp_path / "o" / "mem_probe.json").read_text(encoding="utf-8"))
    assert saved["snapshot"]["error"].startswith("SystemError") and saved["variants"]["offload"]["rows"]


@_needs_cfg
def test_snapshot_runs_last_on_the_baseline_setup(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    rep = _run_fake(tmp_path, monkeypatch, torch)
    seen = STATE["seen_in_snapshot"]
    assert seen == {"offload": False, "mlp_tile": 0, "tiled": False, "last_fraction": 1.0}
    assert rep["snapshot"]["error"] is None and rep["snapshot"]["dumped"] is True


@_needs_cfg
def test_each_variant_starts_with_an_untimed_warmup(tmp_path, monkeypatch):
    """R082m attempt 2: the first timed sample ran at 736 tok/s (kernel compile) vs ~1,300-1,400."""
    torch = pytest.importorskip("torch")
    _run_fake(tmp_path, monkeypatch, torch)
    calls = STATE["calls"]
    # baseline: warm-up (60) then the 3 longest (120, 110, 100)
    assert calls[:4] == [60, 120, 110, 100]
    # offload: again warm-up first, after the 4 baseline numerics passes (all 60)
    assert calls[4:8] == [60, 60, 60, 60] and calls[8:12] == [60, 120, 110, 100]
