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
