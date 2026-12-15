"""R082c config drafts (hf1 recheck under a fixed 22 GiB PyTorch budget; NOT approved to run yet).

sft_l1_offload.json = sft_l1.json + offload_activations + mem_cap_gib 22
sft_l1_tiled.json   = sft_l1.json + mlp_tile 4096 + mem_cap_gib 22
Every other field must equal sft_l1.json, and the R083 plan (dry run on runs/R081) must keep the
ticket's numbers: the memory switches change where activations live, never the data or schedule."""
import json
import os
import subprocess
from pathlib import Path

import pytest

from sft import config as C, train as T

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
REPO = Path(__file__).resolve().parents[2]
DRAFTS = {"sft_l1_offload.json": {"offload_activations": True, "mem_cap_gib": 22.0},
          "sft_l1_tiled.json": {"mlp_tile": 4096, "mem_cap_gib": 22.0}}

# ticket 03 / plan numbers for R083 on runs/R081 (also what sft_l1.json gives)
SPEC_STEPS = 367
SPEC_TOKENS = 14_872_883
SPEC_EVAL_POINTS = [0, 183, 367]       # [0, 367 // 2, 367]
SPEC_VAL_N = 60
SPEC_VAL_HASH = "sha256:bbdfddf8b2dc6696c64f9233f157d107283da18892c67dcb27f3918789ed73f7"


def _json(name):
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(DRAFTS))
def test_draft_equals_sft_l1_plus_memory_switches(name):
    base, draft = _json("sft_l1.json"), _json(name)
    assert {k: v for k, v in draft.items() if k not in DRAFTS[name]} == base
    assert {k: draft[k] for k in DRAFTS[name]} == DRAFTS[name]
    assert set(draft) == set(base) | set(DRAFTS[name])


@pytest.mark.parametrize("name", sorted(DRAFTS))
def test_draft_validates_and_hash_differs_from_baseline(name):
    cfg = C.load_config(CONFIGS / name)
    base = C.load_config(CONFIGS / "sft_l1.json")
    assert cfg.target_modules == C.L1_TARGET_REGEX and (cfg.r, cfg.max_len) == (16, 28672)
    assert cfg.gradient_checkpointing is True
    # a checkpoint written under one memory setting is never resumed under another
    assert C.config_hash(cfg) != C.config_hash(base)
    assert C.config_from_dict(cfg.to_dict()) == cfg


def _r081():
    cands = [os.environ.get("ADL_R081_DIR"), REPO / "runs" / "R081"]
    try:      # a worktree: runs/ is untracked, so read it from the main checkout (never copied into git)
        common = subprocess.check_output(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                         cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
        cands.append(Path(common).parent / "runs" / "R081")
    except (OSError, subprocess.CalledProcessError):
        pass
    for c in cands:
        if c and (Path(c) / "manifest.json").exists():
            return Path(c)
    return None


R081 = _r081()


@pytest.mark.skipif(R081 is None, reason="runs/R081 not found (set ADL_R081_DIR)")
@pytest.mark.parametrize("name", ["sft_l1.json", *sorted(DRAFTS)])
def test_dry_run_keeps_r083_plan(name, tmp_path, capsys):
    assert T.main(["--mode", "full", "--role", "buyer", "--samples-dir", str(R081), "--config", str(CONFIGS / name),
                   "--out", str(tmp_path / "o"), "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    plan = out["plan"]
    assert plan["total_steps"] == SPEC_STEPS
    assert plan["planned_tokens"] == SPEC_TOKENS
    assert plan["eval_points"] == SPEC_EVAL_POINTS == [0, SPEC_STEPS // 2, SPEC_STEPS]
    assert plan["val_samples"] == SPEC_VAL_N and plan["val_subset_hash"] == SPEC_VAL_HASH
    for k, v in DRAFTS.get(name, {}).items():
        assert out["spec"]["config"][k] == v
