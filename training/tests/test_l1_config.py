"""A1-A3 of the L1 / R082 gate-2 ticket: target-module rules, max_len cap, and what the LoRA
actually touches on the real Qwen3.5-4B architecture (meta device, no weights)."""
import glob
import json
import re
from pathlib import Path

import pytest

from sft.config import (L1_TARGET_REGEX, MAX_LEN_CAP, ConfigRejected, SFTConfig, config_from_dict,
                        load_config, validate)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
REPO = Path(__file__).resolve().parents[2]


def _base(**kw):
    d = json.loads((CONFIGS / "sft_round1.json").read_text(encoding="utf-8"))
    d.update(kw)
    return d


def test_regex_constant_equals_ta_adapter_config():
    ta = REPO / "agents" / "_ta" / "buyer" / "checkpoint" / "adapter_config.json"
    if not ta.exists():
        pytest.skip("TA checkpoint not present")
    assert json.loads(ta.read_text(encoding="utf-8"))["target_modules"] == L1_TARGET_REGEX


def test_round1_config_still_passes():
    c = load_config(CONFIGS / "sft_round1.json")
    assert c.max_len == 16384 and isinstance(c.target_modules, tuple)


def test_l1_config_passes_and_keeps_regex_as_string():
    c = load_config(CONFIGS / "sft_l1.json")
    assert c.target_modules == L1_TARGET_REGEX and isinstance(c.target_modules, str)
    assert c.to_dict()["target_modules"] == L1_TARGET_REGEX
    assert (c.r, c.lora_alpha, c.max_len, c.lr, c.epochs) == (16, 32, 28672, 1e-4, 1)
    assert config_from_dict(c.to_dict()) == c


@pytest.mark.parametrize("names", [
    ["q_proj", "out_proj"], ["in_proj_qkv", "in_proj_z"], ["q_proj", "in_proj_qkv", "in_proj_z", "down_proj"]])
def test_name_list_rules(names):
    if "out_proj" in names:
        with pytest.raises(ConfigRejected, match="out_proj"):
            config_from_dict(_base(target_modules=names))
    else:
        assert config_from_dict(_base(target_modules=names)).target_modules == tuple(names)


@pytest.mark.parametrize("rx", [
    r"model\.layers\.\d+\..*", r".*proj", L1_TARGET_REGEX + "|lm_head", L1_TARGET_REGEX.replace("in_proj_z", "in_proj_a"),
    r"model\.layers\.\d+\.linear_attn\.out_proj"])
def test_other_regex_rejected(rx):
    with pytest.raises(ConfigRejected, match="regex"):
        config_from_dict(_base(target_modules=rx))


@pytest.mark.parametrize("bad", ["in_proj_a", "in_proj_b", "conv1d", "norm"])
def test_excluded_linear_attention_parts(bad):
    with pytest.raises(ConfigRejected):
        config_from_dict(_base(target_modules=[bad]))


def test_max_len_cap():
    assert MAX_LEN_CAP == 28672
    assert config_from_dict(_base(max_len=28672, batch_tokens=32768)).max_len == 28672
    with pytest.raises(ConfigRejected, match="max_len"):
        config_from_dict(_base(max_len=28673, batch_tokens=32768))


# ---- A3: real architecture, meta device -----------------------------------------------------

CFG_JSON = next(iter(glob.glob("D:/cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/config.json")
                     + glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/config.json"))), None)
needs_arch = pytest.mark.skipif(CFG_JSON is None, reason="Qwen3.5-4B config.json not in local HF cache")


@needs_arch
def test_l1_regex_matches_exactly_200_lm_modules():
    pytest.importorskip("torch"); pytest.importorskip("transformers")
    from sft.target_check import lora_param_count, match_modules, report
    p = Path(CFG_JSON)
    r = 16
    mods = match_modules(p, L1_TARGET_REGEX)
    assert len(mods) == 8 * 4 + 24 * 3 + 32 * 3 == 200
    assert not [m for m in mods if re.search("visual|vision|embed|lm_head", m)]
    rep = report(p, L1_TARGET_REGEX, r)
    assert rep["n_by_group"] == {"full_attn": 32, "linear_attn": 72, "mlp": 96}
    assert rep["prefixes"] == ["model.layers.N.linear_attn", "model.layers.N.mlp", "model.layers.N.self_attn"]
    # multimodal model: nothing outside the language-model layers is reachable
    fm = rep["full_model"]
    assert fm["raw_forbidden"] == [] and fm["renamed_forbidden"] == []
    assert fm["renamed_matches"] == 200
    # parameter count from the real shapes
    pc = lora_param_count(p, L1_TARGET_REGEX, r)
    assert pc["total"] == pc["full_attn"] + pc["linear_attn"] + pc["mlp"] and pc["other"] == 0
    # hand check from config: hidden 2560, inter 9216
    mlp = 32 * 3 * r * (2560 + 9216)
    assert pc["mlp"] == mlp
    print("\nL1 LoRA params (r=16):", json.dumps(pc), "modules:", rep["n_by_group"],
          "full-model raw/renamed matches:", fm["raw_matches"], fm["renamed_matches"])


@needs_arch
def test_round1_name_list_unchanged_on_real_model():
    pytest.importorskip("torch"); pytest.importorskip("transformers")
    from sft.target_check import match_modules
    c = load_config(CONFIGS / "sft_round1.json")
    mods = match_modules(Path(CFG_JSON), c.target_modules)
    assert len(mods) == 8 * 4 + 32 * 3        # name list never reaches linear attention
    assert not [m for m in mods if "linear_attn" in m]
