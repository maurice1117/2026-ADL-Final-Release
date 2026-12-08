import json
import shutil

import pytest
import yaml

from adlresearch import (
    BudgetExceeded, BudgetLedger, ConfigError, FrozenArtifactMismatch, FrozenRegistry,
    HoldoutNotAllowed, ArtifactMissing, build_manifest, check_launch, config_hash,
    hash_dir, hash_file, hash_obj, load_config, write_manifest,
)
from adlresearch.config import REQUIRED_FIELDS, parse_config


# ---- config ---------------------------------------------------------------
def test_valid_config_loads(write_config, config_dict):
    cfg = load_config(write_config(config_dict))
    assert cfg.run_id == "R010" and cfg.variants[0].replicas == 3
    assert cfg.variants[0].lora_ref.path == "lora"  # string shorthand
    assert cfg.allow_holdout is False


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_missing_required_field_names_the_field(write_config, config_dict, field):
    del config_dict[field]
    with pytest.raises(ConfigError) as ei:
        load_config(write_config(config_dict))
    assert field in str(ei.value) and field in ei.value.fields


@pytest.mark.parametrize("patch", [
    {"role": "trader"}, {"phase": 3}, {"compute_budget_gpu_h": -1}, {"hypothesis": "  "},
    {"variants": []}, {"run_id": "run1"}, {"typo_field": 1},
])
def test_invalid_values_rejected(config_dict, patch):
    config_dict.update(patch)
    with pytest.raises(ConfigError):
        parse_config(config_dict)


def test_variant_fields_and_duplicates(config_dict):
    v = config_dict["variants"][0]
    del v["replicas"]
    with pytest.raises(ConfigError) as ei:
        parse_config(config_dict)
    assert "variants.0.replicas" in ei.value.fields
    v["replicas"] = 3
    config_dict["variants"].append(dict(v))
    with pytest.raises(ConfigError, match="duplicate"):
        parse_config(config_dict)


def test_config_hash_ignores_yaml_formatting(write_config, config_dict, tmp_path):
    a = load_config(write_config(config_dict, "a.yaml"))
    p = tmp_path / "b.yaml"
    p.write_text("# comment\n" + yaml.safe_dump(dict(reversed(list(config_dict.items())))), encoding="utf-8")
    assert config_hash(a) == config_hash(load_config(p))
    config_dict["seed"] = 1
    assert config_hash(a) != config_hash(parse_config(config_dict))


@pytest.mark.parametrize("name", ["R000_seller.yaml", "R000b_buyer.yaml"])
def test_example_b0_b3_configs_validate(repo_root, name):
    cfg = load_config(repo_root / "experiments" / name)
    assert [v.name for v in cfg.variants] == ["B0", "B1", "B2", "B3"]
    assert all(v.replicas == 3 for v in cfg.variants)


# ---- hashing --------------------------------------------------------------
def test_hash_is_stable_and_content_based(workdir):
    h1 = hash_dir(workdir / "lora")
    copy = workdir / "lora_copy"
    shutil.copytree(workdir / "lora", copy)
    assert hash_dir(copy) == h1                      # location/mtime independent
    (copy / "adapter_model.safetensors").write_bytes(b"\x09")
    assert hash_dir(copy) != h1
    assert hash_file(workdir / "persona.md").startswith("sha256:")
    assert hash_obj({"a": 1, "b": 2}) == hash_obj({"b": 2, "a": 1})


def test_text_hash_ignores_crlf(tmp_path):
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    a.write_bytes(b"x\ny\n"); b.write_bytes(b"x\r\ny\r\n")
    assert hash_file(a) == hash_file(b)


def test_known_sha256_value(tmp_path):
    p = tmp_path / "x.bin"; p.write_bytes(b"abc")
    assert hash_file(p) == "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


# ---- manifest -------------------------------------------------------------
REQUIRED_MANIFEST_KEYS = {
    "git_commit", "git_dirty", "config_hash", "artifact_hashes", "seeds", "package_versions",
    "gpu_model", "wall_time_s", "gpu_h",
}


def test_manifest_fields_and_dirty_flag(git_repo, config_dict):
    cfg = parse_config(config_dict)
    clean = build_manifest(cfg, repo_dir=git_repo)
    assert REQUIRED_MANIFEST_KEYS <= clean.keys()
    assert len(clean["git_commit"]) == 40 and clean["git_dirty"] is False
    assert clean["config_hash"] == config_hash(cfg) and clean["seeds"] == {"seed": 0}
    assert "python" in clean["package_versions"]
    (git_repo / "a.txt").write_text("changed\n")
    assert build_manifest(cfg, repo_dir=git_repo)["git_dirty"] is True


def test_manifest_dirty_on_untracked_and_nongit(git_repo, tmp_path, config_dict):
    cfg = parse_config(config_dict)
    (git_repo / "new.py").write_text("1")
    assert build_manifest(cfg, repo_dir=git_repo)["git_dirty"] is True
    m = build_manifest(cfg, repo_dir=tmp_path / "nowhere")
    assert m["git_commit"] is None and m["git_dirty"] is True


def test_write_manifest_roundtrip(tmp_path, git_repo, config_dict):
    m = build_manifest(parse_config(config_dict), repo_dir=git_repo, gpu_h=0.5, gpu_model=None)
    p = write_manifest(tmp_path / "run1", m)
    assert json.loads(p.read_text(encoding="utf-8"))["gpu_h"] == 0.5


# ---- budget ledger --------------------------------------------------------
def _spend(runs, name, gpu_h, config_dict, git_repo):
    cfg = parse_config(config_dict)
    write_manifest(runs / name, build_manifest(cfg, repo_dir=git_repo, gpu_h=gpu_h))


def test_ledger_accumulates_and_rejects(tmp_path, config_dict, git_repo):
    runs = tmp_path / "runs"
    led = BudgetLedger(runs)
    assert led.limit == 25.0 and led.remaining() == 25.0
    _spend(runs, "r1", 10, config_dict, git_repo)
    _spend(runs, "r2", 12.5, config_dict, git_repo)
    assert led.spent() == 22.5
    assert led.check(2.5) == pytest.approx(2.5)       # exactly at the limit is fine
    with pytest.raises(BudgetExceeded) as ei:
        led.check(3.0)
    assert ei.value.remaining == pytest.approx(2.5) and "2.5" in str(ei.value)


def test_ledger_limit_configurable_and_ignores_foreign_json(tmp_path):
    runs = tmp_path / "runs"; (runs / "x").mkdir(parents=True)
    (runs / "x" / "manifest.json").write_text('{"gpu_h": 99}')  # no schema -> ignored
    assert BudgetLedger(runs, limit_gpu_h=5).remaining() == 5


# ---- registry + launch gate ----------------------------------------------
def _cfg(config_dict, **kw):
    config_dict.update(kw)
    return parse_config(config_dict)


def test_launch_ok_records_hashes(workdir, config_dict):
    plan = check_launch(parse_config(config_dict), ledger=BudgetLedger(workdir / "runs"),
                        base_dir=workdir)
    assert plan.artifacts["item_list"]["sha256"] == hash_file(workdir / "items" / "e1.json")
    assert plan.artifacts["B0.lora"]["sha256"] == hash_dir(workdir / "lora")
    assert plan.remaining_gpu_h == 25.0


def test_launch_missing_artifact(workdir, config_dict):
    config_dict["variants"][0]["lora_ref"] = "nope"
    with pytest.raises(ArtifactMissing, match="nope"):
        check_launch(parse_config(config_dict), ledger=BudgetLedger(workdir / "runs"), base_dir=workdir)


def test_pinned_hash_mismatch_aborts(workdir, config_dict):
    config_dict["variants"][0]["persona_ref"] = {"path": "persona.md", "sha256": "sha256:" + "0" * 64}
    with pytest.raises(FrozenArtifactMismatch):
        check_launch(parse_config(config_dict), ledger=BudgetLedger(workdir / "runs"), base_dir=workdir)
    config_dict["variants"][0]["persona_ref"] = {"path": "persona.md", "sha256": hash_file(workdir / "persona.md")}
    check_launch(parse_config(config_dict), ledger=BudgetLedger(workdir / "runs"), base_dir=workdir)


def test_launch_budget_exceeded(workdir, config_dict):
    config_dict["compute_budget_gpu_h"] = 26
    with pytest.raises(BudgetExceeded) as ei:
        check_launch(parse_config(config_dict), ledger=BudgetLedger(workdir / "runs"), base_dir=workdir)
    assert ei.value.remaining == 25.0


def test_frozen_artifact_tamper_aborts(workdir, config_dict):
    reg = FrozenRegistry(workdir / "experiments" / "frozen_registry.json", base_dir=workdir)
    reg.register("persona_default", "persona.md", kind="persona")
    config_dict["variants"][0]["persona_ref"] = "persona_default"   # by name
    ledger = BudgetLedger(workdir / "runs")
    check_launch(parse_config(config_dict), ledger=ledger, registry=reg, base_dir=workdir)
    (workdir / "persona.md").write_text("be mean\n", encoding="utf-8")
    reloaded = FrozenRegistry(workdir / "experiments" / "frozen_registry.json", base_dir=workdir)
    with pytest.raises(FrozenArtifactMismatch, match="persona_default"):
        check_launch(parse_config(config_dict), ledger=ledger, registry=reloaded, base_dir=workdir)
    config_dict["variants"][0]["persona_ref"] = "persona.md"        # by path: still caught
    with pytest.raises(FrozenArtifactMismatch):
        check_launch(parse_config(config_dict), ledger=ledger, registry=reloaded, base_dir=workdir)


def test_registry_entries_are_immutable(workdir):
    reg = FrozenRegistry(workdir / "reg.json", base_dir=workdir)
    reg.register("p", "persona.md", kind="persona")
    reg.register("p", "persona.md", kind="persona")  # idempotent
    (workdir / "persona.md").write_text("changed")
    with pytest.raises(FrozenArtifactMismatch):
        reg.register("p", "persona.md", kind="persona")


def test_holdout_requires_opt_in(workdir, config_dict):
    reg = FrozenRegistry(workdir / "reg.json", base_dir=workdir)
    reg.register("H1", "items/e1.json", kind="item_list", holdout=True)
    ledger = BudgetLedger(workdir / "runs")
    for ref in ("H1", "items/e1.json"):                      # by name and by path
        config_dict["item_list"] = ref
        with pytest.raises(HoldoutNotAllowed):
            check_launch(parse_config(config_dict), ledger=ledger, registry=reg, base_dir=workdir)
    # a renamed copy of the same bytes is still holdout
    (workdir / "items" / "copy.json").write_bytes((workdir / "items" / "e1.json").read_bytes())
    config_dict["item_list"] = "items/copy.json"
    with pytest.raises(HoldoutNotAllowed):
        check_launch(parse_config(config_dict), ledger=ledger, registry=reg, base_dir=workdir)
    # explicit opt-in works
    config_dict["item_list"] = "H1"; config_dict["allow_holdout"] = True
    plan = check_launch(parse_config(config_dict), ledger=ledger, registry=reg, base_dir=workdir)
    assert plan.artifacts["item_list"]["frozen_as"] == "H1"


def test_non_holdout_item_list_needs_no_opt_in(workdir, config_dict):
    reg = FrozenRegistry(workdir / "reg.json", base_dir=workdir)
    reg.register("E1", "items/e1.json", kind="item_list")
    config_dict["item_list"] = "E1"
    check_launch(parse_config(config_dict), ledger=BudgetLedger(workdir / "runs"), registry=reg, base_dir=workdir)
