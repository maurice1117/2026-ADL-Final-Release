"""Shared fixtures. CPU-only, no network."""
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent


def valid_config_dict() -> dict:
    return {
        "run_id": "R010", "milestone": "M1a", "hypothesis": "h", "baseline": "B0",
        "variables": ["persona"], "metrics": ["anchor score"], "compute_budget_gpu_h": 1.5,
        "success_criteria": "sd measured", "role": "seller", "phase": 1,
        "item_list": "items/e1.json", "rotate": False, "seed": 0,
        "variants": [{"name": "B0", "lora_ref": "lora", "persona_ref": "persona.md", "replicas": 3}],
    }


@pytest.fixture
def repo_root() -> Path:
    return REPO


@pytest.fixture
def workdir(tmp_path) -> Path:
    """A tiny project tree with a persona, a LoRA dir and an item list."""
    (tmp_path / "items").mkdir()
    (tmp_path / "items" / "e1.json").write_text('{"items": [1, 2]}', encoding="utf-8")
    (tmp_path / "persona.md").write_text("be nice\n", encoding="utf-8")
    (tmp_path / "lora").mkdir()
    (tmp_path / "lora" / "adapter_config.json").write_text('{"r": 1}', encoding="utf-8")
    (tmp_path / "lora" / "adapter_model.safetensors").write_bytes(b"\x00\x01\x02")
    return tmp_path


@pytest.fixture
def config_dict() -> dict:
    return valid_config_dict()


@pytest.fixture
def write_config(tmp_path):
    def _w(d: dict, name="cfg.yaml") -> Path:
        p = tmp_path / name
        p.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
        return p
    return _w


@pytest.fixture
def git_repo(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("gitrepo")
    def g(*a):
        subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True)
    g("init", "-q")
    g("config", "user.email", "t@example.com")
    g("config", "user.name", "t")
    (d / "a.txt").write_text("x\n")
    g("add", ".")
    g("commit", "-q", "-m", "init")
    return d
