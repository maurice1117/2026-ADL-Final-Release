"""Submission builder (ticket 10). CPU-only; uses the real official checker via subprocess."""
import json
import shutil
import struct
import zipfile
from pathlib import Path

import pytest

from adlresearch.hashing import hash_file
from adlresearch.submission import (SubmissionError, build_submission, exclusion_reason, main)

REPO = Path(__file__).resolve().parent.parent
EXAMPLE = REPO / "agents" / "example_student"
FILLED_README = "# My approach\n\nAuthor: r00000000 Test Student\n\nAll answered.\n"


@pytest.fixture
def agents(tmp_path) -> Path:
    dst = tmp_path / "agents_src"
    shutil.copytree(EXAMPLE, dst)
    return dst


@pytest.fixture
def training(tmp_path) -> Path:
    t = tmp_path / "training_src"
    t.mkdir()
    (t / "train.py").write_text("print('train')\n", encoding="utf-8")
    (t / "README.md").write_text(FILLED_README, encoding="utf-8")
    return t


def build(tmp_path, agents, training, **kw):
    return build_submission("r00000000", repo=REPO, out_dir=tmp_path / "out", agents_dir=agents,
                            training_dir=training, ta_hashes=kw.pop("ta_hashes", {}), **kw)


def names(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        return set(z.namelist())


def test_valid_build_structure_and_official_checker(tmp_path, agents, training):
    r = build(tmp_path, agents, training)
    assert r.ok and r.checker.returncode == 0
    assert names(r.zip_path) == {
        "r00000000/training/train.py", "r00000000/training/README.md",
        *(f"r00000000/agents/{role}/{f}" for role in ("seller", "buyer") for f in (
            "agent.yaml", "persona_1.md", "persona_2.md", "persona_3.md",
            "checkpoint/adapter_config.json", "checkpoint/adapter_model.safetensors"))}


def test_exclusions(tmp_path, agents, training):
    (training / "__pycache__").mkdir()
    (training / "__pycache__" / "x.pyc").write_bytes(b"0")
    (training / ".cache").mkdir()
    (training / ".cache" / "blob").write_bytes(b"0")
    (training / ".DS_Store").write_bytes(b"0")
    (training / "tokenizer.json").write_text("{}")
    (training / "model-00001-of-00002.safetensors").write_bytes(b"0")
    (training / "out" / "checkpoint-500").mkdir(parents=True)
    (training / "out" / "checkpoint-500" / "optimizer.pt").write_bytes(b"0")
    (training / "out" / "checkpoint-500" / "state.json").write_text("{}")
    r = build(tmp_path, agents, training)
    assert r.ok
    assert all(n.startswith("r00000000/") and "__pycache__" not in n and ".cache" not in n
               and ".DS_Store" not in n and "tokenizer" not in n and "checkpoint-500" not in n
               and not n.endswith(".pt") and "model-0" not in n for n in names(r.zip_path))
    assert len(r.excluded) >= 7


def test_exclusion_reason_keeps_code_and_tests():
    assert exclusion_reason(Path("tests/test_data_audit.py")) is None
    assert exclusion_reason(Path("tests/fixtures/sample.jsonl")) is None
    assert exclusion_reason(Path("marketdata/cli.py")) is None
    assert exclusion_reason(Path("a/b.pyc"))


def test_persona_too_long_rejected(tmp_path, agents, training):
    (agents / "seller" / "persona_2.md").write_text("x" * 8001, encoding="utf-8")
    with pytest.raises(SubmissionError, match="8001 characters"):
        build(tmp_path, agents, training)
    assert not (tmp_path / "out" / "r00000000.zip").exists()


def test_persona_exactly_limit_ok(tmp_path, agents, training):
    (agents / "buyer" / "persona_1.md").write_text("x" * 8000, encoding="utf-8")
    assert build(tmp_path, agents, training).ok


def test_fewer_than_three_personas_warns(tmp_path, agents, training):
    (agents / "buyer" / "persona_3.md").unlink()
    r = build(tmp_path, agents, training)
    assert r.ok and any("persona_3.md" in w for w in r.warnings)


def test_no_persona_rejected(tmp_path, agents, training):
    for p in (agents / "seller").glob("persona_*.md"):
        p.unlink()
    with pytest.raises(SubmissionError, match="no persona"):
        build(tmp_path, agents, training)


def test_agent_yaml_extra_key_rejected(tmp_path, agents, training):
    (agents / "buyer" / "agent.yaml").write_text("reasoning: false\ntemperature: 1.0\n")
    with pytest.raises(SubmissionError, match="temperature"):
        build(tmp_path, agents, training)


def test_rank_64_adapter_rejected_by_official_checker(tmp_path, agents, training):
    cfg = agents / "seller" / "checkpoint" / "adapter_config.json"
    d = json.loads(cfg.read_text())
    d["r"] = 64
    cfg.write_text(json.dumps(d))
    r = build(tmp_path, agents, training)
    assert not r.ok and r.checker.returncode == 1
    assert "rank r=64" in r.checker.output
    assert not r.zip_path.exists()          # failed builds leave no zip behind


def test_ta_weights_rejected(tmp_path, agents, training):
    h = hash_file(agents / "seller" / "checkpoint" / "adapter_model.safetensors")
    with pytest.raises(SubmissionError, match="identical to TA LoRA agents/_ta/seller"):
        build(tmp_path, agents, training, ta_hashes={h: "agents/_ta/seller/checkpoint/x"})


def test_ta_weights_in_training_rejected(tmp_path, agents, training):
    ta_file = training / "copy.bin"
    ta_file.write_bytes(b"ta-weights")
    h = hash_file(ta_file)
    with pytest.raises(SubmissionError, match="identical to TA LoRA"):
        build(tmp_path, agents, training, ta_hashes={h: "agents/_ta/buyer/x"})


def test_real_ta_hashes_do_not_match_example(tmp_path, agents, training):
    """Uses the downloaded TA weights when present (skipped otherwise)."""
    if not list(REPO.glob("agents/_ta/*/checkpoint/adapter_model.safetensors")):
        pytest.skip("TA weights not downloaded")
    r = build_submission("r00000000", repo=REPO, out_dir=tmp_path / "out", agents_dir=agents,
                         training_dir=training, run_official_checker=False)
    assert not any("TA LoRA weights found" in w for w in r.warnings)


def test_manifest_match_and_mismatch(tmp_path, agents, training):
    hs = {role: hash_file(agents / role / "checkpoint" / "adapter_model.safetensors")
          for role in ("seller", "buyer")}
    m = tmp_path / "m.json"
    m.write_text(json.dumps(hs))
    assert build(tmp_path, agents, training, manifest=m).ok
    m.write_text(json.dumps({"artifact_hashes": {"seller.lora": {"sha256": hs["seller"]},
                                                 "buyer.lora": {"sha256": "sha256:bad"}}}))
    with pytest.raises(SubmissionError, match="buyer: adapter hash"):
        build(tmp_path, agents, training, manifest=m)


def test_manifest_missing_role(tmp_path, agents, training):
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"seller": "sha256:x"}))
    with pytest.raises(SubmissionError, match="buyer"):
        build(tmp_path, agents, training, manifest=m)


def test_unfilled_readme_checker_rejection_is_shown(tmp_path, agents, training):
    (training / "README.md").write_text("# <Title of your approach>\n<student ID> <your name>\n")
    r = build(tmp_path, agents, training)
    assert not r.ok
    assert "fill in the title" in r.checker.output


def test_dry_run_cli_end_to_end(tmp_path, capsys):
    rc = main(["--dry-run", "--repo", str(REPO), "--out-dir", str(tmp_path / "h")])
    out = capsys.readouterr().out
    assert rc == 0 and "DRY-RUN OK" in out and "fill in the title" in out
    n = names(tmp_path / "h" / "dryrun.zip")
    assert "dryrun/agents/seller/checkpoint/adapter_model.safetensors" in n
    assert "dryrun/training/README.md" in n


def test_cli_rejects_bad_student_id(tmp_path, capsys):
    assert main(["--student-id", "R1 3", "--repo", str(REPO), "--out-dir", str(tmp_path)]) == 1
    assert "REJECTED" in capsys.readouterr().out


def test_zip_is_deterministic(tmp_path, agents, training):
    a = hash_file(build(tmp_path, agents, training).zip_path)
    b = hash_file(build(tmp_path, agents, training).zip_path)
    assert a == b
