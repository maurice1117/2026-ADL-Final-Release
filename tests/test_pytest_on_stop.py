"""Stop hook (.claude/hooks/pytest_on_stop.py): which files count as this session's, which tests they select.

The hook lives under the git-ignored .claude/, so on a checkout without it these tests are skipped.
"""
import importlib.util
import io
import json
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parent.parent / ".claude" / "hooks" / "pytest_on_stop.py"
pytestmark = pytest.mark.skipif(not HOOK.is_file(), reason="local Stop hook not installed")


@pytest.fixture(scope="module")
def hook():
    spec = importlib.util.spec_from_file_location("pytest_on_stop", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tool_line(name, **inp):
    return json.dumps({"message": {"content": [{"type": "tool_use", "name": name, "input": inp}]}})


def test_only_this_sessions_files_count(hook, tmp_path):
    """2026-12-27: another session's half-written sellerfidelity.py blocked this session's stop twice."""
    t = tmp_path / "t.jsonl"
    t.write_text("\n".join([
        tool_line("Edit", file_path="D:\\repo\\adlresearch\\preflight.py"),
        tool_line("Bash", command="python - <<'EOF'\nPath('adlresearch/lab_lint.py').write_text(s)\nEOF"),
        tool_line("PowerShell", command="git add adlresearch\\\\\\\\preflight.py"),               # doubled separators
        tool_line("Read", file_path="D:\\repo\\adlresearch\\sellermarket.py"),          # read only: not ours
        json.dumps({"message": {"content": "adlresearch/sellerfidelity.py is broken"}}),   # prose: not ours
        "not json",
    ]), encoding="utf-8")
    changed = ["adlresearch/lab_lint.py", "adlresearch/preflight.py", "adlresearch/sellerfidelity.py",
               "adlresearch/sellermarket.py"]
    assert hook.mine(changed, hook.session_tool_text(str(t))) == ["adlresearch/lab_lint.py", "adlresearch/preflight.py"]


def test_unreadable_transcript_keeps_every_file(hook, tmp_path):
    changed = ["adlresearch/preflight.py"]
    assert hook.session_tool_text(None) is None
    assert hook.session_tool_text(str(tmp_path / "missing.jsonl")) is None
    assert hook.mine(changed, None) == changed


@pytest.fixture
def tree(tmp_path):
    files = {
        "tests/test_alpha.py": "from adlresearch import alpha\n",
        "tests/test_beta.py": "from adlresearch.beta import f\nfrom adlresearch import (\n    alpha,\n)\n",
        "tests/test_gamma.py": "import json\n",
        "tests/conftest.py": "",
        "training/tests/test_sft.py": "from training import sft\n",
        "training/tests/make_fixtures.py": "",
    }
    for name, text in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return tmp_path


def test_select_tests(hook, tree):
    sel = lambda *f: hook.select_tests(list(f), tree)
    assert sel("adlresearch/alpha.py") == ["tests/test_alpha.py", "tests/test_beta.py"]
    assert sel("adlresearch/beta.py") == ["tests/test_beta.py"]
    assert sel("training/sft.py") == ["training/tests/test_sft.py"]
    assert sel("tests/test_gamma.py") == ["tests/test_gamma.py"]
    assert sel("tests/test_deleted.py") == []                      # a deleted test file is not passed to pytest
    assert sel("adlresearch/untested.py") == []
    assert sel("adlresearch/alpha.py", "tests/test_gamma.py") == [
        "tests/test_alpha.py", "tests/test_beta.py", "tests/test_gamma.py"]


@pytest.mark.parametrize("shared", ["pyproject.toml", "tests/conftest.py", "adlresearch/__init__.py",
                                    "training/tests/make_fixtures.py"])
def test_shared_files_select_the_full_suite(hook, tree, shared):
    assert hook.select_tests(["adlresearch/alpha.py", shared], tree) == [hook.FULL]


def test_timeout_fits_the_full_suite_and_the_settings(hook):
    """The full suite took 545 s on 2026-12-27; the old 480 s limit could never finish it."""
    assert hook.TIMEOUT_S > 545
    settings = json.loads((HOOK.parents[1] / "settings.json").read_text(encoding="utf-8"))
    limits = [h["timeout"] for e in settings["hooks"]["Stop"] for h in e["hooks"] if "pytest_on_stop" in h["command"]]
    assert limits and all(hook.TIMEOUT_S < t for t in limits)


def test_other_sessions_change_does_not_run_pytest(hook, tmp_path, monkeypatch):
    t = tmp_path / "t.jsonl"
    t.write_text(tool_line("Edit", file_path="README.md"), encoding="utf-8")
    monkeypatch.setattr(hook, "changed_files", lambda: ["adlresearch/sellerfidelity.py"])
    monkeypatch.setattr(hook.subprocess, "run", lambda *a, **k: pytest.fail("pytest must not run"))
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps({"transcript_path": str(t)})))
    assert hook.main() == 0
