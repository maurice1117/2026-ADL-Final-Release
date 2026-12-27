"""lab_lint: the /lab-run hand-over checklist (AGENTS.md #14, #15) run over a command list."""
import json

import pytest

from adlresearch import lab_lint as ll
from adlresearch import preflight as pf

SHA = "0123456789abcdef0123456789abcdef01234567"
FENCE = "`" * 3

GOOD = f"""
**實驗室 WSL bash：更新**（說明文字可以提到 pkill 和 git pull，不算違規）
{FENCE}bash
cd ~/adl && source .venv/bin/activate
git fetch origin && git checkout {SHA} && git log --oneline -1
{FENCE}
**實驗室 WSL bash：preflight**
{FENCE}bash
python -m adlresearch.preflight --mode eval --sha {SHA} --run R900 --expect new --milestone MX --budget-gpu-h 1.0 --smoke
{FENCE}
**實驗室 WSL bash：執行**
{FENCE}bash
python -m adlresearch.l1heldout run --adapter ~/a --budget-gpu-h 1.0 --vllm-cmd "vllm serve x"   # 不用 pkill
{FENCE}
**實驗室 WSL bash：打包**
{FENCE}bash
python -m adlresearch.sync pack runs/R900 --out ~/adl_return_R900.tar.gz
DESK=/mnt/c/Users/oplab/Desktop; [ -d "$DESK" ] || DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"
cp ~/adl_return_R900*.tar.gz "$DESK"/ && ls -lh "$DESK"/adl_return_R900*.tar.gz
{FENCE}
"""


@pytest.fixture
def lab(tmp_path):
    runs = tmp_path / "runs"
    (runs / "R800").mkdir(parents=True)
    (runs / "R800" / "manifest.json").write_text(json.dumps({
        "schema": "adlresearch.manifest/1", "run_id": "R800", "milestone": "MX",
        "gpu_model": "NVIDIA GeForce RTX 3090", "gpu_h": 0.5}), encoding="utf-8")
    caps = tmp_path / "lab_caps.yaml"
    caps.write_text("milestones:\n  MX: 2.5\n", encoding="utf-8")
    return runs, caps


def fails(text, **kw):
    return {c.name for c in ll.lint(text, **kw) if c.status == pf.FAIL}


def test_good_list_passes(lab):
    runs, caps = lab
    assert fails(GOOD, sha=SHA, milestone="MX", runs_dir=runs, caps_path=caps) == set()


@pytest.mark.parametrize("old,new,rule", [
    ("git fetch origin", "git fetch fork", "remote"),                    # R082: lab remote is origin
    ("git fetch origin && git checkout", "git pull && git checkout", "no_pull"),
    (f"git checkout {SHA}", f"git checkout {SHA[:7]}", "full_sha"),
    (f"git checkout {SHA}", "git checkout round1-research-infra", "full_sha"),
    ("cd ~/adl &&", "pkill -f vllm; cd ~/adl &&", "no_pkill"),
    ("cd ~/adl &&", "pip install -e . && cd ~/adl &&", "no_editable_install"),
    ('cp ~/adl_return_R900*.tar.gz "$DESK"/', "cp ~/adl_return_R900*.tar.gz ~/Desktop/", "desktop"),
    ("python -m adlresearch.preflight --mode eval", "echo skip", "preflight_first"),
])
def test_each_rule_fails_alone(lab, old, new, rule):
    runs, caps = lab
    assert old in GOOD
    assert fails(GOOD.replace(old, new), sha=SHA, milestone="MX", runs_dir=runs, caps_path=caps) == {rule}


def test_desktop_copy_must_follow_pack(lab):
    """R082: the archive went to the WSL ~/Desktop, invisible from Windows (AGENTS.md #14)."""
    cut = GOOD[:GOOD.index("DESK=")] + FENCE + "\n"
    assert fails(cut) == {"desktop"}
    mv = GOOD.replace("cp ~/adl_return", "mv ~/adl_return")
    assert fails(mv) == {"desktop"}


def test_sha_must_match_the_given_one():
    other = "f" * 40
    assert fails(GOOD, sha=other) == {"full_sha"}


def test_budget_against_caps(lab):
    runs, caps = lab
    cap, spent = 2.5, 0.5                                  # the fixture's cap and its one lab manifest
    kw = dict(milestone="MX", runs_dir=runs, caps_path=caps)
    fits = cap - spent
    ok = GOOD.replace("--budget-gpu-h 1.0", f"--budget-gpu-h {fits}")
    assert fails(ok, **kw) == set()
    assert fails(GOOD.replace("--budget-gpu-h 1.0", f"--budget-gpu-h {fits + 0.5}"), **kw) == {"budget"}
    # resuming R800: its own spend is covered by the declared value
    assert fails(GOOD.replace("--budget-gpu-h 1.0", f"--budget-gpu-h {cap}"), resume_run="R800", **kw) == set()
    # the two places must agree: preflight says 1.0, the run says 1.5
    two = GOOD.replace('--budget-gpu-h 1.0 --vllm-cmd', '--budget-gpu-h 1.5 --vllm-cmd')
    assert fails(two, **kw) == {"budget"}
    # with a milestone, the flag must be written out (the defaults are old caps)
    assert fails(GOOD.replace(" --budget-gpu-h 1.0", ""), **kw) == {"budget"}
    assert fails(GOOD, milestone="NOPE", runs_dir=runs, caps_path=caps) == {"budget"}
    assert "budget" not in fails(GOOD.replace("--budget-gpu-h", "--declared-gpu-h"), **kw)


def test_plain_text_without_fences_is_linted_whole():
    assert fails("git fetch fork\ngit checkout main\n") == {"remote", "full_sha"}


def test_pushed_check_uses_fork_remote():
    class P(pf.Probes):
        def __init__(self, out): self.out = out
        def run(self, argv, timeout=pf.CMD_TIMEOUT_S):
            assert argv[:1] == ["git"] and "--contains" in argv and SHA in argv
            return pf.CmdResult(0, self.out)
    assert ll.check_pushed(P("  fork/round1-research-infra\n"), ".", SHA).status == pf.PASS
    c = ll.check_pushed(P("  origin/main\n"), ".", SHA)
    assert c.status == pf.FAIL and "git push fork" in c.hint


def test_cli(tmp_path, lab, capsys):
    runs, caps = lab
    f = tmp_path / "cmds.md"
    f.write_text(GOOD, encoding="utf-8")
    args = [str(f), "--milestone", "MX", "--runs-dir", str(runs), "--lab-caps", str(caps), "--no-git"]
    assert ll.main(args + ["--sha", SHA]) == 0
    f.write_text(GOOD.replace("git fetch origin", "git fetch fork"), encoding="utf-8")
    assert ll.main(args + ["--sha", SHA]) == 1
    assert "[FAIL] remote" in capsys.readouterr().out
