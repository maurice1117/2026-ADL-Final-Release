"""Lint a lab command list before it is handed over (the /lab-run checklist, AGENTS.md #14 and #15).

    python -m adlresearch.lab_lint <commands.md> [--sha <40-char sha>] [--milestone <M>] [--resume-run <RUN>]
        [--runs-dir runs] [--lab-caps experiments/lab_caps.yaml] [--no-git]

Runs on the laptop, CPU only. In a markdown file only the fenced code blocks are read (prose may say
"do not use pkill"); a file without fences is read whole. Shell comments are ignored. Any FAIL -> exit 1.

Each rule is a mistake that reached the lab machine once: `git fetch fork` (the lab remote is `origin`),
`git pull` on a detached HEAD, a short sha, `pkill`, `pip install -e .`, an archive copied to the WSL
~/Desktop, a GPU command before preflight, a declared GPU-h that does not fit the cap.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from .preflight import FAIL, LAB_DESKTOP, PASS, WARN, Check, Probes, check_budget

BUDGET_FLAG = re.compile(r"--(?:budget|declared)-gpu-h[ =]+([0-9]*\.?[0-9]+)")


def code_lines(text: str) -> list[str]:
    """Command lines only: fenced blocks if there are any, minus comments and blank lines."""
    lines, fenced, inside = text.splitlines(), [], False
    for l in lines:
        if l.lstrip().startswith("```"):
            inside = not inside
        elif inside:
            fenced.append(l)
    out = []
    for l in (fenced if "```" in text else lines):
        l = re.sub(r"(^|\s)#.*$", "", l).rstrip()
        if l.strip():
            out.append(l)
    return out


def _rule(name: str, bad: list[str], ok: str, hint: str) -> Check:
    return Check(name, FAIL if bad else PASS, "; ".join(b.strip()[:90] for b in bad[:3]) if bad else ok,
                 hint if bad else "")


def check_pushed(p: Probes, repo: str | Path, sha: str) -> Check:
    r = p.run(["git", "-C", str(repo), "branch", "-r", "--contains", sha])
    if not r.ok:
        return Check("pushed", WARN, "could not ask git which remote branches contain the sha")
    ok = any(b.strip().startswith("fork/") for b in r.out.splitlines())
    return Check("pushed", PASS if ok else FAIL, "on " + ", ".join(b.strip() for b in r.out.splitlines() if b.strip())
                 if r.out.strip() else "on no remote branch",
                 "" if ok else "git push fork <branch> first (run `git fetch fork` if it was pushed elsewhere)")


def lint(text: str, *, sha: str | None = None, milestone: str | None = None, resume_run: str | None = None,
         runs_dir: str | Path = "runs", caps_path: str | Path = "experiments/lab_caps.yaml") -> list[Check]:
    L = code_lines(text)
    grep = lambda pat: [l for l in L if re.search(pat, l)]
    checks = [
        _rule("remote", grep(r"git\s+fetch\s+fork\b"), "no `git fetch fork`",
              "the lab remote is `origin`: write `git fetch origin`"),
        _rule("no_pull", grep(r"git\s+pull\b"), "no `git pull`",
              "the lab checkout is a detached HEAD: `git fetch origin && git checkout <full sha>`"),
        _rule("no_pkill", grep(r"\bpkill\b"), "no `pkill`",
              "check the PPID, make sure no other experiment runs, then `kill <PID>`"),
        _rule("no_editable_install", grep(r"pip\s+install\s+(-e\b|--editable\b)"), "no `pip install -e`",
              'use pip install --force-reinstall --no-deps "<pkg>==<version>"'),
    ]

    targets = [m for l in L for m in re.findall(r"git\s+checkout\s+(\S+)", l)]
    bad = [t for t in targets if not re.fullmatch(r"[0-9a-f]{40}", t) or (sha and t != sha)]
    checks.append(_rule("full_sha", bad, f"{len(targets)} checkout(s), all the full sha" if targets else "no git checkout",
                        f"write the full 40-character sha{' ' + sha if sha else ''} (git rev-parse HEAD, pushed)"))

    bad = [l for l in L if "~/Desktop" in l and LAB_DESKTOP not in l]
    bad += [l for l in L if re.search(r"\bmv\b.*adl_return", l)]
    packs = [i for i, l in enumerate(L) if re.search(r"adlresearch\.sync\s+pack\b", l)]
    if packs and not any(LAB_DESKTOP in l for l in L[packs[-1] + 1:]):
        bad.append(L[packs[-1]] + "   <- no copy to the Windows desktop after this")
    checks.append(_rule("desktop", bad, "archive copied to the Windows desktop" if packs else "no pack step",
                        f"after packing: DESK={LAB_DESKTOP} with the xdg-user-dir fallback, then cp (not mv) "
                        "(AGENTS.md #14)"))

    declared = [(i, float(m)) for i, l in enumerate(L) if "adlresearch.preflight" not in l
                for m in BUDGET_FLAG.findall(l)]
    pre = [i for i, l in enumerate(L) if "adlresearch.preflight" in l]
    late = [L[i] for i, _ in declared if not pre or i < pre[0]]
    checks.append(_rule("preflight_first", late, "preflight comes before the GPU command" if declared
                        else "no budgeted GPU command", "put `python -m adlresearch.preflight ...` before it "
                        "and have the user paste the output back"))

    values = sorted({v for l in L for v in map(float, BUDGET_FLAG.findall(l))})
    if milestone is None:
        checks.append(Check("budget", PASS if not values else WARN,
                            "declared GPU-h: " + ", ".join(f"{v:g}" for v in values) if values else "no budget flag",
                            "pass --milestone to check it against lab_caps.yaml" if values else ""))
    elif not values:
        checks.append(Check("budget", FAIL, "no --budget-gpu-h / --declared-gpu-h written out",
                            "always write the flag: the defaults are old caps"))
    elif len(values) > 1:
        checks.append(Check("budget", FAIL, "different declared values: " + ", ".join(f"{v:g}" for v in values),
                            "preflight and the run command must declare the same number"))
    else:
        checks.append(check_budget(runs_dir, caps_path, milestone, values[0], run=resume_run,
                                   expect="resume" if resume_run else None))
    return checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.lab_lint", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--sha")
    ap.add_argument("--milestone")
    ap.add_argument("--resume-run", help="RUN being resumed: its own hours are not counted twice")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--lab-caps", default="experiments/lab_caps.yaml")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--no-git", action="store_true", help="skip asking git whether --sha is on the fork remote")
    a = ap.parse_args(argv)
    checks = lint(Path(a.file).read_text(encoding="utf-8"), sha=a.sha, milestone=a.milestone,
                  resume_run=a.resume_run, runs_dir=a.runs_dir, caps_path=a.lab_caps)
    if a.sha and not a.no_git:
        checks.append(check_pushed(Probes(), a.repo, a.sha))
    for c in checks:
        print(f"[{c.status}] {c.name}: {c.detail}")
        if c.hint and c.status != PASS:
            print(f"       -> {c.hint}")
    n = sum(c.status == FAIL for c in checks)
    print(f"\n{n} FAIL" + ("  -> fix the command list before handing it over" if n else ""))
    return 1 if n else 0


if __name__ == "__main__":
    raise SystemExit(main())
