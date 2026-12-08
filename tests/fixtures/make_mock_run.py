"""Regenerate tests/fixtures/mock_run_p1 (a tiny --mock-llm run: B0 + B1 x1 seller, P1, 1 market).

    python tests/fixtures/make_mock_run.py

Uses stand-in files in a temp dir for B1's persona (the real Strategy persona does not exist
yet). Drops the human-readable transcript.md copies to keep the fixture small.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from adlresearch import BudgetLedger, check_launch, load_config  # noqa: E402
from adlresearch import materialize as mz  # noqa: E402

OUT = REPO / "tests" / "fixtures" / "mock_run_p1"


def _scrub(path: Path, repl: dict) -> None:
    """Remove machine-local absolute paths from the manifest."""
    import json

    def walk(x):
        if isinstance(x, str):
            for a, b in repl.items():
                x = x.replace(a, b)
            return x
        if isinstance(x, list):
            return [walk(i) for i in x]
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        return x
    path.write_text(json.dumps(walk(json.loads(path.read_text(encoding="utf-8"))), indent=2,
                               sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    ex = REPO / "agents" / "example_student" / "seller"
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "strategy.md").write_text("Always price above cost.\n", encoding="utf-8")
        d = yaml.safe_load((REPO / "experiments" / "R000_seller.yaml").read_text(encoding="utf-8"))
        d["rotate"] = False
        d["variants"] = [
            {"name": "B0", "lora_ref": str(ex / "checkpoint"), "persona_ref": str(ex / "persona_1.md"), "replicas": 1},
            {"name": "B1", "lora_ref": str(ex / "checkpoint"), "persona_ref": str(t / "strategy.md"), "replicas": 1},
        ]
        (t / "cfg.yaml").write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
        cfg = load_config(t / "cfg.yaml")
        plan = check_launch(cfg, ledger=BudgetLedger(t / "runs"), base_dir=REPO)
        res = mz.run_all(cfg, plan, repo_root=REPO, runs_dir=t / "runs", out_root=f"materialized/_fixture")
        if OUT.exists():
            shutil.rmtree(OUT)
        shutil.copytree(res["run_dir"], OUT)
        _scrub(OUT / "manifest.json", {str(t): "<standins>", str(t).replace("\\", "/"): "<standins>",
                                       str(REPO): "<repo>", str(REPO).replace("\\", "/"): "<repo>"})
    shutil.rmtree(REPO / "materialized" / "_fixture", ignore_errors=True)
    for f in OUT.rglob("transcript.md"):
        f.unlink()
    print("wrote", OUT, sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()), "bytes")


if __name__ == "__main__":
    main()
