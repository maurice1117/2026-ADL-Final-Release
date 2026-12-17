"""R091 (LoRA L1, plan EXPERIMENT_PLAN_LORA_L1.md §7.8, ticket 10): DAgger-style data collection for the
endgame fix -- the R088 adapter plays 4 markets of a new economy E7 and its own contexts become training data
(R092, ``l1data --add-runs``).

    python -m adlresearch.l1dagger make-e7            # CPU: write scenarios/generated/items_E7.json, register E7
    python -m adlresearch.l1dagger make-configs       # CPU: write experiments/R091{a..d}_l1_collect.yaml
    python -m adlresearch.l1dagger check              # CPU: config rules + engine seat dry-runs
    python -m adlresearch.l1dagger check-runs         # after the lab run: every R091 run is usable as R092 input

E7 (itemgen seed 107, ``holdout: false``) is a training-data economy only: it is never used for evaluation or
selection. E4-E6 stay market evaluation only, E2 / E3 / H1-H3 stay reserved, R045b is never read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from .config import load_config
from .errors import ResearchError

E7_NAME, E7_SEED, E7_PATH = "E7", 107, "scenarios/generated/items_E7.json"
# file hash of items_E7.json, pinned after make-e7 2026-12-17 (itemgen is byte-identical per seed)
E7_SHA256 = "sha256:01b43c24183b54a66647eff490a9639a7a0f9a2447025b64cf35ba1354f47212"
COLLECT_RUNS = ("R091a", "R091b", "R091c", "R091d")     # plan §7.8: 4 markets, market seeds 0-3
COLLECT_SEEDS = {rid: i for i, rid in enumerate(COLLECT_RUNS)}
COLLECT_VARIANT = "L1"                                   # the R088 seats whose contexts become R092 rows
POLICY_RUN = "R088"                                      # the adapter that plays (on-policy data)
REPLICAS = 3
TURNS_PER_AGENT = 30                                     # 5 rounds x 6 ticks (R085-R088 markets)
EXPECTED_NEW_CONTEXTS = len(COLLECT_RUNS) * REPLICAS * TURNS_PER_AGENT    # 360 (plan §7.8, before exclusions)
BUDGET_PER_RUN = 1.0                                     # plan §7.8: 4 x 1.0 declared
EVAL_ECONOMY_PATHS = ("scenarios/generated/items_E4.json", "scenarios/generated/items_E5.json",
                      "scenarios/generated/items_E6.json")


class L1DaggerError(ResearchError):
    pass


def config_path(rid: str) -> str:
    return f"experiments/{rid}_l1_collect.yaml"


# ============================================================================================ E7 ===

def make_e7(repo: Path, registry_file: str = "experiments/frozen_registry.json") -> dict[str, Any]:
    """Write E7 with itemgen (seed 107), validate it against ITEMS.md and register it, holdout false."""
    from . import itemgen
    from .registry import FrozenRegistry
    out = repo / E7_PATH
    itemgen.write_item_list(out, E7_SEED, repo / itemgen.CATALOG, name_in_file=E7_PATH)
    v = itemgen.validate_item_list(out, itemgen.load_catalog(repo / itemgen.CATALOG))
    if not v["ok"]:
        raise L1DaggerError(f"E7 breaks ITEMS.md rules: {v['errors'][:5]}")
    reg = FrozenRegistry(repo / registry_file, base_dir=repo)
    entry = reg.register(E7_NAME, E7_PATH, kind="item_list", holdout=False)
    reg.save()
    return {"entry": entry, "stats": v["stats"]}


def e7_sha(repo: Path) -> str:
    from .hashing import hash_file
    return hash_file(repo / E7_PATH)


# ====================================================================================== configs ===

def _variant(name: str, seat: str, lora: str, lora_sha: str) -> str:
    persona = ("      path: agents/example_student/buyer/persona_1.md\n"
               "      sha256: \"sha256:2fe1d997c410d18e46d42ae868be43b6b26d72d1f44a3df943c0b2cdaa4a4652\"\n")
    return (f"  - name: {name}\n    seat_name: {seat}\n    lora_ref:\n      path: {lora}\n"
            f"      sha256: \"{lora_sha}\"\n    persona_ref:\n{persona}    replicas: {REPLICAS}\n")


def config_text(rid: str, eco_sha: str) -> str:
    from .l1market import B0_ADAPTER, B0_ADAPTER_SHA256, R088_ADAPTER, R088_ADAPTER_SHA256
    seed = COLLECT_SEEDS[rid]
    return (
        f"# R091 data collection (LoRA L1, plan EXPERIMENT_PLAN_LORA_L1.md §7.8, ticket 10): the R088 adapter plays\n"
        f"# market seed {seed} of E7 (a training-data economy); its own contexts become R092 rows. Not an evaluation.\n"
        f"#   python -m adlresearch.materialize {config_path(rid)} --expect-students 6 --real\n"
        f"run_id: {rid}\n"
        "milestone: L1\n"
        "hypothesis: >\n"
        "  Data collection (plan §7.8, DAgger one round): the contexts R088 reaches on its own, endgame included,\n"
        "  labelled with the avoid_contested rule, fill the gap of R081 / R088D (4 endgame contexts in 882).\n"
        "baseline: none (data collection; same market design as R088a with B0 on the other seat group)\n"
        "variables:\n"
        f"  - \"market seed {seed} of E7 (R091a-d use seeds 0-3)\"\n"
        "metrics:\n"
        "  - \"endgame contexts of the R088 agents (later turn, no positive candidate) -> G-0 needs >= 20 wait labels\"\n"
        "success_criteria: >\n"
        "  Engineering: 1 market finishes, persona hash verified, infra failures < 1% of focal calls. The rows\n"
        "  must pass G-B (R092). No research claim from these runs.\n"
        f"compute_budget_gpu_h: {BUDGET_PER_RUN}   # plan §7.8: 4 x 1.0\n"
        "role: buyer\n"
        "phase: 2\n"
        "item_list:\n"
        f"  path: {E7_PATH}   # E7: training data only (plan §7.8), never evaluation\n"
        f"  sha256: \"{eco_sha}\"\n"
        "rotate: false\n"
        f"seed: {seed}\n"
        "variants:\n"
        + _variant(COLLECT_VARIANT, "SA", R088_ADAPTER, R088_ADAPTER_SHA256)
        + _variant("B0", "SB", B0_ADAPTER, B0_ADAPTER_SHA256))


def make_configs(repo: Path) -> dict[str, Path]:
    sha = e7_sha(repo)
    if E7_SHA256 != "sha256:PENDING" and sha != E7_SHA256:
        raise L1DaggerError(f"{E7_PATH} is {sha}, not the pinned E7 {E7_SHA256}")
    out = {}
    for rid in COLLECT_RUNS:
        p = repo / config_path(rid)
        p.write_text(config_text(rid, sha), encoding="utf-8", newline="\n")
        out[rid] = p
    return out


def check_configs(repo: Path) -> dict[str, Any]:
    """Every R091 config: E7 pinned, R088 on the L1 seats, B0 on the others, seeds 0-3, nothing else differs."""
    from .l1market import R088_ADAPTER, R088_ADAPTER_SHA256, _strip
    problems: list[str] = []
    cfgs = {rid: load_config(repo / config_path(rid)) for rid in COLLECT_RUNS}
    for rid, c in cfgs.items():
        if c.run_id != rid or c.seed != COLLECT_SEEDS[rid]:
            problems.append(f"{rid}: run_id / seed {c.run_id} / {c.seed}")
        if c.item_list.path != E7_PATH or c.item_list.sha256 != E7_SHA256:
            problems.append(f"{rid}: item list must be E7 {E7_PATH} pinned {E7_SHA256}")
        if c.milestone != "L1" or c.role != "buyer" or c.phase != 2 or c.rotate or c.allow_holdout:
            problems.append(f"{rid}: must be L1, buyer, phase 2, rotate false, no holdout")
        by = {v.name: v for v in c.variants}
        l1 = by.get(COLLECT_VARIANT)
        if l1 is None or l1.lora_ref.path != R088_ADAPTER or l1.lora_ref.sha256 != R088_ADAPTER_SHA256:
            problems.append(f"{rid}: {COLLECT_VARIANT} must play {R088_ADAPTER} pinned {R088_ADAPTER_SHA256}")
        if any(v.replicas != REPLICAS for v in c.variants):
            problems.append(f"{rid}: every variant needs {REPLICAS} replicas")
    if not problems:
        ref = {k: v for k, v in _strip(cfgs[COLLECT_RUNS[0]]).items() if k not in ("seed", "variables")}
        for rid in COLLECT_RUNS[1:]:
            d = {k: v for k, v in _strip(cfgs[rid]).items() if k not in ("seed", "variables")}
            if d != ref:
                problems.append(f"{rid} differs from {COLLECT_RUNS[0]} beyond run_id, seed and texts: "
                                f"{sorted(k for k in set(d) | set(ref) if d.get(k) != ref.get(k))}")
    if problems:
        raise L1DaggerError("R091 config rules: " + "; ".join(problems))
    return cfgs


def dry_run(repo: Path, cfgs: dict[str, Any], registry_path: Path) -> dict[str, Any]:
    """Engine ``--dry-run`` seat plan of each config (CPU): 1 market of 10 buyers, the 6 focal seats."""
    from .budget import BudgetLedger
    from .launch import check_launch
    from . import materialize as mz
    from .l1market import STUDENTS
    from .registry import FrozenRegistry
    reg = FrozenRegistry(registry_path, base_dir=repo)
    found = reg.find(E7_PATH)
    if not found or found[0] != E7_NAME or found[1]["holdout"] or found[1]["sha256"] != E7_SHA256:
        raise L1DaggerError(f"{E7_PATH} must be registered as {E7_NAME} (holdout false, {E7_SHA256})")
    out = {}
    for rid, cfg in cfgs.items():
        plan = check_launch(cfg, ledger=BudgetLedger(repo / "tmp" / "l1dagger_no_runs"), registry=reg, base_dir=repo)
        m = mz.materialize(cfg, plan, repo_root=repo)
        r = mz._engine(m, ["--dry-run"])
        if r.returncode != 0:
            raise L1DaggerError(f"{rid}: engine dry-run failed: {r.stderr.strip()[-400:]}")
        mz.check_seats(m, r.stdout, mz.expected_seats(m, students=STUDENTS))
        plans = mz.parse_plan(r.stdout)
        if len(plans) != 1:
            raise L1DaggerError(f"{rid}: expected 1 market, got {len(plans)}")
        out[rid] = plans[0]
    return out


# ================================================================================== collection runs ===

def collect_agents(manifest: dict[str, Any]) -> set[str]:
    """Engine agent-id prefixes (``SA_r1_buyer``) of the R088 seats."""
    return {a["agent_id"] for a in manifest.get("agents", []) if a.get("variant") == COLLECT_VARIANT}


def is_collect_agent(agent: str, prefixes: set[str]) -> bool:
    return any(agent == p or agent.startswith(p + "_") for p in prefixes)


def check_collection_run(run_dir: Path) -> dict[str, Any]:
    """A run is R092 input only if it is a completed R091 run on E7 whose L1 seats played the pinned R088
    adapter; anything on an evaluation economy (E4-E6) or R045b is refused."""
    from .l1market import R088_ADAPTER_SHA256
    from .replay46 import check_source
    check_source(run_dir.name, run_dir)
    mp = run_dir / "manifest.json"
    if not mp.is_file():
        raise L1DaggerError(f"{mp} missing")
    m = json.loads(mp.read_text(encoding="utf-8"))
    rid = m.get("run_id")
    if rid not in COLLECT_RUNS or rid != run_dir.name:
        raise L1DaggerError(f"{run_dir}: run {rid!r} is not one of the R091 collection runs {COLLECT_RUNS}")
    if m.get("status") != "completed" or m.get("mock_llm"):
        raise L1DaggerError(f"{run_dir}: status {m.get('status')!r} (mock {m.get('mock_llm')}), not a completed real run")
    item = ((m.get("config") or {}).get("item_list") or {})
    if item.get("path") in EVAL_ECONOMY_PATHS:
        raise L1DaggerError(f"{run_dir}: played an evaluation economy ({item.get('path')}); never training data")
    if item.get("path") != E7_PATH or item.get("sha256") != E7_SHA256:
        raise L1DaggerError(f"{run_dir}: item list {item} is not E7 {E7_SHA256}")
    l1 = [a for a in m.get("agents", []) if a.get("variant") == COLLECT_VARIANT]
    if len(l1) != REPLICAS or any(a.get("lora_hash") != R088_ADAPTER_SHA256 for a in l1):
        raise L1DaggerError(f"{run_dir}: the {COLLECT_VARIANT} seats did not all play R088 ({R088_ADAPTER_SHA256})")
    return {"run_id": rid, "agents": sorted(collect_agents(m)), "gpu_h": m.get("gpu_h")}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.l1dagger", description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("make-e7", "make-configs", "check", "check-runs"))
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--registry", default="experiments/frozen_registry.json")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    try:
        if a.cmd == "make-e7":
            r = make_e7(root, a.registry)
            print(f"[r091] E7 registered: {r['entry']}; {r['stats']}")
        elif a.cmd == "make-configs":
            for rid, p in make_configs(root).items():
                print(f"[r091] wrote {p}")
        elif a.cmd == "check":
            cfgs = check_configs(root)
            plans = dry_run(root, cfgs, root / a.registry)
            for rid, p in plans.items():
                print(f"[r091] {rid} OK: seed {cfgs[rid].seed}; buyers {p['buyers']}")
        else:
            rd = Path(a.runs_dir) if Path(a.runs_dir).is_absolute() else root / a.runs_dir
            for rid in COLLECT_RUNS:
                r = check_collection_run(rd / rid)
                print(f"[r091] {rid} usable: agents {r['agents']}; gpu_h {r['gpu_h']}")
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
