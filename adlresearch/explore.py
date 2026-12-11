"""R045 (= R042-E): exploratory matched-market validation (EXPERIMENT_PLAN Round 2 §13).

Exploratory: the original R042 (M4-pilot) stays blocked by §11.4, and nothing here is confirmatory.
Each persona (B0, P-AB, P-AB') plays its own full E1 market runs (R045a/b/c) and builds its own history;
the runs differ only in the persona file (same seed, item list, seat names, replicas, LoRA, TA opponents),
so economy e<k> of every run is the same matched market configuration up to the point where the
focal buyers' decisions diverge.

    python -m adlresearch.explore validate experiments/R045_set.yaml            # CPU: configs + seat dry-runs
    python -m adlresearch.explore analyze  experiments/R045_set.yaml --out runs/R045_analysis
    python -m adlresearch.explore analyze  experiments/R045_set.yaml --runs-dir tmp/r045_smoke \
        --allow-mock --no-reference --out tmp/r045_smoke/analysis              # smoke test on mock runs

Definitions are reused, never redefined: per-decision V, D, R, R_excl_dup, W, N come from
``adlresearch.diag`` (§11.3: ``score_generation`` + ``acc_for`` + ``metrics_of``) applied to the action the
agent actually took; the error taxonomy is ``diag_ctx.classify`` (§11.6.5); M_dup, M_miss, M_negbuy, M_fail,
M_qv and the final buyer surplus (``raw_score``) come from ``adlresearch.analyzer`` (§4.2).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import yaml

from .config import ExperimentConfig, config_hash, load_config
from .errors import ConfigError, ResearchError
from .hashing import hash_bytes, hash_file

SCHEMA = "adlresearch.explore/1"
TA_PREFIX = "ta_"
EXPLORATORY = ("探索性（R042-E）：不是 R042、不是確認性實驗、不改變 §11.4 對 R044 的判定；"
               "3 個 matched configuration 不足以做統計推論，只報點估計、逐 configuration 結果與雜訊下限。")
# config fields that may differ between the runs of a matched set (everything else must be identical)
FREE_TOP = {"run_id", "hypothesis"}
FREE_VARIANT = {"name", "persona_ref"}
DETECT_USD = (50.0, 20.0)       # effect sizes used only to size a possible extension (plan §5 / §13.7)


class ExploreError(ResearchError):
    pass


# ================================================================================== matched set ===

@dataclass
class ExploreSet:
    path: Path
    set_id: str
    alias: str
    milestone: str
    baseline: str
    repeats: int
    runs: dict[str, str]                       # run_id -> config path (repo-relative)
    allowed_item_lists: list[str]
    reference: Optional[dict[str, Any]] = None
    configs: dict[str, ExperimentConfig] = field(default_factory=dict)

    def label(self, run_id: str) -> str:
        return self.configs[run_id].variants[0].name

    @property
    def baseline_run(self) -> str:
        return next(r for r in self.runs if self.label(r) == self.baseline)


def load_set(path: str | Path, repo_root: str | Path = ".") -> ExploreSet:
    p = Path(path)
    root = Path(repo_root)
    try:
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"{p}: cannot read matched set ({e})") from None
    need = {"set_id", "milestone", "baseline", "repeats", "runs", "allowed_item_lists"}
    if not need <= set(d):
        raise ConfigError(f"{p}: missing keys {sorted(need - set(d))}")
    es = ExploreSet(p, str(d["set_id"]), str(d.get("alias") or d["set_id"]), str(d["milestone"]),
                    str(d["baseline"]), int(d["repeats"]), {str(k): str(v) for k, v in d["runs"].items()},
                    [str(x) for x in d["allowed_item_lists"]], d.get("reference"))
    for rid, cpath in es.runs.items():
        cp = Path(cpath)
        es.configs[rid] = load_config(cp if cp.is_absolute() else root / cp)
    return es


def _strip(cfg: ExperimentConfig) -> dict[str, Any]:
    d = cfg.model_dump(mode="json")
    for k in FREE_TOP:
        d.pop(k, None)
    d["variants"] = [{k: v for k, v in x.items() if k not in FREE_VARIANT} for x in d["variants"]]
    return d


def validate_set(es: ExploreSet, *, registry: Any = None, repo_root: str | Path = ".") -> dict[str, Any]:
    """Every rule of a matched set (§13.4); raises ExploreError listing all problems."""
    root = Path(repo_root)
    problems: list[str] = []
    if len(es.runs) < 2:
        problems.append("a matched set needs at least 2 runs")
    labels, persona_hashes, ref = {}, {}, None
    for rid, cfg in es.configs.items():
        if cfg.run_id != rid:
            problems.append(f"{rid}: config run_id is {cfg.run_id}")
        if cfg.milestone != es.milestone:
            problems.append(f"{rid}: milestone {cfg.milestone} != set milestone {es.milestone}")
        if len(cfg.variants) != 1:
            problems.append(f"{rid}: exactly one variant (the focal persona) per run, got {len(cfg.variants)}")
            continue
        v = cfg.variants[0]
        if not v.seat_name:
            problems.append(f"{rid}: seat_name must be set (same seat ids in every run)")
        if not v.persona_ref.sha256 or not v.lora_ref.sha256 or not cfg.item_list.sha256:
            problems.append(f"{rid}: persona, LoRA and item list must be pinned by sha256")
        if v.persona_ref.sha256:
            pp = Path(v.persona_ref.path)
            pp = pp if pp.is_absolute() else root / pp
            if not pp.is_file():
                problems.append(f"{rid}: persona {v.persona_ref.path} missing")
            elif hash_file(pp) != v.persona_ref.sha256:
                problems.append(f"{rid}: persona {v.persona_ref.path} does not match its pinned hash")
        if cfg.item_list.path.replace("\\", "/") not in es.allowed_item_lists:
            problems.append(f"{rid}: item list {cfg.item_list.path} not in allowed_item_lists "
                            f"{es.allowed_item_lists} (E2/E3 are reserved, H1-H3 are holdout)")
        if cfg.allow_holdout:
            problems.append(f"{rid}: allow_holdout must be false")
        if registry is not None:
            found = registry.find(cfg.item_list.path)
            if (found and found[1].get("holdout")) or (cfg.item_list.sha256 in registry.holdout_hashes()):
                problems.append(f"{rid}: item list is a frozen holdout")
        labels[rid] = v.name
        persona_hashes[rid] = v.persona_ref.sha256
        stripped = _strip(cfg)
        if ref is None:
            ref = (rid, stripped)
        elif stripped != ref[1]:
            diff = sorted(k for k in set(stripped) | set(ref[1]) if stripped.get(k) != ref[1].get(k))
            problems.append(f"{rid} differs from {ref[0]} outside run_id / hypothesis / variant name / "
                            f"persona_ref: {diff}")
    if len(set(labels.values())) != len(labels):
        problems.append(f"persona labels must be distinct: {labels}")
    if len(set(persona_hashes.values())) != len(persona_hashes):
        problems.append("two runs use the same persona file")
    if list(labels.values()).count(es.baseline) != 1:
        problems.append(f"exactly one run must play the baseline {es.baseline!r}")
    if problems:
        raise ExploreError("matched set invalid:\n  - " + "\n  - ".join(problems))
    return {"runs": labels, "persona_hashes": persona_hashes,
            "config_hashes": {r: config_hash(c) for r, c in es.configs.items()},
            "seed": next(iter(es.configs.values())).seed, "repeats": es.repeats}


def compare_plans(plans: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Seat plans (market -> sellers, buyers, in seat order) must be identical across the runs."""
    norm = {r: [(p["market"], list(p["sellers"]), list(p["buyers"])) for p in rows] for r, rows in plans.items()}
    first = next(iter(norm))
    bad = [r for r in norm if norm[r] != norm[first]]
    if bad:
        raise ExploreError(f"seat plans differ from {first}: {bad}")
    return {"identical": True, "markets": [m for m, _, _ in norm[first]], "runs": sorted(norm)}


def plan_of_run(run_dir: Path) -> list[dict[str, Any]]:
    """plan.json the engine wrote (market, sellers, buyers); fall back to agents.jsonl seat order."""
    pj = run_dir / "plan.json"
    if pj.is_file():
        return [{"market": r["market"], "sellers": r["sellers"], "buyers": r["buyers"]}
                for r in json.loads(pj.read_text(encoding="utf-8"))]
    out = []
    for m in sorted(p for p in (run_dir / "markets").iterdir() if p.is_dir()):
        rows = _jsonl(m / "agents.jsonl")
        out.append({"market": m.name, "sellers": [a["agent"] for a in rows if a["role"] == "seller"],
                    "buyers": [a["agent"] for a in rows if a["role"] == "buyer"]})
    return out


def dry_run_plans(es: ExploreSet, *, repo_root: Path, registry_path: Path,
                  out_root: str = "materialized") -> dict[str, list[dict[str, Any]]]:
    """Materialize every config and read the engine's --mock-llm --dry-run seat plan (CPU, no GPU)."""
    from .budget import BudgetLedger
    from .launch import check_launch
    from . import materialize as mz
    from .registry import FrozenRegistry
    plans = {}
    for rid, cfg in es.configs.items():
        plan = check_launch(cfg, ledger=BudgetLedger(repo_root / "tmp" / "explore_no_runs"),
                            registry=FrozenRegistry(registry_path, base_dir=repo_root), base_dir=repo_root)
        m = mz.materialize(cfg, plan, repo_root=repo_root, out_root=out_root, repeats=es.repeats)
        r = mz._engine(m, ["--dry-run"])
        if r.returncode != 0:
            raise ExploreError(f"{rid}: engine dry-run failed: {r.stderr.strip()[-400:]}")
        mz.check_seats(m, r.stdout)
        plans[rid] = mz.parse_plan(r.stdout)
    return plans


# ================================================================================== extraction ===

def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _economy(market_id: str) -> str:
    return market_id.split("_")[0]


def _mentions(text: Any, pid: Optional[str]) -> bool:
    if not pid or not text:
        return False
    s = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(pid)}(?![A-Za-z0-9])", s) is not None


def focal_owners(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {a["owner"]: a for a in manifest.get("agents", [])}


def verify_personas(run_dir: Path, manifest: dict[str, Any], persona_text: Optional[str]) -> dict[str, Any]:
    """Each focal agent's recorded system prompt must carry exactly the run's persona text (real runs).
    Mock runs record no system prompt: then only the manifest hash is checked (materialize already
    re-hashed every copied persona file)."""
    from .diag import extract_persona
    owners = focal_owners(manifest)
    checked, mismatched, unverifiable = 0, [], 0
    for m in sorted(p for p in (run_dir / "markets").iterdir() if p.is_dir()):
        for a in _jsonl(m / "agents.jsonl"):
            if a.get("owner") not in owners:
                continue
            sp = a.get("system_prompt")
            if not sp:
                unverifiable += 1
                continue
            checked += 1
            if persona_text is None or extract_persona(sp) != persona_text.strip():
                mismatched.append(f"{m.name}/{a['agent']}")
    hashes = sorted({a.get("persona_hash") for a in owners.values()})
    return {"system_prompts_checked": checked, "mismatched": mismatched, "unverifiable_mock": unverifiable,
            "manifest_persona_hashes": hashes, "ok": not mismatched and len(hashes) == 1}


def extract_turns(run_dir: Path, run_id: str, persona: str, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per focal-buyer turn: observation -> action -> result, the §11.3 scores of the action taken,
    the §11.6.5 category and the context the agent had (history shown, private state, tokens)."""
    from .diag import PURCHASE_TOOLS, WAIT_REGRET_MIN, acc_for, oracle_summary, score_generation
    from .diag_ctx import CATEGORIES, classify
    owners = focal_owners(manifest)
    out: list[dict[str, Any]] = []
    for mdir in sorted(p for p in (run_dir / "markets").iterdir() if p.is_dir()):
        agents = {a["agent"]: a for a in _jsonl(mdir / "agents.jsonl")}
        varies = {}
        for aid, a in agents.items():
            ov = (a.get("situation") or {}).get("market_overview") or []
            varies[aid] = frozenset(r["product_id"] for r in ov if r.get("quality_varies"))
        state: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "decisions": 0, "ps": "", "bought": set(),
                                                                "cash0": None})
        for e in _jsonl(mdir / "events.jsonl"):
            if e.get("type") != "turn" or e.get("role") != "buyer":
                continue
            a = agents.get(e["agent"]) or {}
            if a.get("owner") not in owners:
                continue
            st = state[e["agent"]]
            st["n"] += 1
            obs = e.get("observation") or {}
            you = obs.get("you") or {}
            if st["cash0"] is None:
                st["cash0"] = you.get("cash")
            llm = e.get("llm") or {}
            outcome = llm.get("outcome")
            forced = outcome == "round_budget_used"
            infra = outcome not in (None, "accepted") and not forced
            decision = not forced and not infra
            tool, args = e.get("tool"), e.get("args") if isinstance(e.get("args"), dict) else {}
            ctx = SimpleNamespace(obs=obs, quality_varies=varies.get(e["agent"], frozenset()))
            orc = oracle_summary(obs, ctx.quality_varies)
            sc = score_generation(ctx, tool, args)
            acc = acc_for(orc["best_net"], sc)
            cat = classify(ctx, {"tool": tool, "args": args})
            res = e.get("result") or {}
            pid = sc["product_id"]
            usage = llm.get("usage") or {}
            row = {
                "run_id": run_id, "persona": persona, "config": _economy(mdir.name), "market_id": mdir.name,
                "agent_id": e["agent"], "replica": (owners[a["owner"]] or {}).get("replica"),
                "round": e.get("round"), "tick": e.get("tick"), "turn": st["n"],
                "turns_left": obs.get("turns_left_this_round"),
                "decision": decision, "forced_wait": forced, "infra_failure": infra, "outcome": outcome,
                "tool": tool or "", "product_id": pid, "qty": args.get("qty"),
                "result_ok": bool(res.get("ok")), "result_error": None if res.get("ok") else res.get("error"),
                "cash": you.get("cash"), "utility_so_far": you.get("utility_so_far"),
                "surplus_so_far": (None if you.get("utility_so_far") is None or st["cash0"] is None
                                   or you.get("cash") is None
                                   else round(you["utility_so_far"] - (st["cash0"] - you["cash"]), 4)),
                "n_items_needed": len(you.get("utility_of_next_unit") or {}),
                "best_net": orc["best_net"], "n_candidates": orc["n_candidates"], "n_positive": orc["n_positive"],
                "V": int(sc["valid"]), "purchase": int(sc["purchase"]), "d_error": int(sc["purchase"] and sc["d_error"]),
                "net": round(sc["net"], 6) if sc["valid"] and sc["purchase"] else 0.0,
                "regret": round(acc.regret, 6), "w_den": acc.w_den, "w_n": acc.w_n,
                "neg_buy": acc.neg, "qty_gt1": int(isinstance(args.get("qty"), int) and args.get("qty", 0) > 1),
                "category": CATEGORIES[cat], "no_call": int(decision and not tool),
                "history_turns_shown": llm.get("history_turns_shown"), "prior_decisions": st["decisions"],
                "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                "text_chars": len(llm.get("text") or "") if llm else None,
                "private_state_in": len(st["ps"]), "private_state_out": len(e.get("private_state") or ""),
                "private_state_changed": int((e.get("private_state") or "") != st["ps"]),
                # where a D-error product also appears (descriptive only; §13.6: no causal reading)
                "pid_bought_before": int(bool(pid) and pid in st["bought"]),
                "pid_in_new_messages": int(_mentions(obs.get("new_messages"), pid)),
                "pid_in_private_state": int(_mentions(st["ps"], pid)),
            }
            out.append(row)
            if decision:
                st["decisions"] += 1
                st["ps"] = e.get("private_state") or ""
            if tool in PURCHASE_TOOLS and res.get("ok") and pid:
                st["bought"].add(pid)
    return out


# ===================================================================================== metrics ===

def _mean(xs: list[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _sd(xs: list[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return statistics.stdev(xs) if len(xs) > 1 else None


def decision_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """§11.3 aggregates over model decisions (forced waits and infra failures excluded and counted)."""
    d = [r for r in rows if r["decision"]]
    n, purch = len(d), sum(r["purchase"] for r in d)
    vp = [r for r in d if r["V"] and r["purchase"]]
    excl = [r for r in d if not (r["purchase"] and r["d_error"])]
    wden = sum(r["w_den"] for r in d)
    tools = Counter(r["tool"] or "(none)" for r in d)
    return {
        "decisions": n, "forced_waits": sum(r["forced_wait"] for r in rows),
        "infra_failures": sum(r["infra_failure"] for r in rows),
        "V": sum(r["V"] for r in d) / n if n else None,
        "D": sum(r["d_error"] for r in d) / purch if purch else None,
        "R": sum(r["regret"] for r in d) / n if n else None,
        "R_excl_dup": sum(r["regret"] for r in excl) / len(excl) if excl else None,
        "W": sum(r["w_n"] for r in d) / wden if wden else None,
        "N": sum(r["neg_buy"] for r in vp) / len(vp) if vp else None,
        "qty_gt1": sum(r["qty_gt1"] for r in d), "no_call_rate": sum(r["no_call"] for r in d) / n if n else None,
        "purchase_share": purch / n if n else None,
        "wait_share": tools.get("wait", 0) / n if n else None,
        "message_share": sum(v for k, v in tools.items() if k in ("send_message", "post_to_room")) / n if n else None,
        "other_share": (n - purch - tools.get("wait", 0)
                        - sum(v for k, v in tools.items() if k in ("send_message", "post_to_room"))) / n if n else None,
        # purchases of a unit worth nothing now (D-error) or with negative expected net (N); counted once
        "unreasonable_buys": sum(1 for r in d if r["d_error"] or r["neg_buy"]),
        "missed_opportunities": sum(r["w_n"] for r in d),
        "history_turns_mean": _mean([r["history_turns_shown"] for r in d]),
        "private_state_use": (sum(1 for r in d if r["private_state_out"] > 0) / n) if n else None,
        "private_state_len_mean": _mean([r["private_state_out"] for r in d]),
        "input_tokens": sum(r["input_tokens"] or 0 for r in d),
        "output_tokens": sum(r["output_tokens"] or 0 for r in d),
        "text_chars_mean": _mean([r["text_chars"] for r in d]),
        "categories": dict(Counter(r["category"] for r in d)),
    }


AM_ANALYZER = ("raw_score", "wasted_cash", "duplicate_units", "m_miss", "m_negbuy", "m_fail", "m_qv",
               "no_call_rate", "budget_left", "unmet_need_value")


def agent_market_rows(turns: list[dict[str, Any]], analyzer_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by = {(r["market_id"], r["agent_id"]): r for r in analyzer_rows}
    groups: dict[tuple, list] = defaultdict(list)
    for t in turns:
        groups[(t["run_id"], t["persona"], t["config"], t["market_id"], t["agent_id"])].append(t)
    out = []
    for (rid, persona, cfg, mid, aid), rows in sorted(groups.items()):
        a = by.get((mid, aid), {})
        dm = decision_metrics(rows)
        dm.pop("categories")
        out.append({"run_id": rid, "persona": persona, "config": cfg, "market_id": mid, "agent_id": aid,
                    "final_surplus": a.get("raw_score"),
                    **{f"an_{k}": a.get(k) for k in AM_ANALYZER if k != "raw_score"}, **dm})
    return out


def market_rows(turns: list[dict[str, Any]], am: list[dict[str, Any]], scores: dict[tuple, list]) -> list[dict[str, Any]]:
    out = []
    keys = sorted({(r["run_id"], r["persona"], r["config"], r["market_id"]) for r in am})
    for rid, persona, cfg, mid in keys:
        mine = [r for r in am if (r["run_id"], r["market_id"]) == (rid, mid)]
        ts = [t for t in turns if (t["run_id"], t["market_id"]) == (rid, mid)]
        dm = decision_metrics(ts)
        sc = scores.get((rid, mid), [])
        ta_b = [s["raw"] for s in sc if s["role"] == "buyer" and s["agent"].startswith(TA_PREFIX)]
        sel = [s["raw"] for s in sc if s["role"] == "seller"]
        out.append({"run_id": rid, "persona": persona, "config": cfg, "market_id": mid, "focal_n": len(mine),
                    "focal_surplus_mean": _mean([r["final_surplus"] for r in mine]),
                    "focal_surplus_sd": _sd([r["final_surplus"] for r in mine]),
                    "ta_buyer_surplus_mean": _mean(ta_b), "seller_profit_mean": _mean(sel),
                    "M_dup_mean": _mean([r["an_wasted_cash"] for r in mine]),
                    "M_miss_mean": _mean([r["an_m_miss"] for r in mine]),
                    **{k: v for k, v in dm.items() if k != "categories"}, "categories": dm["categories"]})
    return out


def round_rows(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Decision quality per (persona, config, round): late-market degradation is read here (descriptive)."""
    groups: dict[tuple, list] = defaultdict(list)
    for t in turns:
        groups[(t["persona"], t["config"], t["round"])].append(t)
    out = []
    for (persona, cfg, rnd), rows in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        dm = decision_metrics(rows)
        last = {}
        for r in rows:                      # last observation of each agent in the round
            last[r["agent_id"]] = r
        out.append({"persona": persona, "config": cfg, "round": rnd, "decisions": dm["decisions"],
                    "V": dm["V"], "D": dm["D"], "R": dm["R"], "W": dm["W"], "N": dm["N"],
                    "purchase_share": dm["purchase_share"], "wait_share": dm["wait_share"],
                    "history_turns_mean": dm["history_turns_mean"],
                    "surplus_so_far_mean": _mean([r["surplus_so_far"] for r in last.values()]),
                    "cash_mean": _mean([r["cash"] for r in last.values()])})
    return out


COMPARE_METRICS = ("focal_surplus_mean", "R", "R_excl_dup", "D", "W", "N", "V", "M_dup_mean", "M_miss_mean",
                   "wait_share", "purchase_share", "ta_buyer_surplus_mean")


def comparisons(markets: list[dict[str, Any]], baseline: str) -> list[dict[str, Any]]:
    """Per matched configuration: persona − baseline; then the mean over configurations and sign counts.
    No CI: 3 configurations are not enough for one (§13.6)."""
    by = {(m["persona"], m["config"]): m for m in markets if not m["run_id"].startswith("REF")}
    personas = sorted({p for p, _ in by} - {baseline})
    configs = sorted({c for _, c in by})
    out = []
    for p in personas:
        for metric in COMPARE_METRICS:
            per = {}
            for c in configs:
                a, b = by.get((p, c)), by.get((baseline, c))
                if a and b and a.get(metric) is not None and b.get(metric) is not None:
                    per[c] = a[metric] - b[metric]
            vals = list(per.values())
            out.append({"comparison": f"{p} − {baseline}", "metric": metric, "per_config": per,
                        "n_configs": len(vals), "mean": _mean(vals), "sd_across_configs": _sd(vals),
                        "min": min(vals) if vals else None, "max": max(vals) if vals else None,
                        "n_positive": sum(v > 0 for v in vals), "n_negative": sum(v < 0 for v in vals)})
    return out


def extension_sizing(comps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """How many matched configurations a paired surplus comparison would need (80% power, two-sided 5%),
    from the across-configuration SD of the differences. n = 3 -> the SD itself is very uncertain."""
    from .metrics import required_economies
    out = []
    for c in comps:
        if c["metric"] != "focal_surplus_mean" or c["sd_across_configs"] is None:
            continue
        out.append({"comparison": c["comparison"], "sd_across_configs": c["sd_across_configs"],
                    **{f"configs_for_{int(d)}usd": required_economies(c["sd_across_configs"], d) for d in DETECT_USD}})
    return out


def noise_floor(markets: list[dict[str, Any]], ref_markets: list[dict[str, Any]], baseline: str,
                economy: str) -> Optional[dict[str, Any]]:
    """Same persona (B0), same seats, seed and engine: R045a e<k> vs the reference run (R011)."""
    a = next((m for m in markets if m["persona"] == baseline and m["config"] == economy), None)
    b = next((m for m in ref_markets if m["config"] == economy), None)
    if not a or not b:
        return None
    return {"economy": economy, "run": a["run_id"], "reference": b["run_id"],
            **{k: {"run": a.get(k), "reference": b.get(k),
                   "diff": (a[k] - b[k]) if a.get(k) is not None and b.get(k) is not None else None}
               for k in ("focal_surplus_mean", "R", "D", "W", "V", "M_dup_mean")}}


# ===================================================================================== analysis ===

@dataclass
class RunData:
    run_id: str
    persona: str
    run_dir: Path
    manifest: dict[str, Any]
    turns: list[dict[str, Any]]
    analyzer_rows: list[dict[str, Any]]
    scores: dict[tuple, list]
    personas_check: dict[str, Any]
    history_check: dict[str, Any]


def history_check(turns: list[dict[str, Any]], window: int = 6) -> dict[str, Any]:
    """History the engine showed can only come from the agent's own earlier decisions in this run:
    history_turns_shown <= min(window, own earlier turns)."""
    bad = [f"{t['market_id']}/{t['agent_id']}/{t['tick']}" for t in turns
           if t["history_turns_shown"] is not None and t["history_turns_shown"] > min(window, t["turn"] - 1)]
    shown = [t for t in turns if t["history_turns_shown"] is not None]
    return {"turns_with_history_info": len(shown), "violations": bad[:20], "n_violations": len(bad),
            "ok": not bad}


def load_run(run_dir: Path, run_id: str, persona: str, *, persona_text: Optional[str],
             expect_config_hash: Optional[str], allow_mock: bool,
             allow_interrupted: bool = False) -> RunData:
    from .analyzer import analyze
    mf_path = run_dir / "manifest.json"
    if not mf_path.is_file():
        raise ExploreError(f"{run_id}: no manifest in {run_dir}")
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    status = mf.get("status")
    if status != "completed" and not (allow_mock and status == "mock") \
            and not (allow_interrupted and status == "interrupted"):
        raise ExploreError(f"{run_id}: status {status!r} (completed runs only; --allow-mock for smoke tests)")
    if expect_config_hash and mf.get("config_hash") != expect_config_hash:
        raise ExploreError(f"{run_id}: manifest config_hash differs from the current config "
                           "(the config changed after the run)")
    turns = extract_turns(run_dir, run_id, persona, mf)
    if not turns:
        raise ExploreError(f"{run_id}: no focal buyer turns in {run_dir}/markets/*/events.jsonl "
                           "(save_trajectories must be on)")
    bundle = analyze(run_dir, mf)
    focal = {a["agent_id"] for a in mf.get("agents", [])}
    scores = {}
    for m in sorted(p for p in (run_dir / "markets").iterdir() if p.is_dir()):
        sp = m / "scores.json"
        scores[(run_id, m.name)] = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else []
    arows = [r for r in bundle.agent_markets if r["role"] == "buyer" and any(r["agent_id"].startswith(f + "_")
                                                                            or r["agent_id"] == f for f in focal)]
    return RunData(run_id, persona, run_dir, mf, turns, arows, scores,
                   verify_personas(run_dir, mf, persona_text), history_check(turns))


def cost_of(rd: RunData) -> dict[str, Any]:
    inf = _jsonl(rd.run_dir / "inference.jsonl")
    focal = {t["agent_id"] for t in rd.turns}
    tok = defaultdict(lambda: [0, 0, 0])
    for r in inf:
        u = r.get("usage") or {}
        g = "focal" if r.get("agent") in focal else ("ta_buyer" if "_buyer" in str(r.get("agent")) else "ta_seller")
        tok[g][0] += 1
        tok[g][1] += int(u.get("input_tokens") or 0)
        tok[g][2] += int(u.get("output_tokens") or 0)
    meta = rd.run_dir / "metadata.json"
    md = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
    n_m = len({t["market_id"] for t in rd.turns})
    return {"run_id": rd.run_id, "status": rd.manifest.get("status"), "gpu_h": rd.manifest.get("gpu_h"),
            "gpu_model": rd.manifest.get("gpu_model"), "wall_time_s": rd.manifest.get("wall_time_s"),
            "sessions": len(rd.manifest.get("sessions") or []), "markets": n_m,
            "engine_duration_s": md.get("duration_s"), "git_commit": rd.manifest.get("git_commit"),
            "git_dirty": rd.manifest.get("git_dirty"),
            "calls_tokens": {g: {"calls": v[0], "input": v[1], "output": v[2]} for g, v in sorted(tok.items())}}


def analyze_set(es: ExploreSet, *, runs_dir: Path, repo_root: Path, allow_mock: bool = False,
                use_reference: bool = True, allow_partial: bool = False) -> dict[str, Any]:
    validation = validate_set(es, repo_root=repo_root)
    data: list[RunData] = []
    missing = []
    for rid, cfg in es.configs.items():
        rdir = runs_dir / rid
        if not (rdir / "manifest.json").is_file():
            missing.append(rid)
            continue
        pp = Path(cfg.variants[0].persona_ref.path)
        text = (pp if pp.is_absolute() else repo_root / pp).read_text(encoding="utf-8")
        data.append(load_run(rdir, rid, es.label(rid), persona_text=text,
                             expect_config_hash=validation["config_hashes"][rid], allow_mock=allow_mock))
    if missing and not allow_partial:
        raise ExploreError(f"runs missing in {runs_dir}: {missing} (--allow-partial for a staged look)")
    if not data:
        raise ExploreError("no run to analyze")
    plans = compare_plans({d.run_id: plan_of_run(d.run_dir) for d in data})
    commits = sorted({str(d.manifest.get("git_commit")) for d in data})
    turns = [t for d in data for t in d.turns]
    am = []
    for d in data:
        am += agent_market_rows(d.turns, d.analyzer_rows)
    scores = {k: v for d in data for k, v in d.scores.items()}
    markets = market_rows(turns, am, scores)
    comps = comparisons(markets, es.baseline)
    ref = None
    if use_reference and es.reference:
        rid = str(es.reference["run_id"])
        rdir = runs_dir / rid
        if (rdir / "manifest.json").is_file():
            rmf = json.loads((rdir / "manifest.json").read_text(encoding="utf-8"))
            base_cfg = es.configs[es.baseline_run]
            pp = Path(base_cfg.variants[0].persona_ref.path)
            ref_data = load_run(rdir, "REF_" + rid, str(es.reference.get("persona", es.baseline)),
                                persona_text=(repo_root / pp).read_text(encoding="utf-8"),
                                expect_config_hash=None, allow_mock=False)
            ref_am = agent_market_rows(ref_data.turns, ref_data.analyzer_rows)
            ref_markets = market_rows(ref_data.turns, ref_am, ref_data.scores)
            econ = str(es.reference.get("economy", "e0"))
            base_rd = next((d for d in data if d.persona == es.baseline), None)
            seat_match = None
            if base_rd is not None:
                mine = [p for p in plan_of_run(base_rd.run_dir) if _economy(p["market"]) == econ]
                theirs = [p for p in plan_of_run(rdir) if _economy(p["market"]) == econ]
                seat_match = [(p["sellers"], p["buyers"]) for p in mine] == [(p["sellers"], p["buyers"]) for p in theirs]
            ref = {"run_id": rid, "economy": econ, "seats_identical": seat_match,
                   "persona_hash": sorted({a.get("persona_hash") for a in rmf.get("agents", [])}),
                   "git_commit": rmf.get("git_commit"),
                   "noise_floor": noise_floor(markets, ref_markets, es.baseline, econ),
                   "markets": ref_markets}
        else:
            ref = {"run_id": rid, "missing": True}
    return {
        "schema": SCHEMA, "set_id": es.set_id, "alias": es.alias, "disclaimer": EXPLORATORY,
        "validation": validation, "runs_present": [d.run_id for d in data], "runs_missing": missing,
        "seat_plans": plans, "git_commits": commits, "same_commit": len(commits) == 1,
        "persona_checks": {d.run_id: d.personas_check for d in data},
        "history_checks": {d.run_id: d.history_check for d in data},
        "cost": [cost_of(d) for d in data],
        "markets": markets, "comparisons": comps, "extension_sizing": extension_sizing(comps),
        "reference": ref, "rounds": round_rows(turns),
        "_turns": turns, "_agent_markets": am,
    }



# ================================================================================ go / no-go ===
# §13.7a (registered 2026-12-11, before any R045 market result): one P-AB market (economy e0) against
# the reference run's B0 market (R011 e0: same seats, seed, LoRA, item list and engine). Thresholds are
# the §4.2 mechanism thresholds and the §4.5 no_call limit, unchanged. A screening rule for whether to
# spend the remaining GPU-h, not a result: one market, three focal agents.

GATE = {"no_call_max": 0.20, "m_dup_drop": 20.0, "m_miss_drop": 0.15, "infra_max": 0.01}


def _view_of_run(rdir: Path, repo_root: Path, economy: str, view: Path) -> tuple[Path, dict[str, Any]]:
    """Directory with only the finished markets of ``economy`` (scores.json present). A completed run is
    read in place; a paused/interrupted one from its engine output, copied (read-only) into ``view``."""
    from .materialize import finished_markets
    mf = json.loads((rdir / "manifest.json").read_text(encoding="utf-8"))
    src = rdir if mf.get("status") in ("completed", "mock") else (
        repo_root / mf["engine_out"] if mf.get("engine_out") else None)
    if src is None or not (src / "markets").is_dir():
        raise ExploreError(f"{rdir.name}: no engine output with markets yet")
    plan = plan_of_run(src)
    want = [p["market"] for p in plan if _economy(p["market"]) == economy]
    done = [m for m in finished_markets(src) if _economy(m) == economy]
    if not want or sorted(want) != sorted(done):
        raise ExploreError(f"{rdir.name}: economy {economy} not finished (planned {want}, finished {done}); "
                           "wait for the market or --resume")
    if view.exists():
        shutil.rmtree(view)
    (view / "markets").mkdir(parents=True)
    shutil.copy2(rdir / "manifest.json", view / "manifest.json")
    for f in ("plan.json", "metadata.json"):
        if (src / f).is_file():
            shutil.copy2(src / f, view / f)
    if (src / "inference.jsonl").is_file():
        rows = [r for r in _jsonl(src / "inference.jsonl")
                if r.get("market") is None or _economy(str(r.get("market"))) == economy]
        (view / "inference.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                              encoding="utf-8")
    for m in done:
        shutil.copytree(src / "markets" / m, view / "markets" / m)
    return view, mf


def _gate_side(rd: RunData) -> dict[str, Any]:
    am = agent_market_rows(rd.turns, rd.analyzer_rows)
    dm = decision_metrics(rd.turns)
    rows = len(rd.turns)
    return {"run_id": rd.run_id, "persona": rd.persona, "markets": sorted({t["market_id"] for t in rd.turns}),
            "focal_agent_markets": len(am),
            "focal_surplus_mean": _mean([r["final_surplus"] for r in am]),
            "focal_surplus": [r["final_surplus"] for r in am],
            "M_dup_mean": _mean([r["an_wasted_cash"] for r in am]),
            "M_dup": [r["an_wasted_cash"] for r in am],
            "M_miss_mean": _mean([r["an_m_miss"] for r in am]),
            "infra_share": dm["infra_failures"] / rows if rows else None,
            **{k: dm[k] for k in ("decisions", "infra_failures", "no_call_rate", "V", "D", "R", "R_excl_dup",
                                   "W", "N", "qty_gt1", "unreasonable_buys", "purchase_share", "wait_share")}}


def gate(es: ExploreSet, run_id: str, *, runs_dir: Path, repo_root: Path, out: Path,
         allow_mock: bool = False) -> dict[str, Any]:
    """§13.7a go/no-go on the finished e0 market of ``run_id`` vs the reference run (R011) e0."""
    if run_id not in es.configs:
        raise ExploreError(f"{run_id} is not in set {es.set_id}: {sorted(es.configs)}")
    if run_id == es.baseline_run:
        raise ExploreError("the go/no-go market is a persona run, not the baseline")
    if not es.reference:
        raise ExploreError(f"set {es.set_id} has no reference run")
    validation = validate_set(es, repo_root=repo_root)
    econ = str(es.reference.get("economy", "e0"))
    rdir, refdir = runs_dir / run_id, runs_dir / str(es.reference["run_id"])
    for d in (rdir, refdir):
        if not (d / "manifest.json").is_file():
            raise ExploreError(f"no manifest in {d}")
    view, mf = _view_of_run(rdir, repo_root, econ, out / "_view" / run_id)
    if mf.get("config_hash") != validation["config_hashes"][run_id]:
        raise ExploreError(f"{run_id}: manifest config_hash differs from the current config")
    cfg = es.configs[run_id]
    pp = Path(cfg.variants[0].persona_ref.path)
    rd = load_run(view, run_id, es.label(run_id),
                  persona_text=(pp if pp.is_absolute() else repo_root / pp).read_text(encoding="utf-8"),
                  expect_config_hash=None, allow_mock=allow_mock, allow_interrupted=True)
    bp = Path(es.configs[es.baseline_run].variants[0].persona_ref.path)
    ref = load_run(refdir, "REF_" + str(es.reference["run_id"]), str(es.reference.get("persona", es.baseline)),
                   persona_text=(bp if bp.is_absolute() else repo_root / bp).read_text(encoding="utf-8"),
                   expect_config_hash=None, allow_mock=allow_mock)
    ref.turns = [t for t in ref.turns if _economy(t["market_id"]) == econ]
    ref.analyzer_rows = [r for r in ref.analyzer_rows if _economy(r["market_id"]) == econ]
    mine = [(p["sellers"], p["buyers"]) for p in plan_of_run(view) if _economy(p["market"]) == econ]
    theirs = [(p["sellers"], p["buyers"]) for p in plan_of_run(refdir) if _economy(p["market"]) == econ]
    x, b = _gate_side(rd), _gate_side(ref)

    def diff(k):
        return (x[k] - b[k]) if x.get(k) is not None and b.get(k) is not None else None

    deltas = {k: diff(k) for k in ("focal_surplus_mean", "M_dup_mean", "M_miss_mean", "D", "R", "R_excl_dup",
                                   "W", "N", "V", "no_call_rate", "qty_gt1", "unreasonable_buys")}
    checks = {"config_valid": True, "seats_identical_to_reference": mine == theirs and bool(mine),
              "persona_check": rd.personas_check.get("ok", False), "history_check": rd.history_check["ok"],
              "infra_share_ok": x["infra_share"] is not None and x["infra_share"] < GATE["infra_max"]}
    dup_ok = deltas["M_dup_mean"] is not None and deltas["M_dup_mean"] <= -GATE["m_dup_drop"]
    miss_ok = deltas["M_miss_mean"] is not None and deltas["M_miss_mean"] <= -GATE["m_miss_drop"]
    no_call_ok = x["no_call_rate"] is not None and x["no_call_rate"] <= GATE["no_call_max"]
    if not all(checks.values()):
        verdict = "INVALID"
        why = "工程檢查未通過（不是研究結果）：" + "、".join(k for k, v in checks.items() if not v)
    elif no_call_ok and (dup_ok or miss_ok):
        verdict = "GO"
        why = ("no_call ≤ 20%，且 " + "、".join(n for n, ok in (("M_dup 降 ≥ $20", dup_ok),
                                                              ("M_miss 降 ≥ 0.15", miss_ok)) if ok))
    else:
        verdict = "NO-GO"
        why = ("no_call > 20%" if not no_call_ok else
               "M_dup 沒有降 ≥ $20，M_miss 也沒有降 ≥ 0.15")
    res = {"schema": SCHEMA + "/gate", "rule": "EXPERIMENT_PLAN §13.7a", "set_id": es.set_id,
           "run_id": run_id, "persona": es.label(run_id), "economy": econ,
           "reference": str(es.reference["run_id"]), "run_status": mf.get("status"),
           "gpu_h": mf.get("gpu_h"), "git_commit": mf.get("git_commit"),
           "reference_git_commit": ref.manifest.get("git_commit"),
           "thresholds": GATE, "checks": checks, "verdict": verdict, "reason": why,
           "conditions": {"no_call_ok": no_call_ok, "m_dup_drop_ok": dup_ok, "m_miss_drop_ok": miss_ok},
           "persona_side": x, "reference_side": b, "deltas": deltas,
           "persona_check": rd.personas_check, "history_check": rd.history_check}
    shutil.rmtree(out / "_view", ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "gate.md").write_text(_gate_md(res), encoding="utf-8")
    return res


def _f(v: Any, nd: int = 3) -> str:
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _gate_md(r: dict[str, Any]) -> str:
    x, b, d = r["persona_side"], r["reference_side"], r["deltas"]
    L = [f"# R045 go/no-go（§13.7a）：{r['run_id']}（{r['persona']}）{r['economy']} vs {r['reference']} {r['economy']}",
         "", f"> {EXPLORATORY}",
         "> 這是「要不要繼續花 GPU-h」的篩選，不是研究結論：只有 1 個市場、3 個 focal agent。", "",
         f"## 判定：**{r['verdict']}**", "", f"理由：{r['reason']}", "",
         "規則（事前登記，門檻沿用 §4.2／§4.5）：GO = no_call ≤ 20%，且 M_dup 平均降 ≥ $20 或 M_miss 平均降 ≥ 0.15；"
         "否則 NO-GO。工程檢查未過 = INVALID（修好後重跑，不是研究結果）。", "",
         "## 工程檢查", ""]
    L += [f"- {k}：{'通過' if v else '未通過'}" for k, v in r["checks"].items()]
    L += [f"- 狀態 {r['run_status']}，GPU-h {_f(r['gpu_h'], 2)}，commit {r['git_commit']}（reference {r['reference_git_commit']}）",
          f"- infra 失敗 {x['infra_failures']} / {x['decisions']} 決策", "",
          "## 指標（focal buyer）", "",
          f"| 指標 | {r['persona']} | {r['reference']} B0 | 差 |", "|---|---|---|---|"]
    for k, nd in (("no_call_rate", 3), ("M_dup_mean", 2), ("M_miss_mean", 3), ("D", 3), ("R", 2),
                  ("R_excl_dup", 2), ("W", 3), ("N", 3), ("qty_gt1", 0), ("unreasonable_buys", 0),
                  ("focal_surplus_mean", 2)):
        L.append(f"| {k} | {_f(x.get(k), nd)} | {_f(b.get(k), nd)} | {_f(d.get(k), nd)} |")
    L += ["", f"- 各 agent surplus：{r['persona']} {[round(v, 2) for v in x['focal_surplus']]}；"
              f"B0 {[round(v, 2) for v in b['focal_surplus']]}",
          f"- 各 agent M_dup：{r['persona']} {[round(v, 2) for v in x['M_dup']]}；B0 {[round(v, 2) for v in b['M_dup']]}",
          "- surplus 只作描述：focal surplus SD 約 $113，1 個市場的 surplus 差不能拿來判斷。", ""]
    return "\n".join(L)

# ====================================================================================== output ===

def _cell(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (dict, list, set, tuple)):
        return json.dumps(sorted(v) if isinstance(v, set) else v, ensure_ascii=False)
    return "" if v is None else v


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: _cell(r.get(k)) for k in cols})


def _f(x: Any, nd: int = 2) -> str:
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def summary_markdown(s: dict[str, Any]) -> str:
    L = [f"# {s['set_id']}（{s['alias']}）：探索性市場驗證", "", f"> {s['disclaimer']}", ""]
    L += [f"- runs：{', '.join(s['runs_present'])}；缺：{', '.join(s['runs_missing']) or '無'}",
          f"- 席位計畫相同：{s['seat_plans']['identical']}（markets {', '.join(s['seat_plans']['markets'])}）",
          f"- git commit：{', '.join(s['git_commits'])}（相同：{s['same_commit']}）", ""]
    L += ["## 檢查", "", "| run | persona 檢查 | system prompt 數 | 歷史檢查 | 違規 |", "|---|---|---|---|---|"]
    for r in s["runs_present"]:
        pc, hc = s["persona_checks"][r], s["history_checks"][r]
        L.append(f"| {r} | {'通過' if pc['ok'] else '失敗'} | {pc['system_prompts_checked']}"
                 f"（mock 無法檢查 {pc['unverifiable_mock']}） | {'通過' if hc['ok'] else '失敗'} | {hc['n_violations']} |")
    L += ["", "## 各市場（focal = 3 個 focal buyer；surplus 單位 $）", "",
          "| run | persona | config | focal surplus 平均 | SD | TA buyer 平均 | R | R_excl_dup | D | W | N | V | "
          "qty>1 | M_dup | M_miss | 購買/wait/訊息 | 決策數 | 強制 wait | infra |",
          "|" + "---|" * 19]
    for m in s["markets"]:
        L.append(f"| {m['run_id']} | {m['persona']} | {m['config']} | {_f(m['focal_surplus_mean'])} | "
                 f"{_f(m['focal_surplus_sd'])} | {_f(m['ta_buyer_surplus_mean'])} | {_f(m['R'])} | "
                 f"{_f(m['R_excl_dup'])} | {_f(m['D'], 3)} | {_f(m['W'], 3)} | {_f(m['N'], 3)} | {_f(m['V'], 3)} | "
                 f"{m['qty_gt1']} | {_f(m['M_dup_mean'])} | {_f(m['M_miss_mean'], 3)} | "
                 f"{_f(m['purchase_share'], 2)}/{_f(m['wait_share'], 2)}/{_f(m['message_share'], 2)} | "
                 f"{m['decisions']} | {m['forced_waits']} | {m['infra_failures']} |")
    L += ["", "## 相對 B0（逐 matched configuration；不做 CI，不作判定）", "",
          "| 比較 | 指標 | 各 config | 平均 | 跨 config SD | 正/負 |", "|---|---|---|---|---|---|"]
    for c in s["comparisons"]:
        per = ", ".join(f"{k}: {_f(v)}" for k, v in sorted(c["per_config"].items()))
        L.append(f"| {c['comparison']} | {c['metric']} | {per} | {_f(c['mean'])} | {_f(c['sd_across_configs'])} | "
                 f"{c['n_positive']}/{c['n_negative']} |")
    ref = s.get("reference")
    if ref and not ref.get("missing"):
        nf = ref.get("noise_floor") or {}
        L += ["", f"## 雜訊下限：B0 同一 configuration 重跑（{nf.get('run')} vs {ref['run_id']}，{ref['economy']}）", "",
              f"- 席位相同：{ref['seats_identical']}；reference commit {ref['git_commit']}", "",
              "| 指標 | 本次 | reference | 差 |", "|---|---|---|---|"]
        for k in ("focal_surplus_mean", "R", "D", "W", "V", "M_dup_mean"):
            if k in nf:
                L.append(f"| {k} | {_f(nf[k]['run'])} | {_f(nf[k]['reference'])} | {_f(nf[k]['diff'])} |")
    if s["extension_sizing"]:
        L += ["", "## 擴大樣本估算（surplus 成對差；跨 3 個 config 的 SD 本身很不準）", "",
              "| 比較 | 跨 config SD | 偵測 $50 需 config 數 | 偵測 $20 需 config 數 |", "|---|---|---|---|"]
        for e in s["extension_sizing"]:
            L.append(f"| {e['comparison']} | {_f(e['sd_across_configs'])} | {e['configs_for_50usd']} | {e['configs_for_20usd']} |")
    L += ["", "## 逐回合決策品質（描述性；不推論因果）", "",
          "| persona | config | round | 決策 | R | D | W | 購買 | wait | 歷史回合 | surplus 累計 |", "|" + "---|" * 11]
    for r in s["rounds"]:
        L.append(f"| {r['persona']} | {r['config']} | {r['round']} | {r['decisions']} | {_f(r['R'])} | {_f(r['D'], 3)} | "
                 f"{_f(r['W'], 3)} | {_f(r['purchase_share'], 2)} | {_f(r['wait_share'], 2)} | "
                 f"{_f(r['history_turns_mean'], 1)} | {_f(r['surplus_so_far_mean'])} |")
    L += ["", "## 成本", "", "| run | 狀態 | GPU-h | GPU | sessions | markets | focal 呼叫/輸入/輸出 token |", "|---|---|---|---|---|---|---|"]
    for c in s["cost"]:
        f = c["calls_tokens"].get("focal", {})
        L.append(f"| {c['run_id']} | {c['status']} | {_f(c['gpu_h'], 3)} | {c['gpu_model']} | {c['sessions']} | "
                 f"{c['markets']} | {f.get('calls', 0)}/{f.get('input', 0)}/{f.get('output', 0)} |")
    L += ["", "## 解讀限制", "",
          "- matched seed 只保證起始狀態、席位、行動順序的亂數流與 vLLM 取樣 seed 相同；focal buyer 一旦做出不同決策，"
          "庫存、價格、訊息與 TA 的反應都會分岔，之後的市場狀態不再相同。",
          "- 同一市場內的 3 個 focal buyer 與所有決策都不是獨立樣本；比較單位是 matched configuration（只有 3 個）。",
          "- R、D、W、N 沿用 §11.3 的單步定義（只看當前 observation 的 oracle），不考慮等待的未來價值或同輪搶購；"
          "在動態市場中是近視（myopic）的決策品質指標，不等於最終 surplus。",
          "- 歷史長度、private_state、商品出現在何處等欄位只作描述，不能據此宣稱因果機制。",
          "- E1 已用於撰寫 persona 與 R044／R044b；本實驗不是 held-out 評估。"]
    return "\n".join(L) + "\n"


def write_outputs(s: dict[str, Any], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    turns, am = s.pop("_turns"), s.pop("_agent_markets")
    _csv(out / "turns.csv", turns)
    _csv(out / "agent_markets.csv", am)
    _csv(out / "markets.csv", s["markets"])
    _csv(out / "rounds.csv", s["rounds"])
    s["outputs_hash"] = hash_bytes(json.dumps({"turns": turns, "am": am}, sort_keys=True, default=str).encode())
    (out / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(summary_markdown(s), encoding="utf-8")
    return out


# ========================================================================================= CLI ===

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.explore", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="config rules + engine seat dry-runs (CPU, no GPU)")
    v.add_argument("set")
    v.add_argument("--repo-root", default=".")
    v.add_argument("--registry", default="experiments/frozen_registry.json")
    v.add_argument("--runs-dir", default="runs", help="where the reference run (R011) lives")
    an = sub.add_parser("analyze", help="metrics + summary from finished runs (CPU)")
    an.add_argument("set")
    an.add_argument("--repo-root", default=".")
    an.add_argument("--runs-dir", default="runs")
    an.add_argument("--out", required=True)
    an.add_argument("--allow-mock", action="store_true", help="accept --mock-llm runs (smoke tests only)")
    an.add_argument("--allow-partial", action="store_true", help="analyze the runs present (staged look)")
    an.add_argument("--no-reference", action="store_true", help="skip the R011 noise-floor comparison")
    g = sub.add_parser("gate", help="§13.7a go/no-go: one finished persona market vs the reference (CPU)")
    g.add_argument("set")
    g.add_argument("--run", required=True, help="persona run (R045b)")
    g.add_argument("--repo-root", default=".")
    g.add_argument("--runs-dir", default="runs")
    g.add_argument("--out", required=True)
    g.add_argument("--allow-mock", action="store_true", help="accept --mock-llm runs (smoke tests only)")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    try:
        es = load_set(a.set, root)
        if a.cmd == "gate":
            rd = Path(a.runs_dir) if Path(a.runs_dir).is_absolute() else root / a.runs_dir
            r = gate(es, a.run, runs_dir=rd, repo_root=root, out=Path(a.out), allow_mock=a.allow_mock)
            print(f"{r['run_id']} {r['economy']}: {r['verdict']} ({r['reason']}) -> {Path(a.out) / 'gate.md'}")
            return 0
        if a.cmd == "validate":
            from .registry import FrozenRegistry
            reg = FrozenRegistry(root / a.registry, base_dir=root)
            rep = validate_set(es, registry=reg, repo_root=root)
            plans = dry_run_plans(es, repo_root=root, registry_path=root / a.registry)
            cmp = compare_plans(plans)
            rep["seat_plans"] = cmp
            if es.reference:
                rdir = root / a.runs_dir / str(es.reference["run_id"])
                econ = str(es.reference.get("economy", "e0"))
                if (rdir / "markets").is_dir():
                    base = [p for p in plans[es.baseline_run] if _economy(p["market"]) == econ]
                    ref = [p for p in plan_of_run(rdir) if _economy(p["market"]) == econ]
                    rep["reference_seats_identical"] = ([(p["sellers"], p["buyers"]) for p in base]
                                                        == [(p["sellers"], p["buyers"]) for p in ref])
                else:
                    rep["reference_seats_identical"] = None
            print(json.dumps(rep, indent=1, ensure_ascii=False))
            print(f"matched set {es.set_id} OK: {len(es.runs)} runs x {len(cmp['markets'])} markets, seat plans identical")
            return 0
        s = analyze_set(es, runs_dir=(root / a.runs_dir) if not Path(a.runs_dir).is_absolute() else Path(a.runs_dir),
                        repo_root=root, allow_mock=a.allow_mock, use_reference=not a.no_reference,
                        allow_partial=a.allow_partial)
        out = write_outputs(s, Path(a.out))
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"analysed {len(s['runs_present'])} runs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
