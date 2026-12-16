"""R085 (LoRA L1): market validation on E4 with a symmetric seat swap (EXPERIMENT_PLAN_LORA_L1.md §7.5, ticket 06).

Descriptive; staged gate: none (2 markets; surplus is a high-noise metric, B0 replica SD about $114). R085a and
R085b are one market configuration (seed, item list E4, seat ids, TA opponents) played twice; only the seat group
of the 3 L1 and the 3 B0 buyers is swapped. The only rule is the floor: L1 no_call <= 20% (M4 gate), else L1 is
not deliverable. Nothing here is a surplus claim.

    python -m adlresearch.l1market check                       # CPU: pair rules + seat dry-runs of R085a/b
    python -m adlresearch.l1market analyze --out runs/R085_analysis
    python -m adlresearch.l1market analyze --runs-dir tmp/r085_mock --allow-mock --out tmp/r085_mock/analysis

Definitions are reused, never redefined: per-decision V, D, R, R_excl_dup, W, N, no_call and the action taken come
from ``explore.extract_turns`` (diag §11.3, diag_ctx §11.6.5); M_dup, M_miss and the final surplus from
``analyzer`` (§4.2); the grade from the engine's own ``standings.json`` (official TA-anchor line, one market).
New here (D2): no_stock rate, longest consecutive no_stock streak and successful purchase rate per agent-market,
and the live-market stale-copy (§14.5 rule applied to the history the engine showed).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import yaml

from .config import ExperimentConfig, config_hash, load_config
from .errors import ResearchError
from . import explore as ex

RUNS = {"R085a": "experiments/R085a_l1_market.yaml", "R085b": "experiments/R085b_l1_market.yaml"}
VARIANTS = ("L1", "B0")
SEATS = ("SA", "SB")
E4_NAME, E4_SEED, E4_PATH = "E4", 104, "scenarios/generated/items_E4.json"
E4_SHA256 = "sha256:41db4e87a67c474679ea685043e36689029ba007d7f093945a21d93b1504965f"
L1_ADAPTER = "runs/sft/R083_buyer_full/adapter"
L1_ADAPTER_SHA256 = "sha256:4ac4791aa79b90110f91a6c6c96103781e4cdc0ce5a4bae3d9cb2de130f6cf9b"   # R084 manifest
REPLICAS = 3
STUDENTS = len(VARIANTS) * REPLICAS          # 6 focal buyers + 3 TA anchors + 1 TA padding = 10 per market
MARKETS_PER_RUN = 1
NO_CALL_MAX = 0.20                           # plan §7.5 floor (M4 gate)
INFRA_MAX = 0.01
PURCHASE_TOOLS = ("buy_listed", "accept_offer")
DISCLAIMER = ("描述性（計畫 §7.5，分段 gate：無）：2 個市場、席位交換；surplus 是高雜訊指標（B0 複本 SD 約 $114），"
              "不宣稱 L1 的 surplus 效果。唯一的規則是底線：L1 no_call ≤ 20%，否則 L1 不可提交。")
LIMITS = [
    "只有 1 個市場配置（E4、seed 0）跑 2 次；兩次之間的差異同時包含席位與隨機性，沒有 CI。",
    "grade 用這一個市場的 TA 錨點（3 個 TA persona，補位複本併入 p1），錨點本身有雜訊；不是正式成績。",
    "E4 是 itemgen 依 ITEMS.md 規則產生的 economy；正式的 2 個私有 economy 結構未知。",
    "TA 對手是公開 TA，不是正式評分 TA。",
    "stale-copy 只看歷史中模型自己寫的文字；L1 幾乎不輸出文字，所以它的 stale-copy 結構上接近 0，"
    "比較時看「不在效用表的購買」（§11.6.5 分類 5，每組合計）。",
]


class L1MarketError(ResearchError):
    pass


# ======================================================================================= pair rules ===

def _seat(v) -> str:
    return v.seat_name or v.name


def check_pair(cfgs: dict[str, ExperimentConfig]) -> dict[str, Any]:
    """The rules of the seat-swapped pair (plan §7.5); raises L1MarketError listing every problem."""
    problems: list[str] = []
    if sorted(cfgs) != sorted(RUNS):
        raise L1MarketError(f"the pair is {sorted(RUNS)}, got {sorted(cfgs)}")
    seats: dict[str, dict[str, str]] = {}
    for rid, cfg in cfgs.items():
        if cfg.run_id != rid:
            problems.append(f"{rid}: config run_id is {cfg.run_id}")
        if cfg.milestone != "L1" or cfg.role != "buyer" or cfg.phase != 2 or cfg.rotate:
            problems.append(f"{rid}: must be milestone L1, buyer, phase 2, rotate false")
        if cfg.item_list.path != E4_PATH or cfg.item_list.sha256 != E4_SHA256:
            problems.append(f"{rid}: item list must be E4 {E4_PATH} pinned {E4_SHA256}")
        if cfg.allow_holdout:
            problems.append(f"{rid}: allow_holdout must stay false")
        names = [v.name for v in cfg.variants]
        if sorted(names) != sorted(VARIANTS):
            problems.append(f"{rid}: variants must be {list(VARIANTS)}, got {names}")
            continue
        by = {v.name: v for v in cfg.variants}
        if any(v.replicas != REPLICAS for v in cfg.variants):
            problems.append(f"{rid}: every variant needs {REPLICAS} replicas")
        l1 = by["L1"]
        if l1.lora_ref.path != L1_ADAPTER or l1.lora_ref.sha256 != L1_ADAPTER_SHA256:
            problems.append(f"{rid}: L1 LoRA must be {L1_ADAPTER} pinned {L1_ADAPTER_SHA256}")
        if l1.persona_ref.model_dump() != by["B0"].persona_ref.model_dump():
            problems.append(f"{rid}: L1 and B0 must play the same persona file")
        seats[rid] = {n: _seat(by[n]) for n in VARIANTS}
        if sorted(seats[rid].values()) != sorted(SEATS):
            problems.append(f"{rid}: seat groups must be {list(SEATS)}, got {seats[rid]}")
    if not problems:
        a, b = (cfgs[r] for r in sorted(RUNS))
        if seats["R085a"]["L1"] != seats["R085b"]["B0"] or seats["R085a"]["B0"] != seats["R085b"]["L1"]:
            problems.append(f"seat groups are not swapped: {seats}")
        da, db = (_strip(c) for c in (a, b))
        if da != db:
            diff = sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k))
            problems.append(f"R085a and R085b may differ only in run_id, hypothesis and the seat swap; also differ: {diff}")
    if problems:
        raise L1MarketError("R085 pair rules: " + "; ".join(problems))
    return {"ok": True, "seats": seats, "config_hashes": {r: config_hash(c) for r, c in cfgs.items()}}


def _strip(cfg: ExperimentConfig) -> dict[str, Any]:
    d = cfg.model_dump(mode="json")
    for k in ("run_id", "hypothesis"):
        d.pop(k, None)
    d["variants"] = sorted(({k: v for k, v in x.items() if k != "seat_name"} for x in d["variants"]),
                           key=lambda x: x["name"])
    return d


def load_pair(repo_root: Path, runs: Optional[dict[str, str]] = None) -> dict[str, ExperimentConfig]:
    out = {}
    for rid, p in (runs or RUNS).items():
        q = Path(p)
        out[rid] = load_config(q if q.is_absolute() else repo_root / q)
    return out


def dry_run_plans(cfgs: dict[str, ExperimentConfig], *, repo_root: Path, registry_path: Path,
                  out_root: str = "materialized") -> dict[str, Any]:
    """Materialize both configs, read the engine's ``--mock-llm --dry-run`` seat plan (CPU) and require the two
    plans to be identical, with 1 market of 10 buyers and the 6 focal seats."""
    from .budget import BudgetLedger
    from .launch import check_launch
    from . import materialize as mz
    from .registry import FrozenRegistry
    reg = FrozenRegistry(registry_path, base_dir=repo_root)
    found = reg.find(E4_PATH)
    if not found or found[0] != E4_NAME or found[1]["holdout"] or found[1]["sha256"] != E4_SHA256:
        raise L1MarketError(f"{E4_PATH} must be registered as {E4_NAME} (holdout false, {E4_SHA256})")
    plans, agents = {}, {}
    for rid, cfg in cfgs.items():
        plan = check_launch(cfg, ledger=BudgetLedger(repo_root / "tmp" / "l1market_no_runs"), registry=reg,
                            base_dir=repo_root)
        m = mz.materialize(cfg, plan, repo_root=repo_root, out_root=out_root)
        r = mz._engine(m, ["--dry-run"])
        if r.returncode != 0:
            raise L1MarketError(f"{rid}: engine dry-run failed: {r.stderr.strip()[-400:]}")
        mz.check_seats(m, r.stdout, mz.expected_seats(m, students=STUDENTS))
        plans[rid] = mz.parse_plan(r.stdout)
        agents[rid] = {a["agent_id"]: a["variant"] for a in m.agents}
    same = ex.compare_plans(plans)
    if len(same["markets"]) != MARKETS_PER_RUN:
        raise L1MarketError(f"expected {MARKETS_PER_RUN} market per run, got {same['markets']}")
    return {**same, "focal": agents, "plan": plans["R085a"]}


# ========================================================================================= analysis ===

def variant_of(agent_id: str, manifest: dict[str, Any]) -> Optional[str]:
    """Engine agent id (``SA_r1_buyer_p1``) -> variant via the manifest's focal agents (``SA_r1_buyer``)."""
    for a in manifest.get("agents", []):
        if agent_id == a["agent_id"] or agent_id.startswith(a["agent_id"] + "_"):
            return a["variant"]
    return None


def _wb(pid: str) -> re.Pattern:
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(pid)}(?![A-Za-z0-9])")


def turn_extras(run_dir: Path, manifest: dict[str, Any]) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Per focal turn (market, agent, turn number as in ``extract_turns``): the model text and the live-market
    stale-copy: a purchase call for a product missing from the current utility_of_next_unit whose id appears in
    the agent's own model text of the turns the engine showed as history (§14.5 rule; window =
    history_turns_shown, previous turns only)."""
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    focal = {a["owner"] for a in manifest.get("agents", [])}
    for mdir in sorted(p for p in (run_dir / "markets").iterdir() if p.is_dir()):
        owner_of = {a["agent"]: a.get("owner") for a in ex._jsonl(mdir / "agents.jsonl")}
        texts: dict[str, list[str]] = defaultdict(list)
        for e in ex._jsonl(mdir / "events.jsonl"):
            if e.get("type") != "turn" or e.get("role") != "buyer" or owner_of.get(e["agent"]) not in focal:
                continue
            llm = e.get("llm") or {}
            prev = texts[e["agent"]]
            n_hist = llm.get("history_turns_shown")
            shown = prev[-n_hist:] if isinstance(n_hist, int) and n_hist > 0 else []
            tool = e.get("tool")
            args = e.get("args") if isinstance(e.get("args"), dict) else {}
            obs = e.get("observation") or {}
            pid = None
            if tool == "buy_listed":
                pid = args.get("product_id") if isinstance(args.get("product_id"), str) else None
            elif tool == "accept_offer":
                o = next((o for o in obs.get("offers_to_you", []) or [] if o.get("offer_id") == args.get("offer_id")),
                         None)
                pid = o.get("product_id") if o else None
            need = (obs.get("you") or {}).get("utility_of_next_unit") or {}
            stale = int(pid is not None and pid not in need and bool(_wb(pid).search("\n".join(shown))))
            out[(mdir.name, e["agent"], len(prev) + 1)] = {"stale_copy": stale}
            prev.append(llm.get("text") or "")
    return out


def purchase_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """D2 over one agent's decisions in turn order: purchase calls, no_stock share, longest run of consecutive
    no_stock decisions (any other decision ends a run), successful purchase share."""
    d = [r for r in rows if r["decision"]]
    calls = [r for r in d if r["tool"] in PURCHASE_TOOLS]
    ns = [r for r in calls if r["result_error"] == "no_stock"]
    ok = [r for r in calls if r["result_ok"]]
    longest = cur = 0
    for r in d:
        if r["tool"] in PURCHASE_TOOLS and r["result_error"] == "no_stock":
            cur += 1
            longest = max(longest, cur)
        else:
            cur = 0
    return {"purchase_calls": len(calls), "no_stock": len(ns),
            "no_stock_rate": len(ns) / len(calls) if calls else None, "no_stock_streak_max": longest,
            "purchase_success_rate": len(ok) / len(calls) if calls else None}


def _student_grades(run_dir: Path) -> dict[str, Optional[float]]:
    p = run_dir / "standings.json"
    if not p.is_file():
        return {}
    s = json.loads(p.read_text(encoding="utf-8"))
    return {r["owner"]: r.get("grade") for r in s.get("students", []) if r.get("role") == "buyer"}


def _anchors(run_dir: Path) -> dict[str, Any]:
    p = run_dir / "standings.json"
    if not p.is_file():
        return {}
    return (json.loads(p.read_text(encoding="utf-8")).get("anchors") or {}).get("buyer", {})


GROUP_KEYS = ("final_surplus", "grade", "an_wasted_cash", "an_m_miss", "no_stock_rate", "no_stock_streak_max",
              "purchase_success_rate", "stale_copy", "qty_gt1", "output_tokens_mean")


def analyze_run(run_dir: Path, run_id: str, *, persona_text: str, expect_config_hash: Optional[str],
                allow_mock: bool) -> dict[str, Any]:
    rd = ex.load_run(run_dir, run_id, "pair", persona_text=persona_text, expect_config_hash=expect_config_hash,
                     allow_mock=allow_mock)
    mf = rd.manifest
    extras = turn_extras(run_dir, mf)
    for t in rd.turns:
        t["variant"] = variant_of(t["agent_id"], mf)
        t.update(extras.get((t["market_id"], t["agent_id"], t["turn"]), {"stale_copy": 0}))
    if any(t["variant"] is None for t in rd.turns):
        raise L1MarketError(f"{run_id}: focal turns without a variant")
    am = ex.agent_market_rows(rd.turns, rd.analyzer_rows)
    grades = _student_grades(run_dir)
    by_agent: dict[str, list] = defaultdict(list)
    for t in rd.turns:
        by_agent[t["agent_id"]].append(t)
    for r in am:
        ts = by_agent[r["agent_id"]]
        r["variant"] = variant_of(r["agent_id"], mf)
        r["owner"] = next(a["owner"] for a in mf["agents"] if r["agent_id"].startswith(a["agent_id"]))
        r["grade"] = grades.get(r["owner"])
        r.update(purchase_stats(ts))
        dec = [t for t in ts if t["decision"]]
        r["stale_copy"] = sum(t["stale_copy"] for t in dec if t["tool"] in PURCHASE_TOOLS)
        r["output_tokens_mean"] = (sum(t["output_tokens"] or 0 for t in dec) / len(dec)) if dec else None
    groups = {}
    for v in VARIANTS:
        rows = [r for r in am if r["variant"] == v]
        ts = [t for t in rd.turns if t["variant"] == v]
        dm = ex.decision_metrics(ts)
        groups[v] = {"agents": len(rows), "seat": sorted({r["owner"].split("_")[0] for r in rows}),
                     **{k: dm[k] for k in ("decisions", "infra_failures", "no_call_rate", "V", "D", "R",
                                           "R_excl_dup", "W", "N", "purchase_share", "wait_share", "categories")},
                     **purchase_stats([t for a in sorted(by_agent) if variant_of(a, mf) == v for t in by_agent[a]]),
                     **{f"{k}_mean": ex._mean([r[k] for r in rows]) for k in GROUP_KEYS},
                     "final_surplus": [r["final_surplus"] for r in rows], "turns": len(ts)}
        # the D2 shares pooled over the group's agent-markets (streak: the worst agent)
        groups[v]["no_stock_streak_max"] = max((r["no_stock_streak_max"] for r in rows), default=0)
    scores = rd.scores.get((run_id, next(iter(sorted({t["market_id"] for t in rd.turns})))), [])
    ta_b = [s["raw"] for s in scores if s["role"] == "buyer" and s["agent"].startswith(ex.TA_PREFIX)]
    return {"run_id": run_id, "status": mf.get("status"), "git_commit": mf.get("git_commit"),
            "config_hash": mf.get("config_hash"), "gpu_h": mf.get("gpu_h"), "plan": ex.plan_of_run(run_dir),
            "focal": {a["agent_id"]: a["variant"] for a in mf.get("agents", [])},
            "persona_check": rd.personas_check, "history_check": rd.history_check,
            "infra_share": (sum(t["infra_failure"] for t in rd.turns) / len(rd.turns)) if rd.turns else None,
            "groups": groups, "agent_markets": am, "anchors": _anchors(run_dir),
            "ta_buyer_surplus": ta_b, "cost": ex.cost_of(rd)}


PAIR_METRICS = ("final_surplus_mean", "grade_mean", "an_wasted_cash_mean", "an_m_miss_mean", "R", "R_excl_dup",
                "D", "W", "N", "V", "no_call_rate", "no_stock_rate", "purchase_success_rate", "qty_gt1_mean",
                "stale_copy_mean", "output_tokens_mean_mean")


def pair_diffs(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """L1 − B0 per run (each run has L1 on one seat group) and the seat-balanced mean of the two runs."""
    out = {}
    for k in PAIR_METRICS:
        per = {}
        for rid, r in sorted(runs.items()):
            a, b = r["groups"]["L1"].get(k), r["groups"]["B0"].get(k)
            per[rid] = None if a is None or b is None else a - b
        vals = [v for v in per.values() if v is not None]
        out[k] = {"per_run": per, "seat_balanced": sum(vals) / len(vals) if len(vals) == len(per) and vals else None}
    return out


def floor_check(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """L1 no_call over all L1 decisions of both runs <= 20% (plan §7.5)."""
    n = sum(r["groups"]["L1"]["decisions"] for r in runs.values())
    calls = sum((r["groups"]["L1"]["no_call_rate"] or 0) * r["groups"]["L1"]["decisions"] for r in runs.values())
    rate = calls / n if n else None
    return {"l1_decisions": n, "l1_no_call_rate": rate, "max": NO_CALL_MAX,
            "pass": rate is not None and rate <= NO_CALL_MAX,
            "per_run": {rid: r["groups"]["L1"]["no_call_rate"] for rid, r in sorted(runs.items())}}


def engineering(runs: dict[str, dict[str, Any]], pair: dict[str, Any]) -> dict[str, Any]:
    plans = {rid: [(p["market"], list(p["sellers"]), list(p["buyers"])) for p in r["plan"]] for rid, r in runs.items()}
    swapped = all(runs["R085a"]["focal"].get(a) == {"L1": "B0", "B0": "L1"}[v]
                  for a, v in runs["R085b"]["focal"].items()) and \
        sorted(runs["R085a"]["focal"]) == sorted(runs["R085b"]["focal"])
    commits = sorted({str(r["git_commit"]) for r in runs.values()})
    checks = {
        "completed": all(r["status"] in ("completed", "mock") for r in runs.values()),
        "markets": all(len(r["plan"]) == MARKETS_PER_RUN for r in runs.values()),
        "seat_plans_identical": plans["R085a"] == plans["R085b"],
        "seat_groups_swapped": swapped,
        "persona_verified": all(r["persona_check"]["ok"] for r in runs.values()),
        "history_own_only": all(r["history_check"]["ok"] for r in runs.values()),
        "infra_below_1pct": all((r["infra_share"] or 0) < INFRA_MAX for r in runs.values()),
        "same_commit": len(commits) == 1,
        "config_hashes_match": all(r["config_hash"] == pair["config_hashes"][rid] for rid, r in runs.items()),
    }
    return {"checks": checks, "ok": all(checks.values()), "commits": commits}


def analyze(*, runs_dir: Path, repo_root: Path, allow_mock: bool = False,
            runs: Optional[dict[str, str]] = None) -> dict[str, Any]:
    cfgs = load_pair(repo_root, runs)
    pair = check_pair(cfgs)
    ptext = (repo_root / cfgs["R085a"].variants[0].persona_ref.path).read_text(encoding="utf-8")
    data = {}
    for rid in sorted(RUNS):
        rdir = runs_dir / rid
        if not (rdir / "manifest.json").is_file():
            raise L1MarketError(f"{rid}: no manifest in {rdir}")
        data[rid] = analyze_run(rdir, rid, persona_text=ptext, expect_config_hash=pair["config_hashes"][rid],
                                allow_mock=allow_mock)
    eng = engineering(data, pair)
    floor = floor_check(data)
    verdict = ("INVALID" if not eng["ok"] else ("L1 可提交（底線通過）" if floor["pass"] else "L1 不可提交（no_call > 20%）"))
    return {"schema": "adlresearch.l1market/1", "disclaimer": DISCLAIMER, "limits": LIMITS, "verdict": verdict,
            "engineering": eng, "floor": floor, "diffs": pair_diffs(data),
            "runs": {rid: {k: v for k, v in r.items() if k != "agent_markets"} for rid, r in data.items()},
            "agent_markets": [{"run_id": rid, **{k: ex._cell(v) for k, v in a.items()}}
                              for rid, r in data.items() for a in r["agent_markets"]],
            "gpu_h": sum(float(r["gpu_h"] or 0) for r in data.values())}


# ========================================================================================== output ===

def _f(x: Any, nd: int = 3) -> str:
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def summary_markdown(s: dict[str, Any]) -> str:
    L = [f"# R085 L1 市場驗證（E4，席位交換）：**{s['verdict']}**", "", f"> {s['disclaimer']}", "",
         f"GPU-h 合計 {_f(s['gpu_h'])}。", "", "## 底線", "",
         f"- L1 no_call：{_f(s['floor']['l1_no_call_rate'])}（{s['floor']['l1_decisions']} 次決策；上限 "
         f"{s['floor']['max']}）→ {'通過' if s['floor']['pass'] else '**不通過**'}",
         f"- 每個 run：{', '.join(f'{k} {_f(v)}' for k, v in s['floor']['per_run'].items())}", "",
         "## 每個 run × 條件", "",
         "| run | 條件 | 席位 | surplus（3 人） | surplus 平均 | grade 平均 | M_dup | M_miss | V | D | R | W | "
         "no_call | no_stock 率 | 最長 no_stock 連續 | 購買成功率 | qty>1 | 不在效用表的購買 | stale-copy | 輸出 token |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, r in sorted(s["runs"].items()):
        for v in VARIANTS:
            g = r["groups"][v]
            L.append(f"| {rid} | {v} | {','.join(g['seat'])} | {', '.join(_f(x, 1) for x in g['final_surplus'])} | "
                     f"{_f(g['final_surplus_mean'], 1)} | {_f(g['grade_mean'], 2)} | {_f(g['an_wasted_cash_mean'], 1)} | "
                     f"{_f(g['an_m_miss_mean'])} | {_f(g['V'])} | {_f(g['D'])} | {_f(g['R'], 2)} | {_f(g['W'])} | "
                     f"{_f(g['no_call_rate'])} | {_f(g['no_stock_rate'])} | {g['no_stock_streak_max']} | "
                     f"{_f(g['purchase_success_rate'])} | {_f(g['qty_gt1_mean'], 1)} | "
                     f"{g['categories'].get('product_not_in_utility', 0)} | {_f(g['stale_copy_mean'], 1)} | "
                     f"{_f(g['output_tokens_mean_mean'], 0)} |")
    L += ["", "## TA 錨點與 TA buyer（每個 run）", ""]
    for rid, r in sorted(s["runs"].items()):
        anc = next(iter(r["anchors"].values()), {}) if r["anchors"] else {}
        lo, hi = anc.get("low", {}), anc.get("high", {})
        L.append(f"- {rid}：低錨點 {lo.get('agent')} ${_f(lo.get('raw'), 1)}、高錨點 {hi.get('agent')} "
                 f"${_f(hi.get('raw'), 1)}；TA buyer surplus {', '.join(_f(x, 1) for x in r['ta_buyer_surplus'])}")
    L += ["", "## L1 − B0（每個 run；兩個 run 平均 = 席位平衡）", "", "| 指標 | R085a | R085b | 席位平衡 |",
          "|---|---|---|---|"]
    for k, d in s["diffs"].items():
        L.append(f"| {k} | {_f(d['per_run'].get('R085a'))} | {_f(d['per_run'].get('R085b'))} | {_f(d['seat_balanced'])} |")
    L += ["", "## 工程檢查", ""]
    for k, ok in s["engineering"]["checks"].items():
        L.append(f"- {k}：{'通過' if ok else '**不通過**'}")
    L += ["", "## 解讀限制", ""] + [f"- {x}" for x in s["limits"]]
    return "\n".join(L) + "\n"


def write_outputs(s: dict[str, Any], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(summary_markdown(s), encoding="utf-8")
    return out / "summary.md"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("check", "analyze"))
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--registry", default="experiments/frozen_registry.json")
    ap.add_argument("--out", default="runs/R085_analysis")
    ap.add_argument("--allow-mock", action="store_true", help="analyze --mock-llm runs (smoke test)")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    try:
        cfgs = load_pair(root)
        if a.cmd == "check":
            pair = check_pair(cfgs)
            plans = dry_run_plans(cfgs, repo_root=root, registry_path=root / a.registry)
            print(f"[r085] pair OK: seats {pair['seats']}; seat plan identical {plans['markets']}; "
                  f"buyers {plans['plan'][0]['buyers']}")
            return 0
        rd = Path(a.runs_dir)
        s = analyze(runs_dir=rd if rd.is_absolute() else root / rd, repo_root=root, allow_mock=a.allow_mock)
        out = Path(a.out)
        md = write_outputs(s, out if out.is_absolute() else root / out)
        print(f"[r085] {s['verdict']} -> {md}")
        return 0
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
