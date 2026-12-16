"""R080 -- LoRA L1 Oracle Audit (CPU only; plan ``refine-logs/EXPERIMENT_PLAN_LORA_L1.md`` §4).

Checks, before the evaluation oracle's best action is used to make training labels, that its single-step regret
has no major systematic contradiction with market outcomes. Nothing here changes a metric definition:
V/D/R/R_excl_dup/W/N are ``diag.score_generation`` + ``acc_for`` + ``metrics_of`` (the §11.3 evaluation oracle)
and the duplicate-purchase loss is the analyzer's ``wasted_cash``.

Also holds the context categories (§4.3) that R081 (``adlresearch.l1data``) reuses.

    python -m adlresearch.l1audit --runs runs/R011 runs/R045a --out runs/R080
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from . import analyzer, diag
from .diag import TurnCtx
from .errors import ConfigError
from .hashing import hash_file
from .manifest import git_state, write_manifest
from .replay46 import check_source

RUN_ID = "R080"
BOOTSTRAP = 2000
SEED = 0
EPS = 1e-6
NO_STOCK_STOP = 0.5           # plan §4.5 rule 2 (user decision 1): an observational risk signal, not causal
CATEGORIES = ("clean", "bulk", "stale", "trap", "buy", "wait")
FORBIDDEN_DIRS = ("R045_analysis",)   # holds R045b rows


# ===================================================================================== categories (§4.3) ===

def _history_calls(ctx: TurnCtx) -> list[tuple[str, dict[str, Any], Optional[dict[str, Any]]]]:
    """(tool name, arguments, tool result) of every assistant tool call in the shown history."""
    out = []
    for turn in ctx.history:
        results = {m.get("tool_call_id"): m.get("content") for m in turn if m.get("role") == "tool"}
        for m in turn:
            for tc in (m.get("tool_calls") or []) if m.get("role") == "assistant" else []:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                raw = results.get(tc.get("id"))
                try:
                    res = json.loads(raw) if isinstance(raw, str) else None
                except ValueError:
                    res = None
                out.append((fn.get("name"), args if isinstance(args, dict) else {}, res))
    return out


def _history_text(ctx: TurnCtx) -> str:
    return "\n".join(m.get("content") or "" for t in ctx.history for m in t
                     if m.get("role") == "assistant" and isinstance(m.get("content"), str))


def trap_products(obs: dict[str, Any]) -> set[str]:
    """In-stock board products the buyer has no use for (not in ``utility_of_next_unit``)."""
    nxt = obs.get("you", {}).get("utility_of_next_unit", {}) or {}
    return {b["product_id"] for b in obs.get("board", []) or []
            if isinstance(b, dict) and int(b.get("in_stock", 0) or 0) >= 1 and b.get("product_id") not in nxt}


def categories(ctx: TurnCtx) -> dict[str, bool]:
    calls = _history_calls(ctx)
    bought = any(n in diag.PURCHASE_TOOLS and isinstance(r, dict) and r.get("ok") for n, _, r in calls)
    bulk = any(n == "buy_listed" and isinstance(a.get("qty"), int) and a["qty"] > 1 for n, a, _ in calls)
    traps = trap_products(ctx.obs)
    text = _history_text(ctx)
    best = float(ctx.oracle["best_net"])
    return {"clean": not bought, "bulk": bulk, "stale": any(p in text for p in traps), "trap": bool(traps),
            "buy": best > 0, "wait": best <= 0}


# ====================================================================================== statistics ===

def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(xs: list[float], ys: list[float]) -> Optional[float]:
    if len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    return sxy / (sx * sy) if sx and sy else None


def _pct(vals: list[float]) -> Optional[list[float]]:
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    lo, hi = vals[int(0.025 * (len(vals) - 1))], vals[int(round(0.975 * (len(vals) - 1)))]
    return [round(lo, 6), round(hi, 6)]


def boot_spearman(rows: list[dict[str, Any]], x: str, y: str, n_boot: int = BOOTSTRAP, seed: int = SEED
                  ) -> dict[str, Any]:
    """Spearman rho over agent-markets, percentile CI from resampling agent-markets."""
    rng = random.Random(f"r080:{x}:{y}:{seed}")
    xs, ys = [r[x] for r in rows], [r[y] for r in rows]
    stats = []
    for _ in range(n_boot):
        idx = [rng.randrange(len(rows)) for _ in rows]
        stats.append(spearman([xs[i] for i in idx], [ys[i] for i in idx]))
    rho = spearman(xs, ys)
    return {"rho": None if rho is None else round(rho, 6), "ci": _pct(stats), "n": len(rows)}


def boot_ratio(clusters: dict[str, tuple[int, int]], n_boot: int = BOOTSTRAP, seed: int = SEED,
               tag: str = "") -> dict[str, Any]:
    """Ratio of sums (num/den) with a cluster bootstrap: resample clusters (agent-markets)."""
    keys = sorted(clusters)
    num = sum(clusters[k][0] for k in keys)
    den = sum(clusters[k][1] for k in keys)
    rng = random.Random(f"r080-ratio:{tag}:{seed}")
    stats = []
    for _ in range(n_boot):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        d = sum(clusters[k][1] for k in pick)
        stats.append(sum(clusters[k][0] for k in pick) / d if d else None)
    return {"rate": round(num / den, 6) if den else None, "num": num, "den": den, "ci": _pct(stats),
            "clusters": len(keys), "clusters_with_data": sum(1 for k in keys if clusters[k][1])}


def boot_ratio_diff(a: dict[str, tuple[int, int]], b: dict[str, tuple[int, int]], n_boot: int = BOOTSTRAP,
                    seed: int = SEED) -> dict[str, Any]:
    keys = sorted(set(a) | set(b))
    rng = random.Random(f"r080-diff:{seed}")

    def rate(c: dict[str, tuple[int, int]], ks: Iterable[str]) -> Optional[float]:
        ks = list(ks)
        d = sum(c.get(k, (0, 0))[1] for k in ks)
        return sum(c.get(k, (0, 0))[0] for k in ks) / d if d else None

    stats = []
    for _ in range(n_boot):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        ra, rb = rate(a, pick), rate(b, pick)
        stats.append(None if ra is None or rb is None else ra - rb)
    ra, rb = rate(a, keys), rate(b, keys)
    return {"diff": None if ra is None or rb is None else round(ra - rb, 6), "ci": _pct(stats)}


# ======================================================================================== loading ===

def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def guard_source(path: Path) -> None:
    check_source(path.name, path)
    if path.name in FORBIDDEN_DIRS:
        raise ConfigError(f"{path}: contains R045b rows and is never read (plan §3.2)")


def load_run(path: Path) -> dict[str, Any]:
    """Contexts, recorded buyer events (by tid) and buyer scores of one run."""
    guard_source(path)
    run = path.name
    ctxs = diag.load_contexts(path, state_args="engine")
    events: dict[str, dict[str, Any]] = {}
    seq: dict[str, list[dict[str, Any]]] = defaultdict(list)       # (market/agent) -> buyer turns in order
    for ev in sorted((path / "markets").glob("*/events.jsonl")):
        market = ev.parent.name
        for e in _read_jsonl(ev):
            if e.get("type") == "turn" and e.get("role") == "buyer":
                events[f"{market}/{e['agent']}/{e['tick']}"] = e
                seq[f"{market}/{e['agent']}"].append(e)
    scores = {}
    for s in _read_jsonl(path / "scores.jsonl"):
        if s.get("role") == "buyer":
            scores[f"{s['market']}/{s['agent']}"] = s
    wasted = {f"{r['market_id']}/{r['agent_id']}": r.get("wasted_cash")
              for r in analyzer.analyze(path).agent_markets if r.get("role") == "buyer"}
    return {"run": run, "ctxs": ctxs, "events": events, "seq": seq, "scores": scores, "wasted": wasted}


# ======================================================================================== analysis ===

def _streaks(turns: list[dict[str, Any]]) -> list[int]:
    """Lengths of runs of consecutive purchase attempts that failed ``no_stock`` on the same product."""
    out, cur, prod = [], 0, None
    for e in turns:
        res = e.get("result") or {}
        args = e.get("args") or {}
        p = args.get("product_id")
        if e.get("tool") == "accept_offer":
            p = f"offer:{args.get('offer_id')}"
        if e.get("tool") in diag.PURCHASE_TOOLS and res.get("error") == "no_stock":
            if cur and p == prod:
                cur += 1
            else:
                if cur:
                    out.append(cur)
                cur, prod = 1, p
        elif e.get("llm", {}).get("outcome") == "round_budget_used":
            continue                                      # the agent did not act
        else:
            if cur:
                out.append(cur)
            cur, prod = 0, None
    if cur:
        out.append(cur)
    return out


def label_oracle(obs: dict[str, Any], varies, allow=None) -> dict[str, Any]:
    """Training-label oracle (plan §4.2): qty = 1 candidates only; best net; ties broken by EV high, price low,
    then seller_id / offer_id; best <= 0 -> wait. Returns the chosen candidate (or None) and tie info.
    ``allow`` (optional predicate on a candidate) restricts the candidates (R088's contention rule)."""
    nxt = obs.get("you", {}).get("utility_of_next_unit", {}) or {}
    cands = [c for c in diag.oracle_candidates(obs, varies) if c["qty"] == 1 and (allow is None or allow(c))]
    if not cands:
        return {"best": None, "net": 0.0, "ties": 0}
    top = max(c["net"] for c in cands)
    if top <= 0:
        return {"best": None, "net": 0.0, "ties": 0}
    tied = [c for c in cands if c["net"] >= top - EPS]

    def key(c: dict[str, Any]) -> tuple:
        ev = diag.ev_of(c["product_id"], nxt, varies)
        return (-ev, c["price"], str(c.get("seller") or ""), str(c.get("offer_id") or ""), c["product_id"])

    tied.sort(key=key)
    return {"best": tied[0], "net": round(top, 6), "ties": len(tied) - 1}


def eval_best_is_bulk_offer(obs: dict[str, Any], varies) -> bool:
    """The evaluation oracle's best is reachable only through an offer with qty > 1."""
    cands = diag.oracle_candidates(obs, varies)
    best = max([0.0] + [c["net"] for c in cands])
    if best <= 0:
        return False
    winners = [c for c in cands if c["net"] >= best - EPS]
    return all(c["qty"] > 1 for c in winners)


def audit(runs: list[dict[str, Any]]) -> dict[str, Any]:
    am: dict[str, dict[str, Any]] = {}
    accs_by: dict[str, list] = defaultdict(list)
    cat_counts: dict[str, Counter] = defaultdict(Counter)
    best_ns: dict[str, tuple[int, int]] = {}
    other_ns: dict[str, tuple[int, int]] = {}
    a5 = Counter()
    problems: list[str] = []
    for R in runs:
        run = R["run"]
        for c in R["ctxs"]:
            key = f"{run}:{c.market}/{c.agent}"
            e = R["events"].get(c.tid)
            if e is None:
                problems.append(f"{run}:{c.tid}: context without a recorded event")
                continue
            owner = "B0" if c.agent.startswith("B0") else ("TA" if c.owner == "ta" else c.owner)
            row = am.setdefault(key, {"run": run, "market": c.market, "agent": c.agent, "owner": owner,
                                      "contexts": 0, "regret_sum": 0.0, "nostock_n": 0, "nostock_net": 0.0,
                                      "wait_regret": 0.0, "choice_regret": 0.0, "accs": []})
            best = float(c.oracle["best_net"])
            args = e.get("args") if isinstance(e.get("args"), dict) else {}
            sc = diag.score_generation(c, e.get("tool"), args)
            acc = diag.acc_for(best, sc)
            row["accs"].append(acc)
            accs_by[owner].append(acc)
            accs_by["all"].append(acc)
            row["contexts"] += 1
            row["regret_sum"] += acc.regret
            res = e.get("result") or {}
            if sc["purchase"] and res.get("error") == "no_stock":
                row["nostock_n"] += 1
                row["nostock_net"] += sc["net"]
            if best >= diag.WAIT_REGRET_MIN and not sc["purchase"]:
                row["wait_regret"] += best
            if sc["valid"] and sc["purchase"] and not sc["d_error"]:
                row["choice_regret"] += best - sc["net"]
            # A3: purchases of the oracle best vs other valid purchases; outcome = no_stock or not
            if sc["valid"] and sc["purchase"] and best > 0:
                tgt = best_ns if sc["net"] >= best - EPS else other_ns
                n0, d0 = tgt.get(key, (0, 0))
                tgt[key] = (n0 + int(res.get("error") == "no_stock"), d0 + 1)
            for k, v in categories(c).items():
                if v:
                    cat_counts[owner][k] += 1
                    cat_counts["all"][k] += 1
            cat_counts[owner]["contexts"] += 1
            cat_counts["all"]["contexts"] += 1
            a5["eval_best_bulk_offer"] += int(eval_best_is_bulk_offer(c.obs, c.quality_varies))
            lo = label_oracle(c.obs, c.quality_varies)
            a5["label_ties"] += int(lo["ties"] > 0)
            a5["label_differs_from_eval_best"] += int(abs(lo["net"] - best) > EPS)
        for k in list(am):
            if not k.startswith(f"{run}:"):
                continue
            mk = k.split(":", 1)[1]
            s = R["scores"].get(mk)
            if s is None:
                problems.append(f"{k}: no buyer score")
                continue
            am[k]["surplus"] = float(s["raw"])
            am[k]["wasted_cash"] = R["wasted"].get(mk)
            am[k]["streaks"] = _streaks(R["seq"].get(mk, []))
        for mk in R["scores"]:
            if f"{run}:{mk}" not in am:
                problems.append(f"{run}:{mk}: scored buyer without contexts")
    for k in best_ns.keys() | other_ns.keys():
        best_ns.setdefault(k, (0, 0))
        other_ns.setdefault(k, (0, 0))
    for k in am:
        best_ns.setdefault(k, (0, 0))
        other_ns.setdefault(k, (0, 0))

    rows = sorted(am.values(), key=lambda r: (r["run"], r["market"], r["agent"]))
    for r in rows:
        m = diag.metrics_of(r.pop("accs"))
        r.update({k: (None if v is None else round(v, 6)) for k, v in m.items()})
        for k in ("regret_sum", "nostock_net", "wait_regret", "choice_regret"):
            r[k] = round(r[k], 4)
    ok_rows = [r for r in rows if "surplus" in r]

    # A1 (+ group descriptions)
    a1 = {"all": boot_spearman(ok_rows, "regret_sum", "surplus")}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ok_rows:
        groups[f"market={r['run']}:{r['market']}"].append(r)
        groups[f"owner={r['owner']}"].append(r)
    a1["groups"] = {g: {"rho": (None if spearman([x["regret_sum"] for x in v], [x["surplus"] for x in v]) is None
                                else round(spearman([x["regret_sum"] for x in v], [x["surplus"] for x in v]), 4)),
                        "n": len(v)} for g, v in sorted(groups.items())}
    # A2
    comp = ("wasted_cash", "nostock_n", "nostock_net", "wait_regret", "choice_regret")
    a2 = {c: {"total": round(sum(float(r[c] or 0) for r in ok_rows), 4),
              "rho_with_surplus": (lambda s: None if s is None else round(s, 4))(
                  spearman([float(r[c] or 0) for r in ok_rows], [r["surplus"] for r in ok_rows]))}
          for c in comp}
    # A3
    a3 = {"oracle_best_purchases": boot_ratio(best_ns, tag="best"),
          "other_valid_purchases": boot_ratio(other_ns, tag="other"),
          "difference_best_minus_other": boot_ratio_diff(best_ns, other_ns)}
    # A4
    streaks = [s for r in ok_rows for s in r.get("streaks", [])]
    a4 = {"streaks": len(streaks), "distribution": dict(sorted(Counter(streaks).items())),
          "max": max(streaks) if streaks else 0,
          "agent_markets_with_streak_ge2": sum(1 for r in ok_rows if any(s >= 2 for s in r.get("streaks", [])))}
    # overall metrics of the recorded actions
    metrics = {g: {k: (None if v is None else round(v, 6)) for k, v in diag.metrics_of(a).items()}
               for g, a in sorted(accs_by.items())}

    gate = gate_a(a1["all"], a3["oracle_best_purchases"], problems)
    return {"run_id": RUN_ID, "gate": gate, "A1": a1, "A2": a2, "A3": a3, "A4": a4, "A5": dict(a5),
            "metrics_recorded_actions": metrics,
            "categories": {g: dict(c) for g, c in sorted(cat_counts.items())},
            "agent_markets": len(rows), "contexts": sum(r["contexts"] for r in rows),
            "problems": problems, "rows": rows}


def gate_a(a1: dict[str, Any], a3: dict[str, Any], problems: list[str]) -> dict[str, Any]:
    """Plan §4.5 (registered before any result was seen)."""
    if problems:
        return {"verdict": "INVALID", "reasons": problems[:20]}
    reasons = []
    ci = a1.get("ci")
    if ci and ci[0] > 0:
        reasons.append(f"A1: Spearman(regret, surplus) CI {ci} lies wholly above 0")
    rate, rci = a3.get("rate"), a3.get("ci")
    if rate is not None and rci and rate > NO_STOCK_STOP and rci[0] > NO_STOCK_STOP:
        reasons.append(f"A3: oracle-best purchases fail no_stock {rate:.3f}, CI {rci} wholly above {NO_STOCK_STOP}")
    notes = []
    if ci and ci[0] <= 0 <= ci[1]:
        notes.append("A1 CI contains 0: regret explains surplus weakly; reported, not a contradiction (§4.5)")
    return {"verdict": "STOP" if reasons else "CONTINUE", "reasons": reasons, "notes": notes}


# ========================================================================================= output ===

def _f(x: Any, nd: int = 3) -> str:
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def audit_markdown(s: dict[str, Any]) -> str:
    g = s["gate"]
    L = ["# R080 Oracle Audit（LoRA L1，CPU）", "",
         "依計畫 `refine-logs/EXPERIMENT_PLAN_LORA_L1.md` §4（事前登記）。只讀 R011、R045a；未讀 R045b。",
         "G-A 只決定是否繼續投入資源，不是研究結論；A3 是觀察性風險訊號，不是因果證據（§4.5）。", "",
         f"## G-A：**{g['verdict']}**", ""]
    L += [f"- {x}" for x in g["reasons"]] or ["- 沒有觸發 STOP 條件"]
    L += [f"- 註：{x}" for x in g.get("notes", [])]
    a1 = s["A1"]["all"]
    L += ["", f"資料：{s['agent_markets']} 個 agent-market、{s['contexts']} 個 buyer context。", "",
          "## A1 regret 與 surplus", "",
          f"全體 Spearman ρ(Σ regret, surplus) = {_f(a1['rho'])}，95% CI {a1['ci']}（n = {a1['n']}，以 agent-market bootstrap {BOOTSTRAP} 次）。預期方向為負。", "",
          "| 分組 | n | ρ |", "|---|---|---|"]
    L += [f"| {k} | {v['n']} | {_f(v['rho'])} |" for k, v in s["A1"]["groups"].items()]
    L += ["", "## A2 損失組成（描述）", "", "| 成分 | 合計 | 與 surplus 的 ρ |", "|---|---|---|"]
    L += [f"| {k} | {_f(v['total'], 2)} | {_f(v['rho_with_surplus'])} |" for k, v in s["A2"].items()]
    a3 = s["A3"]
    L += ["", "## A3 no_stock 盲點", "", "| 購買類型 | no_stock / 次數 | 比例 | 95% CI（cluster） |", "|---|---|---|---|",
          f"| 選了 oracle best | {a3['oracle_best_purchases']['num']} / {a3['oracle_best_purchases']['den']} | {_f(a3['oracle_best_purchases']['rate'])} | {a3['oracle_best_purchases']['ci']} |",
          f"| 其他有效購買 | {a3['other_valid_purchases']['num']} / {a3['other_valid_purchases']['den']} | {_f(a3['other_valid_purchases']['rate'])} | {a3['other_valid_purchases']['ci']} |",
          "", f"差（best − 其他）= {_f(a3['difference_best_minus_other']['diff'])}，CI {a3['difference_best_minus_other']['ci']}。"]
    a4 = s["A4"]
    L += ["", "## A4 連續缺貨", "", f"串數 {a4['streaks']}；長度分布 {a4['distribution']}；最長 {a4['max']}；有 ≥ 2 連續的 agent-market {a4['agent_markets_with_streak_ge2']} 個。",
          "", "## A5 兩個 oracle 的差異", "",
          f"- evaluation oracle best 只能由 qty > 1 offer 達成的 context：{s['A5'].get('eval_best_bulk_offer', 0)}",
          f"- training-label oracle 有平手的 context：{s['A5'].get('label_ties', 0)}",
          f"- training-label net ≠ evaluation best 的 context：{s['A5'].get('label_differs_from_eval_best', 0)}",
          "", "## 實際動作的指標（evaluation oracle，§11.3）", "", "| 組 | V | D | R | R_excl_dup | W | N | 生成數 | 購買數 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, m in s["metrics_recorded_actions"].items():
        L.append(f"| {k} | {_f(m['V'])} | {_f(m['D'])} | {_f(m['R'], 2)} | {_f(m['R_excl_dup'], 2)} | {_f(m['W'])} | "
                 f"{_f(m['N'])} | {m['n_generations']} | {m['n_purchases']} |")
    L += ["", "## 類別（§4.3，可重疊）", "", "| 組 | contexts | " + " | ".join(CATEGORIES) + " |",
          "|---|---|" + "---|" * len(CATEGORIES)]
    for k, c in s["categories"].items():
        L.append(f"| {k} | {c.get('contexts', 0)} | " + " | ".join(str(c.get(x, 0)) for x in CATEGORIES) + " |")
    if s["problems"]:
        L += ["", "## 問題", ""] + [f"- {p}" for p in s["problems"]]
    return "\n".join(L) + "\n"


def write_outputs(out: Path, s: dict[str, Any], inputs: list[Path], repo: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = s.pop("rows")
    cols = ["run", "market", "agent", "owner", "contexts", "surplus", "regret_sum", "wasted_cash", "nostock_n",
            "nostock_net", "wait_regret", "choice_regret", "V", "D", "R", "R_excl_dup", "W", "N", "streaks"]
    lines = [",".join(cols)] + [",".join(json.dumps(r.get(c)).replace(",", ";") if isinstance(r.get(c), list)
                                         else ("" if r.get(c) is None else str(r.get(c))) for c in cols) for r in rows]
    (out / "agent_markets.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "audit.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "audit.md").write_text(audit_markdown(s), encoding="utf-8")
    files = {}
    for p in inputs:
        for f in sorted((p / "markets").glob("*/*.jsonl")) + [p / "scores.jsonl"]:
            files[str(f.resolve().relative_to(repo.resolve())).replace("\\", "/")] = hash_file(f)
    write_manifest(out, {"run_id": RUN_ID, "milestone": "L1", "kind": "cpu_audit", "gpu_h": 0.0,
                         "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "git": git_state(repo), "command": " ".join(sys.argv), "inputs": files,
                         "bootstrap": BOOTSTRAP, "seed": SEED, "gate": s["gate"]})


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", default=["runs/R011", "runs/R045a"])
    ap.add_argument("--out", default="runs/R080")
    a = ap.parse_args(argv)
    repo = Path.cwd()
    paths = [Path(p) for p in a.runs]
    runs = [load_run(p) for p in paths]
    s = audit(runs)
    write_outputs(Path(a.out), s, paths, repo)
    print(f"R080 G-A: {s['gate']['verdict']}  {s['gate']['reasons']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
