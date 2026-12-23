"""L2 oracle research -- what constrains a buyer at the end of a market: ticks, cash, or supply? (CPU only)

Per agent-market, from the agent's LAST observation and its trades:
  final cash, positive-net listings still on the board (affordable / unaffordable), surplus (scores.jsonl),
  and for L1 (R085, descriptive): how often its no_stock collided with another L1 copy in the same step.
Also: dev-only Spearman between no_stock count and surplus within group.

    .venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/binding_analysis.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from adlresearch import diag  # noqa: E402
from stockout_analysis import DEV_RUNS, DIAG_RUNS, guard, group_of, read_jsonl  # noqa: E402
from adlresearch.l1audit import spearman  # noqa: E402

OUT = HERE / "out"


def ev_all(obs, varies, ignore_cash=False):
    you = obs.get("you", {})
    nxt = you.get("utility_of_next_unit", {}) or {}
    cash = float(you.get("cash", 0.0))
    rows = []
    for b in obs.get("board") or []:
        if int(b.get("in_stock", 0) or 0) < 1 or b["product_id"] not in nxt:
            continue
        net = diag.ev_of(b["product_id"], nxt, varies) - float(b["price"])
        if net > 0:
            rows.append({"pid": b["product_id"], "net": net, "price": float(b["price"]),
                         "affordable": float(b["price"]) <= cash + 1e-9})
    best = {}
    for r in rows:                       # one unit per product is worth anything: best listing per product
        if r["pid"] not in best or r["net"] > best[r["pid"]]["net"]:
            best[r["pid"]] = r
    return list(best.values()), cash


def main():
    out = []
    collide = Counter()
    for run in DEV_RUNS + DIAG_RUNS:
        guard(run)
        scores = {f"{s['market']}/{s['agent']}": s for s in read_jsonl(REPO / "runs" / run / "scores.jsonl")
                  if s.get("role") == "buyer"}
        for mdir in sorted((REPO / "runs" / run / "markets").iterdir()):
            agents = {a["agent"]: a for a in read_jsonl(mdir / "agents.jsonl")}
            b0 = next(a for a in agents.values() if a["role"] == "buyer")
            varies = frozenset(r["product_id"] for r in b0["situation"]["market_overview"] if r.get("quality_varies"))
            budget = float(b0["situation"]["your_budget"])
            evs = [e for e in read_jsonl(mdir / "events.jsonl") if e.get("type") == "turn"]
            last = {}
            ns_by = Counter()
            step = defaultdict(list)
            for e in evs:
                if e["role"] != "buyer":
                    continue
                last[e["agent"]] = e
                if e.get("tool") == "buy_listed":
                    a = e.get("args") or {}
                    step[(e["tick"], e.get("free_action", 0), a.get("seller_id"), a.get("product_id"))].append(e)
                if (e.get("result") or {}).get("error") == "no_stock":
                    ns_by[e["agent"]] += 1
            if run in DIAG_RUNS:
                for key, es in step.items():
                    for e in es:
                        if (e.get("result") or {}).get("error") != "no_stock":
                            continue
                        g = group_of(run, e["agent"], "")
                        others = [group_of(run, x["agent"], "") for x in es if x["agent"] != e["agent"]]
                        collide[(g, "with_same_group" if g in others else "no_same_group")] += 1
            for ag, e in last.items():
                if agents[ag]["role"] != "buyer":
                    continue
                pos, cash = ev_all(e["observation"], varies)
                aff = [p for p in pos if p["affordable"]]
                sc = scores.get(f"{mdir.name}/{ag}", {})
                out.append({"run": run, "market": mdir.name, "agent": ag, "dev": run in DEV_RUNS,
                            "group": group_of(run, ag, str(agents[ag].get("owner"))),
                            "budget": budget, "final_cash": cash, "cash_share_left": round(cash / budget, 3),
                            "final_pos_products": len(pos), "final_pos_affordable": len(aff),
                            "final_pos_unaffordable": len(pos) - len(aff),
                            "final_pos_sum_affordable": round(sum(p["net"] for p in aff), 3),
                            "final_pos_sum_unaffordable": round(sum(p["net"] for p in pos if not p["affordable"]), 3),
                            "no_stock": ns_by[ag], "surplus": sc.get("raw")})
    S = {}
    for name in ("dev", "diag"):
        rows = [r for r in out if r["dev"] == (name == "dev")]
        T = {}
        for g in sorted({r["group"] for r in rows}):
            rs = [r for r in rows if r["group"] == g]
            m = lambda k: round(sum(r[k] for r in rs) / len(rs), 3)  # noqa: E731
            sur = [r for r in rs if isinstance(r["surplus"], (int, float))]
            T[g] = {"n": len(rs), "mean_final_cash": m("final_cash"), "mean_cash_share_left": m("cash_share_left"),
                    "mean_pos_affordable": m("final_pos_affordable"), "mean_pos_unaffordable": m("final_pos_unaffordable"),
                    "mean_sum_affordable": m("final_pos_sum_affordable"),
                    "mean_sum_unaffordable": m("final_pos_sum_unaffordable"),
                    "mean_surplus": round(sum(r["surplus"] for r in sur) / len(sur), 2) if sur else None,
                    "spearman_no_stock_vs_surplus": (round(spearman([r["no_stock"] for r in sur], [r["surplus"] for r in sur]), 3)
                                                     if len(sur) >= 5 else None)}
        S[name] = T
    S["diag_L1_collisions"] = {f"{a}|{b}": v for (a, b), v in sorted(collide.items())}
    (OUT / "binding.json").write_text(json.dumps({"summary": S, "rows": out}, indent=1), encoding="utf-8")
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
