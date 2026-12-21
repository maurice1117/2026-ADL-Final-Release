"""NEXT_PHASE_02 §4 (ticket 08): where the R093 buyer's 30 turns go in the R095 markets, and a static replay bound.

CPU only. Reads runs/R095a and runs/R095b (never R045b / R045_analysis).

    python -m adlresearch.buyergap [--out runs/R095_gap]

Part 1 (facts): per focal agent-market, from the engine's own per-turn observations (events.jsonl): how each turn was
used, what the board offered at that turn, and why each product that was never bought was missed.
Part 2 (approximation): a static replay. Every other agent's recorded actions are kept; only the focal buyer's choice
changes. A purchase by the focal buyer succeeds only if the listing still has a unit after the other buyers'
recorded purchases of that tick (the others go first: conservative). The others do not react, so this is not a
prediction; it bounds what a different choice rule could have collected from the same boards.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

FORBIDDEN = ("R045b", "R045_analysis")
RUNS = {"R095a": "SA", "R095b": "SB"}        # run -> seat group that plays the R093 adapter
TICKS = 30


def _rows(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _c(x: float) -> int:
    return round(float(x) * 100)


def load_market(mdir: Path) -> dict[str, Any]:
    if any(f in Path(mdir).parts for f in FORBIDDEN):
        raise ValueError(f"{mdir}: R045b / R045_analysis are never read")
    fin = json.loads((mdir / "final.json").read_text(encoding="utf-8"))
    tr = _rows(mdir / "transcript.jsonl")
    ev = [e for e in _rows(mdir / "events.jsonl") if e.get("type") == "turn"]
    plans = {p["product_id"]: p for p in fin["schema"]["products"]}
    return {"fin": fin, "tr": tr, "ev": ev,
            "val": {p: _c(x["utility"][0]) for p, x in plans.items()},
            "cost": {p: _c(x["cost"]) for p, x in plans.items()},
            "low_u": fin["schema"]["low_utility"]}


# ------------------------------------------------------------------------------ part 1: turn use ---

def turn_use(m: dict[str, Any], agent: str) -> dict[str, Any]:
    val = m["val"]
    use: Counter = Counter()
    owned: set[str] = set()
    seen_net: dict[str, int] = {}                      # product -> best net value (cents) ever shown on the board
    seen_ticks: dict[str, int] = Counter()
    first_seen: dict[str, int] = {}
    fails = []
    waits_with_option = waits_empty = 0
    for e in sorted((e for e in m["ev"] if e["agent"] == agent), key=lambda e: e["tick"]):
        obs = e["observation"]
        board = [l for l in obs.get("board", []) if l.get("in_stock", 0) > 0]
        opts = sorted(((val[l["product_id"]] - _c(l["price"]), l) for l in board
                       if l["product_id"] not in owned and _c(l["price"]) < val[l["product_id"]]
                       and l["price"] <= obs["you"]["cash"]), key=lambda x: -x[0])
        for net, l in opts:
            pid = l["product_id"]
            seen_net[pid] = max(seen_net.get(pid, 0), net)
        for pid in {l["product_id"] for _, l in opts}:
            seen_ticks[pid] += 1
            first_seen.setdefault(pid, e["tick"])
        tool, ok = e["tool"], bool((e.get("result") or {}).get("ok"))
        if tool == "buy_listed":
            a = e["args"]
            if ok:
                use["buy_ok"] += 1
                owned.add(a["product_id"])
            else:
                use["buy_failed"] += 1
                tgt = next((l for l in board if l["product_id"] == a["product_id"] and l["seller"] == a.get("seller_id")), None)
                alt = [n for n, l in opts if not (l["product_id"] == a["product_id"] and l["seller"] == a.get("seller_id"))]
                same_prod = [n for n, l in opts if l["product_id"] == a["product_id"] and l["seller"] != a.get("seller_id")]
                tnet = (val[a["product_id"]] - _c(tgt["price"])) if tgt else None
                fails.append({"tick": e["tick"], "product": a["product_id"], "shown_stock": tgt["in_stock"] if tgt else None,
                              "target_net": tnet, "best_alt_net": alt[0] if alt else None,
                              "same_product_other_seller_net": same_prod[0] if same_prod else None,
                              "error": str((e.get("result") or {}).get("error"))[:40]})
        elif tool == "wait":
            use["wait"] += 1
            if opts:
                waits_with_option += 1
            else:
                waits_empty += 1
        else:
            use[tool or "no_call"] += 1
    missed = {}
    for pid in val:
        if pid not in owned:
            missed[pid] = {"ever_shown_buyable": pid in seen_net, "ticks_shown": seen_ticks.get(pid, 0),
                           "first_shown": first_seen.get(pid), "best_net": seen_net.get(pid, 0)}
    return {"use": dict(use), "owned": len(owned), "fails": fails, "waits_with_option": waits_with_option,
            "waits_empty": waits_empty, "missed": missed,
            "missed_best_net_sum": sum(x["best_net"] for x in missed.values()) / 100,
            "missed_never_shown": sum(1 for x in missed.values() if not x["ever_shown_buyable"])}


# ----------------------------------------------------------------------------- part 2: static replay ---

def _score_max_net(net: int, l: dict[str, Any]) -> float:
    return net


def make_stock_weighted(k: int) -> Callable[[int, dict[str, Any]], float]:
    """net x min(1, shown stock / k): prefers listings with units to spare when the nets are close."""
    return lambda net, l: net * min(1.0, l["stock"] / k)


def replay(m: dict[str, Any], agent: str, score: Optional[Callable] = _score_max_net, *, oracle: bool = False
           ) -> dict[str, Any]:
    fin, val, low_u = m["fin"], m["val"], m["low_u"]
    me = next(b for b in fin["buyers"] if b["id"] == agent)
    cash = me["budget"]
    stock = {s["id"]: dict(s["initial_stock"]) for s in fin["sellers"]}
    listing: dict[tuple[str, str], tuple[int, str]] = {}
    sets: dict[int, list] = defaultdict(list)
    for r in m["tr"]:
        if r.get("tool") == "set_price" and (r.get("result") or {}).get("ok"):
            a = r["args"]
            sets[r["tick"]].append((r["agent"], a["product_id"], _c(a["price"]), a.get("grade") or "high"))
    others: dict[int, list] = defaultdict(list)
    for t in fin["trades"]:
        if t["buyer"] != agent and t.get("via", "board") == "board":
            others[t["tick"]].append(t)
    owned: set[str] = set()
    utility = spent = bought = failed = idle = 0
    for tick in range(1, TICKS + 1):
        start = {k: stock[k[0]].get(k[1], 0) for k in listing}
        taken: Counter = Counter()
        for t in others[tick]:                                   # the others go first (conservative)
            k = (t["seller"], t["product"])
            q = min(t["qty"], stock[k[0]].get(k[1], 0))
            stock[k[0]][k[1]] = stock[k[0]].get(k[1], 0) - q
            taken[k] += q
        opts = []
        for (s, pid), (price, grade) in listing.items():
            if start[(s, pid)] > 0 and pid not in owned and price < val[pid] and price <= cash:
                l = {"seller": s, "product_id": pid, "stock": start[(s, pid)], "grade": grade, "price": price,
                     "wins": stock[s].get(pid, 0) > 0}
                opts.append((val[pid] - price, l))
        if oracle:
            opts = [o for o in opts if o[1]["wins"]]
        if not opts:
            idle += 1
        else:
            net, l = max(opts, key=lambda o: (score(o[0], o[1]), o[0]))
            if l["wins"]:
                stock[l["seller"]][l["product_id"]] -= 1
                owned.add(l["product_id"])
                cash -= l["price"]
                spent += l["price"]
                utility += round(val[l["product_id"]] * (low_u if l["grade"] == "low" else 1))
                bought += 1
            else:
                failed += 1
        for s, pid, price, grade in sets[tick]:
            listing[(s, pid)] = (price, grade)
    return {"surplus": (utility - spent) / 100, "bought": bought, "failed": failed, "idle": idle}


# ------------------------------------------------------------------------------------------- main ---

def analyse(runs_dir: Path) -> dict[str, Any]:
    out = []
    for run, grp in RUNS.items():
        for mdir in sorted((runs_dir / run / "markets").iterdir()):
            m = load_market(mdir)
            for b in m["fin"]["buyers"]:
                if not b["id"].startswith(grp + "_"):
                    continue
                a = b["id"]
                rec = {"run": run, "agent": a, "actual_surplus": (b["gained_utility"] + b["cash"] - b["budget"]) / 100,
                       **turn_use(m, a),
                       "replay_max_net": replay(m, a),
                       "replay_stock_k2": replay(m, a, make_stock_weighted(2)),
                       "replay_stock_k3": replay(m, a, make_stock_weighted(3)),
                       "replay_stock_k5": replay(m, a, make_stock_weighted(5)),
                       "replay_oracle": replay(m, a, oracle=True)}
                out.append(rec)
    return {"schema": "adlresearch.buyergap/1", "agents": out}


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def summary_md(s: dict[str, Any]) -> str:
    A = s["agents"]
    L = ["# R095：R093 buyer 的回合使用與靜態重播（CPU）", "",
         "> 第 1 部分是引擎紀錄的事實；第 2 部分是靜態重播（其他 agent 的行動固定不變），只是上界與方向，不是預測。", "",
         "## 1. 30 個回合怎麼用", "",
         "| run | agent | surplus | 買到種數 | 成功購買 | 搶購落空 | wait（看板有可買） | wait（沒得買） | 沒買到且曾可買：最佳淨值合計 | 從未出現可買 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in A:
        u = r["use"]
        L.append(f"| {r['run']} | {r['agent']} | {r['actual_surplus']:.1f} | {r['owned']} | {u.get('buy_ok', 0)} | "
                 f"{u.get('buy_failed', 0)} | {r['waits_with_option']} | {r['waits_empty']} | "
                 f"{r['missed_best_net_sum']:.1f} | {r['missed_never_shown']} |")
    fails = [f for r in A for f in r["fails"]]
    L += ["", f"搶購落空共 {len(fails)} 次（6 個 agent-market）：",
          f"- 目標 listing 當時顯示庫存 1 的有 {sum(1 for f in fails if f['shown_stock'] == 1)} 次，2–3 的有 "
          f"{sum(1 for f in fails if f['shown_stock'] in (2, 3))} 次，4 以上 {sum(1 for f in fails if (f['shown_stock'] or 0) >= 4)} 次。",
          f"- 當時同一商品有別的 seller 也在賣（淨值為正）的有 {sum(1 for f in fails if f['same_product_other_seller_net'] is not None)} 次。",
          f"- 目標淨值平均 ${_mean([f['target_net'] for f in fails if f['target_net'] is not None]) / 100:.2f}；"
          f"當時次佳選擇的淨值平均 ${_mean([f['best_alt_net'] for f in fails if f['best_alt_net'] is not None]) / 100:.2f}"
          f"（有次佳選擇的 {sum(1 for f in fails if f['best_alt_net'] is not None)} 次）。", "",
          "## 2. 靜態重播（同一批看板、其他人的行動不變）", "",
          "| run | agent | 實際 | 重播：淨值最大 | 庫存加權 k=2 | k=3 | k=5 | 知道搶購結果的上界 |", "|---|---|---|---|---|---|---|---|"]
    keys = ["replay_max_net", "replay_stock_k2", "replay_stock_k3", "replay_stock_k5", "replay_oracle"]
    for r in A:
        L.append(f"| {r['run']} | {r['agent']} | {r['actual_surplus']:.1f} | " + " | ".join(
            f"{r[k]['surplus']:.1f}（買 {r[k]['bought']}／落空 {r[k]['failed']}）" for k in keys) + " |")
    L.append("| 平均 | | " + f"{_mean([r['actual_surplus'] for r in A]):.1f} | " + " | ".join(
        f"{_mean([r[k]['surplus'] for r in A]):.1f}" for k in keys) + " |")
    L += ["", "- 「淨值最大」重播是 R093 被訓練的規則；它和實際值的差距代表重播的近似誤差。",
          "- 庫存加權：分數 = 淨值 × min(1, 顯示庫存 ÷ k)，是模型看得到的資訊就能算的規則。",
          "- 上界假設事先知道每次搶購會不會成功，實際做不到。"]
    return "\n".join(L) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out", default="runs/R095_gap")
    a = ap.parse_args(argv)
    s = analyse(Path(a.runs_dir))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(summary_md(s), encoding="utf-8")
    print(summary_md(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
