"""CPU-only, descriptive: buyer-buyer competition, collisions and no_stock attribution in existing market logs.

Research Task B (refine-logs/MULTI_AGENT_RESEARCH_BRIEF_01.md). Reads only these markets (never R045b or
runs/R045_analysis, which holds R045b rows):

  E4 (items_E4, seed 104):   R085a e0_m0, R085b e0_m0      buyers = L1 x3, B0 x3, TA x4 (TA sellers)
  E1 (items_example):        R011 e0_m0, R045a e0/e1/e2    buyers = B0 x3, TA x7       (TA sellers)
  E1, seller baseline:       R010 e0_m0, e0_m1             buyers = TA x10             (3 B0 + 2 TA sellers)

Facts this relies on (engine code, unmodified):
  * adlmarket/engine.py _sub_step: every agent observes at tick start, then actions are APPLIED in a random
    order and logged (events.jsonl) in that same order -> row order within a tick = true execution order.
  * adlmarket/market.py _trade: no_stock iff seller stock < qty at execution; the board hides 0-stock rows,
    but a listing that sold out still exists, so buying it gives no_stock (not not_listed).
  * stock changes only through trades; trade ids are issued in execution order (final.json trades).
  * buyer_values "shared": every buyer in a market has the same utility table and budget.

Stock is reconstructed from the market_start snapshot and replayed trade by trade; consistency is checked at
every purchase attempt (ok <=> stock >= qty) and reported.

    py .scratch/multi-agent-research/collisions.py       (repo root; writes .scratch/multi-agent-research/out/)
"""
from __future__ import annotations

import itertools
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from adlresearch import diag, l1audit  # noqa: E402  (definitions reused, not redefined)

OUT = Path(__file__).resolve().parent / "out"
MARKETS = [
    ("E4", "R085a", "e0_m0"), ("E4", "R085b", "e0_m0"),
    ("E1", "R011", "e0_m0"), ("E1", "R045a", "e0_m0"), ("E1", "R045a", "e1_m0"), ("E1", "R045a", "e2_m0"),
    ("E1-sellerbase", "R010", "e0_m0"), ("E1-sellerbase", "R010", "e0_m1"),
]
PURCHASE = ("buy_listed", "accept_offer")
EPS = 1e-6


def _guard(path: Path) -> None:
    s = str(path).replace("\\", "/")
    if "R045b" in s or "R045_analysis" in s:
        raise SystemExit(f"refusing to read sealed data: {s}")


def jl(path: Path) -> list[dict[str, Any]]:
    _guard(path)
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def jload(path: Path) -> Any:
    _guard(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _int(v: Any, default: int = 1) -> int:
    try:
        return max(1, int(v))
    except (TypeError, ValueError):
        return default


# ----------------------------------------------------------------------------------------- loading ---

def load(econ: str, run: str, mkt: str) -> dict[str, Any]:
    rdir = ROOT / "runs" / run
    mdir = rdir / "markets" / mkt
    events = jl(mdir / "events.jsonl")
    final = jload(mdir / "final.json")
    manifest = jload(rdir / "manifest.json")
    agents = {a["agent"]: a for a in jl(mdir / "agents.jsonl")}
    variant = {a["agent_id"]: a["variant"] for a in manifest.get("agents", []) if a.get("variant")}

    def group(aid: str) -> str:
        a = agents[aid]
        if a["owner"] == "ta":
            return "TA"
        for k, v in variant.items():
            if aid.startswith(k):
                return v
        return "OTHER"

    groups = {aid: group(aid) for aid, a in agents.items() if a["role"] == "buyer"}
    start = next(r for r in events if r["type"] == "market_start")
    stock0 = {(s["id"], p): q for s in start["initial"]["sellers"] for p, q in s["stock"].items()}
    schema = final["schema"]
    kinds = {p["product_id"]: p["kind"] for p in schema["products"]}
    varies = {p["product_id"] for p in schema["products"] if p.get("quality_varies")}
    trades = {t["id"]: t for t in final["trades"]}
    offers = {o["id"]: o for o in final["offers"]}
    scores = {s["agent"]: s for s in jload(mdir / "scores.json")} if (mdir / "scores.json").exists() else {}
    return {"econ": econ, "run": run, "mkt": mkt, "events": events, "groups": groups, "stock0": stock0,
            "kinds": kinds, "varies": varies, "trades": trades, "offers": offers, "scores": scores,
            "final": final}


# --------------------------------------------------------------------------------------- replay ---

def target_of(m: dict[str, Any], row: dict[str, Any]) -> Optional[tuple[str, str, int, Optional[float]]]:
    """(seller, product, qty, unit price $) of a purchase attempt, or None (unknown offer / bad args)."""
    a = row.get("args") or {}
    if row["tool"] == "buy_listed":
        s, p = a.get("seller_id"), a.get("product_id")
        if not s or not p:
            return None
        board = (row.get("observation") or {}).get("board") or []
        price = next((float(b["price"]) for b in board if b["seller"] == s and b["product_id"] == p), None)
        return s, p, _int(a.get("qty")), price
    o = m["offers"].get(a.get("offer_id"))
    if o is None:
        return None
    return o["seller"], o["product"], int(o["qty"]), o["price"] / 100.0


def replay(m: dict[str, Any]) -> list[dict[str, Any]]:
    """One record per buyer turn, in execution order, with stock at tick start / at execution."""
    stock = dict(m["stock0"])
    tick_start: dict = {}
    cur_tick = None
    pos = 0
    tick_trades: dict[tuple[str, str], list[tuple[str, str, int]]] = defaultdict(list)
    out = []
    for row in m["events"]:
        if row["type"] != "turn":
            continue
        if row["tick"] != cur_tick:
            cur_tick, pos = row["tick"], 0
            tick_start = dict(stock)
            tick_trades = defaultdict(list)
        pos += 1
        res = row.get("result") or {}
        rec = None
        if row["role"] == "buyer":
            obs = row.get("observation") or {}
            rec = {"run": m["run"], "mkt": m["mkt"], "econ": m["econ"], "tick": row["tick"], "round": row["round"],
                   "pos": pos, "agent": row["agent"], "group": m["groups"][row["agent"]], "tool": row["tool"],
                   "args": row.get("args") or {}, "ok": bool(res.get("ok")), "error": res.get("error"),
                   "obs": obs}
            if row["tool"] in PURCHASE:
                tgt = target_of(m, row)
                rec["target"] = tgt
                if tgt is not None:
                    s, p, q, _ = tgt
                    key = (s, p)
                    rec["S0"] = tick_start.get(key, 0)
                    rec["S_exec"] = stock.get(key, 0)
                    rec["earlier_same_tick"] = list(tick_trades[key])
                    vis = {(b["seller"], b["product_id"]): int(b.get("in_stock") or 0) for b in obs.get("board") or []}
                    rec["visible"] = vis.get(key, 0)
                    rec["on_board"] = key in vis
                    rec["stock_snapshot"] = dict(stock)            # stock at this agent's execution
            out.append(rec)
        # apply trade (any buyer purchase that succeeded)
        tid = (res.get("data") or {}).get("trade_id") if res.get("ok") else None
        if tid:
            t = m["trades"][tid]
            k = (t["seller"], t["product"])
            stock[k] = stock.get(k, 0) - t["qty"]
            tick_trades[k].append((t["buyer"], m["groups"].get(t["buyer"], "?"), t["qty"]))
    return [r for r in out if r is not None]


# --------------------------------------------------------------------------------------- oracle ---

def oracle_best(rec: dict[str, Any], varies) -> Optional[tuple[str, str]]:
    lo = l1audit.label_oracle(rec["obs"], varies)
    b = lo["best"]
    if b is None:
        return None
    if b["kind"] == "listing":
        return b["seller"], b["product_id"]
    return ("offer:" + b["offer_id"], b["product_id"])


def listing_key(m, rec) -> Optional[tuple[str, str]]:
    t = rec.get("target")
    return (t[0], t[1]) if t else None


def action_key(rec) -> tuple:
    a = rec["args"]
    if rec["tool"] == "buy_listed":
        return ("buy_listed", a.get("seller_id"), a.get("product_id"), _int(a.get("qty")))
    if rec["tool"] == "accept_offer":
        return ("accept_offer", a.get("offer_id"))
    if rec["tool"] == "wait":
        return ("wait",)
    return (rec["tool"],)          # messages/reviews: tool only


# ------------------------------------------------------------------------------------- pairwise ---

PAIR_TYPES = ["L1-L1", "B0-B0", "TA-TA", "L1-TA", "L1-B0", "B0-TA"]


def ptype(g1: str, g2: str) -> str:
    order = {"L1": 0, "B0": 1, "TA": 2}
    a, b = sorted([g1, g2], key=lambda g: order.get(g, 9))
    return f"{a}-{b}"


def pairwise(m: dict[str, Any], recs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    by_tick: dict[int, dict[str, dict]] = defaultdict(dict)
    for r in recs:
        by_tick[r["tick"]][r["agent"]] = r
    buyers = sorted(m["groups"])
    acc: dict[str, Counter] = defaultdict(Counter)
    attempt_vec: dict[str, Counter] = defaultdict(Counter)
    for r in recs:
        if r["tool"] in PURCHASE and r.get("target"):
            attempt_vec[r["agent"]][r["target"][1]] += 1
    bought = defaultdict(set)
    for t in m["final"]["trades"]:
        bought[t["buyer"]].add(t["product"])
    for i, j in itertools.combinations(buyers, 2):
        pt = ptype(m["groups"][i], m["groups"][j])
        c = acc[pt]
        c["pairs_seen"] += 0
        for tick, rows in by_tick.items():
            ri, rj = rows.get(i), rows.get(j)
            if ri is None or rj is None:
                continue
            c["ticks"] += 1
            c["same_action"] += action_key(ri) == action_key(rj)
            bi = ri["tool"] in PURCHASE and ri.get("target")
            bj = rj["tool"] in PURCHASE and rj.get("target")
            if bi and bj:
                c["both_buy"] += 1
                si, sj = ri["target"], rj["target"]
                c["same_item"] += si[1] == sj[1]
                same_l = (si[0], si[1]) == (sj[0], sj[1])
                c["same_listing"] += same_l
                if same_l and si[2] + sj[2] > ri["S0"]:
                    c["inv_collision"] += 1
            oi, oj = oracle_best(ri, m["varies"]), oracle_best(rj, m["varies"])
            if oi and oj:
                c["both_oracle_buy"] += 1
                c["oracle_same_listing"] += oi == oj
                c["oracle_same_item"] += oi[1] == oj[1]
        # whole-market similarity
        vi, vj = attempt_vec[i], attempt_vec[j]
        keys = set(vi) | set(vj)
        dot = sum(vi[k] * vj[k] for k in keys)
        ni, nj = math.sqrt(sum(v * v for v in vi.values())), math.sqrt(sum(v * v for v in vj.values()))
        if ni and nj:
            c["cos_n"] += 1
            c["cos_sum"] += dot / (ni * nj)
        bi_, bj_ = bought[i], bought[j]
        if bi_ or bj_:
            c["jac_n"] += 1
            c["jac_sum"] += len(bi_ & bj_) / len(bi_ | bj_)
        c["pairs"] += 1
    return {k: dict(v) for k, v in acc.items()}


# ------------------------------------------------------------------------------ demand vs stock ---

def demand_gap(m, recs) -> list[dict[str, Any]]:
    rows = []
    cells: dict[tuple[int, tuple[str, str]], list[dict]] = defaultdict(list)
    for r in recs:
        if r["tool"] in PURCHASE and r.get("target"):
            cells[(r["tick"], (r["target"][0], r["target"][1]))].append(r)
    for (tick, key), rs in cells.items():
        S0 = rs[0]["S0"]
        D = sum(r["target"][2] for r in rs)
        rows.append({"tick": tick, "listing": key, "kind": m["kinds"].get(key[1]), "S0": S0, "demand": D,
                     "n_agents": len(rs), "groups": sorted(r["group"] for r in rs),
                     "excess": max(0, D - S0), "no_stock": sum(r["error"] == "no_stock" for r in rs)})
    return rows


# ------------------------------------------------------------------------------ attribution ---

CATS = {1: "own group (same LoRA) bought first", 2: "TA bought first", 3: "B0/other bought first",
        4: "several groups jointly", 5: "other mechanism (stock < qty at tick start: stale/sold-out target or qty>stock)",
        6: "cannot attribute (replay inconsistent / unknown target)"}


def attribute(rec: dict[str, Any]) -> dict[str, Any]:
    t = rec.get("target")
    if t is None or "S0" not in rec:
        return {"cat": 6, "why": "unknown target"}
    s, p, q, _ = t
    S0, Sx = rec["S0"], rec["S_exec"]
    if Sx >= q:
        return {"cat": 6, "why": f"replay says stock {Sx} >= qty {q} at execution"}
    if S0 < q:
        sub = "sold_out_before_tick" if S0 == 0 else "qty_exceeds_stock"
        return {"cat": 5, "why": sub, "on_board": rec["on_board"], "S0": S0, "q": q}
    earlier = rec["earlier_same_tick"]
    used = sum(x[2] for x in earlier)
    if S0 - used >= q:
        return {"cat": 6, "why": "earlier same-tick trades do not explain the shortfall"}
    own = rec["group"]
    gs = {x[1] for x in earlier}
    # pivotal analysis: would the attempt have succeeded without that group's earlier same-tick purchases?
    piv = {g: (S0 - sum(x[2] for x in earlier if x[1] != g)) >= q for g in gs}
    if gs == {own}:
        cat = 1
    elif gs == {"TA"}:
        cat = 2
    elif gs and gs <= {"B0", "OTHER", "L1"} - {own}:
        cat = 3
    else:
        cat = 4
    return {"cat": cat, "consumer_groups": sorted(gs), "pivotal": piv, "S0": S0, "q": q,
            "consumers": [(x[0], x[1], x[2]) for x in earlier]}


def net_of(rec, varies, key, price) -> Optional[float]:
    util = (rec["obs"].get("you") or {}).get("utility_of_next_unit") or {}
    if price is None:
        return None
    return diag.ev_of(key[1], util, varies) - price


def economics(m, recs) -> list[dict[str, Any]]:
    """Per no_stock event: target net, best alternative still in stock at this agent's execution position,
    same-product alternative, and whether the product was obtained later (and at what net)."""
    later_buys: dict[str, list[dict]] = defaultdict(list)
    for t in m["final"]["trades"]:
        later_buys[t["buyer"]].append(t)
    out = []
    for r in recs:
        if r["error"] != "no_stock" or not r.get("target"):
            continue
        s, p, q, price = r["target"]
        a = attribute(r)
        varies = m["varies"]
        tnet = net_of(r, varies, (s, p), price)
        cands = diag.oracle_candidates(r["obs"], varies)
        snap = r["stock_snapshot"]
        alts = []
        for c in cands:
            if c["kind"] == "listing":
                k = (c["seller"], c["product_id"])
                if k == (s, p) or snap.get(k, 0) < 1:
                    continue
            else:
                o = m["offers"].get(c["offer_id"])
                if o is None or snap.get((o["seller"], o["product"]), 0) < c["qty"]:
                    continue
                if (o["seller"], o["product"]) == (s, p):
                    continue
            alts.append(c)
        alt = max([c["net"] for c in alts], default=0.0)
        same_prod = max([c["net"] for c in alts if c["product_id"] == p], default=None)
        got = [t for t in later_buys[r["agent"]] if t["product"] == p and t["tick"] > r["tick"]]
        got_net = None
        if got:
            util = (r["obs"].get("you") or {}).get("utility_of_next_unit") or {}
            got_net = diag.ev_of(p, util, varies) - got[0]["price"] / 100.0
        out.append({"run": r["run"], "mkt": r["mkt"], "econ": r["econ"], "tick": r["tick"], "agent": r["agent"],
                    "group": r["group"], "tool": r["tool"], "listing": [s, p], "kind": m["kinds"].get(p), "qty": q,
                    "S0": r["S0"], "visible": r["visible"], "on_board": r["on_board"], "cat": a["cat"],
                    "attr": a, "target_net": tnet, "best_alt_net": alt, "same_product_alt_net": same_prod,
                    "obtained_later": bool(got), "obtained_later_net": got_net,
                    "target_is_oracle_best": oracle_best(r, varies) == (s, p)})
    return out


# ------------------------------------------------------------------------------- end-of-market ---

def end_state(m, recs) -> list[dict[str, Any]]:
    out = []
    by_agent = defaultdict(list)
    for r in recs:
        by_agent[r["agent"]].append(r)
    for a, rs in by_agent.items():
        rs.sort(key=lambda r: r["tick"])
        last = rs[-1]
        best_last = diag.oracle_summary(last["obs"], m["varies"])["best_net"]
        tools = Counter(r["tool"] for r in rs)
        n_ns = sum(r["error"] == "no_stock" for r in rs)
        n_buy = sum(r["tool"] in PURCHASE for r in rs)
        # turns in which the agent waited while a positive candidate existed (oracle best > 0)
        wait_pos = sum(1 for r in rs if r["tool"] == "wait" and diag.oracle_summary(r["obs"], m["varies"])["best_net"] > 0)
        sc = m["scores"].get(a, {})
        out.append({"run": m["run"], "mkt": m["mkt"], "econ": m["econ"], "agent": a, "group": m["groups"][a],
                    "turns": len(rs), "purchase_calls": n_buy, "no_stock": n_ns, "ok_buys": sum(r["ok"] and r["tool"] in PURCHASE for r in rs),
                    "waits": tools.get("wait", 0), "waits_with_positive_option": wait_pos,
                    "oracle_best_at_last_turn": best_last, "surplus": sc.get("raw"), "cash_left": sc.get("cash_left"),
                    "tools": dict(tools)})
    return out


# -------------------------------------------------------------------------------------- report ---

def boot_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    ms = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    allpairs: dict[tuple[str, str, str], dict] = {}
    gaps, econ_rows, ends, checks = [], [], [], Counter()
    for econ, run, mkt in MARKETS:
        m = load(econ, run, mkt)
        recs = replay(m)
        for r in recs:
            if r["tool"] in PURCHASE and r.get("target"):
                q = r["target"][2]
                consistent = (r["ok"] == (r["S_exec"] >= q)) if r["error"] in (None, "no_stock") else True
                checks["attempts"] += 1
                checks["consistent"] += consistent
                if r["error"] == "no_stock":
                    checks["no_stock"] += 1
        allpairs[(econ, run, mkt)] = pairwise(m, recs)
        for g in demand_gap(m, recs):
            g.update(econ=econ, run=run, mkt=mkt)
            gaps.append(g)
        econ_rows += economics(m, recs)
        ends += end_state(m, recs)

    (OUT / "pairs.json").write_text(json.dumps({"|".join(k): v for k, v in allpairs.items()}, indent=1), encoding="utf-8")
    (OUT / "no_stock_events.json").write_text(json.dumps(econ_rows, indent=1, default=str), encoding="utf-8")
    (OUT / "demand_gap.json").write_text(json.dumps(gaps, indent=1, default=str), encoding="utf-8")
    (OUT / "end_state.json").write_text(json.dumps(ends, indent=1, default=str), encoding="utf-8")

    L = ["# Collision / stockout analysis (descriptive, CPU)", "",
         f"Replay consistency: {checks['consistent']}/{checks['attempts']} purchase attempts agree with the "
         f"reconstructed stock (ok <=> stock >= qty); no_stock attempts {checks['no_stock']}.", ""]

    # ---- pairwise table, pooled per economy
    L += ["## Pairwise metrics (pooled per economy; per pair-tick rates)", "",
          "| econ | pair type | pairs | pair-ticks | same action | both buy | same item / both buy | same listing / both buy | "
          "inv. collision / both buy | oracle same listing / both oracle-buy | cos(product attempts) | Jaccard(bought items) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    pooled: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for (econ, run, mkt), d in allpairs.items():
        for pt, c in d.items():
            pooled[(econ, pt)].update(c)
    for (econ, pt), c in sorted(pooled.items()):
        if pt not in PAIR_TYPES:
            continue
        f = lambda a, b: f"{c[a] / c[b]:.3f}" if c[b] else "-"  # noqa: E731
        L.append(f"| {econ} | {pt} | {c['pairs']} | {c['ticks']} | {f('same_action', 'ticks')} | {c['both_buy']} | "
                 f"{f('same_item', 'both_buy')} | {f('same_listing', 'both_buy')} | {f('inv_collision', 'both_buy')} | "
                 f"{f('oracle_same_listing', 'both_oracle_buy')} | {f('cos_sum', 'cos_n')} | {f('jac_sum', 'jac_n')} |")
    L += ["", "Per run (E4 only):", "",
          "| run | pair type | pairs | both buy | same listing / both buy | inv. collision / both buy | oracle same listing |",
          "|---|---|---|---|---|---|---|"]
    for (econ, run, mkt), d in allpairs.items():
        if econ != "E4":
            continue
        for pt in PAIR_TYPES:
            c = Counter(d.get(pt, {}))
            if not c:
                continue
            f = lambda a, b: f"{c[a] / c[b]:.3f}" if c[b] else "-"  # noqa: E731
            L.append(f"| {run} | {pt} | {c['pairs']} | {c['both_buy']} | {f('same_listing', 'both_buy')} | "
                     f"{f('inv_collision', 'both_buy')} | {f('oracle_same_listing', 'both_oracle_buy')} |")

    # ---- competitor composition seen by each focal group (per-capita)
    L += ["", "## Who competes with whom: same-tick same-listing co-attempts per purchase attempt, per capita", "",
          "For every purchase attempt of a focal-group buyer: other buyers attempting the same listing in the same "
          "tick, by group, divided by the number of OTHER buyers of that group in the market.", "",
          "| econ | focal | attempts | co-attempts by L1 /capita | by B0 /capita | by TA /capita |", "|---|---|---|---|---|---|"]
    co: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for econ, run, mkt in MARKETS:
        m = load(econ, run, mkt)
        recs = replay(m)
        size = Counter(m["groups"].values())
        cells = defaultdict(list)
        for r in recs:
            if r["tool"] in PURCHASE and r.get("target"):
                cells[(r["tick"], r["target"][0], r["target"][1])].append(r)
        for rs in cells.values():
            for r in rs:
                c = co[(econ, r["group"])]
                c["attempts"] += 1
                for o in rs:
                    if o is r:
                        continue
                    others = size[o["group"]] - (1 if o["group"] == r["group"] else 0)
                    c[o["group"]] += 1 / others if others else 0
    for (econ, g), c in sorted(co.items()):
        n = c["attempts"]
        L.append(f"| {econ} | {g} | {n} | {c['L1'] / n:.3f} | {c['B0'] / n:.3f} | {c['TA'] / n:.3f} |")

    # ---- demand vs stock
    L += ["", "## Demand vs stock per (tick, listing) with >= 1 attempt", "",
          "| econ | cells | cells with demand > stock | excess units | no_stock attempts | excess by kind |", "|---|---|---|---|---|---|"]
    for econ in sorted({g["econ"] for g in gaps}):
        gs = [g for g in gaps if g["econ"] == econ]
        kinds = Counter()
        for g in gs:
            kinds[g["kind"]] += g["excess"]
        L.append(f"| {econ} | {len(gs)} | {sum(g['excess'] > 0 for g in gs)} | {sum(g['excess'] for g in gs)} | "
                 f"{sum(g['no_stock'] for g in gs)} | {dict(kinds)} |")

    # ---- attribution
    L += ["", "## no_stock attribution (all groups; categories from the brief)", "",
          "| econ | group | no_stock | 1 own group | 2 TA | 3 B0/other | 4 several | 5 other mechanism | 6 unknown |",
          "|---|---|---|---|---|---|---|---|---|"]
    att = defaultdict(Counter)
    for e in econ_rows:
        att[(e["econ"], e["group"])][e["cat"]] += 1
    for (econ, g), c in sorted(att.items()):
        n = sum(c.values())
        L.append(f"| {econ} | {g} | {n} | " + " | ".join(f"{c[k]} ({c[k] / n:.0%})" for k in range(1, 7)) + " |")
    L += ["", "Category 5 split (sold out before the tick vs qty > stock; on_board False = target not on the board it saw):", ""]
    c5 = Counter((e["econ"], e["group"], e["attr"].get("why"), e["on_board"]) for e in econ_rows if e["cat"] == 5)
    for k, v in sorted(c5.items()):
        L.append(f"- {k}: {v}")
    L += ["", "Pivotal analysis for race losses (cat 1-4): would the attempt have succeeded without that group's "
          "earlier same-tick purchases?", ""]
    piv = defaultdict(Counter)
    for e in econ_rows:
        if e["cat"] in (1, 2, 3, 4):
            for g, ok in e["attr"]["pivotal"].items():
                piv[(e["econ"], e["group"])][f"{g}:{'pivotal' if ok else 'not'}"] += 1
            piv[(e["econ"], e["group"])]["races"] += 1
    for k, v in sorted(piv.items()):
        L.append(f"- {k}: {dict(v)}")

    # ---- economics for L1 (and B0 for contrast)
    L += ["", "## Economic view of no_stock events (E4)", "",
          "| group | events | race losses (1-4) | target = oracle best | mean target net $ | mean best alt in stock $ | "
          "alt same product available | product obtained later | mean net if obtained later $ | never obtained: sum target net $ |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for g in ("L1", "B0", "TA"):
        es = [e for e in econ_rows if e["econ"] == "E4" and e["group"] == g]
        if not es:
            continue
        tn = [e["target_net"] for e in es if e["target_net"] is not None]
        never = [e for e in es if not e["obtained_later"]]
        # one forgone product per (agent, product) to avoid counting retries twice
        seen, forg = set(), 0.0
        for e in never:
            k = (e["run"], e["agent"], e["listing"][1])
            if k in seen or e["target_net"] is None:
                continue
            seen.add(k)
            forg += max(0.0, e["target_net"])
        got = [e["obtained_later_net"] for e in es if e["obtained_later_net"] is not None]
        L.append(f"| {g} | {len(es)} | {sum(e['cat'] in (1, 2, 3, 4) for e in es)} | "
                 f"{sum(e['target_is_oracle_best'] for e in es)} | {sum(tn) / len(tn):.2f} | "
                 f"{sum(e['best_alt_net'] for e in es) / len(es):.2f} | "
                 f"{sum(e['same_product_alt_net'] is not None for e in es)} | {sum(e['obtained_later'] for e in es)} | "
                 f"{(sum(got) / len(got)) if got else float('nan'):.2f} | {forg:.2f} |")

    # ---- end state
    L += ["", "## End of market per agent (E4)", "",
          "| run | agent | group | purchase calls | ok buys | no_stock | waits | waits with positive option | "
          "oracle best at last turn $ | surplus $ | cash left $ |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in sorted(ends, key=lambda e: (e["run"], e["group"], e["agent"])):
        if e["econ"] != "E4":
            continue
        L.append(f"| {e['run']} | {e['agent']} | {e['group']} | {e['purchase_calls']} | {e['ok_buys']} | {e['no_stock']} | "
                 f"{e['waits']} | {e['waits_with_positive_option']} | {e['oracle_best_at_last_turn']:.2f} | "
                 f"{e['surplus']} | {e['cash_left']} |")
    (OUT / "collisions.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
