"""Buyer surplus decomposition (NEXT_PHASE_DIAGNOSIS_01 §3, ported from the unversioned tmp/next_phase/diag.py).

Per buyer in one market, in integer cents so the identity is exact:

    C* - surplus = margin + waste + lowloss + miss_avail + miss_unavail + resid

* C*          = sum over products of (value - cost): the surplus of buying one first-grade unit of every product at
                cost (the ceiling a single buyer could reach if every seller listed at cost).
* margin      = what the buyer paid above cost for the first unit of each product it ended up owning
                (the "price gap paid to sellers").
* waste       = everything paid for a second or later unit of a product it already owned.
* lowloss     = value lost because the buyer's best held unit of a product is low grade.
* miss_avail  = gain (value - cost) of products never bought although some listing priced below value was on a
                board at some tick; miss_unavail = the same when no such listing ever existed.
* resid       = what is left of the identity; reported, never hidden (the diagnosis found it small).

Reads ``<market>/final.json`` and ``<market>/transcript.jsonl`` only. Refuses R045b / R045_analysis paths.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from .errors import ResearchError

FORBIDDEN = ("R045b", "R045_analysis")
KEYS = ("surplus", "margin", "waste", "lowloss", "miss_avail", "miss_unavail", "resid", "units", "first_units")


class DecompError(ResearchError):
    pass


def _cents(x: float) -> int:
    return round(float(str(x).lstrip("$")) * 100)


def decompose_market(mdir: Path) -> dict[str, Any]:
    """Per-buyer decomposition (dollars) of one market directory, plus the market's C* (dollars)."""
    if any(f in Path(mdir).parts for f in FORBIDDEN):
        raise DecompError(f"{mdir}: R045b / R045_analysis are never read")
    fin = json.loads((mdir / "final.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (mdir / "transcript.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    plans = {p["product_id"]: p for p in fin["schema"]["products"]}
    low_u = fin["schema"]["low_utility"]
    val = {pid: round(p["utility"][0] * 100) for pid, p in plans.items()}
    cost = {pid: round(p["cost"] * 100) for pid, p in plans.items()}
    sellers = {s["id"]: s for s in fin["sellers"]}
    buyers = {b["id"]: b for b in fin["buyers"]}
    ticks = max((r["tick"] for r in rows), default=0)
    trades_by_tick: dict[int, list] = defaultdict(list)
    for t in fin["trades"]:
        trades_by_tick[t["tick"]].append(t)
    sets_by_tick: dict[int, list] = defaultdict(list)
    for r in rows:
        if r.get("tool") == "set_price" and (r.get("result") or {}).get("ok"):
            a = r["args"]
            sets_by_tick[r["tick"]].append((r["agent"], a["product_id"], _cents(a["price"])))
    stock = {s: dict(b["initial_stock"]) for s, b in sellers.items()}
    listing: dict[tuple[str, str], int] = {}
    cheap_ticks: dict[str, int] = defaultdict(int)       # product -> ticks with some in-stock listing below value
    for t in range(1, ticks + 1):
        seen = {pid for (s, pid), pr in listing.items() if stock[s].get(pid, 0) > 0 and pr < val[pid]}
        for pid in seen:
            cheap_ticks[pid] += 1
        for tr in trades_by_tick[t]:
            stock[tr["seller"]][tr["product"]] -= tr["qty"]
        for s, pid, pr in sets_by_tick[t]:
            listing[(s, pid)] = pr
    c_star = sum(val[p] - cost[p] for p in plans)
    out_buyers = []
    for bid, b in buyers.items():
        trs = sorted((t for t in fin["trades"] if t["buyer"] == bid), key=lambda t: (t["tick"], int(t["id"][1:])))
        seen: set[str] = set()
        margin = waste = lowloss = first_units = 0
        for t in trs:
            pid = t["product"]
            for _ in range(t["qty"]):
                if pid in seen:
                    waste += t["price"]
                else:
                    seen.add(pid)
                    first_units += 1
                    margin += t["price"] - cost[pid]
        for pid in seen:
            if sorted(b["held"][pid], key=lambda g: g == "low")[0] == "low":
                lowloss += val[pid] - round(val[pid] * low_u)
        miss_avail = sum(val[p] - cost[p] for p in plans if p not in seen and cheap_ticks[p] > 0)
        miss_unavail = sum(val[p] - cost[p] for p in plans if p not in seen and cheap_ticks[p] == 0)
        surplus = b["gained_utility"] + b["cash"] - b["budget"]
        resid = c_star - surplus - (margin + waste + lowloss + miss_avail + miss_unavail)
        out_buyers.append({"agent": bid, "surplus": surplus / 100, "margin": margin / 100, "waste": waste / 100,
                           "lowloss": lowloss / 100, "miss_avail": miss_avail / 100,
                           "miss_unavail": miss_unavail / 100, "resid": resid / 100,
                           "units": sum(t["qty"] for t in trs), "first_units": first_units})
    return {"market": mdir.name, "c_star": c_star / 100, "buyers": out_buyers}


def decompose_run(run_dir: Path, group_of: Any) -> dict[str, Any]:
    """Every market of ``run_dir`` -> per group (``group_of(agent_id)``, None = skipped) mean of each key."""
    markets = [decompose_market(m) for m in sorted(p for p in (run_dir / "markets").iterdir() if p.is_dir())]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in markets:
        for b in m["buyers"]:
            g = group_of(b["agent"])
            if g is not None:
                groups[g].append(b)
    mean = {g: {"agent_markets": len(bs), **{k: sum(b[k] for b in bs) / len(bs) for k in KEYS}}
            for g, bs in groups.items()}
    return {"c_star": [m["c_star"] for m in markets], "groups": mean}


def mean_of(rows: list[dict[str, Any]], key: str) -> Optional[float]:
    return sum(r[key] for r in rows) / len(rows) if rows else None
