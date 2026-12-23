"""CPU-only audit: can one student's three buyer personas (p1, p2, p3) end up in the same market?

Uses the UNMODIFIED engine casting code (adlmarket.casting.plan_markets) with dummy AgentSpecs
that mirror what run_economy.py builds for phases 2 and 3 (configs/economy.yaml defaults):
  - personas_per_student = 3  -> copies <id>_p1.._p3 with variant_of=<id>   (adlmarket/config.py expand_agents)
  - phase 2: buyers = students + TA anchors (partition, per_market 10, pad TA buyers); sellers = TA (sample, 5)
  - phase 3: buyers = students (partition, 10); sellers = students (partition, exact, 5, pad TA sellers)
  - market_count "min" (EconomyConfig default), repeats 3 (economies), rotate true
Counts, over many casting seeds and class sizes, how often two copies of the same student share a market.

Run (repo root):  python .scratch/multi-agent-research/casting_sim.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from adlmarket.casting import markets_per_repeat, plan_markets  # noqa: E402
from adlmarket.config import AgentSpec, Casting, SideCasting  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"


def copies(owner: str, role: str, n: int = 3) -> list[AgentSpec]:
    return [AgentSpec(id=f"{owner}_{role}_p{k}", role=role, owner=owner, model="x",
                      variant_of=f"{owner}_{role}") for k in range(1, n + 1)]


def run(n_students: int, phase: int, seeds: range) -> dict:
    stu_buyers = [a for i in range(n_students) for a in copies(f"s{i:03d}", "buyer")]
    ta_buyers = copies("ta", "buyer")                     # TA anchors play among students (phase 2)
    ta_sellers = copies("ta", "seller")
    stu_sellers = [a for i in range(n_students) for a in copies(f"s{i:03d}", "seller")]
    if phase == 2:
        buyers = stu_buyers + ta_buyers
        cast = Casting(sellers=SideCasting(agents=[], per_market=5, mode="sample"),
                       buyers=SideCasting(agents=[], per_market=10, mode="partition", pad=["ta"]),
                       repeats=3, market_count="min", rotate=True)
        sellers = ta_sellers
        pads = {"buyers": ta_buyers}
    else:
        buyers = stu_buyers
        sellers = stu_sellers
        cast = Casting(sellers=SideCasting(agents=[], per_market=5, mode="partition", exact=True, pad=["ta"]),
                       buyers=SideCasting(agents=[], per_market=10, mode="partition", pad=["ta"]),
                       repeats=3, market_count="min", rotate=True)
        pads = {"buyers": ta_buyers, "sellers": ta_sellers}
    n_m = markets_per_repeat(cast, sellers, buyers)
    shared = Counter()
    checked = 0
    for seed in seeds:
        plans = plan_markets(cast, sellers, buyers, seed, pads=pads)
        seen = set()
        for p in plans:
            key = (p.repeat, p.index)
            if key in seen:            # rotations of one market share their seats
                continue
            seen.add(key)
            per = Counter(a.variant_of for a in p.buyers if a.owner != "ta")
            for owner_file, c in per.items():
                checked += 1
                shared[c] += 1
    return {"n_students": n_students, "phase": phase, "markets_per_economy": n_m,
            "student_market_slots": checked,
            "copies_per_market_hist": dict(sorted(shared.items())),
            "share_any_two": sum(v for k, v in shared.items() if k >= 2)}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    res = []
    for n in (5, 8, 9, 10, 20, 50, 100, 150):
        for phase in (2, 3):
            try:
                res.append(run(n, phase, range(50)))
            except ValueError as exc:     # e.g. too few agents for the market size
                res.append({"n_students": n, "phase": phase, "error": str(exc)})
    (OUT / "casting_sim.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("| students | phase | markets/economy | (student,market) slots | copies-in-same-market histogram | slots with >=2 copies |")
    print("|---|---|---|---|---|---|")
    for r in res:
        if "error" in r:
            print(f"| {r['n_students']} | {r['phase']} | error: {r['error'][:60]} | | | |")
            continue
        print(f"| {r['n_students']} | {r['phase']} | {r['markets_per_economy']} | {r['student_market_slots']} | "
              f"{r['copies_per_market_hist']} | {r['share_any_two']} |")


if __name__ == "__main__":
    main()
