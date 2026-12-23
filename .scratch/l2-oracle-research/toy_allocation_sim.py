"""L2 oracle research -- TOY allocation model (illustration of continuation value, NOT evidence about the engine).

Why: a myopic 'expected surplus' oracle (p_success x net) ignores that an uncontested item is usually still
available next tick while a contested one is not. This toy shows how the sign of 'switch away from the
contested top item' depends on tick slack and on how herd-like the competitors are.

Model (deliberately simple; every assumption is listed):
  * the 24 played items of the public item list (items_example.json; dev data, no R085/E4), one fixed price
    per product = list price; EV = value (x 0.586 for low_grade items, the §11.3 evaluation-oracle factor);
  * supply per product from the spec kinds (scarce 6, balanced/monopoly/oligopoly 10, competitive 15), split
    evenly over the sellers that carry it (monopoly 1, oligopoly 3, others 5) -> separate listings;
  * 10 buyers, identical values (spec p.28), budget not binding (observed: 40-60% cash left, binding.json);
  * tick 1 board is empty; ticks 2..T: every buyer observes stock, picks one listing, actions applied in a
    uniformly random order; a buy succeeds iff that listing still has stock; one unit per product counts;
  * competitors: 'herd' = all greedy; 'noisy' = greedy with prob 0.6, else uniform among their top-5.
p_hat for the expected-net policy = dev empirical success by observed in_stock (stockout_analysis.py, B_dev
by_in_stock: 1 -> 0.38, 2 -> 0.61, 3 -> 0.71, 4+ -> 0.88).

    .venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/toy_allocation_sim.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SUPPLY = {"scarce": 6, "balanced": 10, "monopoly": 10, "oligopoly": 10, "competitive": 15}
SELLERS = {"scarce": 5, "balanced": 5, "monopoly": 1, "oligopoly": 3, "competitive": 5}
QV = 0.586
P_HAT = {1: 0.38, 2: 0.61, 3: 0.71}
SIMS = 500


def items():
    d = json.loads((REPO / "scenarios/public/items_example.json").read_text(encoding="utf-8"))
    out = []
    for it in d["items"]:
        if "kind" not in it:
            continue
        ev = it["buyer_value"] * (QV if it.get("low_grade") else 1.0)
        out.append({"pid": it["id"], "net": ev - it["list_price"], "kind": it["kind"]})
    return [x for x in out if x["net"] > 0]


def listings(its):
    L = []
    for it in its:
        n, k = SUPPLY[it["kind"]], SELLERS[it["kind"]]
        for s in range(k):
            q = n // k + (1 if s < n % k else 0)
            if q:
                L.append({"pid": it["pid"], "net": it["net"], "seller": s, "stock": q})
    return L


def p_hat(stock):
    return P_HAT.get(stock, 0.88)


def choose(policy, L, owned, recent_fail, rng):
    cands = [l for l in L if l["stock"] > 0 and l["pid"] not in owned]
    if not cands:
        return None
    cands.sort(key=lambda l: (-l["net"], -l["stock"], l["seller"]))
    top = cands[0]
    if policy == "greedy":
        return top
    if policy == "tie_stock$2":
        return max((l for l in cands if l["net"] >= top["net"] - 2), key=lambda l: (l["stock"], l["net"]))
    if policy == "expected_net":
        return max(cands, key=lambda l: p_hat(l["stock"]) * l["net"])
    if policy == "history_penalty":
        return next((l for l in cands if l["pid"] not in recent_fail), top)
    if policy == "noisy":
        return top if rng.random() < 0.6 else rng.choice(cands[:5])
    raise ValueError(policy)


def simulate(focal_policy, others, T, n_focal=1, seed=0):
    its = items()
    rng = random.Random(f"toy:{focal_policy}:{others}:{T}:{n_focal}:{seed}")
    tot, fails = [0.0] * SIMS, [0] * SIMS
    for s in range(SIMS):
        L = listings(its)
        pol = [focal_policy] * n_focal + [others] * (10 - n_focal)
        owned = [set() for _ in pol]
        recent = [[] for _ in pol]
        surplus = [0.0] * len(pol)
        for t in range(2, T + 1):
            picks = []
            for b, p in enumerate(pol):
                rf = {pid for (tt, pid) in recent[b] if t - tt <= 6}
                picks.append(choose(p, L, owned[b], rf, rng))
            order = list(range(len(pol)))
            rng.shuffle(order)
            for b in order:
                l = picks[b]
                if l is None:
                    continue
                if l["stock"] > 0 and l["pid"] not in owned[b]:
                    l["stock"] -= 1
                    owned[b].add(l["pid"])
                    surplus[b] += l["net"]
                else:
                    recent[b].append((t, l["pid"]))
                    if b < n_focal:
                        fails[s] += 1
        tot[s] = sum(surplus[:n_focal]) / n_focal
    m = sum(tot) / SIMS
    sd = (sum((x - m) ** 2 for x in tot) / (SIMS - 1)) ** 0.5
    return {"mean_focal_surplus": round(m, 2), "se": round(sd / SIMS ** 0.5, 2),
            "mean_focal_fails": round(sum(fails) / SIMS / n_focal, 2)}


def main():
    res = {"max_possible_one_buyer_$": round(sum(i["net"] for i in items()), 2), "n_items_positive": len(items())}
    for others in ("greedy", "noisy"):
        for T in (12, 30):
            for n_focal in (1, 3):
                for pol in ("greedy", "tie_stock$2", "expected_net", "history_penalty"):
                    k = f"others={others}|T={T}|focal_copies={n_focal}|{pol}"
                    res[k] = simulate(pol, others, T, n_focal)
                    print(k, res[k], flush=True)
    (HERE / "out" / "toy_sim.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
