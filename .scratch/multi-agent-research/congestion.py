"""CPU-only, descriptive + model-based: how much could a buyer gain by NOT joining the crowd?

Builds on collisions.py (same markets, same replay; never R045b). Three questions:

1. Success probability of a purchase attempt, by whether the target is the attempting agent's own oracle best
   (label oracle, adlresearch.l1audit.label_oracle) and by the stock visible at tick start (S0).
2. Gap between the oracle best and the best candidate NOT on the same listing (what diversifying would give up),
   over every L1 / TA decision with a positive oracle best.
3. A unilateral "inventory-aware" re-ranking: EV_c = p_hat(rank_c, S0_c) x net_c, with p_hat estimated from the
   OTHER economy (E1 -> applied to E4 and E4 -> E1) to avoid fitting and scoring on the same attempts. Reports
   how often it would change the greedy choice and the modelled per-turn EV difference. This is a crude
   partial-equilibrium estimate (others' behaviour held fixed, failure = turn lost, success-probability
   confounded by who attempts what); it is a screening number, not an effect estimate.

    py .scratch/multi-agent-research/congestion.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import collisions as C  # noqa: E402
from adlresearch import diag, l1audit  # noqa: E402

BUCKETS = ("1", "2", "3-4", "5+")


def bucket(s: int) -> str:
    return "1" if s <= 1 else "2" if s == 2 else "3-4" if s <= 4 else "5+"


def main() -> None:
    attempts = []          # (econ, group, is_best, S0 bucket, ok)
    decisions = []         # per decision with candidates
    for econ, run, mkt in C.MARKETS:
        m = C.load(econ, run, mkt)
        recs = C.replay(m)
        for r in recs:
            obs = r["obs"]
            lo = l1audit.label_oracle(obs, m["varies"])
            best = lo["best"]
            bkey = None
            if best is not None:
                bkey = (best["seller"], best["product_id"]) if best["kind"] == "listing" else ("offer", best["offer_id"])
            if r["tool"] in C.PURCHASE and r.get("target") and r["error"] in (None, "no_stock"):
                s, p, q, _ = r["target"]
                is_best = bkey is not None and (bkey == (s, p) or
                                                (bkey[0] == "offer" and r["tool"] == "accept_offer" and r["args"].get("offer_id") == bkey[1]))
                attempts.append({"econ": econ, "group": r["group"], "best": is_best, "S0": r["S0"],
                                 "b": bucket(r["S0"]), "ok": r["ok"]})
            if best is None:
                continue
            # candidates (qty 1, positive net), listing-level stock from the board the agent saw
            vis = {(b["seller"], b["product_id"]): int(b.get("in_stock") or 0) for b in obs.get("board") or []}
            cands = []
            for c in diag.oracle_candidates(obs, m["varies"]):
                if c["qty"] != 1 or c["net"] <= 0:
                    continue
                key = (c["seller"], c["product_id"]) if c["kind"] == "listing" else ("offer", c["offer_id"])
                stock = vis.get(key, 1) if c["kind"] == "listing" else 1
                cands.append({"key": key, "product": c["product_id"], "net": c["net"], "S0": stock})
            cands.sort(key=lambda c: -c["net"])
            decisions.append({"econ": econ, "run": run, "group": r["group"], "best_key": bkey,
                              "best_net": lo["net"], "cands": cands, "tool": r["tool"],
                              "chosen": (r["target"][0], r["target"][1]) if r.get("target") else None})

    L = ["# Congestion analysis (descriptive + crude model)", ""]
    # ---- 1. success probability
    L += ["## 1. Purchase success rate by target type and visible stock S0", "",
          "| econ | target | S0=1 | S0=2 | S0=3-4 | S0=5+ | all |", "|---|---|---|---|---|---|---|"]
    phat: dict[str, dict[tuple[bool, str], float]] = {}
    for econ in ("E1", "E4"):
        phat[econ] = {}
        for is_best in (True, False):
            cells = []
            allv = [a for a in attempts if a["econ"] == econ and a["best"] == is_best]
            for b in BUCKETS:
                v = [a["ok"] for a in allv if a["b"] == b]
                rate = sum(v) / len(v) if v else float("nan")
                phat[econ][(is_best, b)] = rate
                cells.append(f"{rate:.2f} (n={len(v)})" if v else "-")
            tot = sum(a["ok"] for a in allv) / len(allv) if allv else float("nan")
            L.append(f"| {econ} | {'own oracle best' if is_best else 'other'} | " + " | ".join(cells) + f" | {tot:.2f} (n={len(allv)}) |")
    L += ["", "Same, L1 attempts only (E4):", "", "| target | S0=1 | S0=2 | S0=3-4 | S0=5+ | all |", "|---|---|---|---|---|---|"]
    for is_best in (True, False):
        allv = [a for a in attempts if a["econ"] == "E4" and a["group"] == "L1" and a["best"] == is_best]
        cells = []
        for b in BUCKETS:
            v = [a["ok"] for a in allv if a["b"] == b]
            cells.append(f"{sum(v) / len(v):.2f} (n={len(v)})" if v else "-")
        tot = sum(a["ok"] for a in allv) / len(allv) if allv else float("nan")
        L.append(f"| {'own oracle best' if is_best else 'other'} | " + " | ".join(cells) + f" | {tot:.2f} (n={len(allv)}) |")

    # ---- 2. cost of diversifying
    L += ["", "## 2. What diversifying gives up: oracle-best net minus best candidate on a different listing", "",
          "| econ | group | decisions (best>0) | mean best net $ | mean 2nd (other listing) $ | mean gap $ | gap <= $1 | gap <= $3 | "
          "2nd is same product (other seller) |", "|---|---|---|---|---|---|---|---|---|"]
    for econ in ("E1", "E4"):
        for g in ("L1", "B0", "TA"):
            ds = [d for d in decisions if d["econ"] == econ and d["group"] == g and len(d["cands"]) >= 1]
            if not ds:
                continue
            gaps, seconds, same_prod = [], [], 0
            for d in ds:
                top = d["cands"][0]
                other = [c for c in d["cands"] if c["key"] != top["key"]]
                sec = other[0]["net"] if other else 0.0
                seconds.append(sec)
                gaps.append(top["net"] - sec)
                same_prod += bool(other) and other[0]["product"] == top["product"]
            n = len(ds)
            L.append(f"| {econ} | {g} | {n} | {sum(c['cands'][0]['net'] for c in ds) / n:.2f} | {sum(seconds) / n:.2f} | "
                     f"{sum(gaps) / n:.2f} | {sum(x <= 1 for x in gaps) / n:.2f} | {sum(x <= 3 for x in gaps) / n:.2f} | "
                     f"{same_prod / n:.2f} |")

    # ---- 3. inventory-aware re-ranking with cross-economy p_hat
    L += ["", "## 3. Unilateral inventory-aware re-ranking (p_hat from the other economy)", "",
          "EV_c = p_hat(is own oracle best, S0 bucket) x net_c. Greedy = oracle best. Modelled per-decision EV; "
          "failure modelled as 0 (turn lost).", "",
          "| applied to | group | decisions | re-rank changes choice | mean EV greedy $ | mean EV re-ranked $ | diff $/decision | "
          "x 29 purchase turns $ |", "|---|---|---|---|---|---|---|---|"]
    for econ, src in (("E4", "E1"), ("E1", "E4")):
        ph = phat[src]
        for g in ("L1", "TA", "B0"):
            ds = [d for d in decisions if d["econ"] == econ and d["group"] == g and d["cands"]]
            if not ds:
                continue
            ch, evg, evr = 0, 0.0, 0.0
            for d in ds:
                def ev(c, is_best):
                    p = ph.get((is_best, bucket(c["S0"])))
                    if p != p:            # nan -> fall back to all-bucket rate of that type
                        p = 0.5
                    return p * c["net"]
                top = d["cands"][0]
                scored = [(ev(c, c["key"] == top["key"]), c) for c in d["cands"]]
                best_ev, best_c = max(scored, key=lambda x: x[0])
                g_ev = scored[0][0]
                evg += g_ev
                evr += best_ev
                ch += best_c["key"] != top["key"]
            n = len(ds)
            L.append(f"| {econ} | {g} | {n} | {ch / n:.2f} | {evg / n:.2f} | {evr / n:.2f} | {(evr - evg) / n:.2f} | "
                     f"{29 * (evr - evg) / n:.1f} |")
    L += ["", "Caveats: p_hat is an observational rate (who attempts a listing is not random); the model ignores that a "
          "lost item may be re-tried later and that turns are only partly binding; others' behaviour is held fixed "
          "(valid only for a unilateral deviation by 1 of 10 buyers)."]
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "congestion.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
