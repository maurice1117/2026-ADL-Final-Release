"""L2 oracle research -- (1) ties / near-ties with more stock, (2) price drift over rounds. CPU only.

(1) For every no_stock purchase: did the observation hold another positive listing with net >= chosen net - d
    (d = 0, 0.5, 1) and strictly more observed stock? d = 0 is a costless tie-break change (zero R regret).
    Also for every dev context: how often the training-label oracle's tie set holds listings with unequal stock.
(2) Mean board price / list price by round (dev), and the training-label oracle's chosen price / list by round:
    is there a systematic price fall that 'waiting' could exploit?

    .venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/tie_price_analysis.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from adlresearch import diag, l1audit  # noqa: E402
from stockout_analysis import DEV_RUNS, DIAG_RUNS, guard, group_of, read_jsonl  # noqa: E402


def main():
    S = {"tie_alternatives_at_no_stock": {}, "label_oracle_ties": {}, "price_by_round": {}}
    acc = defaultdict(lambda: defaultdict(int))
    lab = defaultdict(int)
    price = defaultdict(lambda: defaultdict(list))
    for run in DEV_RUNS + DIAG_RUNS:
        guard(run)
        dev = run in DEV_RUNS
        for mdir in sorted((REPO / "runs" / run / "markets").iterdir()):
            agents = {a["agent"]: a for a in read_jsonl(mdir / "agents.jsonl")}
            b0 = next(a for a in agents.values() if a["role"] == "buyer")
            varies = frozenset(r["product_id"] for r in b0["situation"]["market_overview"] if r.get("quality_varies"))
            lp = {p["product_id"]: p["list_price"] for p in b0["situation"]["products"]}
            for e in read_jsonl(mdir / "events.jsonl"):
                if e.get("type") != "turn" or e["role"] != "buyer":
                    continue
                obs = e["observation"]
                board = obs.get("board") or []
                if dev and board:
                    ratios = [b["price"] / lp[b["product_id"]] for b in board if lp.get(b["product_id"])]
                    price["board_mean_ratio"][e["round"]].append(sum(ratios) / len(ratios))
                stock = {(b["seller"], b["product_id"]): int(b.get("in_stock", 0) or 0) for b in board}
                cands = [c for c in diag.oracle_candidates(obs, varies) if c["kind"] == "listing" and c["net"] > 0]
                if dev and cands:
                    lo = l1audit.label_oracle(obs, varies)
                    if lo["best"] is not None:
                        b = lo["best"]
                        price["label_choice_ratio"][e["round"]].append(b["price"] / lp[b["product_id"]])
                        tied = [c for c in cands if c["net"] >= lo["net"] - 1e-6]
                        lab["contexts"] += 1
                        if len(tied) > 1:
                            lab["with_ties"] += 1
                            st = [stock.get((c["seller"], c["product_id"]), 0) for c in tied]
                            if len(set(st)) > 1:
                                lab["ties_unequal_stock"] += 1
                            if stock.get((b["seller"], b["product_id"]), 0) < max(st):
                                lab["label_not_max_stock_in_tie"] += 1
                if e.get("tool") != "buy_listed" or (e.get("result") or {}).get("error") != "no_stock":
                    continue
                a = e.get("args") or {}
                ch = next((c for c in cands if c["seller"] == a.get("seller_id") and c["product_id"] == a.get("product_id")), None)
                if ch is None:
                    continue
                g = ("dev:" if dev else "diag:") + group_of(run, e["agent"], str(agents[e["agent"]].get("owner")))
                s0 = stock.get((ch["seller"], ch["product_id"]), 0)
                acc[g]["n"] += 1
                for d in (0.0, 0.5, 1.0):
                    if any(c is not ch and c["net"] >= ch["net"] - d - 1e-6 and stock.get((c["seller"], c["product_id"]), 0) > s0
                           for c in cands):
                        acc[g][f"exists_net>=chosen-{d}_more_stock"] += 1
    S["tie_alternatives_at_no_stock"] = {g: dict(v) for g, v in sorted(acc.items())}
    S["label_oracle_ties"] = dict(lab)
    S["price_by_round"] = {k: {r: round(sum(v) / len(v), 3) for r, v in sorted(d.items())} for k, d in price.items()}
    (HERE / "out" / "tie_price.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
