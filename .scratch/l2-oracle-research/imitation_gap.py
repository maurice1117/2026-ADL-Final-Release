"""L2 oracle research -- does the live L1 policy (R085, DESCRIPTIVE ONLY) follow the training-label oracle?

For every buy_listed decision: agreement with the training-label oracle, R regret of the choice, agreement by
top1-top2 gap, and whether the choice was 'stock-dominated' (another positive listing with net >= chosen net and
strictly more observed stock). Also the same for dev runs (TA / B0 behaviour policies) for reference.

    .venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/imitation_gap.py
"""
import json, sys
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from adlresearch import diag, l1audit  # noqa: E402
from stockout_analysis import DEV_RUNS, DIAG_RUNS, guard, group_of, read_jsonl  # noqa: E402

def main():
    acc = defaultdict(lambda: defaultdict(float))
    for run in DEV_RUNS + DIAG_RUNS:
        guard(run)
        for mdir in sorted((REPO / "runs" / run / "markets").iterdir()):
            agents = {a["agent"]: a for a in read_jsonl(mdir / "agents.jsonl")}
            b0 = next(a for a in agents.values() if a["role"] == "buyer")
            varies = frozenset(r["product_id"] for r in b0["situation"]["market_overview"] if r.get("quality_varies"))
            for e in read_jsonl(mdir / "events.jsonl"):
                if e.get("type") != "turn" or e["role"] != "buyer" or e.get("tool") != "buy_listed":
                    continue
                obs = e["observation"]
                lo = l1audit.label_oracle(obs, varies)
                if lo["best"] is None:
                    continue
                g = ("dev:" if run in DEV_RUNS else "diag:") + group_of(run, e["agent"], str(agents[e["agent"]].get("owner")))
                a = e.get("args") or {}
                stock = {(b["seller"], b["product_id"]): int(b.get("in_stock", 0) or 0) for b in obs.get("board") or []}
                cands = [c for c in diag.oracle_candidates(obs, varies) if c["kind"] == "listing" and c["net"] > 0]
                cands.sort(key=lambda c: -c["net"])
                ch = next((c for c in cands if c["seller"] == a.get("seller_id") and c["product_id"] == a.get("product_id")), None)
                agree = ch is not None and ch["seller"] == lo["best"].get("seller") and ch["product_id"] == lo["best"]["product_id"]
                same_prod = ch is not None and ch["product_id"] == lo["best"]["product_id"]
                regret = lo["net"] - (ch["net"] if ch else 0.0)
                gap = cands[0]["net"] - cands[1]["net"] if len(cands) > 1 else 99
                gb = "gap<=1" if gap <= 1 else "gap1-5" if gap <= 5 else "gap>5"
                A = acc[g]
                A["n"] += 1; A["agree"] += agree; A["agree_product"] += same_prod; A["regret_sum"] += regret
                A[f"{gb}_n"] += 1; A[f"{gb}_agree"] += agree
                if ch is not None:
                    s0 = stock.get((ch["seller"], ch["product_id"]), 0)
                    dom = any(c is not ch and c["net"] >= ch["net"] - 1e-6 and stock.get((c["seller"], c["product_id"]), 0) > s0 for c in cands)
                    A["stock_dominated"] += dom
                    A["label_stock_dominated"] += any(c["net"] >= lo["net"] - 1e-6 and stock.get((c["seller"], c["product_id"]), 0) > stock.get((lo["best"].get("seller"), lo["best"]["product_id"]), 0) for c in cands)
    out = {}
    for g, A in sorted(acc.items()):
        n = A["n"]
        out[g] = {"n": int(n), "agree_label": round(A["agree"] / n, 3), "agree_product": round(A["agree_product"] / n, 3),
                  "mean_regret_$": round(A["regret_sum"] / n, 3),
                  "choice_stock_dominated": round(A["stock_dominated"] / n, 3),
                  "label_choice_stock_dominated": round(A["label_stock_dominated"] / n, 3),
                  **{f"agree|{b}": (round(A[f"{b}_agree"] / A[f"{b}_n"], 3) if A[f"{b}_n"] else None, int(A[f"{b}_n"]))
                     for b in ("gap<=1", "gap1-5", "gap>5")}}
    (HERE / "out" / "imitation_gap.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
