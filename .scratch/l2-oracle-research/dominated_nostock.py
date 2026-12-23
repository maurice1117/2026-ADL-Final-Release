"""no_stock rate split by (agrees with training-label oracle) x (choice stock-dominated). CPU, descriptive.

    .venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/dominated_nostock.py
"""
import json, sys
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from adlresearch import diag, l1audit  # noqa: E402
from stockout_analysis import DEV_RUNS, DIAG_RUNS, guard, group_of, read_jsonl  # noqa: E402

acc = defaultdict(lambda: [0, 0])
for run in DEV_RUNS + DIAG_RUNS:
    guard(run)
    for mdir in sorted((REPO / "runs" / run / "markets").iterdir()):
        agents = {a["agent"]: a for a in read_jsonl(mdir / "agents.jsonl")}
        b0 = next(a for a in agents.values() if a["role"] == "buyer")
        varies = frozenset(r["product_id"] for r in b0["situation"]["market_overview"] if r.get("quality_varies"))
        for e in read_jsonl(mdir / "events.jsonl"):
            if e.get("type") != "turn" or e["role"] != "buyer" or e.get("tool") != "buy_listed":
                continue
            obs = e["observation"]; a = e.get("args") or {}
            lo = l1audit.label_oracle(obs, varies)
            stock = {(b["seller"], b["product_id"]): int(b.get("in_stock", 0) or 0) for b in obs.get("board") or []}
            cands = [c for c in diag.oracle_candidates(obs, varies) if c["kind"] == "listing" and c["net"] > 0]
            ch = next((c for c in cands if c["seller"] == a.get("seller_id") and c["product_id"] == a.get("product_id")), None)
            if ch is None or lo["best"] is None:
                continue
            g = ("dev:" if run in DEV_RUNS else "diag:") + group_of(run, e["agent"], "")
            agree = ch["seller"] == lo["best"].get("seller") and ch["product_id"] == lo["best"]["product_id"]
            s0 = stock.get((ch["seller"], ch["product_id"]), 0)
            dom = any(c is not ch and c["net"] >= ch["net"] - 1e-6 and stock.get((c["seller"], c["product_id"]), 0) > s0 for c in cands)
            ns = (e.get("result") or {}).get("error") == "no_stock"
            for key in (f"{g}|agree={agree}", f"{g}|dominated={dom}"):
                acc[key][0] += ns; acc[key][1] += 1
out = {k: {"no_stock": v[0], "n": v[1], "rate": round(v[0] / v[1], 3)} for k, v in sorted(acc.items())}
(HERE / "out" / "dominated_nostock.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
