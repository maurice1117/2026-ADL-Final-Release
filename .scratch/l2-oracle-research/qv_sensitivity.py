"""Sensitivity of the training-label oracle to its fixed quality factor (diag.QV_FACTOR = 0.586, i.e. a 69%
low-grade share measured in R011). Observed low-grade shares of quality-varying trades per market are listed
(final.json). For each buyer context: does the label change if the factor were computed from a different
low-grade share, and what R regret (under the 0.586 evaluation oracle) would the changed label carry?
CPU only; R085 rows are descriptive.

    .venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/qv_sensitivity.py
"""
import json, sys
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from adlresearch import diag  # noqa: E402
from stockout_analysis import DEV_RUNS, DIAG_RUNS, guard, read_jsonl  # noqa: E402

LOW_U = diag.LOW_GRADE_UTILITY

def best(obs, varies, f):
    you = obs.get("you", {}); nxt = you.get("utility_of_next_unit", {}) or {}; cash = float(you.get("cash", 0))
    c = []
    for b in obs.get("board") or []:
        if int(b.get("in_stock", 0) or 0) < 1 or float(b["price"]) > cash + 1e-9 or b["product_id"] not in nxt:
            continue
        u = float(nxt[b["product_id"]]); ev = u * f if b["product_id"] in varies else u
        c.append((ev - float(b["price"]), b["product_id"], b["seller"]))
    c = [x for x in c if x[0] > 0]
    return max(c) if c else None

out = {"low_share_by_market": {}, "label_change": {}}
for run in DEV_RUNS + DIAG_RUNS:
    guard(run)
    for mdir in sorted((REPO / "runs" / run / "markets").iterdir()):
        f = json.loads((mdir / "final.json").read_text(encoding="utf-8"))
        qv = {p["product_id"] for p in f["schema"]["products"] if p.get("quality_varies")}
        tr = [t for t in f["trades"] if t["product"] in qv]
        out["low_share_by_market"][f"{run}:{mdir.name}"] = [round(sum(t["grade"] == "low" for t in tr) / len(tr), 3), len(tr)]
        agents = {a["agent"]: a for a in read_jsonl(mdir / "agents.jsonl")}
        b0 = next(a for a in agents.values() if a["role"] == "buyer")
        varies = frozenset(r["product_id"] for r in b0["situation"]["market_overview"] if r.get("quality_varies"))
        for share in (0.2, 0.3, 0.5):
            fac = (1 - share) + share * LOW_U
            key = f"{'dev' if run in DEV_RUNS else 'diag'}|low_share={share}(factor={fac:.3f})"
            d = out["label_change"].setdefault(key, {"contexts": 0, "changed": 0, "regret_sum_under_0.586": 0.0, "gain_sum_under_alt": 0.0})
            for e in read_jsonl(mdir / "events.jsonl"):
                if e.get("type") != "turn" or e["role"] != "buyer":
                    continue
                a0 = best(e["observation"], varies, diag.QV_FACTOR); a1 = best(e["observation"], varies, fac)
                if a0 is None and a1 is None:
                    continue
                d["contexts"] += 1
                if (a0 and a0[1:]) != (a1 and a1[1:]):
                    d["changed"] += 1
                    # value of a1's choice under the 0.586 oracle and of a0's choice under the alternative factor
                    def val(choice, fct):
                        if choice is None: return 0.0
                        u = float(e["observation"]["you"]["utility_of_next_unit"][choice[1]])
                        price = next(float(b["price"]) for b in e["observation"]["board"] if b["product_id"] == choice[1] and b["seller"] == choice[2])
                        return (u * fct if choice[1] in varies else u) - price
                    d["regret_sum_under_0.586"] += val(a0, diag.QV_FACTOR) - val(a1, diag.QV_FACTOR)
                    d["gain_sum_under_alt"] += val(a1, fac) - val(a0, fac)
for k, d in out["label_change"].items():
    n = d["contexts"]
    d["share_changed"] = round(d["changed"] / n, 3)
    d["mean_regret_per_context_if_0.586_true"] = round(d.pop("regret_sum_under_0.586") / n, 3)
    d["mean_gain_per_context_if_alt_true"] = round(d.pop("gain_sum_under_alt") / n, 3)
(HERE / "out" / "qv_sensitivity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
