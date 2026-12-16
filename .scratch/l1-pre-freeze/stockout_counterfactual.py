import json, sys
from pathlib import Path
from collections import Counter
runs = sys.argv[1:]
assert not any("R045b" in r or "R045_analysis" in r for r in runs)
def turns(run):
    for evp in sorted(Path(f"runs/{run}/markets").glob("*/events.jsonl")):
        rows = [json.loads(l) for l in evp.read_text(encoding="utf-8").splitlines() if l.strip()]
        for i, r in enumerate(rows):
            if r.get("type") == "turn" and r.get("role") == "buyer":
                taken = Counter()
                for x in rows[:i]:
                    if x.get("type") == "turn" and x.get("tick") == r["tick"] and x.get("round") == r["round"] \
                            and x.get("tool") == "buy_listed" and (x.get("result") or {}).get("ok"):
                        taken[(x["args"]["seller_id"], x["args"]["product_id"])] += int(x["args"].get("qty") or 1)
                yield r, taken
def ev(run, rule):
    tot = 0.0; n = 0; ag = set(); succ = 0
    for r, taken in turns(run):
        o = r["observation"]; u = o["you"]["utility_of_next_unit"]; cash = o["you"]["cash"]; ag.add((r.get("market"), r["agent"]))
        c = [(u.get(b["product_id"], 0) - b["price"], b["in_stock"], (b["seller"], b["product_id"])) for b in o["board"]
             if b["in_stock"] > 0 and b["price"] <= cash and u.get(b["product_id"], 0) > b["price"]]
        if not c: continue
        n += 1; p = rule(c, taken)
        if p[1] - taken[p[2]] > 0: tot += p[0]; succ += 1
    return n, succ, tot
best = lambda c, t: max(c)
def avoid(th):
    return lambda c, t: max(c) if max(c)[1] > th else max([x for x in c if x[1] > th] or [max(c)])
hind = lambda c, t: max([x for x in c if x[1] - t[x[2]] > 0] or [max(c)])
for run in runs:
    nb = len({(evp.parent.name, json.loads(l)["agent"]) for evp in Path(f"runs/{run}/markets").glob("*/events.jsonl")
              for l in evp.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("role") == "buyer"})
    out = {name: ev(run, f) for name, f in [("best", best), ("avoid<=1", avoid(1)), ("avoid<=2", avoid(2)), ("hindsight", hind)]}
    b = out["best"][2]
    print(run, f"buyer-markets {nb}", " | ".join(f"{k}: succ {v[1]}/{v[0]} net/agent ${v[2]/nb:.1f} ({(v[2]-b)/nb:+.1f})" for k, v in out.items()))
