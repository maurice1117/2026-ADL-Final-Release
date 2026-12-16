import json
from pathlib import Path
from collections import Counter, defaultdict
seat = {"R085a": {"SA": "L1", "SB": "B0"}, "R085b": {"SA": "B0", "SB": "L1"}}
out = defaultdict(lambda: defaultdict(list))
for run in ("R085a", "R085b"):
    for evp in sorted(Path(f"runs/{run}/markets").glob("*/events.jsonl")):
        rows = [json.loads(l) for l in evp.read_text(encoding="utf-8").splitlines() if l.strip()]
        by = defaultdict(list)
        for r in rows:
            if r.get("type") == "turn" and r.get("role") == "buyer": by[r["agent"]].append(r)
        for ag, ts in by.items():
            g = seat[run].get(ag[:2], "TA")
            tools = Counter(t.get("tool") for t in ts)
            # turns with a positive-net in-stock affordable listing on the board where the agent did NOT buy successfully
            opp_missed = 0; after_ns = Counter()
            for j, t in enumerate(ts):
                o = t["observation"]; u = o["you"]["utility_of_next_unit"]; cash = o["you"]["cash"]
                pos = [b for b in o["board"] if b["in_stock"] > 0 and b["price"] <= cash and u.get(b["product_id"], 0) > b["price"]]
                ok = (t.get("result") or {}).get("ok") and t.get("tool") in ("buy_listed", "accept_offer")
                if pos and not ok: opp_missed += 1
                if (t.get("result") or {}).get("error") == "no_stock" and j + 1 < len(ts):
                    n = ts[j + 1]; after_ns["next_ok_buy" if (n.get("result") or {}).get("ok") and n.get("tool") in ("buy_listed","accept_offer") else "next_" + str(n.get("tool"))] += 1
            last = ts[-1]["observation"]
            u = last["you"]["utility_of_next_unit"]
            pos_end = [b for b in last["board"] if b["in_stock"] > 0 and b["price"] <= last["you"]["cash"] and u.get(b["product_id"], 0) > b["price"]]
            out[g]["turns"].append(len(ts)); out[g]["wait"].append(tools.get("wait", 0))
            out[g]["opp_missed_turns"].append(opp_missed); out[g]["cash_end"].append(last["you"]["cash"])
            out[g]["pos_listings_last_turn"].append(len(pos_end))
            for k, v in after_ns.items(): out[g]["after_ns:" + k].append(v)
for g in ("L1", "B0", "TA"):
    d = out[g]
    print(g, {k: round(sum(v) / len(d["turns"]), 2) for k, v in d.items()})
