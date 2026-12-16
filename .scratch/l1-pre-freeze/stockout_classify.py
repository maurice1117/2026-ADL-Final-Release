import json, sys
from pathlib import Path
from collections import Counter, defaultdict
seat = {"R085a": {"SA": "L1", "SB": "B0"}, "R085b": {"SA": "B0", "SB": "L1"}}
agg = defaultdict(Counter)
seen_stock = defaultdict(Counter)
for run in ("R085a", "R085b"):
    for evp in sorted(Path(f"runs/{run}/markets").glob("*/events.jsonl")):
        rows = [json.loads(l) for l in evp.read_text(encoding="utf-8").splitlines() if l.strip()]
        fails = defaultdict(set)      # agent -> {(seller, pid)} that failed no_stock before
        for i, r in enumerate(rows):
            if r.get("type") != "turn" or r.get("role") != "buyer": continue
            g = seat[run].get(r["agent"][:2])
            if not g: g = "TA"
            if r.get("tool") not in ("buy_listed", "accept_offer"): continue
            res = r.get("result") or {}
            a = r.get("args") or {}
            c = agg[g]; c["buy_calls"] += 1
            if res.get("ok"): c["ok"] += 1; continue
            err = res.get("error"); c["err:" + str(err)] += 1
            if err != "no_stock" or r["tool"] != "buy_listed": continue
            key = (a.get("seller_id"), a.get("product_id"))
            board = (r.get("observation") or {}).get("board") or []
            lst = [b for b in board if (b["seller"], b["product_id"]) == key]
            if key in fails[r["agent"]]: c["ns_repeat_same_listing"] += 1
            if not lst: c["ns_listing_absent_on_board"] += 1
            elif lst[0]["in_stock"] <= 0: c["ns_board_showed_0"] += 1
            else:
                c["ns_board_showed_stock(race)"] += 1
                seen_stock[g][min(lst[0]["in_stock"], 5)] += 1
                # who bought it between: other turns at same tick/round before this one
                rnd, tick = r["round"], r["tick"]
                same_tick = [x for x in rows[:i] if x.get("type") == "turn" and x.get("tick") == tick and x.get("round") == rnd
                             and x.get("tool") == "buy_listed" and (x.get("result") or {}).get("ok")
                             and ((x.get("args") or {}).get("seller_id"), (x.get("args") or {}).get("product_id")) == key]
                c["race_taken_same_tick"] += bool(same_tick)
                c["race_taken_by_TA"] += any(seat[run].get(x["agent"][:2]) is None for x in same_tick)
                # was it the cheapest positive-net listing for this agent?
                u = r["observation"]["you"]["utility_of_next_unit"]; cash = r["observation"]["you"]["cash"]
                cands = [(u.get(b["product_id"], 0) - b["price"], b["seller"], b["product_id"]) for b in board
                         if b["in_stock"] > 0 and b["price"] <= cash and u.get(b["product_id"], 0) > b["price"]]
                best = max(cands)[1:] if cands else None
                c["race_target_was_best"] += best == key
            fails[r["agent"]].add(key)
for g in ("L1", "B0", "TA"):
    print(g, dict(agg[g]), "stock seen at race:", dict(sorted(seen_stock[g].items())))
