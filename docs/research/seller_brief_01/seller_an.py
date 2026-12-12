"""CPU-only seller analysis over existing market events (R010, R011, R045a). Reads only; writes JSON to argv[2]."""
import json, sys, collections, statistics as st
from pathlib import Path

ROOT = Path(sys.argv[1])
RUNS = {"R010": ["e0_m0", "e0_m1"], "R011": ["e0_m0"], "R045a": ["e0_m0", "e1_m0", "e2_m0"]}
PHASE = {"R010": 1, "R011": 2, "R045a": 2}


def group(agent):
    if agent.startswith("B0"):
        return "B0"
    base = agent.split("_seller_")[1]          # p1, p1_2 ...
    return "TA_" + base.split("_")[0]


rows, prod_rows, turn_rows, market_rows = [], [], [], []
for run, mkts in RUNS.items():
    for m in mkts:
        d = ROOT / run / "markets" / m
        fin = json.load(open(d / "final.json"))
        ev = [json.loads(l) for l in open(d / "events.jsonl")]
        plans = {p["product_id"]: p for p in fin["schema"]["products"]}
        lists = {p["id"]: p["ref_price"] / 100 for p in fin["products"]}
        val = {pid: p["utility"][0] for pid, p in plans.items()}
        cost = {pid: p["cost"] for pid, p in plans.items()}
        kind = {pid: p["kind"] for pid, p in plans.items()}
        trades = fin["trades"]
        # initial stock from first seller observation
        init = {}
        for e in ev:
            if e["type"] == "turn" and e["role"] == "seller" and e["agent"] not in init:
                init[e["agent"]] = dict(e["observation"]["you"]["stock"])
        sellers = [s["id"] for s in fin["sellers"]]
        buyers = fin["buyers"]
        total_cash0 = sum(b["budget"] for b in buyers) / 100
        total_cash_end = sum(b["cash"] for b in buyers) / 100
        # market-level
        mk = dict(run=run, market=m, phase=PHASE[run], buyer_cash0=total_cash0,
                  buyer_spent=round(total_cash0 - total_cash_end, 2),
                  units_for_sale=sum(sum(v.values()) for v in init.values()),
                  units_sold=sum(t["qty"] for t in trades),
                  max_gains=sum(q * (val[p] - cost[p]) for s in init for p, q in init[s].items()),
                  realised_gains=sum(t["qty"] * ((val[t["product"]] * (0.4 if t["grade"] == "low" else 1)) - cost[t["product"]] * (0.5 if t["grade"] == "low" else 1)) for t in trades),
                  seller_profit=0.0)
        # per seller
        turns = collections.defaultdict(list)
        for e in ev:
            if e["type"] == "turn" and e["role"] == "seller":
                turns[e["agent"]].append(e)
        for s in sellers:
            st_ = init[s]
            my = [t for t in trades if t["seller"] == s]
            rev = sum(t["price"] / 100 * t["qty"] for t in my)
            cos = sum((cost[t["product"]] * (0.5 if t["grade"] == "low" else 1)) * t["qty"] for t in my)
            units = sum(t["qty"] for t in my)
            initu = sum(st_.values())
            by_kind = collections.defaultdict(lambda: dict(init=0, sold=0, profit=0.0, rev=0.0, maxgain=0.0, capture_num=0.0, lowunits=0, lowprofit_extra=0.0, below_cost_units=0, units_board=0, units_offer=0))
            for p, q in st_.items():
                k = by_kind[kind[p]]
                k["init"] += q
                k["maxgain"] += q * (val[p] - cost[p])
            for t in my:
                p = t["product"]; k = by_kind[kind[p]]
                uc = cost[p] * (0.5 if t["grade"] == "low" else 1)
                pr = t["price"] / 100
                k["sold"] += t["qty"]; k["rev"] += pr * t["qty"]; k["profit"] += (pr - uc) * t["qty"]
                k["capture_num"] += t["qty"] * (pr - cost[p]) / (val[p] - cost[p])
                if t["grade"] == "low":
                    k["lowunits"] += t["qty"]; k["lowprofit_extra"] += 0.5 * cost[p] * t["qty"]
                if pr < uc:
                    k["below_cost_units"] += t["qty"]
                k["units_board" if t["via"] == "board" else "units_offer"] += t["qty"]
                prod_rows.append(dict(run=run, market=m, agent=s, group=group(s), product=p, kind=kind[p],
                                      price=pr, cost=cost[p], value=val[p], list=lists[p], grade=t["grade"],
                                      via=t["via"], qty=t["qty"], round=t["round"], tick=t["tick"],
                                      buyer=t["buyer"]))
            # unsold
            unsold_gain = sum(q_left * (val[p] - cost[p]) for p, q0 in st_.items()
                              for q_left in [q0 - sum(t["qty"] for t in my if t["product"] == p)])
            # actions
            tl = turns[s]
            tools = collections.Counter(e["tool"] for e in tl)
            fails = collections.Counter((e["result"] or {}).get("error") for e in tl if e["result"] and not e["result"].get("ok"))
            out_tok = [e["llm"]["usage"]["output_tokens"] for e in tl if e.get("llm") and e["llm"].get("usage")]
            ps_len = [len(e.get("private_state") or "") for e in tl]
            budget_hit = sum(1 for e in tl if e.get("llm") and (e["llm"].get("outcome") not in ("accepted", None)))
            # set_price analysis
            sp = [e for e in tl if e["tool"] == "set_price" and e["result"] and e["result"].get("ok")]
            listed = {}
            reprice = 0; cuts = 0; raises = 0; zero_stock_sets = 0; below_cost_sets = 0; above_value_sets = 0
            first_price_ratio = []
            for e in sp:
                a = e["args"]; p = a["product_id"]
                try:
                    price = float(a["price"])
                except Exception:
                    continue
                stock_now = e["observation"]["you"]["stock"].get(p, 0)
                if stock_now == 0:
                    zero_stock_sets += 1
                if price < cost[p] * (0.5 if a.get("grade") == "low" else 1):
                    below_cost_sets += 1
                if price > val[p]:
                    above_value_sets += 1
                if p in listed:
                    reprice += 1
                    if price < listed[p]: cuts += 1
                    elif price > listed[p]: raises += 1
                else:
                    first_price_ratio.append(price / lists[p])
                listed[p] = price
            items_with_stock = [p for p, q in st_.items() if q > 0]
            listed_cov = len([p for p in items_with_stock if p in listed]) / max(1, len(items_with_stock))
            # turn at which all stocked items got a first listing
            offers = [e for e in tl if e["tool"] == "make_offer"]
            offer_ok = [e for e in offers if e["result"] and e["result"].get("ok")]
            offer_ids = {e["result"]["data"]["offer_id"] for e in offer_ok}
            accepted_offer_units = sum(t["qty"] for t in my if t["via"] != "board")
            fin_offers = {o["id"]: o for o in fin["offers"]}
            # waits by round, actions by round
            per_round = collections.Counter((e["round"], e["tool"]) for e in tl)
            sales_by_round = collections.Counter()
            for t in my: sales_by_round[t["round"]] += t["qty"]
            row = dict(run=run, market=m, phase=PHASE[run], agent=s, group=group(s),
                       profit=round(rev - cos, 2), revenue=round(rev, 2), cost_sold=round(cos, 2),
                       units_sold=units, init_units=initu, sell_through=round(units / initu, 3),
                       margin_per_unit=round((rev - cos) / units, 2) if units else None,
                       markup=round(rev / cos, 3) if cos else None,
                       max_gain=sum(v["maxgain"] for v in by_kind.values()),
                       unsold_gain=unsold_gain,
                       capture=round(sum(v["capture_num"] for v in by_kind.values()) / units, 3) if units else None,
                       by_kind={k: dict(v) for k, v in by_kind.items()},
                       tools=dict(tools), fails={str(k): v for k, v in fails.items()},
                       n_turns=len(tl), out_tok_mean=round(st.mean(out_tok), 1) if out_tok else None,
                       out_tok_sum=sum(out_tok), ps_len_mean=round(st.mean(ps_len), 1), budget_or_fail_turns=budget_hit,
                       reprice=reprice, cuts=cuts, raises=raises, zero_stock_sets=zero_stock_sets,
                       below_cost_sets=below_cost_sets, above_value_sets=above_value_sets,
                       first_price_over_list=round(st.mean(first_price_ratio), 3) if first_price_ratio else None,
                       listed_coverage=round(listed_cov, 3), n_items_stocked=len(items_with_stock),
                       offers_made=len(offers), offers_ok=len(offer_ok), offer_units_sold=accepted_offer_units,
                       sales_by_round=dict(sales_by_round),
                       per_round={f"{r}:{t}": c for (r, t), c in per_round.items()},
                       low_units=sum(t["qty"] for t in my if t["grade"] == "low"))
            rows.append(row)
            mk["seller_profit"] += rev - cos
            for e in tl:
                turn_rows.append(dict(run=run, market=m, agent=s, group=group(s), round=e["round"], tick=e["tick"],
                                      tool=e["tool"], ok=bool(e["result"] and e["result"].get("ok")),
                                      err=(e["result"] or {}).get("error"), args=e["args"],
                                      ps=e.get("private_state"), text=(e.get("llm") or {}).get("text"),
                                      reasoning=(e.get("llm") or {}).get("reasoning"),
                                      out_tok=((e.get("llm") or {}).get("usage") or {}).get("output_tokens"),
                                      stock=e["observation"]["you"]["stock"],
                                      board=e["observation"].get("board"),
                                      msgs=e["observation"].get("new_messages")))
        mk["seller_profit"] = round(mk["seller_profit"], 2)
        market_rows.append(mk)

out = Path(sys.argv[2]); out.mkdir(exist_ok=True)
json.dump(rows, open(out / "sellers.json", "w"), indent=1)
json.dump(prod_rows, open(out / "trades.json", "w"))
json.dump(turn_rows, open(out / "turns.json", "w"))
json.dump(market_rows, open(out / "markets.json", "w"), indent=1)
print(len(rows), len(prod_rows), len(turn_rows))
