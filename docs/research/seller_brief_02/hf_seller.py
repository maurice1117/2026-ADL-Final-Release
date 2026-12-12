"""CPU-only audit of the official seller trajectories (miulab/ADL26W-final-train @ fa0f94c). Reads only."""
import json, re, sys, collections, statistics as st
import pyarrow.parquet as pq

PATH, OUT = sys.argv[1], sys.argv[2]
J = lambda m: json.loads(m) if isinstance(m, str) else m
TRADE = re.compile(r"Trade (t\d+): (\S+) bought (\d+) x (P\d+) from (\S+) at \$([\d.]+)")
MARK = "YOUR SITUATION (fixed for this market; your own numbers are private):"

rows = []
for r in pq.read_table(PATH).to_pylist():
    if r["role"] != "seller":
        continue
    msgs = [J(m) for m in r["messages"]]
    sysm = msgs[0]["content"]
    persona = sysm.split("<<<PERSONA_SECTION>>>")[1].split("<<<END_PERSONA_SECTION>>>")[0].strip()
    sit = json.loads(sysm.split(MARK)[1])
    me = sit["your_id"]
    lp = {p["product_id"]: p["list_price"] for p in sit["products"]}
    cost = sit["your_unit_cost"]
    stock0 = sit["your_stock"]
    ov = {o["product_id"]: o for o in sit["market_overview"]}
    n_s, n_b = len(sit["sellers"]), len(sit["buyers"])
    board = "no public price board" not in sysm
    values_private = "utilities are private" in sysm or "values each product differently" in sysm

    def kind(p):
        o = ov[p]
        ratio = o["units_for_sale"] / max(1, o["units_buyers_want_at_list_price"])
        if o["sellers_with_stock"] == 1:
            return "single_seller"
        return "short" if ratio < 0.85 else ("surplus" if ratio > 1.15 else "even")

    tools, sets, offers, trades, firsts = collections.Counter(), [], [], {}, []
    sp_zero, fails, n_turn = 0, collections.Counter(), 0
    last_obs, rnd = None, 1
    for m in msgs[1:]:
        if m["role"] == "user":
            try:
                last_obs = json.loads(m["content"])
            except Exception:
                continue
            rnd = last_obs.get("round", rnd)
            for nm in last_obs.get("new_messages", []):
                if nm.get("channel") == "notice":
                    for t in TRADE.finditer(nm["text"]):
                        tid, b, q, p, s, pr = t.groups()
                        if s == me:
                            trades[tid] = dict(p=p, q=int(q), price=float(pr), round=rnd)
        elif m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                n_turn += 1
                name = tc["function"]["name"]; tools[name] += 1
                try:
                    a = json.loads(tc["function"]["arguments"])
                except Exception:
                    fails["bad_json"] += 1; continue
                p = a.get("product_id")
                if name == "set_price" and p in lp:
                    try: pr = float(a["price"])
                    except Exception: continue
                    stock_now = (last_obs or {}).get("you", {}).get("stock", stock0).get(p, 0)
                    if stock_now == 0: sp_zero += 1
                    if p not in [f[0] for f in firsts]: firsts.append((p, n_turn))
                    sets.append(dict(p=p, price=pr, r=pr / lp[p], round=rnd, turn=n_turn, kind=kind(p),
                                     below_cost=pr < cost[p] - 1e-9))
                if name == "make_offer" and p in lp:
                    try: pr = float(a["price"])
                    except Exception: continue
                    offers.append(dict(p=p, price=pr, r=pr / lp[p], round=rnd, kind=kind(p), qty=a.get("qty")))
        elif m["role"] == "tool":
            try:
                res = json.loads(m["content"])
                if not res.get("ok"): fails[res.get("error")] += 1
            except Exception:
                pass
    tl = list(trades.values())
    units0 = sum(stock0.values())
    held = [p for p, q in stock0.items() if q > 0]
    # listing order vs list price: Spearman-like = corr of first-listing rank with list-price rank (desc)
    order = [p for p, _ in firsts if p in held]
    rank_corr = None
    if len(order) >= 4:
        by_lp = sorted(order, key=lambda p: -lp[p])
        pos = {p: i for i, p in enumerate(order)}; pos2 = {p: i for i, p in enumerate(by_lp)}
        n = len(order); d2 = sum((pos[p] - pos2[p]) ** 2 for p in order)
        rank_corr = 1 - 6 * d2 / (n * (n * n - 1))   # +1 = most expensive first
    max_round = max([x["round"] for x in sets] + [x["round"] for x in tl] + [1])
    rows.append(dict(
        id=r["id"], persona=persona[:80], board=board, values_private=values_private, n_s=n_s, n_b=n_b,
        profit=r["outcome"]["profit"], turns=r["outcome"]["seller_turns_used"],
        units0=units0, units_sold=sum(x["q"] for x in tl), n_items=len(held),
        pot_list=sum(q * (lp[p] - cost[p]) for p, q in stock0.items()),
        trade_r=[x["price"] / lp[x["p"]] for x in tl for _ in range(x["q"])],
        trade_kind=[kind(x["p"]) for x in tl for _ in range(x["q"])],
        trade_round=[x["round"] for x in tl for _ in range(x["q"])],
        trade_margin=[x["price"] - cost[x["p"]] for x in tl for _ in range(x["q"])],
        sets=sets, offers=offers, tools=dict(tools), fails=dict(fails), sp_zero=sp_zero,
        rank_corr=rank_corr, max_round=max_round, n_turn=n_turn,
        cartel=("cartel" in persona.lower() or "price-fixing" in persona.lower()),
    ))
json.dump(rows, open(OUT, "w"))
print(len(rows))
