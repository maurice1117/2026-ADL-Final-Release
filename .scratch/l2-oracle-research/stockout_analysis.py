"""L2 oracle research -- CPU-only stockout / alternative-action analysis (Research Task A).

Reads recorded market events only. Never reads R045b or R045_analysis (hard guard below).
Dev runs (may inform design):  R010, R011, R045a
Diagnostic runs (DESCRIPTIVE ONLY, never used to fit anything): R085a, R085b

    .venv-cpu/Scripts/python.exe .scratch/l2-oracle-research/stockout_analysis.py

Writes .scratch/l2-oracle-research/out/{attempts.csv, agent_markets.csv, summary.json, summary.md}

Timing (adlmarket/engine.py Engine._sub_step): every actor observes the market at the start of the
(sub-)step, all decide in parallel, then actions are applied in a shuffled order and logged in that
order. So a purchase's no_stock outcome depends on other agents' same-step actions, which the buyer
cannot observe. Features marked OBS are available at decision time; EXPOST ones are not.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from adlresearch import diag  # noqa: E402  (read-only use of the evaluation-oracle helpers)

OUT = Path(__file__).resolve().parent / "out"
DEV_RUNS = ["R010", "R011", "R045a"]
DIAG_RUNS = ["R085a", "R085b"]
FORBIDDEN = ("R045b", "R045_analysis")
L1_GROUP = {"R085a": "SA", "R085b": "SB"}       # runs/R085_analysis/summary.md seat table
BOOT = 2000
PURCHASE = ("buy_listed", "accept_offer")


def guard(run: str) -> None:
    if any(f in run for f in FORBIDDEN):
        raise SystemExit(f"refusing to read {run}")


def read_jsonl(p: Path):
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def group_of(run: str, agent: str, owner: str) -> str:
    if run in L1_GROUP:
        if agent.startswith("ta_"):
            return "TA"
        return "L1" if agent.startswith(L1_GROUP[run] + "_") else "B0"
    if agent.startswith("ta_"):
        return "TA"
    if agent.startswith("B0_"):
        return "B0"
    return owner


# ============================================================================== per-market pass ===

def market_rows(run: str, mdir: Path):
    agents = {a["agent"]: a for a in read_jsonl(mdir / "agents.jsonl")}
    buyers = [a for a in agents.values() if a["role"] == "buyer"]
    ov = {r["product_id"]: r for r in buyers[0]["situation"].get("market_overview", [])}
    varies = frozenset(p for p, r in ov.items() if r.get("quality_varies"))
    n_buyers = len(buyers)
    events = [e for e in read_jsonl(mdir / "events.jsonl") if e.get("type") == "turn"]
    # ---- step structure (EXPOST): who tried which listing in the same (tick, free_action) step -------
    step_tries: dict[tuple, list] = defaultdict(list)
    for pos, e in enumerate(events):
        if e["role"] == "buyer" and e.get("tool") == "buy_listed":
            a = e.get("args") or {}
            step_tries[(e["tick"], e.get("free_action", 0))].append(
                (pos, e["agent"], a.get("seller_id"), a.get("product_id")))
    attempts, per_agent = [], defaultdict(list)
    for pos, e in enumerate(events):
        if e["role"] == "buyer":
            per_agent[e["agent"]].append((pos, e))
    am_rows = []
    for agent, evs in per_agent.items():
        grp = group_of(run, agent, str(agents[agent].get("owner")))
        nostock_hist: list[tuple[int, str, str]] = []   # (turn index, seller, product) of own no_stock
        streak = 0
        bought_products: list[tuple[int, str, float]] = []
        turn_i = 0
        rows_this = []
        for k, (pos, e) in enumerate(evs):
            llm = e.get("llm") or {}
            if llm.get("outcome") == "round_budget_used":
                continue
            turn_i += 1
            obs = e["observation"]
            tool, args, res = e.get("tool"), e.get("args") or {}, e.get("result") or {}
            cands = diag.oracle_candidates(obs, varies)
            _bd = {(b.get("seller"), b.get("product_id")): int(b.get("in_stock", 0) or 0)
                   for b in obs.get("board") or []}
            for _c in cands:   # observed stock of each candidate (offers: not stock-limited here -> 99)
                _c["_stock"] = _bd.get((_c.get("seller"), _c["product_id"]), 0) if _c["kind"] == "listing" else 99
            pos_c = sorted((c for c in cands if c["net"] > 0), key=lambda c: -c["net"])
            best = pos_c[0]["net"] if pos_c else 0.0
            row = None
            if tool in PURCHASE:
                off = None
                if tool == "buy_listed":
                    sid, pid, qty = args.get("seller_id"), args.get("product_id"), args.get("qty")
                    lst = next((b for b in obs.get("board") or [] if b.get("seller") == sid
                                and b.get("product_id") == pid), None)
                else:
                    off = next((o for o in obs.get("offers_to_you") or []
                                if o.get("offer_id") == args.get("offer_id")), None)
                    sid, pid, qty = (off or {}).get("seller"), (off or {}).get("product_id"), (off or {}).get("qty")
                    lst = None
                nxt = obs.get("you", {}).get("utility_of_next_unit", {}) or {}
                price = float(lst["price"]) if lst else (float(off["price"]) if tool == "accept_offer" and off else None)
                ev = diag.ev_of(pid, nxt, varies) if isinstance(pid, str) else 0.0
                net = (ev - price) if price is not None and pid in nxt else None
                # rank of the chosen (seller, product) among positive candidates (OBS)
                rank = None
                if net is not None:
                    rank = 1 + sum(1 for c in pos_c if c["net"] > net + 1e-9)
                same_prod_stock = sum(int(b.get("in_stock", 0) or 0) for b in obs.get("board") or []
                                      if b.get("product_id") == pid)
                same_prod_sellers = sum(1 for b in obs.get("board") or []
                                        if b.get("product_id") == pid and int(b.get("in_stock", 0) or 0) > 0)
                o = ov.get(pid, {})
                scarcity = (o.get("units_for_sale", 0) / o["units_buyers_want_at_list_price"]
                            if o.get("units_buyers_want_at_list_price") else None)
                # own history (OBS within the 6-turn window; 'ever' needs private_state memory)
                prior_ns_window = sum(1 for (ti, s, p) in nostock_hist if p == pid and turn_i - ti <= 6)
                prior_ns_window_listing = sum(1 for (ti, s, p) in nostock_hist
                                              if p == pid and s == sid and turn_i - ti <= 6)
                prior_ns_ever = sum(1 for (ti, s, p) in nostock_hist if p == pid)
                # EXPOST competition in the same step
                tries = step_tries.get((e["tick"], e.get("free_action", 0)), [])
                same_listing_others = [t for t in tries if t[1] != agent and t[2] == sid and t[3] == pid]
                before_me = [t for t in same_listing_others if t[0] < pos]
                same_listing_groups = Counter(group_of(run, t[1], "") for t in same_listing_others)
                # alternatives (OBS) excluding the chosen listing
                alts = [c for c in pos_c if not (c.get("seller") == sid and c["product_id"] == pid
                                                 and c["kind"] == "listing")]
                top = [c["net"] for c in pos_c[:3]] + [None] * (3 - len(pos_c[:3]))
                row = {
                    "run": run, "market": mdir.name, "agent": agent, "group": grp,
                    "dev": run in DEV_RUNS, "tick": e["tick"], "round": e["round"],
                    "tick_in_round": (e["tick"] - 1) % 6 + 1, "turn_i": turn_i,
                    "tool": tool, "seller": sid, "product": pid, "qty": qty,
                    "ok": bool(res.get("ok")), "error": res.get("error"),
                    "no_stock": res.get("error") == "no_stock",
                    "in_stock": int(lst.get("in_stock", 0) or 0) if lst else None,
                    "price": price, "ev": round(ev, 4), "net": None if net is None else round(net, 4),
                    "in_utility": pid in nxt, "best_net": round(best, 4), "rank": rank,
                    "n_pos": len(pos_c), "top1": top[0], "top2": top[1], "top3": top[2],
                    "list_price": next((p_["list_price"] for p_ in buyers[0]["situation"]["products"]
                                        if p_["product_id"] == pid), None),
                    "units_for_sale": o.get("units_for_sale"), "scarcity": scarcity,
                    "kind_sellers": o.get("sellers_with_stock"),
                    "board_prod_stock": same_prod_stock, "board_prod_sellers": same_prod_sellers,
                    "prior_ns_window": prior_ns_window, "prior_ns_window_listing": prior_ns_window_listing,
                    "prior_ns_ever": prior_ns_ever, "streak_before": streak,
                    "x_others_same_listing": len(same_listing_others),
                    "x_others_before_me": len(before_me),
                    "x_others_same_listing_L1": same_listing_groups.get("L1", 0),
                    "cash": float(obs.get("you", {}).get("cash", 0.0)),
                    "alts": alts, "pos_c": pos_c,
                }
                if row["no_stock"]:
                    nostock_hist.append((turn_i, sid, pid))
                    streak += 1
                else:
                    streak = 0
                if row["ok"]:
                    bought_products.append((turn_i, pid, net if net is not None else 0.0))
            else:
                streak = streak if tool in (None,) else 0
            rows_this.append((turn_i, e, row, best, len(pos_c), pos_c))
        # ---- follow-up behaviour and eventual acquisition (EXPOST, own trajectory) --------------------
        for j, (ti, e, row, best, npos, pc) in enumerate(rows_this):
            if row is None:
                continue
            if row["no_stock"]:
                nxt_row = rows_this[j + 1] if j + 1 < len(rows_this) else None
                if nxt_row is None:
                    row["next"] = "end"
                else:
                    ne = nxt_row[1]
                    na = ne.get("args") or {}
                    if ne.get("tool") == "buy_listed" and na.get("product_id") == row["product"]:
                        row["next"] = "same_listing" if na.get("seller_id") == row["seller"] else "same_product_other_seller"
                    elif ne.get("tool") in PURCHASE:
                        row["next"] = "other_product"
                    elif ne.get("tool") == "wait":
                        row["next"] = "wait"
                    else:
                        row["next"] = "other:" + str(ne.get("tool"))
                # opportunity-set drift during the lost tick (OBS at t, OBS at t+1; not causal)
                alt_other = [c["net"] for c in row["alts"] if c["product_id"] != row["product"]]
                row["best_alt_t"] = max(alt_other) if alt_other else 0.0
                row["best_next"] = nxt_row[3] if nxt_row is not None else None
                row["drift"] = (row["best_alt_t"] - row["best_next"]) if nxt_row is not None else None
                later = [(t, p, n) for (t, p, n) in bought_products if t > ti and p == row["product"]]
                row["later_got_product"] = bool(later)
                row["later_got_net"] = later[0][2] if later else None
                # did the best alternative (net within $2, in_stock>=2) stay available next turn?
                alt = next((c for c in row["alts"] if row["net"] is not None and c["net"] >= row["net"] - 2.0
                            and c["kind"] == "listing" and c["product_id"] != row["product"]), None)
                row["alt2_exists"] = alt is not None
                if alt is not None and j + 1 < len(rows_this):
                    nobs = rows_this[j + 1][1]["observation"]
                    row["alt2_still_listed_next"] = any(
                        b.get("seller") == alt["seller"] and b.get("product_id") == alt["product_id"]
                        and int(b.get("in_stock", 0) or 0) > 0 for b in nobs.get("board") or [])
                    row["alt2_bought_later"] = any(p == alt["product_id"] for (t, p, n) in bought_products if t > ti)
                else:
                    row["alt2_still_listed_next"] = None
                    row["alt2_bought_later"] = None
            attempts.append(row)
        # ---- agent-market summary -------------------------------------------------------------------
        turns = [r for r in rows_this]
        last_turn = turns[-1] if turns else None
        n_ns = sum(1 for r in turns if r[2] and r[2]["no_stock"])
        n_att = sum(1 for r in turns if r[2])
        n_ok = sum(1 for r in turns if r[2] and r[2]["ok"])
        n_wait = sum(1 for r in turns if r[1].get("tool") == "wait")
        turns_nothing = sum(1 for r in turns if r[4] == 0)       # no positive candidate (OBS)
        final_pos = last_turn[5] if last_turn else []
        # optimistic bound: each no_stock turn instead bought the next-best item still positive at the
        # agent's final observation (assumes it would have been available and bought; ignores cash)
        fin_nets = [c["net"] for c in final_pos]
        ub = sum(sorted(fin_nets, reverse=True)[:n_ns])
        score = None
        am_rows.append({"run": run, "market": mdir.name, "agent": agent, "group": grp, "dev": run in DEV_RUNS,
                        "turns": len(turns), "attempts": n_att, "ok": n_ok, "no_stock": n_ns, "wait": n_wait,
                        "turns_no_positive": turns_nothing,
                        "final_best_net": round(fin_nets[0], 4) if fin_nets else 0.0,
                        "final_n_pos": len(fin_nets), "final_sum_pos": round(sum(fin_nets), 4),
                        "ub_lost_ticks": round(ub, 4), "n_buyers": n_buyers})
    return attempts, am_rows


# =============================================================================== statistics ===

def cluster_rate(rows, key_fn, flag="no_stock", seed=0):
    """Rate of `flag` with an agent-market cluster bootstrap CI."""
    cl = defaultdict(lambda: [0, 0])
    for r in rows:
        k = key_fn(r)
        cl[k][0] += int(bool(r[flag]))
        cl[k][1] += 1
    keys = sorted(cl)
    num = sum(cl[k][0] for k in keys)
    den = sum(cl[k][1] for k in keys)
    rng = random.Random(f"l2:{flag}:{seed}:{len(rows)}")
    st = []
    for _ in range(BOOT):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        d = sum(cl[k][1] for k in pick)
        if d:
            st.append(sum(cl[k][0] for k in pick) / d)
    st.sort()
    ci = [round(st[int(0.025 * (len(st) - 1))], 3), round(st[int(round(0.975 * (len(st) - 1)))], 3)] if st else None
    return {"n": den, "k": num, "rate": round(num / den, 3) if den else None, "ci": ci, "clusters": len(keys)}


AMKEY = lambda r: f"{r['run']}/{r['market']}/{r['agent']}"  # noqa: E731


def strat(rows, fn, order=None):
    groups = defaultdict(list)
    for r in rows:
        groups[fn(r)].append(r)
    ks = order or sorted(groups, key=lambda x: (str(type(x)), x))
    return {str(k): cluster_rate(groups[k], AMKEY) for k in ks if k in groups}


def bucket_stock(s):
    if s is None:
        return "na"
    return "1" if s == 1 else "2" if s == 2 else "3" if s == 3 else "4+"


def bucket_rank(r):
    if r is None:
        return "not_positive"
    return str(r) if r <= 3 else "4+"


# ======================================================================== logistic regression ===

def features(r):
    s = r["in_stock"] or 0
    return [1.0,
            1.0 if s == 1 else 0.0, 1.0 if s == 2 else 0.0,
            1.0 if (r["rank"] == 1) else 0.0,
            (r["scarcity"] or 1.0),
            math.log1p(r["board_prod_stock"] or 0),
            r["tick"] / 30.0,
            1.0 if r["prior_ns_window"] > 0 else 0.0]


FEATS = ["const", "in_stock==1", "in_stock==2", "rank==1", "scarcity", "log1p(board_prod_stock)",
         "tick/30", "prior_ns_window>0"]


def fit_logit(X, y, l2=1.0, iters=400):
    import numpy as np
    X, y = np.asarray(X), np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1])
    for _ in range(iters):            # Newton-Raphson with ridge on non-constant terms
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict(w, X):
    import numpy as np
    return 1 / (1 + np.exp(-np.asarray(X) @ w))


def auc(scores, labels):
    pairs = sorted(zip(scores, labels))
    ranks, i = [0.0] * len(pairs), 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    npos = sum(l for _, l in pairs)
    nneg = len(pairs) - npos
    if not npos or not nneg:
        return None
    return (sum(rk for rk, (_, l) in zip(ranks, pairs) if l) - npos * (npos + 1) / 2) / (npos * nneg)


def brier(p, y):
    return sum((a - b) ** 2 for a, b in zip(p, y)) / len(y)


# ===================================================================================== main ===

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    attempts, ams = [], []
    for run in DEV_RUNS + DIAG_RUNS:
        guard(run)
        for mdir in sorted((REPO / "runs" / run / "markets").iterdir()):
            guard(str(mdir))
            a, m = market_rows(run, mdir)
            attempts += a
            ams += m
    S: dict = {"inputs": {"dev": DEV_RUNS, "diag_descriptive_only": DIAG_RUNS}}
    bl = [r for r in attempts if r["tool"] == "buy_listed"]
    dev = [r for r in bl if r["dev"]]
    dia = [r for r in bl if not r["dev"]]
    S["counts"] = {"buy_listed_dev": len(dev), "buy_listed_diag": len(dia),
                   "accept_offer_all": sum(1 for r in attempts if r["tool"] == "accept_offer"),
                   "errors_dev": Counter(str(r["error"]) for r in dev).most_common(),
                   "errors_diag": Counter(str(r["error"]) for r in dia).most_common()}
    # ---------------- B: stockout failure analysis -------------------------------------------------
    for name, rows in (("dev", dev), ("diag", dia)):
        B = {}
        B["overall_by_group"] = strat(rows, lambda r: r["group"])
        B["by_in_stock"] = strat(rows, lambda r: bucket_stock(r["in_stock"]), ["1", "2", "3", "4+", "na"])
        B["by_rank"] = strat(rows, lambda r: bucket_rank(r["rank"]), ["1", "2", "3", "4+", "not_positive"])
        B["by_round"] = strat(rows, lambda r: r["round"], [1, 2, 3, 4, 5])
        B["by_tick_in_round"] = strat(rows, lambda r: r["tick_in_round"], [1, 2, 3, 4, 5, 6])
        B["by_units_for_sale"] = strat(rows, lambda r: r["units_for_sale"], [6, 10, 15])
        B["by_prior_ns_window"] = strat(rows, lambda r: "yes" if r["prior_ns_window"] else "no", ["no", "yes"])
        B["by_prior_ns_window_listing"] = strat(rows, lambda r: "yes" if r["prior_ns_window_listing"] else "no", ["no", "yes"])
        B["by_streak_before"] = strat(rows, lambda r: min(r["streak_before"], 3), [0, 1, 2, 3])
        B["by_price_over_list"] = strat(rows, lambda r: ("na" if not r["list_price"] or r["price"] is None else
                                                         "<1.0" if r["price"] / r["list_price"] < 1.0 else
                                                         "1.0-1.3" if r["price"] / r["list_price"] < 1.3 else ">=1.3"),
                                        ["<1.0", "1.0-1.3", ">=1.3", "na"])
        B["by_ev_tercile"] = strat(rows, lambda r: ("low" if r["ev"] < 10 else "mid" if r["ev"] < 30 else "high"),
                                   ["low", "mid", "high"])
        B["EXPOST_by_others_same_listing"] = strat(rows, lambda r: min(r["x_others_same_listing"], 3), [0, 1, 2, 3])
        B["EXPOST_by_others_before_vs_stock"] = strat(
            rows, lambda r: ("others_before>=stock" if r["in_stock"] is not None and r["x_others_before_me"] >= r["in_stock"]
                             else "others_before<stock"), ["others_before<stock", "others_before>=stock"])
        B["by_run_market"] = strat(rows, lambda r: f"{r['run']}:{r['market']}")
        B["by_group_x_in_stock"] = strat(rows, lambda r: f"{r['group']}|{bucket_stock(r['in_stock'])}")
        B["by_group_x_rank1"] = strat(rows, lambda r: f"{r['group']}|rank1={r['rank'] == 1}")
        # after no_stock
        ns = [r for r in rows if r["no_stock"]]
        B["after_no_stock_next"] = {g: dict(Counter(r.get("next") for r in ns if r["group"] == g))
                                    for g in sorted({r["group"] for r in ns})}
        B["no_stock_later_got_product"] = {g: cluster_rate([dict(r, flag=r["later_got_product"]) for r in ns if r["group"] == g],
                                                           AMKEY, "flag") for g in sorted({r["group"] for r in ns})}
        # deterministic part: was the failure mechanically guaranteed by earlier same-step buyers?
        S[f"B_{name}"] = B
    # ---------------- C: alternative action analysis ------------------------------------------------
    for name, rows in (("dev", dev), ("diag", dia)):
        ns = [r for r in rows if r["no_stock"] and r["net"] is not None]
        C = {"n_no_stock_scored": len(ns)}
        def frac(pred, sub=ns):
            k = sum(1 for r in sub if pred(r))
            return {"k": k, "n": len(sub), "rate": round(k / len(sub), 3) if sub else None}
        C["chosen_was_rank1"] = frac(lambda r: r["rank"] == 1)
        C["any_other_positive_candidate"] = frac(lambda r: len(r["alts"]) > 0)
        C["any_other_positive_other_product"] = frac(lambda r: any(c["product_id"] != r["product"] for c in r["alts"]))
        for d in (0.5, 2.0, 5.0):
            for s in (2, 3):
                C[f"alt_other_product_net>=chosen-{d}_stock>={s}"] = frac(
                    lambda r, d=d, s=s: any(c["product_id"] != r["product"] and c["kind"] == "listing"
                                            and c["net"] >= r["net"] - d and _stock(r, c) >= s for c in r["alts"]))
        gaps = [r["top1"] - r["top2"] for r in ns if r["top1"] is not None and r["top2"] is not None]
        gaps3 = [r["top1"] - r["top3"] for r in ns if r["top1"] is not None and r["top3"] is not None]
        C["gap_top1_top2"] = _q(gaps)
        C["gap_top1_top3"] = _q(gaps3)
        C["chosen_net"] = _q([r["net"] for r in ns])
        sub = [r for r in ns if r.get("alt2_exists")]
        C["alt2(other product, net>=chosen-2)_exists"] = frac(lambda r: r.get("alt2_exists"))
        C["alt2_still_listed_next_turn | exists"] = frac(lambda r: r.get("alt2_still_listed_next") is True, sub)
        C["alt2_bought_later_by_agent | exists"] = frac(lambda r: r.get("alt2_bought_later") is True, sub)
        C["failed_product_bought_later_by_agent"] = frac(lambda r: r.get("later_got_product"))
        C["drift_best_alt_t_minus_best_next"] = _q([r.get("drift") for r in ns])
        C["drift_mean_$"] = _m([r["drift"] for r in ns if r.get("drift") is not None])
        C["best_alt_t_mean_$"] = _m([r["best_alt_t"] for r in ns])
        # ---- D: overlap / observational comparison in 'contested top' contexts ----------------------
        D = defaultdict(list)
        for r in rows:
            pc = r["pos_c"]
            if r["net"] is None or not pc or pc[0]["kind"] != "listing":
                continue
            top = pc[0]
            if top["_stock"] > 2:
                continue
            alt = [c for c in pc if c["kind"] == "listing" and c["product_id"] != top["product_id"]
                   and c["_stock"] >= 3 and c["net"] >= top["net"] - 5.0]
            if not alt:
                continue
            if r["product"] == top["product_id"]:
                ch = "chose_top_product"
            elif any(r["product"] == c["product_id"] for c in alt):
                ch = "chose_high_stock_alt"
            else:
                ch = "chose_other"
            D[ch].append({**r, "realized": (r["net"] if r["ok"] else 0.0), "succ": r["ok"],
                          "gap": top["net"] - r["net"]})
        C["D_contested_top_overlap"] = {
            ch: {"n": len(v), "success_rate": cluster_rate(v, AMKEY, "succ"),
                 "mean_net_if_success": _m([x["net"] for x in v]),
                 "mean_realized_net_this_tick": _m([x["realized"] for x in v]),
                 "mean_gap_to_top": _m([x["gap"] for x in v]),
                 "groups": dict(Counter(x["group"] for x in v))} for ch, v in D.items()}
        S[f"C_{name}"] = C
    # ---------------- tick binding / optimistic upper bound -----------------------------------------
    for name, rows in (("dev", [a for a in ams if a["dev"]]), ("diag", [a for a in ams if not a["dev"]])):
        T = {}
        for g in sorted({a["group"] for a in rows}):
            rs = [a for a in rows if a["group"] == g]
            T[g] = {"agent_markets": len(rs),
                    "mean_no_stock": _m([a["no_stock"] for a in rs]),
                    "mean_ok": _m([a["ok"] for a in rs]),
                    "mean_wait": _m([a["wait"] for a in rs]),
                    "mean_turns_no_positive": _m([a["turns_no_positive"] for a in rs]),
                    "share_final_best_net>0": _m([1.0 if a["final_best_net"] > 0 else 0.0 for a in rs]),
                    "mean_final_n_pos": _m([a["final_n_pos"] for a in rs]),
                    "mean_final_sum_pos": _m([a["final_sum_pos"] for a in rs]),
                    "mean_UB_lost_ticks_$": _m([a["ub_lost_ticks"] for a in rs])}
        S[f"T_{name}"] = T
    # ---------------- predictive model (fit on dev only; diag = descriptive check) ------------------
    try:
        import numpy as np  # noqa: F401
        mk = lambda r: f"{r['run']}:{r['market']}"  # noqa: E731
        devp = [r for r in dev if r["in_stock"] is not None]
        markets = sorted({mk(r) for r in devp})
        oof_p, oof_y = [], []
        for m in markets:                               # leave-one-market-out
            tr = [r for r in devp if mk(r) != m]
            te = [r for r in devp if mk(r) == m]
            w = fit_logit([features(r) for r in tr], [int(r["no_stock"]) for r in tr])
            oof_p += list(predict(w, [features(r) for r in te]))
            oof_y += [int(r["no_stock"]) for r in te]
        w = fit_logit([features(r) for r in devp], [int(r["no_stock"]) for r in devp])
        base = sum(oof_y) / len(oof_y)
        M = {"features": FEATS, "coef_full_dev": dict(zip(FEATS, [round(float(x), 3) for x in w])),
             "LOMO_dev_auc": round(auc(oof_p, oof_y), 3), "LOMO_dev_brier": round(brier(oof_p, oof_y), 4),
             "dev_base_rate_brier": round(brier([base] * len(oof_y), oof_y), 4), "n_dev": len(devp),
             "markets": markets}
        # single-feature AUCs on dev (rank-based, no fitting)
        M["dev_single_feature_auc"] = {
            "-in_stock": round(auc([-(r["in_stock"]) for r in devp], [int(r["no_stock"]) for r in devp]), 3),
            "rank==1": round(auc([1 if r["rank"] == 1 else 0 for r in devp], [int(r["no_stock"]) for r in devp]), 3),
            "-scarcity": round(auc([-(r["scarcity"] or 1) for r in devp], [int(r["no_stock"]) for r in devp]), 3),
            "prior_ns_window": round(auc([r["prior_ns_window"] for r in devp], [int(r["no_stock"]) for r in devp]), 3),
            "tick": round(auc([r["tick"] for r in devp], [int(r["no_stock"]) for r in devp]), 3),
            "EXPOST_others_same_listing": round(auc([r["x_others_same_listing"] for r in devp], [int(r["no_stock"]) for r in devp]), 3),
        }
        diap = [r for r in dia if r["in_stock"] is not None]
        pd_ = list(predict(w, [features(r) for r in diap]))
        yd = [int(r["no_stock"]) for r in diap]
        M["diag_descriptive_auc_of_dev_model"] = round(auc(pd_, yd), 3)
        M["diag_mean_pred_vs_obs"] = [round(float(sum(pd_) / len(pd_)), 3), round(sum(yd) / len(yd), 3)]
        # calibration by decile (dev OOF)
        order = sorted(range(len(oof_p)), key=lambda i: oof_p[i])
        cal = []
        for q in range(5):
            idx = order[q * len(order) // 5:(q + 1) * len(order) // 5]
            cal.append([round(float(sum(oof_p[i] for i in idx) / len(idx)), 3),
                        round(sum(oof_y[i] for i in idx) / len(idx), 3), len(idx)])
        M["dev_LOMO_calibration_quintiles[pred,obs,n]"] = cal
        S["M_predict"] = M
        # ---------------- oracle variants on dev contexts (direct-method, model-based) --------------
        S["O_variants_dev"] = oracle_variants(dev_contexts(), w)
    except ImportError:
        S["M_predict"] = "numpy unavailable"
    # ---------------- write -----------------------------------------------------------------------
    cols = [k for k in attempts[0] if k not in ("alts", "pos_c")]
    with (OUT / "attempts.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols + ["next", "later_got_product", "later_got_net", "alt2_exists",
                                                   "alt2_still_listed_next", "alt2_bought_later"], extrasaction="ignore")
        wr.writeheader()
        for r in attempts:
            wr.writerow(r)
    with (OUT / "agent_markets.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(ams[0]))
        wr.writeheader()
        wr.writerows(ams)
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(S, indent=1, ensure_ascii=False, default=str))


def _stock(r, c):
    return c.get("_stock", 0)


def _q(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    pick = lambda q: round(xs[min(len(xs) - 1, int(q * (len(xs) - 1)))], 3)  # noqa: E731
    return {"n": len(xs), "p10": pick(0.1), "p25": pick(0.25), "p50": pick(0.5), "p75": pick(0.75),
            "p90": pick(0.9), "share<=1": round(sum(1 for x in xs if x <= 1) / len(xs), 3),
            "share<=2": round(sum(1 for x in xs if x <= 2) / len(xs), 3),
            "share<=5": round(sum(1 for x in xs if x <= 5) / len(xs), 3)}


def _m(xs):
    return round(sum(xs) / len(xs), 3) if xs else None


# ====================================================================== oracle variants (dev) ===

def dev_contexts():
    """Every dev buyer turn: (obs, varies, n_buyers, overview, tick, prior own no_stock in window)."""
    out = []
    for run in DEV_RUNS:
        guard(run)
        for mdir in sorted((REPO / "runs" / run / "markets").iterdir()):
            agents = {a["agent"]: a for a in read_jsonl(mdir / "agents.jsonl")}
            buyer0 = next(a for a in agents.values() if a["role"] == "buyer")
            ov = {r["product_id"]: r for r in buyer0["situation"].get("market_overview", [])}
            varies = frozenset(p for p, r in ov.items() if r.get("quality_varies"))
            hist = defaultdict(list)
            for e in read_jsonl(mdir / "events.jsonl"):
                if e.get("type") != "turn" or e["role"] != "buyer":
                    continue
                if (e.get("llm") or {}).get("outcome") == "round_budget_used":
                    continue
                h = hist[e["agent"]]
                out.append({"run": run, "market": mdir.name, "agent": e["agent"], "tick": e["tick"],
                            "obs": e["observation"], "varies": varies, "ov": ov,
                            "recent_ns": {p for (t, p) in h[-6:] if p}})
                r = e.get("result") or {}
                h.append((e["tick"], (e.get("args") or {}).get("product_id") if r.get("error") == "no_stock" else None))
    return out


def cand_feats(c, ctx, pos_sorted):
    s = int(c.get("_stock", 0))
    o = ctx["ov"].get(c["product_id"], {})
    sc = (o.get("units_for_sale", 0) / o["units_buyers_want_at_list_price"]) if o.get("units_buyers_want_at_list_price") else 1.0
    bps = sum(int(b.get("in_stock", 0) or 0) for b in ctx["obs"].get("board") or [] if b.get("product_id") == c["product_id"])
    rank1 = 1.0 if pos_sorted and c is pos_sorted[0] else 0.0
    return [1.0, 1.0 if s == 1 else 0.0, 1.0 if s == 2 else 0.0, rank1, sc, math.log1p(bps), ctx["tick"] / 30.0,
            1.0 if c["product_id"] in ctx["recent_ns"] else 0.0]


def oracle_variants(ctxs, w):
    """Compare candidate oracles on every dev buyer context with >=1 positive listing candidate.

    Reported per variant: share of contexts where the choice differs from greedy, eval-oracle net given up
    (greedy net - chosen net, i.e. the R regret the variant would be charged), and the MODEL-BASED expected
    net p_hat(success) x net. p_hat comes from the dev-fitted logit; 'rank==1' is re-evaluated for the chosen
    candidate (assumption: competitors keep targeting the greedy top item). This is a direct-method estimate
    with strong assumptions, NOT an identified effect.
    """
    variants = {
        "greedy": lambda pc, p, ctx: pc[0],
        "inv_stock>=2_within$2": lambda pc, p, ctx: next((c for c in pc if c["_stock"] >= 2 and c["net"] >= pc[0]["net"] - 2), pc[0]),
        "inv_stock>=3_within$5": lambda pc, p, ctx: next((c for c in pc if c["_stock"] >= 3 and c["net"] >= pc[0]["net"] - 5), pc[0]),
        "expected_net(p_hat*net)": lambda pc, p, ctx: max(pc, key=lambda c: p[id(c)] * c["net"]),
        "history_penalty(skip recent no_stock product)": lambda pc, p, ctx: next((c for c in pc if c["product_id"] not in ctx["recent_ns"]), pc[0]),
        "top3_prefer_max_stock": lambda pc, p, ctx: max(pc[:3], key=lambda c: (c["_stock"], c["net"])),
    }
    res = {k: {"n": 0, "differs": 0, "net_given_up": 0.0, "exp_net": 0.0, "p_hat": 0.0} for k in variants}
    for ctx in ctxs:
        cands = diag.oracle_candidates(ctx["obs"], ctx["varies"])
        board = {(b.get("seller"), b.get("product_id")): int(b.get("in_stock", 0) or 0) for b in ctx["obs"].get("board") or []}
        pc = []
        for c in cands:
            if c["kind"] != "listing" or c["net"] <= 0:
                continue
            c = dict(c)
            c["_stock"] = board.get((c["seller"], c["product_id"]), 0)
            pc.append(c)
        if not pc:
            continue
        pc.sort(key=lambda c: (-c["net"], -c["_stock"], c["price"], c["seller"]))
        p = {id(c): float(predict(w, [cand_feats(c, ctx, pc)])[0]) for c in pc}
        p = {k: 1 - v for k, v in p.items()}          # success = 1 - P(no_stock)
        g = pc[0]
        for k, fn in variants.items():
            ch = fn(pc, p, ctx)
            r = res[k]
            r["n"] += 1
            r["differs"] += int(ch is not g)
            r["net_given_up"] += g["net"] - ch["net"]
            r["exp_net"] += p[id(ch)] * ch["net"]
            r["p_hat"] += p[id(ch)]
    for k, r in res.items():
        n = r["n"]
        res[k] = {"n_contexts": n, "share_differs_from_greedy": round(r["differs"] / n, 3),
                  "mean_net_given_up_$": round(r["net_given_up"] / n, 3),
                  "MODEL_mean_p_success": round(r["p_hat"] / n, 3),
                  "MODEL_mean_expected_net_$": round(r["exp_net"] / n, 3)}
    return res


if __name__ == "__main__":
    main()
