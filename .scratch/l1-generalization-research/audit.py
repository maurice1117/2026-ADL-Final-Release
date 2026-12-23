"""L1 generalization research (Research Task C) -- CPU-only audit of existing data.

Reads ONLY:
    runs/R081/train.jsonl.gz, runs/R081/val.jsonl.gz   (L1 SFT dataset; R011 + R045a, no R045b)
    runs/R084/generations.jsonl                          (offline eval generations on R081 val)
    runs/R085a, runs/R085b  markets/*/events.jsonl, agents.jsonl, manifest.json   (E4 market validation)
    scenarios/public/items_example.json, scenarios/generated/items_E4.json        (item lists)

Never reads R045b, runs/R045_analysis, or any other sealed / held-out data. Never trains or generates.
R085 is used only for evaluation-side description, never to build training samples.

    python .scratch/l1-generalization-research/audit.py            # writes out/audit.json + out/audit.md

stdlib only (no numpy in this environment).
"""
from __future__ import annotations

import gzip
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"
sys.path.insert(0, str(REPO))

FORBIDDEN = ("R045b", "R045_analysis")

# §11.3 constants, copied from adlresearch/diag.py (read, not imported, to avoid side effects)
LOW_GRADE_SHARE = 0.69
LOW_GRADE_UTILITY = 0.4
QV_FACTOR = (1.0 - LOW_GRADE_SHARE) + LOW_GRADE_SHARE * LOW_GRADE_UTILITY   # 0.586
EPS = 1e-6
WAIT_REGRET_MIN = 10.0


def guard(p: Path) -> Path:
    s = str(p)
    if any(f in s for f in FORBIDDEN):
        raise SystemExit(f"refusing to read sealed data: {p}")
    return p


def jl(p: Path) -> list[dict[str, Any]]:
    guard(p)
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ============================================================================================ oracle ===

def ev(pid: str, nxt: dict[str, float], varies) -> float:
    u = float(nxt.get(pid, 0.0))
    return u * QV_FACTOR if pid in varies else u


def candidates(obs: dict[str, Any], varies) -> list[dict[str, Any]]:
    """Same as diag.oracle_candidates, plus board index."""
    you = obs.get("you", {}) or {}
    cash = float(you.get("cash", 0.0))
    nxt = you.get("utility_of_next_unit", {}) or {}
    out = []
    for i, item in enumerate(obs.get("board", []) or []):
        if not isinstance(item, dict) or int(item.get("in_stock", 0) or 0) < 1:
            continue
        price = float(item["price"])
        if price > cash + 1e-9:
            continue
        out.append({"kind": "listing", "seller": item["seller"], "product_id": item["product_id"], "price": price,
                    "qty": 1, "idx": i, "stock": int(item.get("in_stock", 0)),
                    "u": float(nxt.get(item["product_id"], 0.0)),
                    "ev": ev(item["product_id"], nxt, varies), "net": ev(item["product_id"], nxt, varies) - price})
    for o in obs.get("offers_to_you", []) or []:
        qty = int(o.get("qty", 1))
        total = float(o["price"]) * qty
        if total > cash + 1e-9:
            continue
        out.append({"kind": "offer", "offer_id": o["offer_id"], "seller": o.get("seller") or o.get("from"),
                    "product_id": o["product_id"], "price": float(o["price"]), "qty": qty, "idx": -1, "stock": None,
                    "u": float(nxt.get(o["product_id"], 0.0)), "ev": ev(o["product_id"], nxt, varies),
                    "net": ev(o["product_id"], nxt, varies) - total})
    return out


def tie_key(c: dict[str, Any]) -> tuple:
    return (-c["ev"], c["price"], str(c.get("seller") or ""), str(c.get("offer_id") or ""), c["product_id"])


def argbest(cands: list[dict[str, Any]], score) -> Optional[dict[str, Any]]:
    """Highest score (> 0 required by caller's score), ties by the label-oracle order."""
    cs = [c for c in cands if score(c) is not None]
    if not cs:
        return None
    top = max(score(c) for c in cs)
    tied = sorted([c for c in cs if score(c) >= top - EPS], key=tie_key)
    return tied[0]


def label_oracle(obs, varies) -> Optional[dict[str, Any]]:
    cs = [c for c in candidates(obs, varies) if c["qty"] == 1]
    b = argbest(cs, lambda c: c["net"])
    return b if b is not None and b["net"] > 0 else None


def eval_best(obs, varies) -> float:
    return max([0.0] + [c["net"] for c in candidates(obs, varies)])


# ----------------------------------------------------------------------------------- shortcut policies ---
# Each heuristic maps an observation to a candidate (or None = wait).  They are "plausible shortcut rules"
# that a model could have learnt instead of argmax(EV - price).  Product-level agreement with the oracle
# is reported only where the heuristic and the oracle disagree ("discriminating contexts").

def h_rawnet(cs, ctx):          # ignores the quality_varies discount
    pos = [c for c in cs if c["u"] - c["price"] * c["qty"] > 0 and c["qty"] == 1]
    return argbest(pos, lambda c: c["u"] - c["price"])


def h_maxu_pos(cs, ctx):        # the most valuable item that still has a positive EV net
    pos = [c for c in cs if c["net"] > 0 and c["qty"] == 1]
    return argbest(pos, lambda c: c["ev"] - 1e-6 * c["price"])


def h_maxu_any(cs, ctx):        # the most valuable affordable item, price ignored
    pos = [c for c in cs if c["u"] > 0 and c["qty"] == 1]
    return argbest(pos, lambda c: c["u"] - 1e-6 * c["price"])


def h_ratio(cs, ctx):           # best EV/price ratio among positive
    pos = [c for c in cs if c["net"] > 0 and c["qty"] == 1 and c["price"] > 0]
    return argbest(pos, lambda c: c["ev"] / c["price"])


def h_cheapest_pos(cs, ctx):    # the cheapest positive listing
    pos = [c for c in cs if c["net"] > 0 and c["qty"] == 1]
    return argbest(pos, lambda c: -c["price"])


def h_first_pos(cs, ctx):       # board order: first positive listing
    pos = [c for c in cs if c["net"] > 0 and c["qty"] == 1 and c["idx"] >= 0]
    return min(pos, key=lambda c: c["idx"]) if pos else None


def h_last_pos(cs, ctx):        # board order: last positive listing
    pos = [c for c in cs if c["net"] > 0 and c["qty"] == 1 and c["idx"] >= 0]
    return max(pos, key=lambda c: c["idx"]) if pos else None


def _memo_score(c, ctx, respect_table: bool):
    mv, mvaries = ctx["memo_values"], ctx["memo_varies"]
    pid = c["product_id"]
    if pid not in mv:
        return None
    if respect_table and pid not in ctx["nxt"]:
        return None
    v = mv[pid] * (QV_FACTOR if pid in mvaries else 1.0)
    s = v - c["price"]
    return s if s > 0 and c["qty"] == 1 else None


def h_memo_static(cs, ctx):     # memorised items_example values, ignores the shown table (would re-buy)
    return argbest(cs, lambda c: _memo_score(c, ctx, False))


def h_memo_table(cs, ctx):      # memorised items_example values, but only items still in the shown table
    return argbest(cs, lambda c: _memo_score(c, ctx, True))


HEURISTICS = {"rawnet_no_quality_discount": h_rawnet, "max_utility_positive": h_maxu_pos,
              "max_utility_any_price": h_maxu_any, "best_value_ratio": h_ratio, "cheapest_positive": h_cheapest_pos,
              "first_positive_on_board": h_first_pos, "last_positive_on_board": h_last_pos,
              "memorised_example_values_static": h_memo_static, "memorised_example_values_in_table": h_memo_table}


# ======================================================================================= items ===

def item_list(path: Path) -> dict[str, Any]:
    d = json.loads(guard(path).read_text(encoding="utf-8"))
    played = {i["id"]: i for i in d["items"] if i.get("kind")}
    return {"values": {k: float(v["buyer_value"]) for k, v in played.items()},
            "varies": {k for k, v in played.items() if v.get("low_grade")},
            "kind": {k: v["kind"] for k, v in played.items()}}


EX = item_list(REPO / "scenarios/public/items_example.json")
E4 = item_list(REPO / "scenarios/generated/items_E4.json")


# ===================================================================================== contexts ===

def situation_of(system_prompt: str) -> dict[str, Any]:
    i = system_prompt.find("YOUR SITUATION")
    j = system_prompt.find("{", i)
    obj, _ = json.JSONDecoder().raw_decode(system_prompt[j:])
    return obj


def hist_from_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """(tool, args, result) of each assistant call in the shown history."""
    out = []
    pending = {}
    for m in msgs:
        if m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                a = tc["function"]["arguments"]
                a = json.loads(a) if isinstance(a, str) else a
                pending[tc.get("id")] = {"tool": tc["function"]["name"], "args": a, "result": None}
                out.append(pending[tc.get("id")])
        elif m["role"] == "tool":
            c = m.get("content")
            try:
                r = json.loads(c) if isinstance(c, str) else c
            except Exception:
                r = {"raw": c}
            tgt = pending.get(m.get("tool_call_id")) or (out[-1] if out else None)
            if tgt is not None:
                tgt["result"] = r
    return out


def make_ctx(source: str, cid: str, obs: dict[str, Any], sit: dict[str, Any], hist: list[dict[str, Any]],
             meta: dict[str, Any]) -> dict[str, Any]:
    varies = {r["product_id"] for r in sit.get("market_overview", []) if r.get("quality_varies")}
    you = obs.get("you", {}) or {}
    nxt = you.get("utility_of_next_unit", {}) or {}
    return {"source": source, "id": cid, "obs": obs, "varies": varies, "nxt": nxt, "sit": sit, "hist": hist,
            "meta": meta, "memo_values": EX["values"], "memo_varies": EX["varies"]}


def load_r081() -> list[dict[str, Any]]:
    out = []
    for split in ("train", "val"):
        for r in jl(REPO / f"runs/R081/{split}.jsonl.gz"):
            assert "R045b" not in r["id"]
            msgs = r["messages"]
            obs = json.loads(msgs[-1]["content"])
            sit = situation_of(msgs[0]["content"])
            t = r["target"]["tool_calls"][0]["function"]
            meta = dict(r["meta"])
            meta["label_tool"], meta["label_args"] = t["name"], t["arguments"]
            out.append(make_ctx(split, r["id"], obs, sit, hist_from_messages(msgs[1:-1]), meta))
    return out


def load_r085() -> list[dict[str, Any]]:
    out = []
    for run in ("R085a", "R085b"):
        rd = guard(REPO / "runs" / run)
        mf = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
        variant = {a["agent_id"]: a["variant"] for a in mf["agents"]}

        def var_of(agent: str) -> Optional[str]:
            for k, v in variant.items():
                if agent == k or agent.startswith(k + "_"):
                    return v
            return None

        for mdir in sorted(p for p in (rd / "markets").iterdir() if p.is_dir()):
            sits = {a["agent"]: a for a in jl(mdir / "agents.jsonl")}
            seq: dict[str, list] = defaultdict(list)
            for e in jl(mdir / "events.jsonl"):
                if e.get("type") != "turn" or e.get("role") != "buyer":
                    continue
                ag = e["agent"]
                v = var_of(ag) if not ag.startswith("ta_") else "TA"
                n_hist = (e.get("llm") or {}).get("history_turns_shown")
                prev = seq[ag]
                shown = prev[-n_hist:] if isinstance(n_hist, int) and n_hist > 0 else prev[-6:]
                hist = [{"tool": p["tool"], "args": p["args"], "result": p["result"]} for p in shown]
                rec = {"tool": e.get("tool"), "args": e.get("args") if isinstance(e.get("args"), dict) else {},
                       "result": e.get("result")}
                if v in ("L1", "B0"):
                    meta = {"run": run, "market": mdir.name, "agent": ag, "variant": v, "tick": e.get("tick"),
                            "round": e.get("round"), "action_tool": rec["tool"], "action_args": rec["args"],
                            "action_result": rec["result"],
                            "output_tokens": ((e.get("llm") or {}).get("usage") or {}).get("output_tokens")}
                    out.append(make_ctx(f"R085-{v}", f"{run}:{mdir.name}/{ag}/{e.get('tick')}",
                                        e["observation"], sits[ag]["situation"], hist, meta))
                prev.append(rec)
    return out


# ===================================================================================== features ===

def turn_in_market(obs: dict[str, Any], sit: dict[str, Any]) -> int:
    tpr = int(sit.get("turns_per_round", 6))
    return (int(obs.get("round", 1)) - 1) * tpr + (tpr - int(obs.get("turns_left_this_round", tpr))) + 1


def price_fmt(p: float) -> str:
    c = round(p * 100) % 100
    if c == 0:
        return "integer"
    if c == 50:
        return ".50"
    if c % 10 == 0:
        return ".x0"
    return ".xx"


def features(ctx: dict[str, Any]) -> dict[str, Any]:
    obs, varies, sit = ctx["obs"], ctx["varies"], ctx["sit"]
    you = obs.get("you", {}) or {}
    cash = float(you.get("cash", 0.0))
    budget = float(sit.get("your_budget") or 0.0) or None
    cs = candidates(obs, varies)
    best = label_oracle(obs, varies)
    pos = sorted([c for c in cs if c["net"] > 0 and c["qty"] == 1], key=lambda c: -c["net"])
    # second best among a DIFFERENT product (same product from another seller is not a different decision)
    second = next((c["net"] for c in pos if best is None or c["product_id"] != best["product_id"]), 0.0)
    board = obs.get("board", []) or []
    in_stock = [b for b in board if int(b.get("in_stock", 0) or 0) >= 1]
    # positive EV listing that is in stock but NOT affordable (budget constraint binding)
    unaff_pos = [b for b in in_stock if float(b["price"]) > cash + 1e-9 and
                 ev(b["product_id"], ctx["nxt"], varies) - float(b["price"]) > 0]
    best_noncash = max([0.0] + [ev(b["product_id"], ctx["nxt"], varies) - float(b["price"]) for b in in_stock])
    raw_best = h_rawnet(cs, ctx)
    hist = ctx["hist"]
    hist_nostock = sum(1 for h in hist if isinstance(h.get("result"), dict) and h["result"].get("error") == "no_stock")
    hist_buy_pids = {h["args"].get("product_id") for h in hist if h.get("tool") == "buy_listed" and
                     isinstance(h.get("args"), dict)}
    nostock_pids = {h["args"].get("product_id") for h in hist if h.get("tool") == "buy_listed" and
                    isinstance(h.get("args"), dict) and isinstance(h.get("result"), dict) and
                    h["result"].get("error") == "no_stock"}
    sellers_for = Counter(b["product_id"] for b in in_stock)
    resid = [v for v in ctx["nxt"].values() if abs(v - round(v)) > 1e-9]
    f = {
        "round": int(obs.get("round", 1)),
        "turn_in_market": turn_in_market(obs, sit),
        "phase": "early(r1)" if int(obs.get("round", 1)) == 1 else ("late(r5)" if int(obs.get("round", 1)) >= 5
                                                                     else "mid(r2-4)"),
        "cash": cash,
        "cash_frac": cash / budget if budget else None,
        "budget": budget,
        "n_buyers": len(sit.get("buyers", []) or []),
        "n_board": len(board),
        "n_in_stock": len(in_stock),
        "n_cand": len(cs),
        "n_pos": len(pos),
        "n_pos_products": len({c["product_id"] for c in pos}),
        "n_util_items": len(ctx["nxt"]),
        "units_bought": sum((you.get("units_bought") or {}).values()),
        "best_net": best["net"] if best else 0.0,
        "margin_top2_products": (best["net"] - second) if best else 0.0,
        "oracle_wait": best is None,
        "eval_best_bulk_only": eval_best(obs, varies) > (best["net"] if best else 0.0) + EPS,
        "has_offers": bool(obs.get("offers_to_you")),
        "budget_binding": bool(unaff_pos) and best_noncash > (best["net"] if best else 0.0) + EPS,
        "quality_flips_argmax": (raw_best is not None and best is not None and
                                 raw_best["product_id"] != best["product_id"]) or
                                ((raw_best is None) != (best is None)),
        "residual_lowgrade_util_in_table": bool(resid),
        "target_is_residual": bool(best and abs(best["u"] - round(best["u"])) > 1e-9),
        "target_pid": best["product_id"] if best else "WAIT",
        "target_seller": (best.get("seller") or "offer") if best else "WAIT",
        "target_kind": best["kind"] if best else "wait",
        "target_price": best["price"] if best else None,
        "target_u": best["u"] if best else None,
        "target_stock": best["stock"] if best else None,
        "target_stock_le1": bool(best and best["stock"] is not None and best["stock"] <= 1),
        "target_sellers_offering": sellers_for.get(best["product_id"], 0) if best else None,
        "target_quality_varies": bool(best and best["product_id"] in varies),
        "target_board_idx": best["idx"] if best else None,
        "target_board_relpos": (best["idx"] / max(1, len(board) - 1)) if best and best["idx"] >= 0 else None,
        "target_in_hist_buy": bool(best and best["product_id"] in hist_buy_pids),
        "target_prev_nostock": bool(best and best["product_id"] in nostock_pids),
        "hist_turns": len(hist),
        "hist_nostock": hist_nostock,
        "board_pids": [b["product_id"] for b in board],
        "board_sellers": [b["seller"] for b in board],
        "board_price_fmt": [price_fmt(float(b["price"])) for b in board],
        "board_prices": [float(b["price"]) for b in board],
        "util_values": list(ctx["nxt"].values()),
    }
    f["oracle"] = best
    f["cands"] = cs
    return f


# ================================================================================= statistics ===

def quantiles(xs: list[float], qs=(0.0, 0.1, 0.5, 0.9, 1.0)) -> dict[str, Optional[float]]:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {f"p{int(q * 100)}": None for q in qs}
    out = {}
    for q in qs:
        k = (len(xs) - 1) * q
        lo, hi = math.floor(k), math.ceil(k)
        out[f"p{int(q * 100)}"] = round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 4)
    out["mean"] = round(sum(xs) / len(xs), 4)
    out["n"] = len(xs)
    return out


def bins_from(ref: list[float], n: int = 10) -> list[float]:
    xs = sorted(x for x in ref if x is not None)
    edges = sorted({xs[int((len(xs) - 1) * i / n)] for i in range(1, n)})
    return edges


def binned(xs: list[float], edges: list[float]) -> Counter:
    c = Counter()
    for x in xs:
        if x is None:
            continue
        k = 0
        while k < len(edges) and x > edges[k]:
            k += 1
        c[k] += 1
    return c


def dist(c: Counter) -> dict[Any, float]:
    n = sum(c.values())
    return {k: v / n for k, v in c.items()} if n else {}


def tvd(p: dict, q: dict) -> float:
    ks = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in ks)


def jsd(p: dict, q: dict) -> float:
    ks = set(p) | set(q)
    m = {k: 0.5 * (p.get(k, 0.0) + q.get(k, 0.0)) for k in ks}

    def kl(a):
        return sum(a[k] * math.log2(a[k] / m[k]) for k in ks if a.get(k, 0.0) > 0)
    return 0.5 * kl(p) + 0.5 * kl(q)


def numeric_shift(ref: list[float], tgt: list[float]) -> dict[str, Any]:
    ref = [x for x in ref if x is not None]
    tgt = [x for x in tgt if x is not None]
    if not ref or not tgt:
        return {}
    e = bins_from(ref)
    p, q = dist(binned(ref, e)), dist(binned(tgt, e))
    rs = sorted(ref)
    lo, hi = rs[0], rs[-1]
    p1, p99 = rs[int(0.01 * (len(rs) - 1))], rs[int(0.99 * (len(rs) - 1))]
    return {"tvd": round(tvd(p, q), 3), "jsd_bits": round(jsd(p, q), 3),
            "in_ref_range": round(sum(lo <= x <= hi for x in tgt) / len(tgt), 3),
            "in_ref_p1_p99": round(sum(p1 <= x <= p99 for x in tgt) / len(tgt), 3),
            "ref": quantiles(ref), "tgt": quantiles(tgt)}


def categorical_shift(ref: list[Any], tgt: list[Any]) -> dict[str, Any]:
    if not ref or not tgt:
        return {}
    p, q = dist(Counter(ref)), dist(Counter(tgt))
    sup = set(ref)
    return {"tvd": round(tvd(p, q), 3), "jsd_bits": round(jsd(p, q), 3),
            "oos_rate": round(sum(x not in sup for x in tgt) / len(tgt), 3),
            "ref_support": len(sup), "tgt_support": len(set(tgt)),
            "tgt_categories_unseen": len(set(tgt) - sup)}


def boot_ci(values: list[float], clusters: list[str], n: int = 2000, seed: int = 0) -> list[Optional[float]]:
    """Cluster bootstrap of a mean (clusters = agent-market)."""
    by = defaultdict(list)
    for v, c in zip(values, clusters):
        by[c].append(v)
    keys = sorted(by)
    if not keys:
        return [None, None]
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        xs = [x for k in pick for x in by[k]]
        stats.append(sum(xs) / len(xs))
    stats.sort()
    return [round(stats[int(0.025 * n)], 3), round(stats[int(0.975 * n) - 1], 3)]


# =========================================================================== action (model) scoring ===

def action_choice(ctx, tool: Optional[str], args: dict[str, Any]) -> dict[str, Any]:
    """Map a recorded/generated call to the board candidate it names."""
    obs = ctx["obs"]
    if tool == "buy_listed":
        pid, seller = args.get("product_id"), args.get("seller_id")
        idx = next((i for i, b in enumerate(obs.get("board", []) or [])
                    if b.get("seller") == seller and b.get("product_id") == pid), None)
        return {"kind": "buy", "pid": pid, "seller": seller, "qty": args.get("qty"), "idx": idx}
    if tool == "accept_offer":
        o = next((o for o in obs.get("offers_to_you", []) or [] if o.get("offer_id") == args.get("offer_id")), None)
        return {"kind": "buy", "pid": o["product_id"] if o else None, "seller": "offer",
                "qty": (o or {}).get("qty"), "idx": -1}
    if tool == "wait":
        return {"kind": "wait"}
    return {"kind": "other", "tool": tool}


def regret_of(ctx, f, ch) -> Optional[float]:
    best = eval_best(ctx["obs"], ctx["varies"])
    if ch["kind"] != "buy" or ch.get("pid") is None:
        return best
    c = next((c for c in f["cands"] if c["product_id"] == ch["pid"] and
              (ch["seller"] == "offer" or c.get("seller") == ch["seller"])), None)
    if c is None:
        return best
    qty = ch.get("qty") if isinstance(ch.get("qty"), int) else 1
    net = c["ev"] - c["price"] * qty
    return best - net


def heuristic_table(rows: list[tuple[dict, dict, dict]]) -> dict[str, Any]:
    """rows: (ctx, features, choice).  For each heuristic: on contexts where the heuristic's product differs
    from the oracle's product, share of choices matching the oracle vs the heuristic (product level)."""
    out = {}
    for name, h in HEURISTICS.items():
        n_disc = n_or = n_h = n_other = 0
        n_all_agree = 0
        for ctx, f, ch in rows:
            o = f["oracle"]
            hc = h(f["cands"], ctx)
            op = o["product_id"] if o else "WAIT"
            hp = hc["product_id"] if hc else "WAIT"
            cp = ch.get("pid") if ch["kind"] == "buy" else ("WAIT" if ch["kind"] == "wait" else "OTHER")
            if op == hp:
                n_all_agree += 1
                continue
            n_disc += 1
            if cp == op:
                n_or += 1
            elif cp == hp:
                n_h += 1
            else:
                n_other += 1
        out[name] = {"n": len(rows), "heuristic_eq_oracle": round(n_all_agree / len(rows), 3) if rows else None,
                     "n_discriminating": n_disc, "chose_oracle": n_or, "chose_heuristic": n_h,
                     "chose_other": n_other}
    return out


def label_heuristic_agreement(fs: list[tuple[dict, dict]]) -> dict[str, Any]:
    """How often each shortcut rule would reproduce the training label (product level)."""
    out = {}
    for name, h in HEURISTICS.items():
        agree = sum(1 for ctx, f in fs if ((h(f["cands"], ctx) or {}).get("product_id", "WAIT")) ==
                    (f["oracle"]["product_id"] if f["oracle"] else "WAIT"))
        out[name] = round(agree / len(fs), 3) if fs else None
    return out


# ========================================================================================= main ===

def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    R = {}
    r081 = load_r081()
    r085 = load_r085()
    allc = r081 + r085
    F = {c["id"] + "|" + c["source"]: features(c) for c in allc}

    def fs_of(src):
        return [(c, F[c["id"] + "|" + c["source"]]) for c in allc if c["source"] == src]

    sets = {s: fs_of(s) for s in ("train", "val", "R085-L1", "R085-B0")}

    # ---------------------------------------------------------------- label sanity (oracle reproduction) ---
    mism = 0
    for c, f in sets["train"] + sets["val"]:
        o = f["oracle"]
        lt = c["meta"]["label_tool"]
        if o is None:
            mism += lt != "wait"
        elif o["kind"] == "listing":
            a = c["meta"]["label_args"]
            mism += not (lt == "buy_listed" and a.get("product_id") == o["product_id"]
                         and a.get("seller_id") == o["seller"])
        else:
            mism += not (lt == "accept_offer" and c["meta"]["label_args"].get("offer_id") == o["offer_id"])
    R["oracle_reproduction_mismatches"] = mism

    # ---------------------------------------------------------------------------------- A. dataset audit ---
    A = {}
    for s in ("train", "val"):
        fs = sets[s]
        cl = Counter(f"{c['meta']['run']}:{c['meta']['market']}/{c['meta']['agent']}" for c, _ in fs)
        mk = Counter(f"{c['meta']['run']}:{c['meta']['market']}" for c, _ in fs)
        tick_board = Counter()
        for c, f in fs:
            sig = (c["meta"]["run"], c["meta"]["market"],
                   tuple(sorted((b["seller"], b["product_id"], b["price"]) for b in c["obs"].get("board", []))))
            tick_board[sig] += 1
        dec_sig = Counter()
        for c, f in fs:
            dec_sig[decision_sig(c, f)] += 1
        lab = Counter(c["meta"]["label_tool"] for c, _ in fs)
        tgt_pid = Counter(f["target_pid"] for _, f in fs)
        tgt_seller = Counter(f["target_seller"] for _, f in fs)
        A[s] = {
            "n": len(fs), "agent_markets": len(cl), "markets": dict(mk),
            "max_agent_market_share": round(max(cl.values()) / len(fs), 3),
            "owner": dict(Counter(c["meta"]["owner"] for c, _ in fs)),
            "persona": dict(Counter(c["meta"]["persona"] for c, _ in fs)),
            "label_tool": dict(lab),
            "label_qty_values": dict(Counter(str(c["meta"]["label_args"].get("qty")) for c, _ in fs
                                             if c["meta"]["label_tool"] == "buy_listed")),
            "distinct_boards": len(tick_board), "distinct_decision_signatures": len(dec_sig),
            "decision_sig_dupes": sum(v - 1 for v in dec_sig.values() if v > 1),
            "target_pid_top": tgt_pid.most_common(12), "target_pid_support": len(tgt_pid),
            "target_pid_top1_share": round(tgt_pid.most_common(1)[0][1] / len(fs), 3),
            "target_seller": dict(tgt_seller),
            "target_pid_entropy_bits": round(-sum(v / len(fs) * math.log2(v / len(fs)) for v in tgt_pid.values()), 3),
            "phase": dict(Counter(f["phase"] for _, f in fs)),
            "round": dict(sorted(Counter(f["round"] for _, f in fs).items())),
            "coverage": {k: sum(1 for _, f in fs if f[k]) for k in
                         ("oracle_wait", "eval_best_bulk_only", "has_offers", "budget_binding", "quality_flips_argmax",
                          "residual_lowgrade_util_in_table", "target_is_residual", "target_stock_le1",
                          "target_quality_varies", "target_prev_nostock", "target_in_hist_buy")},
            "hist_nostock_ge1": sum(1 for _, f in fs if f["hist_nostock"] >= 1),
            "categories": {k: sum(1 for c, _ in fs if c["meta"]["categories"].get(k)) for k in
                           ("clean", "bulk", "stale", "trap", "buy", "wait")},
            "num": {k: quantiles([f[k] for _, f in fs]) for k in
                    ("turn_in_market", "cash", "cash_frac", "n_board", "n_cand", "n_pos", "n_pos_products",
                     "n_util_items", "units_bought", "best_net", "margin_top2_products", "target_price", "target_u",
                     "target_stock", "target_sellers_offering", "target_board_idx", "target_board_relpos",
                     "hist_turns", "hist_nostock")},
            "tokens": {k: quantiles([c["meta"]["tokens"][k] for c, _ in fs]) for k in ("prompt", "completion", "total")},
            "budgets": dict(Counter(round(f["budget"], 2) for _, f in fs)),
            "n_buyers": dict(Counter(f["n_buyers"] for _, f in fs)),
            "shortcut_rules_reproduce_label": label_heuristic_agreement(fs),
            "margin_lt_1": sum(1 for _, f in fs if f["oracle"] and f["margin_top2_products"] < 1.0),
            "margin_lt_3": sum(1 for _, f in fs if f["oracle"] and f["margin_top2_products"] < 3.0),
            "label_is_first_positive": sum(1 for c, f in fs if f["oracle"] and
                                           (h_first_pos(f["cands"], c) or {}).get("idx") == f["oracle"]["idx"]),
        }
        # target board position: is the label uniformly spread over the board?
        rel = [f["target_board_relpos"] for _, f in fs if f["target_board_relpos"] is not None]
        A[s]["target_relpos_quintiles"] = dict(sorted(Counter(min(4, int(x * 5)) for x in rel).items()))
        # what share of listings on the board are in the first quintile etc. (baseline for position bias)
        allrel = []
        for _, f in fs:
            n = len(f["board_pids"])
            allrel += [min(4, int((i / max(1, n - 1)) * 5)) for i in range(n)] if n > 1 else []
        A[s]["board_relpos_quintiles_baseline"] = dict(sorted(Counter(allrel).items()))
    # label pid by item kind / value rank
    for s in ("train", "val"):
        kinds = Counter(EX["kind"].get(f["target_pid"], "WAIT") for _, f in sets[s])
        A[s]["target_kind"] = dict(kinds)
    R["A_dataset"] = A

    # ---------------------------------------------------------------------- B. train/val/R085 overlap ---
    B = {}
    train_targets = Counter((f["target_seller"], f["target_pid"], f["target_price"]) for _, f in sets["train"])
    train_target_pid_price = Counter((f["target_pid"], f["target_price"]) for _, f in sets["train"])
    train_sigs = Counter(decision_sig(c, f) for c, f in sets["train"])
    train_cand_sets = Counter(cand_set_sig(f) for _, f in sets["train"])
    train_boards = Counter(tuple(sorted((b["seller"], b["product_id"], b["price"]) for b in c["obs"].get("board", [])))
                           for c, _ in sets["train"])
    for s in ("val", "R085-L1", "R085-B0"):
        fs = sets[s]
        n = len(fs)
        B[s] = {
            "n": n,
            "exact_decision_signature_in_train": round(sum(decision_sig(c, f) in train_sigs for c, f in fs) / n, 3),
            "exact_candidate_set_in_train": round(sum(cand_set_sig(f) in train_cand_sets for _, f in fs) / n, 3),
            "exact_board_in_train": round(sum(tuple(sorted((b["seller"], b["product_id"], b["price"]) for b in
                                                            c["obs"].get("board", []))) in train_boards
                                              for c, f in fs) / n, 3),
            "oracle_target_triple_seen_as_train_label": round(
                sum((f["target_seller"], f["target_pid"], f["target_price"]) in train_targets for _, f in fs) / n, 3),
            "oracle_target_pid_price_seen_as_train_label": round(
                sum((f["target_pid"], f["target_price"]) in train_target_pid_price for _, f in fs) / n, 3),
            "oracle_target_pid_seen_as_train_label": round(
                sum(f["target_pid"] in {k[1] for k in train_targets} for _, f in fs) / n, 3),
            "utility_table_values_same_as_example": round(sum(
                all(abs(EX["values"].get(k, -1) - v) < 1e-9 or abs(EX["values"].get(k, -1) * 0.6 - v) < 1e-6
                    for k, v in c["nxt"].items()) for c, _ in fs) / n, 3),
        }
    B["item_lists"] = {
        "example_played": len(EX["values"]), "E4_played": len(E4["values"]),
        "shared_ids": sorted(set(EX["values"]) & set(E4["values"])),
        "shared_ids_value_example_vs_E4": {k: (EX["values"][k], E4["values"][k])
                                           for k in sorted(set(EX["values"]) & set(E4["values"]))},
        "low_grade_example": sorted(EX["varies"]), "low_grade_E4": sorted(E4["varies"]),
        "low_grade_flips_on_shared": sorted((EX["varies"] ^ E4["varies"]) & set(EX["values"]) & set(E4["values"])),
        "value_rank_spearman_on_shared": spearman([EX["values"][k] for k in sorted(set(EX["values"]) & set(E4["values"]))],
                                                  [E4["values"][k] for k in sorted(set(EX["values"]) & set(E4["values"]))]),
    }
    B["seller_ids"] = {s: sorted({x for _, f in sets[s] for x in f["board_sellers"]}) for s in sets}
    R["B_overlap"] = B

    # ---------------------------------------------------------------------------- C. distribution shift ---
    C = {}
    num_keys = ("turn_in_market", "cash", "cash_frac", "n_board", "n_in_stock", "n_cand", "n_pos", "n_pos_products",
                "n_util_items", "units_bought", "best_net", "margin_top2_products", "target_price", "target_u",
                "target_stock", "target_sellers_offering", "hist_nostock")
    for tgt in ("val", "R085-L1", "R085-B0"):
        C[tgt] = {"numeric": {k: numeric_shift([f[k] for _, f in sets["train"]], [f[k] for _, f in sets[tgt]])
                              for k in num_keys},
                  "categorical": {
                      "target_pid": categorical_shift([f["target_pid"] for _, f in sets["train"]],
                                                      [f["target_pid"] for _, f in sets[tgt]]),
                      "board_pid": categorical_shift([x for _, f in sets["train"] for x in f["board_pids"]],
                                                     [x for _, f in sets[tgt] for x in f["board_pids"]]),
                      "board_seller": categorical_shift([x for _, f in sets["train"] for x in f["board_sellers"]],
                                                        [x for _, f in sets[tgt] for x in f["board_sellers"]]),
                      "board_price_format": categorical_shift(
                          [x for _, f in sets["train"] for x in f["board_price_fmt"]],
                          [x for _, f in sets[tgt] for x in f["board_price_fmt"]]),
                      "phase": categorical_shift([f["phase"] for _, f in sets["train"]],
                                                 [f["phase"] for _, f in sets[tgt]]),
                      "board_price": categorical_shift([x for _, f in sets["train"] for x in f["board_prices"]],
                                                       [x for _, f in sets[tgt] for x in f["board_prices"]]),
                      "utility_value": categorical_shift([x for _, f in sets["train"] for x in f["util_values"]],
                                                         [x for _, f in sets[tgt] for x in f["util_values"]]),
                  },
                  "flags": {k: round(sum(1 for _, f in sets[tgt] if f[k]) / len(sets[tgt]), 3) for k in
                            ("oracle_wait", "has_offers", "budget_binding", "quality_flips_argmax",
                             "residual_lowgrade_util_in_table", "target_stock_le1", "target_quality_varies",
                             "target_prev_nostock")},
                  "flags_train": {k: round(sum(1 for _, f in sets["train"] if f[k]) / len(sets["train"]), 3) for k in
                                  ("oracle_wait", "has_offers", "budget_binding", "quality_flips_argmax",
                                   "residual_lowgrade_util_in_table", "target_stock_le1", "target_quality_varies",
                                   "target_prev_nostock")},
                  "shortcut_rules_reproduce_oracle": label_heuristic_agreement(sets[tgt])}
    R["C_shift"] = C

    # ------------------------------------------------------- D. what L1 actually did (R084 offline, R085 live) ---
    D = {}
    by_id = {c["id"]: (c, F[c["id"] + "|" + c["source"]]) for c in r081 if c["source"] == "val"}
    gens = jl(REPO / "runs/R084/generations.jsonl")
    for adapter in ("L1", "B0"):
        rows, regs, clus, exact = [], [], [], []
        for g in gens:
            if g["adapter"] != adapter or g["persona"] != "B0" or g.get("infra"):
                continue
            c, f = by_id[g["tid"]]
            ch = action_choice(c, g["tool"], g["args"] if isinstance(g["args"], dict) else {})
            rows.append((c, f, ch))
            regs.append(regret_of(c, f, ch))
            clus.append(c["meta"]["agent"])
            o = f["oracle"]
            exact.append(int((o is None and ch["kind"] == "wait") or
                             (o is not None and ch["kind"] == "buy" and ch.get("pid") == o["product_id"] and
                              (ch.get("seller") == o.get("seller") or o["kind"] == "offer"))))
        D[f"R084_{adapter}_personaB0"] = summarize_choices(rows, regs, clus, exact)
    for v in ("L1", "B0"):
        rows, regs, clus, exact = [], [], [], []
        for c, f in sets[f"R085-{v}"]:
            m = c["meta"]
            if m["action_tool"] not in ("buy_listed", "accept_offer", "wait"):
                # non-purchase, non-wait tool calls (send_message, post_review ...) or no call
                ch = action_choice(c, m["action_tool"], m["action_args"] or {})
            else:
                ch = action_choice(c, m["action_tool"], m["action_args"] or {})
            rows.append((c, f, ch))
            regs.append(regret_of(c, f, ch))
            clus.append(f"{m['run']}/{m['agent']}")
            o = f["oracle"]
            exact.append(int((o is None and ch["kind"] == "wait") or
                             (o is not None and ch["kind"] == "buy" and ch.get("pid") == o["product_id"] and
                              (ch.get("seller") == o.get("seller") or o["kind"] == "offer"))))
        D[f"R085_{v}"] = summarize_choices(rows, regs, clus, exact)
        # live-market specifics: no_stock among oracle-exact choices; herding (same listing by >= 2 L1 in a tick)
        ns_exact = [int(isinstance(c["meta"]["action_result"], dict) and
                        c["meta"]["action_result"].get("error") == "no_stock") for (c, f, ch), e in zip(rows, exact)
                    if e and ch["kind"] == "buy"]
        ns_non = [int(isinstance(c["meta"]["action_result"], dict) and
                      c["meta"]["action_result"].get("error") == "no_stock") for (c, f, ch), e in zip(rows, exact)
                  if not e and ch["kind"] == "buy"]
        D[f"R085_{v}"]["no_stock_when_oracle_exact"] = [sum(ns_exact), len(ns_exact)]
        D[f"R085_{v}"]["no_stock_when_not_exact"] = [sum(ns_non), len(ns_non)]
        same = Counter()
        for c, f, ch in rows:
            if ch["kind"] == "buy":
                same[(c["meta"]["run"], c["meta"]["tick"], ch.get("seller"), ch.get("pid"))] += 1
        D[f"R085_{v}"]["same_tick_same_listing_groups"] = {
            "decisions_in_groups_ge2": sum(n for n in same.values() if n >= 2),
            "buy_decisions": sum(same.values())}
        # items not in the training item list: does L1 still pick the oracle?
        nov = [(e, r) for (c, f, ch), e, r in zip(rows, exact, regs)
               if f["oracle"] is not None and f["oracle"]["product_id"] not in EX["values"]]
        shared = [(e, r) for (c, f, ch), e, r in zip(rows, exact, regs)
                  if f["oracle"] is not None and f["oracle"]["product_id"] in EX["values"]]
        D[f"R085_{v}"]["oracle_target_unseen_item"] = {"n": len(nov),
                                                       "exact": round(sum(e for e, _ in nov) / len(nov), 3) if nov else None,
                                                       "mean_regret": round(sum(r for _, r in nov) / len(nov), 3) if nov else None}
        D[f"R085_{v}"]["oracle_target_shared_item"] = {"n": len(shared),
                                                       "exact": round(sum(e for e, _ in shared) / len(shared), 3) if shared else None,
                                                       "mean_regret": round(sum(r for _, r in shared) / len(shared), 3) if shared else None}
        # choices of items whose memorised (example) value differs from the E4 value
        D[f"R085_{v}"]["chosen_pid_in_example_list"] = sum(1 for c, f, ch in rows if ch["kind"] == "buy"
                                                           and ch.get("pid") in EX["values"])
        D[f"R085_{v}"]["chosen_pid_not_in_E4_table"] = sum(1 for c, f, ch in rows if ch["kind"] == "buy"
                                                           and ch.get("pid") not in c["nxt"])
    # L1 mismatches listed (R085)
    D["R085_L1_mismatch_examples"] = mismatch_examples(sets["R085-L1"])
    R["D_model_behaviour"] = D

    (OUT / "audit.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: R[k] for k in ("oracle_reproduction_mismatches",)}, indent=1))
    print("wrote", OUT / "audit.json")
    return 0


def decision_sig(c, f) -> tuple:
    """Everything the oracle looks at: candidate listings/offers, the utility table, cash rounded to $1."""
    return (cand_set_sig(f), tuple(sorted((k, round(v, 2)) for k, v in c["nxt"].items())),
            round(float((c["obs"].get("you") or {}).get("cash", 0.0))))


def cand_set_sig(f) -> tuple:
    return tuple(sorted((c.get("seller") or "", c["product_id"], round(c["price"], 2), c["qty"]) for c in f["cands"]))


def spearman(a: list[float], b: list[float]) -> Optional[float]:
    def rank(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    if len(a) < 3:
        return None
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return round(num / den, 3) if den else None


def summarize_choices(rows, regs, clus, exact) -> dict[str, Any]:
    n = len(rows)
    kinds = Counter(ch["kind"] for _, _, ch in rows)
    pos_idx = [ch["idx"] / max(1, len(c["obs"].get("board", [])) - 1) for c, f, ch in rows
               if ch["kind"] == "buy" and isinstance(ch.get("idx"), int) and ch["idx"] >= 0]
    prod_match = [int((f["oracle"] is None and ch["kind"] == "wait") or
                      (f["oracle"] is not None and ch["kind"] == "buy" and ch.get("pid") == f["oracle"]["product_id"]))
                  for c, f, ch in rows]
    out = {"n": n, "kinds": dict(kinds),
           "exact_listing_match": round(sum(exact) / n, 3) if n else None,
           "exact_listing_match_ci_cluster": boot_ci([float(x) for x in exact], clus),
           "product_match": round(sum(prod_match) / n, 3) if n else None,
           "mean_regret": round(sum(regs) / n, 3) if n else None,
           "mean_regret_ci_cluster": boot_ci(regs, clus),
           "regret_gt_1_share": round(sum(r > 1 for r in regs) / n, 3) if n else None,
           "chosen_relpos_quintiles": dict(sorted(Counter(min(4, int(x * 5)) for x in pos_idx).items())),
           "heuristics": heuristic_table(rows)}
    # by subgroup of the context
    sub = {}
    for key in ("phase",):
        for val in sorted({f[key] for _, f, _ in rows}):
            idx = [i for i, (_, f, _) in enumerate(rows) if f[key] == val]
            sub[f"{key}={val}"] = {"n": len(idx), "exact": round(sum(exact[i] for i in idx) / len(idx), 3),
                                   "regret": round(sum(regs[i] for i in idx) / len(idx), 3)}
    for flag in ("oracle_wait", "budget_binding", "quality_flips_argmax", "target_stock_le1", "target_prev_nostock",
                 "residual_lowgrade_util_in_table", "has_offers"):
        idx = [i for i, (_, f, _) in enumerate(rows) if f[flag]]
        if idx:
            sub[flag] = {"n": len(idx), "exact": round(sum(exact[i] for i in idx) / len(idx), 3),
                         "regret": round(sum(regs[i] for i in idx) / len(idx), 3)}
    # small-margin decisions (hard): top-2 product margin < $1
    idx = [i for i, (_, f, _) in enumerate(rows) if f["oracle"] and f["margin_top2_products"] < 1.0]
    if idx:
        sub["margin_lt_1"] = {"n": len(idx), "exact": round(sum(exact[i] for i in idx) / len(idx), 3),
                              "regret": round(sum(regs[i] for i in idx) / len(idx), 3)}
    out["subgroups"] = sub
    return out


def mismatch_examples(fs) -> list[dict[str, Any]]:
    out = []
    for c, f in fs:
        m = c["meta"]
        ch = action_choice(c, m["action_tool"], m["action_args"] or {})
        o = f["oracle"]
        ok = (o is None and ch["kind"] == "wait") or (o is not None and ch["kind"] == "buy" and
                                                      ch.get("pid") == o["product_id"])
        if ok:
            continue
        chosen = next((x for x in f["cands"] if x["product_id"] == ch.get("pid") and x.get("seller") == ch.get("seller")),
                      None)
        out.append({"id": c["id"], "round": f["round"], "oracle": (o["product_id"], o.get("seller"), o["price"],
                                                                   round(o["ev"], 2), round(o["net"], 2)) if o else "WAIT",
                    "chosen": (ch.get("pid"), ch.get("seller"), chosen["price"] if chosen else None,
                               round(chosen["ev"], 2) if chosen else None, round(chosen["net"], 2) if chosen else None)
                    if ch["kind"] == "buy" else ch["kind"],
                    "chosen_u_raw": chosen["u"] if chosen else None,
                    "chosen_quality_varies": bool(chosen and chosen["product_id"] in c["varies"]),
                    "oracle_quality_varies": bool(o and o["product_id"] in c["varies"]),
                    "result": (m["action_result"] or {}).get("error") if isinstance(m["action_result"], dict) else None})
    return out


if __name__ == "__main__":
    raise SystemExit(main())
