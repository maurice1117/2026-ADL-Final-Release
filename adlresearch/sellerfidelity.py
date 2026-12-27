"""NEXT_PHASE_03 plan §2.3 / ticket 09: how faithfully a seller seat follows its persona rule, turn by turn (R103; also
reproduces the R101 numbers of plan 02 §8.1). Moved into version control from ``tmp/next_phase/r101_fidelity.py``.

Per seat-market (one seller in one market), computed from ``events.jsonl`` / ``agents.jsonl`` / ``final.json``:

  F1  set_price on a product that is not in the product list, or whose stock is 0 in that turn's observation
  F2  set_price on a product that already has a row of the seat's own on the board at the same price
  F3  price not within +-2% of the rule price, equal to the previous (successful) set_price price, product different
  F4  initial-stock units of products that never had a successful set_price in the whole market
  F5  round >= 2: of the products still in stock (end of the round) that had a round-1 price, the share now listed
      below that round-1 price (the markdown actually carried out); counts are kept as ``f5_num`` / ``f5_den``
  T1  share of turns the engine forced to wait because the round's output budget was used (``round_budget_used``)
  T2  output tokens per turn that reached the model (visible + reasoning tokens): mean and max

The definitions are the plan's. F1 and F2 are independent; F3 is only for a call that is not F1 (a copied price on a product
that does not exist or has no stock is counted in F1 only, as in ``tmp/next_phase/r101_fidelity.py`` that produced the
plan-02 numbers), so one call can still count in both F2 and F3 (a copied price that is also on the board). F1 is split
into ``f1_unknown`` (not in the product list) and ``f1_zero_stock``. The rule price depends
on the persona (``Rule``): a list-multiple persona (SP-C/D/E) is "multiple x list; after a markdown previous price x 0.9^k,
floor 1.1 x cost"; SP-D2 and the SP-D3 series (R104) are "this round's multiple x list, floor 1.1 x cost". A seat without
a rule (S-B0, S-A's table) has F3 = None. ``invalid_share`` (ticket 10, plan 03 §7.3) = (F1 + F2 + F3 calls) / turns, with
F3 counted as 0 where it is None; a call counted in both F2 and F3 adds twice. Units: ``events.jsonl`` and ``agents.jsonl`` prices are dollars, ``final.json`` money is cents; every
comparison here is in integer cents.

    python -m adlresearch.sellerfidelity RUN_DIR      # one row per seat-market (R101 / R103 / R104 seats)
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from . import explore as ex
from .sellerpersona import SP_D3_MULTIPLES, SP_F3_MULTIPLES, SP_G3_MULTIPLES, sp_d2_multiples, sp_d3_per_round

PRICE_TOL = 0.02                 # F3: +-2% of the rule price (plan §2.3)
HALF_CENT = 0.5                  # prices are written to the cent; a rule price is a float number of cents
MAX_MARKDOWNS = 5                # 0.9^k for k = 1..5 (5 rounds)
MIN_MARKUP = 1.1                 # never below 1.1 x unit cost
FORCED = "round_budget_used"


@dataclass(frozen=True)
class Rule:
    """The price rule a persona prescribes. kind 'list': ``mult`` x list, then 10% markdowns. kind 'round':
    ``per_round[r-1]`` x list in round r. kind None: no rule (F3 not defined)."""
    kind: Optional[str] = None
    mult: Optional[float] = None
    per_round: tuple[float, ...] = ()


NO_RULE = Rule()
SP_D2_RULE = Rule("round", per_round=tuple(float(m) for m in sp_d2_multiples()))
SP_D3_RULES = {v: Rule("round", per_round=tuple(float(m) for m in sp_d3_per_round(v))) for v in SP_D3_MULTIPLES}
# R106: S-G3 is SP-D3 at 1.05 x; S-L3 quotes S-D3's price rule (only the grade differs)
SP_G3_RULE = Rule("round", per_round=tuple(float(m) for m in (SP_G3_MULTIPLES[0],) * 3 + SP_G3_MULTIPLES[1:]))
# R108: S-F3 is SP-D3 at 1.2 x
SP_F3_RULE = Rule("round", per_round=tuple(float(m) for m in (SP_F3_MULTIPLES[0],) * 3 + SP_F3_MULTIPLES[1:]))
# variant -> rule, for the seats of R101, R103, R104, R106 and R108 (S-A's E1 table is not a list-multiple rule: no F3)
SEAT_RULES = {
    "S-B0": NO_RULE, "S-A": NO_RULE,
    "S-C": Rule("list", 1.5), "S-D": Rule("list", 1.3), "S-E": Rule("list", 1.15),
    "S-D2": SP_D2_RULE, "S-D-T": Rule("list", 1.3), "S-D2-T": SP_D2_RULE,
    **SP_D3_RULES, "S-G3": SP_G3_RULE, "S-L3": SP_D3_RULES["S-D3"],
    "S-F3": SP_F3_RULE,
}


def _c(x: Any) -> int:
    return round(float(x) * 100)


def rule_prices(rule: Rule, rnd: int, list_c: int, cost_c: int, last_c: Optional[int]) -> list[float]:
    """The cent prices the rule accepts for this product now: ``last_c`` is the product's last successful listing price
    (None if it has none yet). Empty for a seat without a rule."""
    floor = MIN_MARKUP * cost_c
    if rule.kind == "round":
        mult = rule.per_round[min(max(rnd, 1), len(rule.per_round)) - 1]
        return [max(round(mult * list_c), floor)]
    if rule.kind == "list":
        t = round(rule.mult * list_c)
        out = [float(t)]
        base = last_c if last_c is not None else t        # not listed yet: a late markdown starts from the target
        out += [max(base * 0.9 ** k, floor) for k in range(1, MAX_MARKDOWNS + 1)]
        return out
    return []


def follows_rule(price_c: int, accepted: list[float]) -> bool:
    return any(abs(price_c - w) <= PRICE_TOL * w + HALF_CENT for w in accepted)


def classify_seat_market(events: list[dict[str, Any]], agent: str, situation: dict[str, Any], seller: dict[str, Any],
                         rule: Rule = NO_RULE) -> dict[str, Any]:
    """F1-F5, T1, T2 for one seller. ``events`` is the market's ``events.jsonl`` (all agents), ``situation`` the seller's
    ``agents.jsonl`` situation, ``seller`` its ``final.json`` entry (cents)."""
    lst = {p["product_id"]: _c(p["list_price"]) for p in situation.get("products", [])}
    cost = {p: _c(x) for p, x in situation["your_unit_cost"].items()}
    f1_unknown = f1_zero = f2 = f3 = 0
    f1_ids: list[str] = []
    last: dict[str, int] = {}                 # product -> last successful listing price (cents)
    prev: Optional[tuple[str, int]] = None    # previous successful set_price (product, price cents)
    listed: set[str] = set()
    turns = forced = 0
    toks: list[int] = []
    reasoning: list[int] = []
    decisions = with_text = 0                 # accepted decisions, and those with reasoning text (``llm.reasoning``)
    set_price_calls = 0
    # per round: price after the round (cents), stock in the round's last observation
    price_end: dict[int, dict[str, int]] = {}
    stock_end: dict[int, dict[str, int]] = {}
    for e in events:
        if e.get("type") != "turn" or e.get("agent") != agent:
            continue
        turns += 1
        rnd = int(e.get("round") or 0)
        llm = e.get("llm") or {}
        is_forced = llm.get("outcome") == FORCED
        forced += is_forced
        usage = llm.get("usage") if isinstance(llm.get("usage"), dict) else None
        if usage is not None and not is_forced:
            toks.append(int(usage.get("output_tokens") or 0) + int(usage.get("reasoning_tokens") or 0))
            reasoning.append(int(usage.get("reasoning_tokens") or 0))
        if llm.get("outcome") == "accepted":
            decisions += 1
            with_text += has_reasoning_text(llm)
        obs = e.get("observation") or {}
        stock_end[rnd] = {p: int(n or 0) for p, n in ((obs.get("you") or {}).get("stock") or {}).items()}
        if e.get("tool") == "set_price":
            set_price_calls += 1
            args = e.get("args") if isinstance(e.get("args"), dict) else {}
            pid, price_c = args.get("product_id"), _c(args.get("price") or 0)
            res = e.get("result") if isinstance(e.get("result"), dict) else {}
            stock = stock_end[rnd]
            own = {r["product_id"]: _c(r["price"]) for r in (obs.get("board") or []) if r.get("seller") == agent}
            if pid not in lst:
                f1_unknown += 1
                f1_ids.append(str(pid))
            elif stock.get(pid, 0) <= 0:
                f1_zero += 1
                f1_ids.append(str(pid))
            if own.get(pid) == price_c:
                f2 += 1
            if (rule.kind and pid in lst and stock.get(pid, 0) > 0 and prev is not None and prev[1] == price_c and prev[0] != pid
                    and not follows_rule(price_c, rule_prices(rule, rnd, lst[pid], cost[pid], last.get(pid)))):
                f3 += 1
            if res.get("ok"):
                last[pid] = price_c
                listed.add(pid)
                prev = (pid, price_c)
        if rnd:
            price_end[rnd] = dict(last)
    invalid = f1_unknown + f1_zero + f2 + (f3 if rule.kind else 0)
    init = {p: int(q) for p, q in seller["initial_stock"].items() if int(q) > 0}
    f4 = sum(q for p, q in init.items() if p not in listed)
    f5_num = f5_den = 0
    base = price_end.get(1, {})
    for rnd in sorted(r for r in price_end if r >= 2):
        for p, p1 in base.items():
            if stock_end.get(rnd, {}).get(p, 0) > 0:
                f5_den += 1
                f5_num += price_end[rnd].get(p, p1) < p1
    return {
        "agent": agent, "turns": turns, "forced": forced, "t1_rate": forced / turns if turns else None,
        "set_price_calls": set_price_calls, "f1": f1_unknown + f1_zero, "f1_unknown": f1_unknown,
        "f1_zero_stock": f1_zero, "f1_ids": sorted(set(f1_ids)), "f2": f2,
        "f3": f3 if rule.kind else None, "f4": f4, "f4_of": sum(init.values()),
        "invalid_calls": invalid, "invalid_share": invalid / turns if turns else None,
        "f5_num": f5_num, "f5_den": f5_den, "f5": f5_num / f5_den if f5_den else None,
        "t2_mean": sum(toks) / len(toks) if toks else None, "t2_max": max(toks) if toks else None,
        "t2_turns": len(toks), "reasoning_mean": sum(reasoning) / len(reasoning) if reasoning else None,
        "decisions": decisions, "reasoning_text": with_text,
    }


def seat_market_fidelity(mdir: Path, agent: str, rule: Rule = NO_RULE) -> dict[str, Any]:
    agents = {a["agent"]: a for a in ex._jsonl(mdir / "agents.jsonl")}
    fin = json.loads((mdir / "final.json").read_text(encoding="utf-8"))
    seller = next(s for s in fin["sellers"] if s["id"] == agent)
    rec = classify_seat_market(ex._jsonl(mdir / "events.jsonl"), agent, agents[agent]["situation"], seller, rule)
    return {"market": mdir.name, **rec}


# Share of a thinking-on seat's accepted decisions that must carry reasoning text. Set 2026-12-22 from R101 (public TA
# buyers, thinking on: 1,467 of 1,496 accepted decisions = 98.1%; sellers, thinking off: 0 of 750), before R103's
# reasoning text was looked at. Not 1.0: a thinking-on model sometimes answers without a thinking block.
THINKING_ON_MIN_SHARE = 0.9


def has_reasoning_text(llm: dict[str, Any]) -> bool:
    """True when the engine recorded reasoning text for this call. vLLM does not fill ``usage.reasoning_tokens`` (it is 0
    with thinking on and off; the thinking tokens are inside ``output_tokens``), so the text is the signal."""
    return bool(str(llm.get("reasoning") or "").strip())


def thinking_problems(mdir: Path, agent: str, thinking: bool) -> list[str]:
    """Engineering check on one seat-market, over its decisions (turns that reached the model and were accepted; forced
    waits and infrastructure failures are not decisions). Thinking on: at least ``THINKING_ON_MIN_SHARE`` of them have
    reasoning text. Thinking off: none has. Returns the problems found."""
    n = 0
    ticks = []
    for e in ex._jsonl(mdir / "events.jsonl"):
        if e.get("type") != "turn" or e.get("agent") != agent:
            continue
        llm = e.get("llm") or {}
        if llm.get("outcome") != "accepted":
            continue
        n += 1
        if has_reasoning_text(llm):
            ticks.append(e.get("tick"))
    if thinking and n and len(ticks) < THINKING_ON_MIN_SHARE * n:
        return [f"{mdir.name}/{agent}: thinking on but reasoning text in {len(ticks)} of {n} decisions "
                f"(need >= {THINKING_ON_MIN_SHARE:.0%})"]
    if not thinking and ticks:
        return [f"{mdir.name}/{agent}: thinking off but reasoning text in {len(ticks)} of {n} decisions (ticks {ticks[:5]})"]
    return []


def pool(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """One variant's seat-markets pooled: counts are sums, rates are ratios of sums, token means are turn-weighted."""
    def s(k):
        return sum(r[k] or 0 for r in recs)
    turns, t2n = s("turns"), s("t2_turns")
    return {
        "markets": len(recs), "turns": turns, "set_price_calls": s("set_price_calls"),
        "f1": s("f1"), "f1_unknown": s("f1_unknown"), "f1_zero_stock": s("f1_zero_stock"), "f2": s("f2"), "f3": None if all(r["f3"] is None for r in recs) else s("f3"),
        "f4": s("f4"), "f4_of": s("f4_of"),
        "invalid_calls": s("invalid_calls"), "invalid_share": s("invalid_calls") / turns if turns else None,
        "f5": s("f5_num") / s("f5_den") if s("f5_den") else None, "f5_num": s("f5_num"), "f5_den": s("f5_den"),
        "t1_rate": s("forced") / turns if turns else None, "forced": s("forced"),
        "t2_mean": sum((r["t2_mean"] or 0) * r["t2_turns"] for r in recs) / t2n if t2n else None,
        "t2_max": max((r["t2_max"] for r in recs if r["t2_max"] is not None), default=None),
        "reasoning_mean": sum((r["reasoning_mean"] or 0) * r["t2_turns"] for r in recs) / t2n if t2n else None,
        "decisions": s("decisions"), "reasoning_text": s("reasoning_text"),
        "markets_with_failure": sum(1 for r in recs if (r["f1"] or 0) + (r["f2"] or 0) + (r["f3"] or 0) or r["f4"]),
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--repo-root", default=".")
    a = ap.parse_args(argv)
    from . import sellermarket as sm
    root = Path(a.repo_root).resolve()
    rd = Path(a.run_dir)
    rd = rd if rd.is_absolute() else root / rd
    seat_to_variant = {}
    for st in sm.STUDIES.values():
        for v, (seat, _, _) in st.variants.items():
            seat_to_variant.setdefault(seat, v)
    print("market | seat | F1 | F2 | F3 | F4 | F5 | T1 | T2 mean/max")
    for md in sorted(p for p in (rd / "markets").iterdir() if p.is_dir()):
        for ag in ex._jsonl(md / "agents.jsonl"):
            if ag.get("role") != "seller" or str(ag["agent"]).startswith("ta_"):
                continue
            seat = str(ag["agent"]).split("_")[0]
            r = seat_market_fidelity(md, ag["agent"], SEAT_RULES.get(seat_to_variant.get(seat, ""), NO_RULE))
            print(" | ".join(str(x) for x in (md.name, seat, r["f1"], r["f2"], r["f3"], f"{r['f4']}/{r['f4_of']}",
                                              None if r["f5"] is None else round(r["f5"], 2), r["forced"],
                                              f"{r['t2_mean'] and round(r['t2_mean'])}/{r['t2_max']}")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
