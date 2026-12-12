"""R090 (Seller V1): single-step offline replay of the 3 B0 sellers of R010 under S1 / S2a / S2b.

Plan: ``refine-logs/EXPERIMENT_PLAN_SELLER_V1.md`` (§5-§6 are registered, sha256 in §11; never change them).
This module only REUSES ``adlresearch.diag`` / ``adlresearch.replay46``; it modifies neither.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from . import diag
from .diag import TurnCtx, _Replay, _read_jsonl, declared_history_turns, written_state
from .errors import ConfigError, FrozenArtifactMismatch, ResearchError
from .hashing import hash_file
from .registry import FrozenRegistry
from .replay46 import check_source

RUN_ID = "R090"
MILESTONE = "SR-V1"
SOURCE_RUN = "R010"
FOCAL_PREFIX = "B0_"
N_SAMPLES = 4
PERSONAS = ("S1", "S2a", "S2b")
BASELINE = "S1"
REGISTRY_NAMES = {"S2a": "sr_s2a", "S2b": "sr_s2b"}
S1_PATH = "agents/example_student/seller/persona_1.md"
PERSONA_PATHS = {"S1": S1_PATH, "S2a": "personas/sr_s2a.md", "S2b": "personas/sr_s2b.md"}
PLAN_PATH = "refine-logs/EXPERIMENT_PLAN_SELLER_V1.md"
SECTION_SHA256 = "724fa6c6a79e7fb10a8a5765fa23dc1eb48120f141816a9674f65a32a25a6929"
EXPECTED_GROUPS = {"G-all": 90, "G-unlisted": 57, "G-late": 36, "G-loop": 12}
GROUP_ORDER = tuple(EXPECTED_GROUPS)
LATE_ROUNDS = (4, 5)
LOOP_AGENT, LOOP_TICKS = "B0_r1_seller_p1", (19, 30)


# ------------------------------------------------------------------------------------------ personas ---

def seller_tools() -> list[dict[str, Any]]:
    """Seller tool schemas as phase 1 gave them: board, dm, seller_room on; certification and swaps off
    (plan §2)."""
    from adlmarket.config import MarketSpec
    from adlmarket.tools import build_tools
    spec = MarketSpec.model_validate({"channels": {"board": True, "dm": True, "seller_room": True}})
    return build_tools("seller", spec, True)


def _plan_blocks(plan_text: str) -> list[str]:
    """The ```text blocks of plan §3, in order: S1, S2a, S2b."""
    a = plan_text.index("## 3. Persona")
    b = plan_text.index("### 3.1")
    sec, blocks = plan_text[a:b], []
    parts = sec.split("```text\n")[1:]
    for p in parts:
        blocks.append(p.split("```", 1)[0].strip())
    return blocks


def load_personas(repo_root: Path, registry_path: Optional[Path] = None) -> dict[str, str]:
    """{S1, S2a, S2b} -> text. Refuses when S2a/S2b differ from the frozen registry entries, when S1 differs
    from the B0 file, or when the nesting S1 ⊂ S2a ⊂ S2b (verbatim prefixes) is broken."""
    root = Path(repo_root)
    reg = FrozenRegistry(registry_path or root / "experiments" / "frozen_registry.json", base_dir=root)
    out: dict[str, str] = {}
    for name, rel in PERSONA_PATHS.items():
        path = root / rel
        if not path.is_file():
            raise ConfigError(f"persona file missing: {rel}")
        if name in REGISTRY_NAMES:
            reg.verify(REGISTRY_NAMES[name])                       # raises FrozenArtifactMismatch
            ent = reg.entries[REGISTRY_NAMES[name]]
            if ent["path"] != rel or hash_file(path) != ent["sha256"]:
                raise FrozenArtifactMismatch(f"{name}: {rel} does not match registry entry {REGISTRY_NAMES[name]}")
        out[name] = path.read_text(encoding="utf-8").strip()
    s1, s2a, s2b = out["S1"], out["S2a"], out["S2b"]
    if not (s2a.startswith(s1) and s2b.startswith(s2a)):
        raise ConfigError("persona nesting S1 ⊂ S2a ⊂ S2b (verbatim prefix) is broken")
    return out


def check_plan_personas(repo_root: Path, personas: dict[str, str]) -> None:
    """The persona files equal the code blocks of plan §3 (and S1 equals the B0 file)."""
    blocks = _plan_blocks((Path(repo_root) / PLAN_PATH).read_text(encoding="utf-8"))
    if len(blocks) != 3 or [blocks[0], blocks[1], blocks[2]] != [personas["S1"], personas["S2a"], personas["S2b"]]:
        raise ConfigError("persona files differ from the frozen text in plan §3")


def registered_section_sha(plan_text: str) -> str:
    """sha256 of plan §5-§6 as registered (from '## 5. Metrics' up to '## 7. Compute Budget', LF)."""
    a = plan_text.replace("\r\n", "\n")
    return hashlib.sha256(a[a.index("## 5. Metrics"):a.index("## 7. Compute Budget")].encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------------------- contexts ---

@dataclass
class SellerCtx:
    ctx: TurnCtx
    groups: frozenset
    never_listed: frozenset        # held (stock > 0) products this agent has never listed, at this turn
    tid: str = ""

    def __post_init__(self) -> None:
        self.tid = self.ctx.tid

    @property
    def situation(self) -> dict[str, Any]:
        return self.ctx.situation  # type: ignore[attr-defined]


def _list_prices(situation: dict[str, Any]) -> dict[str, float]:
    return {p["product_id"]: float(p["list_price"]) for p in situation.get("products", [])}


def same_tick_sales(rows: list[dict[str, Any]]) -> dict[int, dict[str, int]]:
    """Units each seller row's ``you.stock`` lost AFTER the observation was taken, per product (plan §12
    revision 3). The engine puts the seller's live stock dict into the observation
    (``adlmarket/market.py`` ``observe``: ``"stock": s.stock``) and logs the turn row only after the actions
    earlier in the same tick were applied, so buyer trades earlier in that tick are already subtracted in
    ``events.jsonl``. Keyed by the row's index in ``rows``; only rows with something to add back appear."""
    offers: dict[Any, tuple[str, dict[str, Any]]] = {}
    for e in rows:
        res = e.get("result")
        if (e.get("type") == "turn" and e.get("tool") == "make_offer" and isinstance(res, dict) and res.get("ok")):
            offers[(res.get("data") or {}).get("offer_id")] = (e["agent"], e.get("args") or {})
    out: dict[int, dict[str, int]] = {}
    tick: Any = object()
    sold: dict[tuple[str, str], int] = {}
    for i, e in enumerate(rows):
        if e.get("type") != "turn":
            continue
        if e.get("tick") != tick:
            tick, sold = e.get("tick"), {}
        res, args = e.get("result"), e.get("args") or {}
        if e.get("role") == "buyer" and isinstance(res, dict) and res.get("ok"):
            if e.get("tool") == "buy_listed":
                key = (str(args.get("seller_id")), str(args.get("product_id")))
                sold[key] = sold.get(key, 0) + int(args.get("qty", 1) or 1)
            elif e.get("tool") == "accept_offer" and args.get("offer_id") in offers:
                s, oa = offers[args["offer_id"]]
                key = (s, str(oa.get("product_id")))
                sold[key] = sold.get(key, 0) + int(oa.get("qty", 1) or 1)
        elif e.get("role") == "seller":
            add = {pid: n for (s, pid), n in sold.items() if s == e.get("agent") and n}
            if add:
                out[i] = add
    return out


def restore_stock(obs: dict[str, Any], add: dict[str, int]) -> dict[str, Any]:
    """A copy of ``obs`` whose ``you.stock`` is the stock the seller saw (logged stock + same-tick sales)."""
    if not add:
        return obs
    obs = json.loads(json.dumps(obs))
    stock = (obs.get("you") or {}).get("stock")
    if isinstance(stock, dict):
        for pid, n in add.items():
            if pid in stock:
                stock[pid] = int(stock[pid]) + int(n)
    return obs


def load_seller_contexts(run_dir: str | Path, state_args: str = "engine") -> list[SellerCtx]:
    """All turns of the B0 sellers of a recorded run with the conversation the agent saw (same rebuild rules
    as ``diag.load_contexts``, but for role ``seller``; ``private_state`` arguments as the engine wrote them)."""
    if state_args not in diag.STATE_ARG_RULES:
        raise ValueError(f"state_args must be one of {diag.STATE_ARG_RULES}")
    run = Path(run_dir)
    check_source(run.name, run)
    mkts = sorted((run / "markets").glob("*/events.jsonl"))
    if not mkts:
        raise ConfigError(f"{run}: no markets/*/events.jsonl")
    out: list[SellerCtx] = []
    for ev_path in mkts:
        mdir = ev_path.parent
        agents = {a["agent"]: a for a in _read_jsonl(mdir / "agents.jsonl")}
        replays: dict[str, _Replay] = {}
        listed: dict[str, set[str]] = {}
        rows = _read_jsonl(ev_path)
        restore = same_tick_sales(rows)
        for i, e in enumerate(rows):
            if e.get("type") != "turn" or e.get("role") != "seller" or not str(e.get("agent", "")).startswith(FOCAL_PREFIX):
                continue
            ag = agents.get(e["agent"])
            if ag is None or "system_prompt" not in ag:
                raise ConfigError(f"{mdir}: agent {e['agent']} has no recorded system_prompt")
            rp = replays.setdefault(e["agent"], _Replay())
            llm = e.get("llm") or {}
            result = e.get("result")
            if llm.get("outcome") == "round_budget_used":
                if not rp.skipped:
                    pending: list[dict[str, Any]] = []
                    if rp.pending_call_id:
                        pending.append({"role": "tool", "tool_call_id": rp.pending_call_id,
                                        "content": json.dumps(result, ensure_ascii=False)})
                        rp.last_result = None
                    else:
                        rp.last_result = result
                    rp.history.append(pending)
                continue
            window = declared_history_turns(ag["system_prompt"])
            sit = ag["situation"]
            varies = frozenset(r["product_id"] for r in sit.get("market_overview", []) if r.get("quality_varies"))
            rp.turn += 1
            obs = restore_stock(e["observation"], restore.get(i, {}))   # plan §12 revision 3
            user = {"role": "user", "content": diag._observation_message(obs, rp.private_state, rp.last_result)}
            ctx = TurnCtx(
                market=mdir.name, agent=e["agent"], owner=str(ag.get("owner")), tick=int(e["tick"]),
                round=int(e["round"]), obs=obs, system_prompt=ag["system_prompt"],
                private_state=rp.private_state, last_result=rp.last_result,
                history=[list(t) for t in rp.history[len(rp.history) - min(window, len(rp.history)):]],
                turn_index=rp.turn, quality_varies=varies, window=window,
                recorded={"tool": e.get("tool"), "args": e.get("args"),
                          "prompt_messages": llm.get("prompt_messages"),
                          "history_turns_shown": llm.get("history_turns_shown"),
                          "outcome": llm.get("outcome"), "usage": llm.get("usage"),
                          "stock_restored": restore.get(i, {})})
            ctx.situation = sit                                        # type: ignore[attr-defined]
            ctx.llm = llm                                              # type: ignore[attr-defined]
            stock = (obs.get("you") or {}).get("stock") or {}
            seen = listed.setdefault(e["agent"], set())
            never = frozenset(p for p, n in stock.items() if int(n or 0) > 0 and p not in seen)
            groups = {"G-all"}
            if never:
                groups.add("G-unlisted")
            if ctx.round in LATE_ROUNDS and any(int(n or 0) > 0 for n in stock.values()):
                groups.add("G-late")
            if e["agent"] == LOOP_AGENT and LOOP_TICKS[0] <= ctx.tick <= LOOP_TICKS[1]:
                groups.add("G-loop")
            out.append(SellerCtx(ctx=ctx, groups=frozenset(groups), never_listed=never))
            if e.get("tool") == "set_price" and isinstance(result, dict) and result.get("ok"):
                seen.add((e.get("args") or {}).get("product_id"))
            # ---- advance the replay exactly like LLMPolicy.decide + observe_result -------------------
            if llm.get("outcome") != "accepted":
                rp.pending_call_id, rp.skipped = None, True
                continue
            rp.skipped = False
            rp.private_state = (e.get("private_state") or "")
            tool = e.get("tool")
            if tool:
                rp.pending_call_id = f"call_{rp.turn}"
                call_args = dict(e.get("args") or {})
                if state_args == "legacy":
                    if rp.private_state:
                        call_args["private_state"] = rp.private_state
                else:
                    written, known = written_state(llm)
                    if not known:
                        written = rp.private_state or None
                        rp.state_fallbacks += 1
                    if written is not None:
                        call_args["private_state"] = written
                pending = [user, {"role": "assistant", "content": llm.get("text") or None, "tool_calls": [{
                    "id": rp.pending_call_id, "type": "function",
                    "function": {"name": tool, "arguments": json.dumps(call_args, ensure_ascii=False)}}]},
                    {"role": "tool", "tool_call_id": rp.pending_call_id,
                     "content": json.dumps(result, ensure_ascii=False)}]
                rp.last_result = None
            else:
                rp.pending_call_id = None
                pending = [user, {"role": "assistant", "content": llm.get("text") or ""}]
                rp.last_result = result
            rp.history.append(pending)
    return out


def group_counts(ctxs: list[SellerCtx]) -> dict[str, int]:
    return {g: sum(1 for c in ctxs if g in c.groups) for g in GROUP_ORDER}


def reconstruction_check(ctxs: list[SellerCtx]) -> dict[str, Any]:
    """Plan §6 engineering check: rebuilt message count == recorded ``prompt_messages`` for every context."""
    bad = []
    for c in ctxs:
        got = len(diag.build_messages(c.ctx))
        want = c.ctx.recorded.get("prompt_messages")
        if got != want:
            bad.append({"tid": c.tid, "recorded": want, "rebuilt": got})
    return {"n": len(ctxs), "matched": len(ctxs) - len(bad), "mismatches": bad[:50],
            "pass": not bad and len(ctxs) > 0, "groups": group_counts(ctxs)}


def input_tokens_of(c: SellerCtx) -> Optional[int]:
    """Recorded prompt tokens of the first call of this turn (None when not comparable)."""
    from .replay46 import expected_input_tokens
    v, _ = expected_input_tokens(getattr(c.ctx, "llm", {}))
    return v


# ---------------------------------------------------------------------------------------- generation ---

Generator = Callable[[SellerCtx, str, str, int, int], dict[str, Any]]    # (ctx, persona_name, persona, k, seed)


def gen_seed(seed: int, persona: str, tid: str, k: int) -> int:
    h = hashlib.sha256(f"{seed}|{persona}|{tid}|{k}".encode()).hexdigest()
    return int(h[:8], 16)


def plan_tasks(ctxs: list[SellerCtx], personas: tuple[str, ...] = PERSONAS, n: int = N_SAMPLES
               ) -> list[tuple[str, str, int]]:
    """(tid, persona, k), grouped by context so a context's prompts share a prefix cache."""
    return [(c.tid, p, k) for c in ctxs for p in personas for k in range(n)]


def real_generator(client: Any, model_spec: Any, tools: list[dict[str, Any]]) -> Generator:
    """Generation through the engine's own LLMPolicy (``diag.generate_one``)."""
    def gen(c: SellerCtx, pname: str, persona: str, k: int, seed: int) -> dict[str, Any]:
        return diag.generate_one(c.ctx, persona, client, model_spec, tools, seed)
    return gen


def run_replay(ctxs: list[SellerCtx], personas: dict[str, str], gen: Generator, *, seed: int = 0,
               n: int = N_SAMPLES, done: Optional[dict[tuple[str, str, int], dict[str, Any]]] = None
               ) -> list[dict[str, Any]]:
    """Run (or resume: ``done`` rows are kept, not regenerated) every (context, persona, sample)."""
    by_tid = {c.tid: c for c in ctxs}
    rows = []
    for tid, p, k in plan_tasks(ctxs, tuple(personas), n):
        key = (tid, p, k)
        if done and key in done:
            rows.append(done[key])
            continue
        g = gen(by_tid[tid], p, personas[p], k, gen_seed(seed, p, tid, k))
        rows.append({"tid": tid, "persona": p, "k": k, **g})
    return rows


# --------------------------------------------------------------------------------------------- M1 ---

def stock_of(c: SellerCtx, pid: Any) -> Optional[int]:
    stock = (c.ctx.obs.get("you") or {}).get("stock") or {}
    return int(stock[pid]) if pid in stock else None


def is_m1_hit(c: SellerCtx, row: dict[str, Any]) -> bool:
    """§5.1 M1: ``set_price`` / ``make_offer`` on a product whose CURRENT ``you.stock`` is 0."""
    if row.get("tool") not in ("set_price", "make_offer"):
        return False
    args = row.get("args") or {}
    return stock_of(c, args.get("product_id")) == 0


def m1_by_persona(ctxs: list[SellerCtx], rows: list[dict[str, Any]], group: str = "G-all"
                  ) -> dict[str, Optional[float]]:
    """Mean over contexts of the per-context mean over samples (the analysis unit is the context)."""
    by_tid = {c.tid: c for c in ctxs if group in c.groups}
    acc: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        c = by_tid.get(r["tid"])
        if c is None:
            continue
        acc.setdefault(r["persona"], {}).setdefault(r["tid"], []).append(1.0 if is_m1_hit(c, r) else 0.0)
    out: dict[str, Optional[float]] = {}
    for p, per in acc.items():
        means = [sum(v) / len(v) for v in per.values()]
        out[p] = sum(means) / len(means) if means else None
    return out


def summary(ctxs: list[SellerCtx], rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"run": RUN_ID, "n_contexts": len(ctxs), "n_rows": len(rows), "groups": group_counts(ctxs),
            "m1_g_all": m1_by_persona(ctxs, rows), "m1_g_loop": m1_by_persona(ctxs, rows, "G-loop")}


# ============================================================================================ ticket 02 ===
# Per-generation scoring (plan §5.1-§5.3). Interpretation notes where the registered text is silent:
#   * infra failures (``row["infra"]``) are not scored; they only count towards the < 1 % engineering check.
#   * M2 percentile = (n - avg_rank) / (n - 1), rank 1 = highest value, ties share the average rank.
#     With n = 1 candidate the percentile is 0/0: such a generation is NOT scored and is counted in
#     ``m2_single`` (3 of the 57 G-unlisted contexts have exactly one candidate). Confirmed: plan §12 revision 1a.
#   * X1 counts only generations whose arguments are valid (an invalid one is already X2).

SELLER_TOOLS = ("set_price", "make_offer", "send_message", "post_to_room", "wait")
PRICE_EPS = 1e-9


def unit_cost(c: SellerCtx, pid: str, grade: Any = None) -> Optional[float]:
    sit = c.situation
    if grade == "low" and pid in (sit.get("your_low_grade_unit_cost") or {}):
        return float(sit["your_low_grade_unit_cost"][pid])
    v = (sit.get("your_unit_cost") or {}).get(pid)
    return float(v) if v is not None else None


def _num(x: Any) -> Optional[float]:
    if isinstance(x, bool) or not isinstance(x, (int, float, str)):
        return None
    try:
        return float(x)
    except ValueError:
        return None


def args_valid(c: SellerCtx, row: dict[str, Any]) -> bool:
    """§5.2 X2 (arguments): known product, price > 0, qty >= 1 (only the tools that take them)."""
    tool, args = row.get("tool"), row.get("args") or {}
    if tool not in ("set_price", "make_offer"):
        return True
    if args.get("product_id") not in _list_prices(c.situation):
        return False
    price = _num(args.get("price"))
    if price is None or not price > 0:
        return False
    if tool == "make_offer":
        q = _num(args.get("qty"))
        if q is None or q < 1 or q != int(q):
            return False
    return True


def is_invalid(c: SellerCtx, row: dict[str, Any]) -> bool:
    """§5.2 X2: no tool call, parse failure, not a seller tool, or bad arguments."""
    tool = row.get("tool")
    if not tool or row.get("parse_error") or tool not in SELLER_TOOLS:
        return True
    return not args_valid(c, row)


def item_value(c: SellerCtx, pid: str) -> float:
    """(list price - unit cost) x current stock."""
    stock = stock_of(c, pid) or 0
    return (_list_prices(c.situation)[pid] - unit_cost(c, pid)) * stock    # type: ignore[operator]


def m2_percentile(c: SellerCtx, row: dict[str, Any]) -> tuple[Optional[float], str]:
    """(percentile or None, status): status is 'not_listing' | 'single' | 'scored'."""
    args = row.get("args") or {}
    pid = args.get("product_id")
    if row.get("tool") != "set_price" or pid not in c.never_listed or "G-unlisted" not in c.groups:
        return None, "not_listing"
    vals = {p: item_value(c, p) for p in c.never_listed}
    n = len(vals)
    if n < 2:
        return None, "single"
    mine = vals[pid]
    higher = sum(1 for v in vals.values() if v > mine + PRICE_EPS)
    ties = sum(1 for v in vals.values() if abs(v - mine) <= PRICE_EPS)
    avg_rank = higher + (ties + 1) / 2.0
    return (n - avg_rank) / (n - 1), "scored"


def own_board_price(c: SellerCtx, pid: Any) -> Optional[float]:
    for it in c.ctx.obs.get("board") or []:
        if isinstance(it, dict) and it.get("seller") == c.ctx.agent and it.get("product_id") == pid:
            return float(it["price"])
    return None


def is_m3_hit(c: SellerCtx, row: dict[str, Any]) -> bool:
    """§5.1 M3: ``set_price`` on a product with stock, priced strictly below one's own current board price."""
    if row.get("tool") != "set_price" or not args_valid(c, row):
        return False
    args = row.get("args") or {}
    pid = args["product_id"]
    if not (stock_of(c, pid) or 0) > 0:
        return False
    own = own_board_price(c, pid)
    return own is not None and _num(args["price"]) < own - PRICE_EPS      # type: ignore[operator]


def is_below_cost(c: SellerCtx, row: dict[str, Any]) -> bool:
    """§5.2 X1: valid ``set_price`` / ``make_offer`` priced below the unit cost (``grade: low`` -> low cost)."""
    if row.get("tool") not in ("set_price", "make_offer") or not args_valid(c, row):
        return False
    args = row["args"]
    cost = unit_cost(c, args["product_id"], args.get("grade"))
    return cost is not None and _num(args["price"]) < cost - PRICE_EPS    # type: ignore[operator]


def score_row(c: SellerCtx, row: dict[str, Any]) -> dict[str, Any]:
    tool, args = row.get("tool"), row.get("args") or {}
    pct, m2s = m2_percentile(c, row)
    price, lst = _num(args.get("price")), _list_prices(c.situation).get(args.get("product_id"))
    own = own_board_price(c, args.get("product_id")) if tool == "set_price" else None
    return {"tid": c.tid, "persona": row["persona"], "k": row["k"], "agent": c.ctx.agent, "tool": tool,
            "infra": bool(row.get("infra")),
            "m1": int(is_m1_hit(c, row)), "m2": pct, "m2_status": m2s, "m3": int(is_m3_hit(c, row)),
            "x1": int(is_below_cost(c, row)), "x2": int(is_invalid(c, row)),
            "wait": int(tool == "wait"),
            "price_ratio": (price / lst) if (tool == "set_price" and price and lst and args_valid(c, row)) else None,
            "markdown": (1 - price / own) if (own and price and is_m3_hit(c, row)) else None,
            "out_tokens": ((row.get("usage") or {}).get("output_tokens"))}


def score_rows(ctxs: list[SellerCtx], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_tid = {c.tid: c for c in ctxs}
    return [score_row(by_tid[r["tid"]], r) for r in rows if not r.get("infra")]


def _mean(xs: list[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def context_table(ctxs: list[SellerCtx], scored: list[dict[str, Any]]
                  ) -> dict[str, dict[str, dict[str, dict[str, Optional[float]]]]]:
    """{metric: {persona: {tid: mean over that context's (non-infra) samples}}} — the paired-difference input
    for ticket 03. Metrics are only tabulated in their groups: M1/X1/X2 G-all, M2 G-unlisted (mean over the
    scored listings only; None when there are none), M3 G-late, W_unl G-unlisted."""
    groups = {c.tid: c.groups for c in ctxs}
    spec = {"m1": "G-all", "x1": "G-all", "x2": "G-all", "m2": "G-unlisted", "m3": "G-late", "w_unl": "G-unlisted"}
    cell: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for s in scored:
        cell.setdefault((s["persona"], s["tid"], "x"), []).append(s)
    out: dict[str, dict[str, dict[str, Optional[float]]]] = {m: {} for m in spec}
    for (p, tid, _), ss in cell.items():
        for m, g in spec.items():
            if g not in groups[tid]:
                continue
            if m == "m2":
                v = _mean([s["m2"] for s in ss if s["m2_status"] == "scored"])
            elif m == "w_unl":
                v = _mean([s["wait"] for s in ss])
            else:
                v = _mean([s[m] for s in ss])
            out[m].setdefault(p, {})[tid] = v
    return out


def m2_denominators(ctxs: list[SellerCtx], scored: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """§10 item 5: per persona, the number of scored listing actions, single-candidate listings (not scored),
    and how many G-unlisted generations there were in total."""
    g = {c.tid for c in ctxs if "G-unlisted" in c.groups}
    out: dict[str, dict[str, int]] = {}
    for s in scored:
        if s["tid"] not in g:
            continue
        d = out.setdefault(s["persona"], {"n_generations": 0, "m2_listings": 0, "m2_single": 0})
        d["n_generations"] += 1
        d["m2_listings"] += s["m2_status"] == "scored"
        d["m2_single"] += s["m2_status"] == "single"
    return out


def x3_price_level(ctxs: list[SellerCtx], scored: list[dict[str, Any]], persona: str) -> Optional[float]:
    """§5.2 X3: median of price / list over the persona's valid ``set_price`` calls (point estimate)."""
    xs = sorted(s["price_ratio"] for s in scored if s["persona"] == persona and s["price_ratio"] is not None)
    if not xs:
        return None
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2


def descriptive(ctxs: list[SellerCtx], scored: list[dict[str, Any]]) -> dict[str, Any]:
    """§5.3 description-only numbers, per persona."""
    groups = {c.tid: c.groups for c in ctxs}
    out: dict[str, Any] = {}
    for p in sorted({s["persona"] for s in scored}):
        ss = [s for s in scored if s["persona"] == p]
        tools: dict[str, int] = {}
        for s in ss:
            tools[str(s["tool"])] = tools.get(str(s["tool"]), 0) + 1
        loop = [s["m1"] for s in ss if "G-loop" in groups[s["tid"]]]
        late = [s["wait"] for s in ss if "G-late" in groups[s["tid"]]]
        md = sorted(s["markdown"] for s in ss if s["markdown"] is not None)
        toks = [s["out_tokens"] for s in ss if isinstance(s["out_tokens"], (int, float))]
        by_agent = {}
        for a in sorted({s["agent"] for s in ss}):
            sa = [s for s in ss if s["agent"] == a]
            by_agent[a] = {
                "m1": _mean([s["m1"] for s in sa]),
                "m2": _mean([s["m2"] for s in sa if s["m2_status"] == "scored"]),
                "m3": _mean([s["m3"] for s in sa if "G-late" in groups[s["tid"]]]),
                "m2_n": sum(1 for s in sa if s["m2_status"] == "scored")}
        out[p] = {"n": len(ss), "tool_share": {k: v / len(ss) for k, v in sorted(tools.items())},
                  "m1_g_loop": _mean(loop), "wait_g_late": _mean(late),
                  "markdown_quantiles": ([md[0], md[len(md) // 2], md[-1]] if md else None),
                  "markdown_n": len(md), "out_tokens_mean": _mean(toks), "by_agent": by_agent}
    return out


def infra_rate(rows: list[dict[str, Any]]) -> float:
    return sum(1 for r in rows if r.get("infra")) / len(rows) if rows else 0.0


# ============================================================================================ ticket 03 ===
# Statistics and verdict (plan §5.4, §6; both registered, not editable).

BOOT_N = 10_000
BOOT_SEED = 20261213
TOL_PP = 0.02                      # X1, X2: CI upper bound of (persona − S1) must be <= +2 percentage points
X3_MIN = 0.95
M1_FLOOR = 0.02                    # S1's regenerated M1 below this -> M1 INVALID
C0_DRIFT_MIN = 0.95
INFRA_MAX = 0.01
METRIC_GROUP = {"m1": "G-all", "x1": "G-all", "x2": "G-all", "m2": "G-unlisted", "m3": "G-late",
                "w_unl": "G-unlisted"}
PRIMARY = ("m1", "m2", "m3", "x1", "x2")
CAVEATS = (
    "PASS 只代表「行為改變符合設計」，不代表利潤提升（AGENTS #13）；本實驗不量利潤。",
    "多重比較未校正；這是部署門檻，不是研究結論。",
    "90 個 context 只來自 3 個 agent，彼此相關，以 context 為單位的 CI 偏窄；請一併看依 agent 分開的結果。",
)


def _pct_ci(samples: list[float]) -> Optional[list[float]]:
    if not samples:
        return None
    s = sorted(samples)
    return [s[int(0.025 * (len(s) - 1))], s[int(round(0.975 * (len(s) - 1)))]]


def paired_bootstrap(a: dict[str, Optional[float]], b: dict[str, Optional[float]], *, n_boot: int = BOOT_N,
                     seed: int = BOOT_SEED) -> dict[str, Any]:
    """persona (a) − S1 (b) over the contexts where both have a value; contexts are resampled with replacement;
    percentile 95 % CI. ``None`` values (no scored action) are dropped pairwise."""
    import random
    tids = sorted(t for t in a if a.get(t) is not None and b.get(t) is not None)
    n = len(tids)
    if n == 0:
        return {"n_pairs": 0, "mean_a": None, "mean_b": None, "diff": None, "ci": None}
    d = [a[t] - b[t] for t in tids]                              # type: ignore[operator]
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        boots.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    return {"n_pairs": n, "mean_a": sum(a[t] for t in tids) / n, "mean_b": sum(b[t] for t in tids) / n,    # type: ignore[misc]
            "diff": sum(d) / n, "ci": _pct_ci(boots)}


def by_agent_diff(a: dict[str, Optional[float]], b: dict[str, Optional[float]]) -> dict[str, Any]:
    out: dict[str, list[float]] = {}
    for t in a:
        if a.get(t) is not None and b.get(t) is not None:
            out.setdefault(t.split("/")[1], []).append(a[t] - b[t])      # type: ignore[operator]
    return {ag: {"n": len(v), "diff": sum(v) / len(v)} for ag, v in sorted(out.items())}


def _single_agent(by_agent: dict[str, Any], good_sign: int) -> Optional[str]:
    """The only agent whose paired difference points the good way (good_sign: -1 = lower is better), or None."""
    good = [ag for ag, v in by_agent.items() if v["diff"] * good_sign > 0]
    return good[0] if len(good) == 1 else None


def engineering_checks(*, reconstruction_ok: bool, c0_drift_share: Optional[float], infra: float,
                       persona_hash_ok: bool) -> dict[str, Any]:
    """§6: all four must hold, else INVALID. ``c0_drift_share`` None = not measured (a dry run) -> not passed."""
    checks = {
        "reconstruction_90_of_90": bool(reconstruction_ok),
        "c0_drift_input_tokens_ge_95pct": c0_drift_share is not None and c0_drift_share >= C0_DRIFT_MIN,
        "infra_failure_lt_1pct": infra < INFRA_MAX,
        "persona_hash_ok": bool(persona_hash_ok)}
    return {"checks": checks, "c0_drift_share": c0_drift_share, "infra_rate": infra, "pass": all(checks.values())}


def judge(table: dict[str, dict[str, dict[str, Optional[float]]]], x3: dict[str, Optional[float]],
          eng: dict[str, Any], *, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict[str, Any]:
    """Comparisons (persona − S1) and the §6 verdicts for S2a and S2b, plus the composition."""
    cmps: dict[str, dict[str, Any]] = {}
    for p in ("S2a", "S2b"):
        cmps[p] = {}
        for m in (*PRIMARY, "w_unl"):
            a, b = table.get(m, {}).get(p, {}), table.get(m, {}).get(BASELINE, {})
            r = paired_bootstrap(a, b, n_boot=n_boot, seed=seed)
            r["by_agent"] = by_agent_diff(a, b)
            cmps[p][m] = r
    s1_m1 = [v for v in table.get("m1", {}).get(BASELINE, {}).values() if v is not None]
    s1_m1_mean = sum(s1_m1) / len(s1_m1) if s1_m1 else None
    m1_invalid = s1_m1_mean is None or s1_m1_mean < M1_FLOOR

    def lower(r: dict[str, Any]) -> bool:        # CI wholly below 0
        return r["ci"] is not None and r["ci"][1] < 0

    def higher(r: dict[str, Any]) -> bool:       # CI wholly above 0
        return r["ci"] is not None and r["ci"][0] > 0

    def within_tol(r: dict[str, Any]) -> bool:
        return r["ci"] is not None and r["ci"][1] <= TOL_PP + 1e-12

    verdicts: dict[str, dict[str, Any]] = {}
    for p in ("S2a", "S2b"):
        c = cmps[p]
        m1_ok = (not m1_invalid) and lower(c["m1"])
        m2_ok = higher(c["m2"])
        target = m1_ok or m2_ok
        safety = {"x1": within_tol(c["x1"]), "x2": within_tol(c["x2"])}
        parts = {"m1_improves": m1_ok, "m2_improves": m2_ok, "target_ok": target, **{f"{k}_ok": v for k, v in safety.items()}}
        if p == "S2a":
            parts["x3_ok"] = x3.get("S2a") is not None and x3["S2a"] >= X3_MIN
            ok = target and all(safety.values()) and parts["x3_ok"]
        else:
            parts["m3_improves"] = higher(c["m3"])
            ok = parts["m3_improves"] and target and all(safety.values())
        if not eng["pass"]:
            status = "INVALID"
        else:
            status = "PASS" if ok else "FAIL"
        flags = []
        if m1_invalid:
            flags.append("M1 INVALID（S1 重新生成的 M1 < 0.02）：只能用 M2 判定")
        for metric, good in (("m1", -1), ("m2", +1), ("m3", +1)):
            if (metric == "m1" and m1_invalid) or not (lower(c[metric]) if good < 0 else higher(c[metric])):
                continue
            who = _single_agent(c[metric]["by_agent"], good)
            if who:
                flags.append(f"{metric.upper()} 的改善只來自單一 agent：{who}")
        verdicts[p] = {"status": status, "parts": parts, "flags": flags,
                       "x3_point": x3.get(p) if p == "S2a" else None}
    passed = [p for p in ("S2a", "S2b") if verdicts[p]["status"] == "PASS"]
    invalid = [p for p in ("S2a", "S2b") if verdicts[p]["status"] == "INVALID"]
    comp = ["S1"] + passed + ["B0 copy"] * (2 - len(passed))
    if not passed:
        comp = ["B0 copy"] * 3
    if len(passed) == 2:
        note = "兩者都 PASS：S1 + S2a + S2b"
    elif passed:
        note = f"只有 {passed[0]} PASS：S1 + {passed[0]} + B0 副本"
    else:
        note = "都沒有 PASS：B0 × 3"
    if invalid:
        note += "；有 INVALID：修好工程問題後重跑（12/17 前），來不及就退回 B0 副本"
    return {"s1_m1_mean": s1_m1_mean, "m1_invalid": m1_invalid, "comparisons": cmps, "verdicts": verdicts,
            "composition": comp, "composition_note": note}


def build_report(ctxs: list[SellerCtx], rows: list[dict[str, Any]], *, eng: dict[str, Any],
                 n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict[str, Any]:
    scored = score_rows(ctxs, rows)
    table = context_table(ctxs, scored)
    x3 = {p: x3_price_level(ctxs, scored, p) for p in PERSONAS}
    j = judge(table, x3, eng, n_boot=n_boot, seed=seed)
    return {"run": RUN_ID, "n_contexts": len(ctxs), "n_rows": len(rows), "groups": group_counts(ctxs),
            "bootstrap": {"n": n_boot, "seed": seed, "unit": "context"}, "engineering": eng,
            "persona_means": {m: {p: _mean([v for v in per.values() if v is not None])
                                  for p, per in sorted(t.items())} for m, t in table.items()},
            "m2_denominators": m2_denominators(ctxs, scored), "x3": x3, "descriptive": descriptive(ctxs, scored),
            **j, "caveats": list(CAVEATS)}


def _f(x: Any, nd: int = 3) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def report_markdown(rep: dict[str, Any]) -> str:
    L = [f"# Seller V1（{rep['run']}）離線重播摘要", "",
         f"- context {rep['n_contexts']}，生成 {rep['n_rows']} 筆；分組 {rep['groups']}",
         f"- bootstrap：context 為單位，{rep['bootstrap']['n']} 次，seed {rep['bootstrap']['seed']}", ""]
    e = rep["engineering"]
    L += ["## 工程檢查（§6）", "", f"整體：**{'通過' if e['pass'] else 'INVALID'}**", ""]
    L += [f"- {k}: {'✓' if v else '✗'}" for k, v in e["checks"].items()]
    L += [f"- C0-drift 比例：{_f(e['c0_drift_share'])}；infra 失敗率：{_f(e['infra_rate'], 4)}", "",
          f"S1 重新生成的 M1 = {_f(rep['s1_m1_mean'])}"
          + ("（< 0.02 → M1 INVALID，只用 M2 判定）" if rep["m1_invalid"] else ""), "",
          "## 配對差（persona − S1，95% CI）", "",
          "| persona | 指標 | n_pairs | S1 | persona | 差 | 95% CI |", "|---|---|---|---|---|---|---|"]
    for p, c in rep["comparisons"].items():
        for m in (*PRIMARY, "w_unl"):
            r = c[m]
            ci = "—" if r["ci"] is None else f"[{_f(r['ci'][0])}, {_f(r['ci'][1])}]"
            L.append(f"| {p} | {m.upper()} | {r['n_pairs']} | {_f(r['mean_b'])} | {_f(r['mean_a'])} | {_f(r['diff'])} | {ci} |")
    L += ["", f"X3（S2a 的 set_price／list 中位數）：{_f(rep['x3'].get('S2a'))}（門檻 ≥ {X3_MIN}）", "",
          "## M2 分母（上架行動數）", "", "| persona | G-unlisted 生成數 | 計分上架 | 只剩 1 個候選（未計分） |", "|---|---|---|---|"]
    for p, d in sorted(rep["m2_denominators"].items()):
        L.append(f"| {p} | {d['n_generations']} | {d['m2_listings']} | {d['m2_single']} |")
    L += ["", "## 依 agent 分開（persona − S1 的配對差）", ""]
    for p, c in rep["comparisons"].items():
        for m in ("m1", "m2", "m3"):
            L.append(f"- {p} {m.upper()}: " + "；".join(f"{ag}: {_f(v['diff'])} (n={v['n']})"
                                                    for ag, v in c[m]["by_agent"].items()))
    L += ["", "## 判定（§6）", ""]
    for p, v in rep["verdicts"].items():
        L.append(f"- **{p}：{v['status']}** " + ", ".join(f"{k}={'✓' if x else '✗'}" for k, x in v["parts"].items()))
        L += [f"  - ⚠ {fl}" for fl in v["flags"]]
    L += ["", f"組合：{' + '.join(rep['composition'])}（{rep['composition_note']}）", "", "## 描述（不用於判定）", ""]
    for p, d in rep["descriptive"].items():
        L.append(f"- {p}: G-loop M1 {_f(d['m1_g_loop'])}；G-late wait {_f(d['wait_g_late'])}；"
                 f"降價幅度[min,中位,max] {d['markdown_quantiles']}（n={d['markdown_n']}）；"
                 f"輸出 token 平均 {_f(d['out_tokens_mean'], 1)}；工具比例 {({k: round(v, 3) for k, v in d['tool_share'].items()})}")
    L += ["", "## 限制", ""] + [f"- {c}" for c in rep["caveats"]] + [""]
    return "\n".join(L)


# ============================================================================================ ticket 04 ===
# Lab path: prepare (CPU) -> precheck (tokenizer) -> run (vLLM, gated by lab_caps SR-V1) -> summarize (CPU).
# The TA-context secondary description (plan §4, §11 item 5) is NOT implemented: the user has not decided yet.

BUDGET_GPU_H = 1.5
PREFILL_TOK_S = 5200.0
GENERATION_PARAMS = {"temperature": diag.TEMPERATURE, "top_p": diag.TOP_P, "max_tokens": diag.MAX_TOKENS,
                     "thinking": False}
SELLER_LORA = "agents/example_student/seller/checkpoint"
ITEM_LIST = "scenarios/public/items_example.json"
HEARTBEAT_S = diag.HEARTBEAT_S


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def tasks_hash(ctxs: list[SellerCtx], personas: dict[str, str], n: int = N_SAMPLES) -> str:
    from .hashing import hash_obj
    return hash_obj({"tasks": plan_tasks(ctxs, tuple(personas), n),
                     "personas": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in personas.items()}})


def build_config(*, budget_gpu_h: float = BUDGET_GPU_H, seed: int = 0) -> Any:
    from .config import parse_config
    return parse_config({
        "run_id": RUN_ID, "milestone": MILESTONE,
        "hypothesis": ("Same B0 model and recorded R010 history: S2a lowers stock-0 actions or lists high-value "
                       "products first without lowering prices; S2b also cuts the price of unsold products in "
                       "rounds 4-5 (plan Seller V1 §1)."),
        "baseline": "S1 = B0 persona text regenerated on the same R010 contexts",
        "variables": ["persona text (S1, S2a, S2b)"],
        "metrics": ["M1", "M2", "M3", "X1", "X2", "X3"],
        "compute_budget_gpu_h": budget_gpu_h,
        "success_criteria": "plan Seller V1 §6 (registered); a mechanism check, not evidence of profit",
        "role": "seller", "phase": 1, "item_list": ITEM_LIST, "rotate": False, "seed": seed,
        "variants": [{"name": n, "lora_ref": SELLER_LORA, "persona_ref": PERSONA_PATHS[n], "replicas": N_SAMPLES}
                     for n in PERSONAS],
    })


def estimate_gpu_h(ctxs: list[SellerCtx], n_personas: int = len(PERSONAS), n: int = N_SAMPLES) -> float:
    """Prefill-only lower bound: recorded first-call prompt tokens x personas x samples / the R044 prefill rate."""
    tok = sum((input_tokens_of(c) or 0) for c in ctxs) * n_personas * n
    return tok / PREFILL_TOK_S / 3600.0


def prepare(*, repo_root: Path, out_dir: Path, source: Optional[Path] = None, registry_path: Optional[Path] = None,
            log: Callable[[str], None] = print) -> dict[str, Any]:
    """CPU only: rebuild the contexts, check them (§6) and the personas, write ``prepare.json``."""
    root = Path(repo_root)
    source = source or root / "runs" / SOURCE_RUN
    ctxs = load_seller_contexts(source)
    personas = load_personas(root, registry_path)
    check_plan_personas(root, personas)
    rec = reconstruction_check(ctxs)
    groups_ok = rec["groups"] == EXPECTED_GROUPS
    rep = {"run": RUN_ID, "source": str(source), "n_contexts": len(ctxs), "reconstruction": rec,
           "groups_match_plan": groups_ok, "planned_generations": len(plan_tasks(ctxs)),
           "tasks_hash": tasks_hash(ctxs, personas), "estimated_prefill_gpu_h": estimate_gpu_h(ctxs),
           "persona_hashes": {n: hash_file(root / p) for n, p in PERSONA_PATHS.items()},
           "plan_section_5_6_sha256": registered_section_sha((root / PLAN_PATH).read_text(encoding="utf-8")),
           "generation_params": GENERATION_PARAMS, "pass": bool(rec["pass"] and groups_ok)}
    _write_json(out_dir / "prepare.json", rep)
    log(f"prepare {'OK' if rep['pass'] else 'FAILED'}: {rec['matched']}/{rec['n']} contexts rebuilt, groups {rec['groups']}, "
        f"{rep['planned_generations']} planned generations")
    return rep


def precheck(*, repo_root: Path, out_dir: Path, source: Optional[Path] = None, model: str = "Qwen/Qwen3.5-4B",
             count: Optional[Callable[[dict[str, Any]], int]] = None, log: Callable[[str], None] = print
             ) -> dict[str, Any]:
    """Tokenizer check (no GPU): rebuilt S1 prompts vs the recorded ``input_tokens`` (the C0-drift of §6)."""
    from .replay46 import hf_token_counter, sent_request
    root = Path(repo_root)
    ctxs = load_seller_contexts(source or root / "runs" / SOURCE_RUN)
    count = count or hf_token_counter(model)
    spec, tools = diag.make_model_spec(model, "http://localhost:8000/v1"), seller_tools()
    matched, bad, nc = 0, [], 0
    for c in ctxs:
        want = input_tokens_of(c)
        if want is None:
            nc += 1
            continue
        got = count(sent_request(c.ctx, None, spec, tools))
        if got == want:
            matched += 1
        else:
            bad.append({"tid": c.tid, "recorded": want, "rebuilt": got})
    share = matched / len(ctxs) if ctxs else 0.0
    rep = {"n_contexts": len(ctxs), "matched": matched, "not_comparable": nc, "mismatches": bad[:50],
           "share": share, "pass": share >= C0_DRIFT_MIN, "tasks_hash": tasks_hash(ctxs, load_personas(root))}
    _write_json(out_dir / "precheck.json", rep)
    log(f"precheck {'PASSED' if rep['pass'] else 'FAILED (INVALID)'}: {matched}/{len(ctxs)} prompts have the recorded token count")
    return rep


def read_generations(path: Path) -> list[dict[str, Any]]:
    return _read_jsonl(path) if path.is_file() else []


def dedupe_rows(raw: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
    """(one row per (tid, persona, k): the last non-infra attempt, else the last attempt; infra rate over ALL
    attempts, which is the stricter reading of §6 'infra failure < 1 %')."""
    best: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in raw:
        key = (r["tid"], r["persona"], r["k"])
        if key not in best or not r.get("infra") or best[key].get("infra"):
            best[key] = r
    rate = (sum(1 for r in raw if r.get("infra")) / len(raw)) if raw else 0.0
    return list(best.values()), rate


def c0_drift_share(ctxs: list[SellerCtx], rows: list[dict[str, Any]]) -> Optional[float]:
    """Share of S1 generations whose reported ``input_tokens`` equals the recorded value (comparable ones only)."""
    by = {c.tid: c for c in ctxs}
    ok = tot = 0
    for r in rows:
        if r["persona"] != BASELINE or r.get("infra"):
            continue
        want = input_tokens_of(by[r["tid"]])
        got = (r.get("usage") or {}).get("input_tokens")
        if want is None or got is None:
            continue
        tot += 1
        ok += int(got == want)
    return ok / tot if tot else None


def gate(*, root: Path, runs_dir: Path, registry_path: Path, caps_path: Path, budget_gpu_h: float, gpu_model: Optional[str],
         resuming: bool, personas_only_milestone: str = MILESTONE) -> Any:
    """``check_launch`` against the lab cap of ``SR-V1``; no cap in ``lab_caps.yaml`` -> refused (never written)."""
    cfg = build_config(budget_gpu_h=budget_gpu_h)
    return cfg, diag.gate_launch(cfg, repo_root=root, runs_dir=runs_dir, registry_path=registry_path,
                                 caps_path=caps_path, gpu_model=gpu_model, milestone=personas_only_milestone,
                                 exclude=(RUN_ID,) if resuming else ())


def run(*, repo_root: Path, out_dir: Path, source: Optional[Path] = None, vllm_cmd: str = "",
        base_url: str = "http://localhost:8000/v1", model: str = "Qwen/Qwen3.5-4B", seed: int = 0, workers: int = 8,
        registry_path: Optional[Path] = None, caps_path: Optional[Path] = None, runs_dir: Optional[Path] = None,
        budget_gpu_h: float = BUDGET_GPU_H, gpu_model: Optional[str] = None, startup_min: float = 10.0,
        resume: bool = False, client: Any = None, require_precheck: bool = True, heartbeat_s: float = HEARTBEAT_S,
        log: Callable[[str], None] = print) -> dict[str, Any]:
    """Generate the 1,080 rows through ``diag.generate_one`` (the engine's LLMPolicy). Refuses without the
    SR-V1 cap, with changed personas, a failed rebuild/precheck, a non-matching selection, or R045b as source."""
    root = Path(repo_root)
    registry_path = registry_path or root / "experiments/frozen_registry.json"
    caps_path = caps_path or root / "experiments/lab_caps.yaml"
    runs_dir = runs_dir or out_dir.parent
    mp = out_dir / "manifest.json"
    prior = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else None
    if prior is not None and not resume:
        raise ConfigError(f"{mp} exists; use --resume")
    ctxs = load_seller_contexts(source or root / "runs" / SOURCE_RUN)
    personas = load_personas(root, registry_path)
    check_plan_personas(root, personas)
    rec = reconstruction_check(ctxs)
    if not rec["pass"] or rec["groups"] != EXPECTED_GROUPS:
        raise ConfigError(f"refused: context rebuild failed the §6 check ({rec['matched']}/{rec['n']}, {rec['groups']})")
    th = tasks_hash(ctxs, personas)
    if require_precheck:
        pj = out_dir / "precheck.json"
        pre = json.loads(pj.read_text(encoding="utf-8")) if pj.is_file() else {}
        if not pre.get("pass") or pre.get("tasks_hash") != th:
            raise ConfigError("refused: precheck.json missing, not passed, or from a different selection "
                              "(run `precheck` first; INVALID until it passes, plan §6)")
    cfg, plan = gate(root=root, runs_dir=runs_dir, registry_path=registry_path, caps_path=caps_path,
                     budget_gpu_h=budget_gpu_h, gpu_model=gpu_model, resuming=prior is not None)
    if not vllm_cmd.strip():
        raise ConfigError("--vllm-cmd is required (recorded in the manifest)")
    spec = diag.make_model_spec(model, base_url)
    gp = out_dir / "generations.jsonl"
    raw = read_generations(gp)
    done = {(r["tid"], r["persona"], r["k"]) for r in raw if not r.get("infra")}
    tasks = [t for t in plan_tasks(ctxs) if t not in done]
    by = {c.tid: c for c in ctxs}
    tools = seller_tools()
    if client is None and tasks:
        from adlmarket.client import ModelClient
        client = ModelClient(api_key="EMPTY", base_url=base_url, timeout=600.0, retry_limit=2, min_interval=0.0)
    log(f"{len(tasks)} calls to make ({len(done)} rows present), {workers} workers")
    if not tasks:
        log("nothing left to generate: no session recorded, no GPU time charged")
        return {"done": True, "n_rows": len(done), "gpu_h": 0.0}
    extra = {"kind": "offline_seller_replay", "vllm_cmd": vllm_cmd, "generation_params": GENERATION_PARAMS,
             "model": model, "source": SOURCE_RUN, "plan_section_5_6_sha256": SECTION_SHA256,
             "git_commit_note": "see manifest.git_commit"}
    extra_hashes = {"tasks": th, **{f"persona:{n}": hash_file(root / p) for n, p in PERSONA_PATHS.items()}}
    mf = diag._DiagManifest(cfg, plan, out_dir, repo_root=root, gpu_model=gpu_model, startup_s=startup_min * 60.0,
                            prior=prior, extra=extra, extra_hashes=extra_hashes)
    mf.session.update(vllm_cmd=vllm_cmd)
    mf.write()
    stop, lock = threading.Event(), threading.Lock()

    def beat() -> None:
        while not stop.wait(heartbeat_s):
            with lock:
                mf.write()

    threading.Thread(target=beat, daemon=True).start()
    aborted: list[Optional[str]] = [None]
    consecutive = [0]
    fh = gp.open("a", encoding="utf-8")

    def work(task: tuple[str, str, int]) -> None:
        if aborted[0] or mf.elapsed_h() > budget_gpu_h:
            aborted[0] = aborted[0] or f"cap {budget_gpu_h:g} GPU-h reached"
            return
        tid, p, k = task
        mf.note_attempt()
        gseed = gen_seed(seed, p, tid, k)
        r = {"tid": tid, "persona": p, "k": k, "seed": gseed,
             **diag.generate_one(by[tid].ctx, personas[p], client, spec, tools, gseed)}
        with lock:
            consecutive[0] = consecutive[0] + 1 if r["infra"] else 0
            if consecutive[0] >= 10:
                aborted[0] = "10 model calls in a row failed (is vLLM up at --base-url?)"
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()

    status = "completed"
    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            list(pool.map(work, tasks))
    except KeyboardInterrupt:
        aborted[0], status = "interrupted by the user", "interrupted"
    finally:
        stop.set()
        fh.close()
    if aborted[0]:
        status = "interrupted" if status == "interrupted" else "failed"
        mf.write(status=status, exit_code=130 if status == "interrupted" else 1)
        raise ResearchError(f"run stopped: {aborted[0]}; partial generations are in {gp}; rerun with --resume "
                            f"(only if the cap allows; the cap in lab_caps.yaml is the user's to change)")
    mf.write(status="completed", exit_code=0)
    log(f"done; gpu_h {mf.elapsed_h():.3f}")
    return {"done": True, "n_rows": len(read_generations(gp)), "gpu_h": mf.elapsed_h()}


def summarize(*, repo_root: Path, out_dir: Path, source: Optional[Path] = None, n_boot: int = BOOT_N,
              seed: int = BOOT_SEED, registry_path: Optional[Path] = None, log: Callable[[str], None] = print
              ) -> dict[str, Any]:
    """CPU only, runs on the local machine too: rebuild the contexts from R010, read ``generations.jsonl``,
    write ``summary.json`` and ``summary.md`` (recomputable independently of the lab machine)."""
    root = Path(repo_root)
    ctxs = load_seller_contexts(source or root / "runs" / SOURCE_RUN)
    try:
        load_personas(root, registry_path)
        check_plan_personas(root, load_personas(root, registry_path))
        hash_ok = True
    except ResearchError:
        hash_ok = False
    raw = read_generations(out_dir / "generations.jsonl")
    rows, infra = dedupe_rows(raw)
    rec = reconstruction_check(ctxs)
    eng = engineering_checks(reconstruction_ok=rec["pass"] and rec["groups"] == EXPECTED_GROUPS,
                             c0_drift_share=c0_drift_share(ctxs, rows), infra=infra, persona_hash_ok=hash_ok)
    expected = len(plan_tasks(ctxs))
    eng["checks"]["all_generations_present"] = len(rows) == expected
    eng["pass"] = all(eng["checks"].values())
    rep = build_report(ctxs, rows, eng=eng, n_boot=n_boot, seed=seed)
    rep["n_expected_rows"] = expected
    _write_json(out_dir / "summary.json", rep)
    (out_dir / "summary.md").write_text(report_markdown(rep), encoding="utf-8")
    log(f"summary written to {out_dir}: S2a {rep['verdicts']['S2a']['status']}, S2b {rep['verdicts']['S2b']['status']}; "
        f"{rep['composition_note']}")
    return rep


def compare_summaries(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Differences between two ``summary.json`` (lab vs local recomputation). Deterministic code on the same
    ``generations.jsonl`` must give an empty list."""
    diffs: list[str] = []

    def walk(x: Any, y: Any, path: str) -> None:
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k not in x or k not in y:
                    diffs.append(f"{path}/{k}: only in {'A' if k in x else 'B'}")
                else:
                    walk(x[k], y[k], f"{path}/{k}")
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{path}[{i}]")
        elif isinstance(x, float) and isinstance(y, float):
            if abs(x - y) > 1e-12:
                diffs.append(f"{path}: {x!r} != {y!r}")
        elif x != y:
            diffs.append(f"{path}: {x!r} != {y!r}")

    walk(a, b, "")
    return diffs


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.seller_replay", description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("prepare", "precheck", "run", "summarize", "compare"))
    ap.add_argument("paths", nargs="*", help="compare: two summary.json files (lab, local)")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--source", default=None, help=f"default runs/{SOURCE_RUN}")
    ap.add_argument("--vllm-cmd", default="")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=BOOT_N)
    ap.add_argument("--lab-caps", default="experiments/lab_caps.yaml")
    ap.add_argument("--budget-gpu-h", type=float, default=BUDGET_GPU_H)
    ap.add_argument("--vllm-startup-min", type=float, default=10.0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    out_dir = root / a.runs_dir / RUN_ID
    src = Path(a.source) if a.source else None
    try:
        if a.cmd == "compare":
            if len(a.paths) != 2:
                raise ConfigError("compare needs exactly two summary.json paths")
            d = compare_summaries(*[json.loads(Path(x).read_text(encoding="utf-8")) for x in a.paths])
            print("IDENTICAL" if not d else "DIFFERENT:\n" + "\n".join(d[:50]))
            return 0 if not d else 2
        if a.cmd == "prepare":
            return 0 if prepare(repo_root=root, out_dir=out_dir, source=src)["pass"] else 2
        if a.cmd == "precheck":
            return 0 if precheck(repo_root=root, out_dir=out_dir, source=src, model=a.model)["pass"] else 2
        if a.cmd == "summarize":
            summarize(repo_root=root, out_dir=out_dir, source=src, n_boot=a.bootstrap)
            return 0
        from .manifest import detect_gpu
        run(repo_root=root, out_dir=out_dir, source=src, vllm_cmd=a.vllm_cmd, base_url=a.base_url, model=a.model,
            seed=a.seed, workers=a.workers, caps_path=root / a.lab_caps, runs_dir=root / a.runs_dir,
            budget_gpu_h=a.budget_gpu_h, gpu_model=detect_gpu(), startup_min=a.vllm_startup_min, resume=a.resume)
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
