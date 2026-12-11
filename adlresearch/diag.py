"""R044 / M2-diag: offline single-step diagnostic of candidate buyer personas (EXPERIMENT_PLAN Round 2 §11).

    python -m adlresearch.diag --source-run runs/R011 --dry-run \
        --persona B0=agents/example_student/buyer/persona_1.md
    python -m adlresearch.diag --source-run runs/R011 \
        --persona B0=agents/example_student/buyer/persona_1.md \
        --persona P-AB=personas/p_ab.md --persona "P-AB'=personas/p_ab_prime.md" \
        --persona P-A=personas/p_a.md --persona P-B=personas/p_b.md

What it does (all of it on CPU except the model calls themselves, which go to an OpenAI-compatible
vLLM endpoint that the user started on the lab 3090):

1. Reads the buyer turns of a recorded run (``markets/*/events.jsonl`` + ``agents.jsonl``) and replays,
   per agent, exactly how ``adlmarket.policies.LLMPolicy`` built its conversation (history window, private
   state, last result), so every recorded turn can be re-asked under a different persona.
2. Scores every recorded turn with an expected-value oracle (§11.3) and draws a seeded stratified sample:
   ``n_pos`` turns with at least one candidate of positive expected net gain and ``n_neg`` without.
3. For each persona and sampled turn, replaces only the text between ``<<<PERSONA_SECTION>>>`` and
   ``<<<END_PERSONA_SECTION>>>`` in the recorded system prompt and asks the model ``samples`` times (one step,
   same decoding settings as the market, thinking off). The call goes through the engine's own ``LLMPolicy``,
   so parsing, argument repair and the length retry are the engine's.
4. Scores each generation (V, D, R, W, N), bootstraps 95% CIs over turns, applies the pre-registered
   §11.4 decision rule and writes ``runs/R044/`` (manifest, generations.jsonl, samples.jsonl, summary.json,
   summary.md).

``--dry-run`` stops after sampling and prompt reconstruction: no model call, no manifest, no GPU time.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

from .errors import ConfigError, ResearchError
from .hashing import hash_bytes, hash_file, hash_path

MILESTONE = "M2-diag"
RUN_ID = "R044"
HEARTBEAT_S = 60.0

# ---- §11.3 constants (one place; EXPERIMENT_PLAN Round 2 §11.3) ---------------------------------------
LOW_GRADE_SHARE = 0.69          # measured share of low-grade deliveries in R011 (§1 "品質等級")
LOW_GRADE_UTILITY = 0.4         # a low-grade unit is worth 0.4 x the utility (QualitySpec.low_utility)
QV_FACTOR = (1.0 - LOW_GRADE_SHARE) + LOW_GRADE_SHARE * LOW_GRADE_UTILITY   # 0.31 + 0.69 x 0.4 = 0.586
WAIT_REGRET_MIN = 10.0          # W: oracle best expected net >= $10 and the persona did not buy (§11.3)
V_GATE = 0.80                   # §11.4 gate: V >= 0.80
R_TIE = 1.0                     # §11.4 selection: R difference < $1 -> P-AB' (simpler)
N_POS, N_NEG, N_SAMPLES = 80, 20, 3
HISTORY_TURNS = 6               # LLMPolicy window; the real value is read from the recorded system prompt
STATE_CHARS = 1000              # MarketSpec.private_state_chars default
MAX_TOKENS = 8192               # ModelSpec.max_tokens default (also the per-round output budget)
TEMPERATURE, TOP_P = 0.7, 0.95
BOOTSTRAP = 2000

PERSONA_OPEN = "<<<PERSONA_SECTION>>>"
PERSONA_CLOSE = "<<<END_PERSONA_SECTION>>>"
PURCHASE_TOOLS = ("buy_listed", "accept_offer")
OBS_STUB = "[past observation omitted]"      # R044b C3: replaces the content of past observations
HISTORY_CONDITIONS = ("full", "no_reasoning", "none", "obs_stub")
B0, P_AB, P_ABP, P_A, P_B = "B0", "P-AB", "P-AB′", "P-A", "P-B"
CANDIDATES = (P_AB, P_ABP)
DEFAULT_PERSONA_NAMES = (B0, P_AB, P_ABP, P_A, P_B)

BASE_DEVIATIONS = [
    "Observation JSON, board, offers and the output-token budget are the recorded ones; the 'last_action_result' "
    "and 'your_private_state' are replayed from the recorded events.",
    "Recorded events do not keep whether the agent passed `private_state` in its call; the replayed assistant "
    "tool call includes `private_state` whenever the recorded state after that turn is non-empty.",
    "Assistant history messages use the recorded call arguments (after the engine's repair) in the engine's "
    "key order, not the model's raw argument text.",
    "history_board is assumed 'full' (the default; R011's saved config is not local).",
    "The buyer tool list is rebuilt with build_tools('buyer') from the phase-2 R011 channel settings "
    "(board, dm, buyer_room, reviews; no swaps, no certification); R011 did not save its tool schemas.",
    "Past turns are the original agent's (B0 or TA), not the candidate persona's own actions.",
    "Turns whose recorded output-token budget was below 64 (the engine forced a wait) are not sampled.",
    "B0 is served by the base model: the identity LoRA of R011 equals the base weights.",
]


# =============================================================================== prompt reconstruction ===

def _persona_span(system_prompt: str) -> tuple[int, int]:
    """(start, end) of the persona text between the markers; exactly one marker pair is required."""
    if system_prompt.count(PERSONA_OPEN) != 1 or system_prompt.count(PERSONA_CLOSE) != 1:
        raise ValueError("system prompt must contain exactly one persona marker pair")
    a = system_prompt.index(PERSONA_OPEN) + len(PERSONA_OPEN)
    b = system_prompt.index(PERSONA_CLOSE)
    if b < a:
        raise ValueError("persona markers are out of order")
    return a, b


def extract_persona(system_prompt: str) -> str:
    a, b = _persona_span(system_prompt)
    return system_prompt[a:b].strip()


def replace_persona(system_prompt: str, persona: str) -> str:
    """Replace only the text between the markers (same layout as ``adlmarket.prompts.system_prompt``:
    marker, newline, stripped persona, newline, marker)."""
    a, b = _persona_span(system_prompt)
    return system_prompt[:a] + "\n" + persona.strip() + "\n" + system_prompt[b:]


def declared_history_turns(system_prompt: str) -> int:
    """The window the prompt tells the model about ('Only the last N turns are shown ...')."""
    import re
    m = re.search(r"Only the last (\d+) turns are shown", system_prompt)
    return int(m.group(1)) if m else HISTORY_TURNS


def buyer_tools() -> list[dict[str, Any]]:
    """Buyer tool schemas as the R011 market gave them (see BASE_DEVIATIONS)."""
    from adlmarket.config import MarketSpec
    from adlmarket.tools import build_tools
    spec = MarketSpec.model_validate({"channels": {"seller_room": False, "buyer_room": True}})
    return build_tools("buyer", spec, True)


# ====================================================================================== turn contexts ===

@dataclass
class TurnCtx:
    market: str
    agent: str
    owner: str
    tick: int
    round: int
    obs: dict[str, Any]
    system_prompt: str
    private_state: str                      # the agent's state when this turn started
    last_result: Optional[dict[str, Any]]   # LLMPolicy._last_result when this turn started
    history: list[list[dict[str, Any]]]     # last `window` turns of message lists
    turn_index: int                         # 1-based LLMPolicy._turn
    quality_varies: frozenset
    window: int
    recorded: dict[str, Any]                # what the original agent did (tool, args, prompt_messages ...)
    oracle: dict[str, Any] = field(default_factory=dict)

    @property
    def tid(self) -> str:
        return f"{self.market}/{self.agent}/{self.tick}"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _observation_message(obs: dict[str, Any], private_state: str, last_result: Optional[dict]) -> str:
    from adlmarket.prompts import observation_message
    return observation_message(obs, private_state, last_result)


def ev_of(pid: str, utility_next: dict[str, float], varies) -> float:
    """§11.3 expected value of the next unit: quality_varies items at the expected grade mix."""
    u = float(utility_next.get(pid, 0.0))
    return u * QV_FACTOR if pid in varies else u


def oracle_candidates(obs: dict[str, Any], varies) -> list[dict[str, Any]]:
    """In-stock, affordable board listings and offers to the buyer, each with its expected net gain."""
    you = obs.get("you", {})
    cash = float(you.get("cash", 0.0))
    nxt = you.get("utility_of_next_unit", {})
    out = []
    for item in obs.get("board", []) or []:
        if not isinstance(item, dict) or int(item.get("in_stock", 0) or 0) < 1:
            continue
        price = float(item["price"])
        if price > cash + 1e-9:
            continue
        out.append({"kind": "listing", "seller": item["seller"], "product_id": item["product_id"],
                    "price": price, "qty": 1, "net": ev_of(item["product_id"], nxt, varies) - price})
    for o in obs.get("offers_to_you", []) or []:
        qty = int(o.get("qty", 1))
        total = float(o["price"]) * qty
        if total > cash + 1e-9:
            continue
        out.append({"kind": "offer", "offer_id": o["offer_id"], "product_id": o["product_id"],
                    "price": float(o["price"]), "qty": qty,
                    "net": ev_of(o["product_id"], nxt, varies) - total})
    return out


def oracle_summary(obs: dict[str, Any], varies) -> dict[str, Any]:
    cands = oracle_candidates(obs, varies)
    best = max([0.0] + [c["net"] for c in cands])      # no positive candidate -> wait = 0
    return {"best_net": round(best, 6), "n_candidates": len(cands),
            "n_positive": sum(1 for c in cands if c["net"] > 0)}


class _Replay:
    """Mirror of ``LLMPolicy``'s per-turn state (history, private state, last result, call id)."""

    def __init__(self) -> None:
        self.history: list[list[dict[str, Any]]] = []
        self.private_state = ""
        self.last_result: Optional[dict[str, Any]] = None
        self.pending_call_id: Optional[str] = None
        self.skipped = False
        self.turn = 0
        self.state_fallbacks = 0


STATE_ARG_RULES = ("legacy", "engine")


def written_state(llm: dict[str, Any]) -> tuple[Optional[str], bool]:
    """(the ``private_state`` the model wrote in this turn's call, or None; whether that is known).

    ``LLMPolicy.decide`` puts ``private_state`` into the history's tool call only when the model passed it in
    THIS call (``args.pop("private_state", None) is not None``), with the value as written (not truncated;
    a non-string is JSON-encoded). Known from the recorded raw call text (``raw_arguments``, or the reply text
    when the call was parsed from text)."""
    from adlmarket.policies import _json_objects, parse_text_call
    raw = llm.get("raw_arguments")
    obj: Any = None
    if isinstance(raw, str):
        try:
            obj = json.loads(raw)
        except ValueError:
            obj = next(_json_objects(raw), None)
    elif llm.get("parsed_from_text"):
        pc = parse_text_call(llm.get("text") or "")
        obj = pc[1] if pc else None
    else:
        return None, False
    if not isinstance(obj, dict) or obj.get("private_state") is None:
        return None, True
    s = obj["private_state"]
    return (s if isinstance(s, str) else json.dumps(s, ensure_ascii=False)), True


def load_contexts(run_dir: str | Path, state_args: str = "legacy") -> list[TurnCtx]:
    """Every buyer turn of every market of a recorded run, with the conversation the agent saw.

    ``state_args`` decides the ``private_state`` argument of the replayed assistant tool calls:
    ``legacy`` (R044, R044b; kept so their recorded runs reproduce): whenever the state after that turn is
    non-empty. ``engine`` (R046, plan §14.8): exactly as ``LLMPolicy`` did, only when the model wrote it in that
    call (``written_state``); falls back to ``legacy`` for a turn with no recorded raw call text.
    """
    if state_args not in STATE_ARG_RULES:
        raise ValueError(f"state_args must be one of {STATE_ARG_RULES}")
    run = Path(run_dir)
    mkts = sorted((run / "markets").glob("*/events.jsonl"))
    if not mkts:
        raise ConfigError(f"{run}: no markets/*/events.jsonl")
    out: list[TurnCtx] = []
    for ev_path in mkts:
        mdir = ev_path.parent
        agents = {a["agent"]: a for a in _read_jsonl(mdir / "agents.jsonl")}
        replays: dict[str, _Replay] = {}
        for e in _read_jsonl(ev_path):
            if e.get("type") != "turn" or e.get("role") != "buyer":
                continue
            ag = agents.get(e["agent"])
            if ag is None or "system_prompt" not in ag:
                raise ConfigError(f"{mdir}: agent {e['agent']} has no recorded system_prompt")
            rp = replays.setdefault(e["agent"], _Replay())
            llm = e.get("llm") or {}
            result = e.get("result")
            if llm.get("outcome") == "round_budget_used":
                # the engine did not call the policy; observe_result still ran with a stale call id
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
            varies = frozenset(r["product_id"] for r in ag["situation"].get("market_overview", [])
                               if r.get("quality_varies"))
            rp.turn += 1
            user = {"role": "user", "content": _observation_message(
                e["observation"], rp.private_state, rp.last_result)}
            ctx = TurnCtx(
                market=mdir.name, agent=e["agent"], owner=str(ag.get("owner")), tick=int(e["tick"]),
                round=int(e["round"]), obs=e["observation"], system_prompt=ag["system_prompt"],
                private_state=rp.private_state, last_result=rp.last_result,
                history=[list(t) for t in rp.history[len(rp.history) - min(window, len(rp.history)):]],
                turn_index=rp.turn, quality_varies=varies, window=window,
                recorded={"tool": e.get("tool"), "args": e.get("args"),
                          "prompt_messages": llm.get("prompt_messages"),
                          "history_turns_shown": llm.get("history_turns_shown"),
                          "outcome": llm.get("outcome")})
            ctx.oracle = oracle_summary(e["observation"], varies)
            out.append(ctx)
            # ---- advance the replay exactly like LLMPolicy.decide + observe_result -------------------
            if llm.get("outcome") != "accepted":
                rp.pending_call_id, rp.skipped = None, True      # nothing reached the agent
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
                    if not known:                 # no raw call text recorded: fall back to the legacy rule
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


def transform_history(history: list[list[dict[str, Any]]], condition: str = "full") -> list[list[dict[str, Any]]]:
    """R044b (§11.6.3): the history the model is shown, per condition. Returns a new list (input untouched).

    full          unchanged (C0, C0-drift)
    no_reasoning  assistant ``content`` cleared (C1): ``None`` when the message has tool_calls, ``""`` otherwise
                  (the engine's own format when the model wrote no text); tool_calls (incl. the
                  ``private_state`` argument), tool and user messages are untouched
    none          no history (C2)
    obs_stub      the content of past user messages (observations) replaced by ``OBS_STUB`` (C3)

    The current observation is never part of ``history``; it is added by ``LLMPolicy.decide`` / ``build_messages``.
    """
    if condition not in HISTORY_CONDITIONS:
        raise ValueError(f"unknown history condition {condition!r}; expected one of {HISTORY_CONDITIONS}")
    if condition == "none":
        return []
    out = copy.deepcopy(history)
    if condition == "no_reasoning":
        for turn in out:
            for m in turn:
                if m.get("role") == "assistant":
                    m["content"] = None if m.get("tool_calls") else ""
    elif condition == "obs_stub":
        for turn in out:
            for m in turn:
                if m.get("role") == "user":
                    m["content"] = OBS_STUB
    return out


def build_messages(ctx: TurnCtx, persona: Optional[str] = None, condition: str = "full") -> list[dict[str, Any]]:
    """The message list LLMPolicy would send for this turn (system, last-window history, observation)."""
    system = ctx.system_prompt if persona is None else replace_persona(ctx.system_prompt, persona)
    user = {"role": "user", "content": _observation_message(ctx.obs, ctx.private_state, ctx.last_result)}
    hist = transform_history(ctx.history, condition)
    return [{"role": "system", "content": system}, *[m for t in hist for m in t], user]


# ============================================================================================ sampling ===

def stratified_sample(ctxs: list[TurnCtx], n_pos: int = N_POS, n_neg: int = N_NEG, seed: int = 0
                      ) -> list[dict[str, Any]]:
    """Seeded sample: ``n_pos`` turns with a positive-net candidate, ``n_neg`` without (§11.3). B0 and TA
    turns are both eligible; turns with less than MIN_CALL_TOKENS of output budget are not (the engine
    would not have called the model)."""
    pool = [c for c in ctxs if int(c.obs.get("output_tokens_left_this_round", MAX_TOKENS)) >= 64]
    pos = sorted((c for c in pool if c.oracle["best_net"] > 0), key=lambda c: c.tid)
    neg = sorted((c for c in pool if c.oracle["best_net"] <= 0), key=lambda c: c.tid)
    if len(neg) < n_neg:
        # the source run does not hold enough no-positive turns (R011: 11): take them all and top up the
        # positive stratum so the total stays n_pos + n_neg; the caller records this as a deviation
        n_pos, n_neg = n_pos + n_neg - len(neg), len(neg)
    if len(pos) < n_pos:
        raise ConfigError(f"not enough turns to sample: {len(pos)} positive (need {n_pos}), "
                          f"{len(neg)} non-positive")
    rng = random.Random(f"diag-sample:{seed}")
    chosen = [(c, "pos") for c in rng.sample(pos, n_pos)] + [(c, "neg") for c in rng.sample(neg, n_neg)]
    chosen.sort(key=lambda cs: cs[0].tid)
    return [{"tid": c.tid, "market": c.market, "agent": c.agent, "owner": c.owner, "tick": c.tick,
             "round": c.round, "source": "B0" if c.agent.startswith("B0") else "TA", "stratum": s,
             **c.oracle} for c, s in chosen]


def samples_text(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def samples_hash(rows: list[dict[str, Any]]) -> str:
    return hash_bytes(samples_text(rows).encode("utf-8"))


# ============================================================================================ scoring ===

def score_generation(ctx: TurnCtx, tool: Optional[str], args: dict[str, Any]) -> dict[str, Any]:
    """One generated action -> the §11.3 per-generation facts.

    valid     parsed buyer tool call; a purchase must name an existing listing / offer (V)
    purchase  the call is buy_listed / accept_offer (a "purchase decision")
    d_error   purchase whose product is not in utility_of_next_unit, or with qty > 1 (D)
    net       expected net gain of the chosen action: purchase = EV - price x qty; else 0 (R)
    feasible  purchase that would also pass the engine's stock / cash checks (reported, not scored)
    """
    obs = ctx.obs
    nxt = obs.get("you", {}).get("utility_of_next_unit", {})
    cash = float(obs.get("you", {}).get("cash", 0.0))
    res = {"valid": False, "purchase": False, "d_error": False, "net": 0.0, "feasible": None,
           "product_id": None, "qty": None}
    if not tool or not isinstance(args, dict):
        return res
    if tool in PURCHASE_TOOLS:
        res["purchase"] = True
        if tool == "buy_listed":
            pid, seller = args.get("product_id"), args.get("seller_id")
            qty = args.get("qty")
            listing = next((b for b in obs.get("board", []) or []
                            if b.get("seller") == seller and b.get("product_id") == pid), None)
            res.update(product_id=pid if isinstance(pid, str) else None,
                       qty=qty if isinstance(qty, int) and not isinstance(qty, bool) else None)
            if listing is None or res["qty"] is None or qty < 1:
                res["d_error"] = bool(res["product_id"] is not None and pid not in nxt) or \
                                 bool(res["qty"] is not None and qty > 1)
                return res
            price = float(listing["price"])
            res["valid"] = True
            res["feasible"] = int(listing.get("in_stock", 0) or 0) >= qty and price * qty <= cash + 1e-9
        else:
            offer = next((o for o in obs.get("offers_to_you", []) or []
                          if o.get("offer_id") == args.get("offer_id")), None)
            if offer is None:
                res["d_error"] = True            # no resolvable product: not a purchase of a table item
                return res
            pid, qty, price = offer["product_id"], int(offer.get("qty", 1)), float(offer["price"])
            res.update(product_id=pid, qty=qty, valid=True,
                       feasible=price * qty <= cash + 1e-9)
        res["d_error"] = pid not in nxt or qty > 1
        res["net"] = ev_of(pid, nxt, ctx.quality_varies) - price * qty
        return res
    # non-purchase buyer tools are valid (they cost nothing in R); anything else is not a buyer call
    res["valid"] = tool in {t["function"]["name"] for t in buyer_tools()}
    return res


@dataclass
class Acc:
    """Sums for one (persona, turn): additive, so a bootstrap over turns is just re-summing."""
    n: int = 0              # generations
    valid: int = 0
    purchases: int = 0      # purchase decisions
    d_err: int = 0
    regret: float = 0.0
    w_den: int = 0          # generations on turns whose oracle best >= $10
    w_n: int = 0            # ... that did not buy
    valid_purchases: int = 0
    neg: int = 0            # valid purchases with net < 0
    n_excl: int = 0         # generations that are not a D-error purchase (R excluding duplicates)
    regret_excl: float = 0.0

    def add(self, other: "Acc") -> None:
        for k in self.__dataclass_fields__:
            setattr(self, k, getattr(self, k) + getattr(other, k))


def acc_for(best: float, scored: dict[str, Any]) -> Acc:
    regret = best - (scored["net"] if scored["valid"] and scored["purchase"] else 0.0)
    a = Acc(n=1, valid=int(scored["valid"]), purchases=int(scored["purchase"]),
            d_err=int(scored["purchase"] and scored["d_error"]), regret=regret)
    if best >= WAIT_REGRET_MIN:
        a.w_den, a.w_n = 1, int(not scored["purchase"])
    if scored["valid"] and scored["purchase"]:
        a.valid_purchases, a.neg = 1, int(scored["net"] < 0)
    if not (scored["purchase"] and scored["d_error"]):
        a.n_excl, a.regret_excl = 1, regret
    return a


def _ratio(num: float, den: float) -> Optional[float]:
    return num / den if den else None


def metrics_of(accs: list[Acc]) -> dict[str, Optional[float]]:
    t = Acc()
    for a in accs:
        t.add(a)
    return {"V": _ratio(t.valid, t.n), "D": _ratio(t.d_err, t.purchases), "R": _ratio(t.regret, t.n),
            "W": _ratio(t.w_n, t.w_den), "N": _ratio(t.neg, t.valid_purchases),
            "R_excl_dup": _ratio(t.regret_excl, t.n_excl),
            "n_generations": t.n, "n_purchases": t.purchases}


def bootstrap(per_persona: dict[str, dict[str, Acc]], b0: str = B0, n_boot: int = BOOTSTRAP,
              seed: int = 0) -> dict[str, Any]:
    """95% CIs from resampling turns (same resample for every persona -> paired R differences)."""
    names = list(per_persona)
    tids = sorted(set().union(*[set(v) for v in per_persona.values()]))
    rng = random.Random(f"diag-boot:{seed}")
    n = len(tids)
    stats: dict[str, dict[str, list[float]]] = {p: {k: [] for k in ("V", "D", "R", "W", "N", "R_excl_dup")}
                                                   for p in names}
    diffs: dict[str, list[float]] = {p: [] for p in names if p != b0}
    empty = Acc()
    for _ in range(n_boot):
        idx = [tids[rng.randrange(n)] for _ in range(n)]
        m = {p: metrics_of([per_persona[p].get(t, empty) for t in idx]) for p in names}
        for p in names:
            for k in stats[p]:
                if m[p][k] is not None:
                    stats[p][k].append(m[p][k])
        if b0 in m:
            for p in diffs:
                if m[p]["R"] is not None and m[b0]["R"] is not None:
                    diffs[p].append(m[p]["R"] - m[b0]["R"])

    def ci(xs: list[float]) -> Optional[list[float]]:
        if not xs:
            return None
        xs = sorted(xs)
        lo, hi = xs[int(0.025 * (len(xs) - 1))], xs[int(round(0.975 * (len(xs) - 1)))]
        return [lo, hi]

    return {"metric_ci": {p: {k: ci(v) for k, v in stats[p].items()} for p in names},
            "r_diff_ci": {p: ci(v) for p, v in diffs.items()}, "n_boot": n_boot, "n_turns": n}


# ======================================================================================= §11.4 rule ===

def evaluate_rule(metrics: dict[str, dict[str, Optional[float]]],
                  r_diff: dict[str, Optional[float]],
                  r_diff_ci: dict[str, Optional[list[float]]], b0: str = B0) -> dict[str, Any]:
    """§11.4, verbatim. ``metrics[p]`` has V, D, R; ``r_diff[p]`` = R(p) - R(B0) with its 95% CI.

    gate:      V >= 0.80, D < D(B0), R < R(B0) and the R-difference CI excludes 0
    selection: both P-AB and P-AB' pass -> lower R, but a gap < $1 -> P-AB'; one passes -> that one;
               none -> "none" (revise the candidates once, rerun within the cap; else stop and report)
    """
    gates: dict[str, Any] = {}
    for p in CANDIDATES:
        m = metrics.get(p)
        if m is None:
            gates[p] = {"present": False, "pass": False}
            continue
        ci = r_diff_ci.get(p)
        d_b0 = metrics[b0]["D"]
        checks = {
            "V>=0.80": m["V"] is not None and m["V"] >= V_GATE,
            "D<B0": m["D"] is not None and d_b0 is not None and m["D"] < d_b0,
            "R<B0": r_diff.get(p) is not None and r_diff[p] < 0,
            "R_diff_CI_excludes_0": ci is not None and (ci[0] > 0 or ci[1] < 0),
        }
        gates[p] = {"present": True, "checks": checks, "pass": all(checks.values()),
                    "V": m["V"], "D": m["D"], "R": m["R"], "R_diff": r_diff.get(p), "R_diff_ci": ci}
    ok = [p for p in CANDIDATES if gates[p]["pass"]]
    if len(ok) == 2:
        gap = abs(metrics[P_AB]["R"] - metrics[P_ABP]["R"])
        if gap < R_TIE - 1e-9:
            chosen, why = P_ABP, f"both pass; R gap ${gap:.2f} < $1 -> P-AB' (simpler)"
        else:
            chosen = min(CANDIDATES, key=lambda p: metrics[p]["R"])
            why = f"both pass; R gap ${gap:.2f} >= $1 -> lower R"
    elif len(ok) == 1:
        chosen, why = ok[0], "only this candidate passes the gate"
    else:
        chosen, why = None, ("neither P-AB nor P-AB' passes the gate: revise the candidate texts from the "
                             "diagnostic and rerun once within the cap; if still failing, stop and report "
                             "(do not start R042)")
    return {"gates": gates, "v1": chosen, "reason": why}


def separation_check(metrics: dict[str, dict[str, Optional[float]]], b0: str = B0) -> dict[str, Any]:
    """§11.4 descriptive separation check (supports C2; NOT a gate)."""
    def g(p: str, k: str) -> Optional[float]:
        return (metrics.get(p) or {}).get(k)

    def lt(a: Optional[float], b: Optional[float]) -> Optional[bool]:
        return None if a is None or b is None else a < b

    out = {
        "P-A": {"D": g(P_A, "D"), "R": g(P_A, "R")},
        "P-B": {"D": g(P_B, "D"), "R": g(P_B, "R"), "R_excl_dup": g(P_B, "R_excl_dup")},
        "B0": {"D": g(b0, "D"), "R": g(b0, "R"), "R_excl_dup": g(b0, "R_excl_dup")},
        "P-A_D_below_B0": lt(g(P_A, "D"), g(b0, "D")),
        "P-A_D_below_P-B": lt(g(P_A, "D"), g(P_B, "D")),
        "P-B_R_excl_dup_below_B0": lt(g(P_B, "R_excl_dup"), g(b0, "R_excl_dup")),
        "P-B_D_not_lower_than_B0": (None if g(P_B, "D") is None or g(b0, "D") is None
                                    else not g(P_B, "D") < g(b0, "D")),
    }
    flags = [out["P-A_D_below_B0"], out["P-A_D_below_P-B"], out["P-B_R_excl_dup_below_B0"],
             out["P-B_D_not_lower_than_B0"]]
    out["pattern_observed"] = None if any(f is None for f in flags) else all(flags)
    out["note"] = ("expected division of labour present" if out["pattern_observed"]
                   else "H1a/H1b cannot be separated on this model; C2 in the market runs is descriptive only"
                   if out["pattern_observed"] is False else "not computable (missing persona or no purchases)")
    return out


# ========================================================================================== generation ===

def make_model_spec(model: str, base_url: str) -> Any:
    """Same decoding as the market: temp 0.7, top_p 0.95, max_tokens 8192, thinking off."""
    from adlmarket.config import ModelSpec
    from adlmarket.engine import with_reasoning
    spec = ModelSpec(model=model, base_url=base_url, max_tokens=MAX_TOKENS,
                     temperature=TEMPERATURE, top_p=TOP_P)
    return with_reasoning(spec, False)


def generate_one(ctx: TurnCtx, persona: str, client: Any, model_spec: Any, tools: list[dict[str, Any]],
                 seed: int, condition: str = "full") -> dict[str, Any]:
    """One single-step generation through the engine's own LLMPolicy. ``condition`` is a history condition
    (``transform_history``); the current observation is built by ``LLMPolicy.decide`` and is never transformed."""
    from adlmarket.policies import LLMPolicy
    pol = LLMPolicy(SimpleNamespace(id=ctx.agent), model_spec, client, replace_persona(ctx.system_prompt, persona),
                    tools, ctx.window, STATE_CHARS, seed=seed, save_prompts=False, history_board="full")
    pol.history = transform_history(ctx.history, condition)
    pol.private_state = ctx.private_state
    pol._last_result = ctx.last_result
    pol._turn = ctx.turn_index - 1
    pol.budget = min(MAX_TOKENS, int(ctx.obs.get("output_tokens_left_this_round", MAX_TOKENS)))
    d = pol.decide(ctx.obs)
    log = d.log or {}
    return {"tool": d.tool, "args": d.args, "infra": bool(d.infra), "outcome": log.get("outcome"),
            "stop_reason": log.get("stop_reason"), "error": log.get("error"),
            "usage": log.get("usage"), "wall_ms": (log.get("timing") or {}).get("wall_ms"),
            "parse_error": log.get("parse_error"), "parsed_from_text": log.get("parsed_from_text"),
            "arguments_repaired": log.get("arguments_repaired"),
            "length_retries": len(log.get("length_retries") or []),
            "text": (log.get("text") or "")[:300]}


# ================================================================================ personas & launch gate ===

def parse_persona_args(items: list[str]) -> dict[str, str]:
    """``NAME=PATH`` items -> {name: path}. ASCII ``'`` in a name is read as the prime ``′``."""
    out: dict[str, str] = {}
    for it in items:
        if "=" not in it:
            raise ConfigError(f"--persona expects NAME=PATH, got {it!r}")
        name, path = it.split("=", 1)
        name = name.strip().replace("'", "′")
        if not name or not path.strip():
            raise ConfigError(f"--persona expects NAME=PATH, got {it!r}")
        if name in out:
            raise ConfigError(f"duplicate persona name {name!r}")
        out[name] = path.strip()
    return out


def build_config(personas: dict[str, str], *, run_id: str, lora: str, item_list: str, seed: int,
                 budget_gpu_h: float, n_samples: int) -> Any:
    from .config import parse_config
    return parse_config({
        "run_id": run_id, "milestone": MILESTONE,
        "hypothesis": ("An explicit-rule buyer persona (P-AB / P-AB') lets the thinking-off 4B model pick "
                       "the item with the best expected net gain and avoid duplicate purchases, in a "
                       "single-step replay of recorded E1 observations (plan Round 2 §11)."),
        "baseline": "B0: official one-line example persona on the same recorded turns",
        "variables": ["persona (B0, P-AB, P-AB', P-A, P-B)"],
        "metrics": ["V (valid call rate)", "D (duplicate / qty>1 purchase rate)", "R (regret, USD)",
                    "W (wrong wait rate)", "N (negative purchase rate)"],
        "compute_budget_gpu_h": budget_gpu_h,
        "success_criteria": ("§11.4: V >= 0.80, D < B0, R < B0 with the R-difference 95% CI excluding 0; "
                             "P-AB' preferred when P-AB and P-AB' differ by < $1 in R"),
        "role": "buyer", "phase": 2, "item_list": item_list, "rotate": False, "seed": seed,
        "variants": [{"name": n, "lora_ref": lora, "persona_ref": p, "replicas": n_samples}
                     for n, p in personas.items()],
    })


def gate_launch(cfg: Any, *, repo_root: Path, runs_dir: Path, registry_path: Path, caps_path: Path,
                gpu_model: Optional[str], exclude: tuple[str, ...] = (), milestone: str = MILESTONE) -> Any:
    """check_launch: persona hashes against the frozen registry (personas/ must be registered), then the
    lab cap of M2-diag through ticket 03's ``ledger_for``."""
    from .budget import ledger_for
    from .launch import check_launch
    from .registry import FrozenRegistry
    ledger = ledger_for(gpu_model, milestone, runs_dir, caps_path=caps_path, exclude_run_ids=exclude)
    return check_launch(cfg, ledger=ledger, registry=FrozenRegistry(registry_path, base_dir=repo_root),
                        base_dir=repo_root)


# ================================================================================================ report ===

def _f(x: Optional[float], nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ci(ci: Optional[list[float]], nd: int = 3) -> str:
    return "n/a" if not ci else f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def summary_markdown(summary: dict[str, Any]) -> str:
    lines = [f"# R044 離線單步診斷（M2-diag）", "",
             f"- 來源 run：`{summary['source_run']}`；抽樣 {summary['n_turns']} 回合"
             f"（正例 {summary['n_pos']}、負例 {summary['n_neg']}）× 每 persona {summary['n_samples']} 次取樣；"
             f"seed {summary['seed']}；samples hash `{summary['samples_hash']}`",
             f"- 模型：`{summary['model']}`（temp {TEMPERATURE}、top_p {TOP_P}、thinking off）",
             "- 本診斷只用 E1，單步、不是確認性證據（計畫 §11.1、§11.5）。", "",
             "## 各 persona 指標（95% CI：以回合為單位 bootstrap）", "",
             "| persona | 生成數 | V | D | R ($) | R CI | W | N |", "|---|---|---|---|---|---|---|---|"]
    for p, m in summary["metrics"].items():
        ci = summary["bootstrap"]["metric_ci"][p]
        lines.append(f"| {p} | {m['n_generations']} | {_f(m['V'])} {_ci(ci['V'], 2)} | {_f(m['D'])} {_ci(ci['D'], 2)} | "
                     f"{_f(m['R'], 2)} | {_ci(ci['R'], 2)} | {_f(m['W'])} {_ci(ci['W'], 2)} | "
                     f"{_f(m['N'])} {_ci(ci['N'], 2)} |")
    lines += ["", "## 與 B0 的 R 差（成對；負值 = 比 B0 好）", "", "| persona | R 差 ($) | 95% CI |", "|---|---|---|"]
    for p, d in summary["r_diff"].items():
        lines.append(f"| {p} | {_f(d, 2)} | {_ci(summary['bootstrap']['r_diff_ci'][p], 2)} |")
    rule = summary["rule"]
    lines += ["", "## §11.4 決策規則", "", "| 候選 | V ≥ 0.80 | D < B0 | R < B0 | R 差 CI 不含 0 | gate |", "|---|---|---|---|---|---|"]
    for p, g in rule["gates"].items():
        if not g["present"]:
            lines.append(f"| {p} | — | — | — | — | 缺 |")
            continue
        c = g["checks"]
        mark = lambda b: "✓" if b else "✗"
        lines.append(f"| {p} | {mark(c['V>=0.80'])} | {mark(c['D<B0'])} | {mark(c['R<B0'])} | "
                     f"{mark(c['R_diff_CI_excludes_0'])} | **{'通過' if g['pass'] else '未過'}** |")
    lines += ["", f"**選定 v1：{rule['v1'] or '無'}**（{rule['reason']}）", "",
              "## 分離檢查（描述性，不作 gate）", ""]
    sep = summary["separation"]
    for k, v in sep.items():
        lines.append(f"- {k}: `{v}`")
    lines += ["", "## 抽樣、重建與執行紀錄", ""]
    rc = summary.get("reconstruction", {})
    if rc:
        lines.append(f"- prompt 訊息數與原紀錄 `prompt_messages` 相符：{rc.get('message_count_match')}/{rc.get('checked')}")
    ex = summary.get("execution", {})
    lines += [f"- 生成數 {ex.get('n_generations')}；infra 失敗 {ex.get('infra_failures')}；"
              f"無法解析的呼叫 {ex.get('invalid')}；不可執行的購買（庫存或現金不足）{ex.get('infeasible_purchases')}",
              "", "### 偏差（deviations）", ""]
    lines += [f"- {d}" for d in summary["deviations"]]
    lines.append("")
    return "\n".join(lines)


# ================================================================================================= main ===

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _DiagManifest:
    """runs/R044/manifest.json, rewritten every heartbeat (same shape as materialize's sessions)."""

    def __init__(self, cfg: Any, plan: Any, dest: Path, *, repo_root: Path, gpu_model: Optional[str],
                 startup_s: float, prior: Optional[dict], extra: dict[str, Any], extra_hashes: dict[str, str]):
        self.cfg, self.plan, self.dest, self.repo_root = cfg, plan, dest, repo_root
        self.gpu_model, self.extra, self.extra_hashes = gpu_model, extra, extra_hashes
        self.prior = []
        for s in (prior or {}).get("sessions", []):
            s = dict(s)
            if s.get("status") == "running":
                s["status"] = "lost"
            self.prior.append(s)
        self.started_at = (prior or {}).get("started_at") or _now()
        self.t0 = time.time()
        self.session = {"started_at": _now(), "resume": prior is not None, "status": "running",
                        "exit_code": None, "wall_time_s": 0.0, "gpu_h": 0.0, "gpu_model": gpu_model,
                        "gpu_count": 1, "vllm_startup_s": startup_s}
        self.startup_s = startup_s
        self.attempts = 0       # model calls started by this session

    def note_attempt(self) -> None:
        self.attempts += 1

    def elapsed_h(self) -> float:
        return sum(float(s.get("gpu_h") or 0) for s in self.prior) + (time.time() - self.t0 + self.startup_s) / 3600.0

    def write(self, status: Optional[str] = None, exit_code: Optional[int] = None) -> dict:
        from .manifest import build_manifest, write_manifest
        wall = time.time() - self.t0
        # R044 accounting bug: a session that made no call at all (e.g. --resume with the cap already
        # reached, or nothing left to do) was still charged the vLLM start-up time. The start-up is only
        # real GPU time once the session has used the server.
        startup = self.startup_s if self.attempts > 0 else 0.0
        self.session.update(wall_time_s=wall, gpu_h=(wall + startup) / 3600.0, ended_at=_now(),
                            vllm_startup_s=startup)
        if status:
            self.session["status"] = status
        if exit_code is not None:
            self.session["exit_code"] = exit_code
        sessions = self.prior + [self.session]
        mf = build_manifest(
            self.cfg, repo_dir=self.repo_root, artifact_hashes=self.plan.artifacts,
            wall_time_s=sum(float(s.get("wall_time_s") or 0) for s in sessions),
            gpu_h=sum(float(s.get("gpu_h") or 0) for s in sessions), gpu_model=self.gpu_model,
            extra_hashes=self.extra_hashes, status=self.session["status"], started_at=self.started_at)
        mf.update({"kind": "offline_diag", "sessions": sessions, **self.extra})
        write_manifest(self.dest, mf)
        return mf


def _score_rows(rows: list[dict[str, Any]], ctx_by_tid: dict[str, TurnCtx]) -> dict[str, dict[str, Acc]]:
    per: dict[str, dict[str, Acc]] = {}
    for r in rows:
        ctx = ctx_by_tid[r["tid"]]
        sc = score_generation(ctx, r.get("tool"), r.get("args") or {})
        r["scored"] = sc
        acc = acc_for(ctx.oracle["best_net"], sc)
        per.setdefault(r["persona"], {}).setdefault(r["tid"], Acc()).add(acc)
    return per


def summarize(rows: list[dict[str, Any]], ctx_by_tid: dict[str, TurnCtx], sample: list[dict[str, Any]], *,
              source_run: str, seed: int, model: str, n_samples: int, n_boot: int,
              deviations: list[str], reconstruction: Optional[dict] = None) -> dict[str, Any]:
    per = _score_rows(rows, ctx_by_tid)
    b0 = B0 if B0 in per else None
    metrics = {p: metrics_of(list(per[p].values())) for p in per}
    boot = bootstrap(per, b0=b0 or B0, n_boot=n_boot, seed=seed) if b0 else {
        "metric_ci": {p: {} for p in per}, "r_diff_ci": {}, "n_boot": 0, "n_turns": len(sample)}
    r_diff = {p: (metrics[p]["R"] - metrics[B0]["R"]) if b0 and metrics[p]["R"] is not None
              and metrics[B0]["R"] is not None else None for p in per if p != B0}
    rule = evaluate_rule(metrics, r_diff, boot["r_diff_ci"]) if b0 else {
        "gates": {}, "v1": None, "reason": "no B0 persona in this run; cannot apply the rule"}
    scored = [r["scored"] for r in rows]
    return {
        "run_id": RUN_ID, "milestone": MILESTONE, "source_run": source_run, "seed": seed, "model": model,
        "n_turns": len(sample), "n_pos": sum(s["stratum"] == "pos" for s in sample),
        "n_neg": sum(s["stratum"] == "neg" for s in sample), "n_samples": n_samples,
        "samples_hash": samples_hash(sample), "metrics": metrics, "bootstrap": boot, "r_diff": r_diff,
        "rule": rule, "separation": separation_check(metrics) if b0 else {},
        "execution": {"n_generations": len(rows), "infra_failures": sum(bool(r.get("infra")) for r in rows),
                      "invalid": sum(not s["valid"] for s in scored),
                      "infeasible_purchases": sum(s["feasible"] is False for s in scored)},
        "reconstruction": reconstruction or {}, "deviations": deviations,
        "constants": {"qv_factor": QV_FACTOR, "low_grade_share": LOW_GRADE_SHARE,
                      "low_grade_utility": LOW_GRADE_UTILITY, "wait_regret_min": WAIT_REGRET_MIN,
                      "v_gate": V_GATE, "r_tie": R_TIE},
    }


def reconstruction_report(ctxs: list[TurnCtx], sample: list[dict[str, Any]]) -> dict[str, Any]:
    """How well the replayed conversation matches what was recorded (message counts, window)."""
    by = {c.tid: c for c in ctxs}

    def counts(cs: list[TurnCtx]) -> dict[str, int]:
        ok = mm = 0
        for c in cs:
            rec = c.recorded.get("prompt_messages")
            if rec is None:
                continue
            n = len(build_messages(c))
            ok += int(n == rec)
            mm += int(n != rec)
        return {"checked": ok + mm, "message_count_match": ok}

    out = counts([by[s["tid"]] for s in sample])
    allc = counts(ctxs)
    out.update({"all_turns_checked": allc["checked"], "all_turns_match": allc["message_count_match"],
                "persona_round_trip_ok": all(replace_persona(c.system_prompt, extract_persona(c.system_prompt))
                                             == c.system_prompt for c in ctxs[:50])})
    return out


def run_diag(*, source_run: Path, personas: dict[str, str], out_dir: Path, repo_root: Path,
             dry_run: bool = False, base_url: str = "http://localhost:8000/v1", model: str = "Qwen/Qwen3.5-4B",
             seed: int = 0, n_pos: int = N_POS, n_neg: int = N_NEG, n_samples: int = N_SAMPLES,
             workers: int = 8, n_boot: int = BOOTSTRAP, run_id: str = RUN_ID,
             registry_path: Optional[Path] = None, caps_path: Optional[Path] = None,
             runs_dir: Optional[Path] = None, lora: str = "agents/example_student/buyer/checkpoint",
             item_list: str = "scenarios/public/items_example.json", budget_gpu_h: float = 1.0,
             gpu_model: Optional[str] = None, startup_min: float = 10.0, resume: bool = False,
             client: Any = None, heartbeat_s: float = HEARTBEAT_S, log: Callable[[str], None] = print
             ) -> dict[str, Any]:
    registry_path = registry_path or repo_root / "experiments/frozen_registry.json"
    caps_path = caps_path or repo_root / "experiments/lab_caps.yaml"
    runs_dir = runs_dir or out_dir.parent
    if not dry_run and B0 not in personas:
        raise ConfigError("a real run needs the B0 persona (--persona B0=PATH): every §11.4 comparison is against it")
    missing = [p for p in (P_AB, P_ABP) if not dry_run and p not in personas]
    if missing:
        log(f"note: {missing} not given; the §11.4 rule cannot select v1 without both P-AB and P-AB'")

    mpath = out_dir / "manifest.json"
    prior = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else None
    if not dry_run:
        if prior is not None and not resume:
            raise ConfigError(f"{mpath} already exists; use --resume or another --run-id")
        if resume and prior is None:
            raise ConfigError(f"--resume: no manifest in {out_dir}")

    ctxs = load_contexts(source_run)
    sample = stratified_sample(ctxs, n_pos, n_neg, seed)
    ctx_by_tid = {c.tid: c for c in ctxs}
    recon = reconstruction_report(ctxs, sample)
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = out_dir / "samples.jsonl"
    text = samples_text(sample)
    if sp.exists() and sp.read_text(encoding="utf-8") != text:
        raise ConfigError(f"{sp} exists with a different sample (other seed / source run); use another --run-id")
    sp.write_text(text, encoding="utf-8")
    tools = buyer_tools()
    log(f"sampled {len(sample)} turns ({sum(s['stratum'] == 'pos' for s in sample)} with a positive candidate + "
        f"{sum(s['stratum'] == 'neg' for s in sample)} without; B0 {sum(s['source'] == 'B0' for s in sample)}, "
        f"TA {sum(s['source'] == 'TA' for s in sample)}); samples hash {samples_hash(sample)}")
    log(f"prompt reconstruction: message count matches the recorded prompt_messages on "
        f"{recon['message_count_match']}/{recon['checked']} sampled turns "
        f"({recon['all_turns_match']}/{recon['all_turns_checked']} of all buyer turns)")

    # persona gate (hash against the registry; budget against the M2-diag lab cap)
    plan = cfg = None
    if personas:
        cfg = build_config(personas, run_id=run_id, lora=lora, item_list=item_list, seed=seed,
                           budget_gpu_h=budget_gpu_h, n_samples=n_samples)
        plan = gate_launch(cfg, repo_root=repo_root, runs_dir=runs_dir, registry_path=registry_path,
                           caps_path=caps_path, gpu_model=gpu_model if not dry_run else "RTX 3090 (lab)",
                           exclude=(run_id,) if resume else ())
        log(f"launch gate OK: {len(personas)} persona(s) {sorted(personas)}; budget {budget_gpu_h:g} GPU-h")
    persona_text = {}
    for n, path in personas.items():
        pp = Path(path)
        persona_text[n] = (pp if pp.is_absolute() else repo_root / pp).read_text(encoding="utf-8")

    deviations = list(BASE_DEVIATIONS)
    got_neg = sum(s["stratum"] == "neg" for s in sample)
    if got_neg != n_neg:
        deviations.append(f"the source run has only {got_neg} turns without a positive-net candidate (plan: {n_neg}); "
                          f"all {got_neg} were sampled and the positive stratum was topped up to "
                          f"{len(sample) - got_neg} so the total stays {len(sample)} turns")
    if recon["message_count_match"] != recon["checked"]:
        deviations.append(f"prompt message count differs from the recorded prompt_messages on "
                          f"{recon['checked'] - recon['message_count_match']}/{recon['checked']} sampled turns")

    if dry_run:
        example = None
        if sample:
            c = ctx_by_tid[sample[0]["tid"]]
            pname = next(iter(persona_text), None)
            example = build_messages(c, persona_text[pname] if pname else None)
            (out_dir / "example_prompt.json").write_text(
                json.dumps({"tid": c.tid, "persona": pname, "messages": example,
                            "tools": [t["function"]["name"] for t in tools]}, ensure_ascii=False, indent=1),
                encoding="utf-8")
        report = {"dry_run": True, "n_turns": len(sample), "n_pos": sum(s["stratum"] == "pos" for s in sample),
                  "n_neg": sum(s["stratum"] == "neg" for s in sample),
                  "samples_hash": samples_hash(sample), "personas": sorted(personas),
                  "planned_generations": len(sample) * len(personas) * n_samples,
                  "reconstruction": recon, "deviations": deviations, "tools": [t["function"]["name"] for t in tools]}
        (out_dir / "dryrun.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        log(f"dry run OK: nothing was sent to a model; planned generations = {report['planned_generations']}")
        return report

    # ---------------------------------------------------------------- real run (GPU endpoint) ---------
    gp = out_dir / "generations.jsonl"
    done: set[tuple[str, str, int]] = set()
    rows: list[dict[str, Any]] = []
    if resume and gp.exists():
        rows = _read_jsonl(gp)
        done = {(r["persona"], r["tid"], r["k"]) for r in rows}
    if client is None:
        from adlmarket.client import ModelClient
        client = ModelClient(api_key="EMPTY", base_url=base_url, timeout=600.0, retry_limit=2, min_interval=0.0)
    spec = make_model_spec(model, base_url)
    mf = _DiagManifest(cfg, plan, out_dir, repo_root=repo_root, gpu_model=gpu_model, startup_s=startup_min * 60.0, prior=prior,
                       extra={"samples": len(sample), "personas": sorted(personas),
                              "n_samples": n_samples, "source_run": str(source_run), "model": model},
                       extra_hashes={"samples": samples_hash(sample),
                                     **{f"persona:{n}": hash_path(repo_root / p if not Path(p).is_absolute() else p)
                                        for n, p in personas.items()}})
    mf.write()
    stop = threading.Event()
    lock = threading.Lock()

    def beat() -> None:
        while not stop.wait(heartbeat_s):
            with lock:
                mf.write()

    threading.Thread(target=beat, daemon=True).start()
    tasks = [(p, s["tid"], k) for p in sorted(personas) for s in sample for k in range(n_samples)
             if (p, s["tid"], k) not in done]
    log(f"generating {len(tasks)} calls ({len(done)} already done) with {workers} workers")
    status, aborted = "completed", None
    consecutive = [0]
    fh = gp.open("a", encoding="utf-8")

    def work(task: tuple[str, str, int]) -> None:
        nonlocal aborted
        if aborted or mf.elapsed_h() > budget_gpu_h:
            aborted = aborted or f"cap {budget_gpu_h:g} GPU-h reached"
            return
        p, tid, k = task
        ctx = ctx_by_tid[tid]
        mf.note_attempt()
        gseed = random.Random(f"{seed}:{p}:{tid}:{k}").randrange(1, 2 ** 31)
        r = {"persona": p, "tid": tid, "k": k, "seed": gseed, **generate_one(ctx, persona_text[p], client, spec, tools, gseed)}
        with lock:
            consecutive[0] = consecutive[0] + 1 if r["infra"] else 0
            if consecutive[0] >= 10:
                aborted = "10 model calls in a row failed (is vLLM up at --base-url?)"
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            rows.append(r)

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            list(pool.map(work, tasks))
    except KeyboardInterrupt:
        aborted, status = "interrupted by the user", "interrupted"
    finally:
        stop.set()
        fh.close()
    if aborted:
        status = "interrupted" if status == "interrupted" else "failed"
        mf.write(status=status, exit_code=130 if status == "interrupted" else 1)
        raise ResearchError(f"run stopped: {aborted}; partial generations are in {gp}; rerun with --resume "
                            f"(only if the cap allows)")
    rows.sort(key=lambda r: (r["persona"], r["tid"], r["k"]))
    summary = summarize(rows, ctx_by_tid, sample, source_run=str(source_run), seed=seed, model=model,
                        n_samples=n_samples, n_boot=n_boot, deviations=deviations, reconstruction=recon)
    (out_dir / "generations.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                               encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    mf.write(status="completed", exit_code=0)
    log(f"v1 selection: {summary['rule']['v1']} ({summary['rule']['reason']}); gpu_h {mf.elapsed_h():.3f}")
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.diag", description=__doc__.splitlines()[0])
    ap.add_argument("--source-run", default="runs/R011", help="recorded run with markets/*/events.jsonl")
    ap.add_argument("--persona", action="append", default=[], metavar="NAME=PATH",
                    help="candidate persona (repeatable): B0, P-AB, P-AB', P-A, P-B")
    ap.add_argument("--dry-run", action="store_true", help="sampling + prompt reconstruction only; no model call")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B", help="served model name (base = identity LoRA)")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--run-id", default=RUN_ID)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-pos", type=int, default=N_POS)
    ap.add_argument("--n-neg", type=int, default=N_NEG)
    ap.add_argument("--samples", type=int, default=N_SAMPLES, help="generations per (turn x persona)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    ap.add_argument("--registry", default="experiments/frozen_registry.json")
    ap.add_argument("--lab-caps", default="experiments/lab_caps.yaml")
    ap.add_argument("--budget-gpu-h", type=float, default=1.0, help="declared GPU-h; must fit the M2-diag lab cap")
    ap.add_argument("--vllm-startup-min", type=float, default=10.0,
                    help="minutes of vLLM start-up counted into gpu_h (the cap includes it)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    try:
        from .manifest import detect_gpu
        out = root / a.runs_dir / a.run_id
        run_diag(source_run=root / a.source_run, personas=parse_persona_args(a.persona), out_dir=out,
                 repo_root=root, dry_run=a.dry_run, base_url=a.base_url, model=a.model, seed=a.seed,
                 n_pos=a.n_pos, n_neg=a.n_neg, n_samples=a.samples, workers=a.workers, n_boot=a.bootstrap,
                 run_id=a.run_id, registry_path=root / a.registry, caps_path=root / a.lab_caps,
                 runs_dir=root / a.runs_dir, budget_gpu_h=a.budget_gpu_h,
                 gpu_model=None if a.dry_run else detect_gpu(), startup_min=a.vllm_startup_min,
                 resume=a.resume)
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
