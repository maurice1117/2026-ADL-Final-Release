"""R090 (Seller V1): single-step offline replay of the 3 B0 sellers of R010 under S1 / S2a / S2b.

Plan: ``refine-logs/EXPERIMENT_PLAN_SELLER_V1.md`` (§5-§6 are registered, sha256 in §11; never change them).
This module only REUSES ``adlresearch.diag`` / ``adlresearch.replay46``; it modifies neither.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from . import diag
from .diag import TurnCtx, _Replay, _read_jsonl, declared_history_turns, written_state
from .errors import ConfigError, FrozenArtifactMismatch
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
        for e in _read_jsonl(ev_path):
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
            obs = e["observation"]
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
                          "outcome": llm.get("outcome"), "usage": llm.get("usage")})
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
