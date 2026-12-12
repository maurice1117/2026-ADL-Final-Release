"""R046 / M2-diag-c: mechanism-driven offline replay (EXPERIMENT_PLAN Round 2 §14; ticket 10).

Exploratory, proposed AFTER seeing R045 and the §13.12.1 failure analysis. The verdicts below only decide whether
a persona add-on becomes a market candidate; they are not conclusions that a persona works or does not work.

    python -m adlresearch.replay46 --stage precheck                     # CPU: rebuilt prompt tokens == recorded
    python -m adlresearch.replay46 --dry-run --vllm-cmd "vllm serve ..."
    python -m adlresearch.replay46 --stage main --vllm-cmd "vllm serve ..."      # R046a + R046b (needs precheck)
    python -m adlresearch.replay46 --stage combined --vllm-cmd "..."     # R046c, only when >= 2 rules passed
    python -m adlresearch.replay46 analyze runs/R046                      # CPU only, re-runnable

Parts (§14.4):
    a_tick2   R046a: the 12 B0 tick-2 decisions (R011 e0 + R045a), B0 vs B0-q1, 20 samples each
    a_bulk    R046a: 20 decisions after tick 2 of each B0 agent-market that bought qty > 1 (3), 3 samples
    b         R046b: R045a, 9 agent-markets x 5 rounds x 3 decisions, S0 / S1 / P-ignore / P-terse, 3 samples
R045b is reserved as the LoRA held-out (§14.9) and is refused as a source.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

from . import diag
from .diag import (BOOTSTRAP, MAX_TOKENS, STATE_CHARS, TEMPERATURE, TOP_P, Acc, TurnCtx, acc_for, buyer_tools,
                   metrics_of, score_generation)
from .errors import ConfigError, ResearchError
from .hashing import hash_bytes, hash_path

MILESTONE = "M2-diag-c"
RUN_ID = "R046"
HEARTBEAT_S = diag.HEARTBEAT_S
FORBIDDEN_SOURCES = ("R045b",)                     # LoRA held-out (§14.9)
SOURCES = {"R011": "runs/R011", "R045a": "runs/R045a"}
B0_PATH = "agents/example_student/buyer/persona_1.md"

# §14.3, verbatim. Appended to the B0 text with one newline; never edited after the plan was registered.
ADDONS = {
    "q1": "Always buy exactly 1 unit at a time: use buy_listed with qty 1.",
    "ignore": ("Decide from your current observation only. A product's value is its number in "
               "you.utility_of_next_unit right now. Numbers written in your earlier turns may be out of date: "
               "do not reuse them. The utility table in your situation does not change when you buy; do not use "
               "it for value."),
    "terse": "Reply with the tool call only. Do not write explanations or reasoning text.",
}
ADDON_ORDER = ("q1", "ignore", "terse")
RULE_PERSONA = {"q1": "B0-q1", "ignore": "P-ignore", "terse": "P-terse"}
PERSONA_FILES = {"B0-q1": "personas/r046_b0_q1.md", "P-ignore": "personas/r046_p_ignore.md",
                 "P-terse": "personas/r046_p_terse.md"}
COMBINED = "combined"

# condition -> (persona name, history condition)
CONDITIONS = {
    "B0": ("B0", "full"), "B0-q1": ("B0-q1", "full"),
    "S0": ("B0", "full"), "S1": ("B0", "no_reasoning"),
    "P-ignore": ("P-ignore", "full"), "P-terse": ("P-terse", "full"),
    COMBINED: (COMBINED, "full"),
}
PART_CONDITIONS = {"a_tick2": ("B0", "B0-q1"), "a_bulk": ("B0", "B0-q1"), "b": ("S0", "S1", "P-ignore", "P-terse")}
PART_SAMPLES = {"a_tick2": 20, "a_bulk": 3, "b": 3}
PART_BASELINE = {"a_tick2": "B0", "a_bulk": "B0", "b": "S0"}
N_TICK2 = 12
BULK_PER_AGENT = 20
B_PER_CELL = 3
B_ROUNDS = 5
EXPECTED_BULK = {("R011", "e0_m0", "B0_r3_buyer_p1"), ("R045a", "e2_m0", "B0_r1_buyer_p1"),
                 ("R045a", "e2_m0", "B0_r3_buyer_p1")}
MIN_B0_QTY_EVENTS = 5               # §14.6: fewer B0 qty > 1 generations in a set -> that set is undecidable
PREFILL_TOK_S = 5200.0              # R044 measured prefill rate (§11.6.7), for the R046c cost estimate
GENERATION_PARAMS = {"temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_TOKENS, "thinking": False}
METRICS = ("V", "D", "R", "W", "N", "R_excl_dup", "qty_gt1", "stale_copy", "out_tokens")

DISCLAIMER = ("探索性、看過 R045 後提出；判斷只決定是否列為市場候選，不是 persona 有效或無效的結論"
              "（EXPERIMENT_PLAN Round 2 §14）")
LIMITS = [
    "重播時歷史固定：P-terse 對「未來歷史」的回饋看不到，S1 只是近似；真正效果只能由市場驗證。",
    "離線重播看不到缺貨失敗（同回合搶購是市場動態）。",
    "S1 不可部署（官方規則不允許改歷史管理），只用來解讀 H-B1。",
    "不做多重比較校正（不作研究結論）；本檔列出所有比較，不挑選。",
    "context 來自 R045a 與 R011（已被看過），不是 held-out；R045b 保留給 LoRA，未讀取。",
]


# ===================================================================================== small helpers ===

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return diag._read_jsonl(path)


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _gen_seed(seed: int, cond: str, tid: str, k: int) -> int:
    """§14.4: ``{seed}:{condition}:{tid}:{k}``."""
    return random.Random(f"{seed}:{cond}:{tid}:{k}").randrange(1, 2 ** 31)


def _wb(pid: str) -> "re.Pattern[str]":
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(pid)}(?![A-Za-z0-9_])")


def _ci(xs: list[float]) -> Optional[list[float]]:
    if not xs:
        return None
    xs = sorted(xs)
    return [xs[int(0.025 * (len(xs) - 1))], xs[int(round(0.975 * (len(xs) - 1)))]]


# ========================================================================================== personas ===

def compose_persona(b0_text: str, rules: tuple[str, ...]) -> str:
    """B0 text + one newline + the add-ons (fixed order q1 -> ignore -> terse), one per line."""
    keys = [r for r in ADDON_ORDER if r in rules]
    if len(keys) != len(set(rules)):
        raise ConfigError(f"unknown rule in {rules}; expected a subset of {ADDON_ORDER}")
    return b0_text.strip() + "\n" + "\n".join(ADDONS[k] for k in keys) + "\n"


def persona_texts(repo_root: Path, combined_rules: tuple[str, ...] = ()) -> dict[str, str]:
    """Persona name -> text. The three files must equal ``compose_persona`` (CRLF-insensitive)."""
    b0 = (repo_root / B0_PATH).read_text(encoding="utf-8")
    out = {"B0": b0}
    for rule, name in RULE_PERSONA.items():
        p = repo_root / PERSONA_FILES[name]
        if not p.is_file():
            raise ConfigError(f"{p} missing (plan §14.3)")
        text = p.read_text(encoding="utf-8").replace("\r\n", "\n")
        if text != compose_persona(b0, (rule,)):
            raise ConfigError(f"{p} differs from B0 + the §14.3 add-on {rule!r}")
        out[name] = text
    if combined_rules:
        out[COMBINED] = compose_persona(b0, combined_rules)
    return out


# ================================================================================== context selection ===

def check_source(run: str, path: Path) -> None:
    """R045b is the LoRA held-out (§14.9): refuse it by name, directory and manifest run_id."""
    names = {run, path.name}
    mp = path / "manifest.json"
    if mp.is_file():
        names.add(str(json.loads(mp.read_text(encoding="utf-8")).get("run_id")))
    bad = names & set(FORBIDDEN_SOURCES)
    if bad:
        raise ConfigError(f"{path}: {sorted(bad)} is reserved as the LoRA held-out (plan §14.9) and is never read")


def load_sources(paths: dict[str, Path]) -> dict[str, TurnCtx]:
    """tid ``{run}:{market}/{agent}/{tick}`` -> context, focal (``B0_*``) decisions that reached the model."""
    out: dict[str, TurnCtx] = {}
    for run, path in paths.items():
        check_source(run, path)
        for c in diag.load_contexts(path, state_args="engine"):
            if c.agent.startswith("B0_") and c.recorded.get("outcome") == "accepted":
                out[f"{run}:{c.tid}"] = c
    return out


def recorded_llm(paths: dict[str, Path]) -> dict[str, dict[str, Any]]:
    """tid -> the recorded ``llm`` block of that focal turn."""
    out: dict[str, dict[str, Any]] = {}
    for run, path in paths.items():
        check_source(run, path)
        for ev in sorted((path / "markets").glob("*/events.jsonl")):
            for e in _read_jsonl(ev):
                if e.get("type") == "turn" and str(e.get("agent", "")).startswith("B0_"):
                    out[f"{run}:{ev.parent.name}/{e['agent']}/{e['tick']}"] = e.get("llm") or {}
    return out


def bulk_agent_markets(paths: dict[str, Path]) -> set[tuple[str, str, str]]:
    """(run, market, agent) of focal agents with at least one successful buy_listed of qty > 1."""
    found: set[tuple[str, str, str]] = set()
    for run, path in paths.items():
        check_source(run, path)
        for ev in sorted((path / "markets").glob("*/events.jsonl")):
            for e in _read_jsonl(ev):
                if (e.get("type") == "turn" and str(e.get("agent", "")).startswith("B0_")
                        and e.get("tool") == "buy_listed" and (e.get("result") or {}).get("ok")):
                    q = (e.get("args") or {}).get("qty")
                    if isinstance(q, int) and not isinstance(q, bool) and q > 1:
                        found.add((run, ev.parent.name, e["agent"]))
    return found


def _am(tid: str) -> tuple[str, str, str]:
    run, rest = tid.split(":", 1)
    market, agent, _ = rest.split("/")
    return run, market, agent


def _row(part: str, tid: str, c: TurnCtx) -> dict[str, Any]:
    run, market, agent = _am(tid)
    return {"part": part, "tid": tid, "run": run, "market": market, "agent": agent, "round": c.round,
            "tick": c.tick}


def select_contexts(ctxs: dict[str, TurnCtx], bulk: set[tuple[str, str, str]], seed: int = 0
                    ) -> dict[str, Any]:
    """§14.4 selection. Refuses (ConfigError) when the tick-2 set is not 12 or the qty > 1 agent-markets are not
    the three named in the plan."""
    if bulk != EXPECTED_BULK:
        raise ConfigError(f"agent-markets with a qty > 1 purchase are {sorted(bulk)}, not the plan's "
                          f"{sorted(EXPECTED_BULK)} (§14.4); stop and report")
    notes: list[str] = []
    # a_tick2
    tick2 = sorted(t for t, c in ctxs.items() if c.tick == 2)
    if len(tick2) != N_TICK2:
        raise ConfigError(f"{len(tick2)} B0 tick-2 decisions found, the plan needs {N_TICK2} (§14.4)")
    rows = [_row("a_tick2", t, ctxs[t]) for t in tick2]
    # a_bulk: 20 per agent-market after tick 2, stratified by round (4 per round, shortfall filled at random)
    for am in sorted(bulk):
        pool = sorted(t for t, c in ctxs.items() if _am(t) == am and c.tick > 2)
        rng = random.Random(f"r046:{seed}:a_bulk:{'/'.join(am)}")
        by_round: dict[int, list[str]] = {}
        for t in pool:
            by_round.setdefault(ctxs[t].round, []).append(t)
        rounds = sorted(by_round)
        quota = BULK_PER_AGENT // max(1, len(rounds))
        pick: list[str] = []
        for r in rounds:
            pick += rng.sample(by_round[r], min(quota, len(by_round[r])))
        rest = [t for t in pool if t not in pick]
        need = BULK_PER_AGENT - len(pick)
        if need > 0:
            if need > len(rest):
                notes.append(f"a_bulk {'/'.join(am)}: only {len(pool)} decisions after tick 2")
            pick += rng.sample(rest, min(need, len(rest)))
        rows += [_row("a_bulk", t, ctxs[t]) for t in sorted(pick)]
    # b: R045a, agent-market x round, 3 each
    cells: dict[tuple[str, str, int], list[str]] = {}
    for t, c in ctxs.items():
        if t.startswith("R045a:"):
            run, market, agent = _am(t)
            cells.setdefault((market, agent, c.round), []).append(t)
    agents = sorted({(m, a) for m, a, _ in cells})
    for m, a in agents:
        for r in range(1, B_ROUNDS + 1):
            pool = sorted(cells.get((m, a, r), []))
            rng = random.Random(f"r046:{seed}:b:{m}/{a}/{r}")
            if len(pool) < B_PER_CELL:
                notes.append(f"b {m}/{a} round {r}: {len(pool)} decisions (< {B_PER_CELL}), all taken")
            rows += [_row("b", t, ctxs[t]) for t in sorted(rng.sample(pool, min(B_PER_CELL, len(pool))))]
    counts = {p: sum(1 for x in rows if x["part"] == p) for p in PART_SAMPLES}
    return {"rows": rows, "counts": counts, "notes": notes, "n_agent_markets_b": len(agents),
            "hash": selection_hash(rows), "bulk_agent_markets": sorted("/".join(x) for x in bulk)}


def selection_text(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)


def selection_hash(rows: list[dict[str, Any]]) -> str:
    return hash_bytes(selection_text(rows).encode("utf-8"))


def plan_tasks(rows: list[dict[str, Any]], parts_conditions: dict[str, tuple[str, ...]]
               ) -> list[tuple[str, str, str, int]]:
    """(part, condition, tid, k) for every selected context."""
    return [(r["part"], cond, r["tid"], k) for r in rows for cond in parts_conditions.get(r["part"], ())
            for k in range(PART_SAMPLES[r["part"]])]


# ======================================================================================== prompts ===

class _CaptureClient:
    """Records the first request LLMPolicy sends and answers with an empty reply (no network)."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def complete(self, **kw: Any) -> Any:
        from adlmarket.client import CallResult
        self.requests.append(kw)
        return CallResult(text="", reasoning=None, stop_reason="stop", stop_sequence_hit=None, usage={},
                          timing={}, outcome="accepted")


def _policy(ctx: TurnCtx, system_prompt: str, client: Any, spec: Any, tools: list, seed: int, condition: str) -> Any:
    from adlmarket.policies import LLMPolicy
    pol = LLMPolicy(SimpleNamespace(id=ctx.agent), spec, client, system_prompt, tools, ctx.window, STATE_CHARS,
                    seed=seed, save_prompts=False, history_board="full")
    pol.history = diag.transform_history(ctx.history, condition)
    pol.private_state = ctx.private_state
    pol._last_result = ctx.last_result
    pol._turn = ctx.turn_index - 1
    pol.budget = min(MAX_TOKENS, int(ctx.obs.get("output_tokens_left_this_round", MAX_TOKENS)))
    return pol


def sent_request(ctx: TurnCtx, persona: Optional[str], spec: Any, tools: list, condition: str = "full"
                 ) -> dict[str, Any]:
    """The exact request LLMPolicy would send for this context (``persona=None`` keeps the recorded prompt)."""
    system = ctx.system_prompt if persona is None else diag.replace_persona(ctx.system_prompt, persona)
    cap = _CaptureClient()
    _policy(ctx, system, cap, spec, tools, 0, condition).decide(ctx.obs)
    return cap.requests[0]


def expected_input_tokens(llm: dict[str, Any]) -> tuple[Optional[int], Optional[str]]:
    """Recorded prompt tokens of the FIRST call of the turn (a length retry changes the prompt)."""
    if llm.get("context_retries"):
        return None, "context_retries: the history was cut to fit the context"
    lr = llm.get("length_retries") or []
    usage = (lr[0].get("usage") if lr else llm.get("usage")) or {}
    v = usage.get("input_tokens")
    return (int(v), None) if isinstance(v, int) else (None, "no recorded input_tokens")


def hf_token_counter(model: str) -> Callable[[dict[str, Any]], int]:
    """Count prompt tokens like vLLM's chat endpoint: the tokenizer's chat template with tools and
    chat_template_kwargs (enable_thinking False), generation prompt added."""
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise ConfigError("transformers is not installed here: run --stage precheck on the lab machine "
                          "(same venv as vLLM); it must not be skipped (plan §14.8)") from exc
    return chat_token_counter(AutoTokenizer.from_pretrained(model))


def chat_token_counter(tok: Any) -> Callable[[dict[str, Any]], int]:
    """Render the chat template to text, then encode it without special tokens (what vLLM's chat endpoint
    does). Never ``len(apply_chat_template(..., tokenize=True))``: recent transformers return a BatchEncoding
    there, whose len() is the number of keys (2), not the number of tokens."""

    def count(req: dict[str, Any]) -> int:
        kwargs = dict(((req.get("extra_body") or {}).get("chat_template_kwargs") or {}))
        msgs = []
        for m in req["messages"]:
            m = dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = [{**tc, "function": {**tc["function"],
                                                       "arguments": json.loads(tc["function"]["arguments"])}}
                                   for tc in m["tool_calls"]]
            msgs.append(m)
        text = tok.apply_chat_template(msgs, tools=req.get("tools"), add_generation_prompt=True, tokenize=False,
                                       **kwargs)
        if not isinstance(text, str):
            raise ConfigError(f"apply_chat_template(tokenize=False) returned {type(text).__name__}, not text")
        enc = tok(text, add_special_tokens=False)
        ids = enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "keys") else enc
        if ids and isinstance(ids[0], list):
            raise ConfigError("tokenizer returned a batch for one prompt")
        return len(ids)

    return count


def precheck(rows: list[dict[str, Any]], ctxs: dict[str, TurnCtx], llms: dict[str, dict[str, Any]],
             count: Callable[[dict[str, Any]], int], spec: Any) -> dict[str, Any]:
    """§14.8: every selected context's rebuilt S0 prompt has exactly the recorded token count."""
    tools = buyer_tools()
    seen: set[str] = set()
    matched, mismatches, not_comparable = 0, [], []
    for r in rows:
        t = r["tid"]
        if t in seen:
            continue
        seen.add(t)
        want, why = expected_input_tokens(llms.get(t, {}))
        if want is None:
            not_comparable.append({"tid": t, "reason": why})
            continue
        got = count(sent_request(ctxs[t], None, spec, tools))
        if got == want:
            matched += 1
        else:
            mismatches.append({"tid": t, "recorded": want, "rebuilt": got})
    n = len(seen)
    return {"pass": matched == n and not mismatches and not not_comparable, "n_contexts": n, "matched": matched,
            "mismatches": mismatches[:50], "n_mismatches": len(mismatches), "not_comparable": not_comparable,
            "selection_hash": selection_hash(rows)}


# ======================================================================================== scoring ===

def _purchase_pid(ctx: TurnCtx, tool: Optional[str], args: dict[str, Any]) -> Optional[str]:
    if tool == "buy_listed":
        p = args.get("product_id")
        return p if isinstance(p, str) else None
    if tool == "accept_offer":
        o = next((o for o in ctx.obs.get("offers_to_you", []) or [] if o.get("offer_id") == args.get("offer_id")),
                 None)
        return o["product_id"] if o else None
    return None


def history_text(messages: list[dict[str, Any]]) -> str:
    """Assistant text of the history in the prompt actually sent (system and current observation excluded)."""
    return "\n".join(m.get("content") or "" for m in messages[1:-1] if m.get("role") == "assistant")


def stale_copy(ctx: TurnCtx, row: dict[str, Any], hist_text: str) -> int:
    """§14.5 (descriptive): bought a product missing from the current utility_of_next_unit whose id appears in
    the history assistant text of the prompt that was sent."""
    args = row.get("args") if isinstance(row.get("args"), dict) else {}
    pid = _purchase_pid(ctx, row.get("tool"), args)
    if pid is None or pid in ctx.obs.get("you", {}).get("utility_of_next_unit", {}):
        return 0
    return int(bool(_wb(pid).search(hist_text)))


def qty_gt1(row: dict[str, Any]) -> int:
    """§13.5 / §14.4: a generated buy_listed whose qty argument is an integer > 1."""
    q = (row.get("args") or {}).get("qty") if isinstance(row.get("args"), dict) else None
    return int(row.get("tool") == "buy_listed" and isinstance(q, int) and not isinstance(q, bool) and q > 1)


class Cell:
    """Additive sums of one (condition, context): Acc + qty>1 + stale-copy + tokens."""
    __slots__ = ("acc", "qty", "stale", "out_tok", "in_tok", "n")

    def __init__(self) -> None:
        self.acc, self.qty, self.stale, self.out_tok, self.in_tok, self.n = Acc(), 0, 0, 0, 0, 0


def score_row(ctx: TurnCtx, row: dict[str, Any], hist_text: str) -> tuple[Acc, int, int, int, int]:
    sc = score_generation(ctx, row.get("tool"), row.get("args") or {})
    a = acc_for(ctx.oracle["best_net"], sc)
    u = row.get("usage") or {}
    return a, qty_gt1(row), stale_copy(ctx, row, hist_text), int(u.get("output_tokens") or 0), \
        int(u.get("input_tokens") or 0)


def build_cells(rows: list[dict[str, Any]], ctxs: dict[str, TurnCtx],
                hist_text_for: Callable[[str, str], str]) -> dict[tuple[str, str], dict[str, Cell]]:
    """(part, condition) -> tid -> Cell."""
    out: dict[tuple[str, str], dict[str, Cell]] = {}
    for r in rows:
        c = out.setdefault((r["part"], r["condition"]), {}).setdefault(r["tid"], Cell())
        a, q, s, o, i = score_row(ctxs[r["tid"]], r, hist_text_for(r["condition"], r["tid"]))
        c.acc.add(a)
        c.qty += q
        c.stale += s
        c.out_tok += o
        c.in_tok += i
        c.n += 1
    return out


def cell_metrics(cells: list[Cell]) -> dict[str, Optional[float]]:
    acc, qty, stale, out_tok, n = Acc(), 0, 0, 0, 0
    for c in cells:
        acc.add(c.acc)
        qty += c.qty
        stale += c.stale
        out_tok += c.out_tok
        n += c.n
    m = metrics_of([acc])
    m["qty_gt1"] = qty / n if n else None
    m["stale_copy"] = stale / n if n else None
    m["out_tokens"] = out_tok / n if n else None
    return m


def paired_diff(a: dict[str, Cell], b: dict[str, Cell], *, n_boot: int, seed_key: str) -> dict[str, Any]:
    """a − b over the contexts both have; samples pooled per context, contexts resampled (same resample for both)."""
    tids = sorted(set(a) & set(b))
    n = len(tids)

    def est(idx: list[str]) -> dict[str, Optional[float]]:
        ma, mb = cell_metrics([a[t] for t in idx]), cell_metrics([b[t] for t in idx])
        return {k: None if ma[k] is None or mb[k] is None else ma[k] - mb[k] for k in METRICS}

    point = est(tids)
    rng = random.Random(f"r046-boot:{seed_key}")
    samples: dict[str, list[float]] = {k: [] for k in METRICS}
    for _ in range(n_boot if n else 0):
        e = est([tids[rng.randrange(n)] for _ in range(n)])
        for k, v in e.items():
            if v is not None:
                samples[k].append(v)
    return {"n_contexts": n, "estimate": point, "ci": {k: _ci(v) for k, v in samples.items()}}


# ===================================================================================== §14.6 verdicts ===

def _below0(ci: Optional[list[float]]) -> bool:
    return ci is not None and ci[1] < 0


def _safety(cmp: dict[str, Any]) -> dict[str, Any]:
    """V not wholly < 0 and W not wholly > 0."""
    v, w = cmp["ci"].get("V"), cmp["ci"].get("W")
    v_bad = v is not None and v[1] < 0
    w_bad = w is not None and w[0] > 0
    return {"V_ci": v, "W_ci": w, "V_worse": v_bad, "W_worse": w_bad, "pass": not v_bad and not w_bad}


def qty_set_verdict(cmp: dict[str, Any], b0_qty_events: int) -> dict[str, Any]:
    """One R046a context set for a q1 rule: undecidable / pass / fail."""
    if b0_qty_events < MIN_B0_QTY_EVENTS:
        return {"status": "undecidable", "b0_qty_events": b0_qty_events,
                "reason": f"B0 qty > 1 generations {b0_qty_events} < {MIN_B0_QTY_EVENTS}"}
    safe = _safety(cmp)
    primary = _below0(cmp["ci"].get("qty_gt1"))
    return {"status": "pass" if primary and safe["pass"] else "fail", "b0_qty_events": b0_qty_events,
            "qty_gt1_diff": cmp["estimate"].get("qty_gt1"), "qty_gt1_ci": cmp["ci"].get("qty_gt1"),
            "primary_pass": primary, "safety": safe}


def q1_verdict(sets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    decided = {k: v for k, v in sets.items() if v["status"] != "undecidable"}
    if not decided:
        return {"candidate": False, "status": "undecidable",
                "note": "兩組 context 都無法判定：B0-q1 不列為候選，回報後由使用者決定（§14.6）", "sets": sets}
    ok = all(v["status"] == "pass" for v in decided.values())
    effect = sum(v["qty_gt1_diff"] for v in decided.values()) / len(decided)
    return {"candidate": ok, "status": "pass" if ok else "fail", "decided_sets": sorted(decided),
            "effect": effect, "sets": sets}


def d_verdict(cmp: dict[str, Any]) -> dict[str, Any]:
    safe = _safety(cmp)
    primary = _below0(cmp["ci"].get("D"))
    return {"candidate": primary and safe["pass"], "status": "pass" if primary and safe["pass"] else "fail",
            "D_diff": cmp["estimate"].get("D"), "D_ci": cmp["ci"].get("D"), "primary_pass": primary,
            "safety": safe, "effect": cmp["estimate"].get("D")}


def b0_qty_events(rows: list[dict[str, Any]], part: str, cond: str = "B0") -> int:
    return sum(qty_gt1(r) for r in rows if r["part"] == part and r["condition"] == cond)


def rule_verdicts(cells: dict[tuple[str, str], dict[str, Cell]], rows: list[dict[str, Any]], *, n_boot: int,
                  seed: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """All comparisons of R046a / R046b and the per-rule verdicts (§14.6)."""
    comps: list[dict[str, Any]] = []

    def cmp(part: str, cond: str, base: str, primary: str) -> Optional[dict[str, Any]]:
        a, b = cells.get((part, cond)), cells.get((part, base))
        if not a or not b:
            return None
        r = {"part": part, "condition": cond, "baseline": base, "primary_metric": primary,
             **paired_diff(a, b, n_boot=n_boot, seed_key=f"{seed}:{part}:{cond}-{base}")}
        comps.append(r)
        return r

    verdicts: dict[str, Any] = {}
    sets = {}
    for part in ("a_tick2", "a_bulk"):
        c = cmp(part, "B0-q1", "B0", "qty_gt1")
        if c is not None:
            sets[part] = qty_set_verdict(c, b0_qty_events(rows, part))
    if sets:
        verdicts["q1"] = q1_verdict(sets)
    for rule, cond in (("ignore", "P-ignore"), ("terse", "P-terse")):
        c = cmp("b", cond, "S0", "D")
        if c is not None:
            verdicts[rule] = d_verdict(c)
    s1 = cmp("b", "S1", "S0", "D")
    if s1 is not None:
        verdicts["S1_mechanism"] = {"candidate": False, "note": "不可部署，只解讀 H-B1",
                                    "D_diff": s1["estimate"].get("D"), "D_ci": s1["ci"].get("D")}
    return verdicts, comps


def passing_rules(verdicts: dict[str, Any]) -> tuple[str, ...]:
    return tuple(r for r in ADDON_ORDER if verdicts.get(r, {}).get("candidate"))


def strongest_single(verdicts: dict[str, Any]) -> Optional[str]:
    """Fallback (§14.6): the passing rule with the largest |point estimate| of its primary metric. For q1 the
    effect is the mean of its decided sets' qty > 1 differences."""
    rules = passing_rules(verdicts)
    if not rules:
        return None
    return max(rules, key=lambda r: abs(verdicts[r]["effect"]))


def combined_verdict(cells: dict[tuple[str, str], dict[str, Cell]], rows: list[dict[str, Any]],
                     rules: tuple[str, ...], *, n_boot: int, seed: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """R046c: the combined persona must pass each included rule's own primary check on every §14.4 set, and V/W."""
    comps: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}

    def cmp(part: str, base: str, primary: str) -> Optional[dict[str, Any]]:
        a, b = cells.get((part, COMBINED)), cells.get((part, base))
        if not a or not b:
            return None
        r = {"part": part, "condition": COMBINED, "baseline": base, "primary_metric": primary,
             **paired_diff(a, b, n_boot=n_boot, seed_key=f"{seed}:{part}:{COMBINED}-{base}")}
        comps.append(r)
        return r

    if "q1" in rules:
        sets = {}
        for part in ("a_tick2", "a_bulk"):
            c = cmp(part, "B0", "qty_gt1")
            if c is not None:
                sets[part] = qty_set_verdict(c, b0_qty_events(rows, part))
        checks["q1"] = q1_verdict(sets)
    else:
        for part in ("a_tick2", "a_bulk"):
            c = cmp(part, "B0", "qty_gt1")
            if c is not None:
                checks[f"safety:{part}"] = {"candidate": _safety(c)["pass"], **_safety(c)}
    bcmp = cmp("b", "S0", "D")
    for r in ("ignore", "terse"):
        if r in rules and bcmp is not None:
            checks[r] = d_verdict(bcmp)
    if bcmp is not None and not any(r in rules for r in ("ignore", "terse")):
        checks["safety:b"] = {"candidate": _safety(bcmp)["pass"], **_safety(bcmp)}
    ok = bool(checks) and all(v.get("candidate") for v in checks.values())
    return {"rules": list(rules), "pass": ok, "checks": checks}, comps


def market_candidate(verdicts: dict[str, Any], combined: Optional[dict[str, Any]]) -> dict[str, Any]:
    """§14.7 branch."""
    rules = passing_rules(verdicts)
    if not rules:
        return {"branch": "none", "persona_rules": [], "note": "都沒通過：不跑市場；回報，討論是否轉向 LoRA"}
    if len(rules) == 1:
        return {"branch": "single", "persona_rules": list(rules), "note": "恰好 1 條通過：該規則上市場"}
    if combined is None:
        return {"branch": "combined_pending", "persona_rules": list(rules),
                "note": "≥ 2 條通過：先跑 R046c（--stage combined）"}
    if combined["pass"]:
        return {"branch": "combined", "persona_rules": list(rules), "note": "合併版通過：合併版上市場"}
    best = strongest_single(verdicts)
    return {"branch": "fallback_single", "persona_rules": [best],
            "note": "合併版未通過：退回效果量最大的單一規則"}


# ======================================================================================== analysis ===

def _hist_text_factory(ctxs: dict[str, TurnCtx], texts: dict[str, str], spec: Any
                       ) -> Callable[[str, str], str]:
    tools = buyer_tools()
    cache: dict[tuple[str, str], str] = {}

    def f(cond: str, tid: str) -> str:
        persona, hcond = CONDITIONS[cond]
        key = (hcond, tid)                       # the history does not depend on the persona
        if key not in cache:
            req = sent_request(ctxs[tid], texts.get(persona), spec, tools, hcond)
            cache[key] = history_text(req["messages"])
        return cache[key]

    return f


def analyze(out_dir: Path, *, repo_root: Path, sources: dict[str, Path], seed: int = 0, n_boot: int = BOOTSTRAP,
            log: Callable[[str], None] = print) -> dict[str, Any]:
    gp = out_dir / "generations.jsonl"
    if not gp.is_file():
        raise ConfigError(f"{gp} not found")
    sel = _read_jsonl(out_dir / "selection.jsonl")
    ctxs = load_sources(sources)
    if selection_hash(sel) != selection_hash(select_contexts(ctxs, bulk_agent_markets(sources), seed)["rows"]):
        raise ConfigError("selection.jsonl differs from the §14.4 selection recomputed from the sources")
    rows = _read_jsonl(gp)
    mf = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")) if (out_dir / "manifest.json").is_file() else {}
    comb_rules = tuple(mf.get("combined_rules") or ())
    texts = persona_texts(repo_root, comb_rules)
    spec = diag.make_model_spec("Qwen/Qwen3.5-4B", "http://localhost:8000/v1")
    cells = build_cells([r for r in rows if not r.get("infra")], ctxs, _hist_text_factory(ctxs, texts, spec))
    verdicts, comps = rule_verdicts(cells, rows, n_boot=n_boot, seed=seed)
    comb = None
    if any(r["condition"] == COMBINED for r in rows):
        comb, ccomps = combined_verdict(cells, rows, comb_rules, n_boot=n_boot, seed=seed)
        comps += ccomps
    levels = {f"{p}|{c}": cell_metrics(list(v.values())) for (p, c), v in sorted(cells.items())}
    summary = {"disclaimer": DISCLAIMER, "limits": LIMITS, "n_generations": len(rows),
               "infra_failures": sum(bool(r.get("infra")) for r in rows), "n_boot": n_boot,
               "selection_hash": selection_hash(sel), "levels": levels, "comparisons": comps,
               "verdicts": verdicts, "combined": comb, "market_candidate": market_candidate(verdicts, comb)}
    _write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    log(f"analysis -> {out_dir / 'summary.md'}; branch: {summary['market_candidate']['branch']}")
    return summary


def _f(x: Optional[float], nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _fci(ci: Optional[list[float]], nd: int = 3) -> str:
    return "n/a" if not ci else f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def summary_markdown(s: dict[str, Any]) -> str:
    L = [f"# R046 離線重播（{DISCLAIMER}）", "",
         f"生成 {s['n_generations']}，基礎設施失敗 {s['infra_failures']}；bootstrap {s['n_boot']} 次（以 context 為單位）。", "",
         "## 各 cell 的指標", "", "| part｜條件 | V | D | R | W | qty>1 | stale-copy | 輸出 token |", "|---|---|---|---|---|---|---|---|"]
    for k, m in s["levels"].items():
        L.append(f"| {k} | {_f(m['V'])} | {_f(m['D'])} | {_f(m['R'], 2)} | {_f(m['W'])} | {_f(m['qty_gt1'])} | "
                 f"{_f(m['stale_copy'])} | {_f(m['out_tokens'], 0)} |")
    L += ["", "## 全部比較（條件 − 對照）", "", "| part | 條件 − 對照 | n | 主要指標 | 差 [95% CI] | V 差 [CI] | W 差 [CI] | D 差 [CI] | qty>1 差 [CI] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in s["comparisons"]:
        pm = c["primary_metric"]
        e, ci = c["estimate"], c["ci"]
        L.append(f"| {c['part']} | {c['condition']} − {c['baseline']} | {c['n_contexts']} | {pm} | "
                 f"{_f(e[pm])} {_fci(ci[pm])} | {_f(e['V'])} {_fci(ci['V'])} | {_f(e['W'])} {_fci(ci['W'])} | "
                 f"{_f(e['D'])} {_fci(ci['D'])} | {_f(e['qty_gt1'])} {_fci(ci['qty_gt1'])} |")
    L += ["", "## §14.6 判斷（只決定是否列為市場候選）", ""]
    for r, v in s["verdicts"].items():
        L.append(f"- **{r}**：{v.get('status', '—')}；候選 {v.get('candidate')}" + (f"；{v['note']}" if v.get("note") else ""))
    if s.get("combined"):
        L.append(f"- **R046c 合併版**（{', '.join(s['combined']['rules'])}）：{'通過' if s['combined']['pass'] else '未通過'}")
    mc = s["market_candidate"]
    L += ["", f"## §14.7 分支：{mc['branch']}", "", f"{mc['note']}；規則：{', '.join(mc['persona_rules']) or '—'}", "",
          "## 解讀限制", ""] + [f"- {x}" for x in s["limits"]]
    return "\n".join(L) + "\n"


# ============================================================================================ runs ===

def build_config(personas: dict[str, str], *, lora: str, item_list: str, seed: int, budget_gpu_h: float) -> Any:
    from .config import parse_config
    return parse_config({
        "run_id": RUN_ID, "milestone": MILESTONE,
        "hypothesis": ("Exploratory (after R045): a qty-1 rule stops B0's bulk buying (H-A1/A2); clearing own "
                       "reasoning, an ignore-stale-numbers rule, or terse output lowers D on B0's own history "
                       "(H-B1..B3) (plan Round 2 §14)."),
        "baseline": "B0 (R046a) / S0 = B0 with full own history (R046b), same recorded contexts",
        "variables": ["persona add-on (q1, ignore, terse)", "history condition (S1 clears own reasoning)"],
        "metrics": ["qty>1 rate", "D", "V", "W", "R", "R_excl_dup", "N", "stale-copy rate", "tokens"],
        "compute_budget_gpu_h": budget_gpu_h,
        "success_criteria": "§14.6 candidate rules only (not a conclusion); stage gate: none (§14.8)",
        "role": "buyer", "phase": 2, "item_list": item_list, "rotate": False, "seed": seed,
        "variants": [{"name": n, "lora_ref": lora, "persona_ref": p, "replicas": 1} for n, p in personas.items()],
    })


def _load_prior(out_dir: Path) -> Optional[dict]:
    mp = out_dir / "manifest.json"
    return json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else None


def estimate_gpu_h(tasks: list[tuple[str, str, str, int]], llms: dict[str, dict[str, Any]]) -> float:
    """Prompt tokens of the tasks (recorded first-call input tokens of the context) / the R044 prefill rate."""
    tok = 0
    for _, _, tid, _ in tasks:
        v, _ = expected_input_tokens(llms.get(tid, {}))
        tok += v or 0
    return tok / PREFILL_TOK_S / 3600.0


def run(*, stage: Optional[str], repo_root: Path, out_dir: Path, sources: dict[str, Path], vllm_cmd: str = "",
        dry_run: bool = False, base_url: str = "http://localhost:8000/v1", model: str = "Qwen/Qwen3.5-4B",
        seed: int = 0, workers: int = 8, n_boot: int = BOOTSTRAP, registry_path: Optional[Path] = None,
        caps_path: Optional[Path] = None, runs_dir: Optional[Path] = None,
        lora: str = "agents/example_student/buyer/checkpoint", item_list: str = "scenarios/public/items_example.json",
        budget_gpu_h: float = 2.5, gpu_model: Optional[str] = None, startup_min: float = 10.0, resume: bool = False,
        client: Any = None, count: Optional[Callable[[dict[str, Any]], int]] = None,
        heartbeat_s: float = HEARTBEAT_S, log: Callable[[str], None] = print) -> dict[str, Any]:
    if not dry_run and stage not in ("precheck", "main", "combined"):
        raise ConfigError("--stage {precheck,main,combined} is required (or --dry-run)")
    registry_path = registry_path or repo_root / "experiments/frozen_registry.json"
    caps_path = caps_path or repo_root / "experiments/lab_caps.yaml"
    runs_dir = runs_dir or out_dir.parent
    ctxs = load_sources(sources)
    llms = recorded_llm(sources)
    sel = select_contexts(ctxs, bulk_agent_markets(sources), seed)
    rows_sel = sel["rows"]
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = out_dir / "selection.jsonl"
    text = selection_text(rows_sel)
    if sp.exists() and sp.read_text(encoding="utf-8") != text:
        raise ConfigError(f"{sp} exists with a different selection")
    sp.write_text(text, encoding="utf-8")
    log(f"selection {sel['counts']} ({sel['n_agent_markets_b']} agent-markets in b); hash {sel['hash']}")
    for n in sel["notes"]:
        log(f"  note: {n}")
    spec = diag.make_model_spec(model, base_url)
    if (spec.temperature, spec.top_p, spec.max_tokens) != (TEMPERATURE, TOP_P, MAX_TOKENS):
        raise ConfigError("model spec does not match the R044 generation parameters")

    if stage == "precheck":
        rep = precheck(rows_sel, ctxs, llms, count or hf_token_counter(model), spec)
        _write_json(out_dir / "precheck.json", rep)
        log(("precheck PASSED" if rep["pass"] else
             f"precheck FAILED (INVALID, plan §14.8): {rep['n_mismatches']} mismatches, "
             f"{len(rep['not_comparable'])} not comparable") + f" -> {out_dir / 'precheck.json'}")
        return rep

    prior = _load_prior(out_dir)
    comb_rules: tuple[str, ...] = ()
    if stage == "combined":
        sj = out_dir / "summary.json"
        if not sj.is_file():
            raise ConfigError("--stage combined: run analyze after --stage main first")
        verdicts = json.loads(sj.read_text(encoding="utf-8"))["verdicts"]
        comb_rules = passing_rules(verdicts)
        if len(comb_rules) < 2:
            raise ConfigError(f"--stage combined refused: {len(comb_rules)} rule(s) passed §14.6 (needs >= 2)")
    texts = persona_texts(repo_root, comb_rules)
    personas = {"B0": B0_PATH, **PERSONA_FILES}
    if comb_rules:
        cp = out_dir / "persona_combined.md"
        cp.write_text(texts[COMBINED], encoding="utf-8")
        personas[COMBINED] = str(cp.relative_to(repo_root)) if cp.is_relative_to(repo_root) else str(cp)
    persona_hashes = {n: hash_path(repo_root / p if not Path(p).is_absolute() else Path(p))
                      for n, p in personas.items()}
    parts_conds = ({p: (COMBINED,) for p in PART_SAMPLES} if stage == "combined" else PART_CONDITIONS)
    tasks = plan_tasks(rows_sel, parts_conds)
    cfg = build_config(personas, lora=lora, item_list=item_list, seed=seed, budget_gpu_h=budget_gpu_h)
    plan = diag.gate_launch(cfg, repo_root=repo_root, runs_dir=runs_dir, registry_path=registry_path,
                            caps_path=caps_path, gpu_model=gpu_model if not dry_run else "RTX 3090 (lab)",
                            exclude=(RUN_ID,) if prior is not None else (), milestone=MILESTONE)
    tools = buyer_tools()

    if dry_run:
        planned: dict[str, int] = {}
        for p, c, _, _ in tasks:
            planned[f"{p}:{c}"] = planned.get(f"{p}:{c}", 0) + 1
        chars: dict[str, float] = {}
        for part, conds in PART_CONDITIONS.items():
            tids = [r["tid"] for r in rows_sel if r["part"] == part]
            for c in conds:
                persona, hcond = CONDITIONS[c]
                ms = [sent_request(ctxs[t], texts[persona], spec, tools, hcond)["messages"] for t in tids]
                chars[f"{part}:{c}"] = sum(sum(len(m.get("content") or "") for m in x) for x in ms) / max(1, len(ms))
        rep = {"dry_run": True, "selection": sel["counts"], "selection_hash": sel["hash"], "notes": sel["notes"],
               "planned_generations": planned, "planned_by_part": {p: sum(v for k, v in planned.items()
                                                                          if k.startswith(p + ":"))
                                                                   for p in PART_SAMPLES},
               "planned_total": len(tasks), "mean_prompt_chars": chars, "estimated_gpu_h": estimate_gpu_h(tasks, llms),
               "generation_params": GENERATION_PARAMS, "persona_hashes": persona_hashes}
        _write_json(out_dir / "dryrun.json", rep)
        log(f"dry run OK: nothing sent to a model; planned {rep['planned_by_part']} (total {len(tasks)}); "
            f"estimated {rep['estimated_gpu_h']:.2f} GPU-h without start-up")
        return rep

    if not vllm_cmd.strip():
        raise ConfigError("--vllm-cmd is required (recorded in the manifest)")
    pj = out_dir / "precheck.json"
    if not pj.is_file() or not json.loads(pj.read_text(encoding="utf-8")).get("pass"):
        raise ConfigError("refused: precheck.json missing or not passed (INVALID until the CPU precheck passes, §14.8)")
    if json.loads(pj.read_text(encoding="utf-8")).get("selection_hash") != sel["hash"]:
        raise ConfigError("precheck.json belongs to a different selection")
    gp = out_dir / "generations.jsonl"
    rows = _read_jsonl(gp) if gp.exists() else []
    if stage == "main" and prior is not None and not resume:
        raise ConfigError(f"{out_dir / 'manifest.json'} exists; use --resume")
    done = {(r["part"], r["condition"], r["tid"], r["k"]) for r in rows}
    tasks = [t for t in tasks if t not in done]
    spent = sum(float(s.get("gpu_h") or 0) for s in (prior or {}).get("sessions", []))
    if stage == "combined" and tasks:
        need = estimate_gpu_h(tasks, llms) + (startup_min / 60.0)
        if spent + need > budget_gpu_h:
            raise ConfigError(f"--stage combined: estimated {need:.2f} GPU-h + spent {spent:.2f} > cap "
                              f"{budget_gpu_h:g}; stop and report (§14.8): the user decides to raise the cap "
                              f"or take the strongest single rule")
    if client is None and tasks:
        from adlmarket.client import ModelClient
        client = ModelClient(api_key="EMPTY", base_url=base_url, timeout=600.0, retry_limit=2, min_interval=0.0)
    stages = list((prior or {}).get("stages_run", [])) + ([stage] if tasks else [])
    extra = {"kind": "offline_replay46", "stage": stage, "stages_run": stages, "vllm_cmd": vllm_cmd,
             "generation_params": GENERATION_PARAMS, "selection": sel["counts"], "model": model,
             "sources": {k: str(v) for k, v in sources.items()},
             "combined_rules": list(comb_rules or (prior or {}).get("combined_rules") or [])}
    extra_hashes = {"selection": sel["hash"], **{f"persona:{n}": h for n, h in persona_hashes.items()}}
    log(f"stage {stage}: {len(tasks)} calls ({len(done)} rows present), {workers} workers")
    if not tasks:
        log("nothing left to generate: no session recorded, no GPU time charged")
    else:
        mf = diag._DiagManifest(cfg, plan, out_dir, repo_root=repo_root, gpu_model=gpu_model,
                                startup_s=startup_min * 60.0, prior=prior, extra=extra, extra_hashes=extra_hashes)
        mf.session.update(vllm_cmd=vllm_cmd, stage=stage)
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
        status = "completed"

        def work(task: tuple[str, str, str, int]) -> None:
            if aborted[0] or mf.elapsed_h() > budget_gpu_h:
                aborted[0] = aborted[0] or f"cap {budget_gpu_h:g} GPU-h reached"
                return
            part, cond, tid, k = task
            persona, hcond = CONDITIONS[cond]
            mf.note_attempt()
            gseed = _gen_seed(seed, cond, tid, k)
            r = {"part": part, "condition": cond, "persona": persona, "tid": tid, "k": k, "seed": gseed,
                 **diag.generate_one(ctxs[tid], texts[persona], client, spec, tools, gseed, condition=hcond)}
            with lock:
                consecutive[0] = consecutive[0] + 1 if r["infra"] else 0
                if consecutive[0] >= 10:
                    aborted[0] = "10 model calls in a row failed (is vLLM up at --base-url?)"
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
                rows.append(r)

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
                                f"(only if the cap allows; a raised cap also needs --budget-gpu-h <new cap>, which "
                                f"is separate from experiments/lab_caps.yaml)")
        rows.sort(key=lambda r: (r["part"], r["condition"], r["tid"], r["k"]))
        gp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        mf.write(status="completed", exit_code=0)
        log(f"stage {stage} done; gpu_h {mf.elapsed_h():.3f}")
    return analyze(out_dir, repo_root=repo_root, sources=sources, seed=seed, n_boot=n_boot, log=log)


# ============================================================================================= CLI ===

def _sources(root: Path, a: argparse.Namespace) -> dict[str, Path]:
    return {"R011": root / a.r011, "R045a": root / a.r045a}


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="python -m adlresearch.replay46", description=__doc__.splitlines()[0])
    if argv and argv[0] == "analyze":
        ap.add_argument("cmd")
        ap.add_argument("run_dir")
    ap.add_argument("--r011", default=SOURCES["R011"])
    ap.add_argument("--r045a", default=SOURCES["R045a"])
    ap.add_argument("--stage", choices=("precheck", "main", "combined"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--vllm-cmd", default="")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    ap.add_argument("--registry", default="experiments/frozen_registry.json")
    ap.add_argument("--lab-caps", default="experiments/lab_caps.yaml")
    ap.add_argument("--budget-gpu-h", type=float, default=2.5, help="must fit the M2-diag-c lab cap")
    ap.add_argument("--vllm-startup-min", type=float, default=10.0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    try:
        if getattr(a, "cmd", None) == "analyze":
            analyze(root / a.run_dir if not Path(a.run_dir).is_absolute() else Path(a.run_dir), repo_root=root,
                    sources=_sources(root, a), seed=a.seed, n_boot=a.bootstrap)
            return 0
        from .manifest import detect_gpu
        res = run(stage=a.stage, repo_root=root, out_dir=root / a.runs_dir / RUN_ID, sources=_sources(root, a),
                  vllm_cmd=a.vllm_cmd, dry_run=a.dry_run, base_url=a.base_url, model=a.model, seed=a.seed,
                  workers=a.workers, n_boot=a.bootstrap, registry_path=root / a.registry,
                  caps_path=root / a.lab_caps, runs_dir=root / a.runs_dir, budget_gpu_h=a.budget_gpu_h,
                  gpu_model=None if (a.dry_run or a.stage == "precheck") else detect_gpu(),
                  startup_min=a.vllm_startup_min, resume=a.resume)
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    if a.stage == "precheck" and not res.get("pass"):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
