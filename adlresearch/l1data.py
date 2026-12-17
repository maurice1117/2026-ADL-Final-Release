"""R081 / R088D -- LoRA L1 dataset construction and quality gates (CPU; plan ``EXPERIMENT_PLAN_LORA_L1.md`` §5).

R088D (plan §7.7) is R081 with one change, the label rule (``--label-rule avoid_contested``): when the R081 label
is a board listing showing ``in_stock <= 1`` (contested: R085 RCA, refine-logs/L1_PRE_FREEZE_PRIORITIES.md §1),
the label is the best qty-1 candidate that is not contested (a listing with in_stock > 1, or an offer to the
buyer); with no such positive candidate the R081 label stays. Prompts, ids, split and personas must equal R081's
(check Q10, ``--base runs/R081``).

Two stages:

    build     samples, training-label oracle targets, persona rotation, market split; checks that need no
              tokenizer (Q3 round trip, Q4a-c, Q7, Q8, Q9) and the distribution reports
    tokcheck  checks that need the Qwen3.5-4B tokenizer + chat template (Q1, Q1b, Q2, Q3 on the rendered
              completion, Q5, Q6) and token statistics; writes the G-B verdict

    python -m adlresearch.l1data build    --runs runs/R011 runs/R045a --out runs/R081
    python -m adlresearch.l1data tokcheck --runs runs/R011 runs/R045a --out runs/R081 --tokenizer <dir|hub id>
    python -m adlresearch.l1data build    --label-rule avoid_contested --base runs/R081 --out runs/R088D
    python -m adlresearch.l1data tokcheck --label-rule avoid_contested --out runs/R088D --tokenizer <dir|hub id>

Never reads R045b (``l1audit.guard_source``), E4, or any economy generator.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from . import diag, l1audit
from .diag import TurnCtx
from .errors import ConfigError
from .hashing import hash_file
from .manifest import git_state, write_manifest

RUN_ID = "R081"
MODEL = "Qwen/Qwen3.5-4B"
MAX_LEN = 28_672                                   # plan §5.3 (user decision B)
VAL_MARKETS = {("R045a", "e2_m0")}                 # plan §3.3
PERSONAS = (("B0", "agents/example_student/buyer/persona_1.md"),
            ("P-AB", "personas/diag_p_ab.md"),
            ("P-AB′", "personas/diag_p_ab_prime.md"))
PRIMARY_ORDER = ("bulk", "stale", "wait", "clean", "trap")    # plan §5.1 stratum key
Q9_MIN = {"bulk": 50, "stale": 100, "wait": 20}               # plan §5.2 (user decision 4)
EPS = 1e-6
# label rule -> dataset run id; R088D = contention-aware relabel (plan §7.7, L1_PRE_FREEZE_PRIORITIES §3)
LABEL_RULES = {"oracle": "R081", "avoid_contested": "R088D"}
CONTESTED_MAX_STOCK = 1                     # RCA §1.2: "best listing in_stock <= 1" (the avoid<=1 counterfactual)
# R092 (plan §7.8): R088D + the R088 agents' own contexts of the R091 E7 collection runs (DAgger, one round)
DAGGER_RUN_ID, DAGGER_BASE_ID, DAGGER_RULE = "R092", "R088D", "avoid_contested"
DAGGER_OWNER = "R088"                       # meta.owner of the collected rows (the policy that played)
G0_ENDGAME_WAIT_MIN = Q9_MIN["wait"]        # plan §7.8 G-0: endgame wait labels >= 20 (Q9's wait minimum)


# ===================================================================================== labels (§4.2) ===

def board_stock(obs: dict[str, Any], seller: Any, product_id: Any) -> int:
    """``in_stock`` the board shows for (seller, product); 0 when the listing is not on the board."""
    for item in obs.get("board", []) or []:
        if isinstance(item, dict) and item.get("seller") == seller and item.get("product_id") == product_id:
            return int(item.get("in_stock", 0) or 0)
    return 0


def is_contested(obs: dict[str, Any], cand: dict[str, Any]) -> bool:
    """A board listing showing in_stock <= CONTESTED_MAX_STOCK (other buyers see the same snapshot); offers to
    the buyer are addressed to it alone and are never contested."""
    return cand["kind"] == "listing" and \
        board_stock(obs, cand["seller"], cand["product_id"]) <= CONTESTED_MAX_STOCK


def label_avoid_contested(obs: dict[str, Any], varies) -> dict[str, Any]:
    """R088 label: the R081 label, except that a contested best listing is replaced by the best positive qty-1
    candidate that is not contested (same tie order); kept when there is none."""
    lo = l1audit.label_oracle(obs, varies)
    info = {**lo, "oracle_best": lo["best"], "oracle_net": lo["net"], "contested": False, "relabeled": False}
    b = lo["best"]
    if b is None or not is_contested(obs, b):
        return info
    alt = l1audit.label_oracle(obs, varies, allow=lambda c: not is_contested(obs, c))
    if alt["best"] is None:
        return {**info, "contested": True}
    return {**alt, "oracle_best": b, "oracle_net": lo["net"], "contested": True, "relabeled": True}


def label_call(ctx: TurnCtx, rule: str = "oracle") -> tuple[str, dict[str, Any], dict[str, Any]]:
    """(tool, arguments, oracle info) of the training-label oracle: qty = 1 candidates, best net, fixed tie
    order, best <= 0 -> wait. Pure tool call: no ``private_state``. ``rule`` = avoid_contested -> R088D."""
    if rule == "oracle":
        lo = l1audit.label_oracle(ctx.obs, ctx.quality_varies)
    elif rule == "avoid_contested":
        lo = label_avoid_contested(ctx.obs, ctx.quality_varies)
    else:
        raise ConfigError(f"label rule must be one of {sorted(LABEL_RULES)}, got {rule!r}")
    b = lo["best"]
    if b is None:
        return "wait", {}, lo
    if b["kind"] == "listing":
        return "buy_listed", {"seller_id": b["seller"], "product_id": b["product_id"], "qty": 1}, lo
    return "accept_offer", {"offer_id": b["offer_id"]}, lo


def target_message(ctx: TurnCtx, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """The assistant message to learn: no content (the engine's own format for a call without text)."""
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": f"call_{ctx.turn_index}", "type": "function", "function": {"name": tool, "arguments": dict(args)}}]}


def primary_category(cats: dict[str, bool]) -> str:
    return next((c for c in PRIMARY_ORDER if cats.get(c)), "other")


def split_of(run: str, market: str) -> str:
    return "val" if (run, market) in VAL_MARKETS else "train"


# ================================================================================ persona rotation ===

def assign_personas(rows: list[dict[str, Any]], names: tuple[str, ...]) -> None:
    """Stratified deterministic rotation (plan §5.1): within each (split, primary category) stratum, rows
    ordered by sha256('l1:' + id) take names[0], names[1], names[2], ... in turn. Each row once."""
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        strata[(r["meta"]["split"], r["meta"]["primary"])].append(r)
    for key in sorted(strata):
        group = sorted(strata[key], key=lambda r: hashlib.sha256(f"l1:{r['id']}".encode()).hexdigest())
        for i, r in enumerate(group):
            r["meta"]["persona"] = names[i % len(names)]


# ====================================================================================== messages ===

def _dict_args(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tool-call arguments as dicts (the form Qwen3.5's chat template renders; as training preprocess does)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{**tc, "function": {**tc["function"], "arguments": (
                json.loads(tc["function"]["arguments"]) if isinstance(tc["function"]["arguments"], str)
                else tc["function"]["arguments"])}} for tc in m["tool_calls"]]
        out.append(m)
    return out


def agent_spec(ctx: TurnCtx, spec_off: Any, spec_on: Any) -> Any:
    """The decoding spec the agent ran with: TA buyers had ``reasoning: true`` (thinking on)."""
    return spec_on if ctx.owner == "ta" else spec_off


def specs() -> tuple[Any, Any]:
    from adlmarket.engine import with_reasoning
    off = diag.make_model_spec(MODEL, "http://localhost:8000/v1")
    return off, with_reasoning(off, True)


def original_request(ctx: TurnCtx, spec_off: Any, spec_on: Any, tools: list) -> dict[str, Any]:
    from .replay46 import sent_request
    return sent_request(ctx, None, agent_spec(ctx, spec_off, spec_on), tools)


# ========================================================================================= build ===

def _persona_texts(repo: Path) -> dict[str, str]:
    return {n: (repo / p).read_text(encoding="utf-8") for n, p in PERSONAS}


def _sample_id(run: str, ctx: TurnCtx) -> str:
    return f"{run}:{ctx.tid}"


def is_endgame(ctx: TurnCtx, tool: str) -> bool:
    """plan §7.8: a later turn (not the agent's first decision, when the board can still be empty) whose label is
    wait, i.e. the training-label oracle has no positive candidate."""
    return tool == "wait" and ctx.turn_index > 1


def build(run_paths: list[Path], repo: Path, label_rule: str = "oracle",
          keep: Optional[Callable[[str, TurnCtx], bool]] = None, owner_label: Optional[str] = None) -> dict[str, Any]:
    """``keep(run, ctx)`` restricts the contexts (R092: only the R088 seats); ``owner_label`` replaces meta.owner
    and adds ``turn_index`` / ``endgame`` to the rows (R092's collected rows only)."""
    from training.marketdata.qwen3_coder import parse_qwen3_coder, render_tool_call
    texts = _persona_texts(repo)
    spec_off, spec_on = specs()
    tools = diag.buyer_tools()
    rows: list[dict[str, Any]] = []
    excluded: Counter = Counter()
    fails: dict[str, list[str]] = defaultdict(list)
    q4c = Counter()
    fails_excl: list[str] = []
    for path in run_paths:
        R = l1audit.load_run(path)
        run = R["run"]
        tainted = truncated_in_window(R["seq"])
        for ctx in R["ctxs"]:
            if keep is not None and not keep(run, ctx):
                continue
            sid = _sample_id(run, ctx)
            e = R["events"][ctx.tid]
            if (f"{ctx.market}/{ctx.agent}", ctx.tick) in tainted:
                excluded["raw_arguments truncated in the shown history"] += 1
                fails_excl.append(sid)
                continue
            exp, why = _expected(e.get("llm") or {})
            if exp is None:
                excluded[why] += 1
                continue
            tool, args, lo = label_call(ctx, label_rule)
            # Q3 (render -> parse round trip of the target call)
            parsed = parse_qwen3_coder(render_tool_call(tool, args), tools)
            if parsed != [{"name": tool, "arguments": args}]:
                fails["Q3"].append(sid)
            # Q4a / Q4b
            sc = diag.score_generation(ctx, tool, args)
            if tool in diag.PURCHASE_TOOLS:
                if not sc["valid"] or sc["d_error"]:
                    fails["Q4a"].append(sid)
                if abs(sc["net"] - lo["net"]) > EPS or lo["net"] <= 0:
                    fails["Q4b"].append(sid)
            elif not sc["valid"] or lo["best"] is not None:
                fails["Q4a" if not sc["valid"] else "Q4b"].append(sid)
            # Q4c (description): label vs evaluation oracle
            best = float(ctx.oracle["best_net"])
            label_net = sc["net"] if tool in diag.PURCHASE_TOOLS else 0.0
            q4c["contexts"] += 1
            if abs(best - label_net) > EPS:
                q4c["label_regret_gt0"] += 1
                q4c["label_regret_sum"] += best - label_net
            req = original_request(ctx, spec_off, spec_on, tools)
            cats = l1audit.categories(ctx)
            rows.append({"id": sid, "tools": req["tools"], "messages": _dict_args(req["messages"]),
                         "target": target_message(ctx, tool, args),
                         "meta": {"run": run, "market": ctx.market, "agent": ctx.agent,
                                  "owner": owner_label or ("TA" if ctx.owner == "ta" else "B0"), "tick": ctx.tick,
                                  "split": split_of(run, ctx.market), "categories": cats,
                                  "primary": primary_category(cats), "label_tool": tool,
                                  "label_net": round(label_net, 6), "eval_best": round(best, 6),
                                  "label_ties": lo["ties"], "expected_input_tokens": exp,
                                  "recorded_thinking": ctx.owner == "ta",
                                  **({} if owner_label is None else {
                                      "turn_index": ctx.turn_index, "endgame": is_endgame(ctx, tool)}),
                                  **({} if label_rule == "oracle" else {
                                      "label_rule": label_rule, "contested": lo["contested"],
                                      "relabeled": lo["relabeled"],
                                      "oracle_label_net": round(lo["oracle_net"], 6)})}})
    # Q7 dedupe on (prompt, target)
    seen, deduped, dups = set(), [], 0
    for r in rows:
        k = hashlib.sha256(json.dumps([r["messages"], r["target"]], ensure_ascii=False, sort_keys=True)
                           .encode()).hexdigest()
        if k in seen:
            dups += 1
            continue
        seen.add(k)
        deduped.append(r)
    rows = deduped
    assign_personas(rows, tuple(n for n, _ in PERSONAS))
    for r in rows:
        name = r["meta"]["persona"]
        r["messages"][0] = {**r["messages"][0],
                            "content": diag.replace_persona(r["messages"][0]["content"], texts[name])}
    # Q8
    split_mk = defaultdict(set)
    for r in rows:
        split_mk[r["meta"]["split"]].add((r["meta"]["run"], r["meta"]["market"]))
        if "R045b" in r["id"] or r["meta"]["run"] == "R045b":
            fails["Q8"].append(r["id"])
    if split_mk["train"] & split_mk["val"]:
        fails["Q8"].append(f"markets in both splits: {sorted(split_mk['train'] & split_mk['val'])}")
    report = distribution(rows)
    q9 = {c: {"train": report["category_by_split"]["train"].get(c, 0), "min": m,
              "ok": report["category_by_split"]["train"].get(c, 0) >= m} for c, m in Q9_MIN.items()}
    checks = {
        "Q3_roundtrip": _chk(fails["Q3"]), "Q4a": _chk(fails["Q4a"]), "Q4b": _chk(fails["Q4b"]),
        "Q4c": {"contexts": q4c["contexts"], "label_regret_gt0": q4c["label_regret_gt0"],
                "label_regret_sum": round(q4c["label_regret_sum"], 4)},
        "Q7": {"duplicates_removed": dups}, "Q8": _chk(fails["Q8"]),
        "Q9": {"by_category": q9, "ok": all(v["ok"] for v in q9.values())},
        "excluded_unverifiable": dict(excluded), "excluded_ids": fails_excl,
    }
    return {"rows": rows, "checks": checks, "report": report, "split_markets": {
        k: sorted(f"{a}:{b}" for a, b in v) for k, v in split_mk.items()}}


def truncated_in_window(seq: dict[str, list[dict[str, Any]]], window: int = diag.HISTORY_TURNS
                        ) -> set[tuple[str, int]]:
    """(agent-market key, tick) of contexts whose shown history holds a turn with ``raw_arguments`` that the
    event log cut short (unparseable JSON that mentions ``private_state``): the ``private_state`` the model
    wrote there is unknown, so the prompt cannot be rebuilt (Q1 rule: unverifiable -> excluded). History entries
    are counted the way ``diag.load_contexts`` appends them."""
    out: set[tuple[str, int]] = set()
    for key, events in seq.items():
        entries: list[bool] = []                # one per history entry: True = truncated raw_arguments
        skipped = False
        for e in events:
            llm = e.get("llm") or {}
            outcome = llm.get("outcome")
            if outcome == "round_budget_used":
                if not skipped:
                    entries.append(False)
                continue
            if any(entries[max(0, len(entries) - window):]):
                out.add((key, int(e["tick"])))
            if outcome != "accepted":
                skipped = True
                continue
            skipped = False
            raw = llm.get("raw_arguments")
            bad = False
            if isinstance(raw, str) and "private_state" in raw:
                try:
                    json.loads(raw)
                except ValueError:
                    bad = True
            entries.append(bad)
    return out


def _expected(llm: dict[str, Any]) -> tuple[Optional[int], Optional[str]]:
    from .replay46 import expected_input_tokens
    return expected_input_tokens(llm)


def _chk(bad: list[str]) -> dict[str, Any]:
    return {"ok": not bad, "failures": len(bad), "examples": bad[:10]}


def distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cats = l1audit.CATEGORIES
    by_split: dict[str, Counter] = defaultdict(Counter)
    owner_cat: dict[str, Counter] = defaultdict(Counter)
    persona_cat: dict[str, Counter] = defaultdict(Counter)
    label: dict[str, Counter] = defaultdict(Counter)
    conc: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for r in rows:
        m = r["meta"]
        sp = m["split"]
        by_split[sp]["contexts"] += 1
        owner_cat[f"{sp}/{m['owner']}"]["contexts"] += 1
        persona_cat[f"{sp}/{m['persona']}"]["contexts"] += 1
        label[sp][m["label_tool"]] += 1
        for c in cats:
            if m["categories"][c]:
                by_split[sp][c] += 1
                owner_cat[f"{sp}/{m['owner']}"][c] += 1
                persona_cat[f"{sp}/{m['persona']}"][c] += 1
                conc[sp][c][f"{m['run']}:{m['market']}/{m['agent']}"] += 1
    concentration = {}
    for sp, d in conc.items():
        for c in ("bulk", "stale", "wait"):
            cnt = d.get(c, Counter())
            tot = sum(cnt.values())
            concentration[f"{sp}/{c}"] = {"samples": tot, "agent_markets": len(cnt),
                                         "max_share": round(max(cnt.values()) / tot, 4) if tot else None,
                                         "top": cnt.most_common(3)}
    return {"category_by_split": {k: dict(v) for k, v in sorted(by_split.items())},
            "owner_by_category": {k: dict(v) for k, v in sorted(owner_cat.items())},
            "persona_by_category": {k: dict(v) for k, v in sorted(persona_cat.items())},
            "labels": {k: dict(v) for k, v in sorted(label.items())},
            "hard_case_concentration": concentration}


# ====================================================================================== tokcheck ===

def tokcheck(rows: list[dict[str, Any]], run_paths: list[Path], tok: Any, repo: Path) -> dict[str, Any]:
    """Q1 (original prompt, before the persona swap), Q1b (final prompt), Q2, Q3 (rendered), Q5, Q6, tokens."""
    from training.marketdata.preprocess import IGNORE_INDEX, ChatTemplateTokenizer, PrefixMismatch
    from training.marketdata.qwen3_coder import parse_qwen3_coder
    from .replay46 import chat_token_counter
    count = chat_token_counter(tok)
    texts = _persona_texts(repo)
    spec_off, spec_on = specs()
    tools = diag.buyer_tools()
    by_id = {r["id"]: r for r in rows}
    fails: dict[str, list[str]] = defaultdict(list)
    q1_seen = 0
    for path in run_paths:
        R = l1audit.load_run(path)
        for ctx in R["ctxs"]:
            sid = _sample_id(R["run"], ctx)
            r = by_id.get(sid)
            if r is None:
                continue
            q1_seen += 1
            orig = original_request(ctx, spec_off, spec_on, tools)
            # Q1: the reconstruction, before any persona swap, has the recorded token count
            got = count(orig)
            if got != r["meta"]["expected_input_tokens"]:
                fails["Q1"].append(f"{sid}: rebuilt {got} != recorded {r['meta']['expected_input_tokens']}")
            # Q1b (a)/(b): only the system message changed, and swapping the persona back restores it
            om = _dict_args(orig["messages"])
            if r["messages"][1:] != om[1:]:
                fails["Q1b"].append(f"{sid}: non-system messages differ")
            orig_persona = diag.extract_persona(om[0]["content"])
            if diag.replace_persona(r["messages"][0]["content"], orig_persona) != om[0]["content"]:
                fails["Q1b"].append(f"{sid}: persona swap is not reversible")
            if diag.extract_persona(r["messages"][0]["content"]) != texts[r["meta"]["persona"]].strip() and \
                    diag.extract_persona(r["messages"][0]["content"]) != texts[r["meta"]["persona"]]:
                fails["Q1b"].append(f"{sid}: persona text is not the assigned file")
    if q1_seen != len(rows):
        fails["Q1"].append(f"only {q1_seen} of {len(rows)} samples re-derived from the runs")
    ct = ChatTemplateTokenizer(tok)                                 # thinking off (deployment)
    stats: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        sid = r["id"]
        sample = {"id": sid, "tools": r["tools"], "messages": r["messages"], "target": r["target"]}
        try:
            enc = ct.encode(sample)
        except PrefixMismatch:
            fails["Q2"].append(sid)
            continue
        labels = enc["labels"]
        comp_ids = [t for t, l in zip(enc["input_ids"], labels) if l != IGNORE_INDEX]
        n_prompt = sum(1 for l in labels if l == IGNORE_INDEX)
        # Q5: loss only on the completion, and the completion is exactly the target call
        if labels[:n_prompt] != [IGNORE_INDEX] * n_prompt or any(l == IGNORE_INDEX for l in labels[n_prompt:]):
            fails["Q5"].append(f"{sid}: labels are not prompt-masked then completion")
        comp_text = tok.decode(comp_ids)
        calls = parse_qwen3_coder(comp_text, r["tools"])
        tc = r["target"]["tool_calls"][0]["function"]
        if calls != [{"name": tc["name"], "arguments": tc["arguments"]}]:
            fails["Q3_rendered"].append(f"{sid}: {comp_text[:120]!r}")
        stripped = comp_text.replace("<|im_end|>", "")
        for blk in ("<tool_call>", "</tool_call>"):
            stripped = stripped.replace(blk, "")
        if "<think>" in comp_text.replace("<think>\n\n</think>", "") or "private_state" in comp_text:
            fails["Q5"].append(f"{sid}: completion has reasoning or private_state")
        total = len(enc["input_ids"])
        if total > MAX_LEN:
            fails["Q6"].append(f"{sid}: {total} tokens")
        sp = r["meta"]["split"]
        stats[f"{sp}/prompt"].append(n_prompt)
        stats[f"{sp}/completion"].append(len(comp_ids))
        stats[f"{sp}/total"].append(total)
        r["meta"]["tokens"] = {"prompt": n_prompt, "completion": len(comp_ids), "total": total}
    return {"checks": {"Q1": _chk(fails["Q1"]), "Q1b": _chk(fails["Q1b"]), "Q2": _chk(fails["Q2"]),
                       "Q3_rendered": _chk(fails["Q3_rendered"]), "Q5": _chk(fails["Q5"]),
                       "Q6": _chk(fails["Q6"]), "q1_rederived": q1_seen},
            "tokens": {k: _summ(v) for k, v in sorted(stats.items())}}


def _summ(v: list[int]) -> dict[str, Any]:
    s = sorted(v)
    if not s:
        return {}
    q = lambda p: s[min(len(s) - 1, int(p * (len(s) - 1) + 0.5))]
    return {"n": len(s), "sum": sum(s), "p50": q(0.5), "p90": q(0.9), "max": s[-1], "min": s[0]}


# ========================================================================================= gate ===

INVALID_CHECKS = ("Q1", "Q1b", "Q2", "Q3_roundtrip", "Q3_rendered", "Q4a", "Q4b", "Q5", "Q6", "Q8")
RELABEL_CHECKS = ("Q10",)                  # R088D only: same samples and prompts as the base dataset (R081)


def relabel_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per split: contexts, contested (R081 label shows in_stock <= 1), relabeled, contested with no alternative,
    and the label net given up on relabeled rows (oracle_label_net - label_net)."""
    out: dict[str, Counter] = defaultdict(Counter)
    lost: dict[str, float] = defaultdict(float)
    for r in rows:
        m, sp = r["meta"], r["meta"]["split"]
        out[sp]["contexts"] += 1
        out[sp]["contested"] += bool(m.get("contested"))
        out[sp]["relabeled"] += bool(m.get("relabeled"))
        out[sp]["contested_no_alternative"] += bool(m.get("contested")) and not m.get("relabeled")
        if m.get("relabeled"):
            lost[sp] += m["oracle_label_net"] - m["label_net"]
    return {sp: {**dict(c), "net_given_up_sum": round(lost[sp], 4),
                 "net_given_up_mean": round(lost[sp] / c["relabeled"], 4) if c["relabeled"] else None}
            for sp, c in sorted(out.items())}


def load_base(base: Path) -> dict[str, Any]:
    """The base dataset (R081) must have passed G-B and still hold the files G-B saw. Reads ``quality.json``
    when present, else ``manifest.json`` (the lab copy of R081 came from r081_dataset.tar.gz, which carries
    only train / val / manifest.json; the manifest records the same gate and output hashes). Returns the
    files, the user's Q9 acceptance (a G-B limitation) and which file was read."""
    q_path, m_path = base / "quality.json", base / "manifest.json"
    if q_path.exists():
        q = json.loads(q_path.read_text(encoding="utf-8"))
        gate, files, source = q.get("gate") or {}, q.get("files") or {}, "quality.json"
        q9 = ((q.get("checks") or {}).get("Q9") or {}).get("accepted_by_user")
    elif m_path.exists():
        m = json.loads(m_path.read_text(encoding="utf-8"))
        gate, files, source = m.get("gate") or {}, m.get("outputs") or {}, "manifest.json"
        pre = "Q9 below minimum, accepted by the user as a limitation ("     # gate_b's wording around the note
        q9 = next((x[len(pre):-1] if x.startswith(pre) and x.endswith(")") else x
                   for x in gate.get("limitations", []) if x.startswith("Q9")), None)
    else:
        raise ConfigError(f"{base}: neither quality.json nor manifest.json")
    if gate.get("verdict") != "PASS":
        raise ConfigError(f"{base}: base dataset G-B is {gate}, not PASS")
    if set(files) != {"train", "val"}:
        raise ConfigError(f"{base}/{source}: files {sorted(files)} are not train / val")
    for name, f in files.items():
        got = hash_file(base / f"{name}.jsonl.gz")
        if got != f["sha256"]:
            raise ConfigError(f"{base}/{name}.jsonl.gz: {got} != G-B's {f['sha256']}")
    return {"files": files, "q9_accepted": q9, "source": source}


def compare_base(rows: list[dict[str, Any]], base_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Q10: the relabeled dataset has exactly the base dataset's samples, and each sample's tools, messages
    (prompt, persona included), split, persona and category equal the base's; only the target may differ, and
    it differs exactly on the relabeled rows."""
    bad: list[str] = []
    base = {r["id"]: r for r in base_rows}
    ids, bids = [r["id"] for r in rows], set(base)
    if len(ids) != len(set(ids)) or set(ids) != bids:
        bad.append(f"sample ids differ: only here {sorted(set(ids) - bids)[:5]}, only in base {sorted(bids - set(ids))[:5]}")
    changed = 0
    for r in rows:
        b = base.get(r["id"])
        if b is None:
            continue
        for k in ("tools", "messages"):
            if r[k] != b[k]:
                bad.append(f"{r['id']}: {k} differ")
        for k in ("split", "persona", "primary", "categories"):
            if r["meta"][k] != b["meta"][k]:
                bad.append(f"{r['id']}: meta.{k} differs")
        diff = r["target"] != b["target"]
        changed += diff
        if diff != bool(r["meta"].get("relabeled")):
            bad.append(f"{r['id']}: target {'changed without' if diff else 'unchanged despite'} a relabel")
    return {**_chk(bad), "targets_changed": changed}


def compare_dagger_base(rows: list[dict[str, Any]], base_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Q10 for R092 (plan §7.8): every base (R088D) row is in the dataset unchanged (the whole row); the only other
    rows are collected ones (meta.owner = DAGGER_OWNER, split train, ids not in the base); ids are unique."""
    bad: list[str] = []
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        bad.append("duplicate sample ids")
    have = {r["id"]: r for r in rows}
    for b in base_rows:
        if have.get(b["id"]) != b:
            bad.append(f"{b['id']}: base row missing or changed")
    base_ids = {b["id"] for b in base_rows}
    added = [r for r in rows if r["id"] not in base_ids]
    for r in added:
        if r["meta"].get("owner") != DAGGER_OWNER or r["meta"]["split"] != "train":
            bad.append(f"{r['id']}: added row is not a collected {DAGGER_OWNER} train row")
    return {**_chk(bad), "base_rows": len(base_rows), "added_rows": len(added)}


def g0_check(added: list[dict[str, Any]]) -> dict[str, Any]:
    """plan §7.8 G-0: endgame wait labels among the collected rows >= G0_ENDGAME_WAIT_MIN (Q9's wait minimum)."""
    n = sum(1 for r in added if r["meta"].get("endgame"))
    by_run = Counter(r["meta"]["run"] for r in added if r["meta"].get("endgame"))
    return {"ok": n >= G0_ENDGAME_WAIT_MIN, "endgame_waits": n, "min": G0_ENDGAME_WAIT_MIN,
            "by_run": dict(sorted(by_run.items())), "failures": 0 if n >= G0_ENDGAME_WAIT_MIN else 1}


def build_dagger(base: Path, add_paths: list[Path], repo: Path) -> dict[str, Any]:
    """R092: the R088D rows unchanged + the R088 seats' contexts of the R091 E7 collection runs, labelled with
    the R088D rule; personas rotated among the collected rows only (plan §5.1 rule, own strata)."""
    from . import l1dagger
    bq = load_base(base)
    bm = json.loads((base / ("quality.json" if (base / "quality.json").exists() else "manifest.json"))
                    .read_text(encoding="utf-8"))
    if bm.get("run_id") != DAGGER_BASE_ID:
        raise ConfigError(f"{base}: base dataset is {bm.get('run_id')!r}, not {DAGGER_BASE_ID}")
    prefixes: dict[str, set[str]] = {}
    for p in add_paths:
        prefixes[p.name] = set(l1dagger.check_collection_run(p)["agents"])
    res = build(add_paths, repo, DAGGER_RULE,
                keep=lambda run, ctx: l1dagger.is_collect_agent(ctx.agent, prefixes.get(run, set())),
                owner_label=DAGGER_OWNER)
    base_rows = read_rows(base)
    added = res["rows"]
    rows = base_rows + added
    checks = res["checks"]
    checks["Q10"] = compare_dagger_base(rows, base_rows)
    checks["G0"] = g0_check(added)
    report = distribution(rows)
    q9 = {c: {"train": report["category_by_split"]["train"].get(c, 0), "min": m,
              "ok": report["category_by_split"]["train"].get(c, 0) >= m} for c, m in Q9_MIN.items()}
    checks["Q9"] = {"by_category": q9, "ok": all(v["ok"] for v in q9.values())}
    if not checks["Q9"]["ok"] and bq["q9_accepted"]:
        checks["Q9"]["accepted_by_user"] = bq["q9_accepted"]
    split_mk: dict[str, set] = defaultdict(set)
    for r in rows:
        split_mk[r["meta"]["split"]].add(f"{r['meta']['run']}:{r['meta']['market']}")
    added_report = distribution(added)
    return {"rows": rows, "checks": checks, "report": report, "base": bq,
            "split_markets": {k: sorted(v) for k, v in split_mk.items()},
            "dagger": {"base": str(base).replace("\\", "/"), "add_runs": sorted(prefixes),
                       "agents": {k: sorted(v) for k, v in prefixes.items()}, "added_rows": len(added),
                       "added_labels": added_report["labels"].get("train", {}),
                       "added_categories": added_report["category_by_split"].get("train", {}),
                       "added_contested": sum(bool(r["meta"].get("contested")) for r in added),
                       "added_relabeled": sum(bool(r["meta"].get("relabeled")) for r in added),
                       "endgame_waits": checks["G0"]["endgame_waits"]}}


def gate_b(checks: dict[str, Any]) -> dict[str, Any]:
    missing = [c for c in INVALID_CHECKS if c not in checks]
    bad = [c for c in INVALID_CHECKS + RELABEL_CHECKS if c in checks and not checks[c]["ok"]]
    if bad:
        return {"verdict": "INVALID", "failed": bad, "pending": missing}
    limits = []
    if "G0" in checks and not checks["G0"]["ok"]:
        return {"verdict": "STOP", "failed": ["G0"], "pending": missing}
    if not checks["Q9"]["ok"]:
        acc = checks["Q9"].get("accepted_by_user")
        if not acc:
            return {"verdict": "STOP", "failed": ["Q9"], "pending": missing}
        limits.append(f"Q9 below minimum, accepted by the user as a limitation ({acc})")
    if missing:
        return {"verdict": "PENDING", "failed": [], "pending": missing, "limitations": limits}
    return {"verdict": "PASS", "failed": [], "pending": [], "limitations": limits}


# ======================================================================================== output ===

def _write_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        for r in rows:
            fh.write((json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))


def read_rows(out: Path) -> list[dict[str, Any]]:
    rows = []
    for name in ("train", "val"):
        with gzip.open(out / f"{name}.jsonl.gz", "rt", encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def write_all(out: Path, rows: list[dict[str, Any]], quality: dict[str, Any], run_paths: list[Path],
              repo: Path, stage: str, run_id: str = RUN_ID) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val"):
        _write_gz(out / f"{name}.jsonl.gz", [r for r in rows if r["meta"]["split"] == name])
    quality["gate"] = gate_b(quality["checks"])
    quality["files"] = {n: {"sha256": hash_file(out / f"{n}.jsonl.gz"),
                            "bytes": (out / f"{n}.jsonl.gz").stat().st_size} for n in ("train", "val")}
    (out / "quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "quality.md").write_text(quality_markdown(quality), encoding="utf-8")
    inputs = {}
    for p in run_paths:
        for f in sorted((p / "markets").glob("*/*.jsonl")):
            inputs[str(f.resolve().relative_to(repo.resolve())).replace("\\", "/")] = hash_file(f)
    inputs.update({p: hash_file(repo / p) for _, p in PERSONAS})
    write_manifest(out, {"run_id": run_id, "milestone": "L1", "kind": "cpu_dataset", "gpu_h": 0.0,
                         "stage": stage, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "git": git_state(repo), "command": " ".join(sys.argv), "inputs": inputs,
                         "outputs": quality["files"], "max_len": MAX_LEN, "gate": quality["gate"]})


def _f(x: Any) -> str:
    return "—" if x is None else str(x)


def quality_markdown(q: dict[str, Any]) -> str:
    c, g, rep = q["checks"], q["gate"], q["report"]
    rid = q.get("run_id", RUN_ID)
    L = [f"# {rid} 資料集品質檢查（LoRA L1，CPU）", "",
         ("依計畫 §7.8（事前登記）。R088D 原封不動，加上 R091（E7，只當訓練資料）中 R088 席位的情境；"
          "未讀 R045b、E4–E6。G-B／G-0 只決定是否繼續，不是研究結論。" if "dagger" in q else
          "依計畫 §5（事前登記）。只讀 R011、R045a；未讀 R045b、E4。G-B 只決定是否繼續，不是研究結論。"), ""]
    if q.get("label_rule", "oracle") != "oracle":
        L += [f"標籤規則：`{q['label_rule']}`（計畫 §7.7）：R081 的標籤是看板 in_stock ≤ {CONTESTED_MAX_STOCK} 的 listing 時，"
              "改標不會被搶的最佳 qty-1 候選（in_stock > 1 的 listing 或給自己的 offer）；沒有正 net 的替代就維持 R081 標籤。"
              "Q4c 的 regret 來自這個規則，是預期的。", ""]
    L += [f"## G-B：**{g['verdict']}**", ""]
    if g["failed"]:
        L.append(f"- 未通過：{', '.join(g['failed'])}")
    for x in g.get("limitations", []):
        L.append(f"- 限制：{x}")
    if g["pending"]:
        L.append(f"- 尚未執行（需要 tokenizer 的 `tokcheck`）：{', '.join(g['pending'])}")
    L += ["", "| 檢查 | 結果 |", "|---|---|"]
    for k, v in c.items():
        if isinstance(v, dict) and "ok" in v and "failures" in v:
            L.append(f"| {k} | {'PASS' if v['ok'] else 'FAIL'}（失敗 {v['failures']}） |")
    if "relabel" in q:
        L += ["", "## 重新標籤（每個 split）", "", "| split | contexts | contested | relabeled | 沒有替代 | 放棄的 net 合計 | 平均 |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {k} | {v.get('contexts', 0)} | {v.get('contested', 0)} | {v.get('relabeled', 0)} | "
              f"{v.get('contested_no_alternative', 0)} | {v['net_given_up_sum']} | {_f(v['net_given_up_mean'])} |"
              for k, v in q["relabel"].items()]
        L += ["", "| 檢查 | 結果 |", "|---|---|"]
    if "dagger" in q:
        d = q["dagger"]
        g0 = c.get("G0", {})
        L += ["", f"## DAgger 補資料（計畫 §7.8）", "",
              f"- base：`{d['base']}`（原封不動，Q10）；新增 run：{', '.join(d['add_runs'])}；新增 {d['added_rows']} 筆"
              f"（只收 {DAGGER_OWNER} 的席位）",
              f"- 新增資料的標籤：{d['added_labels']}；contested {d['added_contested']}、改標 {d['added_relabeled']}",
              f"- G-0：收尾情境的 wait 標籤 {g0.get('endgame_waits')}（下限 {g0.get('min')}）→ "
              f"{'通過' if g0.get('ok') else '**不足（STOP）**'}；每個 run {g0.get('by_run')}"]
        L += ["", "| 檢查 | 結果 |", "|---|---|"]
    L += [f"| Q4c 標籤在 evaluation oracle 下 regret > 0 | {c['Q4c']['label_regret_gt0']} / {c['Q4c']['contexts']}（合計 {c['Q4c']['label_regret_sum']}） |",
          f"| Q7 去重 | 移除 {c['Q7']['duplicates_removed']} |",
          f"| 無法驗證而排除 | {c['excluded_unverifiable'] or 0} |", "",
          "## Q9 類別下限（train）", "", "| 類別 | train | 下限 | 結果 |", "|---|---|---|---|"]
    L += [f"| {k} | {v['train']} | {v['min']} | {'OK' if v['ok'] else '不足'} |" for k, v in c["Q9"]["by_category"].items()]
    cats = ("contexts",) + l1audit.CATEGORIES
    for title, key in (("split × 類別", "category_by_split"), ("owner × 類別", "owner_by_category"),
                       ("persona × 類別", "persona_by_category")):
        L += ["", f"## {title}", "", "| 組 | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
        L += [f"| {k} | " + " | ".join(str(v.get(x, 0)) for x in cats) + " |" for k, v in rep[key].items()]
    L += ["", "## 標籤分布", "", "| split | " + " | ".join(("buy_listed", "accept_offer", "wait")) + " |", "|---|---|---|---|"]
    L += [f"| {k} | " + " | ".join(str(v.get(x, 0)) for x in ("buy_listed", "accept_offer", "wait")) + " |"
          for k, v in rep["labels"].items()]
    L += ["", "## 困難樣本的 agent-market 集中度", "", "| split/類別 | 樣本 | agent-market 數 | 最大占比 | 前 3 |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['samples']} | {v['agent_markets']} | {_f(v['max_share'])} | {v['top']} |"
          for k, v in rep["hard_case_concentration"].items()]
    if q.get("tokens"):
        L += ["", "## Token 數（Qwen3.5-4B chat template，thinking off）", "", "| 項目 | n | 合計 | p50 | p90 | max |", "|---|---|---|---|---|---|"]
        L += [f"| {k} | {v['n']} | {v['sum']} | {v['p50']} | {v['p90']} | {v['max']} |" for k, v in q["tokens"].items()]
    L += ["", "## 檔案", ""] + [f"- `{n}.jsonl.gz`：{v['bytes']:,} bytes，{v['sha256']}" for n, v in q["files"].items()]
    L += ["", f"split 市場：{q['split_markets']}"]
    return "\n".join(L) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("build", "tokcheck"))
    ap.add_argument("--runs", nargs="+", default=["runs/R011", "runs/R045a"])
    ap.add_argument("--label-rule", default="oracle", choices=sorted(LABEL_RULES))
    ap.add_argument("--base", default=None, help="avoid_contested: the R081 dataset dir the samples must equal (Q10); "
                                                 "with --add-runs: the R088D dataset dir kept unchanged")
    ap.add_argument("--add-runs", nargs="+", default=None,
                    help="R092 (plan §7.8): the R091 E7 collection runs whose R088 contexts are added to --base")
    ap.add_argument("--out", default=None, help="default runs/<R081|R088D|R092>")
    ap.add_argument("--tokenizer", default=MODEL)
    ap.add_argument("--accept-q9", default=None, metavar="NOTE",
                    help="record the user's decision to accept a Q9 shortfall as a limitation (plan §13.3)")
    a = ap.parse_args(argv)
    dagger = bool(a.add_runs)
    if dagger and a.label_rule != DAGGER_RULE:
        ap.error(f"--add-runs (R092) uses --label-rule {DAGGER_RULE}")
    run_id = DAGGER_RUN_ID if dagger else LABEL_RULES[a.label_rule]
    repo, out = Path.cwd(), Path(a.out or f"runs/{run_id}")
    if a.label_rule != "oracle" and a.stage == "build" and not a.base:
        ap.error("--label-rule avoid_contested needs --base <R081 or R088D dataset dir> (Q10)")
    paths = [Path(p) for p in a.runs]
    add = [Path(p) for p in (a.add_runs or [])]
    for p in paths + add:
        l1audit.guard_source(p)
    if a.stage == "build" and dagger:
        base = Path(a.base)
        l1audit.guard_source(base)
        res = build_dagger(base, add, repo)
        quality = {"run_id": run_id, "label_rule": a.label_rule, "checks": res["checks"], "report": res["report"],
                   "split_markets": res["split_markets"], "relabel": relabel_stats(res["rows"]),
                   "dagger": res["dagger"],
                   "base": {"dir": str(base).replace("\\", "/"), "files": res["base"]["files"],
                            "source": res["base"]["source"]}}
        write_all(out, res["rows"], quality, add, repo, "build", run_id)
    elif a.stage == "build":
        res = build(paths, repo, a.label_rule)
        quality = {"run_id": run_id, "label_rule": a.label_rule, "checks": res["checks"], "report": res["report"],
                   "split_markets": res["split_markets"]}
        if a.label_rule != "oracle":
            base = Path(a.base)
            l1audit.guard_source(base)
            bq = load_base(base)
            quality["checks"]["Q10"] = compare_base(res["rows"], read_rows(base))
            if bq["q9_accepted"]:
                quality["checks"]["Q9"]["accepted_by_user"] = bq["q9_accepted"]
            quality["relabel"] = relabel_stats(res["rows"])
            quality["base"] = {"dir": str(base).replace("\\", "/"), "files": bq["files"], "source": bq["source"]}
        if a.accept_q9:
            quality["checks"]["Q9"]["accepted_by_user"] = a.accept_q9
        write_all(out, res["rows"], quality, paths, repo, "build", run_id)
    else:
        try:
            from transformers import AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise ConfigError("transformers is required for tokcheck") from exc
        quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))
        rows = read_rows(out)
        tk = tokcheck(rows, paths + add, AutoTokenizer.from_pretrained(a.tokenizer), repo)
        quality["checks"].update(tk["checks"])
        quality["tokens"] = tk["tokens"]
        write_all(out, rows, quality, add or paths, repo, "tokcheck", quality.get("run_id", run_id))
    q = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    files = " ".join(f"{n} {v['sha256']}" for n, v in q["files"].items())
    print(f"{q.get('run_id', run_id)} {a.stage}: G-B {q['gate']} | {files}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
