"""R081 -- LoRA L1 dataset construction and quality gates (CPU; plan ``EXPERIMENT_PLAN_LORA_L1.md`` §5).

Two stages:

    build     samples, training-label oracle targets, persona rotation, market split; checks that need no
              tokenizer (Q3 round trip, Q4a-c, Q7, Q8, Q9) and the distribution reports
    tokcheck  checks that need the Qwen3.5-4B tokenizer + chat template (Q1, Q1b, Q2, Q3 on the rendered
              completion, Q5, Q6) and token statistics; writes the G-B verdict

    python -m adlresearch.l1data build    --runs runs/R011 runs/R045a --out runs/R081
    python -m adlresearch.l1data tokcheck --runs runs/R011 runs/R045a --out runs/R081 --tokenizer <dir|hub id>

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
from typing import Any, Optional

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


# ===================================================================================== labels (§4.2) ===

def label_call(ctx: TurnCtx) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """(tool, arguments, oracle info) of the training-label oracle: qty = 1 candidates, best net, fixed tie
    order, best <= 0 -> wait. Pure tool call: no ``private_state``."""
    lo = l1audit.label_oracle(ctx.obs, ctx.quality_varies)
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


def build(run_paths: list[Path], repo: Path) -> dict[str, Any]:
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
            tool, args, lo = label_call(ctx)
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
                                  "owner": "TA" if ctx.owner == "ta" else "B0", "tick": ctx.tick,
                                  "split": split_of(run, ctx.market), "categories": cats,
                                  "primary": primary_category(cats), "label_tool": tool,
                                  "label_net": round(label_net, 6), "eval_best": round(best, 6),
                                  "label_ties": lo["ties"], "expected_input_tokens": exp,
                                  "recorded_thinking": ctx.owner == "ta"}})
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


def gate_b(checks: dict[str, Any]) -> dict[str, Any]:
    missing = [c for c in INVALID_CHECKS if c not in checks]
    bad = [c for c in INVALID_CHECKS if c in checks and not checks[c]["ok"]]
    if bad:
        return {"verdict": "INVALID", "failed": bad, "pending": missing}
    limits = []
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
              repo: Path, stage: str) -> None:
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
    write_manifest(out, {"run_id": RUN_ID, "milestone": "L1", "kind": "cpu_dataset", "gpu_h": 0.0,
                         "stage": stage, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "git": git_state(repo), "command": " ".join(sys.argv), "inputs": inputs,
                         "outputs": quality["files"], "max_len": MAX_LEN, "gate": quality["gate"]})


def _f(x: Any) -> str:
    return "—" if x is None else str(x)


def quality_markdown(q: dict[str, Any]) -> str:
    c, g, rep = q["checks"], q["gate"], q["report"]
    L = ["# R081 資料集品質檢查（LoRA L1，CPU）", "",
         "依計畫 §5（事前登記）。只讀 R011、R045a；未讀 R045b、E4。G-B 只決定是否繼續，不是研究結論。", "",
         f"## G-B：**{g['verdict']}**", ""]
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
    ap.add_argument("--out", default="runs/R081")
    ap.add_argument("--tokenizer", default=MODEL)
    ap.add_argument("--accept-q9", default=None, metavar="NOTE",
                    help="record the user's decision to accept a Q9 shortfall as a limitation (plan §13.3)")
    a = ap.parse_args(argv)
    repo, out = Path.cwd(), Path(a.out)
    paths = [Path(p) for p in a.runs]
    for p in paths:
        l1audit.guard_source(p)
    if a.stage == "build":
        res = build(paths, repo)
        quality = {"checks": res["checks"], "report": res["report"], "split_markets": res["split_markets"]}
        if a.accept_q9:
            quality["checks"]["Q9"]["accepted_by_user"] = a.accept_q9
        write_all(out, res["rows"], quality, paths, repo, "build")
    else:
        try:
            from transformers import AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise ConfigError("transformers is required for tokcheck") from exc
        quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))
        rows = read_rows(out)
        tk = tokcheck(rows, paths, AutoTokenizer.from_pretrained(a.tokenizer), repo)
        quality["checks"].update(tk["checks"])
        quality["tokens"] = tk["tokens"]
        write_all(out, rows, quality, paths, repo, "tokcheck")
    q = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    print(f"R081 {a.stage}: G-B {q['gate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
