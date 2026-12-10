"""R044b / M2-diag-b: context-interference diagnostic (EXPERIMENT_PLAN Round 2 §11.6).

Exploratory, proposed AFTER seeing R044; it changes nothing in §11.4 and starts no market run. The conditions
(clear history reasoning, no history, stubbed past observations) are mechanism probes only: course rules do not
allow engine/config changes, so none of them is a deployable architecture.

    python -m adlresearch.diag_ctx --dry-run --vllm-cmd "vllm serve ..."
    python -m adlresearch.diag_ctx --stage drift --vllm-cmd "vllm serve ..."      # C0-drift, then the verdict
    python -m adlresearch.diag_ctx --stage main  --vllm-cmd "vllm serve ..."      # C1, C2, C3 (needs drift pass)
    python -m adlresearch.diag_ctx analyze runs/R044b                             # CPU only, re-runnable
    python -m adlresearch.diag_ctx analyze runs/R044                              # R044 context_sources.json

C0 is NOT re-generated: the 900 B0 / P-AB / P-AB' generations of R044 are imported (hash and parameter checked).
Everything else reuses ``adlresearch.diag`` (sampling, prompt replay, ``score_generation``, ``acc_for``,
``metrics_of``); no definition is changed here.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Optional

from . import diag
from .diag import (B0, BOOTSTRAP, MAX_TOKENS, N_NEG, N_POS, N_SAMPLES, P_AB, P_ABP, TEMPERATURE, TOP_P, Acc,
                   TurnCtx, acc_for, build_messages, buyer_tools, metrics_of, score_generation)
from .errors import ConfigError, ResearchError
from .hashing import hash_bytes, hash_path

MILESTONE = "M2-diag-b"
RUN_ID = "R044b"
REFERENCE_RUN_ID = "R044"
PERSONAS = (B0, P_AB, P_ABP)
HEARTBEAT_S = diag.HEARTBEAT_S

COND_HISTORY = {"C0": "full", "C0-drift": "full", "C1": "no_reasoning", "C2": "none", "C3": "obs_stub"}
GEN_CONDITIONS = ("C1", "C2", "C3")
DRIFT_AGREE_MIN = 0.43                 # §11.6.4: B0's own 3-sample agreement in R044 (0.533) minus 0.10
GENERATION_PARAMS = {"temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_TOKENS, "thinking": False}
METRICS = ("V", "D", "R", "W", "N", "R_excl_dup")
EXTRA_METRICS = ("wrong_item", "off_board")     # rates per generation (A1 / A2 "primary metrics")
ALL_METRICS = METRICS + EXTRA_METRICS

CATEGORIES = {1: "format_or_no_call", 2: "product_not_on_board", 3: "wrong_seller", 4: "qty_gt_1",
              5: "product_not_in_utility", 6: "valid_choice_loss", 7: "no_purchase_wait", 8: "other_tool"}
SOURCES = ("hist_utility", "hist_board", "hist_action", "hist_tool_result", "hist_reasoning",
           "cur_private", "hist_private", "cur_new_messages", "fixed_table", "cur_board")
SOURCE_LABELS = {
    "fixed_table": "固定效用表（system prompt 的 your_utility_per_unit）",
    "cur_board": "當前 board",
    "hist_utility": "歷史 observation 的 utility_of_next_unit",
    "hist_board": "歷史 observation 的 board（不在當時效用表）",
    "hist_action": "歷史 action（同一商品的 buy_listed）",
    "hist_tool_result": "歷史工具結果",
    "hist_reasoning": "歷史 assistant 推理文字",
    "cur_private": "當前 your_private_state",
    "hist_private": "歷史 private_state（過去 observation 的 your_private_state 與工具呼叫的 private_state 參數）",
    "cur_new_messages": "當前 new_messages",
}

DISCLAIMER = "探索性、看過 R044 後提出、不改變 §11.4"
LIMITS = [
    "長度混淆：C2 的 prompt 約為 C0 的 50%，C3 約 62%（字元數）。效果可能部分來自 prompt 變短、persona 相對比重變大，"
    "不只是移除過期資訊；本輪不做等長填充對照。",
    "格式示範：歷史中的工具呼叫有示範作用。C2 的 V 若下降，要與 D、R 分開解讀。",
    "殘留的過期資訊：C1、C2、C3 仍有固定效用表、當前成交通知（new_messages）、當前 your_private_state、"
    "last_action_result（C1、C3 另有歷史工具呼叫與工具結果）。C2 仍有大量錯誤商品購買時，先檢查這些來源，不直接歸因於 persona。",
    "沒有顯著效果不代表 persona 無效：C0 是別人（B0／TA）的歷史，不是部署情境；C1 只有 32 個回合，檢定力低。",
    "不做多重比較校正（不作判定）；本檔列出所有比較，不挑選。任何結果都不改變 §11.4 對 R044 的判定，也不能單獨啟動 R042。",
]


# ====================================================================================== small helpers ===

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return diag._read_jsonl(path)


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _gen_seed(seed: int, persona: str, tid: str, k: int) -> int:
    """Same seed rule as R044, shared by every condition (paired comparisons)."""
    return random.Random(f"{seed}:{persona}:{tid}:{k}").randrange(1, 2 ** 31)


def _wb(pid: str) -> "re.Pattern[str]":
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(pid)}(?![A-Za-z0-9_])")


def action_key(row: dict[str, Any]) -> tuple[Any, Any, Any]:
    a = row.get("args") if isinstance(row.get("args"), dict) else {}
    return (row.get("tool"), a.get("product_id"), a.get("seller_id"))


def _ci(xs: list[float]) -> Optional[list[float]]:
    if not xs:
        return None
    xs = sorted(xs)
    return [xs[int(0.025 * (len(xs) - 1))], xs[int(round(0.975 * (len(xs) - 1)))]]


# ================================================================================ C1 turn set & sampling ===

def history_has_reasoning(ctx: TurnCtx) -> bool:
    """C1 differs from C0 only on turns whose history holds at least one non-empty assistant ``content``."""
    return any(m.get("role") == "assistant" and bool(m.get("content")) for t in ctx.history for m in t)


def c1_turn_doc(sample: list[dict[str, Any]], ctx_by_tid: dict[str, TurnCtx]) -> dict[str, Any]:
    tids = sorted(s["tid"] for s in sample if history_has_reasoning(ctx_by_tid[s["tid"]]))
    src = {s["tid"]: s["source"] for s in sample}
    counts: dict[str, int] = {}
    for t in tids:
        counts[src[t]] = counts.get(src[t], 0) + 1
    return {"n": len(tids), "tids": tids, "sources": counts,
            "hash": hash_bytes("".join(t + "\n" for t in tids).encode("utf-8"))}


def recompute_sample(source_run: Path, seed: int, n_pos: int, n_neg: int
                     ) -> tuple[list[TurnCtx], list[dict[str, Any]]]:
    ctxs = diag.load_contexts(source_run)
    return ctxs, diag.stratified_sample(ctxs, n_pos, n_neg, seed)


# ======================================================================================= C0 import ===

def load_reference(reference_run: Path) -> dict[str, Any]:
    mp = reference_run / "manifest.json"
    if not mp.is_file():
        raise ConfigError(f"{reference_run}: no manifest.json (the R044 reference run is required)")
    mf = json.loads(mp.read_text(encoding="utf-8"))
    for name in ("generations.jsonl", "samples.jsonl"):
        if not (reference_run / name).is_file():
            raise ConfigError(f"{reference_run}: missing {name}")
    return {"manifest": mf, "samples": _read_jsonl(reference_run / "samples.jsonl"),
            "rows": _read_jsonl(reference_run / "generations.jsonl")}


def import_c0(reference_run: Path, *, persona_hashes: dict[str, str], sample: list[dict[str, Any]], seed: int,
              n_samples: int, model: str = "Qwen/Qwen3.5-4B",
              personas: tuple[str, ...] = PERSONAS) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """C0 = the R044 generations of B0 / P-AB / P-AB'. Refuses (ConfigError) when the persona hash, the samples
    hash or the generation parameters differ from what R044 recorded. Rows are returned unchanged."""
    ref = load_reference(reference_run)
    mf = ref["manifest"]
    eh = mf.get("extra_hashes") or {}
    # 1. personas: current file hash == R044's recorded hash
    for p in personas:
        want = eh.get(f"persona:{p}")
        got = persona_hashes.get(p)
        if want is None:
            raise ConfigError(f"C0 import: R044 manifest has no hash for persona {p!r}")
        if got != want:
            raise ConfigError(f"C0 import: persona {p!r} hash {got} != R044's {want}; the persona changed")
    # 2. samples: recomputed sample == R044's samples.jsonl == R044's manifest hash
    sh = diag.samples_hash(sample)
    ref_sh = diag.samples_hash(ref["samples"])
    if sh != ref_sh or sh != eh.get("samples"):
        raise ConfigError(f"C0 import: samples hash {sh} != R044's {ref_sh} (manifest {eh.get('samples')}); "
                          f"another source run / seed / sampling code")
    # 3. generation parameters
    if mf.get("model") not in (None, model):
        raise ConfigError(f"C0 import: R044 used model {mf.get('model')!r}, this run uses {model!r}")
    rec = mf.get("generation_params")
    if rec is not None and rec != GENERATION_PARAMS:
        raise ConfigError(f"C0 import: R044 generation params {rec} != {GENERATION_PARAMS}")
    params_source = ("manifest.generation_params" if rec is not None else
                     "not recorded in the R044 manifest: checked through the per-row seed rule, the model name "
                     "and the diag.py constants (temp 0.7, top_p 0.95, max_tokens 8192, thinking off)")
    if int(mf.get("n_samples", n_samples)) != n_samples:
        raise ConfigError(f"C0 import: R044 n_samples {mf.get('n_samples')} != {n_samples}")
    # 4. rows: exactly personas x tids x k, same seeds, no infra failures
    tids = [s["tid"] for s in sample]
    rows = [r for r in ref["rows"] if r.get("persona") in personas]
    keys = {(r["persona"], r["tid"], r["k"]) for r in rows}
    expected = {(p, t, k) for p in personas for t in tids for k in range(n_samples)}
    if keys != expected or len(rows) != len(expected):
        raise ConfigError(f"C0 import: R044 generations do not cover exactly {len(expected)} "
                          f"(persona x turn x k) cells for {list(personas)} (found {len(rows)} rows, "
                          f"{len(expected - keys)} missing)")
    bad = [r for r in rows if r.get("seed") != _gen_seed(seed, r["persona"], r["tid"], r["k"])]
    if bad:
        raise ConfigError(f"C0 import: {len(bad)} R044 rows do not follow the seed rule "
                          f"'{{seed}}:{{persona}}:{{tid}}:{{k}}' (e.g. {bad[0]['persona']} {bad[0]['tid']})")
    if any(r.get("infra") for r in rows):
        raise ConfigError("C0 import: R044 rows contain infrastructure failures")
    rows.sort(key=lambda r: (r["persona"], r["tid"], r["k"]))
    return rows, {"n_rows": len(rows), "samples_hash": sh, "params_source": params_source,
                  "generation_params": GENERATION_PARAMS, "reference_git_commit": mf.get("git_commit"),
                  "persona_hashes": {p: persona_hashes[p] for p in personas}}


# ===================================================================================== C0-drift verdict ===

def _usage_in(row: dict[str, Any]) -> Optional[int]:
    u = row.get("usage") or {}
    return u.get("input_tokens")


def _vec(ctx: TurnCtx, row: dict[str, Any]) -> tuple:
    """One generation -> additive vector (Acc fields + wrong-item / off-board counts)."""
    sc = score_generation(ctx, row.get("tool"), row.get("args") or {})
    a = acc_for(ctx.oracle["best_net"], sc)
    wrong, off = _item_flags(ctx, row)
    return tuple(getattr(a, f) for f in _ACC_FIELDS) + (wrong, off)


_ACC_FIELDS = tuple(Acc.__dataclass_fields__)


def _metrics_from_totals(tot: list[float]) -> dict[str, Optional[float]]:
    a = Acc(*tot[:len(_ACC_FIELDS)])
    m = metrics_of([a])
    m["wrong_item"] = tot[len(_ACC_FIELDS)] / a.n if a.n else None
    m["off_board"] = tot[len(_ACC_FIELDS) + 1] / a.n if a.n else None
    return m


def _item_flags(ctx: TurnCtx, row: dict[str, Any]) -> tuple[int, int]:
    """(buy_listed of a product missing from utility_of_next_unit, buy_listed of a product not on the board)."""
    if row.get("tool") != "buy_listed" or not isinstance(row.get("args"), dict):
        return 0, 0
    pid = row["args"].get("product_id")
    if not isinstance(pid, str):
        return 0, 0
    nxt = ctx.obs.get("you", {}).get("utility_of_next_unit", {})
    on_board = any(b.get("product_id") == pid for b in ctx.obs.get("board", []) or [])
    return int(pid not in nxt), int(not on_board)


def _totals(vecs: list[tuple]) -> list[float]:
    return [sum(c) for c in zip(*vecs)] if vecs else [0.0] * (len(_ACC_FIELDS) + 2)


def paired_bootstrap(cells: dict[str, dict[str, tuple]], terms: list[tuple[int, str]], tids: list[str], *,
                     n_boot: int, seed_key: str) -> dict[str, Any]:
    """Resample turns (same resample for every cell). Estimate = sum of sign x metric over ``terms`` (cell keys);
    each cell maps tid -> the additive vector of that turn's generations (the 3 samples are pooled per turn,
    which is their mean for V/R/W and the pooled ratio for D/N)."""
    tids = sorted(tids)
    n = len(tids)

    def est(idx: list[str]) -> dict[str, Optional[float]]:
        ms = {c: _metrics_from_totals(_totals([cells[c][t] for t in idx])) for c in {c for _, c in terms}}
        out: dict[str, Optional[float]] = {}
        for k in ALL_METRICS:
            vals = [ms[c][k] for _, c in terms]
            out[k] = None if any(v is None for v in vals) else sum(s * ms[c][k] for s, c in terms)
        return out

    point = est(tids)
    rng = random.Random(f"diag-ctx-boot:{seed_key}")
    samples: dict[str, list[float]] = {k: [] for k in ALL_METRICS}
    for _ in range(n_boot):
        e = est([tids[rng.randrange(n)] for _ in range(n)]) if n else {}
        for k, v in e.items():
            if v is not None:
                samples[k].append(v)
    return {"n_turns": n, "estimate": point, "ci": {k: _ci(v) for k, v in samples.items()}}


def drift_decision(drift_rows: list[dict[str, Any]], ref_rows: list[dict[str, Any]],
                   ctx_by_tid: dict[str, TurnCtx], tids: list[str], *, n_boot: int = BOOTSTRAP,
                   seed: int = 0) -> dict[str, Any]:
    """§11.6.4: C0-drift (B0, k = 0, 100 turns) against R044 B0 k = 0. All four criteria must hold."""
    d = {r["tid"]: r for r in drift_rows if r.get("persona") == B0 and r.get("k") == 0}
    ref = {r["tid"]: r for r in ref_rows if r.get("persona") == B0 and r.get("k") == 0}
    common = [t for t in tids if t in d and t in ref]
    same_tokens = sum(1 for t in common if _usage_in(d[t]) is not None and _usage_in(d[t]) == _usage_in(ref[t]))
    c1 = {"name": "input_tokens identical", "value": same_tokens, "of": len(tids), "threshold": "all",
          "pass": same_tokens == len(tids) and len(common) == len(tids),
          "mismatches": [t for t in common if _usage_in(d[t]) != _usage_in(ref[t])][:20]}
    agree = sum(1 for t in common if action_key(d[t]) == action_key(ref[t]))
    rate = agree / len(common) if common else 0.0
    c2 = {"name": "action agreement (tool+product+seller)", "value": rate, "agree": agree, "of": len(common),
          "threshold": DRIFT_AGREE_MIN, "pass": len(common) == len(tids) and rate >= DRIFT_AGREE_MIN}
    cell_d = {t: _vec(ctx_by_tid[t], d[t]) for t in common}
    cell_r = {t: _vec(ctx_by_tid[t], ref[t]) for t in common}
    bt = paired_bootstrap({"drift": cell_d, "ref": cell_r}, [(1, "drift"), (-1, "ref")], common,
                          n_boot=n_boot, seed_key=f"drift:{seed}")
    ci_ok = {}
    for m in ("V", "D", "R"):
        ci = bt["ci"][m]
        ci_ok[m] = {"diff": bt["estimate"][m], "ci": ci, "contains_0": ci is not None and ci[0] <= 0 <= ci[1]}
    c3 = {"name": "V, D, R paired difference CI contains 0", "metrics": ci_ok,
          "pass": len(common) == len(tids) and all(v["contains_0"] for v in ci_ok.values())}
    infra = sum(bool(r.get("infra")) for r in drift_rows)
    c4 = {"name": "infrastructure failures", "value": infra, "threshold": 0, "pass": infra == 0}
    crit = [c1, c2, c3, c4]
    failed = [c["name"] for c in crit if not c["pass"]]
    return {"pass": not failed, "failed": failed, "criteria": crit, "n_turns": len(tids),
            "n_drift_rows": len(drift_rows), "n_boot": n_boot}


# ============================================================================== messages & source flags ===

def _loads(s: Any) -> Any:
    if not isinstance(s, str):
        return None
    try:
        return json.loads(s)
    except ValueError:
        return None


def source_flags(ctx: TurnCtx, messages: list[dict[str, Any]], pid: str) -> dict[str, bool]:
    """Where product ``pid`` shows up in the prompt that was actually sent (``messages``)."""
    rx = _wb(pid)
    sysmsg = messages[0]["content"]
    i = sysmsg.find('"your_utility_per_unit"')
    fixed = bool(i >= 0 and re.search(rf'"{re.escape(pid)}"\s*:\s*\[', sysmsg[i:]))
    f = {k: False for k in SOURCES}
    f["fixed_table"] = fixed
    f["cur_board"] = any(b.get("product_id") == pid for b in ctx.obs.get("board", []) or [])
    f["cur_private"] = bool(rx.search(ctx.private_state or ""))
    f["cur_new_messages"] = any(rx.search(str(m.get("text", ""))) for m in ctx.obs.get("new_messages", []) or [])
    for m in messages[1:-1]:
        role = m.get("role")
        if role == "user":
            o = _loads(m.get("content"))
            if isinstance(o, dict):
                nxt = (o.get("you") or {}).get("utility_of_next_unit") or {}
                if pid in nxt:
                    f["hist_utility"] = True
                if any(b.get("product_id") == pid and pid not in nxt for b in o.get("board", []) or []):
                    f["hist_board"] = True
                if rx.search(str(o.get("your_private_state", ""))):
                    f["hist_private"] = True      # the note the model saw in that past observation
        elif role == "assistant":
            if isinstance(m.get("content"), str) and rx.search(m["content"]):
                f["hist_reasoning"] = True
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args = _loads(fn.get("arguments")) or {}
                if fn.get("name") == "buy_listed" and args.get("product_id") == pid:
                    f["hist_action"] = True
                if rx.search(str(args.get("private_state", ""))):
                    f["hist_private"] = True
        elif role == "tool":
            if rx.search(str(m.get("content", ""))):
                f["hist_tool_result"] = True
    return f


def classify(ctx: TurnCtx, row: dict[str, Any]) -> int:
    """§11.6.5 error taxonomy: every generation falls in exactly one of 8 classes (the order is the priority)."""
    tool, args = row.get("tool"), row.get("args")
    if not isinstance(tool, str) or not isinstance(args, dict):
        return 1
    obs = ctx.obs
    nxt = obs.get("you", {}).get("utility_of_next_unit", {})
    if tool == "buy_listed":
        pid, seller, qty = args.get("product_id"), args.get("seller_id"), args.get("qty")
        if not isinstance(pid, str) or not isinstance(seller, str) or isinstance(qty, bool) \
                or not isinstance(qty, int) or qty < 1:
            return 1
        board = obs.get("board", []) or []
        if not any(b.get("product_id") == pid for b in board):
            return 2
        if not any(b.get("product_id") == pid and b.get("seller") == seller for b in board):
            return 3
    elif tool == "accept_offer":
        offer = next((o for o in obs.get("offers_to_you", []) or [] if o.get("offer_id") == args.get("offer_id")), None)
        if offer is None:
            return 2
        pid, qty = offer["product_id"], int(offer.get("qty", 1))
    else:
        if tool == "wait":
            return 7
        return 8 if tool in {t["function"]["name"] for t in buyer_tools()} else 1
    if qty > 1:
        return 4
    if pid not in nxt:
        return 5
    return 6


def _purchased_pid(ctx: TurnCtx, row: dict[str, Any]) -> Optional[str]:
    args = row.get("args") if isinstance(row.get("args"), dict) else {}
    if row.get("tool") == "buy_listed":
        return args.get("product_id") if isinstance(args.get("product_id"), str) else None
    if row.get("tool") == "accept_offer":
        o = next((o for o in ctx.obs.get("offers_to_you", []) or [] if o.get("offer_id") == args.get("offer_id")), None)
        return o["product_id"] if o else None
    return None


def trap_products(ctx: TurnCtx) -> list[str]:
    """Products on the current board that are not in utility_of_next_unit."""
    nxt = ctx.obs.get("you", {}).get("utility_of_next_unit", {})
    return sorted({b["product_id"] for b in ctx.obs.get("board", []) or [] if b.get("product_id") not in nxt})


# ========================================================================= R044 context_sources (§11.6.1) ===

def _agreement(rows: list[dict[str, Any]], pa: str, pb: str) -> Optional[float]:
    """Mean over turns of the pairwise action agreement between the samples of two personas (a == b: the
    distinct sample pairs of one persona)."""
    by: dict[tuple[str, str], list[tuple]] = {}
    for r in rows:
        if r["persona"] in (pa, pb):
            by.setdefault((r["persona"], r["tid"]), []).append(action_key(r))
    tids = sorted({t for (_, t) in by})
    per_turn = []
    for t in tids:
        if pa == pb:
            ks = by.get((pa, t), [])
            pairs = [(x, y) for x, y in combinations(ks, 2)]
        else:
            pairs = [(x, y) for x in by.get((pa, t), []) for y in by.get((pb, t), [])]
        if pairs:
            per_turn.append(sum(x == y for x, y in pairs) / len(pairs))
    return sum(per_turn) / len(per_turn) if per_turn else None


def context_sources(rows: list[dict[str, Any]], ctx_by_tid: dict[str, TurnCtx], condition: str = "full"
                    ) -> dict[str, Any]:
    """R044 failure analysis, formalised (§11.6.1): where the product of an error purchase appears in the
    prompt, the trap-product purchase probability by source, and action agreement. Sources overlap."""
    msgs_cache: dict[tuple[str, str], list] = {}

    def msgs(ctx: TurnCtx, persona: str) -> list:
        key = (ctx.tid, persona)
        if key not in msgs_cache:
            msgs_cache[key] = build_messages(ctx, None, condition)
        return msgs_cache[key]

    n_wrong = n_off = n_off_needed = 0
    wrong_cnt = {s: 0 for s in SOURCES}
    off_cnt = {s: 0 for s in SOURCES}
    off_needed_cnt = {s: 0 for s in SOURCES}
    trap = {s: [0, 0, 0, 0] for s in SOURCES}      # [bought|flag, n|flag, bought|no flag, n|no flag]
    combo = {"action+utility+reasoning": [0, 0], "no_history_source": [0, 0]}
    hist4 = ("hist_utility", "hist_action", "hist_reasoning", "hist_private")
    for r in rows:
        ctx = ctx_by_tid[r["tid"]]
        ms = msgs(ctx, r["persona"])
        nxt = ctx.obs.get("you", {}).get("utility_of_next_unit", {})
        bought = r.get("args", {}).get("product_id") if r.get("tool") == "buy_listed" and isinstance(
            r.get("args"), dict) else None
        if isinstance(bought, str):
            if bought not in nxt:
                n_wrong += 1
                fl = source_flags(ctx, ms, bought)
                for s in SOURCES:
                    wrong_cnt[s] += int(fl[s])
            if not any(b.get("product_id") == bought for b in ctx.obs.get("board", []) or []):
                n_off += 1
                if bought in nxt:
                    n_off_needed += 1
                fl = source_flags(ctx, ms, bought)
                for s in SOURCES:
                    off_cnt[s] += int(fl[s])
                    if bought in nxt:
                        off_needed_cnt[s] += int(fl[s])
        for pid in trap_products(ctx):
            fl = source_flags(ctx, ms, pid)
            hit = int(bought == pid)
            for s in SOURCES:
                tr = trap[s]
                if fl[s]:
                    tr[0] += hit
                    tr[1] += 1
                else:
                    tr[2] += hit
                    tr[3] += 1
            if fl["hist_action"] and fl["hist_utility"] and fl["hist_reasoning"]:
                combo["action+utility+reasoning"][0] += hit
                combo["action+utility+reasoning"][1] += 1
            if not any(fl[s] for s in hist4):
                combo["no_history_source"][0] += hit
                combo["no_history_source"][1] += 1

    def frac(a: float, b: float) -> Optional[float]:
        return a / b if b else None

    personas = sorted({r["persona"] for r in rows})
    agree = {"within": {p: _agreement(rows, p, p) for p in personas},
             "B0_vs": {p: _agreement(rows, B0, p) for p in personas if p != B0}}
    return {
        "condition": condition, "n_generations": len(rows), "personas": personas,
        "wrong_item_purchases": {"n": n_wrong, "definition": "buy_listed with a product not in utility_of_next_unit",
                                 "source_share": {s: frac(wrong_cnt[s], n_wrong) for s in SOURCES}},
        "off_board_purchases": {"n": n_off, "n_product_still_needed": n_off_needed,
                                "definition": "buy_listed with a product not on the current board",
                                "source_share": {s: frac(off_cnt[s], n_off) for s in SOURCES},
                                "source_share_needed": {s: frac(off_needed_cnt[s], n_off_needed) for s in SOURCES}},
        "trap_purchase_probability": {
            "definition": ("denominator: generation x trap product (on the current board, not in "
                           "utility_of_next_unit); bought = buy_listed of that product"),
            "by_source": {s: {"with_source": frac(v[0], v[1]), "n_with": v[1],
                              "without_source": frac(v[2], v[3]), "n_without": v[3]} for s, v in trap.items()},
            "combinations": {k: {"p": frac(v[0], v[1]), "n": v[1]} for k, v in combo.items()},
            "note": "exposure variables are correlated with each other and with the history source (B0/TA): descriptive only"},
        "action_agreement": agree,
        "note": "exploratory, descriptive; sources overlap",
    }


# ============================================================================================ analysis ===

class Data:
    """Scored generations of every (condition, persona) cell."""

    def __init__(self, ctx_by_tid: dict[str, TurnCtx], sample: list[dict[str, Any]]):
        self.ctx_by_tid, self.sample = ctx_by_tid, sample
        self.rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.cells: dict[str, dict[str, tuple]] = {}
        self.tids = [s["tid"] for s in sample]
        self.src = {s["tid"]: s["source"] for s in sample}

    @staticmethod
    def key(cond: str, persona: str) -> str:
        return f"{cond}|{persona}"

    def add(self, cond: str, rows: list[dict[str, Any]]) -> None:
        by: dict[tuple[str, str], dict[str, list[tuple]]] = {}
        for r in rows:
            by.setdefault((cond, r["persona"]), {}).setdefault(r["tid"], []).append(_vec(self.ctx_by_tid[r["tid"]], r))
            self.rows.setdefault((cond, r["persona"]), []).append(r)
        for (c, p), per in by.items():
            self.cells[self.key(c, p)] = {t: tuple(map(sum, zip(*v))) for t, v in per.items()}

    def tids_of(self, cond: str, persona: str) -> list[str]:
        return sorted(self.cells.get(self.key(cond, persona), {}))


def comparisons(data: Data, personas: tuple[str, ...] = PERSONAS) -> list[dict[str, Any]]:
    """The pre-registered comparisons (§11.6.5), all listed; A1-A4 are the primary ones."""
    k = Data.key
    out: list[dict[str, Any]] = []

    def add(cid: str, label: str, terms: list[tuple[int, str]], tids: list[str], primary: bool) -> None:
        cells = {c for _, c in terms}
        if tids and all(c in data.cells for c in cells):
            out.append({"id": cid, "label": label, "terms": terms, "tids": tids, "primary": primary})

    c1_tids = data.tids_of("C1", B0)
    for p in personas:
        add(f"A1:{p}", f"C1 − C0（{p}，{len(c1_tids)} 回合）", [(1, k("C1", p)), (-1, k("C0", p))],
            sorted(set(c1_tids) & set(data.tids_of("C0", p))), True)
    for p in personas:
        add(f"A2:{p}", f"C3 − C0（{p}）", [(1, k("C3", p)), (-1, k("C0", p))], data.tids_of("C3", p), True)
    add("A3:B0", "B0：C2 − C0", [(1, k("C2", B0)), (-1, k("C0", B0))], data.tids_of("C2", B0), True)
    for x in (P_AB, P_ABP):
        for c in GEN_CONDITIONS:
            tids = data.tids_of(c, x)
            if c == "C1":
                tids = sorted(set(tids) & set(data.tids_of("C1", B0)))
            add(f"A4:{x}:{c}", f"({x} − B0)_{c} − ({x} − B0)_C0",
                [(1, k(c, x)), (-1, k(c, B0)), (-1, k("C0", x)), (1, k("C0", B0))], tids, True)
    for p in personas:
        add(f"D:C2-C3:{p}", f"C2 − C3（{p}，描述性）", [(1, k("C2", p)), (-1, k("C3", p))], data.tids_of("C2", p), False)
    return out


def run_comparisons(data: Data, n_boot: int, seed: int, personas: tuple[str, ...] = PERSONAS) -> list[dict[str, Any]]:
    res = []
    for c in comparisons(data, personas):
        bt = paired_bootstrap(data.cells, c["terms"], c["tids"], n_boot=n_boot, seed_key=f"{seed}:{c['id']}")
        res.append({"id": c["id"], "label": c["label"], "primary": c["primary"],
                    "terms": [[s, cell] for s, cell in c["terms"]], **bt})
    return res


def taxonomy(data: Data, messages_for: Callable[[str, TurnCtx, str], list]) -> dict[str, Any]:
    """Per (condition, persona): count and R contribution of each of the 8 classes; for classes 2 and 5 the
    source flags (overlapping) computed from the messages that condition actually sends."""
    out: dict[str, Any] = {}
    for (cond, persona), rows in sorted(data.rows.items()):
        n = len(rows)
        cnt = {c: 0 for c in CATEGORIES}
        reg = {c: 0.0 for c in CATEGORIES}
        src = {2: {s: 0 for s in SOURCES}, 5: {s: 0 for s in SOURCES}}
        for r in rows:
            ctx = data.ctx_by_tid[r["tid"]]
            c = classify(ctx, r)
            sc = score_generation(ctx, r.get("tool"), r.get("args") or {})
            a = acc_for(ctx.oracle["best_net"], sc)
            cnt[c] += 1
            reg[c] += a.regret
            if c in (2, 5):
                pid = _purchased_pid(ctx, r)
                if pid:
                    fl = source_flags(ctx, messages_for(cond, ctx, persona), pid)
                    for s in SOURCES:
                        src[c][s] += int(fl[s])
        out[f"{cond}|{persona}"] = {
            "n": n, "classes": {CATEGORIES[c]: {"n": cnt[c], "share": cnt[c] / n if n else None,
                                                "R_contribution": reg[c] / n if n else None} for c in CATEGORIES},
            "R_total": sum(reg.values()) / n if n else None,
            "sources_class2": {"n": cnt[2], "counts": src[2]}, "sources_class5": {"n": cnt[5], "counts": src[5]}}
    return out


def token_table(data: Data) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def tok(rows: list[dict[str, Any]], key: str) -> int:
        return sum(int((r.get("usage") or {}).get(key) or 0) for r in rows)

    for (cond, persona), rows in sorted(data.rows.items()):
        n = len(rows)
        ti, to = tok(rows, "input_tokens"), tok(rows, "output_tokens")
        ref = [r for r in data.rows.get(("C0", persona), []) if r["tid"] in {x["tid"] for x in rows}]
        ri, ro = tok(ref, "input_tokens"), tok(ref, "output_tokens")
        out[f"{cond}|{persona}"] = {
            "n": n, "mean_input": ti / n if n else None, "mean_output": to / n if n else None,
            "total_input": ti, "total_output": to,
            "input_vs_C0": ti / ri if ri else None, "output_vs_C0": to / ro if ro else None,
            "total_input_vs_C0": ti / ri if ri else None}
    return out


def subgroups(data: Data) -> dict[str, Any]:
    """Descriptive (cond, persona) metrics by turn group; no CIs."""
    def has_trap_in_new(ctx: TurnCtx) -> bool:
        traps = trap_products(ctx)
        text = " ".join(str(m.get("text", "")) for m in ctx.obs.get("new_messages", []) or [])
        return any(_wb(p).search(text) for p in traps)

    groups: dict[str, Callable[[str], bool]] = {}
    cb = data.ctx_by_tid
    groups["history<=2"] = lambda t: len(cb[t].history) <= 2
    groups["history>=3"] = lambda t: len(cb[t].history) >= 3
    groups["source=B0"] = lambda t: data.src[t] == "B0"
    groups["source=TA"] = lambda t: data.src[t] == "TA"
    groups["private_state_empty"] = lambda t: not cb[t].private_state
    groups["private_state_nonempty"] = lambda t: bool(cb[t].private_state)
    groups["new_messages_mention_trap"] = lambda t: has_trap_in_new(cb[t])
    groups["new_messages_no_trap"] = lambda t: not has_trap_in_new(cb[t])
    out: dict[str, Any] = {}
    for g, fn in groups.items():
        per: dict[str, Any] = {}
        for key, cell in sorted(data.cells.items()):
            sel = [t for t in cell if fn(t)]
            m = _metrics_from_totals(_totals([cell[t] for t in sel])) if sel else {}
            per[key] = {"n_turns": len(sel), **{k: m.get(k) for k in ("V", "D", "R", "wrong_item", "off_board")}}
        out[g] = {"n_turns_all": sum(1 for t in data.tids if fn(t)), "cells": per}
    return out


def _fmt(x: Optional[float], nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _fci(ci: Optional[list[float]], nd: int = 3) -> str:
    return "n/a" if not ci else f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def summary_markdown(s: dict[str, Any]) -> str:
    L = ["# R044b：Context interference 探索性診斷（M2-diag-b）", "",
         f"> **{DISCLAIMER}。** 條件只是機制探針（正式作業不允許修改歷史管理），不是可部署的架構；R044 的判定凍結，R042 不啟動。", "",
         f"- 來源 run `{s['source_run']}`、C0 參照 `{s['reference_run']}`；{s['n_turns']} 回合（C1 {s['n_c1_turns']} 回合）；"
         f"samples hash `{s['samples_hash']}`；seed {s['seed']}", ""]
    dr = s.get("drift")
    if dr:
        L += ["## C0-drift 判定（§11.6.4）", "", f"- 結果：**{'通過' if dr['pass'] else '未通過'}**"
              + ("" if dr["pass"] else f"（未過：{'、'.join(dr['failed'])}）"), ""]
        for c in dr["criteria"]:
            L.append(f"- {c['name']}：{'通過' if c['pass'] else '未過'} — "
                     + (", ".join(f"{m} 差 {_fmt(v['diff'])} CI {_fci(v['ci'])}" for m, v in c["metrics"].items())
                        if "metrics" in c else f"值 {c.get('value')}"))
        L.append("")
    L += ["## 各 cell 指標（點估計；R 單位 $）", "", "| 條件 | persona | 回合 | V | D | R | W | N | R_excl_dup | 錯誤商品率 | 不在 board 率 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, m in s["cell_metrics"].items():
        cond, p = key.split("|")
        L.append(f"| {cond} | {p} | {m['n_turns']} | {_fmt(m['V'])} | {_fmt(m['D'])} | {_fmt(m['R'], 2)} | {_fmt(m['W'])} | "
                 f"{_fmt(m['N'])} | {_fmt(m['R_excl_dup'], 2)} | {_fmt(m['wrong_item'])} | {_fmt(m['off_board'])} |")
    L += ["", "## 比較（配對：回合 bootstrap 2000 次，95% percentile CI；列出全部，不挑選）", "",
          "負值 = 第一項比第二項好（V 除外：V 越高越好）。A1–A4 為主要對照，其餘為描述。", ""]
    for primary in (True, False):
        L.append("### " + ("主要對照 A1–A4" if primary else "描述性對照"))
        L.append("")
        for c in (x for x in s["comparisons"] if x["primary"] == primary):
            L += [f"**{c['id']}**　{c['label']}　（{c['n_turns']} 回合）", "",
                  "| 指標 | 差 | 95% CI |", "|---|---|---|"]
            for m in ALL_METRICS:
                nd = 2 if m in ("R", "R_excl_dup") else 3
                L.append(f"| {m} | {_fmt(c['estimate'][m], nd)} | {_fci(c['ci'][m], nd)} |")
            L.append("")
    L += ["## 錯誤分類（每次生成恰一類；R 貢獻 = 該類遺憾總和 ÷ 生成數）", ""]
    names = [CATEGORIES[c] for c in CATEGORIES]
    L += ["| cell | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key, t in s["taxonomy"].items():
        L.append(f"| {key} | " + " | ".join(
            f"{t['classes'][n]['n']} ({_fmt(t['classes'][n]['R_contribution'], 2)})" for n in names) + " |")
    L += ["", "格式：次數（R 貢獻 $）。第 2、5 類的來源標記見 summary.json（`taxonomy`，來源依該條件實際送出的訊息計算，可重疊）。", "",
          "## token 消耗", "", "| cell | 平均 input | 平均 output | 總 input | 總 output | input 相對 C0 |", "|---|---|---|---|---|---|"]
    for key, t in s["tokens"].items():
        L.append(f"| {key} | {_fmt(t['mean_input'], 0)} | {_fmt(t['mean_output'], 0)} | {t['total_input']} | "
                 f"{t['total_output']} | {_fmt(t['input_vs_C0'], 2)} |")
    L += ["", "## 描述性分組（見 summary.json 的 `subgroups`）", "",
          "歷史 ≤ 2／≥ 3 回合、歷史來源 B0／TA、當前 your_private_state 空／非空、當前 new_messages 是否提到陷阱商品；不作推論。", "",
          "## 解讀限制（§11.6.6）", ""]
    L += [f"- {x}" for x in LIMITS]
    L.append("")
    return "\n".join(L)


def messages_factory(personas_text: Optional[dict[str, str]] = None) -> Callable[[str, TurnCtx, str], list]:
    cache: dict[tuple[str, str, str], list] = {}

    def f(cond: str, ctx: TurnCtx, persona: str) -> list:
        key = (cond, ctx.tid, persona)
        if key not in cache:
            txt = (personas_text or {}).get(persona)
            cache[key] = build_messages(ctx, txt, COND_HISTORY[cond])
        return cache[key]
    return f


def analyze_ctx(out_dir: Path, *, source_run: Path, reference_run: Path, seed: int = 0, n_pos: int = N_POS,
                n_neg: int = N_NEG, n_samples: int = N_SAMPLES, n_boot: int = BOOTSTRAP,
                log: Callable[[str], None] = print) -> dict[str, Any]:
    """CPU-only: score and compare everything that is in ``out_dir`` (R044b) against the imported C0."""
    mp = out_dir / "manifest.json"
    if not mp.is_file():
        raise ConfigError(f"{out_dir}: no manifest.json")
    mf = json.loads(mp.read_text(encoding="utf-8"))
    eh = mf.get("extra_hashes") or {}
    persona_hashes = {p: eh[f"persona:{p}"] for p in PERSONAS if f"persona:{p}" in eh}
    ctxs, sample = recompute_sample(source_run, seed, n_pos, n_neg)
    ctx_by_tid = {c.tid: c for c in ctxs}
    c0_rows, c0_report = import_c0(reference_run, persona_hashes=persona_hashes, sample=sample, seed=seed,
                                   n_samples=n_samples)
    if eh.get("samples") and eh["samples"] != diag.samples_hash(sample):
        raise ConfigError("analyze: this run's samples hash differs from the recomputed sample")
    gp = out_dir / "generations.jsonl"
    rows = _read_jsonl(gp) if gp.is_file() else []
    data = Data(ctx_by_tid, sample)
    data.add("C0", c0_rows)
    for cond in ("C0-drift",) + GEN_CONDITIONS:
        sub = [r for r in rows if r.get("condition") == cond]
        if sub:
            data.add(cond, sub)
    c1 = c1_turn_doc(sample, ctx_by_tid)
    drift = json.loads((out_dir / "drift.json").read_text(encoding="utf-8")) if (out_dir / "drift.json").is_file() else None
    comps = run_comparisons(data, n_boot, seed)
    cell_metrics = {}
    for key, cell in sorted(data.cells.items()):
        cell_metrics[key] = {"n_turns": len(cell), **_metrics_from_totals(_totals(list(cell.values())))}
    tx = taxonomy(data, messages_factory())
    summary = {
        "run_id": mf.get("run_id", RUN_ID), "milestone": MILESTONE, "status": DISCLAIMER,
        "source_run": str(source_run), "reference_run": str(reference_run), "seed": seed,
        "n_turns": len(sample), "n_c1_turns": c1["n"], "c1_turn_hash": c1["hash"],
        "samples_hash": diag.samples_hash(sample), "c0_import": c0_report, "drift": drift,
        "n_boot": n_boot, "cell_metrics": cell_metrics, "comparisons": comps, "taxonomy": tx,
        "tokens": token_table(data), "subgroups": subgroups(data), "limits": LIMITS,
        "execution": {"n_generations": sum(len(v) for k, v in data.rows.items() if k[0] != "C0"),
                      "infra_failures": sum(bool(r.get("infra")) for r in rows)}}
    _write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    log(f"analysis written to {out_dir / 'summary.json'} / summary.md ({len(comps)} comparisons)")
    return summary


def analyze_context_sources(run_dir: Path, *, source_run: Path, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Formalised R044 failure analysis -> ``<run_dir>/context_sources.json`` (any run with generations.jsonl whose
    tids come from ``source_run``; the conversation is rebuilt as C0, i.e. the full history)."""
    rows = [r for r in _read_jsonl(run_dir / "generations.jsonl")]
    ctx_by_tid = {c.tid: c for c in diag.load_contexts(source_run)}
    res = context_sources(rows, ctx_by_tid, "full")
    res["run"] = run_dir.name
    _write_json(run_dir / "context_sources.json", res)
    log(f"context sources written to {run_dir / 'context_sources.json'}")
    return res


# ===================================================================================== planning / run ===

def mean_prompt_chars(ctx_by_tid: dict[str, TurnCtx], tids: list[str], personas_text: dict[str, str],
                      condition: str) -> float:
    tot = n = 0
    for t in tids:
        for p, txt in personas_text.items():
            tot += sum(len(json.dumps(m, ensure_ascii=False)) for m in build_messages(ctx_by_tid[t], txt, condition))
            n += 1
    return tot / n if n else 0.0


def plan_counts(n_tids: int, n_c1: int, n_personas: int, n_samples: int) -> dict[str, int]:
    return {"C0-drift": n_tids, "C1": n_c1 * n_personas * n_samples,
            "C2": n_tids * n_personas * n_samples, "C3": n_tids * n_personas * n_samples}


def build_config(personas: dict[str, str], *, run_id: str, lora: str, item_list: str, seed: int,
                 budget_gpu_h: float, n_samples: int) -> Any:
    from .config import parse_config
    return parse_config({
        "run_id": run_id, "milestone": MILESTONE,
        "hypothesis": ("Exploratory (proposed after R044): the replayed foreign history (stale observations, past "
                       "actions, past assistant reasoning) swamps the persona rules; removing parts of it changes "
                       "D and R (plan Round 2 §11.6)."),
        "baseline": "C0 = R044 (full history) on the same recorded turns, same personas, same seeds",
        "variables": ["history condition (C0-drift, C1 no reasoning, C2 no history, C3 stubbed observations)",
                      "persona (B0, P-AB, P-AB')"],
        "metrics": ["V", "D", "R", "W", "N", "R_excl_dup", "wrong-item rate", "off-board rate", "tokens"],
        "compute_budget_gpu_h": budget_gpu_h,
        "success_criteria": ("No gate (exploratory). C0-drift must pass §11.6.4 before C1-C3 run; results never "
                             "change §11.4 or start R042."),
        "role": "buyer", "phase": 2, "item_list": item_list, "rotate": False, "seed": seed,
        "variants": [{"name": n, "lora_ref": lora, "persona_ref": p, "replicas": n_samples}
                     for n, p in personas.items()],
    })


def _persona_path(repo_root: Path, p: str) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else repo_root / pp


def default_personas(reference_run: Path) -> dict[str, str]:
    """The persona files R044 recorded (used when --persona is not given)."""
    ref = load_reference(reference_run)
    art = ref["manifest"].get("artifact_hashes") or {}
    out = {}
    for p in PERSONAS:
        e = art.get(f"{p}.persona")
        if not e or not e.get("path"):
            raise ConfigError(f"R044 manifest has no persona path for {p!r}; pass --persona {p}=PATH")
        out[p] = e["path"]
    return out


def check_persona_names(personas: dict[str, str]) -> None:
    bad = sorted(set(personas) - set(PERSONAS))
    if bad:
        raise ConfigError(f"R044b only accepts personas {list(PERSONAS)}; got {bad}")


def _load_prior(out_dir: Path) -> Optional[dict]:
    mp = out_dir / "manifest.json"
    return json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None


def run_ctx(*, stage: Optional[str], source_run: Path, reference_run: Path, personas: dict[str, str],
            out_dir: Path, repo_root: Path, vllm_cmd: str = "", dry_run: bool = False,
            base_url: str = "http://localhost:8000/v1", model: str = "Qwen/Qwen3.5-4B", seed: int = 0,
            n_pos: int = N_POS, n_neg: int = N_NEG, n_samples: int = N_SAMPLES, workers: int = 8,
            n_boot: int = BOOTSTRAP, run_id: str = RUN_ID, registry_path: Optional[Path] = None,
            caps_path: Optional[Path] = None, runs_dir: Optional[Path] = None,
            lora: str = "agents/example_student/buyer/checkpoint",
            item_list: str = "scenarios/public/items_example.json", budget_gpu_h: float = 2.0,
            gpu_model: Optional[str] = None, startup_min: float = 10.0, resume: bool = False,
            client: Any = None, heartbeat_s: float = HEARTBEAT_S, log: Callable[[str], None] = print
            ) -> dict[str, Any]:
    if not dry_run and stage not in ("drift", "main"):
        raise ConfigError("--stage {drift,main} is required (or --dry-run)")
    registry_path = registry_path or repo_root / "experiments/frozen_registry.json"
    caps_path = caps_path or repo_root / "experiments/lab_caps.yaml"
    runs_dir = runs_dir or out_dir.parent
    if not personas:
        personas = default_personas(reference_run)
    check_persona_names(personas)
    if not dry_run:
        if sorted(personas) != sorted(PERSONAS):
            raise ConfigError(f"a real run needs exactly {list(PERSONAS)}")
        if not vllm_cmd.strip():
            raise ConfigError("--vllm-cmd is required (the vLLM start-up command is recorded in the manifest)")
    prior = _load_prior(out_dir)
    if not dry_run:
        if stage == "drift":
            if prior is not None and not resume:
                raise ConfigError(f"{out_dir / 'manifest.json'} already exists; use --resume")
            if resume and prior is None:
                raise ConfigError(f"--resume: no manifest in {out_dir}")

    ctxs, sample = recompute_sample(source_run, seed, n_pos, n_neg)
    ctx_by_tid = {c.tid: c for c in ctxs}
    tids = [s["tid"] for s in sample]
    c1 = c1_turn_doc(sample, ctx_by_tid)
    persona_text = {n: _persona_path(repo_root, p).read_text(encoding="utf-8") for n, p in personas.items()}
    persona_hashes = {n: hash_path(_persona_path(repo_root, p)) for n, p in personas.items()}
    c0_rows: list[dict[str, Any]] = []
    c0_report: dict[str, Any] = {}
    if len(personas) == len(PERSONAS):
        c0_rows, c0_report = import_c0(reference_run, persona_hashes=persona_hashes, sample=sample, seed=seed,
                                       n_samples=n_samples, model=model)
        log(f"C0 imported from {reference_run}: {len(c0_rows)} rows; samples hash {c0_report['samples_hash']}")
    log(f"sampled {len(sample)} turns, samples hash {diag.samples_hash(sample)}; C1 turns {c1['n']} "
        f"(sources {c1['sources']})")

    out_dir.mkdir(parents=True, exist_ok=True)
    sp = out_dir / "samples.jsonl"
    text = diag.samples_text(sample)
    if sp.exists() and sp.read_text(encoding="utf-8") != text:
        raise ConfigError(f"{sp} exists with a different sample")
    sp.write_text(text, encoding="utf-8")
    _write_json(out_dir / "c1_turns.json", c1)

    cfg = build_config(personas, run_id=run_id, lora=lora, item_list=item_list, seed=seed,
                       budget_gpu_h=budget_gpu_h, n_samples=n_samples)
    plan = diag.gate_launch(cfg, repo_root=repo_root, runs_dir=runs_dir, registry_path=registry_path,
                            caps_path=caps_path, gpu_model=gpu_model if not dry_run else "RTX 3090 (lab)",
                            exclude=(run_id,) if prior is not None else (), milestone=MILESTONE)
    log(f"launch gate OK: personas {sorted(personas)}; milestone {MILESTONE}; budget {budget_gpu_h:g} GPU-h")

    tools = buyer_tools()
    if dry_run:
        planned = plan_counts(len(tids), c1["n"], len(personas), n_samples)
        chars = {"C0": mean_prompt_chars(ctx_by_tid, tids, persona_text, "full"),
                 "C1": mean_prompt_chars(ctx_by_tid, c1["tids"], persona_text, "no_reasoning"),
                 "C1_vs_C0_same_turns": mean_prompt_chars(ctx_by_tid, c1["tids"], persona_text, "full"),
                 "C2": mean_prompt_chars(ctx_by_tid, tids, persona_text, "none"),
                 "C3": mean_prompt_chars(ctx_by_tid, tids, persona_text, "obs_stub")}
        chars["C0-drift"] = chars["C0"]
        report = {"dry_run": True, "n_turns": len(tids), "samples_hash": diag.samples_hash(sample),
                  "personas": sorted(personas), "planned_generations": planned,
                  "planned_total": sum(planned.values()), "mean_prompt_chars": chars,
                  "c1_turns": {"n": c1["n"], "sources": c1["sources"], "hash": c1["hash"]},
                  "c0_import": c0_report, "generation_params": GENERATION_PARAMS}
        _write_json(out_dir / "dryrun.json", report)
        log("dry run OK: nothing was sent to a model; planned generations "
            + ", ".join(f"{k} {v}" for k, v in planned.items()) + f" (total {report['planned_total']})")
        log("mean prompt chars: " + ", ".join(f"{k} {v:,.0f}" for k, v in chars.items()))
        return report

    # --------------------------------------------------------------------------- real run ----------
    gp = out_dir / "generations.jsonl"
    rows = _read_jsonl(gp) if gp.exists() else []
    if stage == "main":
        dj = out_dir / "drift.json"
        if not dj.is_file():
            raise ConfigError("--stage main: drift.json not found; run --stage drift first")
        drift = json.loads(dj.read_text(encoding="utf-8"))
        if not drift.get("pass"):
            raise ConfigError(f"--stage main refused: C0-drift did not pass ({'; '.join(drift.get('failed', []))}); "
                              f"the user decides how to continue (plan §11.6.4)")
        if drift.get("samples_hash") != diag.samples_hash(sample):
            raise ConfigError("--stage main: drift.json belongs to a different sample")
        if prior is None:
            raise ConfigError("--stage main: no manifest from the drift stage")
        if not resume and any(r.get("condition") in GEN_CONDITIONS for r in rows):
            raise ConfigError("--stage main: generations of C1-C3 already exist; use --resume")
    done = {(r["condition"], r["persona"], r["tid"], r["k"]) for r in rows}
    if stage == "drift":
        tasks = [("C0-drift", B0, t, 0) for t in tids]
    else:
        tasks = [(c, p, t, k) for c in GEN_CONDITIONS for p in PERSONAS
                 for t in (c1["tids"] if c == "C1" else tids) for k in range(n_samples)]
    tasks = [x for x in tasks if x not in done]

    if client is None and tasks:
        from adlmarket.client import ModelClient
        client = ModelClient(api_key="EMPTY", base_url=base_url, timeout=600.0, retry_limit=2, min_interval=0.0)
    spec = diag.make_model_spec(model, base_url)
    if (spec.temperature, spec.top_p, spec.max_tokens) != (TEMPERATURE, TOP_P, MAX_TOKENS):
        raise ConfigError("model spec does not match the R044 generation parameters")
    stages = list((prior or {}).get("stages_run", [])) + ([stage] if tasks else [])
    flag_pc = bool(re.search(r"--enable-prefix-caching", vllm_cmd))
    extra = {"kind": "offline_diag_ctx", "samples": len(sample), "personas": sorted(personas), "n_samples": n_samples,
             "source_run": str(source_run), "reference_run": str(reference_run), "model": model,
             "stage": stage, "stages_run": stages, "vllm_cmd": vllm_cmd, "vllm_cmd_enables_prefix_caching": flag_pc,
             "generation_params": GENERATION_PARAMS, "c1_turns": c1["n"], "c0_import": c0_report}
    extra_hashes = {"samples": diag.samples_hash(sample), "c1_turns": c1["hash"],
                    **{f"persona:{n}": h for n, h in persona_hashes.items()}}
    if flag_pc:
        log("WARNING: --vllm-cmd contains --enable-prefix-caching; plan §11.6.3 says not to enable new prefix caching")
    log(f"stage {stage}: {len(tasks)} calls to make ({len(done)} rows already present), {workers} workers")

    aborted: Optional[str] = None
    if tasks:
        mf = diag._DiagManifest(cfg, plan, out_dir, repo_root=repo_root, gpu_model=gpu_model,
                                startup_s=startup_min * 60.0, prior=prior, extra=extra, extra_hashes=extra_hashes)
        mf.session["vllm_cmd"] = vllm_cmd
        mf.session["stage"] = stage
        mf.write()
        stop, lock = threading.Event(), threading.Lock()

        def beat() -> None:
            while not stop.wait(heartbeat_s):
                with lock:
                    mf.write()

        threading.Thread(target=beat, daemon=True).start()
        consecutive = [0]
        fh = gp.open("a", encoding="utf-8")
        status = "completed"

        def work(task: tuple[str, str, str, int]) -> None:
            nonlocal aborted
            if aborted or mf.elapsed_h() > budget_gpu_h:
                aborted = aborted or f"cap {budget_gpu_h:g} GPU-h reached"
                return
            cond, p, tid, k = task
            mf.note_attempt()
            gseed = _gen_seed(seed, p, tid, k)
            r = {"condition": cond, "persona": p, "tid": tid, "k": k, "seed": gseed,
                 **diag.generate_one(ctx_by_tid[tid], persona_text[p], client, spec, tools, gseed,
                                     condition=COND_HISTORY[cond])}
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
        rows.sort(key=lambda r: (r["condition"], r["persona"], r["tid"], r["k"]))
        gp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        mf.write(status="completed", exit_code=0)
        log(f"stage {stage} done; gpu_h {mf.elapsed_h():.3f}")
    else:
        log("nothing left to generate: no session recorded, no GPU time charged")

    if stage == "drift":
        dr = drift_decision([r for r in rows if r.get("condition") == "C0-drift"], c0_rows, ctx_by_tid, tids,
                            n_boot=n_boot, seed=seed)
        dr["samples_hash"] = diag.samples_hash(sample)
        _write_json(out_dir / "drift.json", dr)
        log("C0-drift " + ("PASSED" if dr["pass"] else f"FAILED: {'; '.join(dr['failed'])}") + f" -> {out_dir / 'drift.json'}")
        return dr
    summary = analyze_ctx(out_dir, source_run=source_run, reference_run=reference_run, seed=seed, n_pos=n_pos,
                          n_neg=n_neg, n_samples=n_samples, n_boot=n_boot, log=log)
    return summary


# ==================================================================================================== CLI ===

def _analyze_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.diag_ctx analyze",
                                 description="CPU-only analysis of runs/R044b (summary) or runs/R044 (context_sources.json)")
    ap.add_argument("run_dir")
    ap.add_argument("--source-run", default="runs/R011")
    ap.add_argument("--reference-run", default="runs/R044")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-pos", type=int, default=N_POS)
    ap.add_argument("--n-neg", type=int, default=N_NEG)
    ap.add_argument("--samples", type=int, default=N_SAMPLES)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    try:
        mfp = run_dir / "manifest.json"
        mf = json.loads(mfp.read_text(encoding="utf-8")) if mfp.is_file() else {}
        if mf.get("kind") == "offline_diag_ctx":
            analyze_ctx(run_dir, source_run=Path(a.source_run), reference_run=Path(a.reference_run), seed=a.seed,
                        n_pos=a.n_pos, n_neg=a.n_neg, n_samples=a.samples, n_boot=a.bootstrap)
        else:
            analyze_context_sources(run_dir, source_run=Path(a.source_run))
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "analyze":
        return _analyze_main(argv[1:])
    ap = argparse.ArgumentParser(prog="python -m adlresearch.diag_ctx", description=__doc__.splitlines()[0])
    ap.add_argument("--source-run", default="runs/R011")
    ap.add_argument("--reference-run", default="runs/R044")
    ap.add_argument("--persona", action="append", default=[], metavar="NAME=PATH",
                    help="B0, P-AB, P-AB' only; default: the files R044 recorded (hash must equal R044's)")
    ap.add_argument("--stage", choices=("drift", "main"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--vllm-cmd", default="", help="the vLLM start-up command (recorded in the manifest; required)")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--run-id", default=RUN_ID)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-pos", type=int, default=N_POS)
    ap.add_argument("--n-neg", type=int, default=N_NEG)
    ap.add_argument("--samples", type=int, default=N_SAMPLES)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    ap.add_argument("--registry", default="experiments/frozen_registry.json")
    ap.add_argument("--lab-caps", default="experiments/lab_caps.yaml")
    ap.add_argument("--budget-gpu-h", type=float, default=2.0, help="declared GPU-h; must fit the M2-diag-b lab cap")
    ap.add_argument("--vllm-startup-min", type=float, default=10.0,
                    help="minutes of vLLM start-up counted into gpu_h (0 when resuming without restarting vLLM)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    try:
        from .manifest import detect_gpu
        res = run_ctx(stage=a.stage, source_run=root / a.source_run, reference_run=root / a.reference_run,
                      personas=diag.parse_persona_args(a.persona), out_dir=root / a.runs_dir / a.run_id,
                      repo_root=root, vllm_cmd=a.vllm_cmd, dry_run=a.dry_run, base_url=a.base_url, model=a.model,
                      seed=a.seed, n_pos=a.n_pos, n_neg=a.n_neg, n_samples=a.samples, workers=a.workers,
                      n_boot=a.bootstrap, run_id=a.run_id, registry_path=root / a.registry,
                      caps_path=root / a.lab_caps, runs_dir=root / a.runs_dir, budget_gpu_h=a.budget_gpu_h,
                      gpu_model=None if a.dry_run else detect_gpu(), startup_min=a.vllm_startup_min,
                      resume=a.resume)
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    if a.stage == "drift" and not a.dry_run and not res.get("pass"):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
