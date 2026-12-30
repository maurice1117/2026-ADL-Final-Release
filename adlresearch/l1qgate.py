"""R111: offline gate of the R110 adapter (rule-Q labels) against R093 (refine-logs/EXPERIMENT_PLAN_BUYER_Q_01.md §5).

    python -m adlresearch.l1qgate prepare                                  # CPU: the three context sets + task plan
    python -m adlresearch.l1qgate precheck --tokenizer <Qwen3.5-4B dir>    # prompt rebuild checks (lab)
    python -m adlresearch.l1qgate run --r093-adapter <dir> --r110-adapter <dir> --budget-gpu-h 2.5 --vllm-cmd "..."
    python -m adlresearch.l1qgate summarize                                # CPU, re-runnable

Registered before any R110 result. Persona B0 (persona_1), k = 3, the R084 / R094 seeds, both adapters on every context:
- main: R094's 120 contexts;  endgame: R094's 108 contexts (E4-E6, evaluation only);
- diff: contexts of the R093 seats in R105a-h (E1, E7; not trained on) where the rule-Q label and the R092 label differ,
  N_PER_RUN = 15 per run in sha256 order of the context id -> 120 of 527.

GO needs all three: (1) on diff, the R110 - R093 difference of the regret under rule Q has a 95% CI wholly below 0;
(2) on main, R110's V is not more than 3 pp below R093's; (3) on endgame, the R110 - R093 difference of D_gen is not
above 0, or its CI contains 0. Contexts are resampled, as in R094; the seat-cluster CI is descriptive.
INVALID: incomplete, infra > 1%, prompt rebuild, adapters not loaded or giving identical output everywhere.
GO only means R112 (market) is worth running; it does not mean R110 is better (AGENTS.md #13).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from . import diag, l1audit, l1data, l1endgame, l1eval, l1gate1, l1quality
from .diag import BOOTSTRAP, TurnCtx, buyer_tools
from .errors import ConfigError, ResearchError
from .hashing import hash_bytes, hash_file
from .replay46 import cell_metrics, check_source

RUN_ID, MILESTONE = "R111", "NP3-BUYER"
BASELINE, CANDIDATE = "R093", "R110"
ADAPTERS = (BASELINE, CANDIDATE)
SERVED = {"R093": "r111_r093", "R110": "r111_r110"}
PERSONA = l1eval.MAIN_PERSONA
K = l1eval.K_MAIN                                               # 3
DIFF_SOURCES = tuple(f"R105{x}" for x in "abcdefgh")            # E1: a-d, E7: e-h
N_PER_RUN = 15
N_DIFF_ALL = 527                                                # counted 2026-12-31, before any R110 result
SETS = {"main": l1eval.N_MAIN, "endgame": l1endgame.N_ENDGAME, "diff": len(DIFF_SOURCES) * N_PER_RUN}
N_GENERATIONS = len(ADAPTERS) * K * sum(SETS.values())          # 2 x 3 x (120 + 108 + 120) = 2,088
V_SAFETY_PP = l1eval.SAFETY_PP                                  # 0.03
INFRA_MAX = l1eval.INFRA_MAX                                    # 0.01
DISCLAIMER = "R111 只決定是否跑 R112 市場：GO 不代表 R110 有效，NO-GO 不代表 R110 無效（AGENTS.md #13）"
LIMITS = [
    "Q regret 用的機率表就是訓練標籤用的表，所以第 1 條只檢查模型有沒有學到規則，不能證明規則本身對；規則對不對要看 R112。",
    "情境取自 R093 走過的軌跡（R105），看不到新模型自己走出來的後續狀態，也看不到搶購。",
    "同一席位的情境彼此相關；主要 CI 以情境重抽（同 R094），以席位重抽的 CI 較寬，一併列出但不參與判定。",
    "收尾集來自 E4–E6，只做評估。",
]


# ===================================================================================== context sets ===

def differs(ctx: TurnCtx) -> bool:
    q = l1quality.to_call(l1quality.label_quality(ctx.obs, ctx.quality_varies, l1quality.list_prices(ctx)))
    return q != l1data.label_call(ctx, l1data.DAGGER_RULE)[:2]


def diff_contexts(runs_dir: Path) -> tuple[dict[str, TurnCtx], dict[str, int], int]:
    """(sampled contexts, their recorded input tokens, number of eligible contexts). Exclusions as in R094's sets:
    turns that did not reach the model, truncated history, no recorded token count."""
    ctxs: dict[str, TurnCtx] = {}
    tokens: dict[str, int] = {}
    total = 0
    for run in DIFF_SOURCES:
        path = runs_dir / run
        check_source(run, path)
        l1audit.guard_source(path)
        R = l1audit.load_run(path)
        tainted = l1data.truncated_in_window(R["seq"])
        found = {}
        for c in R["ctxs"]:
            if c.owner == "ta" or c.recorded.get("outcome") != "accepted" or \
                    (f"{c.market}/{c.agent}", c.tick) in tainted:
                continue
            exp, _ = l1data._expected(R["events"][c.tid].get("llm") or {})
            if exp is not None and differs(c):
                found[f"{run}:{c.tid}"] = (c, exp)
        total += len(found)
        pick = sorted(found, key=lambda t: hashlib.sha256(f"r111:{t}".encode()).hexdigest())[:N_PER_RUN]
        if len(pick) < N_PER_RUN:
            raise ConfigError(f"{run}: {len(pick)} contexts with a different label, need {N_PER_RUN}")
        for t in pick:
            ctxs[t], tokens[t] = found[t]
    return ctxs, tokens, total


def load(repo: Path, dataset: Path, source: Path, runs_dir: Path
         ) -> tuple[list[dict[str, Any]], dict[str, TurnCtx], dict[str, Any], dict[str, int]]:
    rows, ctxs, sel, tokens = l1endgame.load(repo, dataset, source, runs_dir)
    df, dtok, total = diff_contexts(runs_dir)
    if total != N_DIFF_ALL:
        raise ConfigError(f"{total} contexts with a different label, registered {N_DIFF_ALL}")
    sel = {"main": sel["main"], "endgame": sel["endgame"], "diff": sorted(df)}
    if {k: len(v) for k, v in sel.items()} != SETS:
        raise ConfigError(f"context sets {({k: len(v) for k, v in sel.items()})} != registered {SETS}")
    return rows, {**ctxs, **df}, sel, {**tokens, **dtok}


def selection_hash(sel: dict[str, list[str]]) -> str:
    return hash_bytes(json.dumps({k: sorted(sel[k]) for k in SETS}, sort_keys=True).encode("utf-8"))


def tasks(sel: dict[str, list[str]]) -> list[tuple[str, str, str, int]]:
    return [(a, PERSONA, t, k) for a in ADAPTERS for s in SETS for t in sorted(sel[s]) for k in range(K)]


# ========================================================================================== metrics ===

def q_score(ctx: TurnCtx, tool: Optional[str], args: Any) -> dict[str, Any]:
    """Regret of one action under rule Q: best positive candidate net (else 0) minus the action's net. As R in diag:
    a purchase nets value of one unit - price x qty, anything else (wait, an invalid call) nets 0."""
    lp, args = l1quality.list_prices(ctx), args if isinstance(args, dict) else {}
    best = max((c["net"] for c in l1quality.candidates(ctx.obs, ctx.quality_varies, lp)), default=0.0)
    sc = diag.score_generation(ctx, tool, args)
    net, known_low = 0.0, False
    if sc["purchase"] and sc["valid"]:
        if tool == "buy_listed":
            seller = args["seller_id"]
            price = next(b["price"] for b in ctx.obs["board"]
                         if b["seller"] == seller and b["product_id"] == sc["product_id"])
        else:
            o = next(o for o in ctx.obs["offers_to_you"] if o["offer_id"] == args["offer_id"])
            seller, price = o.get("seller"), o["price"]
        last = l1quality.last_grades(ctx.obs)
        net = l1quality.unit_value(ctx.obs, sc["product_id"], float(price), seller, ctx.quality_varies, lp, last) \
            - float(price) * sc["qty"]
        known_low = sc["product_id"] in ctx.quality_varies and last.get(seller) == "low"
    return {"regret": max(best, 0.0) - net, "known_low": known_low}


def q_cells(gens: list[dict[str, Any]], ctxs: dict[str, TurnCtx], tids: list[str]) -> dict[str, dict[str, dict]]:
    """adapter -> tid -> sums over its generations: n, regret, known_low, label (equals the rule-Q label)."""
    want, label = set(tids), {}
    for t in tids:
        c = ctxs[t]
        label[t] = l1quality.to_call(l1quality.label_quality(c.obs, c.quality_varies, l1quality.list_prices(c)))
    out: dict[str, dict[str, dict]] = {a: {} for a in ADAPTERS}
    for r in gens:
        if r["tid"] not in want or r.get("infra"):
            continue
        s = q_score(ctxs[r["tid"]], r.get("tool"), r.get("args"))
        c = out[r["adapter"]].setdefault(r["tid"], {"n": 0, "regret": 0.0, "known_low": 0, "label": 0})
        c["n"] += 1
        c["regret"] += s["regret"]
        c["known_low"] += s["known_low"]
        c["label"] += (r.get("tool"), r.get("args")) == label[r["tid"]]
    return out


def q_mean(cells: list[dict], key: str) -> Optional[float]:
    n = sum(c["n"] for c in cells)
    return sum(c[key] for c in cells) / n if n else None


def paired_q(cells: dict[str, dict[str, dict]], tids: list[str], key: str, *, n_boot: int, seed: int,
             cluster: bool = False) -> dict[str, Any]:
    """R110 - R093 of a per-generation mean with a percentile CI; contexts (or whole seats) resampled together."""
    a, b = cells[CANDIDATE], cells[BASELINE]
    tids = sorted(t for t in tids if t in a and t in b)
    if not tids:
        return {"n_contexts": 0, "n_clusters": 0, "estimate": None, "ci": None}
    groups: dict[str, list[str]] = {}
    for t in tids:
        groups.setdefault(l1eval.agent_market(t) if cluster else t, []).append(t)
    keys = sorted(groups)
    diff = lambda idx: q_mean([a[t] for t in idx], key) - q_mean([b[t] for t in idx], key)
    rng = random.Random(f"r111-boot:{seed}:{key}:{'cluster' if cluster else 'context'}")
    xs = [diff([t for _ in keys for t in groups[keys[rng.randrange(len(keys))]]]) for _ in range(n_boot)]
    return {"n_contexts": len(tids), "n_clusters": len(keys), "estimate": diff(tids), "ci": l1eval._ci(xs)}


# ============================================================================================= gate ===

def engineering(gens: list[dict[str, Any]], pre: Optional[dict[str, Any]], adapters: dict[str, Any],
                planned: set) -> dict[str, Any]:
    n, infra = len(gens), sum(bool(r.get("infra")) for r in gens)
    rate = infra / n if n else 1.0
    out: dict[tuple, dict[str, Any]] = {}
    for r in gens:
        if not r.get("infra"):
            out.setdefault((r["tid"], r["k"]), {})[r["adapter"]] = (
                r.get("tool"), json.dumps(r.get("args"), sort_keys=True), r.get("text"))
    both = [v for v in out.values() if len(v) == 2]
    same = sum(v[BASELINE] == v[CANDIDATE] for v in both)
    keys = [(r["adapter"], r["persona"], r["tid"], r["k"]) for r in gens]
    have = set(keys)
    checks = {
        "complete": {"pass": have == planned and len(keys) == len(have), "missing": len(planned - have),
                     "extra": len(have - planned), "duplicates": len(keys) - len(have),
                     "need": f"生成 = 計畫的 {N_GENERATIONS} 筆"},
        "infra": {"failures": infra, "rate": rate, "pass": rate <= INFRA_MAX, "need": f"基礎設施失敗 ≤ {INFRA_MAX:.0%}"},
        "prompt_rebuild": {"pass": bool(pre and pre.get("pass")), "need": "precheck 通過（三組情境）"},
        "adapter_effective": {"pairs": len(both), "identical": same, "pass": bool(both) and same < len(both),
                              "need": "R110 與 R093 的配對生成不全部相同"},
        "adapters_loaded": {"pass": bool(adapters.get("loaded")), "detail": adapters,
                            "need": "兩個 LoRA 都由 vLLM 載入，safetensors hash 正確"},
    }
    failed = [k for k, v in checks.items() if not v["pass"]]
    return {"pass": not failed, "failed": failed, "checks": checks}


def gate(q_cmp: dict[str, Any], v_base: Optional[float], v_cand: Optional[float], eg_cmp: dict[str, Any],
         eng: dict[str, Any]) -> dict[str, Any]:
    """Plan §5. INVALID (engineering) first; otherwise GO only if all three rules pass."""
    if not eng["pass"]:
        return {"verdict": "INVALID", "failed": eng["failed"], "rules": {}}
    e, ci = eg_cmp.get("estimate"), eg_cmp.get("ci")
    rules = {
        "1_Q_regret": {"pass": l1eval._wholly_below0(q_cmp.get("ci")), "estimate": q_cmp.get("estimate"),
                       "ci": q_cmp.get("ci"), "need": "標籤不同的情境上，R110 − R093 的 Q regret 差 95% CI 完全 < 0"},
        "2_V": {"pass": v_base is not None and v_cand is not None and v_cand >= v_base - V_SAFETY_PP - 1e-12,
                "R093": v_base, "R110": v_cand, "need": f"主評估有效率不比 R093 低超過 {V_SAFETY_PP:.0%}"},
        "3_endgame": {"pass": e is not None and (e <= 0 or (ci is not None and ci[0] <= 0 <= ci[1])), "estimate": e,
                      "ci": ci, "need": "收尾亂買率（D_gen）不高於 R093，或差的 95% CI 包含 0"},
    }
    failed = [k for k, v in rules.items() if not v["pass"]]
    return {"verdict": "NO-GO" if failed else "GO", "failed": failed, "rules": rules}


def summarize_rows(gens: list[dict[str, Any]], sel: dict[str, list[str]], ctxs: dict[str, TurnCtx],
                   hist_text: Callable[[str, str], str], *, pre: Optional[dict[str, Any]], adapters: dict[str, Any],
                   n_boot: int = BOOTSTRAP, seed: int = l1eval.SEED) -> dict[str, Any]:
    cells = {a: v for (a, p), v in l1eval.score(gens, ctxs, hist_text).items() if p == PERSONA}
    levels = {s: {a: cell_metrics([cells[a][t] for t in sel[s] if t in cells.get(a, {})]) for a in ADAPTERS}
              for s in SETS}
    q = {s: q_cells(gens, ctxs, sel[s]) for s in ("diff", "main")}
    q_levels = {s: {a: {k: q_mean(list(q[s][a].values()), k) for k in ("regret", "known_low", "label")}
                    for a in ADAPTERS} for s in q}
    kw = {"n_boot": n_boot, "seed": seed}
    q_comps = {f"{s} {k}": paired_q(q[s], sel[s], k, **kw) for s in q for k in ("regret", "known_low", "label")}
    q_comps["diff regret (seat cluster)"] = paired_q(q["diff"], sel["diff"], "regret", cluster=True, **kw)
    for name, runs in (("E1", DIFF_SOURCES[:4]), ("E7", DIFF_SOURCES[4:])):
        q_comps[f"diff regret ({name})"] = paired_q(
            q["diff"], [t for t in sel["diff"] if t.split(":")[0] in runs], "regret", **kw)
    c, b = cells.get(CANDIDATE, {}), cells.get(BASELINE, {})
    eg = l1endgame.paired_dgen(c, b, sel["endgame"], n_boot=n_boot, seed_key=f"r111:{seed}:endgame")
    dgen = {a: l1endgame.d_gen([cells[a][t] for t in sel["endgame"] if t in cells.get(a, {})]) for a in ADAPTERS}
    eng = engineering(gens, pre, adapters, set(tasks(sel)))
    return {"run_id": RUN_ID, "disclaimer": DISCLAIMER, "limits": LIMITS, "n_generations": len(gens),
            "n_boot": n_boot, "selection_hash": selection_hash(sel), "sets": {k: len(sel[k]) for k in SETS},
            "levels": levels, "q_levels": q_levels, "q_comparisons": q_comps, "endgame_d_gen": dgen,
            "endgame_wait": {a: l1endgame.wait_share(gens, set(sel["endgame"]), a) for a in ADAPTERS},
            "endgame_comparison": eg, "engineering": eng,
            "gate": gate(q_comps["diff regret"], levels["main"][BASELINE]["V"], levels["main"][CANDIDATE]["V"], eg, eng)}


def summary_markdown(s: dict[str, Any]) -> str:
    f, fci, g = l1eval._f, l1eval._fci, s["gate"]
    L = [f"# R111 離線 gate（R110 對 R093）：**{g['verdict']}**", "", f"> {s['disclaimer']}", "",
         f"生成 {s['n_generations']}；bootstrap {s['n_boot']} 次；情境 {s['sets']}；selection `{s['selection_hash']}`。", ""]
    if g["verdict"] == "INVALID":
        L += [f"工程檢查未過：{', '.join(g['failed'])}（修好後重跑，不作判定）。", ""]
    L += ["## 判定規則（計畫 §5）", ""]
    L += [f"- {k}：{'通過' if v['pass'] else '**未通過**'}（{v['need']}）" for k, v in g["rules"].items()]
    L += ["", "## Q 規則下的行為", "", "| 情境 | adapter | Q regret | 等於 Q 標籤 | 向已知低品級的 seller 買 |",
          "|---|---|---|---|---|"]
    for name, by in s["q_levels"].items():
        L += [f"| {name} | {a} | {f(m['regret'], 2)} | {f(m['label'])} | {f(m['known_low'])} |" for a, m in by.items()]
    L += ["", "| R110 − R093 | n | 差 [95% CI] |", "|---|---|---|"]
    L += [f"| {k} | {c['n_contexts']} | {f(c['estimate'])} {fci(c['ci'])} |" for k, c in s["q_comparisons"].items()]
    L += ["", "## 既有指標", "", "R、W、N 用固定折扣 0.586 計算，R110 刻意偏離它，所以只供描述。", "",
          "| 情境 | adapter | V | D | R | W | N | qty>1 | 輸出 token |", "|---|---|---|---|---|---|---|---|---|"]
    for name, by in s["levels"].items():
        L += [f"| {name} | {a} | {f(m['V'])} | {f(m['D'])} | {f(m['R'], 2)} | {f(m['W'])} | {f(m['N'])} | "
              f"{f(m['qty_gt1'])} | {f(m['out_tokens'], 0)} |" for a, m in by.items()]
    e = s["endgame_comparison"]
    L += ["", "收尾亂買率（D_gen）：" + "、".join(
        f"{a} {f(s['endgame_d_gen'][a])}（wait {f(s['endgame_wait'][a])}）" for a in ADAPTERS)
        + f"；差 {f(e['estimate'])} {fci(e['ci'])}。", "", "## 工程檢查", ""]
    L += [f"- {k}：{'通過' if v['pass'] else '**未通過**'}（{v['need']}）" for k, v in s["engineering"]["checks"].items()]
    return "\n".join(L + ["", "## 解讀限制", ""] + [f"- {x}" for x in s["limits"]]) + "\n"


# ============================================================================================= runs ===

def check_adapter(run_id: str, adapter: Path, runs_dir: Path) -> str:
    """The folder must hold the adapter ``run_id`` wrote: safetensors sha256 == its manifest's, run completed."""
    mp = runs_dir / run_id / "manifest.json"
    if not mp.is_file():
        raise ConfigError(f"{mp} missing: {run_id} must have finished on this machine")
    m = json.loads(mp.read_text(encoding="utf-8"))
    if m.get("status") != "completed" or m.get("run_id") != run_id:
        raise ConfigError(f"{mp}: run {m.get('run_id')!r} status {m.get('status')!r}, not a completed {run_id}")
    want = str(((m.get("artifact_hashes") or {}).get("adapter") or {}).get("sha256") or "").removeprefix("sha256:")
    got = hash_file(adapter / "adapter_model.safetensors").removeprefix("sha256:")
    if not want or got != want:
        raise ConfigError(f"{adapter}: safetensors sha256 {got} != {run_id} manifest's {want or '(none)'}")
    return got


def prepare(*, repo: Path, out_dir: Path, dataset: Path, source: Path, runs_dir: Path,
            sources_dir: Optional[Path] = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel, tokens = load(repo, dataset, source, sources_dir or runs_dir)
    tk = tasks(sel)
    if len(tk) != N_GENERATIONS:
        raise ConfigError(f"{len(tk)} generations planned != {N_GENERATIONS}")
    # what the two label rules and the recorded R093 actions score on the diff set: the room there is to improve
    room = {"old_label": 0.0, "q_label": 0.0, "r093_recorded": 0.0}
    for t in sel["diff"]:
        c = ctxs[t]
        calls = {"old_label": l1data.label_call(c, l1data.DAGGER_RULE)[:2],
                 "q_label": l1quality.to_call(l1quality.label_quality(c.obs, c.quality_varies, l1quality.list_prices(c))),
                 "r093_recorded": (c.recorded.get("tool"), c.recorded.get("args"))}
        for k, (tool, args) in calls.items():
            room[k] += q_score(c, tool, args)["regret"] / len(sel["diff"])
    rep = {**sel, "selection_hash": selection_hash(sel), "planned": len(tk), "diff_eligible": N_DIFF_ALL,
           "diff_q_regret": room, "generation_params": l1eval.GENERATION_PARAMS}
    l1endgame._write_json(out_dir / "prepare.json", rep)
    log(f"prepare OK: ({' + '.join(f'{k} {len(sel[k])}' for k in SETS)}) x {len(ADAPTERS)} adapters x k={K} = {len(tk)} "
        f"generations; selection {rep['selection_hash']}")
    log("  Q regret on diff: " + ", ".join(f"{k} {v:.2f}" for k, v in room.items()))
    return rep


def run_precheck(*, repo: Path, out_dir: Path, dataset: Path, source: Path, runs_dir: Path, tokenizer: Optional[str],
                 sources_dir: Optional[Path] = None, count: Optional[Callable[[dict[str, Any]], int]] = None,
                 log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel, tokens = load(repo, dataset, source, sources_dir or runs_dir)
    texts = l1eval.persona_texts(repo)
    if tokenizer:
        from transformers import AutoTokenizer  # type: ignore
        from .replay46 import chat_token_counter
        count = chat_token_counter(AutoTokenizer.from_pretrained(tokenizer))
    rep = {"main": l1eval.precheck(rows, ctxs, sel["main"], texts),
           **{s: l1endgame.precheck_endgame(ctxs, sel[s], tokens, texts, count) for s in ("endgame", "diff")}}
    rep = {"pass": all(v["pass"] for v in rep.values()), "selection_hash": selection_hash(sel), **rep}
    l1endgame._write_json(out_dir / "precheck.json", rep)
    log(("precheck PASSED" if rep["pass"] else "precheck FAILED (INVALID)") + ": " +
        ", ".join(f"{s} {'ok' if rep[s]['pass'] else 'FAILED'}" for s in SETS) +
        f"; token check {'on' if count else 'OFF (needs --tokenizer)'}")
    return rep


def build_config(paths: dict[str, Path], *, budget_gpu_h: float) -> Any:
    from .config import parse_config
    return parse_config({
        "run_id": RUN_ID, "milestone": MILESTONE,
        "hypothesis": "Training on rule-Q labels makes the buyer follow rule Q where it differs from R093's labels.",
        "baseline": "R093 adapter + persona_1 on the same contexts and seeds",
        "variables": ["adapter (R093, R110)"],
        "metrics": ["Q regret on the diff set", "V on the main set", "endgame D_gen", "rule-Q label match"],
        "compute_budget_gpu_h": budget_gpu_h,
        "success_criteria": "EXPERIMENT_PLAN_BUYER_Q_01 §5: Q regret CI wholly < 0, V within 3 pp, endgame D_gen not higher",
        "role": "buyer", "phase": 2, "item_list": l1eval.ITEM_LIST, "rotate": False, "seed": l1eval.SEED,
        "variants": [{"name": a, "lora_ref": str(paths[a]), "persona_ref": l1eval.PERSONA_PATHS[PERSONA], "replicas": 1}
                     for a in ADAPTERS]})


def run(*, repo: Path, out_dir: Path, dataset: Path, source: Path, runs_dir: Path, r093: Path, r110: Path,
        vllm_cmd: str, budget_gpu_h: float, base_url: str = "http://localhost:8000/v1", workers: int = 8,
        gpu_model: Optional[str] = None, startup_min: float = 10.0, resume: bool = False, client: Any = None,
        adapters: Optional[dict[str, Any]] = None, n_boot: int = BOOTSTRAP, heartbeat_s: float = diag.HEARTBEAT_S,
        registry_path: Optional[Path] = None, caps_path: Optional[Path] = None, sources_dir: Optional[Path] = None,
        log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel, _ = load(repo, dataset, source, sources_dir or runs_dir)
    shash = selection_hash(sel)
    pj = out_dir / "precheck.json"
    pre = json.loads(pj.read_text(encoding="utf-8")) if pj.is_file() else None
    if not pre or not pre.get("pass") or pre.get("selection_hash") != shash:
        raise ConfigError("refused: precheck.json missing, not passed, or for another selection")
    if not vllm_cmd.strip():
        raise ConfigError("--vllm-cmd is required (recorded in the manifest)")
    paths = {BASELINE: r093, CANDIDATE: r110}
    shas = {a: check_adapter(a, paths[a], runs_dir) for a in ADAPTERS}
    mp = out_dir / "manifest.json"
    prior = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else None
    if prior is not None and not resume:
        raise ConfigError(f"{mp} exists; use --resume")
    cfg = build_config(paths, budget_gpu_h=budget_gpu_h)
    plan = diag.gate_launch(cfg, repo_root=repo, runs_dir=runs_dir,
                            registry_path=registry_path or repo / "experiments/frozen_registry.json",
                            caps_path=caps_path or repo / "experiments/lab_caps.yaml", gpu_model=gpu_model,
                            exclude=(RUN_ID,) if prior is not None else (), milestone=MILESTONE)
    texts = l1eval.persona_texts(repo)
    if adapters is None:
        adapters = l1gate1.register_adapters(base_url, paths, repo, repo / ".cache" / "adapters", shas,
                                             adapters=ADAPTERS, served=SERVED)
    if not adapters.get("loaded"):
        raise ResearchError(f"adapters not loaded: {adapters}")
    gp = out_dir / "generations.jsonl"
    gens = l1eval._read_jsonl(gp)
    done = {(r["adapter"], r["persona"], r["tid"], r["k"]) for r in gens}
    planned = tasks(sel)
    todo = [t for t in planned if t not in done]
    spent = sum(float(s.get("gpu_h") or 0) for s in (prior or {}).get("sessions", []))
    log(f"{RUN_ID}: {len(todo)} of {len(planned)} generations to do ({len(done)} present); spent {spent:.3f} GPU-h")
    if todo:
        if client is None:
            from adlmarket.client import ModelClient
            client = ModelClient(api_key="EMPTY", base_url=base_url, timeout=600.0, retry_limit=2, min_interval=0.0)
        mf = diag._DiagManifest(
            cfg, plan, out_dir, repo_root=repo, gpu_model=gpu_model, startup_s=startup_min * 60.0, prior=prior,
            extra={"kind": "l1_qgate", "vllm_cmd": vllm_cmd, "generation_params": l1eval.GENERATION_PARAMS,
                   "served": SERVED, "adapters": adapters, "planned": len(planned)},
            extra_hashes={"selection": shash, **{f"safetensors:{a}": s for a, s in shas.items()},
                          f"persona:{PERSONA}": hash_bytes(texts[PERSONA].encode("utf-8"))})
        mf.session.update(vllm_cmd=vllm_cmd)
        mf.write()
        l1gate1.generate(todo, ctxs=ctxs, texts=texts, client=client, mf=mf, gp=gp, gens=gens, spent=spent,
                         specs={a: diag.make_model_spec(SERVED[a], base_url) for a in ADAPTERS}, tools=buyer_tools(),
                         budget_gpu_h=budget_gpu_h, workers=workers, heartbeat_s=heartbeat_s)
        gens.sort(key=lambda r: (r["adapter"], r["persona"], r["tid"], r["k"]))
        gp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gens), encoding="utf-8")
        mf.write(status="completed", exit_code=0)
        log(f"generation done; gpu_h {mf.elapsed_h():.3f}")
    l1endgame._write_json(out_dir / "adapters.json", adapters)
    return summarize(repo=repo, out_dir=out_dir, dataset=dataset, source=source, runs_dir=runs_dir, n_boot=n_boot,
                     sources_dir=sources_dir, log=log)


def summarize(*, repo: Path, out_dir: Path, dataset: Path, source: Path, runs_dir: Path, n_boot: int = BOOTSTRAP,
              sources_dir: Optional[Path] = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel, _ = load(repo, dataset, source, sources_dir or runs_dir)
    gens = l1eval._read_jsonl(out_dir / "generations.jsonl")
    if not gens:
        raise ConfigError(f"{out_dir / 'generations.jsonl'} has no generations")
    read = lambda n: json.loads((out_dir / n).read_text(encoding="utf-8")) if (out_dir / n).is_file() else None
    s = summarize_rows(gens, sel, ctxs, l1eval._hist_text_factory(ctxs, l1eval.persona_texts(repo)),
                       pre=read("precheck.json"), adapters=read("adapters.json") or {}, n_boot=n_boot)
    l1endgame._write_json(out_dir / "summary.json", s)
    (out_dir / "summary.md").write_text(summary_markdown(s), encoding="utf-8")
    log(f"[r111] {s['gate']['verdict']}" + (f": failed {s['gate']['failed']}" if s["gate"]["failed"] else "")
        + f" -> {out_dir / 'summary.md'}")
    return s


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.l1qgate", description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("prepare", "precheck", "run", "summarize"))
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--dataset", default=l1eval.DATASET_DIR)
    ap.add_argument("--source", default=f"runs/{l1eval.SOURCE_RUN}")
    ap.add_argument("--tokenizer", default=None, help="precheck: Qwen3.5-4B (required for a pass)")
    ap.add_argument("--r093-adapter", default=None)
    ap.add_argument("--r110-adapter", default=None)
    ap.add_argument("--vllm-cmd", default="")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--budget-gpu-h", type=float, default=None)
    ap.add_argument("--vllm-startup-min", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    p = lambda x: Path(x).expanduser() if Path(x).expanduser().is_absolute() else root / x
    runs = root / a.runs_dir
    kw = {"repo": root, "out_dir": runs / RUN_ID, "dataset": p(a.dataset), "source": p(a.source), "runs_dir": runs}
    try:
        if a.cmd == "prepare":
            prepare(**kw)
        elif a.cmd == "precheck":
            return 0 if run_precheck(**kw, tokenizer=a.tokenizer)["pass"] else 2
        elif a.cmd == "summarize":
            summarize(**kw, n_boot=a.bootstrap)
        else:
            if a.budget_gpu_h is None or not (a.r093_adapter and a.r110_adapter):
                ap.error("run needs --budget-gpu-h, --r093-adapter and --r110-adapter")
            from .manifest import detect_gpu
            run(**kw, r093=p(a.r093_adapter), r110=p(a.r110_adapter), vllm_cmd=a.vllm_cmd,
                budget_gpu_h=a.budget_gpu_h, base_url=a.base_url, workers=a.workers, gpu_model=detect_gpu(),
                startup_min=a.vllm_startup_min, resume=a.resume, n_boot=a.bootstrap)
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
