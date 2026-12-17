"""R094 (L1): G-1 offline gate of the R093 DAgger adapter, with an endgame set (plan EXPERIMENT_PLAN_LORA_L1 §7.8).

    python -m adlresearch.l1endgame prepare                         # CPU: main selection + endgame set + task plan
    python -m adlresearch.l1endgame precheck --tokenizer Qwen/Qwen3.5-4B   # prompt rebuild checks (lab)
    python -m adlresearch.l1endgame run --r083-adapter <dir> --r088-adapter <dir> --r093-adapter <dir> \\
        --budget-gpu-h 3.0 --vllm-cmd "..."
    python -m adlresearch.l1endgame summarize                       # CPU, re-runnable

Registered design (plan §7.8, before any R091-R094 result):
- main set: R084's 120 val contexts (``l1eval.select``), persona B0, k = 3, R084 seeds, adapters B0 / R088 / R093
  -> 1,080 generations (as R089, the champion slot now R088);
- endgame set: every later-turn context (turn_index > 1) of the E4-E6 market runs R085a/b, R087a-d, R088a-f whose
  training-label oracle has no positive candidate (label = wait), recorded and verifiable (as l1data's Q1 rules),
  persona B0, k = 3, adapters R083 / R088 / R093. Evaluation only: never training data;
- G-1: R093 - B0 passes G-E rules 1-5 (plan §7.4, unchanged); R093's V point estimate is not more than 3 pp below
  R088's; on the endgame set the R093 - R088 difference of D_gen has a 95% CI wholly below 0 (rule 1's form).
  D_gen = D-error purchases / generations (D's numerator over every generation: D itself is per purchase and is
  undefined for an adapter that always waits, the behaviour the fix aims at; plan §7.8 amendment, user-approved
  2026-12-17).
  INVALID: infra > 1%, prompt rebuild, adapters not effective / not loaded, or R088's endgame D_gen CI is not
  wholly above 0 (the offline set does not reproduce the market failure, so it cannot measure a fix).
GO does not mean R093 works; NO-GO does not mean it does not (AGENTS.md #13). R045b is never read.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from . import diag, l1audit, l1data, l1eval, l1gate1
from .diag import BOOTSTRAP, TurnCtx, buyer_tools
from .errors import ConfigError, ResearchError
from .hashing import hash_bytes, hash_file
from .replay46 import cell_metrics, check_source

RUN_ID = "R094"
MILESTONE = "L1"
CANDIDATE_RUN = "R093"
PARENT_RUN = "R088"
MAIN_ADAPTERS = ("B0", "R088", "R093")
ENDGAME_ADAPTERS = ("R083", "R088", "R093")
ALL_ADAPTERS = ("B0", "R083", "R088", "R093")
BASELINE, PARENT, CANDIDATE = "B0", "R088", "R093"
PERSONA = l1eval.MAIN_PERSONA                       # "B0" = persona_1
K = l1eval.K_MAIN                                   # 3
N_MAIN = l1eval.N_MAIN                              # 120
# E4-E6 market evaluation runs (never training data); the endgame contexts come from these, evaluation only
ENDGAME_SOURCES = ("R085a", "R085b", "R087a", "R087b", "R087c", "R087d",
                   "R088a", "R088b", "R088c", "R088d", "R088e", "R088f")
N_ENDGAME = 108                                     # plan §7.8: counted 2026-12-17 from the 12 runs (rule below)
N_GENERATIONS = (len(MAIN_ADAPTERS) * N_MAIN + len(ENDGAME_ADAPTERS) * N_ENDGAME) * K    # 1,080 + 972 = 2,052
V_SAFETY_PP = l1eval.SAFETY_PP                      # 0.03
INFRA_MAX = l1eval.INFRA_MAX
SERVED = {"B0": "r094_b0", "R083": "r094_r083", "R088": "r094_r088", "R093": "r094_r093"}
DISCLAIMER = ("G-1 只決定是否投入小型市場（R093a／b）：GO 不代表 R093 有效，NO-GO 不代表 R093 無效"
              "（AGENTS.md #13、計畫 §7.8）")
LIMITS = l1eval.LIMITS + [
    "收尾集來自 E4–E6 的市場紀錄（R085、R087、R088），只做評估；這些 economy 因此是開發用評估集，最終公正評估只靠 R086。",
    "收尾集的歷史是錄下來的（多半是別的 agent 的軌跡），看不到模型自己走到收尾的連鎖行為；小型市場（R093a／b）才量得到。",
    "收尾集 108 個 context 中約四成來自 R088 的 3 個市場 run（R088b、d、e、f 最多），與 R088 的失敗高度相關。",
]


# ====================================================================================== endgame set ===

def endgame_contexts(runs_dir: Path) -> tuple[dict[str, TurnCtx], dict[str, int]]:
    """tid ``{run}:{market}/{agent}/{tick}`` -> context of every endgame context of ENDGAME_SOURCES, and its
    recorded input tokens. Endgame: turn_index > 1 and the training-label oracle has no positive candidate.
    Excluded like l1data's Q1: shown history with truncated raw_arguments, no recorded token count, or a turn
    that did not reach the model."""
    ctxs: dict[str, TurnCtx] = {}
    tokens: dict[str, int] = {}
    for run in ENDGAME_SOURCES:
        path = runs_dir / run
        check_source(run, path)
        l1audit.guard_source(path)
        R = l1audit.load_run(path)
        tainted = l1data.truncated_in_window(R["seq"])
        for c in R["ctxs"]:
            if c.turn_index <= 1 or c.recorded.get("outcome") != "accepted":
                continue
            if l1audit.label_oracle(c.obs, c.quality_varies)["best"] is not None:
                continue
            if (f"{c.market}/{c.agent}", c.tick) in tainted:
                continue
            exp, _ = l1data._expected(R["events"][c.tid].get("llm") or {})
            if exp is None:
                continue
            tid = f"{run}:{c.tid}"
            ctxs[tid] = c
            tokens[tid] = exp
    return ctxs, tokens


def endgame_hash(tids: list[str]) -> str:
    return hash_bytes("\n".join(sorted(tids)).encode("utf-8"))


def tasks(main: list[str], endgame: list[str]) -> list[tuple[str, str, str, int]]:
    return ([(a, PERSONA, t, k) for a in MAIN_ADAPTERS for t in sorted(main) for k in range(K)] +
            [(a, PERSONA, t, k) for a in ENDGAME_ADAPTERS for t in sorted(endgame) for k in range(K)])


def load(repo: Path, dataset: Path, source: Path, runs_dir: Path
         ) -> tuple[list[dict[str, Any]], dict[str, TurnCtx], dict[str, Any], dict[str, int]]:
    rows, ctxs, sel = l1gate1.load(repo, dataset, source)
    eg, tokens = endgame_contexts(runs_dir)
    if len(eg) != N_ENDGAME:
        raise ConfigError(f"endgame set has {len(eg)} contexts, registered {N_ENDGAME} (plan §7.8)")
    sel = {**sel, "endgame": sorted(eg), "endgame_hash": endgame_hash(list(eg))}
    return rows, {**ctxs, **eg}, sel, tokens


# ========================================================================================= precheck ===

def precheck_endgame(ctxs: dict[str, TurnCtx], tids: list[str], tokens: dict[str, int], texts: dict[str, str],
                     count: Optional[Callable[[dict[str, Any]], int]]) -> dict[str, Any]:
    """INVALID unless, for every endgame context: (a) the rebuilt original request has the recorded number of
    messages; (b) with the tokenizer, its token count equals the recorded input tokens (l1data Q1); (c) the
    deployment request (persona B0, thinking off) differs from it only in the system message."""
    from .replay46 import sent_request
    spec_off, spec_on = l1data.specs()
    tools = buyer_tools()
    bad_n, bad_tok, bad_dep = [], [], []
    for t in tids:
        ctx = ctxs[t]
        orig = l1data.original_request(ctx, spec_off, spec_on, tools)
        want = ctx.recorded.get("prompt_messages")
        if want is not None and len(orig["messages"]) != want:
            bad_n.append(f"{t}: {len(orig['messages'])} != {want}")
        if count is not None and count(orig) != tokens[t]:
            bad_tok.append(f"{t}: rebuilt {count(orig)} != recorded {tokens[t]}")
        dep = l1data._dict_args(sent_request(ctx, texts[PERSONA], spec_off, tools)["messages"])
        om = l1data._dict_args(orig["messages"])
        if dep[1:] != om[1:] or dep[0]["role"] != "system":
            bad_dep.append(t)
    ok = not bad_n and not bad_tok and not bad_dep and count is not None
    return {"pass": ok, "n_contexts": len(tids), "token_check": count is not None,
            "message_count_mismatch": bad_n[:50], "token_mismatch": bad_tok[:50],
            "deployment_differs_beyond_system": bad_dep[:50]}


# ========================================================================================== metrics ===

def d_gen(cells: list[Any]) -> Optional[float]:
    """D-error purchases (a product missing from utility_of_next_unit, or qty > 1; diag §11.3) per generation,
    pooled over the cells like cell_metrics. 0 for an adapter that always waits."""
    n = sum(c.acc.n for c in cells)
    return sum(c.acc.d_err for c in cells) / n if n else None


def level_dgen(cells: dict[str, Any], tids: list[str], *, n_boot: int, seed_key: str) -> dict[str, Any]:
    """Point estimate and 95% percentile CI of one adapter's D_gen, contexts resampled."""
    tids = sorted(t for t in tids if t in cells)
    rng = random.Random(f"r094-boot:{seed_key}")
    xs = [v for v in (d_gen([cells[tids[rng.randrange(len(tids))]] for _ in tids])
                      for _ in range(n_boot if tids else 0)) if v is not None]
    return {"n_contexts": len(tids), "estimate": d_gen([cells[t] for t in tids]), "ci": l1eval._ci(xs) if xs else None}


def paired_dgen(a: dict[str, Any], b: dict[str, Any], tids: list[str], *, n_boot: int, seed_key: str,
                cluster_of: Optional[Callable[[str], str]] = None) -> dict[str, Any]:
    """a - b of D_gen over the contexts both have; the same resample (contexts or clusters) for both sides."""
    tids = sorted(t for t in tids if t in a and t in b)

    def diff(idx: list[str]) -> Optional[float]:
        x, y = d_gen([a[t] for t in idx]), d_gen([b[t] for t in idx])
        return None if x is None or y is None else x - y

    groups: dict[str, list[str]] = {}
    for t in tids:
        groups.setdefault(cluster_of(t) if cluster_of else t, []).append(t)
    keys = sorted(groups)
    rng = random.Random(f"r094-boot:{seed_key}")
    xs = []
    for _ in range(n_boot if keys else 0):
        v = diff([t for _ in keys for t in groups[keys[rng.randrange(len(keys))]]])
        if v is not None:
            xs.append(v)
    return {"n_contexts": len(tids), "n_clusters": len(keys), "estimate": diff(tids),
            "ci": l1eval._ci(xs) if xs else None}


def wait_share(gens: list[dict[str, Any]], tids: set[str], adapter: str) -> Optional[float]:
    xs = [r.get("tool") == "wait" for r in gens if r["adapter"] == adapter and r["tid"] in tids and not r.get("infra")]
    return sum(xs) / len(xs) if xs else None


def engineering(gens: list[dict[str, Any]], pre: Optional[dict[str, Any]], adapters: dict[str, Any],
                planned: set) -> dict[str, Any]:
    n = len(gens)
    infra = sum(bool(r.get("infra")) for r in gens)
    rate = infra / n if n else 1.0
    out: dict[tuple, dict[str, Any]] = {}
    for r in gens:
        if not r.get("infra"):
            out.setdefault((r["tid"], r["k"]), {})[r["adapter"]] = (
                r.get("tool"), json.dumps(r.get("args"), sort_keys=True), r.get("text"))

    def eff(a: str, b: str) -> dict[str, Any]:
        both = [v for v in out.values() if a in v and b in v]
        same = sum(1 for v in both if v[a] == v[b])
        return {"pairs": len(both), "identical": same, "pass": bool(both) and same < len(both)}

    have = {(r["adapter"], r["persona"], r["tid"], r["k"]) for r in gens}
    checks = {
        "complete": {"pass": have == planned, "missing": len(planned - have), "extra": len(have - planned),
                     "need": f"生成 = 計畫的 {N_GENERATIONS} 筆"},
        "infra": {"failures": infra, "of": n, "rate": rate, "pass": rate <= INFRA_MAX,
                  "need": f"基礎設施失敗 ≤ {INFRA_MAX:.0%}"},
        "prompt_rebuild": {"pass": bool(pre and pre.get("main", {}).get("pass") and pre.get("endgame", {}).get("pass")),
                           "need": "precheck 通過（主評估重建 = R081 val；收尾集訊息數與 token 數 = 紀錄）"},
        "adapter_effective": {"R093_vs_B0": eff("R093", "B0"), "R093_vs_R088": eff("R093", "R088"),
                              "pass": eff("R093", "B0")["pass"] and eff("R093", "R088")["pass"],
                              "need": "R093 與 B0、R093 與 R088 的配對生成都不全部相同"},
        "adapters_loaded": {"pass": bool(adapters.get("loaded")), "detail": adapters,
                            "need": "四個 LoRA 都由 vLLM 載入，R083／R088／R093 的 safetensors hash 正確"},
    }
    failed = [k for k, v in checks.items() if not v["pass"]]
    return {"pass": not failed, "failed": failed, "checks": checks}


def gate(cand_cmp: dict[str, Any], levels: dict[str, dict[str, Any]], eg_cmp: dict[str, Any],
         r088_eg_d: dict[str, Any], eng: dict[str, Any]) -> dict[str, Any]:
    """plan §7.8: INVALID first (engineering, or R088's endgame D_gen CI not wholly above 0); then G-E rules 1-5
    on R093 - B0 (l1eval.gate_e, unchanged), R093's V within V_SAFETY_PP of R088's, and the R093 - R088 endgame
    D_gen difference (``eg_cmp``: {"estimate", "ci"}) wholly below 0."""
    if not eng["pass"]:
        return {"verdict": "INVALID", "failed": eng["failed"], "rules": {}, "review_vs_b0": None}
    if not l1eval._wholly_above0(r088_eg_d.get("ci")):
        return {"verdict": "INVALID", "failed": ["endgame_reproduced"], "rules": {}, "review_vs_b0": None,
                "endgame_reproduced": r088_eg_d}
    ge = l1eval.gate_e(cand_cmp, levels.get(CANDIDATE, {}), {}, eng)
    rules = {k: v for k, v in ge["rules"].items() if k[0] in "12345"}
    vc, vp = levels.get(CANDIDATE, {}).get("V"), levels.get(PARENT, {}).get("V")
    rules["V_vs_R088"] = {"pass": vc is not None and vp is not None and vc >= vp - V_SAFETY_PP - 1e-12,
                          "R093_V": vc, "R088_V": vp, "need": f"R093 的 V 不比 R088 低超過 {V_SAFETY_PP:.0%}（點估計）"}
    ci = eg_cmp.get("ci")
    rules["endgame_D"] = {"pass": l1eval._wholly_below0(ci), "estimate": eg_cmp.get("estimate"), "ci": ci,
                          "need": "收尾集上 R093 − R088 的 D_gen（每次生成中錯誤購買的比例）差 95% CI 完全 < 0"}
    failed = [k for k, v in rules.items() if not v["pass"]]
    return {"verdict": "NO-GO" if failed else "GO", "failed": failed, "rules": rules, "review_vs_b0": ge["review"]}


def summarize_rows(gens: list[dict[str, Any]], sel: dict[str, Any], ctxs: dict[str, TurnCtx],
                   hist_text: Callable[[str, str], str], *, pre: Optional[dict[str, Any]], adapters: dict[str, Any],
                   n_boot: int = BOOTSTRAP, seed: int = l1eval.SEED) -> dict[str, Any]:
    main, eg = sel["main"], sel["endgame"]
    cells = {a: v for (a, p), v in l1eval.score(gens, ctxs, hist_text).items() if p == PERSONA}
    levels = {a: cell_metrics([cells[a][t] for t in main if t in cells.get(a, {})]) for a in MAIN_ADAPTERS}
    eg_levels = {a: cell_metrics([cells[a][t] for t in eg if t in cells.get(a, {})]) for a in ENDGAME_ADAPTERS}

    def cmp(a: str, b: str, tids: list[str], tag: str, cluster: bool = False) -> dict[str, Any]:
        return l1eval.paired(cells.get(a, {}), cells.get(b, {}), tids, n_boot=n_boot,
                             seed_key=f"r094:{seed}:{tag}:{a}-{b}:{'cluster' if cluster else 'context'}",
                             cluster_of=l1eval.agent_market if cluster else None)

    comps = {"R093-B0": cmp("R093", "B0", main, "main"), "R088-B0": cmp("R088", "B0", main, "main"),
             "R093-R088": cmp("R093", "R088", main, "main"),
             "R093-B0 (agent cluster)": cmp("R093", "B0", main, "main", cluster=True)}
    eg_comps = {"R093-R088": cmp("R093", "R088", eg, "endgame"), "R083-R088": cmp("R083", "R088", eg, "endgame"),
                "R093-R088 (agent cluster)": cmp("R093", "R088", eg, "endgame", cluster=True)}
    r088_d = level_dgen(cells.get("R088", {}), eg, n_boot=n_boot, seed_key=f"{seed}:R088:endgame:D_gen")
    eg_dgen = {a: level_dgen(cells.get(a, {}), eg, n_boot=n_boot, seed_key=f"{seed}:{a}:endgame:D_gen")
               for a in ENDGAME_ADAPTERS}
    eg_dgen_cmp = {"R093-R088": paired_dgen(cells.get("R093", {}), cells.get("R088", {}), eg, n_boot=n_boot,
                                            seed_key=f"{seed}:endgame:D_gen:R093-R088"),
                   "R083-R088": paired_dgen(cells.get("R083", {}), cells.get("R088", {}), eg, n_boot=n_boot,
                                            seed_key=f"{seed}:endgame:D_gen:R083-R088"),
                   "R093-R088 (agent cluster)": paired_dgen(cells.get("R093", {}), cells.get("R088", {}), eg,
                                                            n_boot=n_boot, cluster_of=l1eval.agent_market,
                                                            seed_key=f"{seed}:endgame:D_gen:R093-R088:cluster")}
    egs = set(eg)
    waits = {a: wait_share(gens, egs, a) for a in ENDGAME_ADAPTERS}
    eng = engineering(gens, pre, adapters, set(tasks(main, eg)))
    return {"run_id": RUN_ID, "disclaimer": DISCLAIMER, "limits": LIMITS, "n_generations": len(gens),
            "n_boot": n_boot, "selection_hash": sel["hash"], "endgame_hash": sel["endgame_hash"],
            "n_endgame": len(eg), "levels": levels, "comparisons": comps, "endgame_levels": eg_levels,
            "endgame_comparisons": eg_comps, "endgame_d_gen": eg_dgen, "endgame_d_gen_comparisons": eg_dgen_cmp,
            "endgame_r088_D": r088_d, "endgame_wait_share": waits,
            "engineering": eng, "gate": gate(comps["R093-B0"], levels, eg_dgen_cmp["R093-R088"], r088_d, eng)}


def summary_markdown(s: dict[str, Any]) -> str:
    f, fci = l1eval._f, l1eval._fci
    g = s["gate"]
    L = [f"# R094 R093 的 G-1 離線 gate：**{g['verdict']}**", "", f"> {s['disclaimer']}", "",
         f"生成 {s['n_generations']}；bootstrap {s['n_boot']} 次；主評估 selection `{s['selection_hash']}`；"
         f"收尾集 {s['n_endgame']} 個 context `{s['endgame_hash']}`。", ""]
    if g["verdict"] == "INVALID":
        L += [f"未通過：{', '.join(g['failed'])}（工程問題修好後重跑；收尾集重現不出失敗時回報使用者）。", ""]
    L += ["## 主評估（persona B0，120 個 context）", "",
          "| adapter | V | D | R | W | N | R_excl_dup | qty>1 | 輸出 token |", "|---|---|---|---|---|---|---|---|---|"]
    for a, m in s["levels"].items():
        L.append(f"| {a} | {f(m['V'])} | {f(m['D'])} | {f(m['R'], 2)} | {f(m['W'])} | {f(m['N'])} | "
                 f"{f(m['R_excl_dup'], 2)} | {f(m['qty_gt1'])} | {f(m['out_tokens'], 0)} |")
    L += ["", "| 比較 | n | D | V | W | R | R_excl_dup | N |", "|---|---|---|---|---|---|---|---|"]
    for name, c in s["comparisons"].items():
        e, ci = c["estimate"], c["ci"]
        L.append(f"| {name} | {c['n_contexts']} | " + " | ".join(
            f"{f(e[m], 2 if m.startswith('R') else 3)} {fci(ci[m], 2 if m.startswith('R') else 3)}"
            for m in ("D", "V", "W", "R", "R_excl_dup", "N")) + " |")
    L += ["", f"## 收尾集（{s['n_endgame']} 個 context；沒有正 surplus 選項，正確動作是 wait）", "",
          "| adapter | D_gen（每次生成的錯誤購買比例）[95% CI] | D（每次購買） | wait 比例 | V | R |",
          "|---|---|---|---|---|---|"]
    for a, m in s["endgame_levels"].items():
        dg = s["endgame_d_gen"][a]
        L.append(f"| {a} | {f(dg['estimate'])} {fci(dg['ci'])} | {f(m['D'])} | {f(s['endgame_wait_share'].get(a))} | "
                 f"{f(m['V'])} | {f(m['R'], 2)} |")
    r = s["endgame_r088_D"]
    L += ["", f"R088 的收尾 D_gen：{f(r['estimate'])} {fci(r['ci'])}（CI 完全 > 0 才代表離線重現了市場上的失敗）。", "",
          "| D_gen 比較 | n | 差 [95% CI] |", "|---|---|---|"]
    L += [f"| {k} | {c['n_contexts']} | {f(c['estimate'])} {fci(c['ci'])} |"
          for k, c in s["endgame_d_gen_comparisons"].items()]
    L += ["", "| 其他比較（描述） | n | D | V | R |", "|---|---|---|---|---|"]
    for name, c in s["endgame_comparisons"].items():
        e, ci = c["estimate"], c["ci"]
        L.append(f"| {name} | {c['n_contexts']} | " + " | ".join(
            f"{f(e[m], 2 if m.startswith('R') else 3)} {fci(ci[m], 2 if m.startswith('R') else 3)}"
            for m in ("D", "V", "R")) + " |")
    L += ["", "## G-1 規則（計畫 §7.8）", ""]
    for k, v in g.get("rules", {}).items():
        L.append(f"- {k}：{'通過' if v['pass'] else '**未通過**'}（{v['need']}）")
    rv = g.get("review_vs_b0")
    if rv:
        L.append(f"- （描述）§7.4 對 B0 的 practical safety review：{'觸發' if rv['triggered'] else '未觸發'}"
                 f"（V 下降 {f(rv['V_drop_pp'])}、W 上升 {f(rv['W_rise_pp'])}）")
    L += ["", "## 工程檢查", ""] + [f"- {k}：{'通過' if v['pass'] else '**未通過**'}（{v['need']}）"
                                   for k, v in s["engineering"]["checks"].items()]
    L += ["", "## 解讀限制", ""] + [f"- {x}" for x in s["limits"]]
    return "\n".join(L) + "\n"


# ============================================================================================== runs ===

def check_candidate(adapter: Path, runs_dir: Path) -> str:
    """R093 must be the adapter sft_run wrote: safetensors sha256 == runs/R093/manifest.json, run completed."""
    mp = runs_dir / CANDIDATE_RUN / "manifest.json"
    if not mp.is_file():
        raise ConfigError(f"{mp} missing: R093 must have finished on this machine")
    m = json.loads(mp.read_text(encoding="utf-8"))
    if m.get("status") != "completed" or m.get("run_id") != CANDIDATE_RUN:
        raise ConfigError(f"{mp}: run {m.get('run_id')!r} status {m.get('status')!r}, not a completed R093")
    want = str(((m.get("artifact_hashes") or {}).get("adapter") or {}).get("sha256") or "").removeprefix("sha256:")
    got = hash_file(adapter / "adapter_model.safetensors").removeprefix("sha256:")
    if not want or got != want:
        raise ConfigError(f"{adapter}: safetensors sha256 {got} != R093 manifest's {want or '(none)'}")
    return got


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def prepare(*, repo: Path, out_dir: Path, dataset: Path, source: Path, runs_dir: Path,
            sources_dir: Optional[Path] = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel, tokens = load(repo, dataset, source, sources_dir or runs_dir)
    tk = tasks(sel["main"], sel["endgame"])
    if len(tk) != N_GENERATIONS:
        raise ConfigError(f"{len(tk)} generations planned != {N_GENERATIONS}")
    r084 = l1gate1.r084_selection_hash(runs_dir)
    by_run: dict[str, int] = {}
    for t in sel["endgame"]:
        by_run[t.split(":")[0]] = by_run.get(t.split(":")[0], 0) + 1
    rep = {"main": sel["main"], "selection_hash": sel["hash"], "r084_selection_hash": r084,
           "endgame": sel["endgame"], "endgame_hash": sel["endgame_hash"], "endgame_by_run": by_run,
           "planned": len(tk), "generation_params": l1eval.GENERATION_PARAMS,
           "endgame_input_tokens": sum(tokens.values())}
    _write_json(out_dir / "prepare.json", rep)
    log(f"prepare OK: main {len(sel['main'])} x {len(MAIN_ADAPTERS)} + endgame {len(sel['endgame'])} x "
        f"{len(ENDGAME_ADAPTERS)} adapters, k={K} = {len(tk)} generations; selection {sel['hash']} (R084: "
        f"{'same' if r084 == sel['hash'] else ('n/a' if r084 is None else 'DIFFERENT')}); endgame {sel['endgame_hash']}")
    return rep


def run_precheck(*, repo: Path, out_dir: Path, dataset: Path, source: Path, runs_dir: Path,
                 tokenizer: Optional[str], sources_dir: Optional[Path] = None,
                 count: Optional[Callable[[dict[str, Any]], int]] = None,
                 log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel, tokens = load(repo, dataset, source, sources_dir or runs_dir)
    texts = l1eval.persona_texts(repo)
    main = l1eval.precheck(rows, ctxs, sel["main"], texts)
    if tokenizer:
        from transformers import AutoTokenizer  # type: ignore
        from .replay46 import chat_token_counter
        count = chat_token_counter(AutoTokenizer.from_pretrained(tokenizer))
    eg = precheck_endgame(ctxs, sel["endgame"], tokens, texts, count)
    rep = {"pass": main["pass"] and eg["pass"], "main": main, "endgame": eg,
           "selection_hash": sel["hash"], "endgame_hash": sel["endgame_hash"]}
    _write_json(out_dir / "precheck.json", rep)
    log(("precheck PASSED" if rep["pass"] else "precheck FAILED (INVALID)") +
        f": main {main['rebuilt_equals_r081']}/{main['n_contexts']} rebuilt == R081; endgame "
        f"{eg['n_contexts']} contexts, token check {'on' if eg['token_check'] else 'OFF (needs --tokenizer)'}, "
        f"mismatches {len(eg['message_count_mismatch']) + len(eg['token_mismatch']) + len(eg['deployment_differs_beyond_system'])}")
    return rep


def build_config(paths: dict[str, Path], *, budget_gpu_h: float) -> Any:
    from .config import parse_config
    return parse_config({
        "run_id": RUN_ID, "milestone": MILESTONE,
        "hypothesis": ("H-L1d: adding R088's own E7 contexts (R092) lowers the endgame D of R093 below R088's "
                       "without a G-E regression against B0 (plan §7.8)."),
        "baseline": "B0 = identity LoRA + persona_1; R088 (parent) on the same contexts and seeds; R083 on the endgame set",
        "variables": ["adapter (B0 identity, R083, R088, R093)"],
        "metrics": ["V", "D", "R", "R_excl_dup", "W", "N", "endgame D and wait share", "tokens"],
        "compute_budget_gpu_h": budget_gpu_h,
        "success_criteria": ("G-1 (plan §7.8): G-E rules 1-5 on R093 - B0, V within 3 pp of R088, endgame "
                             "R093 - R088 D CI wholly below 0"),
        "role": "buyer", "phase": 2, "item_list": l1eval.ITEM_LIST, "rotate": False, "seed": l1eval.SEED,
        "variants": [{"name": a, "lora_ref": str(paths[a]), "persona_ref": l1eval.PERSONA_PATHS[PERSONA],
                      "replicas": 1} for a in ALL_ADAPTERS],
    })


def run(*, repo: Path, out_dir: Path, dataset: Path, source: Path, runs_dir: Path, r083: Path, r088: Path,
        r093: Path, vllm_cmd: str, budget_gpu_h: float, base_url: str = "http://localhost:8000/v1", workers: int = 8,
        gpu_model: Optional[str] = None, startup_min: float = 10.0, resume: bool = False, client: Any = None,
        adapters: Optional[dict[str, Any]] = None, n_boot: int = BOOTSTRAP, heartbeat_s: float = diag.HEARTBEAT_S,
        registry_path: Optional[Path] = None, caps_path: Optional[Path] = None, sources_dir: Optional[Path] = None,
        log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel, _ = load(repo, dataset, source, sources_dir or runs_dir)
    pj = out_dir / "precheck.json"
    pre = json.loads(pj.read_text(encoding="utf-8")) if pj.is_file() else None
    if not pre or not pre.get("pass") or pre.get("selection_hash") != sel["hash"] or \
            pre.get("endgame_hash") != sel["endgame_hash"]:
        raise ConfigError("refused: precheck.json missing, not passed, or for another selection / endgame set")
    if not vllm_cmd.strip():
        raise ConfigError("--vllm-cmd is required (recorded in the manifest)")
    shas = {"R083": l1eval.check_l1_adapter(r083), "R088": l1gate1.check_candidate(r088, runs_dir),
            "R093": check_candidate(r093, runs_dir)}
    mp = out_dir / "manifest.json"
    prior = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else None
    if prior is not None and not resume:
        raise ConfigError(f"{mp} exists; use --resume")
    paths = {"B0": repo / l1eval.B0_LORA, "R083": r083, "R088": r088, "R093": r093}
    cfg = build_config(paths, budget_gpu_h=budget_gpu_h)
    plan = diag.gate_launch(cfg, repo_root=repo, runs_dir=runs_dir,
                            registry_path=registry_path or repo / "experiments/frozen_registry.json",
                            caps_path=caps_path or repo / "experiments/lab_caps.yaml", gpu_model=gpu_model,
                            exclude=(RUN_ID,) if prior is not None else (), milestone=MILESTONE)
    texts = l1eval.persona_texts(repo)
    if adapters is None:
        adapters = l1gate1.register_adapters(base_url, paths, repo, repo / ".cache" / "adapters", shas,
                                             adapters=ALL_ADAPTERS, served=SERVED)
    if not adapters.get("loaded"):
        raise ResearchError(f"adapters not loaded: {adapters}")
    gp = out_dir / "generations.jsonl"
    gens = l1eval._read_jsonl(gp)
    done = {(r["adapter"], r["persona"], r["tid"], r["k"]) for r in gens}
    planned = tasks(sel["main"], sel["endgame"])
    todo = [t for t in planned if t not in done]
    spent = sum(float(s.get("gpu_h") or 0) for s in (prior or {}).get("sessions", []))
    log(f"R094: {len(todo)} of {len(planned)} generations to do ({len(done)} present); spent {spent:.3f} GPU-h")
    if todo:
        if client is None:
            from adlmarket.client import ModelClient
            client = ModelClient(api_key="EMPTY", base_url=base_url, timeout=600.0, retry_limit=2, min_interval=0.0)
        specs = {a: diag.make_model_spec(SERVED[a], base_url) for a in ALL_ADAPTERS}
        extra = {"kind": "l1_endgame", "vllm_cmd": vllm_cmd, "generation_params": l1eval.GENERATION_PARAMS,
                 "served": SERVED, "adapters": adapters, "planned": len(planned)}
        extra_hashes = {"selection": sel["hash"], "endgame": sel["endgame_hash"],
                        **{f"safetensors:{a}": s for a, s in shas.items()},
                        f"persona:{PERSONA}": hash_bytes(texts[PERSONA].encode("utf-8"))}
        mf = diag._DiagManifest(cfg, plan, out_dir, repo_root=repo, gpu_model=gpu_model,
                                startup_s=startup_min * 60.0, prior=prior, extra=extra, extra_hashes=extra_hashes)
        mf.session.update(vllm_cmd=vllm_cmd)
        mf.write()
        l1gate1.generate(todo, ctxs=ctxs, texts=texts, specs=specs, tools=buyer_tools(), client=client, mf=mf,
                         gp=gp, gens=gens, spent=spent, budget_gpu_h=budget_gpu_h, workers=workers,
                         heartbeat_s=heartbeat_s)
        gens.sort(key=lambda r: (r["adapter"], r["persona"], r["tid"], r["k"]))
        gp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gens), encoding="utf-8")
        mf.write(status="completed", exit_code=0)
        log(f"generation done; gpu_h {mf.elapsed_h():.3f}")
    _write_json(out_dir / "adapters.json", adapters)
    return summarize(repo=repo, out_dir=out_dir, dataset=dataset, source=source, runs_dir=runs_dir, n_boot=n_boot,
                     sources_dir=sources_dir, log=log)


def summarize(*, repo: Path, out_dir: Path, dataset: Path, source: Path, runs_dir: Path, n_boot: int = BOOTSTRAP,
              sources_dir: Optional[Path] = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel, _ = load(repo, dataset, source, sources_dir or runs_dir)
    gens = l1eval._read_jsonl(out_dir / "generations.jsonl")
    if not gens:
        raise ConfigError(f"{out_dir / 'generations.jsonl'} has no generations")
    pj, aj = out_dir / "precheck.json", out_dir / "adapters.json"
    pre = json.loads(pj.read_text(encoding="utf-8")) if pj.is_file() else None
    adapters = json.loads(aj.read_text(encoding="utf-8")) if aj.is_file() else {}
    s = summarize_rows(gens, sel, ctxs, l1eval._hist_text_factory(ctxs, l1eval.persona_texts(repo)),
                       pre=pre, adapters=adapters, n_boot=n_boot)
    _write_json(out_dir / "summary.json", s)
    (out_dir / "summary.md").write_text(summary_markdown(s), encoding="utf-8")
    log(f"[r094] G-1 {s['gate']['verdict']}" + (f": failed {s['gate']['failed']}" if s["gate"]["failed"] else "")
        + f" -> {out_dir / 'summary.md'}")
    return s


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.l1endgame", description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("prepare", "precheck", "run", "summarize"))
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--dataset", default=l1eval.DATASET_DIR)
    ap.add_argument("--source", default=f"runs/{l1eval.SOURCE_RUN}")
    ap.add_argument("--tokenizer", default=None, help="precheck: Qwen/Qwen3.5-4B (required for a pass)")
    ap.add_argument("--r083-adapter", default=None)
    ap.add_argument("--r088-adapter", default=None)
    ap.add_argument("--r093-adapter", default=None)
    ap.add_argument("--vllm-cmd", default="")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--budget-gpu-h", type=float, default=None)
    ap.add_argument("--vllm-startup-min", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()

    def p(x: str) -> Path:
        return Path(x).expanduser() if Path(x).expanduser().is_absolute() else root / x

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
            if a.budget_gpu_h is None or not (a.r083_adapter and a.r088_adapter and a.r093_adapter):
                ap.error("run needs --budget-gpu-h, --r083-adapter, --r088-adapter and --r093-adapter")
            from .manifest import detect_gpu
            run(**kw, r083=p(a.r083_adapter), r088=p(a.r088_adapter), r093=p(a.r093_adapter),
                vllm_cmd=a.vllm_cmd, budget_gpu_h=a.budget_gpu_h, base_url=a.base_url, workers=a.workers,
                gpu_model=detect_gpu(), startup_min=a.vllm_startup_min, resume=a.resume, n_boot=a.bootstrap)
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
