"""R089 (L1): G-1 offline gate of the R088 relabel adapter (plan EXPERIMENT_PLAN_LORA_L1 §7.7).

    python -m adlresearch.l1gate1 prepare                       # CPU: R084's main selection + task plan
    python -m adlresearch.l1gate1 precheck                      # CPU: rebuilt prompts == the R081 val prompts
    python -m adlresearch.l1gate1 run --r083-adapter <dir> --r088-adapter <dir> --budget-gpu-h 2.0 --vllm-cmd "..."
    python -m adlresearch.l1gate1 summarize                     # CPU, re-runnable

Registered design (plan §7.7, before any R088 result):
- R084's main evaluation set (the same 120 val contexts of R045a e2_m0, ``l1eval.select``), persona B0,
  k = 3, seed ``_gen_seed(0, "B0", tid, k)`` (the R084 main seeds), three LoRAs on one vLLM base:
  B0 (identity), R083 (Champion), R088 (candidate) -> 1,080 generations;
- no persona compatibility (rule 6) and no shortcut probe: R088 changes only labels (Q10);
- G-1: R088 - B0 passes G-E rules 1-5 (plan §7.4, thresholds unchanged) AND R088's V point estimate is not more
  than 3 percentage points below R083's in this run. GO -> G-2 market (R088a-f); NO-GO -> stop, R083 stays
  Champion; INVALID (infra > 1%, prompt rebuild, adapter not effective / not loaded) -> fix and rerun.
- descriptive: R083 - B0, R088 - R083, the agent-cluster bootstrap, §7.4's practical safety review against B0,
  and the contested-context choice shares (``contested_choices``).
GO does not mean R088 works; NO-GO does not mean it does not (AGENTS.md #13). R045b is never read.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

from . import diag, l1data, l1eval
from .diag import BOOTSTRAP, TurnCtx, buyer_tools
from .errors import ConfigError, ResearchError
from .hashing import hash_bytes, hash_file
from .replay46 import cell_metrics

RUN_ID = "R089"
MILESTONE = "L1"
CANDIDATE_RUN = "R088"
ADAPTERS = ("B0", "R083", "R088")
BASELINE, CHAMPION, CANDIDATE = "B0", "R083", "R088"
PERSONA = l1eval.MAIN_PERSONA                       # "B0" = persona_1
K = l1eval.K_MAIN                                   # 3
N_CONTEXTS = l1eval.N_MAIN                          # 120
N_GENERATIONS = len(ADAPTERS) * N_CONTEXTS * K      # 1,080 (plan §7.7)
V_SAFETY_PP = l1eval.SAFETY_PP                      # 0.03 (plan §7.4 practical safety threshold)
INFRA_MAX = l1eval.INFRA_MAX
SERVED = {"B0": "r089_b0", "R083": "r089_r083", "R088": "r089_r088"}
DISCLAIMER = ("G-1 只決定是否投入 G-2 市場（R088a–f）：GO 不代表 R088 有效，NO-GO 不代表 R088 無效"
              "（AGENTS.md #13、計畫 §7.7）")
LIMITS = l1eval.LIMITS + [
    "R088 的標籤刻意放棄部分 net（改選不會被搶的候選），所以離線 R 會比 R083 高；離線重播看不到搶購，"
    "R088 想改善的 no_stock 只能在 G-2 市場量到。",
]


# ====================================================================================== selection ===

def tasks(main: list[str]) -> list[tuple[str, str, str, int]]:
    return [(a, PERSONA, tid, k) for a in ADAPTERS for tid in sorted(main) for k in range(K)]


def load(repo: Path, dataset: Path, source: Path) -> tuple[list[dict[str, Any]], dict[str, TurnCtx], dict[str, Any]]:
    rows, ctxs, sel, _ = l1eval.load_all(repo, dataset, source, l1eval.SEED)
    if len(sel["main"]) != N_CONTEXTS:
        raise ConfigError(f"main selection has {len(sel['main'])} contexts, expected {N_CONTEXTS}")
    return rows, ctxs, sel


def r084_selection_hash(runs_dir: Path) -> Optional[str]:
    p = runs_dir / "R084" / "prepare.json"
    return json.loads(p.read_text(encoding="utf-8"))["selection"]["hash"] if p.is_file() else None


# ======================================================================================= adapters ===

def check_candidate(adapter: Path, runs_dir: Path) -> str:
    """The candidate must be the adapter R088 wrote: its safetensors sha256 equals the one in
    runs/R088/manifest.json (written by sft_run), and that run completed. Nothing is hardcoded."""
    mp = runs_dir / CANDIDATE_RUN / "manifest.json"
    if not mp.is_file():
        raise ConfigError(f"{mp} missing: R088 must have finished on this machine")
    m = json.loads(mp.read_text(encoding="utf-8"))
    if m.get("status") != "completed" or m.get("run_id") != CANDIDATE_RUN:
        raise ConfigError(f"{mp}: run {m.get('run_id')!r} status {m.get('status')!r}, not a completed R088")
    want = str(((m.get("artifact_hashes") or {}).get("adapter") or {}).get("sha256") or "").removeprefix("sha256:")
    got = hash_file(adapter / "adapter_model.safetensors").removeprefix("sha256:")
    if not want or got != want:
        raise ConfigError(f"{adapter}: safetensors sha256 {got} != R088 manifest's {want or '(none)'}")
    return got


def adapter_paths(repo: Path, r083: Path, r088: Path) -> dict[str, Path]:
    return {"B0": repo / l1eval.B0_LORA, "R083": r083, "R088": r088}


def register_adapters(base_url: str, paths: dict[str, Path], repo: Path, cache: Path,
                      shas: dict[str, str], adapters: tuple[str, ...] = ADAPTERS,
                      served: Optional[dict[str, str]] = None) -> dict[str, Any]:
    """Load every adapter under its served name (renamed with the graded ``lora_rename``); R094 passes its own."""
    served = served or SERVED
    import yaml

    from adlmarket.serving import _http, cached_adapter, served_models
    rename = yaml.safe_load((repo / "configs" / "models.yaml").read_text(encoding="utf-8"))["models"]["base"].get(
        "lora_rename") or None
    have = served_models(base_url)
    if have is None:
        raise ResearchError(f"vLLM at {base_url} is not reachable: start it first (runbook §7j)")
    out: dict[str, Any] = {"sha256": shas, "paths": {}}
    root = base_url.removesuffix("/v1")
    for a in adapters:
        path = str(cached_adapter(served[a], paths[a], rename, cache))
        out["paths"][a] = path
        if have.get(served[a]) == path:
            continue
        if served[a] in have:
            _http("POST", f"{root}/v1/unload_lora_adapter", {"lora_name": served[a]}, timeout=60)
        st, txt = _http("POST", f"{root}/v1/load_lora_adapter", {"lora_name": served[a], "lora_path": path},
                        timeout=300)
        if st != 200:
            raise ResearchError(f"loading {served[a]} failed ({st}): {txt[:300]}")
    have = served_models(base_url) or {}
    out["loaded"] = all(have.get(served[a]) == out["paths"][a] for a in adapters)
    return out


# ======================================================================================== metrics ===

def contested_choices(gens: list[dict[str, Any]], ctxs: dict[str, TurnCtx], main: list[str]) -> dict[str, Any]:
    """Descriptive (plan §7.7): on main contexts whose R081 label is contested (best listing shows in_stock <= 1),
    the share of each adapter's generations that buy an uncontested candidate, buy a contested listing, do not
    buy, or match the R088 label exactly."""
    info = {t: l1data.label_avoid_contested(ctxs[t].obs, ctxs[t].quality_varies) for t in main}
    cont = sorted(t for t, lo in info.items() if lo["contested"])
    label = {}
    for t in cont:
        tool, args, _ = l1data.label_call(ctxs[t], "avoid_contested")
        label[t] = (tool, json.dumps(args, sort_keys=True))
    out: dict[str, Any] = {"n_contexts": len(cont), "with_alternative": sum(info[t]["relabeled"] for t in cont),
                           "by_adapter": {}}
    for a in ADAPTERS:
        n = unc = con = none = match = 0
        for r in gens:
            if r["adapter"] != a or r["tid"] not in label or r.get("infra"):
                continue
            n += 1
            tool, args = r.get("tool"), r.get("args") if isinstance(r.get("args"), dict) else {}
            if tool == "accept_offer":
                unc += 1
            elif tool == "buy_listed":
                st = l1data.board_stock(ctxs[r["tid"]].obs, args.get("seller_id"), args.get("product_id"))
                if st <= l1data.CONTESTED_MAX_STOCK:
                    con += 1
                else:
                    unc += 1
            else:
                none += 1
            match += (tool, json.dumps(args, sort_keys=True)) == label[r["tid"]]
        out["by_adapter"][a] = {"n": n, **({k: v / n for k, v in (("uncontested", unc), ("contested", con),
                                                                    ("no_purchase", none), ("r088_label", match))}
                                           if n else {})}
    return out


def engineering(gens: list[dict[str, Any]], precheck_rep: Optional[dict[str, Any]], adapters: dict[str, Any],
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
        "prompt_rebuild": {"pass": bool(precheck_rep and precheck_rep.get("pass")),
                           "need": "precheck 通過（重建 prompt = R081 val prompt）"},
        "adapter_effective": {"R088_vs_B0": eff("R088", "B0"), "R088_vs_R083": eff("R088", "R083"),
                              "pass": eff("R088", "B0")["pass"] and eff("R088", "R083")["pass"],
                              "need": "R088 與 B0、R088 與 R083 的配對生成都不全部相同"},
        "adapters_loaded": {"pass": bool(adapters.get("loaded")), "detail": adapters,
                            "need": "三個 LoRA 都由 vLLM 載入，R083／R088 的 safetensors hash 正確"},
    }
    failed = [k for k, v in checks.items() if not v["pass"]]
    return {"pass": not failed, "failed": failed, "checks": checks}


def gate_1(cand_cmp: dict[str, Any], levels: dict[str, dict[str, Any]], eng: dict[str, Any]) -> dict[str, Any]:
    """plan §7.7: INVALID first; then G-E rules 1-5 (l1eval.gate_e, unchanged) on R088 - B0; then R088's V not
    more than V_SAFETY_PP below R083's (point estimates, this run)."""
    if not eng["pass"]:
        return {"verdict": "INVALID", "failed": eng["failed"], "rules": {}, "review_vs_b0": None}
    ge = l1eval.gate_e(cand_cmp, levels.get(CANDIDATE, {}), {}, eng)
    rules = {k: v for k, v in ge["rules"].items() if k[0] in "12345"}
    v88, v83 = levels.get(CANDIDATE, {}).get("V"), levels.get(CHAMPION, {}).get("V")
    rules["V_vs_R083"] = {"pass": v88 is not None and v83 is not None and v88 >= v83 - V_SAFETY_PP - 1e-12,
                          "R088_V": v88, "R083_V": v83,
                          "need": f"R088 的 V 不比 R083 低超過 {V_SAFETY_PP:.0%}（點估計）"}
    failed = [k for k, v in rules.items() if not v["pass"]]
    return {"verdict": "NO-GO" if failed else "GO", "failed": failed, "rules": rules,
            "review_vs_b0": ge["review"]}


def summarize_rows(gens: list[dict[str, Any]], sel: dict[str, Any], ctxs: dict[str, TurnCtx],
                   hist_text: Callable[[str, str], str], *, precheck_rep: Optional[dict[str, Any]],
                   adapters: dict[str, Any], n_boot: int = BOOTSTRAP, seed: int = l1eval.SEED,
                   r084_hash: Optional[str] = None) -> dict[str, Any]:
    main = sel["main"]
    cells = {a: v for (a, p), v in l1eval.score(gens, ctxs, hist_text).items() if p == PERSONA}
    levels = {a: cell_metrics([cells[a][t] for t in main if t in cells.get(a, {})]) for a in ADAPTERS}

    def cmp(a: str, b: str, cluster: bool = False) -> dict[str, Any]:
        return l1eval.paired(cells.get(a, {}), cells.get(b, {}), main, n_boot=n_boot,
                             seed_key=f"r089:{seed}:{a}-{b}:{'cluster' if cluster else 'context'}",
                             cluster_of=l1eval.agent_market if cluster else None)

    comps = {"R088-B0": cmp("R088", "B0"), "R083-B0": cmp("R083", "B0"), "R088-R083": cmp("R088", "R083"),
             "R088-B0 (agent cluster)": cmp("R088", "B0", cluster=True)}
    eng = engineering(gens, precheck_rep, adapters, set(tasks(main)))
    return {"run_id": RUN_ID, "disclaimer": DISCLAIMER, "limits": LIMITS, "n_generations": len(gens),
            "n_boot": n_boot, "selection_hash": sel["hash"], "r084_selection_hash": r084_hash,
            "same_contexts_as_r084": None if r084_hash is None else r084_hash == sel["hash"],
            "levels": levels, "comparisons": comps, "contested": contested_choices(gens, ctxs, main),
            "engineering": eng, "gate": gate_1(comps["R088-B0"], levels, eng)}


def summary_markdown(s: dict[str, Any]) -> str:
    f, fci = l1eval._f, l1eval._fci
    g = s["gate"]
    L = [f"# R089 R088 的 G-1 離線 gate：**{g['verdict']}**", "", f"> {s['disclaimer']}", "",
         f"生成 {s['n_generations']}；bootstrap {s['n_boot']} 次；selection `{s['selection_hash']}`"
         f"（與 R084 相同：{s['same_contexts_as_r084']}）。", ""]
    if g["verdict"] == "INVALID":
        L += [f"工程檢查未過：{', '.join(g['failed'])}（修好後重跑，不作判定）。", ""]
    L += ["## 各 adapter 指標（persona B0，主評估 120 個 context）", "",
          "| adapter | V | D | R | W | N | R_excl_dup | qty>1 | stale-copy | 輸出 token |", "|---|---|---|---|---|---|---|---|---|---|"]
    for a, m in s["levels"].items():
        L.append(f"| {a} | {f(m['V'])} | {f(m['D'])} | {f(m['R'], 2)} | {f(m['W'])} | {f(m['N'])} | "
                 f"{f(m['R_excl_dup'], 2)} | {f(m['qty_gt1'])} | {f(m['stale_copy'])} | {f(m['out_tokens'], 0)} |")
    L += ["", "## 差（[95% CI]）", "", "| 比較 | n | D | V | W | R | R_excl_dup | N |", "|---|---|---|---|---|---|---|---|"]
    for name, c in s["comparisons"].items():
        e, ci = c["estimate"], c["ci"]
        L.append(f"| {name} | {c['n_contexts']} | " + " | ".join(
            f"{f(e[m], 2 if m.startswith('R') else 3)} {fci(ci[m], 2 if m.startswith('R') else 3)}"
            for m in ("D", "V", "W", "R", "R_excl_dup", "N")) + " |")
    L += ["", "## G-1 規則（計畫 §7.7：G-E 第 1–5 條對 B0，加上 V 對 R083）", ""]
    for k, v in g.get("rules", {}).items():
        L.append(f"- {k}：{'通過' if v['pass'] else '**未通過**'}（{v['need']}）")
    rv = g.get("review_vs_b0")
    if rv:
        L.append(f"- （描述）§7.4 對 B0 的 practical safety review：{'觸發' if rv['triggered'] else '未觸發'}"
                 f"（V 下降 {f(rv['V_drop_pp'])}、W 上升 {f(rv['W_rise_pp'])}）")
    c = s["contested"]
    L += ["", "## contested context 的選擇（描述）", "",
          f"R081 標籤是看板 in_stock ≤ {l1data.CONTESTED_MAX_STOCK} 的 listing 的 context：{c['n_contexts']} 個"
          f"（其中有不會被搶的替代：{c['with_alternative']}）。", "",
          "| adapter | 生成 | 買不會被搶的 | 買 contested | 沒買 | 等於 R088 標籤 |", "|---|---|---|---|---|---|"]
    for a, d in c["by_adapter"].items():
        L.append(f"| {a} | {d['n']} | {f(d.get('uncontested'))} | {f(d.get('contested'))} | "
                 f"{f(d.get('no_purchase'))} | {f(d.get('r088_label'))} |")
    L += ["", "## 工程檢查", ""] + [f"- {k}：{'通過' if v['pass'] else '**未通過**'}（{v['need']}）"
                                   for k, v in s["engineering"]["checks"].items()]
    L += ["", "## 解讀限制", ""] + [f"- {x}" for x in s["limits"]]
    return "\n".join(L) + "\n"


# ============================================================================================ runs ===

def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def prepare(*, repo: Path, out_dir: Path, dataset: Path, source: Path, runs_dir: Path,
            log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel = load(repo, dataset, source)
    tk = tasks(sel["main"])
    if len(tk) != N_GENERATIONS:
        raise ConfigError(f"{len(tk)} generations planned != {N_GENERATIONS}")
    r084 = r084_selection_hash(runs_dir)
    rep = {"main": sel["main"], "selection_hash": sel["hash"], "r084_selection_hash": r084,
           "planned": len(tk), "estimated_gpu_h": l1eval.estimate_gpu_h(rows, tk),
           "strata": l1eval.strata_of(rows, sel["main"]), "generation_params": l1eval.GENERATION_PARAMS}
    _write_json(out_dir / "prepare.json", rep)
    log(f"prepare OK: main {len(sel['main'])} contexts x {len(ADAPTERS)} adapters x k={K} = {len(tk)} generations; "
        f"estimate {rep['estimated_gpu_h']} GPU-h; selection {sel['hash']} "
        f"(R084: {'same' if r084 == sel['hash'] else ('n/a' if r084 is None else 'DIFFERENT')})")
    return rep


def run_precheck(*, repo: Path, out_dir: Path, dataset: Path, source: Path,
                 log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel = load(repo, dataset, source)
    rep = l1eval.precheck(rows, ctxs, sel["main"], l1eval.persona_texts(repo))
    rep["selection_hash"] = sel["hash"]
    _write_json(out_dir / "precheck.json", rep)
    log(("precheck PASSED" if rep["pass"] else "precheck FAILED (INVALID)") +
        f": {rep['rebuilt_equals_r081']}/{rep['n_contexts']} rebuilt == R081")
    return rep


def generate(todo: list[tuple[str, str, str, int]], *, ctxs: dict[str, TurnCtx], texts: dict[str, str],
             specs: dict[str, Any], tools: list, client: Any, mf: Any, gp: Path, gens: list[dict[str, Any]],
             spent: float, budget_gpu_h: float, workers: int, heartbeat_s: float) -> None:
    """Run the planned (adapter, persona, tid, k) generations, appending each to ``gp`` and ``gens``; stops at the
    budget cap or after 10 infra failures in a row (raises; rerun with --resume). Shared by R089 and R094."""
    stop, lock = threading.Event(), threading.Lock()

    def beat() -> None:
        while not stop.wait(heartbeat_s):
            with lock:
                mf.write()

    threading.Thread(target=beat, daemon=True).start()
    aborted: list[Optional[str]] = [None]
    consecutive = [0]
    status = "completed"
    fh = gp.open("a", encoding="utf-8")

    def work(task: tuple[str, str, str, int]) -> None:
        if aborted[0] or spent + mf.elapsed_h() > budget_gpu_h:
            aborted[0] = aborted[0] or f"cap {budget_gpu_h:g} GPU-h reached"
            return
        a, p, tid, k = task
        mf.note_attempt()
        s = l1eval.seed_of(p, tid, k)
        r = {"adapter": a, "persona": p, "tid": tid, "k": k, "seed": s,
             **diag.generate_one(ctxs[tid], texts[p], client, specs[a], tools, s)}
        with lock:
            consecutive[0] = consecutive[0] + 1 if r["infra"] else 0
            if consecutive[0] >= 10:
                aborted[0] = "10 model calls in a row failed (is vLLM up at --base-url?)"
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            gens.append(r)

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            list(pool.map(work, todo))
    except KeyboardInterrupt:
        aborted[0], status = "interrupted by the user", "interrupted"
    finally:
        stop.set()
        fh.close()
    if aborted[0]:
        status = "interrupted" if status == "interrupted" else "failed"
        mf.write(status=status, exit_code=130 if status == "interrupted" else 1)
        raise ResearchError(f"run stopped: {aborted[0]}; partial generations are in {gp}; rerun with --resume")


def build_config(paths: dict[str, Path], *, budget_gpu_h: float) -> Any:
    from .config import parse_config
    return parse_config({
        "run_id": RUN_ID, "milestone": MILESTONE,
        "hypothesis": ("H-L1c: contention-aware labels (R088D) keep D, V, W at R083's level offline; the no_stock "
                       "effect is measured in G-2 (plan §7.7)."),
        "baseline": "B0 = identity LoRA + persona_1; R083 (Champion) on the same contexts and seeds",
        "variables": ["adapter (B0 identity, R083, R088)"],
        "metrics": ["V", "D", "R", "R_excl_dup", "W", "N", "contested-context choices", "tokens"],
        "compute_budget_gpu_h": budget_gpu_h,
        "success_criteria": "G-1 (plan §7.7): G-E rules 1-5 on R088 - B0 and V within 3 pp of R083",
        "role": "buyer", "phase": 2, "item_list": l1eval.ITEM_LIST, "rotate": False, "seed": l1eval.SEED,
        "variants": [{"name": a, "lora_ref": str(paths[a]), "persona_ref": l1eval.PERSONA_PATHS[PERSONA],
                      "replicas": 1} for a in ADAPTERS],
    })


def run(*, repo: Path, out_dir: Path, dataset: Path, source: Path, runs_dir: Path, r083: Path, r088: Path,
        vllm_cmd: str, budget_gpu_h: float, base_url: str = "http://localhost:8000/v1", workers: int = 8,
        gpu_model: Optional[str] = None, startup_min: float = 10.0, resume: bool = False, client: Any = None,
        adapters: Optional[dict[str, Any]] = None, n_boot: int = BOOTSTRAP, heartbeat_s: float = diag.HEARTBEAT_S,
        registry_path: Optional[Path] = None, caps_path: Optional[Path] = None,
        log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel = load(repo, dataset, source)
    pj = out_dir / "precheck.json"
    pre = json.loads(pj.read_text(encoding="utf-8")) if pj.is_file() else None
    if not pre or not pre.get("pass") or pre.get("selection_hash") != sel["hash"]:
        raise ConfigError("refused: precheck.json missing, not passed, or for another selection")
    if not vllm_cmd.strip():
        raise ConfigError("--vllm-cmd is required (recorded in the manifest)")
    shas = {"R083": l1eval.check_l1_adapter(r083), "R088": check_candidate(r088, runs_dir)}
    mp = out_dir / "manifest.json"
    prior = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else None
    if prior is not None and not resume:
        raise ConfigError(f"{mp} exists; use --resume")
    paths = adapter_paths(repo, r083, r088)
    cfg = build_config(paths, budget_gpu_h=budget_gpu_h)
    plan = diag.gate_launch(cfg, repo_root=repo, runs_dir=runs_dir,
                            registry_path=registry_path or repo / "experiments/frozen_registry.json",
                            caps_path=caps_path or repo / "experiments/lab_caps.yaml", gpu_model=gpu_model,
                            exclude=(RUN_ID,) if prior is not None else (), milestone=MILESTONE)
    texts = l1eval.persona_texts(repo)
    if adapters is None:
        adapters = register_adapters(base_url, paths, repo, repo / ".cache" / "adapters", shas)
    if not adapters.get("loaded"):
        raise ResearchError(f"adapters not loaded: {adapters}")
    gp = out_dir / "generations.jsonl"
    gens = l1eval._read_jsonl(gp)
    done = {(r["adapter"], r["persona"], r["tid"], r["k"]) for r in gens}
    planned = tasks(sel["main"])
    todo = [t for t in planned if t not in done]
    spent = sum(float(s.get("gpu_h") or 0) for s in (prior or {}).get("sessions", []))
    log(f"R089: {len(todo)} of {len(planned)} generations to do ({len(done)} present); spent {spent:.3f} GPU-h")
    if todo:
        if client is None:
            from adlmarket.client import ModelClient
            client = ModelClient(api_key="EMPTY", base_url=base_url, timeout=600.0, retry_limit=2, min_interval=0.0)
        specs = {a: diag.make_model_spec(SERVED[a], base_url) for a in ADAPTERS}
        tools = buyer_tools()
        extra = {"kind": "l1_gate1", "vllm_cmd": vllm_cmd, "generation_params": l1eval.GENERATION_PARAMS,
                 "served": SERVED, "adapters": adapters, "planned": len(planned)}
        extra_hashes = {"selection": sel["hash"], **{f"safetensors:{a}": s for a, s in shas.items()},
                        f"persona:{PERSONA}": hash_bytes(texts[PERSONA].encode("utf-8"))}
        mf = diag._DiagManifest(cfg, plan, out_dir, repo_root=repo, gpu_model=gpu_model,
                                startup_s=startup_min * 60.0, prior=prior, extra=extra, extra_hashes=extra_hashes)
        mf.session.update(vllm_cmd=vllm_cmd)
        mf.write()
        generate(todo, ctxs=ctxs, texts=texts, specs=specs, tools=tools, client=client, mf=mf, gp=gp, gens=gens,
                 spent=spent, budget_gpu_h=budget_gpu_h, workers=workers, heartbeat_s=heartbeat_s)
        gens.sort(key=lambda r: (r["adapter"], r["persona"], r["tid"], r["k"]))
        gp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gens), encoding="utf-8")
        mf.write(status="completed", exit_code=0)
        log(f"generation done; gpu_h {mf.elapsed_h():.3f}")
    _write_json(out_dir / "adapters.json", adapters)
    return summarize(repo=repo, out_dir=out_dir, dataset=dataset, source=source, runs_dir=runs_dir, n_boot=n_boot,
                     log=log)


def summarize(*, repo: Path, out_dir: Path, dataset: Path, source: Path, runs_dir: Path, n_boot: int = BOOTSTRAP,
              log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel = load(repo, dataset, source)
    gens = l1eval._read_jsonl(out_dir / "generations.jsonl")
    if not gens:
        raise ConfigError(f"{out_dir / 'generations.jsonl'} has no generations")
    pj, aj = out_dir / "precheck.json", out_dir / "adapters.json"
    pre = json.loads(pj.read_text(encoding="utf-8")) if pj.is_file() else None
    adapters = json.loads(aj.read_text(encoding="utf-8")) if aj.is_file() else {}
    s = summarize_rows(gens, sel, ctxs, l1eval._hist_text_factory(ctxs, l1eval.persona_texts(repo)),
                       precheck_rep=pre, adapters=adapters, n_boot=n_boot, r084_hash=r084_selection_hash(runs_dir))
    _write_json(out_dir / "summary.json", s)
    (out_dir / "summary.md").write_text(summary_markdown(s), encoding="utf-8")
    log(f"[r089] G-1 {s['gate']['verdict']}" + (f": failed {s['gate']['failed']}" if s["gate"]["failed"] else "")
        + f" -> {out_dir / 'summary.md'}")
    return s


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.l1gate1", description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("prepare", "precheck", "run", "summarize"))
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--dataset", default=l1eval.DATASET_DIR)
    ap.add_argument("--source", default=f"runs/{l1eval.SOURCE_RUN}")
    ap.add_argument("--r083-adapter", default=None)
    ap.add_argument("--r088-adapter", default=None)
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
    kw = {"repo": root, "out_dir": runs / RUN_ID, "dataset": p(a.dataset), "source": p(a.source)}
    try:
        if a.cmd == "prepare":
            prepare(**kw, runs_dir=runs)
        elif a.cmd == "precheck":
            return 0 if run_precheck(**kw)["pass"] else 2
        elif a.cmd == "summarize":
            summarize(**kw, runs_dir=runs, n_boot=a.bootstrap)
        else:
            if a.budget_gpu_h is None or not a.r083_adapter or not a.r088_adapter:
                ap.error("run needs --budget-gpu-h, --r083-adapter and --r088-adapter")
            from .manifest import detect_gpu
            run(**kw, runs_dir=runs, r083=p(a.r083_adapter), r088=p(a.r088_adapter), vllm_cmd=a.vllm_cmd,
                budget_gpu_h=a.budget_gpu_h, base_url=a.base_url, workers=a.workers, gpu_model=detect_gpu(),
                startup_min=a.vllm_startup_min, resume=a.resume, n_boot=a.bootstrap)
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
