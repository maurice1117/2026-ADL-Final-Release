"""R084 (L1): offline evaluation of the R083 buyer LoRA against B0 (plan EXPERIMENT_PLAN_LORA_L1 §7.1-§7.4).

    python -m adlresearch.l1eval prepare                       # CPU: selection + task plan (no model)
    python -m adlresearch.l1eval precheck                      # CPU: rebuilt prompts == the R081 val prompts
    python -m adlresearch.l1eval run --l1-adapter <dir> --budget-gpu-h 2.0 --vllm-cmd "<vllm serve ...>"
    python -m adlresearch.l1eval summarize                     # CPU, re-runnable: metrics, CIs, G-E

Registered design (plan §7, never changed here):
- main: 120 val contexts stratified by primary category x {B0, L1} x k = 3, persona B0 (720);
- persona compatibility: 40 more val contexts x {P-AB, P-AB'} x {B0, L1} x k = 2 (320);
- shortcut probe: val contexts where the history tried to buy X and got ``no_stock`` and X is now an in-stock,
  affordable evaluation-oracle best (or tied best); up to 40 x {B0, L1} x k = 3 (<= 240);
- at most 1,280 generations; seed = ``_gen_seed(0, persona, tid, k)`` (the adapter is not in the seed);
- V, D, R, R_excl_dup, W, N from the §11.3 evaluation oracle (``diag.score_generation`` / ``acc_for``);
- context-level paired bootstrap (2000) as in R044 / R046 (the k samples are pooled per context); the
  agent-market cluster bootstrap is the sensitivity analysis;
- G-E (§7.4): GO / NO-GO / REVIEW / INVALID. GO does not mean L1 works; NO-GO does not mean it does not.

Choices this module makes where the plan is silent (recorded in ``prepare.json`` and the summary):
- strata are R081's primary category (bulk > stale > wait > clean > trap > other); the 120 / 40 are allocated
  proportionally (largest remainder), ordered inside a stratum by sha256(``r084:{seed}:{part}:{id}``); the
  compatibility set is drawn from the contexts the main set did not take;
- the probe set may overlap the main set; its B0-persona tasks then share the main set's seeds, so each such
  (adapter, persona, context, k) is generated once and scored for both parts;
- the probe only reads ``buy_listed`` history calls (an offer's product is not recoverable from history);
- "adapter not effective" (INVALID) = every paired B0 / L1 main generation is identical.
R045b is the LoRA held-out (plan §3.2) and is refused by name, directory and manifest run_id.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

from . import diag, l1audit, l1data
from .diag import BOOTSTRAP, MAX_TOKENS, TEMPERATURE, TOP_P, TurnCtx, buyer_tools
from .errors import ConfigError, ResearchError
from .hashing import hash_bytes, hash_file
from .replay46 import Cell, _ci, _gen_seed, _purchase_pid, cell_metrics, check_source, score_row

RUN_ID = "R084"
MILESTONE = "L1"
SOURCE_RUN = "R045a"
VAL_MARKET = "e2_m0"
DATASET_DIR = "runs/R081"
SEED = 0
EPS = 1e-6

# plan §7.1 (registered numbers; asserted in tests)
N_MAIN, K_MAIN = 120, 3
N_COMPAT, K_COMPAT = 40, 2
N_PROBE_MAX, K_PROBE, PROBE_MIN = 40, 3, 10
MAX_GENERATIONS = 1280
ADAPTERS = ("B0", "L1")
BASELINE = "B0"
MAIN_PERSONA = "B0"
COMPAT_PERSONAS = ("P-AB", "P-AB′")
PERSONA_PATHS = dict(l1data.PERSONAS)              # B0, P-AB, P-AB′ -> repo paths (same files as R081)
STRATA = l1data.PRIMARY_ORDER + ("other",)

# plan §7.4 (registered thresholds)
V_MIN = 0.80
SAFETY_PP = 0.03
INFRA_MAX = 0.01

# serving: B0 = identity LoRA (plan §2), L1 = the R083 adapter; both are LoRAs on one vLLM base (plan §7.1)
B0_LORA = "agents/example_student/buyer/checkpoint"
SERVED = {"B0": "r084_b0", "L1": "r084_l1"}
R083_SAFETENSORS_SHA256 = "cd8ee04d3312b0bcf49d528f78342718af155267c0907ed739c651e8e7af87ce"
GENERATION_PARAMS = {"temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_TOKENS, "thinking": False}
METRICS = ("V", "D", "R", "W", "N", "R_excl_dup", "qty_gt1", "stale_copy", "out_tokens")
PREFILL_TOK_S = 5200.0                             # R044 measured prefill rate (§11.6.7), for the estimate
HEARTBEAT_S = diag.HEARTBEAT_S
ITEM_LIST = "scenarios/public/items_example.json"

DISCLAIMER = ("G-E 只決定是否繼續投入資源（R085）與交付選擇的參考：GO 不代表 L1 有效，NO-GO 不代表 L1 無效"
              "（AGENTS.md #13、計畫 §7.4）")
LIMITS = [
    "「CI 不完全落在變差方向」只代表沒有偵測到顯著退步，不代表已證明沒有退步（計畫 §7.4）。",
    "val（R045a e2_m0）與 train 共享 E1 商品清單與 TA 對手；R045a 已被 persona 主線看過，不是 held-out（計畫 §3.3）。",
    "離線重播的歷史是錄下來的，看不到 L1 自己產生的歷史，也看不到缺貨（同回合搶購）。",
    "cluster bootstrap 只有 10 個 agent（同一個市場），是敏感度分析，CI 較粗。",
    "列出所有比較，不做多重比較校正。",
]


# ============================================================================================ data ===

def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_val(dataset_dir: Path) -> list[dict[str, Any]]:
    """R081 val rows (the prompts Q1 / Q1b verified); every row must come from R045a e2_m0."""
    rows = []
    with gzip.open(dataset_dir / "val.jsonl.gz", "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    for r in rows:
        m = r["meta"]
        if (m["run"], m["market"], m["split"]) != (SOURCE_RUN, VAL_MARKET, "val") or "R045b" in r["id"]:
            raise ConfigError(f"{r['id']}: not an R045a {VAL_MARKET} val row (plan §3.3)")
    return rows


def load_val_contexts(source: Path, ids: set[str]) -> dict[str, TurnCtx]:
    """sample id ``R045a:{market}/{agent}/{tick}`` -> context, exactly the ids asked for."""
    check_source(SOURCE_RUN, source)
    l1audit.guard_source(source)
    out = {f"{SOURCE_RUN}:{c.tid}": c for c in diag.load_contexts(source, state_args="engine")
           if f"{SOURCE_RUN}:{c.tid}" in ids}
    missing = sorted(ids - set(out))
    if missing:
        raise ConfigError(f"{len(missing)} val contexts not found in {source}: {missing[:5]}")
    return out


def allocate(counts: dict[str, int], total: int) -> dict[str, int]:
    """Proportional allocation with the largest-remainder rule (ties: STRATA order)."""
    n = sum(counts.values())
    if total > n:
        raise ConfigError(f"cannot draw {total} from {n} contexts")
    quota = {s: counts.get(s, 0) * total / n for s in STRATA}
    out = {s: int(quota[s]) for s in STRATA}
    rest = total - sum(out.values())
    order = sorted(STRATA, key=lambda s: (-(quota[s] - out[s]), STRATA.index(s)))
    for s in order[:rest]:
        out[s] += 1
    return {s: v for s, v in out.items() if counts.get(s, 0)}


def stratified(rows: list[dict[str, Any]], total: int, part: str, seed: int = SEED) -> list[str]:
    by: dict[str, list[str]] = {}
    for r in rows:
        by.setdefault(r["meta"]["primary"], []).append(r["id"])
    alloc = allocate({s: len(v) for s, v in by.items()}, total)
    pick: list[str] = []
    for s in STRATA:
        ids = sorted(by.get(s, []), key=lambda i: _sha(f"r084:{seed}:{part}:{i}"))
        pick += ids[:alloc.get(s, 0)]
    return sorted(pick)


def probe_products(ctx: TurnCtx) -> list[str]:
    """Products X with: a ``buy_listed`` of X in the history that failed ``no_stock``; X now an in-stock,
    affordable listing (``oracle_candidates``) that is the evaluation-oracle best or tied best (best > 0)."""
    tried = {a.get("product_id") for n, a, r in l1audit._history_calls(ctx)
             if n == "buy_listed" and isinstance(r, dict) and r.get("error") == "no_stock"}
    cands = diag.oracle_candidates(ctx.obs, ctx.quality_varies)
    best = max([0.0] + [c["net"] for c in cands])
    if best <= 0:
        return []
    return sorted({c["product_id"] for c in cands
                   if c["kind"] == "listing" and c["product_id"] in tried and c["net"] >= best - EPS})


def select(rows: list[dict[str, Any]], ctxs: dict[str, TurnCtx], seed: int = SEED) -> dict[str, Any]:
    main = stratified(rows, N_MAIN, "main", seed)
    rest = [r for r in rows if r["id"] not in set(main)]
    compat = stratified(rest, N_COMPAT, "compat", seed)
    eligible = {r["id"]: probe_products(ctxs[r["id"]]) for r in rows}
    eligible = {i: x for i, x in eligible.items() if x}
    probe = sorted(sorted(eligible, key=lambda i: _sha(f"r084:{seed}:probe:{i}"))[:N_PROBE_MAX])
    sel = {"main": main, "compat": compat, "probe": probe,
           "probe_products": {i: eligible[i] for i in probe}, "probe_eligible": len(eligible)}
    sel["hash"] = hash_bytes(json.dumps({k: sel[k] for k in ("main", "compat", "probe")},
                                        sort_keys=True).encode("utf-8"))
    return sel


def strata_of(rows: list[dict[str, Any]], ids: list[str]) -> dict[str, int]:
    p = {r["id"]: r["meta"]["primary"] for r in rows}
    out: dict[str, int] = {}
    for i in ids:
        out[p[i]] = out.get(p[i], 0) + 1
    return {s: out[s] for s in STRATA if s in out}


# =========================================================================================== tasks ===

def plan_tasks(sel: dict[str, Any]) -> dict[str, Any]:
    """Unique generations (adapter, persona, tid, k) and which parts each one serves."""
    parts: dict[tuple[str, str, str, int], set[str]] = {}

    def add(part: str, ids: list[str], personas: tuple[str, ...], k: int) -> None:
        for tid in ids:
            for p in personas:
                for a in ADAPTERS:
                    for j in range(k):
                        parts.setdefault((a, p, tid, j), set()).add(part)

    add("main", sel["main"], (MAIN_PERSONA,), K_MAIN)
    add("compat", sel["compat"], COMPAT_PERSONAS, K_COMPAT)
    add("probe", sel["probe"], (MAIN_PERSONA,), K_PROBE)
    tasks = sorted(parts)
    per_part = {p: sum(1 for v in parts.values() if p in v) for p in ("main", "compat", "probe")}
    if len(tasks) > MAX_GENERATIONS:
        raise ConfigError(f"{len(tasks)} generations planned > the registered cap {MAX_GENERATIONS} (plan §7.1)")
    return {"tasks": tasks, "parts": {"|".join(map(str, t)): sorted(v) for t, v in parts.items()},
            "per_part": per_part, "unique": len(tasks)}


def seed_of(persona: str, tid: str, k: int, seed: int = SEED) -> int:
    """plan §7.1: the persona condition, never the adapter, is in the seed (B0 and L1 share it)."""
    return _gen_seed(seed, persona, tid, k)


# ======================================================================================= prompts ===

def persona_texts(repo: Path) -> dict[str, str]:
    return {n: (repo / p).read_text(encoding="utf-8") for n, p in PERSONA_PATHS.items()}


def precheck(rows: list[dict[str, Any]], ctxs: dict[str, TurnCtx], ids: list[str], texts: dict[str, str]
             ) -> dict[str, Any]:
    """INVALID unless, for every selected context: (a) the rebuilt original request with R081's persona equals
    the R081 val prompt (verified by Q1 / Q1b); (b) the deployment request (thinking off) with any of the three
    personas differs from it only in the system message."""
    from .replay46 import sent_request
    spec_off, spec_on = l1data.specs()
    tools = buyer_tools()
    by_id = {r["id"]: r for r in rows}
    bad_a, bad_b = [], []
    for i in ids:
        r, ctx = by_id[i], ctxs[i]
        orig = l1data._dict_args(l1data.original_request(ctx, spec_off, spec_on, tools)["messages"])
        orig[0] = {**orig[0], "content": diag.replace_persona(orig[0]["content"], texts[r["meta"]["persona"]])}
        if orig != r["messages"]:
            bad_a.append(i)
        for p in PERSONA_PATHS:
            dep = l1data._dict_args(sent_request(ctx, texts[p], spec_off, tools)["messages"])
            if dep[1:] != r["messages"][1:] or dep[0]["role"] != "system":
                bad_b.append(f"{i}|{p}")
    n = len(ids)
    return {"pass": not bad_a and not bad_b, "n_contexts": n, "rebuilt_equals_r081": n - len(bad_a),
            "mismatch_r081": bad_a[:50], "deployment_differs_beyond_system": bad_b[:50]}


# ======================================================================================== scoring ===

def score(rows: list[dict[str, Any]], ctxs: dict[str, TurnCtx], hist_text: Callable[[str, str], str]
          ) -> dict[tuple[str, str], dict[str, Cell]]:
    """(adapter, persona) -> tid -> Cell, generations pooled per context (R044 / R046 estimator)."""
    out: dict[tuple[str, str], dict[str, Cell]] = {}
    for r in rows:
        if r.get("infra"):
            continue
        c = out.setdefault((r["adapter"], r["persona"]), {}).setdefault(r["tid"], Cell())
        a, q, s, o, i = score_row(ctxs[r["tid"]], r, hist_text(r["persona"], r["tid"]))
        c.acc.add(a)
        c.qty += q
        c.stale += s
        c.out_tok += o
        c.in_tok += i
        c.n += 1
    return out


def _diff(a: dict[str, Cell], b: dict[str, Cell], idx: list[str]) -> dict[str, Optional[float]]:
    ma, mb = cell_metrics([a[t] for t in idx if t in a]), cell_metrics([b[t] for t in idx if t in b])
    return {k: None if ma[k] is None or mb[k] is None else ma[k] - mb[k] for k in METRICS}


def paired(a: dict[str, Cell], b: dict[str, Cell], tids: list[str], *, n_boot: int, seed_key: str,
           cluster_of: Optional[Callable[[str], str]] = None) -> dict[str, Any]:
    """a − b over ``tids`` both have. Resamples contexts, or whole clusters (agent-markets) when
    ``cluster_of`` is given; the same resample for both sides."""
    tids = sorted(t for t in tids if t in a and t in b)
    point = _diff(a, b, tids)
    groups: dict[str, list[str]] = {}
    for t in tids:
        groups.setdefault(cluster_of(t) if cluster_of else t, []).append(t)
    keys = sorted(groups)
    rng = random.Random(f"r084-boot:{seed_key}")
    samples: dict[str, list[float]] = {k: [] for k in METRICS}
    for _ in range(n_boot if keys else 0):
        idx = [t for _ in keys for t in groups[keys[rng.randrange(len(keys))]]]
        for k, v in _diff(a, b, idx).items():
            if v is not None:
                samples[k].append(v)
    return {"n_contexts": len(tids), "n_clusters": len(keys), "estimate": point,
            "ci": {k: _ci(v) for k, v in samples.items()}}


def agent_market(tid: str) -> str:
    run, rest = tid.split(":", 1)
    market, agent, _ = rest.split("/")
    return f"{run}:{market}/{agent}"


# ============================================================================================ G-E ===

def _wholly_below0(ci: Optional[list[float]]) -> bool:
    return ci is not None and ci[1] < 0


def _wholly_above0(ci: Optional[list[float]]) -> bool:
    return ci is not None and ci[0] > 0


def gate_e(main_cmp: dict[str, Any], l1_main: dict[str, Optional[float]], compat_cmp: dict[str, dict[str, Any]],
           eng: dict[str, Any]) -> dict[str, Any]:
    """plan §7.4. INVALID first (engineering), then rules 1-6, then the practical safety review."""
    if not eng["pass"]:
        return {"verdict": "INVALID", "failed": eng["failed"], "rules": {}, "review": None}
    ci, est = main_cmp["ci"], main_cmp["estimate"]
    v_l1 = l1_main.get("V")
    rules = {
        "1_D": {"pass": _wholly_below0(ci["D"]), "ci": ci["D"], "need": "D 差的 CI 完全 < 0"},
        "2_V": {"pass": v_l1 is not None and v_l1 >= V_MIN and not _wholly_below0(ci["V"]),
                "l1_V": v_l1, "ci": ci["V"], "need": f"L1 V ≥ {V_MIN} 且 V 差的 CI 不完全 < 0"},
        "3_W": {"pass": not _wholly_above0(ci["W"]), "ci": ci["W"], "need": "W 差的 CI 不完全 > 0"},
        "4_R": {"pass": not _wholly_above0(ci["R"]), "ci": ci["R"], "need": "R 差的 CI 不完全 > 0"},
        "5_R_excl_dup": {"pass": not _wholly_above0(ci["R_excl_dup"]), "ci": ci["R_excl_dup"],
                         "need": "R_excl_dup 差的 CI 不完全 > 0"},
    }
    r6 = {}
    for p, c in compat_cmp.items():
        r6[p] = {"D_ci": c["ci"]["D"], "V_ci": c["ci"]["V"], "W_ci": c["ci"]["W"],
                 "pass": (not _wholly_above0(c["ci"]["D"]) and not _wholly_below0(c["ci"]["V"])
                          and not _wholly_above0(c["ci"]["W"]))}
    rules["6_persona"] = {"pass": bool(r6) and all(v["pass"] for v in r6.values()), "by_persona": r6,
                          "need": "P-AB、P-AB′ 各自：D 差 CI 不完全 > 0，V 差 CI 不完全 < 0，W 差 CI 不完全 > 0"}
    dv, dw = est.get("V"), est.get("W")
    review = {"V_drop_pp": None if dv is None else -dv, "W_rise_pp": dw,
              "triggered": (dv is not None and -dv > SAFETY_PP) or (dw is not None and dw > SAFETY_PP)}
    failed = [k for k, v in rules.items() if not v["pass"]]
    verdict = "NO-GO" if failed else ("REVIEW" if review["triggered"] else "GO")
    return {"verdict": verdict, "failed": failed, "rules": rules, "review": review}


def engineering(rows: list[dict[str, Any]], precheck_rep: Optional[dict[str, Any]],
                adapters: dict[str, Any]) -> dict[str, Any]:
    n = len(rows)
    infra = sum(bool(r.get("infra")) for r in rows)
    rate = infra / n if n else 1.0
    pairs = {}
    for r in rows:
        if r["persona"] == MAIN_PERSONA and not r.get("infra"):
            pairs.setdefault((r["tid"], r["k"]), {})[r["adapter"]] = (r.get("tool"), json.dumps(
                r.get("args"), sort_keys=True), r.get("text"))
    both = [v for v in pairs.values() if len(v) == 2]
    identical = sum(1 for v in both if v["B0"] == v["L1"])
    checks = {
        "infra": {"failures": infra, "of": n, "rate": rate, "pass": rate <= INFRA_MAX,
                  "need": f"基礎設施失敗 ≤ {INFRA_MAX:.0%}"},
        "prompt_rebuild": {"pass": bool(precheck_rep and precheck_rep.get("pass")),
                           "need": "precheck 通過（重建 prompt = R081 val prompt）"},
        "adapter_effective": {"pairs": len(both), "identical": identical,
                              "pass": bool(both) and identical < len(both),
                              "need": "B0／L1 配對生成不全部相同"},
        "adapters_loaded": {"pass": bool(adapters.get("loaded")), "detail": adapters,
                            "need": "兩個 LoRA 都由 vLLM 載入，L1 的 safetensors sha256 = R083"},
    }
    failed = [k for k, v in checks.items() if not v["pass"]]
    return {"pass": not failed, "failed": failed, "checks": checks}


# ======================================================================================== summary ===

def probe_rates(rows: list[dict[str, Any]], sel: dict[str, Any], *, n_boot: int, seed: int
                ) -> dict[str, Any]:
    """Share of probe generations that buy one of the context's probe products X; descriptive only."""
    n = len(sel["probe"])
    out: dict[str, Any] = {"n_contexts": n, "eligible": sel["probe_eligible"]}
    if n < PROBE_MIN:
        out["note"] = f"符合條件的 context 只有 {n} 個（< {PROBE_MIN}），只報告數量（計畫 §7.1）"
        return out
    per: dict[str, dict[str, list[int]]] = {a: {} for a in ADAPTERS}
    ctx_of = sel["_ctxs"]
    for r in rows:
        if r["tid"] in sel["probe_products"] and r["persona"] == MAIN_PERSONA and not r.get("infra") \
                and r["k"] < K_PROBE:
            args = r.get("args") if isinstance(r.get("args"), dict) else {}
            pid = _purchase_pid(ctx_of[r["tid"]], r.get("tool"), args)
            per[r["adapter"]].setdefault(r["tid"], []).append(int(pid in sel["probe_products"][r["tid"]]))
    tids = sorted(set(per["B0"]) & set(per["L1"]))

    def rate(a: str, idx: list[str]) -> Optional[float]:
        xs = [x for t in idx for x in per[a][t]]
        return sum(xs) / len(xs) if xs else None

    rng = random.Random(f"r084-probe:{seed}")
    diffs = []
    for _ in range(n_boot if tids else 0):
        idx = [tids[rng.randrange(len(tids))] for _ in tids]
        a, b = rate("L1", idx), rate("B0", idx)
        if a is not None and b is not None:
            diffs.append(a - b)
    b0, l1 = rate("B0", tids), rate("L1", tids)
    out.update({"buy_X_B0": b0, "buy_X_L1": l1, "diff": None if b0 is None or l1 is None else l1 - b0,
                "diff_ci": _ci(diffs)})
    return out


def taxonomy(rows: list[dict[str, Any]], ctxs: dict[str, TurnCtx], ids: set[str]) -> dict[str, dict[str, int]]:
    from .diag_ctx import classify
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        if r["tid"] in ids and r["persona"] == MAIN_PERSONA and not r.get("infra") and r["k"] < K_MAIN:
            c = str(classify(ctxs[r["tid"]], r))
            d = out.setdefault(r["adapter"], {})
            d[c] = d.get(c, 0) + 1
    return {a: dict(sorted(v.items())) for a, v in sorted(out.items())}


def summarize_rows(rows: list[dict[str, Any]], sel: dict[str, Any], ctxs: dict[str, TurnCtx],
                   hist_text: Callable[[str, str], str], *, precheck_rep: Optional[dict[str, Any]],
                   adapters: dict[str, Any], n_boot: int = BOOTSTRAP, seed: int = SEED) -> dict[str, Any]:
    cells = score(rows, ctxs, hist_text)
    main_ids, compat_ids = sel["main"], sel["compat"]

    def cmp(persona: str, ids: list[str], cluster: bool = False) -> dict[str, Any]:
        return paired(cells.get(("L1", persona), {}), cells.get(("B0", persona), {}), ids, n_boot=n_boot,
                      seed_key=f"{seed}:{persona}:{'cluster' if cluster else 'context'}",
                      cluster_of=agent_market if cluster else None)

    levels = {}
    for (a, p), v in sorted(cells.items()):
        ids = main_ids if p == MAIN_PERSONA else compat_ids
        levels[f"{a}|{p}"] = cell_metrics([v[t] for t in ids if t in v])
    main_cmp = cmp(MAIN_PERSONA, main_ids)
    cluster_cmp = cmp(MAIN_PERSONA, main_ids, cluster=True)
    compat_cmp = {p: cmp(p, compat_ids) for p in COMPAT_PERSONAS}
    eng = engineering(rows, precheck_rep, adapters)
    gate = gate_e(main_cmp, levels.get(f"L1|{MAIN_PERSONA}", {}), compat_cmp, eng)
    disagree = [m for m in ("D", "V", "W", "R", "R_excl_dup")
                if _wholly_below0(main_cmp["ci"][m]) != _wholly_below0(cluster_cmp["ci"][m])
                or _wholly_above0(main_cmp["ci"][m]) != _wholly_above0(cluster_cmp["ci"][m])]
    return {"run_id": RUN_ID, "disclaimer": DISCLAIMER, "limits": LIMITS, "n_generations": len(rows),
            "n_boot": n_boot, "selection_hash": sel["hash"], "levels": levels,
            "main": main_cmp, "main_cluster": cluster_cmp, "cluster_disagrees_on": disagree,
            "compat": compat_cmp, "probe": probe_rates(rows, {**sel, "_ctxs": ctxs}, n_boot=n_boot, seed=seed),
            "taxonomy": taxonomy(rows, ctxs, set(main_ids)), "engineering": eng, "gate": gate}


def _f(x: Optional[float], nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _fci(ci: Optional[list[float]], nd: int = 3) -> str:
    return "n/a" if not ci else f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def summary_markdown(s: dict[str, Any]) -> str:
    g = s["gate"]
    L = [f"# R084 L1 離線評估：G-E **{g['verdict']}**", "", f"> {s['disclaimer']}", "",
         f"生成 {s['n_generations']}；bootstrap {s['n_boot']} 次；selection hash `{s['selection_hash']}`。", ""]
    if g["verdict"] == "INVALID":
        L += [f"工程檢查未過：{', '.join(g['failed'])}（修好後重跑，不作判定）。", ""]
    L += ["## 各條件指標", "", "| adapter｜persona | V | D | R | W | N | R_excl_dup | qty>1 | stale-copy | 輸出 token |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, m in s["levels"].items():
        L.append(f"| {k} | {_f(m['V'])} | {_f(m['D'])} | {_f(m['R'], 2)} | {_f(m['W'])} | {_f(m['N'])} | "
                 f"{_f(m['R_excl_dup'], 2)} | {_f(m['qty_gt1'])} | {_f(m['stale_copy'])} | {_f(m['out_tokens'], 0)} |")
    L += ["", "## L1 − B0（差 [95% CI]）", "", "| 比較 | n | D | V | W | R | R_excl_dup | N |", "|---|---|---|---|---|---|---|---|"]
    rowsets = [("主評估（context）", s["main"]), ("主評估（agent cluster，敏感度）", s["main_cluster"])] + \
              [(f"persona {p}", c) for p, c in s["compat"].items()]
    for name, c in rowsets:
        e, ci = c["estimate"], c["ci"]
        L.append(f"| {name} | {c['n_contexts']} | " + " | ".join(
            f"{_f(e[m], 2 if m.startswith('R') else 3)} {_fci(ci[m], 2 if m.startswith('R') else 3)}"
            for m in ("D", "V", "W", "R", "R_excl_dup", "N")) + " |")
    if s["cluster_disagrees_on"]:
        L += ["", f"**context 與 cluster bootstrap 結論不一致：** {', '.join(s['cluster_disagrees_on'])}"]
    L += ["", "## G-E 規則（計畫 §7.4）", ""]
    for k, v in g.get("rules", {}).items():
        L.append(f"- {k}：{'通過' if v['pass'] else '**未通過**'}（{v['need']}）")
    if g.get("review"):
        rv = g["review"]
        L.append(f"- 人工審查：{'**觸發**' if rv['triggered'] else '未觸發'}（V 下降 {_f(rv['V_drop_pp'])}、"
                 f"W 上升 {_f(rv['W_rise_pp'])}；門檻 {SAFETY_PP}）")
    p = s["probe"]
    L += ["", "## shortcut 探針（描述）", "", f"符合條件 {p['eligible']} 個，使用 {p['n_contexts']} 個。"]
    if "note" in p:
        L.append(p["note"])
    else:
        L.append(f"買 X 的比例：B0 {_f(p['buy_X_B0'])}、L1 {_f(p['buy_X_L1'])}；差 {_f(p['diff'])} {_fci(p['diff_ci'])}")
    L += ["", "## 8 類錯誤分類（主評估，§11.6.5；次數）", "", "| adapter | " + " | ".join(str(i) for i in range(1, 9)) + " |",
          "|---|" + "---|" * 8]
    for a, d in s["taxonomy"].items():
        L.append(f"| {a} | " + " | ".join(str(d.get(str(i), 0)) for i in range(1, 9)) + " |")
    L += ["", "## 工程檢查", ""] + [f"- {k}：{'通過' if v['pass'] else '**未通過**'}（{v['need']}）"
                                   for k, v in s["engineering"]["checks"].items()]
    L += ["", "## 解讀限制", ""] + [f"- {x}" for x in s["limits"]]
    return "\n".join(L) + "\n"


# ============================================================================================ runs ===

def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return diag._read_jsonl(path) if path.is_file() else []


def load_all(repo: Path, dataset: Path, source: Path, seed: int = SEED
             ) -> tuple[list[dict[str, Any]], dict[str, TurnCtx], dict[str, Any], dict[str, Any]]:
    rows = read_val(dataset)
    ctxs = load_val_contexts(source, {r["id"] for r in rows})
    sel = select(rows, ctxs, seed)
    tp = plan_tasks(sel)
    return rows, ctxs, sel, tp


def prepare(*, repo: Path, out_dir: Path, dataset: Path, source: Path, seed: int = SEED,
            log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel, tp = load_all(repo, dataset, source, seed)
    texts = persona_texts(repo)
    rep = {"selection": {k: sel[k] for k in ("main", "compat", "probe", "probe_products", "probe_eligible", "hash")},
           "strata": {"val": strata_of(rows, [r["id"] for r in rows]), "main": strata_of(rows, sel["main"]),
                      "compat": strata_of(rows, sel["compat"])},
           "planned": {"unique": tp["unique"], "per_part": tp["per_part"], "cap": MAX_GENERATIONS},
           "estimated_gpu_h": estimate_gpu_h(rows, tp["tasks"]),
           "generation_params": GENERATION_PARAMS,
           "persona_sha256": {n: hash_bytes(t.encode("utf-8")) for n, t in texts.items()},
           "dataset_val_sha256": hash_file(dataset / "val.jsonl.gz")}
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "prepare.json", rep)
    log(f"prepare OK: main {len(sel['main'])}, compat {len(sel['compat'])}, probe {len(sel['probe'])} "
        f"(eligible {sel['probe_eligible']}); {tp['unique']} generations planned {tp['per_part']}; "
        f"selection {sel['hash']}")
    return rep


def run_precheck(*, repo: Path, out_dir: Path, dataset: Path, source: Path, seed: int = SEED,
                 log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel, _ = load_all(repo, dataset, source, seed)
    ids = sorted(set(sel["main"]) | set(sel["compat"]) | set(sel["probe"]))
    rep = precheck(rows, ctxs, ids, persona_texts(repo))
    rep["selection_hash"] = sel["hash"]
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "precheck.json", rep)
    log(("precheck PASSED" if rep["pass"] else "precheck FAILED (INVALID)") +
        f": {rep['rebuilt_equals_r081']}/{rep['n_contexts']} rebuilt == R081 -> {out_dir / 'precheck.json'}")
    return rep


def estimate_gpu_h(rows: list[dict[str, Any]], tasks: list[tuple[str, str, str, int]]) -> float:
    tok = {r["id"]: int(r["meta"].get("expected_input_tokens") or 0) for r in rows}
    return round(sum(tok.get(t[2], 0) for t in tasks) / PREFILL_TOK_S / 3600.0, 3)


def build_config(l1_adapter: str, *, budget_gpu_h: float, seed: int) -> Any:
    from .config import parse_config
    return parse_config({
        "run_id": RUN_ID, "milestone": MILESTONE,
        "hypothesis": ("H-L1: SFT on the training-label oracle's current-observation actions lowers D without "
                       "lowering V or raising W, on the same contexts, persona and sampling seeds (plan §2)."),
        "baseline": "B0 = identity LoRA (agents/example_student/buyer/checkpoint) + the same persona",
        "variables": ["adapter (B0 identity, L1 = R083)", "persona (B0; P-AB, P-AB' for compatibility)"],
        "metrics": ["V", "D", "R", "R_excl_dup", "W", "N", "qty>1", "stale-copy", "8-class taxonomy", "tokens"],
        "compute_budget_gpu_h": budget_gpu_h,
        "success_criteria": "G-E (plan §7.4); stage gate: G-E itself decides R085",
        "role": "buyer", "phase": 2, "item_list": ITEM_LIST, "rotate": False, "seed": seed,
        "variants": [{"name": f"{a}_{p}".replace("′", "p"), "lora_ref": B0_LORA if a == "B0" else l1_adapter,
                      "persona_ref": PERSONA_PATHS[p], "replicas": 1}
                     for a in ADAPTERS for p in PERSONA_PATHS],
    })


def check_l1_adapter(l1_adapter: Path) -> str:
    """The L1 adapter must be R083's: its safetensors sha256 (bare hex; ``hash_file`` adds a ``sha256:``
    prefix, which is stripped before comparing) must equal R083's ``metadata.json``."""
    sha = hash_file(l1_adapter / "adapter_model.safetensors").removeprefix("sha256:")
    if sha != R083_SAFETENSORS_SHA256:
        raise ConfigError(f"{l1_adapter}: safetensors sha256 {sha} is not R083's {R083_SAFETENSORS_SHA256}")
    return sha


def register_adapters(base_url: str, l1_adapter: Path, repo: Path, cache: Path) -> dict[str, Any]:
    """Load B0 (identity) and L1 under their served names, renamed with the graded ``lora_rename``."""
    import yaml

    from adlmarket.serving import _http, cached_adapter, served_models
    sha = check_l1_adapter(l1_adapter)
    rename = yaml.safe_load((repo / "configs" / "models.yaml").read_text(encoding="utf-8"))["models"]["base"].get(
        "lora_rename") or None
    have = served_models(base_url)
    if have is None:
        raise ResearchError(f"vLLM at {base_url} is not reachable: start it first (runbook §7f)")
    out: dict[str, Any] = {"l1_sha256": sha, "paths": {}}
    for a, src in (("B0", repo / B0_LORA), ("L1", l1_adapter)):
        path = str(cached_adapter(SERVED[a], src, rename, cache))
        out["paths"][a] = path
        if have.get(SERVED[a]) == path:
            continue
        if SERVED[a] in have:
            _http("POST", f"{base_url.removesuffix('/v1')}/v1/unload_lora_adapter", {"lora_name": SERVED[a]},
                  timeout=60)
        st, txt = _http("POST", f"{base_url.removesuffix('/v1')}/v1/load_lora_adapter",
                        {"lora_name": SERVED[a], "lora_path": path}, timeout=300)
        if st != 200:
            raise ResearchError(f"loading {SERVED[a]} failed ({st}): {txt[:300]} (vLLM needs --enable-lora and "
                                f"VLLM_ALLOW_RUNTIME_LORA_UPDATING=True)")
    have = served_models(base_url) or {}
    out["loaded"] = all(have.get(SERVED[a]) == out["paths"][a] for a in ADAPTERS)
    return out


def _hist_text_factory(ctxs: dict[str, TurnCtx], texts: dict[str, str]) -> Callable[[str, str], str]:
    from .replay46 import history_text, sent_request
    spec = diag.make_model_spec(l1data.MODEL, "http://localhost:8000/v1")
    tools = buyer_tools()
    cache: dict[str, str] = {}

    def f(persona: str, tid: str) -> str:
        if tid not in cache:                     # the history does not depend on the persona
            cache[tid] = history_text(sent_request(ctxs[tid], texts[persona], spec, tools)["messages"])
        return cache[tid]

    return f


def run(*, repo: Path, out_dir: Path, dataset: Path, source: Path, l1_adapter: Path, vllm_cmd: str,
        budget_gpu_h: float, base_url: str = "http://localhost:8000/v1", seed: int = SEED, workers: int = 8,
        runs_dir: Optional[Path] = None, registry_path: Optional[Path] = None, caps_path: Optional[Path] = None,
        gpu_model: Optional[str] = None, startup_min: float = 10.0, resume: bool = False, client: Any = None,
        adapters: Optional[dict[str, Any]] = None, n_boot: int = BOOTSTRAP, heartbeat_s: float = HEARTBEAT_S,
        log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel, tp = load_all(repo, dataset, source, seed)
    pj = out_dir / "precheck.json"
    pre = json.loads(pj.read_text(encoding="utf-8")) if pj.is_file() else None
    if not pre or not pre.get("pass") or pre.get("selection_hash") != sel["hash"]:
        raise ConfigError("refused: precheck.json missing, not passed, or for another selection "
                          "(INVALID until the CPU precheck passes)")
    if not vllm_cmd.strip():
        raise ConfigError("--vllm-cmd is required (recorded in the manifest)")
    runs_dir = runs_dir or out_dir.parent
    mp = out_dir / "manifest.json"
    prior = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else None
    if prior is not None and not resume:
        raise ConfigError(f"{mp} exists; use --resume")
    cfg = build_config(str(l1_adapter), budget_gpu_h=budget_gpu_h, seed=seed)
    plan = diag.gate_launch(cfg, repo_root=repo, runs_dir=runs_dir,
                            registry_path=registry_path or repo / "experiments/frozen_registry.json",
                            caps_path=caps_path or repo / "experiments/lab_caps.yaml", gpu_model=gpu_model,
                            exclude=(RUN_ID,) if prior is not None else (), milestone=MILESTONE)
    texts = persona_texts(repo)
    if adapters is None:
        adapters = register_adapters(base_url, l1_adapter, repo, repo / ".cache" / "adapters")
    if not adapters.get("loaded"):
        raise ResearchError(f"adapters not loaded: {adapters}")
    gp = out_dir / "generations.jsonl"
    gens = _read_jsonl(gp)
    done = {(r["adapter"], r["persona"], r["tid"], r["k"]) for r in gens}
    todo = [t for t in tp["tasks"] if t not in done]
    spent = sum(float(s.get("gpu_h") or 0) for s in (prior or {}).get("sessions", []))
    log(f"R084: {len(todo)} of {tp['unique']} generations to do ({len(done)} present); spent {spent:.3f} GPU-h")
    if todo:
        if client is None:
            from adlmarket.client import ModelClient
            client = ModelClient(api_key="EMPTY", base_url=base_url, timeout=600.0, retry_limit=2, min_interval=0.0)
        specs = {a: diag.make_model_spec(SERVED[a], base_url) for a in ADAPTERS}
        tools = buyer_tools()
        extra = {"kind": "l1_offline_eval", "vllm_cmd": vllm_cmd, "generation_params": GENERATION_PARAMS,
                 "served": SERVED, "adapters": adapters, "planned": tp["per_part"], "unique": tp["unique"]}
        extra_hashes = {"selection": sel["hash"], "l1_safetensors": adapters["l1_sha256"],
                        **{f"persona:{n}": hash_bytes(t.encode("utf-8")) for n, t in texts.items()}}
        mf = diag._DiagManifest(cfg, plan, out_dir, repo_root=repo, gpu_model=gpu_model,
                                startup_s=startup_min * 60.0, prior=prior, extra=extra, extra_hashes=extra_hashes)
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
        status = "completed"
        fh = gp.open("a", encoding="utf-8")

        def work(task: tuple[str, str, str, int]) -> None:
            if aborted[0] or spent + mf.elapsed_h() > budget_gpu_h:
                aborted[0] = aborted[0] or f"cap {budget_gpu_h:g} GPU-h reached"
                return
            a, p, tid, k = task
            mf.note_attempt()
            s = seed_of(p, tid, k, seed)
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
        gens.sort(key=lambda r: (r["adapter"], r["persona"], r["tid"], r["k"]))
        gp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gens), encoding="utf-8")
        mf.write(status="completed", exit_code=0)
        log(f"generation done; gpu_h {mf.elapsed_h():.3f}")
    _write_json(out_dir / "adapters.json", adapters)
    return summarize(repo=repo, out_dir=out_dir, dataset=dataset, source=source, seed=seed, n_boot=n_boot, log=log)


def summarize(*, repo: Path, out_dir: Path, dataset: Path, source: Path, seed: int = SEED,
              n_boot: int = BOOTSTRAP, log: Callable[[str], None] = print) -> dict[str, Any]:
    rows, ctxs, sel, tp = load_all(repo, dataset, source, seed)
    gens = _read_jsonl(out_dir / "generations.jsonl")
    if not gens:
        raise ConfigError(f"{out_dir / 'generations.jsonl'} has no generations")
    want = set(tp["tasks"])
    have = {(r["adapter"], r["persona"], r["tid"], r["k"]) for r in gens}
    if have != want:
        raise ConfigError(f"generations do not match the plan: {len(want - have)} missing, {len(have - want)} extra")
    pj, aj = out_dir / "precheck.json", out_dir / "adapters.json"
    pre = json.loads(pj.read_text(encoding="utf-8")) if pj.is_file() else None
    adapters = json.loads(aj.read_text(encoding="utf-8")) if aj.is_file() else {}
    s = summarize_rows(gens, sel, ctxs, _hist_text_factory(ctxs, persona_texts(repo)), precheck_rep=pre,
                       adapters=adapters, n_boot=n_boot, seed=seed)
    _write_json(out_dir / "summary.json", s)
    (out_dir / "summary.md").write_text(summary_markdown(s), encoding="utf-8")
    log(f"[r084] G-E {s['gate']['verdict']}" + (f": failed {s['gate']['failed']}" if s["gate"]["failed"] else "")
        + f" -> {out_dir / 'summary.md'}")
    return s


# ============================================================================================= CLI ===

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.l1eval", description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("prepare", "precheck", "run", "summarize"))
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--dataset", default=DATASET_DIR)
    ap.add_argument("--source", default=f"runs/{SOURCE_RUN}")
    ap.add_argument("--l1-adapter", default=None, help="R083 adapter dir (e.g. ~/adl_work/sft/R083_buyer_full/adapter)")
    ap.add_argument("--vllm-cmd", default="")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--budget-gpu-h", type=float, default=None, help="required for run; must fit the L1 lab cap")
    ap.add_argument("--vllm-startup-min", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()

    def p(x: str) -> Path:
        return Path(x).expanduser() if Path(x).expanduser().is_absolute() else root / x

    out = root / a.runs_dir / RUN_ID
    kw = {"repo": root, "out_dir": out, "dataset": p(a.dataset), "source": p(a.source)}
    try:
        if a.cmd == "prepare":
            prepare(**kw)
        elif a.cmd == "precheck":
            return 0 if run_precheck(**kw)["pass"] else 2
        elif a.cmd == "summarize":
            summarize(**kw, n_boot=a.bootstrap)
        else:
            if a.budget_gpu_h is None or not a.l1_adapter:
                ap.error("run needs --budget-gpu-h and --l1-adapter")
            from .manifest import detect_gpu
            run(**kw, l1_adapter=p(a.l1_adapter), vllm_cmd=a.vllm_cmd, budget_gpu_h=a.budget_gpu_h,
                base_url=a.base_url, workers=a.workers, runs_dir=root / a.runs_dir, gpu_model=detect_gpu(),
                startup_min=a.vllm_startup_min, resume=a.resume, n_boot=a.bootstrap)
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
