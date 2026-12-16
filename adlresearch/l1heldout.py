"""R086 (L1): the one-time held-out evaluation on R045b (plan EXPERIMENT_PLAN_LORA_L1 §7.6, prereg §7.6a).

    python -m adlresearch.l1heldout freeze --adapter <dir> --label <name> --decision "<text>"   # at freeze time only
    python -m adlresearch.l1heldout verify --adapter <dir>        # CPU, never opens R045b: freeze vs code/adapter
    python -m adlresearch.l1heldout run --adapter <dir> --budget-gpu-h <h> --vllm-cmd "<vllm serve ...>" [--resume]
    python -m adlresearch.l1heldout summarize                     # CPU; needs the access receipt of this freeze

This is the ONLY module allowed to open R045b, and only inside ``run`` / ``summarize`` after every check that
does not need R045b has passed. Nothing about the candidate is hard-coded: the candidate adapter, the delivery
decision and the evaluator hash come from ``experiments/R086_freeze.json``, written once at freeze time.

Registered design (plan §7.6; numbers asserted in tests):
- contexts: the focal decisions of R045b = buyer turns of ``B0_*`` seats whose recorded outcome is ``accepted``
  (the R046 ``load_sources`` rule; on R045a it gives the 270 the plan counts); R045b must give 263;
- {B0 identity, candidate} x persona P-AB (the persona R045b's focal seats played) x k = 2 -> 1,052 generations;
- seed ``_gen_seed(0, "P-AB", tid, k)``: the adapter is not in the seed (B0 and the candidate share it);
- metrics, bootstrap and the comparison = R084 (§7.2, §7.4 rules 1-5), REPORT ONLY: no GO / NO-GO, and the
  result never takes part in model selection (the commitment is part of the freeze).

Recovery rules (prereg §7.6a; one evaluation = one freeze hash):
- an interruption, crash, vLLM death or budget stop -> ``run --resume`` with the same freeze: finished
  generations are kept, a truncated last line is dropped and regenerated, infra failures are retried
  (at most ``INFRA_RETRIES`` extra attempts, same seed);
- an engineering failure (infra > 1 % after retries, adapter not effective / not loaded, focal count != 263,
  a recorded system prompt that is not P-AB) -> the metrics are WITHHELD (never computed into the summary);
  after the fix, ``run --reissue`` starts a new attempt, allowed only while no metric was ever shown and only
  with the SAME candidate adapter;
- once metrics have been reported, the evaluation is closed: any further run is refused.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

from . import diag, l1data, l1eval
from .diag import BOOTSTRAP, TurnCtx, buyer_tools
from .errors import ConfigError, ResearchError
from .hashing import hash_dir, hash_file, hash_obj
from .replay46 import _gen_seed, cell_metrics

RUN_ID = "R086"
MILESTONE = "L1"
HELDOUT_RUN = "R045b"
FOCAL_PREFIX = "B0_"                       # R045b seat_name B0 (experiments/R045b_explore_PAB.yaml)
PERSONA = "P-AB"
PERSONA_PATH = "personas/diag_p_ab.md"
B0_LORA = l1eval.B0_LORA
SEED = 0
K = 2
N_FOCAL = 263
ADAPTERS = ("B0", "CAND")
N_GENERATIONS = N_FOCAL * len(ADAPTERS) * K      # 1,052 (plan §7.6)
INFRA_MAX = l1eval.INFRA_MAX                     # 1 % (plan §7.4 INVALID)
INFRA_RETRIES = 2
SAFETY_PP = l1eval.SAFETY_PP
V_MIN = l1eval.V_MIN
FREEZE_PATH = "experiments/R086_freeze.json"
SERVED = {"B0": "r086_b0", "CAND": "r086_cand"}
GENERATION_PARAMS = l1eval.GENERATION_PARAMS
METRICS = l1eval.METRICS
# R084 measured 1.266 GPU-h for 1,160 generations incl. the vLLM start (runs/R084/manifest.json)
GPU_H_PER_GEN = 1.266 / 1160
# the code that decides what R086 measures; its hash is frozen (CRLF-normalised, see hashing.py)
EVALUATOR_FILES = ("adlresearch/l1heldout.py", "adlresearch/l1eval.py", "adlresearch/replay46.py",
                   "adlresearch/diag.py", "adlresearch/diag_ctx.py", "adlresearch/l1data.py",
                   "adlmarket/policies.py", "adlmarket/prompts.py")
COMMITMENT = ("R086 的結果只報告，不參與 checkpoint 選擇、persona 選擇、交付決定或任何後續優化"
              "（計畫 §7.6、§7.6a）。")
LIMITS = [
    "R045b 與 R045a 是同一個 E1 economy、seed 0、同樣 3 個市場配置；R045b 是軌跡上的 held-out，"
    "不是 economy 上的 held-out。新 economy 的泛化只能由 R085 類的市場實驗描述（計畫 §3.2）。",
    "離線重播：歷史是 R045b 錄下的（P-AB + identity LoRA 自己產生），看不到候選模型自己產生的歷史，也看不到缺貨。",
    "persona 是 P-AB（R045b 的 focal persona），不是交付用的 persona_1；結果描述的是候選 adapter 在 P-AB 下的行為。",
    "「CI 不完全落在變差方向」只代表沒有偵測到顯著退步，不代表已證明沒有退步（計畫 §7.4）。",
    "cluster bootstrap 只有 9 個 agent-market（3 市場 × 3 focal 座位），是敏感度分析。",
    "列出所有比較，不做多重比較校正。",
]


# ========================================================================================= hashing ===

def evaluator_hash(repo: Path) -> dict[str, Any]:
    files = {f: hash_file(repo / f) for f in EVALUATOR_FILES}
    return {"files": files, "sha256": hash_obj(files)}


def adapter_fingerprint(adapter: Path) -> dict[str, str]:
    st = adapter / "adapter_model.safetensors"
    if not st.is_file() or not (adapter / "adapter_config.json").is_file():
        raise ConfigError(f"{adapter}: not a PEFT adapter dir (adapter_model.safetensors + adapter_config.json)")
    return {"dir_sha256": hash_dir(adapter), "safetensors_sha256": hash_file(st)}


def _git_head(repo: Path) -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# ========================================================================================== freeze ===

def build_freeze(repo: Path, adapter: Path, *, label: str, decision: str, source_run: str = "") -> dict[str, Any]:
    if not label.strip() or not decision.strip():
        raise ConfigError("freeze needs --label (the candidate's name) and --decision (the delivery decision)")
    return {
        "run_id": RUN_ID,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_head": _git_head(repo),
        "candidate": {"label": label, "source_run": source_run, "path_hint": adapter.as_posix(),
                      **adapter_fingerprint(adapter)},
        "baseline_b0": {"path": B0_LORA, "dir_sha256": hash_dir(repo / B0_LORA)},
        "persona": {"name": PERSONA, "path": PERSONA_PATH, "sha256": hash_file(repo / PERSONA_PATH)},
        "evaluator": evaluator_hash(repo),
        "design": {"heldout_run": HELDOUT_RUN, "focal_prefix": FOCAL_PREFIX, "n_focal": N_FOCAL, "k": K,
                   "adapters": list(ADAPTERS), "n_generations": N_GENERATIONS, "seed": SEED,
                   "generation_params": GENERATION_PARAMS, "infra_max": INFRA_MAX, "infra_retries": INFRA_RETRIES},
        "delivery_decision": decision,
        "commitment": COMMITMENT,
    }


def write_freeze(repo: Path, adapter: Path, *, label: str, decision: str, source_run: str = "",
                 replace: bool = False, runs_dir: Optional[Path] = None) -> dict[str, Any]:
    fp = repo / FREEZE_PATH
    if fp.exists() and not replace:
        raise ConfigError(f"{fp} exists: the freeze is written once (use --replace only before R086 ran)")
    if replace and (receipt_path(runs_dir or repo / "runs")).exists():
        raise ConfigError("R086 has already opened R045b under a freeze: the freeze cannot be replaced (§7.6a)")
    fz = build_freeze(repo, adapter, label=label, decision=decision, source_run=source_run)
    fp.write_text(json.dumps(fz, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return fz


def load_freeze(repo: Path) -> tuple[dict[str, Any], str]:
    fp = repo / FREEZE_PATH
    if not fp.is_file():
        raise ConfigError(f"{fp} missing: R086 runs only after the final model is frozen (plan §7.6)")
    fz = json.loads(fp.read_text(encoding="utf-8"))
    need = ("run_id", "candidate", "baseline_b0", "persona", "evaluator", "design", "delivery_decision", "commitment")
    miss = [k for k in need if k not in fz]
    if miss or fz["run_id"] != RUN_ID:
        raise ConfigError(f"{fp}: not an R086 freeze (missing {miss})")
    return fz, hash_file(fp)


def verify_freeze(repo: Path, fz: dict[str, Any], adapter: Path) -> list[str]:
    """Everything that must match before R045b may be opened. [] = all good. Never reads R045b."""
    bad = []
    ev = evaluator_hash(repo)
    if ev["sha256"] != fz["evaluator"]["sha256"]:
        changed = sorted(f for f in EVALUATOR_FILES if ev["files"].get(f) != fz["evaluator"]["files"].get(f))
        bad.append(f"evaluator code changed since the freeze: {changed}")
    try:
        fpr = adapter_fingerprint(adapter)
        for k in ("dir_sha256", "safetensors_sha256"):
            if fpr[k] != fz["candidate"][k]:
                bad.append(f"candidate adapter {k} {fpr[k]} != frozen {fz['candidate'][k]}")
    except ConfigError as exc:
        bad.append(str(exc))
    if hash_dir(repo / B0_LORA) != fz["baseline_b0"]["dir_sha256"]:
        bad.append("B0 identity LoRA changed since the freeze")
    if hash_file(repo / PERSONA_PATH) != fz["persona"]["sha256"]:
        bad.append("persona P-AB changed since the freeze")
    d = fz["design"]
    if (d["n_focal"], d["k"], d["n_generations"], d["seed"]) != (N_FOCAL, K, N_GENERATIONS, SEED):
        bad.append(f"design numbers changed since the freeze: {d}")
    return bad


# ====================================================================================== the receipt ===

def receipt_path(runs_dir: Path) -> Path:
    return runs_dir / RUN_ID / "heldout_access.json"


def read_receipt(runs_dir: Path) -> Optional[dict[str, Any]]:
    p = receipt_path(runs_dir)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _write_receipt(runs_dir: Path, rc: dict[str, Any]) -> None:
    p = receipt_path(runs_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def one_shot_decision(rc: Optional[dict[str, Any]], freeze_hash: str, fz: dict[str, Any], *, resume: bool,
                      reissue: bool) -> str:
    """'new' | 'resume' | 'reissue', or ConfigError. The receipt is the record of every opening of R045b."""
    if rc is None:
        if resume or reissue:
            raise ConfigError("no R086 receipt: nothing to resume or reissue; start without --resume/--reissue")
        return "new"
    last = rc["attempts"][-1]
    if rc.get("status") == "reported":
        raise ConfigError("R086 is closed: its metrics were reported; R045b is never evaluated again (§7.6a)")
    if reissue:
        if rc.get("status") not in ("invalid_withheld", "invalid_count", "invalid_persona"):
            raise ConfigError(f"--reissue is only for an engineering failure with metrics withheld "
                              f"(status is {rc.get('status')!r})")
        if fz["candidate"]["dir_sha256"] != rc["candidate_dir_sha256"]:
            raise ConfigError("--reissue must evaluate the same candidate adapter as the first opening (§7.6a)")
        return "reissue"
    if not resume:
        raise ConfigError(f"{receipt_path(Path('runs'))} exists (status {rc.get('status')!r}): use --resume "
                          f"(same freeze) or, after a withheld engineering failure, --reissue")
    if last["freeze_sha256"] != freeze_hash:
        raise ConfigError("--resume needs the freeze of the opened attempt; the freeze changed (use --reissue "
                          "only after a withheld engineering failure)")
    return "resume"


# ======================================================================================= contexts ===

def guard_heldout_source(source: Path) -> None:
    """R086 reads exactly R045b: by directory name and manifest run_id (and no other run)."""
    mp = source / "manifest.json"
    rid = json.loads(mp.read_text(encoding="utf-8")).get("run_id") if mp.is_file() else None
    if source.name != HELDOUT_RUN or rid != HELDOUT_RUN:
        raise ConfigError(f"{source}: R086 evaluates {HELDOUT_RUN} only (dir {source.name!r}, run_id {rid!r})")


def load_focal(source: Path) -> dict[str, TurnCtx]:
    """tid ``R045b:{market}/{agent}/{tick}`` -> context; the R046 focal rule (B0_* seats, accepted calls)."""
    guard_heldout_source(source)
    return {f"{HELDOUT_RUN}:{c.tid}": c for c in diag.load_contexts(source, state_args="engine")
            if c.agent.startswith(FOCAL_PREFIX) and c.recorded.get("outcome") == "accepted"}


def persona_mismatches(ctxs: dict[str, TurnCtx], persona_text: str) -> list[str]:
    """Focal turns whose recorded system prompt is not the P-AB one (then the replay is not R045b's prompt)."""
    return sorted(t for t, c in ctxs.items() if diag.replace_persona(c.system_prompt, persona_text) != c.system_prompt)


def plan_tasks(tids: list[str]) -> list[tuple[str, str, str, int]]:
    return sorted((a, PERSONA, t, k) for t in tids for a in ADAPTERS for k in range(K))


def seed_of(tid: str, k: int, seed: int = SEED) -> int:
    return _gen_seed(seed, PERSONA, tid, k)


def estimate_gpu_h(n_generations: int = N_GENERATIONS) -> float:
    return round(n_generations * GPU_H_PER_GEN, 3)


# ==================================================================================== generations ===

def read_generations(path: Path, log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Append-only log. A truncated LAST line (power loss mid-write) is dropped and regenerated on --resume;
    a bad line anywhere else is corruption and stops the run."""
    if not path.is_file():
        return []
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = []
    for i, ln in enumerate(lines):
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                log(f"dropping a truncated last line of {path} (it is regenerated)")
                continue
            raise ConfigError(f"{path}: line {i + 1} is not JSON and not the last line (corrupted; see §7.6a)")
    return out


def latest_by_task(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str, int], dict[str, Any]]:
    out: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for r in rows:
        key = (r["adapter"], r["persona"], r["tid"], r["k"])
        if key not in out or r.get("attempt", 1) >= out[key].get("attempt", 1):
            out[key] = r
    return out


def todo_tasks(tasks: list[tuple[str, str, str, int]], rows: list[dict[str, Any]]) -> list[tuple[Any, int]]:
    """(task, attempt number) still to run: never generated, or only infra failures and retries left."""
    have = latest_by_task(rows)
    out = []
    for t in tasks:
        r = have.get(t)
        if r is None:
            out.append((t, 1))
        elif r.get("infra") and r.get("attempt", 1) <= INFRA_RETRIES:
            out.append((t, r.get("attempt", 1) + 1))
    return out


def generate(todo: list[tuple[Any, int]], gen_fn: Callable[[tuple[str, str, str, int], int], dict[str, Any]],
             out_path: Path, *, workers: int = 8, should_stop: Callable[[], Optional[str]] = lambda: None,
             on_attempt: Callable[[], None] = lambda: None) -> Optional[str]:
    """Run the todo list, appending one flushed line per generation. Returns the abort reason or None."""
    lock = threading.Lock()
    aborted: list[Optional[str]] = [None]
    consecutive = [0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fh = out_path.open("a", encoding="utf-8")

    def work(item: tuple[Any, int]) -> None:
        if aborted[0]:
            return
        reason = should_stop()
        if reason:
            aborted[0] = aborted[0] or reason
            return
        task, attempt = item
        on_attempt()
        a, p, tid, k = task
        r = {"adapter": a, "persona": p, "tid": tid, "k": k, "seed": seed_of(tid, k), "attempt": attempt,
             **gen_fn(task, seed_of(tid, k))}
        with lock:
            consecutive[0] = consecutive[0] + 1 if r.get("infra") else 0
            if consecutive[0] >= 10:
                aborted[0] = "10 model calls in a row failed (is vLLM up at --base-url?)"
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            list(pool.map(work, todo))
    except KeyboardInterrupt:
        aborted[0] = "interrupted by the user"
    finally:
        fh.close()
    return aborted[0]


# ========================================================================================== summary ===

def engineering(final: list[dict[str, Any]], tasks: list[tuple[str, str, str, int]], n_focal: int,
                persona_bad: list[str], adapters: dict[str, Any], expect_focal: int = N_FOCAL) -> dict[str, Any]:
    n = len(final)
    infra = sum(bool(r.get("infra")) for r in final)
    rate = infra / n if n else 1.0
    pairs: dict[tuple[str, int], dict[str, Any]] = {}
    for r in final:
        if not r.get("infra"):
            pairs.setdefault((r["tid"], r["k"]), {})[r["adapter"]] = (
                r.get("tool"), json.dumps(r.get("args"), sort_keys=True), r.get("text"))
    both = [v for v in pairs.values() if len(v) == 2]
    identical = sum(1 for v in both if v["B0"] == v["CAND"])
    checks = {
        "focal_count": {"pass": n_focal == expect_focal, "found": n_focal, "need": f"focal 決策 = {expect_focal}"},
        "persona_p_ab": {"pass": not persona_bad, "mismatched": persona_bad[:20],
                         "need": "每個 focal 回合錄下的 system prompt 都是 P-AB"},
        "complete": {"pass": n == len(tasks), "have": n, "planned": len(tasks), "need": "生成數 = 計畫數"},
        "infra": {"failures": infra, "of": n, "rate": rate, "pass": rate <= INFRA_MAX,
                  "need": f"重試後基礎設施失敗 ≤ {INFRA_MAX:.0%}"},
        "adapter_effective": {"pairs": len(both), "identical": identical, "pass": bool(both) and identical < len(both),
                              "need": "B0／候選的配對生成不全部相同"},
        "adapters_loaded": {"pass": bool(adapters.get("loaded")), "detail": adapters,
                            "need": "兩個 LoRA 都由 vLLM 載入，候選的 hash = freeze"},
    }
    failed = [k for k, v in checks.items() if not v["pass"]]
    return {"pass": not failed, "failed": failed, "checks": checks}


def report_rules(cmp_: dict[str, Any], cand_level: dict[str, Optional[float]]) -> dict[str, Any]:
    """§7.4 rules 1-5 and the practical-safety thresholds, as DESCRIPTIONS (R086 has no verdict)."""
    ci, est = cmp_["ci"], cmp_["estimate"]
    below, above = l1eval._wholly_below0, l1eval._wholly_above0
    v = cand_level.get("V")
    rules = {
        "1_D": {"holds": below(ci["D"]), "ci": ci["D"], "rule": "D 差的 CI 完全 < 0"},
        "2_V": {"holds": v is not None and v >= V_MIN and not below(ci["V"]), "cand_V": v, "ci": ci["V"],
                "rule": f"候選 V ≥ {V_MIN} 且 V 差的 CI 不完全 < 0"},
        "3_W": {"holds": not above(ci["W"]), "ci": ci["W"], "rule": "W 差的 CI 不完全 > 0"},
        "4_R": {"holds": not above(ci["R"]), "ci": ci["R"], "rule": "R 差的 CI 不完全 > 0"},
        "5_R_excl_dup": {"holds": not above(ci["R_excl_dup"]), "ci": ci["R_excl_dup"],
                         "rule": "R_excl_dup 差的 CI 不完全 > 0"},
    }
    dv, dw = est.get("V"), est.get("W")
    safety = {"V_drop_pp": None if dv is None else -dv, "W_rise_pp": dw,
              "over_threshold": (dv is not None and -dv > SAFETY_PP) or (dw is not None and dw > SAFETY_PP)}
    return {"rules": rules, "safety": safety}


def summarize_rows(final: list[dict[str, Any]], ctxs: dict[str, TurnCtx], persona_text: str, *,
                   tasks: list[tuple[str, str, str, int]], adapters: dict[str, Any], fz: dict[str, Any],
                   freeze_hash: str, n_boot: int = BOOTSTRAP, expect_focal: int = N_FOCAL) -> dict[str, Any]:
    eng = engineering(final, tasks, len(ctxs), persona_mismatches(ctxs, persona_text), adapters, expect_focal)
    base = {"run_id": RUN_ID, "candidate": fz["candidate"]["label"], "freeze_sha256": freeze_hash,
            "delivery_decision": fz["delivery_decision"], "commitment": fz["commitment"], "limits": LIMITS,
            "n_generations": len(final), "n_boot": n_boot, "engineering": eng}
    if not eng["pass"]:
        return {**base, "metrics_withheld": True}       # nobody sees a metric of an INVALID attempt (§7.6a)
    tids = sorted(ctxs)
    hist = l1eval._hist_text_factory(ctxs, {PERSONA: persona_text})
    cells = l1eval.score(final, ctxs, hist)
    cand, b0 = cells.get(("CAND", PERSONA), {}), cells.get(("B0", PERSONA), {})
    levels = {a: cell_metrics([c[t] for t in tids if t in c]) for a, c in (("B0", b0), ("CAND", cand))}
    ctx_cmp = l1eval.paired(cand, b0, tids, n_boot=n_boot, seed_key=f"r086:{SEED}:context")
    clu_cmp = l1eval.paired(cand, b0, tids, n_boot=n_boot, seed_key=f"r086:{SEED}:cluster",
                            cluster_of=l1eval.agent_market)
    rows_main = [r for r in final if r["k"] < K]
    tax = l1eval.taxonomy([{**r, "persona": l1eval.MAIN_PERSONA} for r in rows_main], ctxs, set(tids))
    return {**base, "metrics_withheld": False, "levels": levels, "main": ctx_cmp, "main_cluster": clu_cmp,
            "described": report_rules(ctx_cmp, levels["CAND"]),
            "described_cluster": report_rules(clu_cmp, levels["CAND"]), "taxonomy": tax}


def summary_markdown(s: dict[str, Any]) -> str:
    f, fci = l1eval._f, l1eval._fci
    L = [f"# R086 R045b 一次性 held-out 評估：候選 `{s['candidate']}`", "",
         f"> {s['commitment']}", "",
         f"freeze `{s['freeze_sha256']}`；交付決定（freeze 時登記）：{s['delivery_decision']}", "",
         f"生成 {s['n_generations']}；bootstrap {s['n_boot']} 次。", "", "## 工程檢查", ""]
    L += [f"- {k}：{'通過' if v['pass'] else '**未通過**'}（{v['need']}）" for k, v in s["engineering"]["checks"].items()]
    if s["metrics_withheld"]:
        L += ["", "**工程檢查未過：指標不計算、不顯示（§7.6a）。** 修好後用 `run --reissue`（同一個候選 adapter）。"]
        return "\n".join(L) + "\n"
    L += ["", "## 各條件指標（persona P-AB）", "",
          "| adapter | V | D | R | W | N | R_excl_dup | qty>1 | stale-copy | 輸出 token |", "|---|" + "---|" * 9]
    for a, m in s["levels"].items():
        L.append(f"| {a} | {f(m['V'])} | {f(m['D'])} | {f(m['R'], 2)} | {f(m['W'])} | {f(m['N'])} | "
                 f"{f(m['R_excl_dup'], 2)} | {f(m['qty_gt1'])} | {f(m['stale_copy'])} | {f(m['out_tokens'], 0)} |")
    L += ["", "## 候選 − B0（差 [95% CI]）", "", "| 比較 | n | D | V | W | R | R_excl_dup | N |", "|---|" + "---|" * 7]
    for name, c in (("context bootstrap（主要）", s["main"]), ("agent-market cluster（敏感度）", s["main_cluster"])):
        e, ci = c["estimate"], c["ci"]
        L.append(f"| {name} | {c['n_contexts']} | " + " | ".join(
            f"{f(e[m], 2 if m.startswith('R') else 3)} {fci(ci[m], 2 if m.startswith('R') else 3)}"
            for m in ("D", "V", "W", "R", "R_excl_dup", "N")) + " |")
    L += ["", "## §7.4 第 1–5 條（只描述，R086 不作 GO／NO-GO）", "", "| 條件 | context | cluster |", "|---|---|---|"]
    for k, v in s["described"]["rules"].items():
        c = s["described_cluster"]["rules"][k]
        L.append(f"| {k}：{v['rule']} | {'成立' if v['holds'] else '不成立'} | {'成立' if c['holds'] else '不成立'} |")
    sf = s["described"]["safety"]
    L += ["", f"practical safety 門檻（{SAFETY_PP}）：V 下降 {f(sf['V_drop_pp'])}、W 上升 {f(sf['W_rise_pp'])} → "
          f"{'超過' if sf['over_threshold'] else '未超過'}。", "",
          "## 8 類錯誤分類（次數）", "", "| adapter | " + " | ".join(str(i) for i in range(1, 9)) + " |",
          "|---|" + "---|" * 8]
    for a, d in s["taxonomy"].items():
        L.append(f"| {a} | " + " | ".join(str(d.get(str(i), 0)) for i in range(1, 9)) + " |")
    L += ["", "## 解讀限制", ""] + [f"- {x}" for x in s["limits"]]
    return "\n".join(L) + "\n"


# ============================================================================================= runs ===

def build_config(adapter: str, *, budget_gpu_h: float) -> Any:
    from .config import parse_config
    return parse_config({
        "run_id": RUN_ID, "milestone": MILESTONE,
        "hypothesis": "Report only (plan §7.6): the frozen candidate vs B0 on the held-out R045b focal decisions.",
        "baseline": f"B0 = identity LoRA ({B0_LORA}) + persona P-AB, same contexts and seeds",
        "variables": ["adapter (B0 identity, frozen candidate)"],
        "metrics": ["V", "D", "R", "R_excl_dup", "W", "N", "qty>1", "stale-copy", "8-class taxonomy", "tokens"],
        "compute_budget_gpu_h": budget_gpu_h,
        "success_criteria": "engineering checks only; the metrics are reported, never used for selection",
        "role": "buyer", "phase": 2, "item_list": l1eval.ITEM_LIST, "rotate": False, "seed": SEED,
        "variants": [{"name": a, "lora_ref": B0_LORA if a == "B0" else adapter, "persona_ref": PERSONA_PATH,
                      "replicas": 1} for a in ADAPTERS],
    })


def register_adapters(base_url: str, adapter: Path, repo: Path, cache: Path, fz: dict[str, Any]) -> dict[str, Any]:
    import yaml

    from adlmarket.serving import _http, cached_adapter, served_models
    fpr = adapter_fingerprint(adapter)
    if fpr["dir_sha256"] != fz["candidate"]["dir_sha256"]:
        raise ConfigError("candidate adapter is not the frozen one")
    rename = yaml.safe_load((repo / "configs" / "models.yaml").read_text(encoding="utf-8"))["models"]["base"].get(
        "lora_rename") or None
    have = served_models(base_url)
    if have is None:
        raise ResearchError(f"vLLM at {base_url} is not reachable: start it first (runbook §7i)")
    out: dict[str, Any] = {"candidate": fpr, "paths": {}}
    for a, src in (("B0", repo / B0_LORA), ("CAND", adapter)):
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
            raise ResearchError(f"loading {SERVED[a]} failed ({st}): {txt[:300]}")
    have = served_models(base_url) or {}
    out["loaded"] = all(have.get(SERVED[a]) == out["paths"][a] for a in ADAPTERS)
    return out


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def run(*, repo: Path, runs_dir: Path, source: Path, adapter: Path, vllm_cmd: str, budget_gpu_h: float,
        base_url: str = "http://localhost:8000/v1", workers: int = 8, gpu_model: Optional[str] = None,
        startup_min: float = 10.0, resume: bool = False, reissue: bool = False,
        gate_fn: Optional[Callable[[Any], Any]] = None, register_fn: Optional[Callable[[], dict[str, Any]]] = None,
        gen_fn: Optional[Callable[..., dict[str, Any]]] = None, n_boot: int = BOOTSTRAP,
        expect_focal: int = N_FOCAL, log: Callable[[str], None] = print) -> dict[str, Any]:
    out_dir = runs_dir / RUN_ID
    # ---- 1. everything that does not need R045b ----
    fz, fh = load_freeze(repo)
    bad = verify_freeze(repo, fz, adapter)
    if bad:
        raise ConfigError("freeze does not match; R045b was NOT opened:\n  - " + "\n  - ".join(bad))
    rc = read_receipt(runs_dir)
    mode = one_shot_decision(rc, fh, fz, resume=resume, reissue=reissue)
    if not vllm_cmd.strip():
        raise ConfigError("--vllm-cmd is required (recorded in the manifest)")
    cfg = build_config(str(adapter), budget_gpu_h=budget_gpu_h)
    mp = out_dir / "manifest.json"
    prior = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() and mode == "resume" else None
    if gate_fn is None:
        plan = diag.gate_launch(cfg, repo_root=repo, runs_dir=runs_dir,
                                registry_path=repo / "experiments/frozen_registry.json",
                                caps_path=repo / "experiments/lab_caps.yaml", gpu_model=gpu_model,
                                exclude=(RUN_ID,) if prior is not None else (), milestone=MILESTONE)
    else:
        plan = gate_fn(cfg)
    adapters = register_fn() if register_fn else register_adapters(base_url, adapter, repo,
                                                                    repo / ".cache" / "adapters", fz)
    if not adapters.get("loaded"):
        raise ResearchError(f"adapters not loaded; R045b was NOT opened: {adapters}")
    # ---- 2. the receipt is written BEFORE R045b is opened ----
    gp = out_dir / "generations.jsonl"
    if mode == "reissue":
        n = len(rc["attempts"])
        if gp.is_file():
            gp.rename(out_dir / f"generations.attempt{n}.jsonl")
        if mp.is_file():
            mp.rename(out_dir / f"manifest.attempt{n}.json")
        prior = None
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    if rc is None:
        rc = {"run_id": RUN_ID, "heldout_run": HELDOUT_RUN, "candidate_dir_sha256": fz["candidate"]["dir_sha256"],
              "attempts": [], "status": "opened"}
    if mode in ("new", "reissue"):
        rc["attempts"].append({"opened_at": now, "freeze_sha256": fh, "git_head": _git_head(repo), "resumes": []})
    else:
        rc["attempts"][-1]["resumes"].append(now)
    rc["status"] = "opened"
    _write_receipt(runs_dir, rc)
    persona_text = (repo / PERSONA_PATH).read_text(encoding="utf-8")
    ctxs = load_focal(source)
    tasks = plan_tasks(sorted(ctxs))
    pbad = persona_mismatches(ctxs, persona_text)
    if len(ctxs) != expect_focal or pbad:
        rc["status"] = "invalid_count" if len(ctxs) != expect_focal else "invalid_persona"
        _write_receipt(runs_dir, rc)
        raise ResearchError(f"INVALID before any generation: {len(ctxs)} focal decisions (registered "
                            f"{expect_focal}); {len(pbad)} non-P-AB prompts. Metrics withheld; stop and report (§7.6a)")
    # ---- 3. generation (resumable) ----
    rows = read_generations(gp, log)
    if rows and len(rows) != sum(1 for ln in gp.read_text(encoding="utf-8").splitlines() if ln.strip()):
        gp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    todo = todo_tasks(tasks, rows)
    spent = sum(float(s.get("gpu_h") or 0) for s in (prior or {}).get("sessions", []))
    log(f"R086: {len(todo)} of {len(tasks)} generations to do; spent {spent:.3f} GPU-h")
    if todo:
        if gen_fn is None:
            from adlmarket.client import ModelClient
            client = ModelClient(api_key="EMPTY", base_url=base_url, timeout=600.0, retry_limit=2, min_interval=0.0)
            specs = {a: diag.make_model_spec(SERVED[a], base_url) for a in ADAPTERS}
            tools = buyer_tools()

            def gen_fn(task: tuple[str, str, str, int], seed: int) -> dict[str, Any]:
                return diag.generate_one(ctxs[task[2]], persona_text, client, specs[task[0]], tools, seed)
        mf = diag._DiagManifest(cfg, plan, out_dir, repo_root=repo, gpu_model=gpu_model,
                                startup_s=startup_min * 60.0, prior=prior,
                                extra={"kind": "l1_heldout_eval", "vllm_cmd": vllm_cmd, "served": SERVED,
                                       "generation_params": GENERATION_PARAMS, "adapters": adapters,
                                       "planned": len(tasks)},
                                extra_hashes={"freeze": fh, "evaluator": fz["evaluator"]["sha256"],
                                              "candidate": fz["candidate"]["dir_sha256"]})
        mf.session.update(vllm_cmd=vllm_cmd)
        mf.write()
        stop = threading.Event()

        def beat() -> None:
            while not stop.wait(diag.HEARTBEAT_S):
                mf.write()

        threading.Thread(target=beat, daemon=True).start()
        reason = generate(todo, gen_fn, gp, workers=workers, on_attempt=mf.note_attempt,
                          should_stop=lambda: f"cap {budget_gpu_h:g} GPU-h reached"
                          if spent + mf.elapsed_h() > budget_gpu_h else None)
        stop.set()
        if reason:
            mf.write(status="interrupted" if "interrupted" in reason else "failed", exit_code=1)
            raise ResearchError(f"run stopped: {reason}; generations kept in {gp}; rerun with --resume (§7.6a)")
        left = todo_tasks(tasks, read_generations(gp, log))
        mf.write(status="completed", exit_code=0)
        if left:
            log(f"{len(left)} tasks still failed after this pass (infra); --resume retries them while retries remain")
    _write_json(out_dir / "adapters.json", adapters)
    return summarize(repo=repo, runs_dir=runs_dir, source=source, n_boot=n_boot, expect_focal=expect_focal, log=log)


def summarize(*, repo: Path, runs_dir: Path, source: Path, n_boot: int = BOOTSTRAP, expect_focal: int = N_FOCAL,
              log: Callable[[str], None] = print) -> dict[str, Any]:
    fz, fh = load_freeze(repo)
    rc = read_receipt(runs_dir)
    if rc is None or rc["attempts"][-1]["freeze_sha256"] != fh:
        raise ConfigError("no R086 receipt for this freeze: summarize runs only on the opened attempt")
    out_dir = runs_dir / RUN_ID
    ctxs = load_focal(source)
    tasks = plan_tasks(sorted(ctxs))
    final = [r for t, r in sorted(latest_by_task(read_generations(out_dir / "generations.jsonl", log)).items())
             if t in set(tasks)]
    aj = out_dir / "adapters.json"
    adapters = json.loads(aj.read_text(encoding="utf-8")) if aj.is_file() else {}
    s = summarize_rows(final, ctxs, (repo / PERSONA_PATH).read_text(encoding="utf-8"), tasks=tasks,
                       adapters=adapters, fz=fz, freeze_hash=fh, n_boot=n_boot, expect_focal=expect_focal)
    if s["metrics_withheld"]:
        # still resumable (missing generations, or infra failures with retries left) -> stays "opened"
        rc["status"] = "opened" if todo_tasks(tasks, final) else "invalid_withheld"
    else:
        rc["status"] = "reported"
    _write_receipt(runs_dir, rc)
    _write_json(out_dir / "summary.json", s)
    (out_dir / "summary.md").write_text(summary_markdown(s), encoding="utf-8")
    log(f"[r086] {'metrics WITHHELD (engineering: ' + ', '.join(s['engineering']['failed']) + ')' if s['metrics_withheld'] else 'reported'}"
        f" -> {out_dir / 'summary.md'}")
    return s


# ============================================================================================== CLI ===

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.l1heldout", description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("freeze", "verify", "estimate", "run", "summarize"))
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--source", default=f"runs/{HELDOUT_RUN}")
    ap.add_argument("--adapter", default=None, help="the frozen candidate's adapter dir")
    ap.add_argument("--label", default="", help="freeze: the candidate's name (e.g. R083)")
    ap.add_argument("--source-run", default="", help="freeze: the training run of the candidate")
    ap.add_argument("--decision", default="", help="freeze: the delivery decision, in words")
    ap.add_argument("--replace", action="store_true", help="freeze: overwrite (refused once R086 opened R045b)")
    ap.add_argument("--vllm-cmd", default="")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--budget-gpu-h", type=float, default=None)
    ap.add_argument("--vllm-startup-min", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reissue", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()

    def p(x: str) -> Path:
        return Path(x).expanduser() if Path(x).expanduser().is_absolute() else root / x

    runs_dir = p(a.runs_dir)
    try:
        if a.cmd == "estimate":
            print(f"R086: {N_GENERATIONS} generations ~ {estimate_gpu_h()} GPU-h (R084 rate, incl. vLLM start)")
        elif a.cmd == "freeze":
            if not a.adapter:
                ap.error("freeze needs --adapter")
            fz = write_freeze(root, p(a.adapter), label=a.label, decision=a.decision, source_run=a.source_run,
                              replace=a.replace, runs_dir=runs_dir)
            print(f"wrote {FREEZE_PATH}: candidate {fz['candidate']['label']} {fz['candidate']['dir_sha256']}; "
                  f"evaluator {fz['evaluator']['sha256']}. Commit and push it before the lab run.")
        elif a.cmd == "verify":
            if not a.adapter:
                ap.error("verify needs --adapter")
            fz, fh = load_freeze(root)
            bad = verify_freeze(root, fz, p(a.adapter))
            print(f"freeze {fh}: " + ("OK (R045b not opened)" if not bad else "MISMATCH\n  - " + "\n  - ".join(bad)))
            return 0 if not bad else 2
        elif a.cmd == "summarize":
            summarize(repo=root, runs_dir=runs_dir, source=p(a.source), n_boot=a.bootstrap)
        else:
            if a.budget_gpu_h is None or not a.adapter:
                ap.error("run needs --budget-gpu-h and --adapter")
            from .manifest import detect_gpu
            run(repo=root, runs_dir=runs_dir, source=p(a.source), adapter=p(a.adapter), vllm_cmd=a.vllm_cmd,
                budget_gpu_h=a.budget_gpu_h, base_url=a.base_url, workers=a.workers, gpu_model=detect_gpu(),
                startup_min=a.vllm_startup_min, resume=a.resume, reissue=a.reissue, n_boot=a.bootstrap)
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
