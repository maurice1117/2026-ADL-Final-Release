"""R082 Gate 2 (EXPERIMENT_PLAN_LORA_L1 §6.2, ticket 03 B): engineering compatibility checks G1-G11.

    cd training
    python -m sft.gate2_l1 --samples-dir ../runs/R081 --model-dir ~/adl_cache/model/Qwen3.5-4B \
        --config configs/sft_l1.json --out ../runs/R082 --work-dir ~/adl_work/R082

Every check ends PASS or INVALID (an engineering problem) with its numbers; any INVALID makes the
whole gate INVALID (exit 1).  PASS / INVALID say nothing about whether L1 works: they only decide
whether R083 may start.  Nothing here trains the real model: a 20-step smoke run gives the adapter
the vLLM checks need.

The GPU work runs in three phases so that the GPU is empty between them:
  hf1   (child process) G1 params, G7a, G3 memory, G6 smoke (20 steps, checkpoint at step 2),
        smoke adapter export, G7b, G4 gradient accumulation
  vllm  (this process drives `vllm serve` with the graded settings of configs/models.yaml)
        G8 base vs smoke adapter, G9 one sub-adapter per module group, G11 tool-call parsing,
        and the greedy outputs G10 needs
  hf2   (child process: a NEW process, as G5 requires) G5 resume from the step-2 checkpoint,
        G10 HF teacher forcing on the vLLM outputs
G2 (adapter structure) and the verdict are CPU work in this process.  Outputs in --out:
gate2.json, gate2.md, train_log.jsonl (smoke), smoke_adapter/, hf1.json, vllm.json, hf2.json.
--phases re-runs only the listed phases and reuses the JSON of the others.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# ------------------------------------------------------------------ fixed settings ---
N_PROMPTS = 8                       # G7-G11 prompts: the first 8 of the fixed 60-sample val subset
SMOKE_STEPS = 20                    # G6
CKPT_STEP = 2                       # G5: save after step 2, resume runs step 3
N_LONGEST = 3                       # G3
MEM_LIMIT_GIB = 23.0                # G3; GiB (2**30), the unit train.py's peak_gb uses
RESERVE_MARGIN_GIB = 0.25           # G3: peak reserved must stay this far below the device budget
HF1_CHECKS = ("G1", "G3", "G4", "G6", "G7")   # --scope hf1 (R082b recheck): checks phase hf1 can decide
REL_TOL = 2e-2                      # G4, G5 (the ce-check tolerance)
AGREEMENT_MIN = 0.95                # G10 (user-confirmed engineering tolerance, 2026-12-12)
TOP_LOGPROBS = 20                   # G8 / G9 first-token distribution
GEN_MAX_TOKENS = 2048               # G10 / G11 greedy generation
EXPECTED_GROUPS = {"full_attn": (8, 4), "linear_attn": (24, 3), "mlp": (32, 3)}   # layers x modules
EXPECTED_RANK = 16
FORBIDDEN = ("visual", "vision", "embed", "lm_head")
GROUPS = ("full_attn", "linear_attn", "mlp")
# plan §14.1 (R084-R086 are inference; G6 does not measure them, so they are carried over)
PLAN_ESTIMATE = {"R082": 0.5, "R083": 3.2, "R084": 1.5, "R085": 1.8, "R086": 1.2}
L1_CAP_GPU_H, L1_STOP_GPU_H = 10.0, 9.0
VAL_EVALS = 3                       # step 0, midpoint, last step
OOM_ALTERNATIVES = [
    "確認 fla／causal-conv1d 快速路徑有啟用（hf1.json 的 kernels）",
    "調整 CE 分塊大小（ce_chunk；不改變數值）",
    "activation offloading",
    "batch 只放 1 筆、全層 gradient checkpointing（現行設定已是如此，確認有生效）",
    "會改變訓練數值的方案（例如 8-bit optimizer）需另外核准；不自動降低 max_len",
]
KEY_RE = re.compile(r"(?:^|\.)model\.(?:language_model\.)?layers\.(\d+)\.(.+)\.lora_([AB])(?:\.[^.]+)?\.weight$")


# ------------------------------------------------------------------ pure logic (tested) ---

def module_group(name: str) -> str:
    if ".linear_attn." in name:
        return "linear_attn"
    if ".self_attn." in name:
        return "full_attn"
    if ".mlp." in name:
        return "mlp"
    return "other"


def adapter_structure(keys, config: dict) -> dict:
    """G2 numbers from safetensors keys (+ adapter_config): modules per group, layers per group."""
    mods: dict[str, set] = {}
    for k in keys:
        m = KEY_RE.search(k)
        if not m:
            continue
        mods.setdefault(f"{m.group(1)}.{m.group(2)}", set()).add(m.group(3))
    complete = {n for n, ab in mods.items() if ab == {"A", "B"}}
    by_group: dict[str, int] = {}
    layers: dict[str, set] = {}
    for n in complete:
        g = module_group("." + n.split(".", 1)[1] + ".")
        by_group[g] = by_group.get(g, 0) + 1
        layers.setdefault(g, set()).add(int(n.split(".", 1)[0]))
    return {"n_modules": len(complete), "incomplete": sorted(set(mods) - complete),
            "modules_by_group": by_group, "layers_by_group": {g: len(v) for g, v in layers.items()},
            "unnamed_keys": [k for k in keys if not KEY_RE.search(k)][:5],
            "forbidden_keys": [k for k in keys if any(f in k.lower() for f in FORBIDDEN)][:5],
            "r_config": config.get("r")}


def split_adapter_state(state: dict, keep_group: str, zeros_like=None) -> dict:
    """G9 sub-adapter: every lora_B outside `keep_group` set to zero (lora_A kept as is), so the
    adapter only changes the modules of that group."""
    if keep_group not in GROUPS:
        raise ValueError(f"unknown group {keep_group!r}")
    if zeros_like is None:
        import torch
        zeros_like = torch.zeros_like
    out = {}
    for k, v in state.items():
        zero = "lora_B" in k and module_group(k) != keep_group
        out[k] = zeros_like(v) if zero else v
    return out


def first_token_delta(a: dict, b: dict) -> float:
    """Distance between two top-k first-token distributions {token_id: logprob}: inf if the greedy
    (top-1) token differs or the top-k lists share no token, else the largest |logprob difference|
    over the shared tokens (a near-tie at rank k may swap membership without meaning anything)."""
    if not a or not b:
        return math.inf
    if max(a, key=a.get) != max(b, key=b.get):
        return math.inf
    shared = set(a) & set(b)
    return max(abs(a[t] - b[t]) for t in shared) if shared else math.inf


def count_differ(base: list, other: list, noise_floor: float) -> int:
    """Prompts whose first-token distribution moves by more than the base-vs-base noise floor."""
    return sum(first_token_delta(x, y) > noise_floor for x, y in zip(base, other))


def noise_floor(base1: list, base2: list) -> float:
    return max((first_token_delta(x, y) for x, y in zip(base1, base2)), default=math.inf)


def agreement(per_prompt: list) -> dict:
    """G10: per_prompt = [{"vllm_ids": [...], "hf_argmax": [...], "vllm_logprobs": [...],
    "hf_logprobs": [...]}]; agreement = fraction of vLLM greedy tokens that are also the HF argmax."""
    match = total = 0
    max_diff = 0.0
    for p in per_prompt:
        v, h = p["vllm_ids"], p["hf_argmax"]
        if len(v) != len(h):
            raise ValueError("vllm_ids and hf_argmax differ in length")
        match += sum(int(x == y) for x, y in zip(v, h))
        total += len(v)
        for x, y in zip(p.get("vllm_logprobs") or [], p.get("hf_logprobs") or []):
            if x is not None and y is not None:
                max_diff = max(max_diff, abs(x - y))
    return {"tokens": total, "matches": match, "rate": match / total if total else 0.0,
            "max_logprob_diff": max_diff}


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(1e-12, abs(b))


def parse_token_id(tok: str) -> int:
    """vLLM `return_tokens_as_token_ids` token text 'token_id:123' -> 123."""
    if not isinstance(tok, str) or not tok.startswith("token_id:"):
        raise ValueError(f"not a token-id token: {tok!r} (is return_tokens_as_token_ids supported?)")
    return int(tok.split(":", 1)[1])


def top_logprob_dict(entry: dict) -> dict:
    return {parse_token_id(t["token"]): float(t["logprob"]) for t in entry.get("top_logprobs") or []}


def serve_argv(serving: dict, model_path: str, port: int, vllm: str = "vllm") -> list[str]:
    """`vllm serve` argv with the graded settings (configs/models.yaml serving.base)."""
    return [vllm, "serve", str(model_path), "--served-model-name", "base",
            "--host", "127.0.0.1", "--port", str(port),
            "--enable-lora", "--max-lora-rank", str(serving["max_lora_rank"]),
            "--max-loras", str(serving["max_loras"]), "--max-cpu-loras", str(serving["max_cpu_loras"]),
            "--gpu-memory-utilization", str(serving["gpu_memory_utilization"]),
            "--max-model-len", str(serving["max_model_len"]),
            "--enable-auto-tool-choice", "--tool-call-parser", str(serving["tool_call_parser"]),
            *[str(x) for x in serving.get("extra_args") or []]]


def reestimate_gpu_h(*, train_tokens: int, train_tok_s: float | None, val_tokens: int,
                     fwd_tok_s: float | None, r082_h: float | None = None,
                     n_val_evals: int = VAL_EVALS) -> dict:
    """R083 = train tokens / measured train tok/s + n_val_evals x val-subset tokens / measured
    forward tok/s.  R084-R086 are inference and keep the plan's values (G6 does not measure them)."""
    est = dict(PLAN_ESTIMATE)
    basis = {k: "計畫 §14.1（G6 不量測推論吞吐，沿用）" for k in ("R084", "R085", "R086")}
    if r082_h is not None:
        est["R082"], basis["R082"] = round(r082_h, 3), "gate2_l1 實測牆鐘（不含 download）"
    else:
        basis["R082"] = "計畫估計（未量測）"
    if train_tok_s and fwd_tok_s:
        train_h = train_tokens / train_tok_s / 3600
        val_h = n_val_evals * val_tokens / fwd_tok_s / 3600
        est["R083"] = round(train_h + val_h, 3)
        basis["R083"] = (f"train {train_tokens:,} token ÷ {train_tok_s:.0f} tok/s = {train_h:.2f} h；"
                         f"val 監控 {n_val_evals} 次 × {val_tokens:,} token ÷ forward {fwd_tok_s:.0f} tok/s "
                         f"= {val_h:.2f} h")
    else:
        basis["R083"] = "無實測速度，沿用計畫 §14.1"
    total = round(sum(est.values()), 3)
    return {"estimate_gpu_h": est, "basis": basis, "total_gpu_h": total, "cap_gpu_h": L1_CAP_GPU_H,
            "stop_at_gpu_h": L1_STOP_GPU_H, "plan_total_gpu_h": round(sum(PLAN_ESTIMATE.values()), 3),
            "over_stop_line": total > L1_STOP_GPU_H}


def _res(status: str, reason: str, **values) -> dict:
    return {"status": status, "reason": reason, "values": values}


def _missing(name: str, phase: dict | None) -> dict | None:
    if phase is None:
        return _res("INVALID", f"phase did not run or wrote no result")
    if name not in phase:
        err = phase.get("_error")
        return _res("INVALID", "check did not run" + (f" (phase error: {err})" if err else ""))
    if "error" in phase[name]:
        return _res("INVALID", f"error: {phase[name]['error']}", **{k: v for k, v in phase[name].items() if k != "error"})
    return None


def judge(hf1: dict | None, g2: dict | None, vl: dict | None, hf2: dict | None) -> dict:
    """PASS / INVALID per check (ticket 03 table B).  Missing data or errors are INVALID."""
    out = {}

    d = (hf1 or {}).get("G1")
    out["G1"] = _missing("G1", hf1) or (
        _res("PASS", "trainable == A3 theory (total and every group)", **d)
        if d["theory"].get("total", 0) > 0 and d["actual"] == {k: d["theory"].get(k, 0) for k in d["actual"]}
        and d["actual_total"] == d["theory"]["total"]
        else _res("INVALID", "trainable parameters differ from the A3 theory", **d))

    if g2 is None:
        out["G2"] = _res("INVALID", "no smoke adapter to inspect")
    elif "error" in g2:
        out["G2"] = _res("INVALID", f"error: {g2['error']}", **g2)
    else:
        s = g2["structure"]
        want_mods = {g: l * m for g, (l, m) in EXPECTED_GROUPS.items()}
        want_layers = {g: l for g, (l, _) in EXPECTED_GROUPS.items()}
        problems = []
        if s["n_modules"] != sum(want_mods.values()):
            problems.append(f"{s['n_modules']} modules (want {sum(want_mods.values())})")
        if s["modules_by_group"] != want_mods:
            problems.append(f"modules by group {s['modules_by_group']} (want {want_mods})")
        if s["layers_by_group"] != want_layers:
            problems.append(f"layers by group {s['layers_by_group']} (want {want_layers})")
        if s["forbidden_keys"] or s["unnamed_keys"] or s["incomplete"]:
            problems.append("forbidden / unnamed / incomplete keys")
        if not g2["adapter_check_ok"]:
            problems.append(f"adapter_check: {g2['adapter_check_errors']}")
        if g2["official_errors"]:
            problems.append(f"check_submission: {g2['official_errors']}")
        if s["r_config"] != EXPECTED_RANK or g2.get("tensor_rank") != EXPECTED_RANK:
            problems.append(f"rank config {s['r_config']} / tensors {g2.get('tensor_rank')} (want {EXPECTED_RANK})")
        out["G2"] = _res("INVALID" if problems else "PASS", "; ".join(problems) or "200 modules, rank 16, checkers clean", **g2)

    d = (hf1 or {}).get("G3")
    out["G3"] = _missing("G3", hf1) or _judge_g3(d)

    d = (hf1 or {}).get("G4")
    out["G4"] = _missing("G4", hf1) or (
        _res("PASS", f"relative error <= {REL_TOL}", **d) if d["rel_err"] <= REL_TOL
        else _res("INVALID", f"relative error {d['rel_err']:.3g} > {REL_TOL}", **d))

    a = (hf1 or {}).get("G5_ref")
    out["G5"] = _missing("G5_ref", hf1) or _missing("G5", hf2)
    if out["G5"] is None:
        b = hf2["G5"]
        vals = {"uninterrupted": a, "resumed": b, "loss_rel_err": rel_err(b["loss"], a["loss"])}
        problems = []
        if vals["loss_rel_err"] > REL_TOL:
            problems.append(f"step-{CKPT_STEP + 1} loss rel err {vals['loss_rel_err']:.3g} > {REL_TOL}")
        for k in ("opt_step", "sched_last_epoch", "rng_before"):
            if a[k] != b[k]:
                problems.append(f"{k} differs")
        if abs(a["lr"] - b["lr"]) > 1e-12:
            problems.append("lr differs")
        out["G5"] = _res("INVALID" if problems else "PASS", "; ".join(problems) or "resume matches", **vals)

    d = (hf1 or {}).get("G6")
    out["G6"] = _missing("G6", hf1) or (
        _res("INVALID", f"throughput guard: {d['slowdown']}", **d) if d.get("slowdown") else
        _res("PASS", "speed stable (recorded)", **d)
        if d["steps"] == SMOKE_STEPS and all(math.isfinite(x) for x in d["losses"])
        else _res("INVALID", "smoke did not finish or loss is not finite", **d))

    pre, post = (hf1 or {}).get("G7a"), (hf1 or {}).get("G7b")
    out["G7"] = _missing("G7a", hf1) or _missing("G7b", hf1) or (
        _res("PASS", "0 before training, > 0 after smoke", before=pre, after=post)
        if pre["max_abs_diff"] == 0 and post["max_abs_diff"] > 0
        else _res("INVALID", "LoRA on/off logits: want exactly 0 before and > 0 after", before=pre, after=post))

    for name in ("G8", "G9", "G11"):
        out[name] = _missing(name, vl)
    if out["G8"] is None:
        d = vl["G8"]
        ok = d["loaded"] and math.isfinite(d["noise_floor"]) and d["n_differ"] >= 1
        out["G8"] = _res("PASS" if ok else "INVALID",
                         f"{d['n_differ']}/{N_PROMPTS} first-token distributions differ from base "
                         f"(noise floor {d['noise_floor']:.3g})" + ("" if math.isfinite(d["noise_floor"]) else
                                                                 "; base is not deterministic across repeats"), **d)
    if out["G9"] is None:
        d = vl["G9"]
        bad = [g for g in GROUPS if not (d["groups"].get(g, {}).get("n_differ", 0) >= 1
                                         and d["groups"].get(g, {}).get("smoke_B_max", 0) > 0)]
        out["G9"] = _res("INVALID" if bad or not math.isfinite(d["noise_floor"]) else "PASS",
                         f"groups with no effect in vLLM: {bad}" if bad else "every module group changes vLLM output", **d)
    if out["G11"] is None:
        d = vl["G11"]
        out["G11"] = _res("PASS" if d["parsed"] == N_PROMPTS == d["n"] else "INVALID",
                          f"{d['parsed']}/{d['n']} parsed as valid buyer tool calls", **d)

    out["G10"] = _missing("G10", hf2)
    if out["G10"] is None:
        d = hf2["G10"]
        out["G10"] = _res("PASS" if d["rate"] >= AGREEMENT_MIN and d["tokens"] > 0 else "INVALID",
                          f"agreement {d['rate']:.4f} (min {AGREEMENT_MIN}), max logprob diff {d['max_logprob_diff']:.3g}", **d)
    return {k: out[k] for k in sorted(out, key=lambda s: int(s[1:]))}


def _judge_g3(d: dict) -> dict:
    """G3: no OOM, peak allocated < MEM_LIMIT_GIB, and (R082 lesson) peak reserved below what the
    device can hold for this process, else WSL silently spills to system memory."""
    rows = d["samples"]
    ok_rows = len(rows) == N_LONGEST and all(not r.get("oom") and r.get("peak_gib") is not None for r in rows)
    if not ok_rows or d["max_peak_gib"] >= MEM_LIMIT_GIB:
        return _res("INVALID", "OOM or peak >= limit; do NOT lower max_len -- try the listed alternatives",
                    alternatives=OOM_ALTERNATIVES, **d)
    budget = d.get("budget_gib")
    reserved = max((r.get("reserved_gib") or 0) for r in rows)
    if budget is None:
        return _res("INVALID", "device memory budget was not measured", **d)
    if reserved > budget - RESERVE_MARGIN_GIB:
        return _res("INVALID", f"peak reserved {reserved:.2f} GiB > device budget {budget:.2f} - "
                    f"{RESERVE_MARGIN_GIB} GiB (would spill to system memory on WSL); do NOT lower max_len",
                    alternatives=OOM_ALTERNATIVES, **d)
    return _res("PASS", f"peak < {MEM_LIMIT_GIB} GiB and reserved {reserved:.2f} <= budget "
                f"{budget:.2f} - {RESERVE_MARGIN_GIB} GiB on the {N_LONGEST} longest samples", **d)


def scoped(checks: dict, scope: str) -> dict:
    """--scope hf1 keeps only the checks phase hf1 decides (R082b recheck)."""
    return checks if scope == "all" else {k: v for k, v in checks.items() if k in HF1_CHECKS}


def overall(checks: dict) -> str:
    return "PASS" if checks and all(c["status"] == "PASS" for c in checks.values()) else "INVALID"


def render_md(report: dict) -> str:
    scope = "" if report.get("scope", "all") == "all" else f"；只含 {', '.join(HF1_CHECKS)}（--scope {report['scope']}）"
    L = [f"# {report.get('run_id', 'R082')} Gate 2（工程相容性{scope}）", "",
         f"**判定：{report['verdict']}**（PASS／INVALID 只決定能否進 R083，不是研究結論）", "",
         "| # | 狀態 | 說明 |", "|---|---|---|"]
    for k, c in report["checks"].items():
        L.append(f"| {k} | {c['status']} | {c['reason']} |")
    g3 = report["checks"].get("G3", {})
    if g3.get("status") == "INVALID":
        L += ["", "## G3 記憶體不過：允許的工程替代方案（不自動執行，回報後再試）", ""]
        L += [f"- {x}" for x in OOM_ALTERNATIVES]
    r = report.get("reestimate")
    if r:
        L += ["", "## GPU-h 重估（G6 實測）", "", "| Run | 估計 GPU-h | 依據 |", "|---|---|---|"]
        for k, v in r["estimate_gpu_h"].items():
            L.append(f"| {k} | {v} | {r['basis'].get(k, '')} |")
        L += [f"| 合計 | {r['total_gpu_h']} | 計畫原估 {r['plan_total_gpu_h']}；上限 {r['cap_gpu_h']}，"
              f"{r['stop_at_gpu_h']} h 停下回報 |"]
    L += ["", "數值細節見 `gate2.json`。"]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ helpers (CPU) ---

def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def official_check_lora(adapter: Path, role: str = "buyer") -> list[str]:
    """Errors of the official scripts/check_submission.py LoRA rule (loaded by path, unmodified)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_submission", REPO / "scripts" / "check_submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rep = mod.Report()
    mod.check_lora(adapter, role, rep)
    return list(rep.errors)


def check_g2(adapter: Path) -> dict:
    from .adapter_check import check_adapter, lora_tensor_rank, read_safetensors_header
    try:
        header = read_safetensors_header(adapter / "adapter_model.safetensors")
        cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        rep = check_adapter(adapter)
        return {"structure": adapter_structure(list(header), cfg), "tensor_rank": lora_tensor_rank(header),
                "adapter_check_ok": rep.ok, "adapter_check_errors": rep.errors,
                "adapter_check_warnings": rep.warnings, "official_errors": official_check_lora(adapter),
                "size_mb": round((adapter / "adapter_model.safetensors").stat().st_size / 1e6, 2)}
    except Exception as e:  # noqa: BLE001 -- recorded as INVALID
        return {"error": repr(e)}


def make_sub_adapters(adapter: Path, dest: Path) -> dict:
    """G9: one copy of the smoke adapter per module group (other groups' lora_B = 0).
    Returns {group: {"path", "smoke_B_max"}} where smoke_B_max = max |lora_B| of that group in the
    smoke adapter (0 would mean the group never trained, and G9 could not tell anything)."""
    from safetensors.torch import load_file, save_file
    state = load_file(str(adapter / "adapter_model.safetensors"))
    out = {}
    for g in GROUPS:
        d = dest / f"sub_{g}"
        d.mkdir(parents=True, exist_ok=True)
        save_file(split_adapter_state(state, g), str(d / "adapter_model.safetensors"))
        shutil.copy2(adapter / "adapter_config.json", d / "adapter_config.json")
        bmax = max((float(v.abs().max()) for k, v in state.items() if "lora_B" in k and module_group(k) == g),
                   default=0.0)
        out[g] = {"path": str(d), "smoke_B_max": bmax}
    return out


# ------------------------------------------------------------------ GPU: shared HF setup ---

class _Ctx:
    """Model + LoRA + data for one HF phase (built the same way in hf1 and hf2)."""

    def __init__(self, args):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from marketdata.preprocess import ChatTemplateTokenizer

        from .config import load_config, make_run_spec
        from .kernels import kernel_status
        from .l1_samples import load_l1_samples, val_subset
        from .train import build_plan_l1

        self.torch = torch
        self.cfg = load_config(args.config)
        self.spec = make_run_spec(self.cfg, "buyer", "full")       # the R083 plan: same schedule
        self.train, self.val, self.files = load_l1_samples(Path(args.samples_dir))
        self.plan = build_plan_l1(self.spec, self.train, self.val)
        self.val_sub, self.val_sub_hash = val_subset(self.val, 60)
        self.prompts = self.val_sub[:N_PROMPTS]
        torch.manual_seed(self.cfg.seed)
        self.dev = torch.device("cuda")
        from .memory import OffloadStats, apply_mem_cap
        self.mem_cap = apply_mem_cap(self.cfg.mem_cap_gib, torch)   # before any large allocation
        self.offload_stats = OffloadStats()
        self.tok = AutoTokenizer.from_pretrained(args.model_dir)
        self.enc = ChatTemplateTokenizer(self.tok)
        model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16, device_map={"": 0})
        self.kernels = kernel_status(model)
        model.config.use_cache = False
        if self.cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        tm = self.cfg.target_modules
        tm = tm if isinstance(tm, str) else list(tm)              # a regex must stay a string
        self.pm = get_peft_model(model, LoraConfig(
            r=self.cfg.r, lora_alpha=self.cfg.lora_alpha, lora_dropout=self.cfg.lora_dropout,
            target_modules=tm, use_dora=False, bias="none", task_type="CAUSAL_LM"))
        inner = self.pm.get_base_model()
        self.backbone, self.head_w = inner.model, inner.get_output_embeddings().weight
        from .memory import apply_tiled_mlp, describe
        self.memory = {**describe(self.cfg), "mem_cap": self.mem_cap,
                       "tiled_mlp_layers": apply_tiled_mlp(self.backbone.layers, self.cfg.mlp_tile)}
        self.params = [p for p in self.pm.parameters() if p.requires_grad]

    # -- pieces mirroring train.py --
    def encode(self, sample):
        e = self.enc.encode(sample)
        if len(e["input_ids"]) > self.cfg.max_len:
            raise ValueError(f"{sample['id']} has {len(e['input_ids'])} tokens > max_len")
        return e

    def sample_loss(self, e):
        from .losses import chunked_ce_sum, shift_for_loss
        t = self.torch
        ids = t.tensor([e["input_ids"]], device=self.dev)
        labels = t.tensor(e["labels"], device=self.dev)
        from .memory import backbone_context
        with backbone_context(self.cfg, self.offload_stats):     # no-op unless offload_activations
            hidden = self.backbone(input_ids=ids, use_cache=False).last_hidden_state[0]
        h, y = shift_for_loss(hidden, labels)
        return chunked_ce_sum(h, self.head_w, y, self.cfg.ce_chunk)

    def new_optim(self):
        from transformers import get_cosine_schedule_with_warmup
        opt = self.torch.optim.AdamW(self.params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        sched = get_cosine_schedule_with_warmup(opt, self.plan["warmup"], len(self.plan["steps"]))
        return opt, sched

    def train_step(self, refs, opt, sched) -> dict:
        """One optimizer step exactly as train.py does it (per-sample backward, normalised by the
        step's target tokens, clip, step)."""
        t = self.torch
        t0 = time.time()
        encoded = [self.encode(self.plan["records"][r[0]]) for r in refs]
        n_tgt = sum(sum(1 for x in e["labels"][1:] if x != -100) for e in encoded)
        loss_sum, n_tok = 0.0, 0
        for e in encoded:
            s, _ = self.sample_loss(e)
            (s / n_tgt).backward()
            loss_sum += float(s)
            n_tok += len(e["input_ids"])
        gn = t.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        t.cuda.synchronize()
        dt = time.time() - t0
        return {"loss": loss_sum / n_tgt, "grad_norm": float(gn), "lr": sched.get_last_lr()[0],
                "tokens": n_tok, "samples": len(refs), "tok_per_s": n_tok / dt, "dt": dt,
                "peak_gib": round(t.cuda.max_memory_allocated() / 2**30, 3)}

    def rng_hash(self) -> str:
        t = self.torch
        parts = [bytes(t.get_rng_state().tolist())]
        if t.cuda.is_available():
            parts += [bytes(s.tolist()) for s in t.cuda.get_rng_state_all()]
        return _sha(b"|".join(parts))

    def opt_state(self, opt, sched) -> dict:
        st = opt.state.get(self.params[0], {}).get("step")
        return {"opt_step": float(st) if st is not None else None, "sched_last_epoch": sched.last_epoch,
                "lr": sched.get_last_lr()[0]}

    def lora_state(self):
        from peft import get_peft_model_state_dict
        return {k: v.detach().clone() for k, v in get_peft_model_state_dict(self.pm).items()}

    def load_lora(self, state):
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self.pm, state)

    def target_logits_diff(self) -> dict:
        """G7: max |logits(LoRA on) - logits(LoRA off)| at the target positions of the 8 prompts;
        also the forward tok/s used for the val-monitoring estimate."""
        t = self.torch
        self.pm.eval()
        mx, n_tok, secs = 0.0, 0, 0.0
        with t.no_grad():
            for s in self.prompts:
                e = self.encode(s)
                ids = t.tensor([e["input_ids"]], device=self.dev)
                keep = t.tensor(e["labels"][1:], device=self.dev) != -100
                t.cuda.synchronize()
                t0 = time.time()
                h_on = self.backbone(input_ids=ids, use_cache=False).last_hidden_state[0][:-1][keep]
                t.cuda.synchronize()
                secs += time.time() - t0
                n_tok += ids.shape[1]
                with self.pm.disable_adapter():
                    h_off = self.backbone(input_ids=ids, use_cache=False).last_hidden_state[0][:-1][keep]
                lo_on = (h_on @ self.head_w.t()).float()
                lo_off = (h_off @ self.head_w.t()).float()
                mx = max(mx, float((lo_on - lo_off).abs().max()))
        self.pm.train()
        return {"max_abs_diff": mx, "n_prompts": len(self.prompts), "fwd_tokens": n_tok,
                "fwd_tok_s": n_tok / secs if secs else None}


def _set_lora_dropout_eval(pm, on: bool):
    for name, m in pm.named_modules():
        if name.endswith("lora_dropout") or ".lora_dropout." in name:
            m.eval() if on else m.train()


def _export_adapter(pm, base_model: str, dest: Path) -> Path:
    """Same export as train.py: exactly adapter_config.json + adapter_model.safetensors."""
    shutil.rmtree(dest, ignore_errors=True)
    pm.save_pretrained(dest, safe_serialization=True)
    for p in dest.iterdir():
        if p.name not in ("adapter_config.json", "adapter_model.safetensors"):
            p.unlink() if p.is_file() else shutil.rmtree(p)
    cfg_p = dest / "adapter_config.json"
    ac = json.loads(cfg_p.read_text(encoding="utf-8"))
    ac["base_model_name_or_path"] = base_model
    cfg_p.write_text(json.dumps(ac, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dest


def _guard(res: dict, name: str, path: Path, fn):
    """Run one check; record its result or its error, and save the phase JSON after each check."""
    try:
        res[name] = fn()
    except Exception as e:  # noqa: BLE001 -- an error is an INVALID check, not a crash of the gate
        import traceback
        traceback.print_exc()
        res[name] = {"error": f"{type(e).__name__}: {e}"}
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    _write_json(path, res)
    print(f"[{name}] {json.dumps(res[name], default=str)[:400]}", flush=True)
    return res[name]


# ------------------------------------------------------------------ phase hf1 ---

def phase_hf1(args) -> int:
    out, work = Path(args.out), Path(args.work_dir)
    path = out / "hf1.json"
    res: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t_start = time.time()
    try:
        ctx = _Ctx(args)
    except Exception as e:  # noqa: BLE001
        res["_error"] = f"setup: {type(e).__name__}: {e}"
        _write_json(path, res)
        raise
    t = ctx.torch
    res.update(alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), memory=ctx.memory, kernels=ctx.kernels, val_subset_hash=ctx.val_sub_hash, prompt_ids=[s["id"] for s in ctx.prompts],
               plan=ctx.plan["summary"], data_files=ctx.files)
    init = ctx.lora_state()

    def g1():
        from .target_check import lora_param_count
        theory = lora_param_count(Path(args.model_dir) / "config.json", ctx.cfg.target_modules, ctx.cfg.r)
        actual: dict[str, int] = {}
        for n, p in ctx.pm.named_parameters():
            if p.requires_grad:
                g = module_group(n)
                actual[g] = actual.get(g, 0) + p.numel()
        wrapped = sum(1 for n, m in ctx.pm.named_modules() if hasattr(m, "lora_A") and len(getattr(m, "lora_A")))
        return {"theory": theory, "actual": actual, "actual_total": sum(actual.values()),
                "wrapped_modules": wrapped}
    _guard(res, "G1", path, g1)

    _guard(res, "G7a", path, ctx.target_logits_diff)

    def g3():
        lens = sorted(((s["n_tokens"], i, src) for src, data in (("train", ctx.train), ("val", ctx.val))
                       for i, s in enumerate(data)), reverse=True)[:N_LONGEST]
        opt = t.optim.AdamW(ctx.params, lr=ctx.cfg.lr, weight_decay=ctx.cfg.weight_decay)
        ctx.pm.train()
        t.cuda.empty_cache()
        free_b, total_b = t.cuda.mem_get_info()
        reserved_b = t.cuda.memory_reserved()
        budget = {"device_total_gib": round(total_b / 2**30, 3), "free_before_gib": round(free_b / 2**30, 3),
                  "reserved_before_gib": round(reserved_b / 2**30, 3),
                  "budget_gib": round((free_b + reserved_b) / 2**30, 3)}   # what this process can hold
        rows = []
        for n_tok, i, src in lens:
            s = (ctx.train if src == "train" else ctx.val)[i]
            row = {"id": s["id"], "split": src, "n_tokens": n_tok}
            try:
                t.cuda.empty_cache()
                t.cuda.reset_peak_memory_stats()
                e = ctx.encode(s)
                loss, n = ctx.sample_loss(e)
                (loss / max(1, n)).backward()
                t.nn.utils.clip_grad_norm_(ctx.params, ctx.cfg.max_grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
                t.cuda.synchronize()
                row.update(encoded_tokens=len(e["input_ids"]),
                           peak_gib=round(t.cuda.max_memory_allocated() / 2**30, 3),
                           reserved_gib=round(t.cuda.max_memory_reserved() / 2**30, 3), oom=False)
            except t.cuda.OutOfMemoryError as exc:
                opt.zero_grad(set_to_none=True)
                row.update(oom=True, error=str(exc)[:300], peak_gib=None)
            rows.append(row)
        del opt
        ctx.load_lora(init)                 # G3's optimizer steps must not leak into the smoke run
        t.cuda.empty_cache()
        peaks = [r["peak_gib"] for r in rows if r.get("peak_gib") is not None]
        return {"samples": rows, "max_peak_gib": max(peaks) if peaks else None, "limit_gib": MEM_LIMIT_GIB,
                "max_len": ctx.cfg.max_len, "kernels_enabled": ctx.kernels.get("enabled"),
                "max_reserved_gib": max((r.get("reserved_gib") or 0) for r in rows) if rows else None,
                "margin_gib": RESERVE_MARGIN_GIB, **budget,
                # recorded only (E0): the G3 judgement above is unchanged
                "memory": ctx.memory, "offload": ctx.offload_stats.as_dict(),
                "alloc_retries": t.cuda.memory_stats().get("num_alloc_retries"),
                "num_ooms": t.cuda.memory_stats().get("num_ooms")}
    _guard(res, "G3", path, g3)

    def g6():
        ctx.load_lora(init)
        t.manual_seed(ctx.cfg.seed)
        t.cuda.manual_seed_all(ctx.cfg.seed)
        opt, sched = ctx.new_optim()
        ctx.pm.train()
        t.cuda.reset_peak_memory_stats()
        log_p = out / "train_log.jsonl"
        log_p.unlink(missing_ok=True)
        from .throughput import ThroughputGuard
        guard, slowdown = ThroughputGuard(), None
        rows, ref = [], None
        n = min(SMOKE_STEPS, len(ctx.plan["steps"]))
        with log_p.open("a", encoding="utf-8") as log_f:
            for k in range(n):
                if k == CKPT_STEP:          # state before step CKPT_STEP+1, for G5
                    ref = {"rng_before": ctx.rng_hash()}
                r = ctx.train_step(ctx.plan["steps"][k], opt, sched)
                r["step"] = k + 1
                rows.append(r)
                log_f.write(json.dumps(r) + "\n")
                log_f.flush()
                print(f"[smoke {k + 1}/{n}] loss={r['loss']:.4f} tok/s={r['tok_per_s']:.0f} peak={r['peak_gib']}GiB",
                      flush=True)
                if k + 1 == CKPT_STEP:
                    from .train import _save_ckpt
                    ckpt = work / "g5_ckpt"
                    shutil.rmtree(ckpt, ignore_errors=True)
                    _save_ckpt(ckpt, CKPT_STEP, ctx.pm, opt, sched, {"step": CKPT_STEP}, keep=1)
                if k == CKPT_STEP:
                    ref.update(loss=r["loss"], **ctx.opt_state(opt, sched))
                    res["G5_ref"] = ref
                slow = guard.observe(r["tok_per_s"])
                if slow:                    # stop here: the rest would only burn GPU-h
                    slowdown = f"step {k + 1}: {slow}"
                    print(f"[smoke] THROUGHPUT GUARD -- {slowdown}", flush=True)
                    break
        _export_adapter(ctx.pm, ctx.cfg.base_model, out / "smoke_adapter")
        toks = sum(r["tokens"] for r in rows)
        secs = sum(r["dt"] for r in rows)
        return {"steps": len(rows), "tokens": toks, "train_s": round(secs, 1),
                "tok_per_s": toks / secs if secs else None, "peak_gib": max(r["peak_gib"] for r in rows),
                "losses": [r["loss"] for r in rows], "total_planned_steps": len(ctx.plan["steps"]),
                "tok_per_s_min": min(r["tok_per_s"] for r in rows), "tok_per_s_ref": guard.ref,
                "slowdown": slowdown}
    _guard(res, "G6", path, g6)
    if "error" in res["G6"] or "G5_ref" not in res:
        res.setdefault("G5_ref", {"error": "smoke run did not reach the checkpoint step"})
        _write_json(path, res)

    _guard(res, "G7b", path, ctx.target_logits_diff)

    def g4():
        shortest = sorted(range(len(ctx.train)), key=lambda i: ctx.train[i]["n_tokens"])[:2]
        enc = [ctx.encode(ctx.train[i]) for i in shortest]
        n_tgt = sum(sum(1 for x in e["labels"][1:] if x != -100) for e in enc)
        ctx.pm.train()
        _set_lora_dropout_eval(ctx.pm, True)
        try:
            for p in ctx.params:
                p.grad = None
            for e in enc:                                   # (a) two backwards, accumulated
                s, _ = ctx.sample_loss(e)
                (s / n_tgt).backward()
            ga = t.cat([p.grad.detach().float().flatten() for p in ctx.params])
            for p in ctx.params:
                p.grad = None
            total = sum(ctx.sample_loss(e)[0] for e in enc)  # (b) one backward of the summed loss
            (total / n_tgt).backward()
            gb = t.cat([p.grad.detach().float().flatten() for p in ctx.params])
            for p in ctx.params:
                p.grad = None
        finally:
            _set_lora_dropout_eval(ctx.pm, False)
        return {"rel_err": float((ga - gb).norm() / gb.norm().clamp_min(1e-30)),
                "max_abs_diff": float((ga - gb).abs().max()), "grad_norm": float(gb.norm()),
                "sample_ids": [ctx.train[i]["id"] for i in shortest], "n_target_tokens": n_tgt}
    _guard(res, "G4", path, g4)

    res["wall_s"] = round(time.time() - t_start, 1)
    _write_json(path, res)
    return 0


# ------------------------------------------------------------------ phase hf2 ---

def phase_hf2(args) -> int:
    out, work = Path(args.out), Path(args.work_dir)
    path = out / "hf2.json"
    res: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t_start = time.time()
    try:
        ctx = _Ctx(args)
    except Exception as e:  # noqa: BLE001
        res["_error"] = f"setup: {type(e).__name__}: {e}"
        _write_json(path, res)
        raise
    t = ctx.torch

    def g5():
        from .train import restore_rng
        ck = t.load(work / "g5_ckpt" / f"step_{CKPT_STEP}" / "state.pt", map_location="cpu", weights_only=False)
        ctx.load_lora(ck["lora"])
        opt, sched = ctx.new_optim()
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        restore_rng(ck["rng"])
        ref = {"rng_before": ctx.rng_hash()}
        ctx.pm.train()
        r = ctx.train_step(ctx.plan["steps"][CKPT_STEP], opt, sched)
        ref.update(loss=r["loss"], **ctx.opt_state(opt, sched))
        return ref
    _guard(res, "G5", path, g5)

    def g10():
        from peft.utils import load_peft_weights
        vl = _read_json(out / "vllm.json") or {}
        gens = (vl.get("G10_gen") or {}).get("prompts")
        if not gens:
            raise RuntimeError("vllm.json has no G10_gen outputs (vllm phase failed?)")
        ctx.load_lora(load_peft_weights(str(out / "smoke_adapter")))
        ctx.pm.eval()
        rows = []
        with t.no_grad():
            for g in gens:
                p_ids, v_ids = g["prompt_ids"], g["gen_ids"]
                ids = t.tensor([p_ids + v_ids], device=ctx.dev)
                h = ctx.backbone(input_ids=ids, use_cache=False).last_hidden_state[0]
                h = h[len(p_ids) - 1: len(p_ids) - 1 + len(v_ids)]
                lp = t.log_softmax((h @ ctx.head_w.t()).float(), dim=-1)
                tgt = t.tensor(v_ids, device=ctx.dev)
                rows.append({"id": g["id"], "vllm_ids": v_ids, "hf_argmax": lp.argmax(-1).tolist(),
                             "vllm_logprobs": g["gen_logprobs"],
                             "hf_logprobs": lp.gather(1, tgt[:, None])[:, 0].tolist()})
        a = agreement(rows)
        a["per_prompt"] = [{"id": r["id"], **{k: v for k, v in agreement([r]).items()}} for r in rows]
        a["prompt_ids_source"] = sorted({g.get("prompt_ids_source") for g in gens})
        return a
    _guard(res, "G10", path, g10)
    res["wall_s"] = round(time.time() - t_start, 1)
    _write_json(path, res)
    return 0


# ------------------------------------------------------------------ phase vllm ---

def _chat_body(model: str, s: dict, **extra) -> dict:
    from .vllm_check import to_api_messages
    return {"model": model, "messages": to_api_messages(s["messages"]), "tools": s["tools"],
            "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}, **extra}


def phase_vllm(args, prompts: list) -> dict:
    """G8, G9, G11 and the greedy outputs for G10, all in one vLLM server session."""
    import yaml

    from .vllm_check import _http, parse_choice, rename_adapter
    out, work = Path(args.out), Path(args.work_dir)
    path = out / "vllm.json"
    res: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t_start = time.time()
    smoke = out / "smoke_adapter"
    if not (smoke / "adapter_model.safetensors").is_file():
        res["_error"] = "no smoke adapter (hf1 failed?)"
        _write_json(path, res)
        return res
    subs = make_sub_adapters(smoke, work / "sub_adapters")
    adapters = {"sft": smoke, **{f"sub_{g}": Path(v["path"]) for g, v in subs.items()}}
    renamed = {}
    for name, p in adapters.items():
        dest = work / "vllm_adapters" / name
        shutil.rmtree(dest, ignore_errors=True)
        renamed[name] = (dest, rename_adapter(p, dest))
    serving = yaml.safe_load((REPO / "configs" / "models.yaml").read_text(encoding="utf-8"))["serving"]["base"]
    cmd = serve_argv(serving, args.model_dir, args.port, args.vllm)
    res["serve_cmd"] = cmd
    res["renamed_keys"] = {k: v[1] for k, v in renamed.items()}
    env = {**os.environ, "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)    # serve vLLM as graded; the HF-side setting is not for it
    exe = shutil.which(args.vllm)
    if exe:
        env["PATH"] = os.pathsep.join([str(Path(exe).resolve().parent), env.get("PATH", "")])
    base_url = f"http://127.0.0.1:{args.port}"
    log_p = work / "vllm.log"
    log = log_p.open("w")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"vllm exited early ({proc.returncode}); see {log_p}:\n"
                                   + log_p.read_text(errors="replace")[-2000:])
            try:
                if _http("GET", f"{base_url}/v1/models", timeout=5)[0] == 200:
                    break
            except OSError:
                pass
            if time.time() - t0 > args.startup_timeout:
                raise TimeoutError("vllm did not start in time")
            time.sleep(5)
        res["startup_s"] = round(time.time() - t0, 1)
        loaded = {}
        for name, (dest, _) in renamed.items():
            st, txt = _http("POST", f"{base_url}/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(dest)})
            loaded[name] = st == 200 or "already" in txt.lower()
            if not loaded[name]:
                print(f"[vllm] load {name} failed ({st}): {txt[:300]}", flush=True)
        res["loaded"] = loaded

        def first_token(model, s):
            st, txt = _http("POST", f"{base_url}/v1/chat/completions", _chat_body(
                model, s, max_tokens=1, logprobs=True, top_logprobs=TOP_LOGPROBS, return_tokens_as_token_ids=True))
            if st != 200:
                raise RuntimeError(f"{model}: chat/completions failed ({st}): {txt[:300]}")
            return top_logprob_dict(json.loads(txt)["choices"][0]["logprobs"]["content"][0])

        def dists(model):
            return [first_token(model, s) for s in prompts]

        try:
            b1, b2 = dists("base"), dists("base")
            nf = noise_floor(b1, b2)
            res["noise_floor"] = nf
            res["G8"] = ({"loaded": loaded["sft"], "noise_floor": nf, "n": len(prompts),
                          "n_differ": count_differ(b1, dists("sft"), nf) if loaded["sft"] else 0})
        except Exception as e:  # noqa: BLE001
            res["G8"] = {"error": f"{type(e).__name__}: {e}"}
            b1, nf = None, math.inf
        _write_json(path, res)
        try:
            if b1 is None:
                raise RuntimeError("no base distributions (G8 failed)")
            groups = {}
            for g in GROUPS:
                name = f"sub_{g}"
                groups[g] = {"loaded": loaded[name], "smoke_B_max": subs[g]["smoke_B_max"],
                             "n_differ": count_differ(b1, dists(name), nf) if loaded[name] else 0}
            res["G9"] = {"noise_floor": nf, "n": len(prompts), "groups": groups}
        except Exception as e:  # noqa: BLE001
            res["G9"] = {"error": f"{type(e).__name__}: {e}"}
        _write_json(path, res)

        gens, parsed, examples = [], 0, []
        try:
            if not loaded["sft"]:
                raise RuntimeError("smoke adapter did not load")
            for s in prompts:
                tq = time.time()
                body = _chat_body("sft", s, max_tokens=GEN_MAX_TOKENS, logprobs=True, top_logprobs=1,
                                  return_tokens_as_token_ids=True, return_token_ids=True)
                st, txt = _http("POST", f"{base_url}/v1/chat/completions", body)
                if st != 200:
                    raise RuntimeError(f"chat/completions failed ({st}): {txt[:300]}")
                resp = json.loads(txt)
                ch = resp["choices"][0]
                pc = parse_choice(ch, s["tools"])
                parsed += pc["parsed"]
                content = (ch.get("logprobs") or {}).get("content") or []
                p_ids, src = resp.get("prompt_token_ids"), "response.prompt_token_ids"
                if not p_ids:
                    tb = _chat_body("sft", s, add_generation_prompt=True)
                    tb.pop("temperature")
                    st2, txt2 = _http("POST", f"{base_url}/tokenize", tb)
                    if st2 != 200:
                        raise RuntimeError(f"/tokenize failed ({st2}): {txt2[:300]}")
                    p_ids, src = json.loads(txt2)["tokens"], "/tokenize"
                gens.append({"id": s["id"], "prompt_ids": p_ids, "prompt_ids_source": src,
                             "gen_ids": [parse_token_id(c["token"]) for c in content],
                             "gen_logprobs": [float(c["logprob"]) for c in content],
                             "finish_reason": ch.get("finish_reason"), "latency_s": round(time.time() - tq, 2)})
                examples.append({"id": s["id"], "parsed": pc["parsed"], "tool_calls": pc["tool_calls"][:2],
                                 "content": pc["content"][:300], "finish_reason": ch.get("finish_reason")})
            res["G11"] = {"n": len(prompts), "parsed": parsed, "examples": examples}
            res["G10_gen"] = {"prompts": gens}
        except Exception as e:  # noqa: BLE001
            res["G11"] = {"error": f"{type(e).__name__}: {e}", "examples": examples}
            res["G10_gen"] = {"error": f"{type(e).__name__}: {e}", "prompts": gens}
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        res["_error"] = f"{type(e).__name__}: {e}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()
        res["wall_s"] = round(time.time() - t_start, 1)
        _write_json(path, res)
    return res


# ------------------------------------------------------------------ orchestration ---

def _child(args, phase: str) -> int:
    argv = [sys.executable, "-m", "sft.gate2_l1", "--phase", phase,
            "--samples-dir", str(args.samples_dir), "--model-dir", str(args.model_dir),
            "--config", str(args.config), "--out", str(args.out), "--work-dir", str(args.work_dir)]
    print("$ " + " ".join(argv), flush=True)
    return subprocess.call(argv, cwd=str(Path(__file__).resolve().parents[1]))


def _prompts_for_vllm(args) -> list:
    from .l1_samples import load_l1_samples, val_subset
    _, val, _ = load_l1_samples(Path(args.samples_dir))
    return val_subset(val, 60)[0][:N_PROMPTS]


def orchestrate(args) -> int:
    out, work = Path(args.out), Path(args.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    bad = set(phases) - {"hf1", "vllm", "hf2"}
    if bad:
        raise SystemExit(f"unknown phases {sorted(bad)}")
    t0 = time.time()
    timings = {}
    for ph in ("hf1", "vllm", "hf2"):
        if ph not in phases:
            print(f"[gate2] reusing {ph}.json", flush=True)
            continue
        tp = time.time()
        if ph == "vllm":
            try:
                phase_vllm(args, _prompts_for_vllm(args))
            except Exception as e:  # noqa: BLE001 -- recorded; G8-G11 become INVALID
                import traceback
                traceback.print_exc()
                _write_json(out / "vllm.json", {"_error": f"{type(e).__name__}: {e}"})
        else:
            (out / f"{ph}.json").unlink(missing_ok=True)
            rc = _child(args, ph)
            if rc != 0:
                print(f"[gate2] phase {ph} exited {rc}; its checks will be INVALID", flush=True)
        timings[ph] = round(time.time() - tp, 1)
    hf1, vl, hf2 = (_read_json(out / f"{p}.json") for p in ("hf1", "vllm", "hf2"))
    smoke = out / "smoke_adapter"
    g2 = check_g2(smoke) if (smoke / "adapter_model.safetensors").is_file() else None
    checks = scoped(judge(hf1, g2, vl, hf2), args.scope)
    g6, g7 = (hf1 or {}).get("G6") or {}, (hf1 or {}).get("G7a") or {}
    plan = (hf1 or {}).get("plan") or {}
    val_tokens = None
    try:
        from .l1_samples import load_l1_samples, val_subset
        _, val, _ = load_l1_samples(Path(args.samples_dir))
        val_tokens = sum(s["n_tokens"] for s in val_subset(val, 60)[0])
    except Exception as e:  # noqa: BLE001
        print(f"[gate2] cannot count val-subset tokens: {e}", flush=True)
    wall_h = sum((d or {}).get("wall_s", 0) for d in (hf1, vl, hf2)) / 3600 if set(phases) == {"hf1", "vllm", "hf2"} else None
    reest = reestimate_gpu_h(train_tokens=int(plan.get("planned_tokens") or 0), train_tok_s=g6.get("tok_per_s"),
                             val_tokens=int(val_tokens or 0), fwd_tok_s=g7.get("fwd_tok_s"), r082_h=wall_h)
    report = {"run_id": args.run_id, "milestone": "L1", "scope": args.scope, "verdict": overall(checks), "checks": checks,
              "reestimate": reest, "settings": {
                  "mem_limit_gib": MEM_LIMIT_GIB, "rel_tol": REL_TOL, "agreement_min": AGREEMENT_MIN,
                  "n_prompts": N_PROMPTS, "smoke_steps": SMOKE_STEPS, "ckpt_step": CKPT_STEP,
                  "expected_groups": EXPECTED_GROUPS, "expected_rank": EXPECTED_RANK},
              "kernels": (hf1 or {}).get("kernels"), "plan": plan, "phase_wall_s": timings,
              "wall_s": round(time.time() - t0, 1),
              "inputs": {"samples_dir": str(args.samples_dir), "config": str(args.config),
                         "model_dir": str(args.model_dir), "data_files": (hf1 or {}).get("data_files")}}
    _write_json(out / "gate2.json", report)
    (out / "gate2.md").write_text(render_md(report), encoding="utf-8")
    print(f"[gate2] verdict {report['verdict']}: " + ", ".join(f"{k}={c['status']}" for k, c in checks.items()),
          flush=True)
    return 0 if report["verdict"] == "PASS" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sft.gate2_l1", description=__doc__.splitlines()[0])
    ap.add_argument("--samples-dir", required=True, help="R081 dir (train/val .jsonl.gz + manifest.json)")
    ap.add_argument("--model-dir", required=True, help="local Qwen3.5-4B (download.sh)")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "sft_l1.json"))
    ap.add_argument("--out", required=True, help="gate2.json / gate2.md / smoke adapter / train_log")
    ap.add_argument("--work-dir", required=True, help="checkpoint, sub-adapters, vllm.log")
    ap.add_argument("--phases", default="hf1,vllm,hf2", help="phases to (re)run; the others are read back")
    ap.add_argument("--phase", choices=["hf1", "hf2"], help=argparse.SUPPRESS)   # internal: child process
    ap.add_argument("--run-id", default="R082", help="R082 (full gate), R082b / R082c (--phases hf1 --scope hf1 recheck)")
    ap.add_argument("--scope", choices=["all", "hf1"], default="all",
                    help="hf1: judge only G1/G3/G4/G6/G7 (with --phases hf1)")
    ap.add_argument("--vllm", default=shutil.which("vllm") or "vllm")
    ap.add_argument("--port", type=int, default=8012)
    ap.add_argument("--startup-timeout", type=int, default=1200)
    a = ap.parse_args(argv)
    from .throughput import set_alloc_conf
    set_alloc_conf()                    # inherited by the hf1 / hf2 child processes
    if a.scope == "hf1" and a.phases.replace(" ", "") != "hf1":
        ap.error("--scope hf1 goes with --phases hf1")
    if a.phase == "hf1":
        return phase_hf1(a)
    if a.phase == "hf2":
        return phase_hf2(a)
    return orchestrate(a)


if __name__ == "__main__":
    sys.exit(main())
