"""E1 memory probe for L1 (refine-logs/L1_MEMORY_E0_REPORT.md §4; run id R082m).

One process, one model load, sequential evaluation -- stop at the first option that passes:

  1. baseline   no memory switch, no cap.  An untimed warm-up pass (kernel compile / autotune),
                then the 3 longest TRAIN samples (forward + backward, no optimizer step).  An OOM
                is a result, not an error.
                Numerics reference on the train sample closest to NUM_TARGET_TOKENS tokens:
                twice in train mode (same seed -> same dropout masks; the difference is the GPU
                noise floor) and twice with dropout off (Dropout modules only: pm.eval() would also
                switch off gradient checkpointing, which HF applies in training mode only).
  2. offload    offload_activations (pin auto) + mem_cap_gib 22.  Numerics: train mode vs baseline.
  3. tiled      only if offload fails: mlp_tile 4096 + mem_cap_gib 22.  Numerics: dropout off (tiling
                draws dropout masks per tile, so only the dropout-free maths can be compared).
  4. nothing else is tried automatically (no combinations, no nested checkpointing).
  5. last, back on the baseline setup: one snapshot pass on the longest sample with
     torch.cuda.memory._record_memory_history(stacks="python").  Any failure there is recorded in
     mem_probe.json["snapshot"] and does not touch the results above.

Acceptance (registered before any GPU run; G3 itself is untouched and judged later in R082c):
  memory      every probed sample: no OOM and peak reserved <= CAP_GIB (22.0); <= 21.0 is recorded
              as "ideal", not required
  throughput  median tok/s >= 0.85 x baseline median (if the baseline OOMed on any sample:
              0.85 x R082b G6 1,402 tok/s)
  numerics    relative L2 of (loss, LoRA gradients) vs the baseline run:
              offload: == 0 if the baseline noise floor is 0, else <= 2 x noise floor
              tiled:   <= max(2 x eval noise floor, 5e-3)
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import statistics
import sys
import time
from pathlib import Path

CAP_GIB = 22.0
IDEAL_GIB = 21.0
TPUT_RATIO = 0.85
R082B_TOK_S = 1402.0           # R082b G6 smoke average (runs/R082b/hf1.json)
NOISE_MULT = 2.0
TILE_ABS_TOL = 5e-3
NUM_TARGET_TOKENS = 8192
N_LONGEST = 3
TILE = 4096
ORDER = ("baseline", "offload", "tiled")
GIB = 2 ** 30


# ------------------------------------------------------------------ pure helpers (CPU-tested) ---

def pick_longest(samples, n=N_LONGEST):
    return sorted(samples, key=lambda s: (-s["n_tokens"], s["id"]))[:n]


def pick_numeric(samples, target=NUM_TARGET_TOKENS):
    return min(samples, key=lambda s: (abs(s["n_tokens"] - target), s["id"]))


def rel_l2(a, b) -> float:
    """||a - b|| / ||b|| for two equal-length sequences of floats or two 1-D torch tensors."""
    if len(a) != len(b):
        raise ValueError("length mismatch")
    if hasattr(a, "double"):                      # torch tensors (30M LoRA gradient entries)
        num = float((a.double() - b.double()).norm())
        den = float(b.double().norm())
    else:
        num = sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5
        den = sum(y ** 2 for y in b) ** 0.5
    return num / den if den else (0.0 if num == 0 else float("inf"))


def judge_variant(name: str, rows: list[dict], baseline_rows: list[dict], numerics: dict) -> dict:
    """PASS / FAIL with reasons for one option.  numerics = {"diff": x, "noise": y}."""
    reasons, ok = [], True
    if any(r.get("oom") for r in rows):
        ok = False
        reasons.append("OOM on at least one sample")
    else:
        worst = max(r["reserved_gib"] for r in rows)
        if worst > CAP_GIB:
            ok = False
            reasons.append(f"peak reserved {worst:.3f} GiB > {CAP_GIB}")
        else:
            reasons.append(f"peak reserved {worst:.3f} GiB <= {CAP_GIB}"
                           + (" (ideal <= 21)" if worst <= IDEAL_GIB else ""))
    base_ok = baseline_rows and not any(r.get("oom") for r in baseline_rows)
    ref = statistics.median(r["tok_s"] for r in baseline_rows) if base_ok else R082B_TOK_S
    ref_src = "baseline median" if base_ok else "R082b G6 (baseline OOM)"
    tok = [r["tok_s"] for r in rows if not r.get("oom")]
    if tok:
        med = statistics.median(tok)
        if med < TPUT_RATIO * ref:
            ok = False
            reasons.append(f"tok/s median {med:.0f} < {TPUT_RATIO} x {ref:.0f} ({ref_src})")
        else:
            reasons.append(f"tok/s median {med:.0f} >= {TPUT_RATIO} x {ref:.0f} ({ref_src})")
    diff, noise = numerics.get("diff"), numerics.get("noise")
    if diff is None or noise is None:
        ok = False
        reasons.append("numerics not measured")
    else:
        if name == "offload":
            limit = 0.0 if noise == 0 else NOISE_MULT * noise
        else:
            limit = max(NOISE_MULT * noise, TILE_ABS_TOL)
        if diff > limit:
            ok = False
            reasons.append(f"numerics rel diff {diff:.3g} > {limit:.3g}")
        else:
            reasons.append(f"numerics rel diff {diff:.3g} <= {limit:.3g}")
    return {"status": "PASS" if ok else "FAIL", "reasons": reasons, "tok_s_ref": ref}


def decide(judged: dict) -> str | None:
    """First option, in the registered order, that passed."""
    for name in ORDER[1:]:
        if judged.get(name, {}).get("status") == "PASS":
            return name
    return None


def render_md(rep: dict) -> str:
    lines = ["# R082m 記憶體量測（E1）", "",
             f"**選定：** {rep.get('chosen') or '無（回報使用者，不自動嘗試其他方案）'}", "",
             "| 設定 | 樣本 | token | 秒 | tok/s | peak allocated | peak reserved | OOM |",
             "|---|---|---|---|---|---|---|---|"]
    for name in ORDER:
        for r in rep.get("variants", {}).get(name, {}).get("rows", []):
            lines.append(f"| {name} | {r['id']} | {r['n_tokens']} | {r.get('seconds', '')} | "
                         f"{r.get('tok_s', '')} | {r.get('allocated_gib', '')} | {r.get('reserved_gib', '')} | "
                         f"{'yes' if r.get('oom') else 'no'} |")
    lines += ["", "| 設定 | 判定 | 理由 |", "|---|---|---|"]
    for name, j in rep.get("judged", {}).items():
        lines.append(f"| {name} | {j['status']} | {'; '.join(j['reasons'])} |")
    lines += ["", "門檻為事先登記（`training/sft/mem_probe.py` 開頭）；G3 不在這裡判定。", ""]
    return "\n".join(lines)


def is_oom(exc) -> bool:
    """CUDA OOM in either form: torch.cuda.OutOfMemoryError, or -- with expandable segments, when
    the driver itself refuses the mapping -- RuntimeError("CUDA driver error: out of memory")."""
    import torch
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


class dropout_off:
    """Switch only the Dropout modules to eval.  ``pm.eval()`` would also switch the decoder layers
    to eval, and HF GradientCheckpointingLayer checkpoints only in training mode."""

    def __init__(self, model):
        import torch
        self.mods = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]

    def __enter__(self):
        self.prev = [m.training for m in self.mods]
        for m in self.mods:
            m.train(False)
        return self

    def __exit__(self, *exc):
        for m, t in zip(self.mods, self.prev):
            m.train(t)
        return False


# ------------------------------------------------------------------ GPU part ---

def run_probe(args, ctx_factory=None) -> dict:
    """``ctx_factory`` (tests only) replaces gate2_l1._Ctx, which loads the real model on CUDA."""
    from .throughput import set_alloc_conf
    set_alloc_conf()
    import torch

    from .gate2_l1 import _Ctx
    from .memory import apply_mem_cap, apply_tiled_mlp, describe, remove_tiled_mlp

    out, work = Path(args.out), Path(args.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    from .config import load_config
    if any(describe(load_config(args.config))[k] for k in ("offload_activations", "mlp_tile", "mem_cap_gib")):
        raise SystemExit("mem_probe needs the baseline config (all memory switches off)")
    t0 = time.time()
    ctx = (ctx_factory or _Ctx)(args)
    ctx.pm.train()          # from_pretrained returns eval mode; checkpointing needs training mode
    base_cfg = ctx.cfg
    params = ctx.params
    longest = [(s, ctx.encode(s)) for s in pick_longest(ctx.train)]
    num_s = pick_numeric(ctx.train, NUM_TARGET_TOKENS)
    num_e = ctx.encode(num_s)
    rep = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "rules": {
        "cap_gib": CAP_GIB, "ideal_gib": IDEAL_GIB, "tput_ratio": TPUT_RATIO, "r082b_tok_s": R082B_TOK_S,
        "noise_mult": NOISE_MULT, "tile_abs_tol": TILE_ABS_TOL, "tile": TILE},
        "kernels": ctx.kernels, "numeric_sample": {"id": num_s["id"], "n_tokens": num_s["n_tokens"]},
        "variants": {}, "judged": {}}

    def clear():
        for p in params:
            p.grad = None
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def one(e):
        clear()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        loss, n = ctx.sample_loss(e)
        (loss / max(1, n)).backward()
        torch.cuda.synchronize()
        return float(loss), time.time() - t

    def warmup():
        """Untimed pass on the numerics sample: the first call compiles / autotunes the fla Triton
        kernels (R082m attempt 2: 736 tok/s on the first sample vs 1,286-1,405 after)."""
        try:
            one(num_e)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not is_oom(exc):
                raise
        clear()

    def measure():
        warmup()
        rows = []
        for s, e in longest:
            row = {"id": s["id"], "n_tokens": len(e["input_ids"])}
            try:
                _, dt = one(e)
                row.update(seconds=round(dt, 2), tok_s=round(len(e["input_ids"]) / dt, 1), oom=False)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if not is_oom(exc):
                    raise
                row.update(oom=True, error=str(exc)[:200])
            row.update(allocated_gib=round(torch.cuda.max_memory_allocated() / GIB, 3),
                       reserved_gib=round(torch.cuda.max_memory_reserved() / GIB, 3))
            rows.append(row)
            print(f"[probe] {row}", flush=True)
        clear()
        return rows

    def numeric(train_mode: bool):
        """train_mode False = dropout off only; the layers stay in training mode (checkpointing)."""
        torch.manual_seed(1234)                       # same dropout masks for repeated runs
        with (contextlib.nullcontext() if train_mode else dropout_off(ctx.pm)):
            loss, _ = one(num_e)
        vec = torch.cat([torch.tensor([loss], dtype=torch.float32)]
                        + [p.grad.detach().float().flatten().cpu() for p in params])
        clear()
        return vec

    def save():
        rep["wall_s"] = round(time.time() - t0, 1)
        (out / "mem_probe.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
        (out / "mem_probe.md").write_text(render_md(rep), encoding="utf-8")

    # 1. baseline -------------------------------------------------------------------------------
    rows = measure()
    rep["variants"]["baseline"] = {"rows": rows, "memory": describe(base_cfg)}
    save()
    try:
        b_train1, b_train2 = numeric(True), numeric(True)
        b_eval1, b_eval2 = numeric(False), numeric(False)
        noise = {"train": rel_l2(b_train2, b_train1), "eval": rel_l2(b_eval2, b_eval1)}
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if not is_oom(exc):
            raise
        b_train1 = b_eval1 = None
        noise = {"error": str(exc)[:200]}
    rep["variants"]["baseline"]["noise_floor"] = noise
    save()

    # 2. offload, 3. tiled (only if offload fails) ------------------------------------------------
    for name in ORDER[1:]:
        if name == "offload":
            ctx.cfg = dataclasses.replace(base_cfg, offload_activations=True, offload_pin="auto",
                                          mem_cap_gib=CAP_GIB)
        else:
            ctx.cfg = dataclasses.replace(base_cfg, mlp_tile=TILE, mem_cap_gib=CAP_GIB)
            apply_tiled_mlp(ctx.backbone.layers, TILE)
        cap = apply_mem_cap(CAP_GIB, torch)
        rows = measure()
        numerics: dict = {}
        if b_train1 is not None:
            try:
                if name == "offload":
                    numerics = {"diff": rel_l2(numeric(True), b_train1), "noise": noise["train"], "mode": "train"}
                else:
                    numerics = {"diff": rel_l2(numeric(False), b_eval1), "noise": noise["eval"], "mode": "eval"}
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if not is_oom(exc):
                    raise
                numerics = {"error": str(exc)[:200]}
        stats = torch.cuda.memory_stats()
        rep["variants"][name] = {"rows": rows, "numerics": numerics, "mem_cap": cap,
                                 "memory": describe(ctx.cfg), "offload": ctx.offload_stats.as_dict(),
                                 "alloc_retries": stats.get("num_alloc_retries"), "num_ooms": stats.get("num_ooms")}
        rep["judged"][name] = judge_variant(name, rows, rep["variants"]["baseline"]["rows"], numerics)
        print(f"[probe] {name}: {rep['judged'][name]}", flush=True)
        save()
        if rep["judged"][name]["status"] == "PASS":
            break
    rep["chosen"] = decide(rep["judged"])
    save()
    print(f"[probe] chosen: {rep['chosen']}", flush=True)

    # 4. baseline memory snapshot, LAST: R082m attempt 2 crashed inside this pass (SystemError from
    # the autograd engine while recording history), so it must never cost the measurements above.
    # Back to the baseline setup first: no offload, no tiling, no cap.
    ctx.cfg = base_cfg
    remove_tiled_mlp(ctx.backbone.layers)
    torch.cuda.set_per_process_memory_fraction(1.0, 0)
    snap = work / "baseline_snapshot.pickle"
    info = {"path": str(snap), "oom": False, "error": None, "dumped": False}
    try:
        torch.cuda.memory._record_memory_history(max_entries=200_000, stacks="python")
        one(longest[0][1])
    except Exception as exc:  # noqa: BLE001 -- recorded; the snapshot is optional evidence
        info["oom"] = is_oom(exc)
        info["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    finally:
        try:
            torch.cuda.memory._dump_snapshot(str(snap))
            info["dumped"] = True
        except Exception as exc:  # noqa: BLE001
            info["dump_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        try:
            torch.cuda.memory._record_memory_history(enabled=None)
        except Exception:  # noqa: BLE001
            pass
    rep["snapshot"] = info
    save()
    print(f"[probe] snapshot: {info}", flush=True)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "sft_l1.json"))
    ap.add_argument("--out", required=True, help="mem_probe.json / mem_probe.md")
    ap.add_argument("--work-dir", required=True, help="baseline_snapshot.pickle")
    args = ap.parse_args(argv)
    run_probe(args)
    return 0            # "no option chosen" is a result recorded in mem_probe.json, not a crash


if __name__ == "__main__":
    sys.exit(main())
