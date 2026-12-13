"""SFT entry point: one role x mode, fixed round-1 settings, no search.

    cd training
    python -m sft.train --role seller --mode smoke \
        --prepared-dir <preprocess out> --model-dir <.cache/model/Qwen3.5-4B> \
        --out <out dir> [--ckpt-dir <Drive>/ckpt] [--dry-run]

Input is the output of `python -m marketdata.preprocess` (whole cleaned records + `samples`
index); training expands them turn by turn with `iter_samples` and builds labels with
`ChatTemplateTokenizer` (loss on the target assistant message only).

Output:  <out>/adapter/{adapter_config.json, adapter_model.safetensors}   (the submission form)
         <out>/metadata.json, <out>/train_log.jsonl, <out>/adapter_check.json
Intermediate checkpoints (optimizer, scheduler, RNG) go to --ckpt-dir only; re-running the same
command resumes from the latest one.  torch / transformers / peft are imported lazily.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from marketdata.preprocess import ChatTemplateTokenizer, iter_samples, load_prepared

from .adapter_check import check_adapter
from .config import (DEFAULT_CONFIG, ConfigRejected, RunSpec, config_hash, load_config,
                     make_run_spec)
from .l1_samples import eval_points, load_l1_samples, val_subset
from .metadata import (build_metadata, git_commit, hardware_info, sha256_file, write_metadata)
from .planning import plan_steps, sample_refs, select_records, warmup_steps


# ------------------------------------------------------------------ pure planning ---

def load_inputs(prepared_dir, role):
    d = Path(prepared_dir)
    files = {"train": d / f"{role}_train.jsonl", "val": d / f"{role}_val.jsonl"}
    for k, p in files.items():
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found: run `python -m marketdata.preprocess` first")
    stats_p = d / "preprocess_stats.json"
    stats = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.is_file() else {}
    return load_prepared(files["train"]), load_prepared(files["val"]), stats, files


def build_plan(spec: RunSpec, train_records, val_records) -> dict:
    cfg = spec.config
    recs = select_records(train_records, spec.max_records)
    if spec.mode == "smoke" and spec.max_records and len(recs) < spec.max_records:
        raise ValueError(f"smoke needs {spec.max_records} {spec.role} train records, found {len(recs)}")
    refs = sample_refs(recs, cfg.max_len)
    steps = plan_steps(refs, cfg.batch_tokens, cfg.seed, cfg.epochs)
    if spec.max_steps:
        steps = steps[:spec.max_steps]
    if not steps:
        raise ValueError("no training samples (all dropped by max_len?)")
    val_refs = sample_refs(val_records, cfg.max_len)[:spec.val_max_samples]
    return {"records": recs, "steps": steps, "val_refs": val_refs, "val_records": val_records,
            "warmup": warmup_steps(len(steps), cfg.warmup_ratio),
            "summary": {"train_records": len(recs), "train_samples": len(refs),
                        "total_steps": len(steps), "planned_tokens": sum(r[2] for s in steps for r in s),
                        "val_samples": len(val_refs), "warmup_steps": warmup_steps(len(steps), cfg.warmup_ratio)}}


def build_plan_l1(spec: RunSpec, train, val) -> dict:
    """L1 plan: samples are dicts from `load_l1_samples`; refs = (sample index, 0, n_tokens)."""
    cfg = spec.config
    refs = [(i, 0, s["n_tokens"]) for i, s in enumerate(train) if s["n_tokens"] <= cfg.max_len]
    steps = plan_steps(refs, cfg.batch_tokens, cfg.seed, cfg.epochs)
    if spec.max_steps:
        steps = steps[:spec.max_steps]
    if not steps:
        raise ValueError("no training samples (all dropped by max_len?)")
    sub, sub_hash = val_subset(val, 60)
    val_refs = [(i, 0, s["n_tokens"]) for i, s in enumerate(sub)]
    pts = eval_points(len(steps))
    return {"l1": True, "records": train, "steps": steps, "val_refs": val_refs, "val_records": sub,
            "eval_points": pts, "warmup": warmup_steps(len(steps), cfg.warmup_ratio),
            "summary": {"train_samples": len(refs), "total_steps": len(steps),
                        "planned_tokens": sum(r[2] for s in steps for r in s),
                        "val_samples": len(val_refs), "val_subset_hash": sub_hash,
                        "eval_points": pts, "warmup_steps": warmup_steps(len(steps), cfg.warmup_ratio)}}


def l1_data_fingerprint(files: dict) -> tuple[str, dict]:
    shas = {k: v["sha256"] for k, v in files.items()}
    return "sha256:" + "+".join(shas[k] for k in sorted(shas)), {k: dict(v) for k, v in files.items()}


def restore_rng(rng: dict):
    """Put back the RNG state saved by `_save_ckpt` (CPU + every CUDA device)."""
    import torch
    torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])


def data_fingerprint(files: dict, stats: dict) -> tuple[str, dict]:
    shas = {k: sha256_file(p) for k, p in files.items()}
    dh = stats.get("data_hash") or "sha256:" + "+".join(shas.values())
    return dh, {k: {"path": str(p), "sha256": shas[k]} for k, p in files.items()}


# ------------------------------------------------------------------ training ---

def _latest_ckpt(ckpt_dir: Path):
    if not ckpt_dir or not ckpt_dir.is_dir():
        return None
    done = sorted((p for p in ckpt_dir.glob("step_*") if (p / "DONE").exists()),
                  key=lambda p: int(p.name.split("_")[1]))
    return done[-1] if done else None


def _save_ckpt(ckpt_dir: Path, step, model, opt, sched, state, keep=2):
    import torch
    from peft import get_peft_model_state_dict
    d = ckpt_dir / f"step_{step}"
    tmp = ckpt_dir / f"tmp_{step}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.save({"lora": get_peft_model_state_dict(model), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "state": state,
                "rng": {"torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}},
               tmp / "state.pt")
    (tmp / "DONE").write_text("ok")
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)
    old = sorted(ckpt_dir.glob("step_*"), key=lambda p: int(p.name.split("_")[1]))[:-keep]
    for p in old:
        shutil.rmtree(p, ignore_errors=True)


def run_training(spec: RunSpec, plan: dict, *, model_dir, out_dir, ckpt_dir, data_hash, data_files,
                 repo_dir, resume=True):
    from .throughput import Slowdown, ThroughputGuard, set_alloc_conf
    alloc_conf = set_alloc_conf()           # before torch touches CUDA (R082 WSL slowdown)
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    from .kernels import kernel_status
    from .losses import chunked_ce_sum, shift_for_loss

    t_proc = time.time()
    cfg = spec.config
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
    torch.manual_seed(cfg.seed)
    dev = torch.device("cuda")
    from .memory import OffloadStats, apply_mem_cap, apply_tiled_mlp, backbone_context, describe
    mem_cap = apply_mem_cap(cfg.mem_cap_gib, torch)          # before any large allocation
    offload_stats = OffloadStats()
    tok = AutoTokenizer.from_pretrained(model_dir)
    enc = ChatTemplateTokenizer(tok)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0})
    kernels = kernel_status(model)
    print("[kernels]", json.dumps(kernels))
    print(f"[alloc] PYTORCH_CUDA_ALLOC_CONF={alloc_conf}")
    if not kernels["enabled"]:
        print("[WARNING] Qwen3.5 linear-attention fast path (flash-linear-attention + causal-conv1d) "
              "is NOT active: training will use the slow fallback.", file=sys.stderr)
    model.config.use_cache = False
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    peft_cfg = LoraConfig(r=cfg.r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                          target_modules=(cfg.target_modules if isinstance(cfg.target_modules, str)
                                          else list(cfg.target_modules)), use_dora=False,
                          bias="none", task_type="CAUSAL_LM")
    pm = get_peft_model(model, peft_cfg)
    pm.print_trainable_parameters()
    inner = pm.get_base_model()
    backbone, head_w = inner.model, inner.get_output_embeddings().weight
    n_tiled = apply_tiled_mlp(backbone.layers, cfg.mlp_tile)
    print("[memory]", json.dumps({**describe(cfg), "mem_cap": mem_cap, "tiled_mlp_layers": n_tiled}))
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = len(plan["steps"])
    sched = get_cosine_schedule_with_warmup(opt, plan["warmup"], total)

    def encode_ref(records, ref):
        ri, turn, _ = ref
        rec = records[ri]
        if plan.get("l1"):
            e = enc.encode(rec)
            if len(e["input_ids"]) > cfg.max_len:
                raise ValueError(f"{rec['id']} has {len(e['input_ids'])} tokens > max_len")
            return e
        sample = next(s for s in iter_samples({**rec, "samples": [{"turn": turn}]}, cfg.window_turns))
        e = enc.encode(sample)
        if len(e["input_ids"]) > cfg.max_len:
            raise ValueError(f"{sample['id']} has {len(e['input_ids'])} tokens > max_len")
        return e

    def sample_loss(e):
        ids = torch.tensor([e["input_ids"]], device=dev)
        labels = torch.tensor(e["labels"], device=dev)
        with backbone_context(cfg, offload_stats):    # no-op unless cfg.offload_activations
            hidden = backbone(input_ids=ids, use_cache=False).last_hidden_state[0]
        h, y = shift_for_loss(hidden, labels)
        return chunked_ce_sum(h, head_w, y, cfg.ce_chunk)

    # ---- self-check: our chunked loss == the model's own loss on one short sample ----
    with torch.no_grad():
        e0 = encode_ref(plan["records"], plan["steps"][0][0])
        n = min(len(e0["input_ids"]), 512)
        ids = torch.tensor([e0["input_ids"][:n]], device=dev)
        lab = torch.full((n,), -100, device=dev)
        lab[n // 2:] = ids[0, n // 2:]
        h_sh, y_sh = shift_for_loss(backbone(input_ids=ids, use_cache=False).last_hidden_state[0], lab)
        mine, k = chunked_ce_sum(h_sh, head_w, y_sh, cfg.ce_chunk)
        ref_loss = pm(input_ids=ids, labels=lab.unsqueeze(0)).loss
        rel = abs(float(mine / k) - float(ref_loss)) / max(1e-6, float(ref_loss))
        print(f"[ce-check] chunked={float(mine / k):.5f} model={float(ref_loss):.5f} rel_err={rel:.2e}")
        if rel > 2e-2:
            raise RuntimeError("chunked cross-entropy disagrees with the model's own loss; stop")

    # ---- resume ----
    state = {"step": 0, "tokens": 0, "train_s": 0.0, "wall_s": 0.0, "log": [], "val": [], "peak_gb": 0.0,
             "cfg_hash": config_hash(spec), "data_hash": data_hash}
    latest = _latest_ckpt(ckpt_dir) if (resume and ckpt_dir) else None
    if latest:
        ck = torch.load(latest / "state.pt", map_location="cpu", weights_only=False)
        if ck["state"]["cfg_hash"] != state["cfg_hash"] or ck["state"]["data_hash"] != data_hash:
            raise RuntimeError(f"{latest}: config or data changed since this checkpoint; refusing to resume")
        set_peft_model_state_dict(pm, ck["lora"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        restore_rng(ck["rng"])
        print(f"[resume] from {latest.name}: step {state['step']}/{total}")

    log_f = (out_dir / "train_log.jsonl").open("a", encoding="utf-8")
    guard = ThroughputGuard(ref=state.get("tput_ref"))

    def evaluate():
        pm.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for ref in plan["val_refs"]:
                s, n = sample_loss(encode_ref(plan["val_records"], ref))
                tot, cnt = tot + float(s), cnt + n
        pm.train()
        return tot / max(1, cnt)

    wall_before = state["wall_s"]          # wall time of earlier sessions (resume)
    torch.cuda.reset_peak_memory_stats()
    pm.train()
    if state["step"] == 0:
        v = evaluate()
        state["val"].append({"step": 0, "val_loss": v})
        print(f"[val] step 0 val_loss={v:.4f}")
    while state["step"] < total:
        t0 = time.time()
        step = plan["steps"][state["step"]]
        encoded = [encode_ref(plan["records"], r) for r in step]
        n_tgt = sum(sum(1 for x in e["labels"][1:] if x != -100) for e in encoded)
        loss_sum, n_tok = 0.0, 0
        for e in encoded:
            s, _ = sample_loss(e)
            (s / n_tgt).backward()
            loss_sum += float(s)
            n_tok += len(e["input_ids"])
        gn = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        state["step"] += 1
        state["tokens"] += n_tok
        state["train_s"] += dt
        state["wall_s"] = wall_before + time.time() - t_proc
        state["peak_gb"] = max(state["peak_gb"], torch.cuda.max_memory_allocated() / 2**30)
        rec = {"step": state["step"], "loss": loss_sum / n_tgt, "grad_norm": float(gn),
               "lr": sched.get_last_lr()[0], "tokens": n_tok, "samples": len(step),
               "tok_per_s": n_tok / dt, "peak_gb": round(state["peak_gb"], 2)}
        if cfg.offload_activations:
            rec["offload"] = offload_stats.as_dict()       # cumulative; pin_fallbacks > 0 = pageable
        state["log"].append(rec)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(f"[step {state['step']}/{total}] loss={rec['loss']:.4f} gn={rec['grad_norm']:.2f} "
              f"tok/s={rec['tok_per_s']:.0f} peak={rec['peak_gb']:.1f}GB")
        slow = guard.observe(rec["tok_per_s"])
        state["tput_ref"] = guard.ref
        if slow:
            # the step itself finished correctly: keep it, then stop so a fresh process resumes
            log_f.close()
            if ckpt_dir and state["step"] < total:
                _save_ckpt(ckpt_dir, state["step"], pm, opt, sched, state)
            raise Slowdown(f"step {state['step']}: {slow}; "
                           + ("checkpoint saved -- re-run the same command to resume in a fresh process"
                              if ckpt_dir else "no --ckpt-dir, nothing saved"))
        if (state["step"] in plan["eval_points"]) if plan.get("l1") else \
                (state["step"] % spec.eval_every == 0 or state["step"] == total):
            v = evaluate()
            state["val"].append({"step": state["step"], "val_loss": v})
            print(f"[val] step {state['step']} val_loss={v:.4f}")
        if ckpt_dir and (state["step"] % spec.ckpt_every == 0) and state["step"] < total:
            _save_ckpt(ckpt_dir, state["step"], pm, opt, sched, state)

    state["wall_s"] = wall_before + time.time() - t_proc
    # ---- export: exactly adapter_config.json + adapter_model.safetensors ----
    adapter = out_dir / "adapter"
    shutil.rmtree(adapter, ignore_errors=True)
    pm.save_pretrained(adapter, safe_serialization=True)
    for p in adapter.iterdir():
        if p.name not in ("adapter_config.json", "adapter_model.safetensors"):
            p.unlink() if p.is_file() else shutil.rmtree(p)
    cfg_p = adapter / "adapter_config.json"
    ac = json.loads(cfg_p.read_text(encoding="utf-8"))
    ac["base_model_name_or_path"] = cfg.base_model          # not the local download path
    cfg_p.write_text(json.dumps(ac, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"state": state, "kernels": kernels, "adapter": adapter}


def finish(spec, plan, result, *, out_dir, data_hash, data_files, repo_dir):
    """Adapter check + metadata (CPU only; also used by tests with a fake result)."""
    st = result["state"]
    rep = check_adapter(result["adapter"])
    (Path(out_dir) / "adapter_check.json").write_text(
        json.dumps(rep.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    val = st["val"]
    md = build_metadata(
        role=spec.role, mode=spec.mode, data_hash=data_hash, config_hash=config_hash(spec),
        git=git_commit(repo_dir), steps=st["step"],
        val_loss={"history": val, "initial": val[0]["val_loss"] if val else None,
                  "final": val[-1]["val_loss"] if val else None},
        hardware=hardware_info(), wall_time_s=st["wall_s"],
        safetensors_sha256=sha256_file(Path(result["adapter"]) / "adapter_model.safetensors"),
        peak_mem_gb=round(st["peak_gb"], 2),
        tokens_per_s=round(st["tokens"] / st["train_s"], 1) if st["train_s"] else None,
        kernels=result["kernels"], config=spec.to_dict(), data_files=data_files,
        adapter_check=rep.to_dict(), extra={"plan": plan["summary"], "tokens_trained": st["tokens"]})
    write_metadata(out_dir, md)
    return md, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sft.train", description=__doc__.splitlines()[0])
    ap.add_argument("--role", required=True)
    ap.add_argument("--mode", required=True, choices=["smoke", "full"])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--prepared-dir", help="R012 path: output of marketdata.preprocess")
    src.add_argument("--samples-dir", help="L1 path: dir with train.jsonl.gz, val.jsonl.gz, manifest.json (R081)")
    ap.add_argument("--model-dir", help="local Qwen3.5-4B (download.sh); required unless --dry-run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-dir", default=None, help="intermediate checkpoints (Drive); enables resume")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--repo-dir", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--allow-approx-tokens", action="store_true",
                    help="accept data preprocessed without a tokenizer (dry runs / tests only)")
    ap.add_argument("--dry-run", action="store_true", help="validate config + data, print the plan, exit")
    a = ap.parse_args(argv)
    try:
        spec = make_run_spec(load_config(a.config), a.role, a.mode)
    except ConfigRejected as exc:
        print("CONFIG REJECTED:\n  - " + "\n  - ".join(exc.problems), file=sys.stderr)
        return 2
    if a.samples_dir:
        train, val, files = load_l1_samples(Path(a.samples_dir))
        plan = build_plan_l1(spec, train, val)
        data_hash, data_files = l1_data_fingerprint(files)
    else:
        train, val, stats, files = load_inputs(a.prepared_dir, a.role)
        if stats.get("token_counter") != ChatTemplateTokenizer.name and not a.allow_approx_tokens:
            print(f"prepared data used token_counter={stats.get('token_counter')!r}; rerun preprocess with "
                  "--tokenizer so n_tokens / max_len are exact (or --allow-approx-tokens for a dry run)",
                  file=sys.stderr)
            return 2
        plan = build_plan(spec, train, val)
        data_hash, data_files = data_fingerprint(files, stats)
    print(json.dumps({"spec": spec.to_dict(), "config_hash": config_hash(spec), "data_hash": data_hash,
                      "plan": plan["summary"]}, indent=2))
    if a.dry_run:
        return 0
    if not a.model_dir:
        print("--model-dir is required", file=sys.stderr)
        return 2
    result = run_training(spec, plan, model_dir=a.model_dir, out_dir=a.out, ckpt_dir=a.ckpt_dir,
                          data_hash=data_hash, data_files=data_files, repo_dir=a.repo_dir,
                          resume=not a.no_resume)
    md, rep = finish(spec, plan, result, out_dir=a.out, data_hash=data_hash, data_files=data_files,
                     repo_dir=a.repo_dir)
    print(f"[done] steps={md['steps']} peak={md['peak_mem_gb']}GB tok/s={md['tokens_per_s']} "
          f"gpu_h={md['gpu_h']:.3f} kernels_enabled={md['kernels'].get('enabled')} adapter_ok={rep.ok}")
    if not rep.ok:
        print("ADAPTER CHECK FAILED:\n  - " + "\n  - ".join(rep.errors), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
