"""SFT run outside Colab (e.g. the lab GPU): the same steps as notebooks/02_sft.ipynb, plus the
GPU-h ledger manifest, written at start, every minute, and at the end (also on failure).

    python -m adlresearch.sft_run --role seller --mode smoke --cache-dir ~/adl_cache --work-dir ~/adl_work

Steps (each calls `training/`, which stays independent of this package):
  1. training/download.sh            dataset + base model at pinned revisions (skip: --skip-download)
  2. prefix check                    ~50 samples with the real tokenizer; any PrefixMismatch stops
  3. preprocess (07)                 reused if <work>/prepared/<mode>/preprocess_stats.json exists
  4. sft.train                       resumes from <work>/sft_ckpt/... after an interruption
  5. adapter checks                  sft.adapter_check + the official check_lora
  6. vLLM load test                  sft.vllm_check (adapter applied, tool calls parse)
Re-running the same command after a crash continues: finished steps are skipped or resume.
``--run-id`` replaces the default run id (R012 smoke / R030 seller / R031 buyer); an id that another
run directory already uses, or a run that is already completed, is refused.

L1 (EXPERIMENT_PLAN_LORA_L1; buyer, lab 3090 only, milestone ``L1`` in experiments/lab_caps.yaml):
    python -m adlresearch.sft_run --milestone L1 --mode gate --cache-dir ~/adl_cache --work-dir ~/adl_work
        R082: download.sh (model only) -> training/sft/gate2_l1.py (G1-G11) -> runs/R082/gate2.{json,md}
    python -m adlresearch.sft_run --milestone L1 --mode recheck --cache-dir ~/adl_cache --work-dir ~/adl_work
        R082b: gate2_l1 --phases hf1 --scope hf1 (G1/G3/G4/G6/G7 only) -> runs/R082b/gate2.{json,md}
    python -m adlresearch.sft_run --milestone L1 --mode probe --cache-dir ~/adl_cache --work-dir ~/adl_work
        R082m: sft.mem_probe (E1 memory probe) -> runs/R082m/mem_probe.{json,md}
    python -m adlresearch.sft_run --milestone L1 --mode recheck_mem --l1-config offload|tiled --cache-dir ... --work-dir ...
        R082c: as R082b (hf1 only, G1/G3/G4/G6/G7, thresholds unchanged) with training/configs/sft_l1_<offload|tiled>.json
    python -m adlresearch.sft_run --milestone L1 --mode full --l1-config offload --approved-full --declared-gpu-h <h> ...
        R083 (ticket 04): sft.train --samples-dir runs/R081 --config training/configs/sft_l1_offload.json + adapter checks
        R088 (--mode relabel, plan §7.7): as R083 with runs/R088D (contention-aware labels; G-B PASS required)
        R093 (--mode dagger, plan §7.8): as R088 with runs/R092 (R088D + R088's own E7 contexts; G-B PASS required)
    python -m adlresearch.sft_run --milestone NP3-BUYER --mode quality --l1-config offload --approved-full ...
        R110 (EXPERIMENT_PLAN_BUYER_Q_01): the R093 recipe on runs/R109 (R092 with rule Q's labels; G-B PASS required)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .budget import BudgetLedger, is_lab_gpu, ledger_for
from .errors import ResearchError
from .hashing import hash_file
from .manifest import MANIFEST_SCHEMA, detect_gpu, git_state, package_versions, write_manifest

MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
SMOKE_PREPROCESS_RECORDS = 400
PROBE_RECORDS = 40
PROBE_N = 50
HEARTBEAT_S = 60.0
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
STEPS = ("download", "prefix_check", "preprocess", "train", "adapter_check", "vllm_check")


class StepFailed(ResearchError):
    pass


def run_id_for(role: str, mode: str, run_id: str | None = None) -> str:
    """Default mapping: smoke -> R012, full seller/buyer -> R030 / R031. ``run_id`` overrides it
    (e.g. a new id for the M3 sampled variant)."""
    if run_id:
        if not RUN_ID_RE.match(run_id):
            raise ResearchError(f"invalid --run-id {run_id!r}: use letters, digits, '_' or '-' (it names a directory)")
        return run_id
    return "R012" if mode == "smoke" else {"seller": "R030", "buyer": "R031"}[role]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _Ledger:
    """One manifest per SFT run; GPU-h = wall time of every session of this command x gpu_count."""

    def __init__(self, run_dir: Path, base: dict, gpu_count: int):
        self.run_dir = run_dir
        self.base = base
        self.gpu_count = gpu_count
        self.t0 = time.time()
        prev = {}
        p = run_dir / "manifest.json"
        if p.exists():
            prev = json.loads(p.read_text(encoding="utf-8"))
        self.prev_wall = float(prev.get("wall_time_s") or 0.0)
        self.started_at = prev.get("started_at") or _now()
        self.sessions = list(prev.get("sessions") or [])
        for s in self.sessions:  # a session that never closed was lost (crash / reboot)
            if s.get("status") == "running":
                s["status"] = "lost"
        self.sessions.append({"started_at": _now(), "status": "running", "wall_time_s": 0.0})
        self.extra: dict = {}
        self._lock = threading.Lock()

    def write(self, status: str) -> Path:
        with self._lock:
            wall = time.time() - self.t0
            self.sessions[-1].update(wall_time_s=round(wall, 1), status=status,
                                     ended_at=None if status == "running" else _now())
            total = self.prev_wall + wall
            m = {**self.base, **self.extra, "status": status, "sessions": self.sessions,
                 "wall_time_s": round(total, 1), "gpu_h": total / 3600.0 * self.gpu_count,
                 "started_at": self.started_at, "written_at": _now()}
            return write_manifest(self.run_dir, m)


def _heartbeat(ledger: _Ledger, stop: threading.Event, every: float) -> None:
    while not stop.wait(every):
        ledger.write("running")


def _sh(argv: list[str], cwd: Path, log) -> None:
    print("$ " + " ".join(map(str, argv)), flush=True)
    log.write("$ " + " ".join(map(str, argv)) + "\n")
    p = subprocess.Popen([str(a) for a in argv], cwd=str(cwd), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
        log.write(line)
    if p.wait() != 0:
        raise StepFailed(f"command failed ({p.returncode}): {' '.join(map(str, argv))}")


def official_check_lora(repo: Path, adapter: Path, role: str) -> list[str]:
    """Errors from the official scripts/check_submission.py LoRA rule (loaded by path, not modified)."""
    spec = importlib.util.spec_from_file_location("check_submission", repo / "scripts" / "check_submission.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    rep = mod.Report()
    mod.check_lora(adapter, role, rep)
    return list(rep.errors)


def run(role: str, mode: str, *, repo: Path, cache_dir: Path, work_dir: Path, runs_dir: Path,
        declared_gpu_h: float, approved_full: bool = False, skip_download: bool = False,
        gpu_count: int = 1, heartbeat_s: float = HEARTBEAT_S, steps: tuple[str, ...] = STEPS,
        python: str = sys.executable, run_id: str | None = None) -> Path:
    if mode == "full" and not approved_full:
        raise ResearchError("full SFT spends GPU-h: pass --approved-full only with the user's approval")
    custom_id = bool(run_id)
    run_id = run_id_for(role, mode, run_id)
    run_dir = runs_dir / f"{run_id}_sft_{role}_{mode}"
    if custom_id:   # an explicit id must be new (the default R012 is shared by the seller and buyer smoke runs)
        for path, m in BudgetLedger(runs_dir).manifest_paths():
            if m.get("run_id") == run_id and path.parent.resolve() != run_dir.resolve():
                raise ResearchError(f"run id {run_id} is already used by {path}; pick a new --run-id")
    prev = run_dir / "manifest.json"
    if prev.exists() and json.loads(prev.read_text(encoding="utf-8")).get("status") == "completed":
        raise ResearchError(f"{run_dir} is already completed; use a new run id instead of overwriting")
    # resuming: this run's earlier sessions are covered by its own declared budget
    gpu = detect_gpu()
    milestone = "M1b" if mode == "smoke" else "M3"
    ledger_for(gpu, milestone, runs_dir, caps_path=repo / "experiments" / "lab_caps.yaml",
               exclude_run_ids=(run_id,)).check(declared_gpu_h)

    training = repo / "training"
    model_dir = cache_dir / "model" / "Qwen3.5-4B"
    data_dir = cache_dir / "data"
    probe_dir = work_dir / "prefix_probe"
    prep_dir = work_dir / "prepared" / mode
    out_dir = work_dir / "sft" / f"{run_id}_{role}_{mode}"
    ckpt_dir = work_dir / "sft_ckpt" / f"{run_id}_{role}_{mode}"
    for d in (cache_dir, work_dir, out_dir, ckpt_dir, runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    git = git_state(repo)
    base = {"schema": MANIFEST_SCHEMA, "run_id": run_id, "milestone": milestone,
            "kind": "sft", "role": role, "phase": None, "mode": mode,
            "git_commit": git["commit"], "git_dirty": git["dirty"], "declared_gpu_h": declared_gpu_h,
            "package_versions": package_versions(), "gpu_model": gpu, "gpu_count": gpu_count,
            "outputs": {"out_dir": str(out_dir), "ckpt_dir": str(ckpt_dir), "prepared_dir": str(prep_dir)}}
    ledger = _Ledger(run_dir, base, gpu_count)
    ledger.write("running")
    stop = threading.Event()
    hb = threading.Thread(target=_heartbeat, args=(ledger, stop, heartbeat_s), daemon=True)
    hb.start()
    status = "failed"
    log = (out_dir / "sft_run.log").open("a", encoding="utf-8")
    try:
        if "download" in steps and not skip_download:
            _sh(["bash", str(training / "download.sh"), "--cache-dir", str(cache_dir)], repo, log)
        if "prefix_check" in steps:
            _sh([python, "-m", "marketdata.preprocess", "--data", data_dir, "--out", probe_dir,
                 "--max-records", PROBE_RECORDS], training, log)
            _sh([python, "-m", "sft.prefix_check", "--prepared-dir", probe_dir, "--tokenizer", model_dir,
                 "-n", PROBE_N], training, log)
        if "preprocess" in steps:
            if (prep_dir / "preprocess_stats.json").exists():
                print(f"reusing {prep_dir}", flush=True)
            else:
                limit = ["--max-records", SMOKE_PREPROCESS_RECORDS] if mode == "smoke" else []
                _sh([python, "-m", "marketdata.preprocess", "--data", data_dir, "--out", prep_dir,
                     "--max-len", 16384, "--tokenizer", model_dir, "--tokenizer-revision", MODEL_REVISION,
                     *limit], training, log)
            ledger.extra["preprocess_stats"] = json.loads((prep_dir / "preprocess_stats.json").read_text(encoding="utf-8")).get("roles")
        if "train" in steps:
            _sh([python, "-m", "sft.train", "--role", role, "--mode", mode, "--prepared-dir", prep_dir,
                 "--model-dir", model_dir, "--out", out_dir, "--ckpt-dir", ckpt_dir], training, log)
            md = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
            ledger.extra.update({
                "config_hash": md.get("config_hash"), "config": md.get("config"),
                "artifact_hashes": {"adapter": {"path": str(out_dir / "adapter"), "sha256": md.get("safetensors_sha256")}},
                "extra_hashes": {"data_hash": md.get("data_hash")},
                "sft": {k: md.get(k) for k in ("steps", "peak_mem_gb", "tokens_per_s", "kernels", "val_loss")}})
        if "adapter_check" in steps:
            _sh([python, "-m", "sft.adapter_check", out_dir / "adapter"], training, log)
            errors = official_check_lora(repo, out_dir / "adapter", role)
            ledger.extra["official_check_lora_errors"] = errors
            if errors:
                raise StepFailed(f"official check_lora rejected the adapter: {errors}")
        if "vllm_check" in steps:
            vllm = Path(python).parent / "vllm"
            _sh([python, "-m", "sft.vllm_check", "--adapter", out_dir / "adapter", "--model-dir", model_dir,
                 "--prepared-dir", prep_dir, "--role", role, "-n", 8, "--out", out_dir / "vllm_check.json",
                 *(["--vllm", vllm] if vllm.exists() else [])], training, log)
            vc = json.loads((out_dir / "vllm_check.json").read_text(encoding="utf-8"))
            ledger.extra["vllm_check"] = {k: vc.get(k) for k in ("passed", "adapter_effective", "parse_rate", "n_differ_from_base")}
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        stop.set()
        hb.join(timeout=5)
        path = ledger.write(status)
        log.close()
        m = json.loads(path.read_text(encoding="utf-8"))
        rest = ledger_for(gpu, milestone, runs_dir, caps_path=repo / "experiments" / "lab_caps.yaml").remaining()
        print(f"[ledger] {run_id} {status}: {m['gpu_h']:.2f} GPU-h -> {path} | remaining {rest:.2f} GPU-h", flush=True)
    return run_dir


# ------------------------------------------------------------------ L1 (EXPERIMENT_PLAN_LORA_L1) ---

L1_MILESTONE = "L1"
Q_MILESTONE = "NP3-BUYER"       # R110: its own cap in lab_caps.yaml, not the L1 one
# R082 = Gate 2 (ticket 03); R082b = hf1-only recheck after the R082 WSL slowdown (G1/G3/G4/G6/G7,
# plan §14.2); R082m = E1 memory probe (refine-logs/L1_MEMORY_E0_REPORT.md §4); R082c = the same hf1
# recheck under the fixed 22 GiB PyTorch budget, with the memory config the user picks after R082m
# (--l1-config); R083 = pilot SFT; R088 = R083 with the contention-aware labels of runs/R088D (plan §7.7);
# R093 = R088 with runs/R092 (DAgger endgame data, plan §7.8)
L1_RUN_IDS = {"gate": "R082", "recheck": "R082b", "recheck_mem": "R082c", "probe": "R082m", "full": "R083",
              "relabel": "R088", "dagger": "R093", "quality": "R110"}
L1_STEPS = {"gate": ("download", "gate2"), "recheck": ("download", "gate2"), "recheck_mem": ("download", "gate2"),
            "probe": ("download", "probe"), "full": ("download", "train", "adapter_check"),
            "relabel": ("download", "train", "adapter_check"), "dagger": ("download", "train", "adapter_check"),
            "quality": ("download", "train", "adapter_check")}
L1_TRAIN_MODES = ("full", "relabel", "dagger", "quality")   # spend the training budget: --approved-full, ckpt dir
L1_SAMPLES = {"full": "R081", "relabel": "R088D", "dagger": "R092",
              "quality": "R109"}   # default dataset per mode (runs/<id>)
L1_GATE2_ARGS = {"gate": [], "recheck": ["--phases", "hf1", "--scope", "hf1", "--run-id", "R082b"],
                 "recheck_mem": ["--phases", "hf1", "--scope", "hf1", "--run-id", "R082c"]}
L1_DEFAULT_DECLARED = {"gate": 1.0, "recheck": 0.6, "recheck_mem": 0.3,
                       "probe": 0.15}   # R082 measured 1.22 h; full needs an explicit value
# --l1-config: required by recheck_mem (R082c) and full (R083) -- the plain sft_l1.json exceeds the
# 22 GiB PyTorch budget on the longest samples (R082b G3 INVALID; R082c PASS with offload, E0 report
# §11); gate / recheck / probe keep sft_l1.json and refuse the flag
L1_CONFIGS = {"offload": "sft_l1_offload.json", "tiled": "sft_l1_tiled.json"}
L1_CONFIG_MODES = ("recheck_mem", "full", "relabel", "dagger", "quality")


def l1_milestone(mode: str) -> str:
    return Q_MILESTONE if mode == "quality" else L1_MILESTONE


def check_l1_dataset(samples_dir: Path, expect_run_id: str) -> dict:
    """R088 trains only on a finished R088D: quality.json names the expected dataset, G-B is PASS (tokcheck
    done) and train / val files still have the hashes G-B saw."""
    q_path = samples_dir / "quality.json"
    if not q_path.exists():
        raise ResearchError(f"{samples_dir}: no quality.json (run adlresearch.l1data build + tokcheck first)")
    q = json.loads(q_path.read_text(encoding="utf-8"))
    if q.get("run_id") != expect_run_id:
        raise ResearchError(f"{samples_dir}: dataset is {q.get('run_id')!r}, expected {expect_run_id}")
    if (q.get("gate") or {}).get("verdict") != "PASS":
        raise ResearchError(f"{samples_dir}: G-B is {(q.get('gate') or {}).get('verdict')!r}, not PASS (tokcheck?)")
    for name, f in (q.get("files") or {}).items():
        got = hash_file(samples_dir / f"{name}.jsonl.gz")
        if got != f["sha256"]:
            raise ResearchError(f"{samples_dir}/{name}.jsonl.gz: {got} != G-B's {f['sha256']}")
    return q


def run_l1(mode: str, *, repo: Path, cache_dir: Path, work_dir: Path, runs_dir: Path,
           declared_gpu_h: float, samples_dir: Path | None = None, approved_full: bool = False,
           skip_download: bool = False, gpu_count: int = 1, heartbeat_s: float = HEARTBEAT_S,
           steps: tuple[str, ...] | None = None, python: str = sys.executable,
           l1_config: str | None = None) -> Path:
    """L1 buyer runs on the lab 3090 only (plan §8): ``gate`` = R082 (training/sft/gate2_l1.py),
    ``full`` = R083 (sft.train --samples-dir).  Refused without the user's ``L1`` cap in
    experiments/lab_caps.yaml (this code never writes that file).  ``recheck_mem`` = R082c and
    ``full`` = R083 need ``l1_config`` (offload | tiled -> training/configs/sft_l1_<name>.json); the
    other modes refuse it and keep sft_l1.json."""
    if mode not in L1_RUN_IDS:
        raise ResearchError(f"L1 mode must be one of {sorted(L1_RUN_IDS)}, got {mode!r}")
    if mode in L1_CONFIG_MODES and l1_config not in L1_CONFIGS:
        raise ResearchError(f"--mode {mode} needs --l1-config {' or '.join(L1_CONFIGS)}, got {l1_config!r}")
    if mode not in L1_CONFIG_MODES and l1_config is not None:
        raise ResearchError(f"--l1-config is only for --mode {' / '.join(L1_CONFIG_MODES)}; {mode} uses sft_l1.json")
    if mode in L1_TRAIN_MODES and not approved_full:
        raise ResearchError(f"{L1_RUN_IDS[mode]} (full L1 SFT) spends GPU-h: pass --approved-full only with the "
                            "user's approval")
    run_id = L1_RUN_IDS[mode]
    gpu = detect_gpu()
    if not is_lab_gpu(gpu):
        raise ResearchError(f"L1 runs only on the lab RTX 3090 (plan §8, AGENTS.md #12 exception); found GPU {gpu!r}")
    run_dir = runs_dir / run_id
    prev = run_dir / "manifest.json"
    if prev.exists() and json.loads(prev.read_text(encoding="utf-8")).get("status") == "completed":
        raise ResearchError(f"{run_dir} is already completed; use a new run id instead of overwriting")
    # earlier sessions of this run are covered by its own declared budget (resume)
    milestone = l1_milestone(mode)
    ledger_for(gpu, milestone, runs_dir, caps_path=repo / "experiments" / "lab_caps.yaml",
               exclude_run_ids=(run_id,)).check(declared_gpu_h)

    steps = L1_STEPS[mode] if steps is None else steps
    training = repo / "training"
    model_dir = cache_dir / "model" / "Qwen3.5-4B"
    samples_dir = samples_dir or repo / "runs" / L1_SAMPLES.get(mode, "R081")
    dataset_q = (check_l1_dataset(samples_dir, L1_SAMPLES[mode]) if mode in ("relabel", "dagger", "quality") else None)
    config = training / "configs" / (L1_CONFIGS[l1_config] if l1_config else "sft_l1.json")
    l1_work = work_dir / run_id
    out_dir = run_dir if mode in L1_GATE2_ARGS or mode == "probe" else work_dir / "sft" / f"{run_id}_buyer_full"
    ckpt_dir = work_dir / "sft_ckpt" / f"{run_id}_buyer_full"
    for d in (cache_dir, l1_work, out_dir, runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    git = git_state(repo)
    base = {"schema": MANIFEST_SCHEMA, "run_id": run_id, "milestone": milestone,
            "kind": "sft", "role": "buyer",
            "phase": "gate2" if mode in L1_GATE2_ARGS else ("probe" if mode == "probe" else "train"), "mode": mode,
            "git_commit": git["commit"], "git_dirty": git["dirty"], "declared_gpu_h": declared_gpu_h,
            "package_versions": package_versions(), "gpu_model": gpu, "gpu_count": gpu_count,
            "inputs": {"samples_dir": str(samples_dir), "config": str(config), "model_dir": str(model_dir),
                       **({"l1_config": l1_config} if l1_config else {})},
            "outputs": {"out_dir": str(out_dir), "work_dir": str(l1_work),
                        **({"ckpt_dir": str(ckpt_dir)} if mode in L1_TRAIN_MODES else {})}}
    if dataset_q is not None:
        base["inputs"]["dataset"] = {"run_id": dataset_q["run_id"], "label_rule": dataset_q.get("label_rule"),
                                     "files": dataset_q["files"]}
    ledger = _Ledger(run_dir, base, gpu_count)
    ledger.write("running")
    stop = threading.Event()
    hb = threading.Thread(target=_heartbeat, args=(ledger, stop, heartbeat_s), daemon=True)
    hb.start()
    status = "failed"
    log = (l1_work / "sft_run.log").open("a", encoding="utf-8")
    try:
        if "download" in steps and not skip_download:
            _sh(["bash", str(training / "download.sh"), "--cache-dir", str(cache_dir), "--skip-data"], repo, log)
        if "gate2" in steps:
            vllm = Path(python).parent / "vllm"
            try:
                _sh([python, "-m", "sft.gate2_l1", "--samples-dir", samples_dir, "--model-dir", model_dir,
                     "--config", config, "--out", out_dir, "--work-dir", l1_work, *L1_GATE2_ARGS[mode],
                     *(["--vllm", vllm] if vllm.exists() else [])], training, log)
            finally:
                g = out_dir / "gate2.json"
                if g.exists():
                    rep = json.loads(g.read_text(encoding="utf-8"))
                    ledger.extra["gate2"] = {"verdict": rep.get("verdict"),
                                             "checks": {k: c.get("status") for k, c in (rep.get("checks") or {}).items()},
                                             "reestimate_total_gpu_h": (rep.get("reestimate") or {}).get("total_gpu_h")}
        if "probe" in steps:
            try:
                _sh([python, "-m", "sft.mem_probe", "--samples-dir", samples_dir, "--model-dir", model_dir,
                     "--config", config, "--out", out_dir, "--work-dir", l1_work], training, log)
            finally:
                pj = out_dir / "mem_probe.json"
                if pj.exists():
                    rep = json.loads(pj.read_text(encoding="utf-8"))
                    ledger.extra["mem_probe"] = {"chosen": rep.get("chosen"),
                                                 "judged": {k: v.get("status") for k, v in (rep.get("judged") or {}).items()}}
        if "train" in steps:
            _sh([python, "-m", "sft.train", "--role", "buyer", "--mode", "full", "--samples-dir", samples_dir,
                 "--config", config, "--model-dir", model_dir, "--out", out_dir, "--ckpt-dir", ckpt_dir], training, log)
            md = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
            ledger.extra.update({
                "config_hash": md.get("config_hash"), "config": md.get("config"),
                "artifact_hashes": {"adapter": {"path": str(out_dir / "adapter"), "sha256": md.get("safetensors_sha256")}},
                "extra_hashes": {"data_hash": md.get("data_hash")},
                "sft": {k: md.get(k) for k in ("steps", "peak_mem_gb", "tokens_per_s", "kernels", "val_loss")}})
        if "adapter_check" in steps:
            _sh([python, "-m", "sft.adapter_check", out_dir / "adapter"], training, log)
            errors = official_check_lora(repo, out_dir / "adapter", "buyer")
            ledger.extra["official_check_lora_errors"] = errors
            if errors:
                raise StepFailed(f"official check_lora rejected the adapter: {errors}")
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        stop.set()
        hb.join(timeout=5)
        path = ledger.write(status)
        log.close()
        m = json.loads(path.read_text(encoding="utf-8"))
        rest = ledger_for(gpu, milestone, runs_dir, caps_path=repo / "experiments" / "lab_caps.yaml").remaining()
        print(f"[ledger] {run_id} {status}: {m['gpu_h']:.2f} GPU-h -> {path} | {milestone} remaining {rest:.2f} GPU-h", flush=True)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--milestone", default=None, choices=[L1_MILESTONE, Q_MILESTONE],
                    help="L1: buyer grounding SFT on the lab 3090 (--mode gate = R082, recheck = R082b, "
                         "recheck_mem = R082c, probe = R082m, full = R083, relabel = R088, dagger = R093); "
                         "NP3-BUYER: --mode quality only (R110)")
    ap.add_argument("--role", default=None, choices=["seller", "buyer"], help="required unless --milestone L1 (buyer)")
    ap.add_argument("--mode", required=True,
                    choices=["smoke", "full", "gate", "recheck", "recheck_mem", "probe", "relabel", "dagger", "quality"])
    ap.add_argument("--l1-config", default=None, choices=sorted(L1_CONFIGS),
                    help="L1 --mode recheck_mem / full only (required there): training/configs/sft_l1_<name>.json")
    ap.add_argument("--samples-dir", default=None,
                    help="L1 only: samples (default <repo>/runs/R081; relabel: runs/R088D; dagger: runs/R092; quality: runs/R109)")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--cache-dir", required=True, help="dataset + model download (~9 GB)")
    ap.add_argument("--work-dir", required=True, help="prepared data, adapter, checkpoints, logs")
    ap.add_argument("--runs-dir", default="runs", help="GPU-h ledger (runs/**/manifest.json)")
    ap.add_argument("--declared-gpu-h", type=float, default=None,
                    help="budget this run may use (default 1.0 for smoke; required for full)")
    ap.add_argument("--approved-full", action="store_true", help="full SFT: only with the user's approval")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--gpu-count", type=int, default=1)
    ap.add_argument("--run-id", default=None,
                    help="run id (default: R012 for smoke, R030 seller / R031 buyer for full); "
                         "use a new id for e.g. the M3 sampled variant")
    a = ap.parse_args(argv)
    declared = a.declared_gpu_h
    if a.milestone in (L1_MILESTONE, Q_MILESTONE):
        if a.role not in (None, "buyer"):
            ap.error("--milestone L1 trains the buyer only")
        if a.mode not in L1_RUN_IDS:
            ap.error(f"--milestone L1 needs --mode {' or '.join(sorted(L1_RUN_IDS))}")
        if a.milestone != l1_milestone(a.mode):
            ap.error(f"--mode {a.mode} belongs to --milestone {l1_milestone(a.mode)}")
        if a.run_id:
            ap.error(f"--milestone L1 uses the fixed run ids {L1_RUN_IDS}")
        if a.mode in L1_CONFIG_MODES and a.l1_config is None:
            ap.error(f"--mode {a.mode} needs --l1-config {' or '.join(sorted(L1_CONFIGS))}")
        if a.mode not in L1_CONFIG_MODES and a.l1_config is not None:
            ap.error(f"--l1-config is only for --mode {' / '.join(L1_CONFIG_MODES)}")
        if declared is None:
            if a.mode not in L1_DEFAULT_DECLARED:
                ap.error(f"--declared-gpu-h is required for --milestone L1 --mode {a.mode}")
            declared = L1_DEFAULT_DECLARED[a.mode]
        try:
            run_l1(a.mode, repo=Path(a.repo).resolve(), cache_dir=Path(a.cache_dir).expanduser().resolve(),
                   work_dir=Path(a.work_dir).expanduser().resolve(), runs_dir=Path(a.runs_dir).resolve(),
                   declared_gpu_h=declared, approved_full=a.approved_full, skip_download=a.skip_download,
                   gpu_count=a.gpu_count, l1_config=a.l1_config,
                   samples_dir=Path(a.samples_dir).expanduser().resolve() if a.samples_dir else None)
        except ResearchError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        return 0
    if a.role is None:
        ap.error("--role is required")
    if a.l1_config is not None:
        ap.error("--l1-config is only for --milestone L1 --mode recheck_mem / full")
    if a.mode in ("gate", "recheck", "recheck_mem", "probe", "relabel", "dagger", "quality"):
        ap.error(f"--mode {a.mode} is only for --milestone {l1_milestone(a.mode)}")
    if declared is None:
        if a.mode == "full":
            ap.error("--declared-gpu-h is required for --mode full")
        declared = 1.0
    try:
        run(a.role, a.mode, repo=Path(a.repo).resolve(), cache_dir=Path(a.cache_dir).expanduser().resolve(),
            work_dir=Path(a.work_dir).expanduser().resolve(), runs_dir=Path(a.runs_dir).resolve(),
            declared_gpu_h=declared, approved_full=a.approved_full, skip_download=a.skip_download,
            gpu_count=a.gpu_count, run_id=a.run_id)
    except ResearchError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
