"""Environment preflight (Phase A ticket 05): list every environment problem BEFORE spending GPU-h.

    python -m adlresearch.preflight [--mode eval|sft] [--json] [--repo .]
        [--sha <40-char sha>] [--run <RUN> --expect new|resume] [--milestone <M> --budget-gpu-h <h>] [--smoke]

Each check prints PASS / WARN / FAIL with a fix hint; any FAIL -> exit 1. Every external call has a
timeout and a missing tool degrades to WARN (runs on a GPU-less Windows laptop too: the report then
shows what it could not check). The failures it targets are the ones Round 1 actually hit (see
docs/research/LAB_3090_RUNBOOK.md): missing nvcc, a busy GPU, too little WSL RAM, old driver.

The optional launch flags check the things a command list got wrong before (AGENTS.md #15): the checked-out
commit, whether the run already exists (new vs --resume), and whether the declared GPU-h fits the lab cap
together with what is already spent. --smoke runs one tiny forward/backward on the GPU. None of them writes
a manifest or spends ledger hours.

All thresholds live in the constants below, each with its source.
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

# ---------------------------------------------------------------------------- thresholds --
PYTHON_VERSIONS = ((3, 11), (3, 12))            # pyproject requires-python >=3.11,<3.13
TORCH_PREFIX = "2.11"                           # pyproject.toml header comment (torch 2.11, CUDA 13)
DRIVER_MIN_MAJOR = 580                          # runbook section 0 Windows 1: CUDA 13 needs driver >= 580
VRAM_MIN_GB_EVAL = 21.0                         # runbook section 0 Windows 4: vLLM reserves 0.85 x 24 GB
RAM_MIN_GB = 28.0                               # runbook section 0 Windows 3: WSL needs ~24 GB; .wslconfig 32 GB
TA_LORA_FILES = ("agents/_ta/seller/checkpoint/adapter_model.safetensors",
                 "agents/_ta/buyer/checkpoint/adapter_model.safetensors")   # scripts/download_ta_loras.py
PINNED_FALLBACK = {"vllm": "0.25.1", "transformers": "5.22.1", "peft": "0.21.2", "trl": "1.17.1"}
REQUIRED = {"eval": ("torch", "vllm"), "sft": ("torch", "transformers", "peft", "trl")}
OPTIONAL_KERNELS = ("fla", "causal_conv1d")     # runbook section 0 WSL: fast Qwen3.5 linear attention (WARN only)
LAB_DESKTOP = "/mnt/c/Users/oplab/Desktop"      # AGENTS.md #14: return archives are copied here
SMOKE_TIMEOUT_S = 180.0
SMOKE_CODE = ("import torch;x=torch.randn(512,512,device='cuda',requires_grad=True);"
              "(x@x).sum().backward();assert x.grad is not None;torch.cuda.synchronize();"
              "print('ok',round(torch.cuda.max_memory_allocated()/2**20,1))")
CMD_TIMEOUT_S = 20.0
IMPORT_TIMEOUT_S = 120.0

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


@dataclass
class Check:
    name: str
    status: str
    detail: str
    hint: str = ""


@dataclass
class CmdResult:
    rc: int | None
    out: str = ""
    missing: bool = False
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.rc == 0 and not self.missing and not self.timed_out


class Probes:
    """Every call to the outside world; tests replace the methods."""

    def python_version(self) -> tuple[int, int, int]:
        v = sys.version_info
        return (v.major, v.minor, v.micro)

    def pkg_version(self, name: str) -> str | None:
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    def which(self, name: str) -> str | None:
        return shutil.which(name)

    def run(self, argv: list[str], timeout: float = CMD_TIMEOUT_S) -> CmdResult:
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError:
            return CmdResult(None, missing=True)
        except subprocess.TimeoutExpired:
            return CmdResult(None, timed_out=True)
        except OSError as e:
            return CmdResult(None, out=str(e), missing=True)
        return CmdResult(r.returncode, (r.stdout or "") + (r.stderr if r.returncode else ""))

    def can_import(self, module: str) -> CmdResult:
        return self.run([sys.executable, "-c", f"import {module}"], IMPORT_TIMEOUT_S)

    def torch_cuda(self) -> CmdResult:
        return self.run([sys.executable, "-c",
                         "import torch;print(torch.cuda.is_available(), torch.version.cuda)"],
                        IMPORT_TIMEOUT_S)

    def ram_gb(self) -> float | None:
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024 ** 2
        except OSError:
            pass
        if os.name == "nt":
            try:
                import ctypes

                class MS(ctypes.Structure):
                    _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong)] + \
                               [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")]
                ms = MS()
                ms.l = ctypes.sizeof(MS)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                    return ms.tp / 1024 ** 3
            except Exception:
                return None
        return None

    def git_dirty(self, repo: Path) -> bool | None:
        r = self.run(["git", "-C", str(repo), "status", "--porcelain"])
        return bool(r.out.strip()) if r.ok else None

    def git_head(self, repo: Path) -> str | None:
        r = self.run(["git", "-C", str(repo), "rev-parse", "HEAD"])
        return r.out.strip() if r.ok else None

    def dist_infos(self, name: str) -> list[str]:
        """Every installed metadata directory for ``name`` (two of them = a leftover from an old install)."""
        want, found = re.sub(r"[-_.]+", "-", name).lower(), set()
        for d in md.distributions():
            try:
                n = d.metadata["Name"]
            except Exception:
                continue
            if n and re.sub(r"[-_.]+", "-", n).lower() == want:
                found.add(str(getattr(d, "_path", n)))
        return sorted(found)

    def path_exists(self, path: str) -> bool:
        return Path(path).exists()

    def cuda_smoke(self) -> CmdResult:
        return self.run([sys.executable, "-c", SMOKE_CODE], SMOKE_TIMEOUT_S)


# --------------------------------------------------------------------------------- checks --
def load_pins(repo: Path) -> dict[str, str]:
    """Pinned versions from pyproject.toml ('name==x.y.z'); falls back to PINNED_FALLBACK."""
    pins = dict(PINNED_FALLBACK)
    try:
        import tomllib
        deps = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    except Exception:
        return pins
    for d in deps:
        m = re.match(r"^\s*([A-Za-z0-9_.-]+)\s*==\s*([^\s;]+)", d)
        if m:
            pins[m.group(1).lower()] = m.group(2)
    return pins


def check_python(p: Probes) -> Check:
    v = p.python_version()
    ok = v[:2] in PYTHON_VERSIONS
    return Check("python", PASS if ok else FAIL, f"{v[0]}.{v[1]}.{v[2]}",
                 "" if ok else "use Python 3.11 or 3.12 (pyproject requires-python)")


def _version_matches(name: str, have: str, want: str) -> bool:
    if name == "torch":                       # pinned by major.minor only; "2.11.0+cu130" is fine
        return have == want or have.startswith(want + ".") or have.startswith(want + "+")
    return have == want


def check_packages(p: Probes, mode: str, pins: dict[str, str]) -> list[Check]:
    out = []
    names = ("torch", "vllm", "transformers", "peft", "trl")
    for n in names:
        required = n in REQUIRED[mode]
        v = p.pkg_version(n)
        want = TORCH_PREFIX if n == "torch" else pins.get(n)
        if v is None:
            out.append(Check(f"pkg:{n}", FAIL if required else WARN, "not installed",
                             f'pip install "{n}=={want}"  (see runbook section 0)' if required and want and n != "torch"
                             else "see runbook section 0" if required else "not needed for this mode"))
        elif want and not _version_matches(n, v, want):
            out.append(Check(f"pkg:{n}", FAIL if required else WARN, f"{v} (pinned {want})",
                             f'pip install --force-reinstall --no-deps "{n}=={want}"  (do not re-resolve the other '
                             f'pins)' if n != "torch" else f"reinstall torch {want} (runbook section 0)"))
        else:
            out.append(Check(f"pkg:{n}", PASS, f"{v}" + (f" (pinned {want})" if want else "")))
    return out


def check_cuda(p: Probes) -> Check:
    if p.pkg_version("torch") is None:
        return Check("cuda", WARN, "torch not installed, cannot ask torch", "install torch first")
    r = p.torch_cuda()
    if r.missing or r.timed_out:
        return Check("cuda", WARN, "could not run python/torch probe" + (" (timeout)" if r.timed_out else ""))
    if not r.ok:
        return Check("cuda", FAIL, "torch failed to import: " + r.out.strip().splitlines()[-1][:120]
                     if r.out.strip() else "torch failed to import", "reinstall torch / fix the CUDA libraries")
    avail = r.out.strip().startswith("True")
    return Check("cuda", PASS if avail else FAIL, f"torch.cuda.is_available -> {r.out.strip()}",
                 "" if avail else "no usable GPU: check the driver (nvidia-smi) and that torch is a CUDA build")


def _smi(p: Probes) -> tuple[CmdResult, list[list[str]]]:
    r = p.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
               "--format=csv,noheader,nounits"])
    rows = [[c.strip() for c in l.split(",")] for l in r.out.splitlines() if l.strip()] if r.ok else []
    return r, rows


def check_driver(p: Probes, smi: tuple[CmdResult, list[list[str]]]) -> Check:
    r, rows = smi
    if r.missing or r.timed_out or not r.ok or not rows:
        why = "nvidia-smi not found" if r.missing else "nvidia-smi timed out" if r.timed_out else "nvidia-smi gave no GPU"
        return Check("driver", WARN, why + ", driver not checked",
                     "on WSL/Linux run on the GPU machine; on Windows install the NVIDIA driver")
    try:
        major = int(rows[0][1].split(".")[0])
    except (IndexError, ValueError):
        return Check("driver", WARN, f"cannot parse driver version {rows[0]}")
    ok = major >= DRIVER_MIN_MAJOR
    return Check("driver", PASS if ok else FAIL, f"{rows[0][0]} driver {rows[0][1]}",
                 "" if ok else f"driver major must be >= {DRIVER_MIN_MAJOR} (CUDA 13); update the Windows driver")


def check_nvcc(p: Probes) -> Check:
    exe = p.which("nvcc")
    if not exe:
        cuda_home = os.environ.get("CUDA_HOME")
        cand = Path(cuda_home) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc") if cuda_home else None
        exe = str(cand) if cand and cand.is_file() else None
    if not exe:
        return Check("nvcc", FAIL, "nvcc not found",
                     "install cuda-toolkit-13-0 and export PATH=/usr/local/cuda/bin:$PATH (runbook section 0); "
                     "vLLM and causal-conv1d compile with nvcc")
    r = p.run([exe, "--version"])
    rel = re.search(r"release\s+([\d.]+)", r.out)
    return Check("nvcc", PASS, f"{exe}" + (f" (release {rel.group(1)})" if rel else ""))


def check_vram(p: Probes, mode: str, smi: tuple[CmdResult, list[list[str]]]) -> Check:
    r, rows = smi
    if not rows:
        return Check("vram_free", WARN, "GPU memory unknown (no nvidia-smi / no GPU)")
    try:
        free_gb = float(rows[0][3]) / 1024
    except (IndexError, ValueError):
        return Check("vram_free", WARN, f"cannot parse GPU memory {rows[0]}")
    ok = free_gb >= VRAM_MIN_GB_EVAL
    bad = FAIL if mode == "eval" else WARN
    return Check("vram_free", PASS if ok else bad, f"{free_gb:.1f} GB free (need >= {VRAM_MIN_GB_EVAL:g})",
                 "" if ok else "close other GPU programs / the desktop; vLLM reserves 0.85 x 24 GB (runbook section 0)")


def check_gpu_processes(p: Probes) -> Check:
    r = p.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    if r.missing or r.timed_out or not r.ok:
        return Check("gpu_processes", WARN, "could not list GPU processes (nvidia-smi unavailable)")
    procs = [l.strip() for l in r.out.splitlines() if l.strip()]
    if procs:
        return Check("gpu_processes", WARN, f"{len(procs)} compute process(es): " + "; ".join(procs[:3]),
                     "leftover vLLM / python from an earlier run? check `ps -o pid,ppid,etime,cmd -p <PID>` and that "
                     "no other experiment is running, then `kill <PID>` (for `vllm serve` kill the parent)")
    return Check("gpu_processes", PASS, "no compute processes")


def check_ram(p: Probes) -> Check:
    gb = p.ram_gb()
    if gb is None:
        return Check("ram", WARN, "visible RAM unknown")
    ok = gb >= RAM_MIN_GB
    return Check("ram", PASS if ok else FAIL, f"{gb:.1f} GB visible (need >= {RAM_MIN_GB:g})",
                 "" if ok else "WSL: set memory=32GB in %UserProfile%\\.wslconfig, then wsl --shutdown (runbook section 0)")


def check_kernels(p: Probes) -> list[Check]:
    out = []
    for mod in OPTIONAL_KERNELS:
        r = p.can_import(mod)
        out.append(Check(f"kernel:{mod}", PASS if r.ok else WARN, "importable" if r.ok else "not importable",
                         "" if r.ok else "training falls back to the slow path; pip install flash-linear-attention "
                         "causal-conv1d --no-build-isolation (needs nvcc)"))
    return out


def check_ta_lora(repo: Path) -> Check:
    missing = [f for f in TA_LORA_FILES if not (repo / f).is_file() or (repo / f).stat().st_size == 0]
    return Check("ta_lora", FAIL if missing else PASS, "missing: " + ", ".join(missing) if missing else "both TA LoRAs present",
                 "python scripts/download_ta_loras.py" if missing else "")


def check_git(p: Probes, repo: Path) -> Check:
    d = p.git_dirty(repo)
    if d is None:
        return Check("git", WARN, "git state unknown (git missing or not a repository)")
    return Check("git", WARN if d else PASS, "working tree dirty" if d else "clean",
                 "commit or stash: the manifest records git_dirty=true" if d else "")


def check_dist_info(p: Probes, mode: str) -> Check:
    dup = {n: d for n in ("torch", "vllm", "transformers", "peft", "trl") if len(d := p.dist_infos(n)) > 1}
    if not dup:
        return Check("dist_info", PASS, "one metadata directory per package")
    bad = FAIL if any(n in REQUIRED[mode] for n in dup) else WARN
    return Check("dist_info", bad, "duplicate metadata: " + "; ".join(", ".join(d) for d in dup.values()),
                 "delete the extra *.dist-info, then pip install --force-reinstall --no-deps \"<pkg>==<pinned>\" "
                 "(runbook FAQ 2026-12-13)")


def check_desktop(p: Probes) -> Check | None:
    """WSL only: the Windows desktop the return archive is copied to (AGENTS.md #14)."""
    if not p.path_exists("/mnt/c"):
        return None
    if p.path_exists(LAB_DESKTOP):
        return Check("desktop", PASS, LAB_DESKTOP)
    return Check("desktop", WARN, f"{LAB_DESKTOP} not found",
                 'the copy step falls back to "$(xdg-user-dir DESKTOP)"; tell the user where the archive went')


def check_sha(p: Probes, repo: str | Path, sha: str) -> Check:
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        return Check("sha", FAIL, f"--sha {sha!r} is not a full 40-character sha", "pass the full sha")
    head = p.git_head(Path(repo))
    if head is None:
        return Check("sha", WARN, "HEAD unknown (git missing or not a repository)")
    ok = head == sha
    return Check("sha", PASS if ok else FAIL, f"HEAD {head[:12]}" + ("" if ok else f", expected {sha[:12]}"),
                 "" if ok else f"git fetch origin && git checkout {sha}")


def _run_manifests(runs_dir: Path, run_id: str) -> list[Path]:
    found = set()
    if (runs_dir / run_id / "manifest.json").is_file():
        found.add(runs_dir / run_id / "manifest.json")
    if runs_dir.exists():
        for f in runs_dir.rglob("manifest.json"):
            try:
                m = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(m, dict) and m.get("run_id") == run_id:
                found.add(f)
    return sorted(found)


def check_run_state(runs_dir: str | Path, run_id: str, expect: str | None) -> Check:
    found = _run_manifests(Path(runs_dir), run_id)
    where = ", ".join(str(f) for f in found[:2])
    if expect is None:
        return Check("run_state", WARN if found else PASS,
                     f"{run_id} already has a manifest: {where}" if found else f"{run_id}: no manifest yet",
                     "continue it with --resume, do not start it again" if found else "")
    if expect == "new":
        return Check("run_state", FAIL if found else PASS,
                     f"{run_id} already exists: {where}" if found else f"{run_id}: no manifest, new run",
                     "use the run's --resume command (a second start is refused or double-counted)" if found else "")
    return Check("run_state", PASS if found else FAIL,
                 f"{run_id} found: {where}" if found else f"{run_id}: no manifest under {runs_dir}",
                 "" if found else "nothing to resume: start it without --resume, or check --runs-dir")


def check_budget(runs_dir: str | Path, caps_path: str | Path, milestone: str, declared: float | None, *,
                 run: str | None = None, expect: str | None = None) -> Check:
    """Declared GPU-h + spent on this milestone vs the user's cap, with the run modules' own ledger."""
    from .budget import LabLedger
    from .errors import ConfigError
    try:
        led = LabLedger(runs_dir, milestone, caps_path, (run,) if run and expect == "resume" else ())
    except ConfigError as e:
        return Check("budget", FAIL, str(e), f"fix {caps_path} (the user edits it)")
    if led.cap is None:
        return Check("budget", FAIL, f"no cap for milestone {milestone!r} in {caps_path}",
                     f"the user adds `{milestone}: <GPU-h>` under milestones: in lab_caps.yaml")
    spent = led.spent()
    if declared is None:
        return Check("budget", WARN, f"{milestone}: spent {spent:g} of cap {led.cap:g}; no --budget-gpu-h to check",
                     "pass the same value the run command declares")
    ok = spent + declared <= led.cap + 1e-9
    return Check("budget", PASS if ok else FAIL,
                 f"{milestone}: declared {declared:g} + spent {spent:g} = {spent + declared:g} vs cap {led.cap:g}"
                 + (" (this run's own hours excluded: resume)" if run and expect == "resume" else ""),
                 "" if ok else "the run would be refused and still log start-up hours; lower the declared value, or "
                 "the user raises the cap in lab_caps.yaml and the run command uses the same number")


def check_cuda_smoke(p: Probes) -> Check:
    if p.pkg_version("torch") is None:
        return Check("cuda_smoke", WARN, "torch not installed, smoke not run")
    r = p.cuda_smoke()
    if r.ok:
        return Check("cuda_smoke", PASS, "forward + backward on the GPU: " + r.out.strip()[-60:])
    why = "timed out" if r.timed_out else "could not start python" if r.missing else \
        (r.out.strip().splitlines()[-1][:160] if r.out.strip() else f"exit {r.rc}")
    return Check("cuda_smoke", FAIL, why, "the GPU cannot run a 512x512 matmul: fix this before any run")


def launch_checks(*, repo: str | Path = ".", probes: Probes | None = None, sha: str | None = None,
                  run: str | None = None, expect: str | None = None, runs_dir: str | Path = "runs",
                  milestone: str | None = None, budget_gpu_h: float | None = None,
                  caps_path: str | Path = "experiments/lab_caps.yaml", smoke: bool = False) -> list[Check]:
    """Opt-in checks for one launch; each runs only when its flag is given."""
    p, out = probes or Probes(), []
    if sha:
        out.append(check_sha(p, repo, sha))
    if run:
        out.append(check_run_state(runs_dir, run, expect))
    if milestone:
        out.append(check_budget(runs_dir, caps_path, milestone, budget_gpu_h, run=run, expect=expect))
    if smoke:
        out.append(check_cuda_smoke(p))
    return out


def run_checks(mode: str, *, repo: str | Path = ".", probes: Probes | None = None) -> list[Check]:
    p, repo = probes or Probes(), Path(repo)
    smi = _smi(p)
    checks = [check_python(p), *check_packages(p, mode, load_pins(repo)), check_cuda(p),
              check_dist_info(p, mode), check_driver(p, smi), check_nvcc(p), check_vram(p, mode, smi),
              check_gpu_processes(p), check_ram(p)]
    if (d := check_desktop(p)) is not None:
        checks.append(d)
    if mode == "sft":
        checks += check_kernels(p)
    else:
        checks.append(check_ta_lora(repo))
    checks.append(check_git(p, repo))
    return checks


def render(checks: list[Check], mode: str) -> str:
    L = [f"preflight ({mode}) on {platform.system()}", ""]
    for c in checks:
        L.append(f"[{c.status}] {c.name}: {c.detail}")
        if c.hint and c.status != PASS:
            L.append(f"       -> {c.hint}")
    n = {s: sum(c.status == s for c in checks) for s in (PASS, WARN, FAIL)}
    L += ["", f"{n[PASS]} PASS, {n[WARN]} WARN, {n[FAIL]} FAIL" + ("  -> fix the FAILs before spending GPU-h" if n[FAIL] else "")]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.preflight", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["eval", "sft"], default="eval")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--sha", help="full commit sha the command list checked out; HEAD must equal it")
    ap.add_argument("--run", help="RUN id about to start or resume")
    ap.add_argument("--expect", choices=["new", "resume"], help="with --run: FAIL if the run's state disagrees")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--milestone", help="lab_caps.yaml milestone of the run")
    ap.add_argument("--budget-gpu-h", type=float, help="the value the run command declares")
    ap.add_argument("--lab-caps", default="experiments/lab_caps.yaml")
    ap.add_argument("--smoke", action="store_true", help="one tiny forward/backward on the GPU (seconds)")
    a = ap.parse_args(argv)
    if a.expect and not a.run:
        ap.error("--expect needs --run")
    if a.budget_gpu_h is not None and not a.milestone:
        ap.error("--budget-gpu-h needs --milestone")
    probes, repo = Probes(), Path(a.repo)
    rel = lambda x: x if Path(x).is_absolute() else repo / x
    checks = run_checks(a.mode, repo=repo, probes=probes) + launch_checks(
        repo=repo, probes=probes, sha=a.sha, run=a.run, expect=a.expect, runs_dir=rel(a.runs_dir),
        milestone=a.milestone, budget_gpu_h=a.budget_gpu_h, caps_path=rel(a.lab_caps), smoke=a.smoke)
    if a.json:
        print(json.dumps({"mode": a.mode, "checks": [asdict(c) for c in checks],
                          "ok": not any(c.status == FAIL for c in checks)}, indent=1, ensure_ascii=False))
    else:
        sys.stdout.write(render(checks, a.mode))
    return 1 if any(c.status == FAIL for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
