"""Preflight tests: every check alone with fake probes (PASS / WARN / FAIL, missing nvidia-smi)."""
import json
from pathlib import Path

import pytest

from adlresearch import preflight as pf
from adlresearch.preflight import CmdResult, Probes


class Fake(Probes):
    """Healthy 3090 box by default; override attributes per test."""
    def __init__(self, **kw):
        self.pyv = (3, 12, 3)
        self.pkgs = {"torch": "2.11.0+cu130", "vllm": "0.25.1", "transformers": "5.22.1",
                     "peft": "0.21.2", "trl": "1.17.1"}
        self.smi = CmdResult(0, "NVIDIA GeForce RTX 3090, 581.15, 24576, 23000\n")
        self.apps = CmdResult(0, "")
        self.cuda = CmdResult(0, "True 13.0\n")
        self.imports = {"fla": CmdResult(0), "causal_conv1d": CmdResult(0)}
        self.nvcc_path = "/usr/local/cuda/bin/nvcc"
        self.nvcc_out = CmdResult(0, "Cuda compilation tools, release 13.0, V13.0.48")
        self.ram = 32.0
        self.dirty = False
        self.dist = {}                       # name -> dist-info paths; missing name = one copy
        self.head = "a" * 40
        self.exists = set()                  # paths path_exists() reports as present
        self.smoke = CmdResult(0, "ok 1.0\n")
        self.__dict__.update(kw)

    def python_version(self): return self.pyv
    def pkg_version(self, name): return self.pkgs.get(name)
    def which(self, name): return self.nvcc_path if name == "nvcc" else None
    def torch_cuda(self): return self.cuda
    def can_import(self, module): return self.imports[module]
    def ram_gb(self): return self.ram
    def git_dirty(self, repo): return self.dirty
    def dist_infos(self, name): return self.dist.get(name, [f"/sp/{name}-1.dist-info"] if name in self.pkgs else [])
    def git_head(self, repo): return self.head
    def path_exists(self, path): return path in self.exists
    def cuda_smoke(self): return self.smoke

    def run(self, argv, timeout=pf.CMD_TIMEOUT_S):
        if argv[0] == "nvidia-smi":
            return self.apps if "--query-compute-apps=pid,process_name,used_memory" in argv else self.smi
        if argv[-1] == "--version":
            return self.nvcc_out
        raise AssertionError(argv)


def status(checks, name):
    return next(c for c in checks if c.name == name).status


@pytest.fixture(autouse=True)
def no_cuda_home(monkeypatch):
    monkeypatch.delenv("CUDA_HOME", raising=False)


@pytest.fixture
def repo(tmp_path):
    for f in pf.TA_LORA_FILES:
        p = tmp_path / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    return tmp_path


def test_all_pass_eval(repo):
    checks = pf.run_checks("eval", repo=repo, probes=Fake())
    assert not any(c.status == pf.FAIL for c in checks)


def test_python_version():
    assert pf.check_python(Fake(pyv=(3, 11, 9))).status == pf.PASS
    c = pf.check_python(Fake(pyv=(3, 13, 0)))
    assert c.status == pf.FAIL and "3.11" in c.hint


def test_packages_pass_warn_fail(tmp_path):
    pins = pf.load_pins(Path(__file__).resolve().parent.parent)
    assert pins["vllm"] == "0.25.1" and pins["transformers"] == "5.22.1"
    ok = {c.name: c.status for c in pf.check_packages(Fake(), "eval", pins)}
    assert set(ok.values()) == {pf.PASS}
    bad = Fake()
    bad.pkgs = {**bad.pkgs, "vllm": "0.9.0", "peft": "0.1"}
    r = {c.name: c.status for c in pf.check_packages(bad, "eval", pins)}
    assert r["pkg:vllm"] == pf.FAIL and r["pkg:peft"] == pf.WARN        # peft not needed in eval
    r = {c.name: c.status for c in pf.check_packages(bad, "sft", pins)}
    assert r["pkg:peft"] == pf.FAIL and r["pkg:vllm"] == pf.WARN
    none = Fake()
    none.pkgs = {}
    r = {c.name: c.status for c in pf.check_packages(none, "eval", pins)}
    assert r["pkg:torch"] == pf.FAIL and r["pkg:trl"] == pf.WARN
    wrong_torch = Fake()
    wrong_torch.pkgs = {**wrong_torch.pkgs, "torch": "2.5.1"}
    assert {c.name: c.status for c in pf.check_packages(wrong_torch, "eval", pins)}["pkg:torch"] == pf.FAIL


def test_load_pins_fallback(tmp_path):
    assert pf.load_pins(tmp_path) == pf.PINNED_FALLBACK


def test_cuda():
    assert pf.check_cuda(Fake()).status == pf.PASS
    assert pf.check_cuda(Fake(cuda=CmdResult(0, "False None\n"))).status == pf.FAIL
    assert pf.check_cuda(Fake(cuda=CmdResult(1, "Traceback\nImportError: libcudart\n"))).status == pf.FAIL
    assert pf.check_cuda(Fake(cuda=CmdResult(None, timed_out=True))).status == pf.WARN
    f = Fake()
    f.pkgs = {}
    assert pf.check_cuda(f).status == pf.WARN


def test_driver_and_missing_nvidia_smi():
    f = Fake()
    assert pf.check_driver(f, pf._smi(f)).status == pf.PASS
    old = Fake(smi=CmdResult(0, "NVIDIA GeForce MX350, 516.40, 2048, 1600\n"))
    assert pf.check_driver(old, pf._smi(old)).status == pf.FAIL
    gone = Fake(smi=CmdResult(None, missing=True))
    assert pf.check_driver(gone, pf._smi(gone)).status == pf.WARN
    assert "nvidia-smi not found" in pf.check_driver(gone, pf._smi(gone)).detail
    slow = Fake(smi=CmdResult(None, timed_out=True))
    assert pf.check_driver(slow, pf._smi(slow)).status == pf.WARN


def test_nvcc(monkeypatch, tmp_path):
    assert pf.check_nvcc(Fake()).status == pf.PASS
    assert "13.0" in pf.check_nvcc(Fake()).detail
    c = pf.check_nvcc(Fake(nvcc_path=None))
    assert c.status == pf.FAIL and "cuda-toolkit" in c.hint
    exe = tmp_path / "bin" / ("nvcc.exe" if __import__("os").name == "nt" else "nvcc")
    exe.parent.mkdir()
    exe.write_text("")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    assert pf.check_nvcc(Fake(nvcc_path=None)).status == pf.PASS


def test_vram():
    f = Fake()
    assert pf.check_vram(f, "eval", pf._smi(f)).status == pf.PASS
    busy = Fake(smi=CmdResult(0, "NVIDIA GeForce RTX 3090, 581.15, 24576, 3000\n"))
    assert pf.check_vram(busy, "eval", pf._smi(busy)).status == pf.FAIL
    assert pf.check_vram(busy, "sft", pf._smi(busy)).status == pf.WARN
    gone = Fake(smi=CmdResult(None, missing=True))
    assert pf.check_vram(gone, "eval", pf._smi(gone)).status == pf.WARN


def test_gpu_processes():
    assert pf.check_gpu_processes(Fake()).status == pf.PASS
    c = pf.check_gpu_processes(Fake(apps=CmdResult(0, "1234, VLLM::EngineCore, 20000 MiB\n")))
    assert c.status == pf.WARN and "1234" in c.detail
    assert pf.check_gpu_processes(Fake(apps=CmdResult(None, missing=True))).status == pf.WARN


def test_ram():
    assert pf.check_ram(Fake(ram=32)).status == pf.PASS
    assert pf.check_ram(Fake(ram=15.8)).status == pf.FAIL
    assert pf.check_ram(Fake(ram=None)).status == pf.WARN


def test_kernels_warn_only():
    assert {c.status for c in pf.check_kernels(Fake())} == {pf.PASS}
    f = Fake()
    f.imports = {"fla": CmdResult(1), "causal_conv1d": CmdResult(None, timed_out=True)}
    assert {c.status for c in pf.check_kernels(f)} == {pf.WARN}


def test_ta_lora_and_git(repo, tmp_path):
    assert pf.check_ta_lora(repo).status == pf.PASS
    (repo / pf.TA_LORA_FILES[0]).unlink()
    c = pf.check_ta_lora(repo)
    assert c.status == pf.FAIL and "download_ta_loras" in c.hint
    assert pf.check_git(Fake(dirty=False), repo).status == pf.PASS
    assert pf.check_git(Fake(dirty=True), repo).status == pf.WARN
    assert pf.check_git(Fake(dirty=None), repo).status == pf.WARN


def test_modes_select_checks(repo):
    ev = {c.name for c in pf.run_checks("eval", repo=repo, probes=Fake())}
    sf = {c.name for c in pf.run_checks("sft", repo=repo, probes=Fake())}
    assert "ta_lora" in ev and "kernel:fla" not in ev
    assert "kernel:fla" in sf and "ta_lora" not in sf


def test_cli_exit_code_and_json(repo, monkeypatch, capsys):
    monkeypatch.setattr(pf, "Probes", lambda: Fake())
    assert pf.main(["--mode", "eval", "--repo", str(repo)]) == 0
    capsys.readouterr()
    monkeypatch.setattr(pf, "Probes", lambda: Fake(ram=8.0, nvcc_path=None))
    assert pf.main(["--mode", "eval", "--repo", str(repo), "--json"]) == 1
    d = json.loads(capsys.readouterr().out)
    assert d["ok"] is False and {c["name"] for c in d["checks"] if c["status"] == "FAIL"} == {"ram", "nvcc"}


def test_runs_without_any_tool_on_this_machine(repo):
    """Real probes, timeouts and all: must not raise even where nvidia-smi / torch / nvcc are absent."""
    checks = pf.run_checks("eval", repo=repo, probes=Probes())
    assert checks and all(c.status in (pf.PASS, pf.WARN, pf.FAIL) for c in checks)


# ------------------------------------------------------------- launch checks (AGENTS.md #14, #15) --
LAB_GPU = "NVIDIA GeForce RTX 3090"


def write_manifest(runs, dirname, run_id, milestone, gpu_h, gpu_model=LAB_GPU):
    d = runs / dirname
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({
        "schema": "adlresearch.manifest/1", "run_id": run_id, "milestone": milestone,
        "gpu_model": gpu_model, "gpu_h": gpu_h}), encoding="utf-8")


@pytest.fixture
def lab(tmp_path):
    """runs/ with two lab manifests on milestone MX (0.5 + 0.75 GPU-h) and a caps file MX: 2.5."""
    runs = tmp_path / "runs"
    write_manifest(runs, "R900", "R900", "MX", 0.5)
    write_manifest(runs, "R901_named_dir", "R901", "MX", 0.75)
    write_manifest(runs, "R902", "R902", "MX", 9.0, gpu_model="Tesla T4")     # Colab: not in the lab ledger
    caps = tmp_path / "lab_caps.yaml"
    caps.write_text("milestones:\n  MX: 2.5\n", encoding="utf-8")
    return runs, caps


def test_hints_follow_agents_15():
    """Regression: the hints used to say `pkill -f vllm` and `pip install -e .`, both banned by AGENTS.md #15."""
    c = pf.check_gpu_processes(Fake(apps=CmdResult(0, "1234, VLLM::EngineCore, 20000 MiB\n")))
    assert "pkill" not in c.hint and "ps -o pid,ppid" in c.hint and "kill <PID>" in c.hint
    bad = Fake()
    bad.pkgs = {"torch": "2.11.0", "vllm": "0.9.0"}
    hints = " ".join(c.hint for c in pf.check_packages(bad, "eval", pf.PINNED_FALLBACK))
    assert "pip install -e" not in hints and '--force-reinstall --no-deps "vllm==0.25.1"' in hints


def test_duplicate_dist_info():
    """Runbook FAQ 2026-12-13: two transformers-*.dist-info made preflight read the wrong version."""
    assert pf.check_dist_info(Fake(), "sft").status == pf.PASS
    two = ["/sp/transformers-5.22.1.dist-info", "/sp/transformers-5.27.0.dist-info"]
    c = pf.check_dist_info(Fake(dist={"transformers": two}), "sft")
    assert c.status == pf.FAIL and all(t in c.detail for t in two)
    assert "--force-reinstall --no-deps" in c.hint and "pip install -e" not in c.hint
    assert pf.check_dist_info(Fake(dist={"transformers": two}), "eval").status == pf.WARN   # not required in eval


def test_sha():
    sha = "a" * 40
    assert pf.check_sha(Fake(), ".", sha).status == pf.PASS
    c = pf.check_sha(Fake(head="b" * 40), ".", sha)
    assert c.status == pf.FAIL and f"git checkout {sha}" in c.hint and "git fetch origin" in c.hint
    assert pf.check_sha(Fake(), ".", "a" * 7).status == pf.FAIL          # short sha is refused
    assert pf.check_sha(Fake(head=None), ".", sha).status == pf.WARN


def test_run_state(lab):
    runs, _ = lab
    assert pf.check_run_state(runs, "R900", "resume").status == pf.PASS
    c = pf.check_run_state(runs, "R900", "new")
    assert c.status == pf.FAIL and "--resume" in c.hint
    assert pf.check_run_state(runs, "R901", "resume").status == pf.PASS   # found by run_id, dir name differs
    assert pf.check_run_state(runs, "R999", "new").status == pf.PASS
    assert pf.check_run_state(runs, "R999", "resume").status == pf.FAIL
    assert pf.check_run_state(runs, "R900", None).status == pf.WARN       # exists, intent not stated


def test_budget(lab):
    runs, caps = lab
    cap, spent = 2.5, sum([0.5, 0.75])                   # the fixture's cap and its two lab manifests
    fits = cap - spent
    c = pf.check_budget(runs, caps, "MX", fits)
    assert c.status == pf.PASS and f"{spent:g}" in c.detail and f"{cap:g}" in c.detail
    c = pf.check_budget(runs, caps, "MX", fits + 0.01)
    assert c.status == pf.FAIL and "lab_caps.yaml" in c.hint
    # resuming R900: its own 0.5 GPU-h is covered by the declared value, as in the run modules
    assert pf.check_budget(runs, caps, "MX", cap - 0.75, run="R900", expect="resume").status == pf.PASS
    assert pf.check_budget(runs, caps, "MX", cap - 0.75, run="R900", expect="new").status == pf.FAIL
    c = pf.check_budget(runs, caps, "NOPE", 0.1)
    assert c.status == pf.FAIL and "NOPE" in c.hint
    assert pf.check_budget(runs, caps, "MX", None).status == pf.WARN      # milestone without a declared value


def test_desktop_only_on_wsl():
    assert pf.check_desktop(Fake()) is None                              # not WSL: no check
    assert pf.check_desktop(Fake(exists={"/mnt/c", pf.LAB_DESKTOP})).status == pf.PASS
    c = pf.check_desktop(Fake(exists={"/mnt/c"}))
    assert c.status == pf.WARN and "xdg-user-dir" in c.hint


def test_cuda_smoke():
    assert pf.check_cuda_smoke(Fake()).status == pf.PASS
    c = pf.check_cuda_smoke(Fake(smoke=CmdResult(1, "Traceback\nRuntimeError: CUDA error: out of memory\n")))
    assert c.status == pf.FAIL and "out of memory" in c.detail
    assert pf.check_cuda_smoke(Fake(smoke=CmdResult(None, timed_out=True))).status == pf.FAIL
    f = Fake()
    f.pkgs = {}
    assert pf.check_cuda_smoke(f).status == pf.WARN                       # no torch here: could not run


def test_cli_launch_flags(repo, lab, monkeypatch, capsys):
    runs, caps = lab
    monkeypatch.setattr(pf, "Probes", lambda: Fake())
    base = ["--mode", "eval", "--repo", str(repo), "--runs-dir", str(runs), "--lab-caps", str(caps), "--json"]
    ok = base + ["--sha", "a" * 40, "--run", "R999", "--expect", "new", "--milestone", "MX",
                 "--budget-gpu-h", "1.25", "--smoke"]
    assert pf.main(ok) == 0
    names = {c["name"] for c in json.loads(capsys.readouterr().out)["checks"]}
    assert {"sha", "run_state", "budget", "cuda_smoke", "dist_info"} <= names
    bad = base + ["--sha", "b" * 40, "--run", "R900", "--expect", "new", "--milestone", "MX", "--budget-gpu-h", "2.5"]
    assert pf.main(bad) == 1
    d = json.loads(capsys.readouterr().out)
    assert {c["name"] for c in d["checks"] if c["status"] == "FAIL"} == {"sha", "run_state", "budget"}
    assert pf.main(["--mode", "eval", "--repo", str(repo), "--json"]) == 0
    names = {c["name"] for c in json.loads(capsys.readouterr().out)["checks"]}
    assert not names & {"sha", "run_state", "budget", "cuda_smoke"}     # launch checks are opt-in
