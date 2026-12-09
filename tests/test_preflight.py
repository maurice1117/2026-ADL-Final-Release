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
        self.__dict__.update(kw)

    def python_version(self): return self.pyv
    def pkg_version(self, name): return self.pkgs.get(name)
    def which(self, name): return self.nvcc_path if name == "nvcc" else None
    def torch_cuda(self): return self.cuda
    def can_import(self, module): return self.imports[module]
    def ram_gb(self): return self.ram
    def git_dirty(self, repo): return self.dirty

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
