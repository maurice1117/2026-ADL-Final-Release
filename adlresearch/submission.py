"""Build the official hand-in zip from the repository and verify it with the official checker.

    python -m adlresearch.submission --student-id r13922001          # real build
    python -m adlresearch.submission --dry-run                       # example_student path test
    python -m adlresearch.submission --student-id r13922001 --manifest runs/final/manifest.json

Layout produced (docs/SUBMISSION.md)::

    handin/<id>/{training/, agents/seller/, agents/buyer/}   -> handin/<id>.zip

Pipeline: pre-flight checks (persona length, agent.yaml, TA-weight hashes, optional manifest
hashes) -> stage a clean copy (caches / base-model / tokenizer / intermediate checkpoints /
non-adapter weights excluded) -> zip -> run ``scripts/check_submission.py`` in a subprocess.
Any failure aborts and (for the real build) deletes the zip so it cannot be handed in by accident.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .errors import ResearchError
from .hashing import hash_dir, hash_file

PERSONA_CHARS = 8000
PLAYED = 3
ALLOWED_AGENT_KEYS = {"reasoning"}
ROLES = ("seller", "buyer")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
STUDENT_ID_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")
DRY_RUN_ID = "dryrun"
EXAMPLE_AGENT_DIR = Path("agents") / "example_student"
TA_GLOB = "agents/_ta/*/checkpoint/adapter_model.safetensors"

# --- exclusion rules (apply to everything copied from training/) -------------------------
EXCLUDE_DIRS = {"__pycache__", "__MACOSX", ".ipynb_checkpoints", ".cache", ".pytest_cache",
                ".git", ".venv", "venv", ".mypy_cache", ".ruff_cache", "wandb"}
EXCLUDE_FILES = {".DS_Store", "Thumbs.db"}
CHECKPOINT_DIR_RE = re.compile(r"^(checkpoint-\d+|global_step\d+|step[-_]?\d+)$")
WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx", ".h5", ".npz"}
TOKENIZER_NAMES = {"tokenizer.json", "tokenizer.model", "tokenizer_config.json", "vocab.json",
                   "merges.txt", "special_tokens_map.json", "added_tokens.json",
                   "chat_template.jinja", "preprocessor_config.json", "generation_config.json"}


class SubmissionError(ResearchError):
    """The submission must not be built / handed in. ``.problems`` lists every reason."""

    def __init__(self, problems: list[str] | str):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("\n".join(self.problems))


@dataclass
class CheckerResult:
    returncode: int
    output: str

    @property
    def error_lines(self) -> list[str]:
        return [ln.strip()[len("ERROR:"):].strip() for ln in self.output.splitlines()
                if ln.strip().startswith("ERROR:")]


@dataclass
class BuildResult:
    student_id: str
    staging_dir: Path
    zip_path: Path
    warnings: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    adapter_hashes: dict[str, str] = field(default_factory=dict)
    checker: CheckerResult | None = None
    dry_run: bool = False
    expected_failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Checker passed, or (dry-run) failed only for expected reasons."""
        if self.checker is None:
            return False
        if self.checker.returncode == 0:
            return True
        return self.dry_run and set(self.checker.error_lines) == set(self.expected_failures)


# ------------------------------------------------------------------------------------------
# exclusion
# ------------------------------------------------------------------------------------------
def exclusion_reason(rel: Path) -> str | None:
    """Why a path (relative to training/) must not ship, or None."""
    parts = rel.parts
    for part in parts[:-1]:
        if part in EXCLUDE_DIRS:
            return f"cache/tooling dir {part}/"
        if CHECKPOINT_DIR_RE.match(part):
            return f"intermediate checkpoint dir {part}/"
    name = rel.name
    if name in EXCLUDE_FILES:
        return "OS litter"
    if rel.suffix == ".pyc":
        return "*.pyc"
    if rel.suffix.lower() in WEIGHT_SUFFIXES:
        return "model weights (only the two agent adapters may ship)"
    if name.endswith(".safetensors.index.json"):
        return "model weight index"
    if name in TOKENIZER_NAMES:
        return "tokenizer / base-model file"
    if rel.suffix == ".zip":
        return "nested zip"
    return None


# ------------------------------------------------------------------------------------------
# pre-flight checks
# ------------------------------------------------------------------------------------------
def ta_weight_hashes(repo: Path) -> dict[str, str]:
    """sha256 of every downloaded TA LoRA weight -> where it came from."""
    return {hash_file(p): p.relative_to(repo).as_posix() for p in sorted(repo.glob(TA_GLOB))}


def _persona_files(folder: Path) -> list[Path]:
    def key(p: Path):
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]
    return sorted(folder.glob("persona_*.md"), key=key)


def check_role_source(folder: Path, role: str) -> tuple[list[str], list[str]]:
    """(problems, warnings) for one agents/<role>/ folder, mirroring the official rules."""
    problems: list[str] = []
    warnings: list[str] = []
    if not folder.is_dir():
        return [f"{role}: source folder {folder} is missing"], warnings
    for name in ADAPTER_FILES:
        if not (folder / "checkpoint" / name).is_file():
            problems.append(f"{role}/checkpoint/{name} is missing")
    personas = _persona_files(folder)
    if not personas:
        problems.append(f"{role}: no persona_N.md files")
    for p in personas:
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            problems.append(f"{role}/{p.name} is not UTF-8 text")
            continue
        if len(text) > PERSONA_CHARS:
            problems.append(f"{role}/{p.name} is {len(text)} characters; limit is {PERSONA_CHARS}")
    present = {p.name for p in personas}
    missing = [f"persona_{i}.md" for i in range(1, PLAYED + 1) if f"persona_{i}.md" not in present]
    if personas and missing:
        warnings.append(f"{role}: {', '.join(missing)} missing; persona 1 will fill in for the "
                        f"{PLAYED - len(personas)} played slot(s) lacking a persona")
    yml = folder / "agent.yaml"
    if yml.is_file():
        import yaml
        try:
            data = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            problems.append(f"{role}/agent.yaml is not valid YAML: {exc}")
            data = {}
        if not isinstance(data, dict):
            problems.append(f"{role}/agent.yaml must be a mapping")
        else:
            extra = sorted(set(data) - ALLOWED_AGENT_KEYS)
            if extra:
                problems.append(f"{role}/agent.yaml sets {', '.join(extra)}; only "
                                f"{', '.join(sorted(ALLOWED_AGENT_KEYS))} is allowed")
            if "reasoning" in data and not isinstance(data["reasoning"], bool):
                problems.append(f"{role}/agent.yaml: reasoning must be true or false")
    return problems, warnings


def load_manifest_expectations(manifest_path: Path) -> dict[str, set[str]]:
    """Expected adapter hash(es) per role from a JSON manifest.

    Accepted shapes (first match wins):
      {"seller": "sha256:..", "buyer": ".."}            (or {"sha256": ..} values)
      {"adapters": {"seller": .., "buyer": ..}}
      a ticket-01 run manifest: artifact_hashes["seller.lora"] / ["buyer.lora"]
        (or variant-qualified "<variant>.lora" keys are NOT guessed: name them seller/buyer)
    A role value may be a list of hashes (any match is fine).
    """
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    candidates = [data, data.get("adapters") or {}, data.get("artifact_hashes") or {}]
    out: dict[str, set[str]] = {}
    for role in ROLES:
        for src in candidates:
            for key in (role, f"{role}.lora"):
                if key in src:
                    out[role] = _as_hashes(src[key])
                    break
            if role in out:
                break
    missing = [r for r in ROLES if r not in out]
    if missing:
        raise SubmissionError(f"manifest {manifest_path} has no adapter hash for: {', '.join(missing)}")
    return out


def _as_hashes(v) -> set[str]:
    if isinstance(v, str):
        return {v}
    if isinstance(v, dict):
        return {v["sha256"]} if "sha256" in v else set()
    if isinstance(v, list):
        return {h for x in v for h in _as_hashes(x)}
    return set()


# ------------------------------------------------------------------------------------------
# staging / zip / checker
# ------------------------------------------------------------------------------------------
def _stage_training(src: Path, dst: Path, excluded: list[str]) -> list[Path]:
    """Copy training/ minus exclusions. Returns weight-like files seen (for the TA check)."""
    weights: list[Path] = []
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if p.is_dir():
            continue
        reason = exclusion_reason(rel)
        if reason:
            excluded.append(f"training/{rel.as_posix()}: {reason}")
            if p.suffix.lower() in WEIGHT_SUFFIXES:
                weights.append(p)
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
    return weights


def _stage_role(src: Path, dst: Path) -> None:
    (dst / "checkpoint").mkdir(parents=True, exist_ok=True)
    for name in ADAPTER_FILES:
        shutil.copy2(src / "checkpoint" / name, dst / "checkpoint" / name)
    for p in _persona_files(src):
        shutil.copy2(p, dst / p.name)
    if (src / "agent.yaml").is_file():
        shutil.copy2(src / "agent.yaml", dst / "agent.yaml")


def write_zip(staging: Path, zip_path: Path) -> None:
    """Deterministic zip: sorted entries, fixed timestamps, POSIX names, top folder = ID."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(staging.rglob("*")):
            if p.is_file():
                info = zipfile.ZipInfo((Path(staging.name) / p.relative_to(staging)).as_posix(),
                                       date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                z.writestr(info, p.read_bytes())


def run_checker(zip_path: Path, repo: Path, checker: Path | None = None,
                python: str | None = None) -> CheckerResult:
    checker = checker or repo / "scripts" / "check_submission.py"
    proc = subprocess.run([python or sys.executable, str(checker), str(zip_path)],
                          cwd=str(repo), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    return CheckerResult(proc.returncode, (proc.stdout or "") + (proc.stderr or ""))


# ------------------------------------------------------------------------------------------
# main entry
# ------------------------------------------------------------------------------------------
def build_submission(student_id: str, *, repo: Path | str = ".", out_dir: Path | str | None = None,
                     agents_dir: Path | str | None = None, training_dir: Path | str | None = None,
                     manifest: Path | str | None = None, dry_run: bool = False,
                     run_official_checker: bool = True, checker: Path | str | None = None,
                     ta_hashes: dict[str, str] | None = None,
                     python: str | None = None) -> BuildResult:
    """Build handin/<id>/ and <id>.zip. Raises SubmissionError on any rule violation.

    agents_dir defaults to repo/agents/<student_id> (dry-run: repo/agents/example_student).
    Returns BuildResult; the caller (or ``main``) decides on ``result.ok``.
    """
    repo = Path(repo).resolve()
    if not STUDENT_ID_RE.fullmatch(student_id):
        raise SubmissionError(f"student id {student_id!r}: use lowercase letters, digits, '-' or '_'")
    out_dir = Path(out_dir) if out_dir else repo / "handin"
    training_src = Path(training_dir) if training_dir else repo / "training"
    if agents_dir is None:
        agents_dir = repo / (EXAMPLE_AGENT_DIR if dry_run else Path("agents") / student_id)
    agents_dir = Path(agents_dir)

    problems: list[str] = []
    warnings: list[str] = []
    if not training_src.is_dir():
        problems.append(f"{training_src} is missing")
    for role in ROLES:
        p, w = check_role_source(agents_dir / role, role)
        problems += p
        warnings += w
    if problems:
        raise SubmissionError(problems)

    # hash checks: TA weights and manifest
    ta = ta_hashes if ta_hashes is not None else ta_weight_hashes(repo)
    if not ta:
        warnings.append("no TA LoRA weights found under agents/_ta/ (run scripts/download_ta_loras.py): "
                        "cannot verify that the submission is not a TA LoRA")
    adapter_hashes: dict[str, str] = {}
    for role in ROLES:
        h = hash_file(agents_dir / role / "checkpoint" / "adapter_model.safetensors")
        adapter_hashes[role] = h
        if h in ta:
            problems.append(f"{role}: adapter_model.safetensors is identical to TA LoRA {ta[h]}; "
                            f"using TA weights is not allowed")
    if manifest:
        expected = load_manifest_expectations(Path(manifest))
        for role in ROLES:
            ck_hash = hash_dir(agents_dir / role / "checkpoint")
            if not ({adapter_hashes[role], ck_hash} & expected[role]):
                problems.append(f"{role}: adapter hash {adapter_hashes[role]} does not match manifest "
                                f"{sorted(expected[role])}")
    if problems:
        raise SubmissionError(problems)

    # stage
    staging = out_dir / student_id
    if staging.exists():
        shutil.rmtree(staging)
    excluded: list[str] = []
    weights = _stage_training(training_src, staging / "training", excluded)
    for w in weights:
        if hash_file(w) in ta:
            shutil.rmtree(staging)
            raise SubmissionError(f"training/{w.relative_to(training_src).as_posix()} is identical to "
                                  f"TA LoRA {ta[hash_file(w)]}")
    for role in ROLES:
        _stage_role(agents_dir / role, staging / "agents" / role)
    (staging / "training").mkdir(exist_ok=True)

    zip_path = out_dir / f"{student_id}.zip"
    write_zip(staging, zip_path)
    result = BuildResult(student_id, staging, zip_path, warnings, excluded, adapter_hashes,
                         dry_run=dry_run)
    if dry_run:
        result.expected_failures = _readme_failures(staging / "training" / "README.md")
    if run_official_checker:
        result.checker = run_checker(zip_path, repo, Path(checker) if checker else None, python)
        if not result.ok:
            zip_path.unlink(missing_ok=True)
    return result


def _readme_failures(readme: Path) -> list[str]:
    """The checker errors expected while the README is the unedited template."""
    if not readme.is_file():
        return ["training/README.md is missing (how to reproduce your agents: start from the "
                "template in the repository's training/README.md)"]
    text = readme.read_text(encoding="utf-8", errors="replace")
    out = []
    if "<Title of your approach>" in text:
        out.append("training/README.md: fill in the title")
    if "<student ID> <your name>" in text:
        out.append("training/README.md: fill in the author (student ID and name)")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student-id", help="lowercase student ID (omit with --dry-run)")
    ap.add_argument("--dry-run", action="store_true",
                    help="use agents/example_student (identity adapter) and a temporary ID")
    ap.add_argument("--repo", default=".", help="repository root (default: cwd)")
    ap.add_argument("--out-dir", help="default: <repo>/handin")
    ap.add_argument("--agents-dir", help="default: <repo>/agents/<student_id>")
    ap.add_argument("--manifest", help="JSON manifest with the expected seller/buyer adapter hashes")
    a = ap.parse_args(argv)
    sid = a.student_id or (DRY_RUN_ID if a.dry_run else None)
    if not sid:
        ap.error("--student-id is required unless --dry-run")
    try:
        r = build_submission(sid, repo=a.repo, out_dir=a.out_dir, agents_dir=a.agents_dir,
                             manifest=a.manifest, dry_run=a.dry_run)
    except SubmissionError as exc:
        print("SUBMISSION REJECTED:")
        for p in exc.problems:
            print(f"  - {p}")
        return 1
    for w in r.warnings:
        print(f"warning: {w}")
    print(f"excluded {len(r.excluded)} file(s) from training/")
    for e in r.excluded:
        print(f"  - {e}")
    for role, h in r.adapter_hashes.items():
        print(f"{role} adapter {h}")
    print("---- official check_submission.py output ----")
    print(r.checker.output.rstrip())
    print("---------------------------------------------")
    if r.checker.returncode == 0:
        print(f"OK: {r.zip_path}")
        return 0
    if r.ok:
        print("DRY-RUN OK: the only checker errors are the expected unfilled training/README.md "
              "title/author (ticket 11 fills it). Everything else passed.")
        print(f"zip kept at {r.zip_path}")
        return 0
    print("ABORTED: the official checker rejected the submission; zip deleted.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
