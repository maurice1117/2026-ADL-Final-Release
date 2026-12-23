"""Market materializer: experiment config -> agents folders + local economy config copy,
then dry-run seat check and mock execution against the (unmodified) TA engine.

Everything is written under ``<repo>/materialized/<run_id>/`` (gitignored); run outputs go to
``<repo>/runs/<run_id>/``. The TA ``configs/*.yaml`` are only read, never written.

Layout::

    materialized/<run_id>/
        agents/<variant>_r<k>/<role>/{agent.yaml, persona_1..3.md, checkpoint/}
        scripted_ta/<role>_<strategy>/agent.yaml        (opponents="scripted" only)
        economy.yaml                                     (copy of configs/economy.yaml, edited)
        materialize.json                                 (agent -> variant/replica/hash map)
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import ExperimentConfig, config_hash
from .errors import ResearchError
from .hashing import hash_dir, hash_file
from .launch import LaunchPlan
from .manifest import build_manifest, write_manifest

N_PERSONA_FILES = 3          # persona_1..3.md, identical copies ("1·1·1")
PERSONAS_PLAYED = 1          # only persona_1 plays: 12 student agents + 3 TA anchors (§3.4)
SCRIPTED = {
    "seller": ["zi_seller", "markup_seller", "list_seller"],
    "buyer": ["zi_buyer", "greedy_buyer", "bargain_buyer"],
}
TA_ANCHORS = 3


class MaterializeError(ResearchError):
    pass


class SeatMismatch(MaterializeError):
    def __init__(self, problems: list[str]):
        super().__init__("dry-run seat check failed: " + "; ".join(problems))
        self.problems = problems


@dataclass
class Materialized:
    cfg: ExperimentConfig
    repo_root: Path
    out_dir: Path
    economy_path: Path
    agents: list[dict] = field(default_factory=list)   # one entry per student agent folder
    repeats: int = 1
    opponents: str = "ta"
    extra_buyers: list[dict] = field(default_factory=list)   # buyer_mix student seats (not under test)
    buyer_ids: list[str] = field(default_factory=list)       # buyer_mix: the 10 engine ids every market must seat

    @property
    def economy_rel(self) -> str:
        return self.economy_path.relative_to(self.repo_root).as_posix()

    @property
    def student_count(self) -> int:
        return len(self.agents)


# ----------------------------------------------------------------------------- helpers --

def _rel(root: Path, p: Path) -> str:
    return p.relative_to(root).as_posix()


def _copy_tree(src: Path, dst: Path) -> None:
    """Copy a directory; hard-link files where possible (large LoRA weights)."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.rglob("*")):
        t = dst / f.relative_to(src)
        if f.is_dir():
            t.mkdir(parents=True, exist_ok=True)
        else:
            try:
                os.link(f, t)
            except OSError:
                shutil.copy2(f, t)


def _abs(root: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else root / q


def _safe_out_root(repo_root: Path, out_root: str | Path) -> Path:
    p = Path(out_root)
    if p.is_absolute() or ".." in p.parts:
        raise MaterializeError("out_root must be relative to the repo root, without '..' "
                               "(the engine only accepts repo-relative agent paths)")
    return repo_root / p


# ------------------------------------------------------------------------- buyer mix --

TA_BUYER_DIR = "agents/_ta/buyer"


def _buyer_mix(cfg: ExperimentConfig, plan: LaunchPlan, root: Path, out_dir: Path
               ) -> tuple[list[str], list[dict], list[str]]:
    """Phase 1 seller market with a mixed buyer side (R106): the engine samples the TA buyer *set* to fill the 10
    buyer seats, so that set is written as exactly 10 agents -- it then seats each once per market.

    * TA seats: the TA buyer folder (3 personas) plus, for the rest, copies under another id that play its first
      personas and point at the same LoRA folder (one adapter on the server).
    * Student seats: one folder per replica; the replicas of a group share one checkpoint copy (one adapter).

    Returns (economy entries of the TA buyer set, one record per student seat, the 10 engine agent ids)."""
    mix = cfg.buyer_mix
    ta_src = root / TA_BUYER_DIR
    ta_spec = yaml.safe_load((ta_src / "agent.yaml").read_text(encoding="utf-8"))
    personas = sorted(ta_src.glob("persona_*.md"), key=lambda p: int(p.stem.split("_")[1]))
    entries, ids, left, extra = [], [], mix.ta_buyers, 0
    if left >= len(personas):
        entries.append(f"{TA_BUYER_DIR}/agent.yaml")
        ids += [f"{ta_spec['id']}_p{k + 1}" for k in range(len(personas))]
        left -= len(personas)
    while left > 0:
        n = min(left, len(personas))
        extra += 1
        name = f"{ta_spec['id']}_x{extra}"
        folder = out_dir / "ta_copies" / name
        folder.mkdir(parents=True)
        for p in personas[:n]:                                  # a persona must lie inside the agent folder
            shutil.copyfile(p, folder / p.name)
        spec = {**ta_spec, "id": name, "role": "buyer", "controller": "llm", "personas": [p.name for p in personas[:n]],
                "lora": os.path.relpath(ta_src / "checkpoint", folder).replace(os.sep, "/")}
        (folder / "agent.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
        entries.append(_rel(root, folder / "agent.yaml"))
        ids += [f"{name}_p{k + 1}" for k in range(n)]
        left -= n

    records: list[dict] = []
    for g in mix.groups:
        lora_info, persona_info = plan.artifacts[f"{g.name}.lora"], plan.artifacts[f"{g.name}.persona"]
        lora_src, persona_src = _abs(root, lora_info["path"]), _abs(root, persona_info["path"])
        if not lora_src.is_dir():
            raise MaterializeError(f"{g.name}: lora_ref must be an adapter directory: {lora_src}")
        checkpoint = out_dir / "buyer_loras" / g.seat_name
        _copy_tree(lora_src, checkpoint)
        if hash_dir(checkpoint) != lora_info["sha256"]:
            raise MaterializeError(f"{g.name}: copied LoRA hash differs from registered {lora_info['sha256']}")
        for k in range(1, g.replicas + 1):
            owner = f"{g.seat_name}_r{k}"
            folder = out_dir / "buyers" / owner / "buyer"
            folder.mkdir(parents=True)
            (folder / "agent.yaml").write_text(
                f"reasoning: false\nlora: {os.path.relpath(checkpoint, folder).replace(os.sep, '/')}\n", encoding="utf-8")
            for i in range(1, N_PERSONA_FILES + 1):
                shutil.copyfile(persona_src, folder / f"persona_{i}.md")
                if hash_file(folder / f"persona_{i}.md") != persona_info["sha256"]:
                    raise MaterializeError(f"{owner}: copied persona hash differs from registered {persona_info['sha256']}")
            entries.append(_rel(root, folder))
            ids.append(f"{owner}_buyer_p1")
            records.append({"owner": owner, "agent_id": f"{owner}_buyer", "group": g.name, "replica": k, "role": "buyer",
                            "folder": _rel(root, folder), "persona_hash": persona_info["sha256"],
                            "lora_hash": lora_info["sha256"]})
    return entries, records, ids


# --------------------------------------------------------------------------- materialize --

def materialize(
    cfg: ExperimentConfig,
    plan: LaunchPlan,
    *,
    repo_root: str | Path = ".",
    out_root: str | Path = "materialized",
    base_economy: str | Path = "configs/economy.yaml",
    repeats: int = 1,
    opponents: str = "ta",
    overwrite: bool = True,
    ta_anchors: bool | None = None,
) -> Materialized:
    """Write agent folders and the economy config copy. ``plan`` comes from ``check_launch``
    (its hashes are re-verified against what is copied)."""
    if opponents not in ("ta", "scripted"):
        raise MaterializeError(f"opponents must be 'ta' or 'scripted', got {opponents!r}")
    if cfg.buyer_mix and opponents != "ta":
        raise MaterializeError("buyer_mix needs the TA opponents")
    root = Path(repo_root).resolve()
    out_dir = _safe_out_root(root, out_root) / cfg.run_id
    if out_dir.exists():
        if not overwrite:
            raise MaterializeError(f"{out_dir} already exists")
        shutil.rmtree(out_dir)
    agents_dir = out_dir / "agents"
    role = cfg.role
    agents: list[dict] = []

    for v in cfg.variants:
        lora_info = plan.artifacts[f"{v.name}.lora"]
        persona_info = plan.artifacts[f"{v.name}.persona"]
        lora_src = _abs(root, lora_info["path"])
        persona_src = _abs(root, persona_info["path"])
        if not lora_src.is_dir():
            raise MaterializeError(f"{v.name}: lora_ref must be an adapter directory: {lora_src}")
        if not persona_src.is_file():
            raise MaterializeError(f"{v.name}: persona_ref must be a file: {persona_src}")
        for k in range(1, v.replicas + 1):
            owner = f"{v.seat_name or v.name}_r{k}"     # seat_name: same seat ids across matched runs
            folder = agents_dir / owner / role
            folder.mkdir(parents=True)
            (folder / "agent.yaml").write_text(f"reasoning: {'true' if v.reasoning else 'false'}\n", encoding="utf-8")
            for i in range(1, N_PERSONA_FILES + 1):
                shutil.copyfile(persona_src, folder / f"persona_{i}.md")
            _copy_tree(lora_src, folder / "checkpoint")
            lora_hash = hash_dir(folder / "checkpoint")
            persona_hashes = [hash_file(folder / f"persona_{i}.md")
                              for i in range(1, N_PERSONA_FILES + 1)]
            if lora_hash != lora_info["sha256"]:
                raise MaterializeError(f"{owner}: copied LoRA hash {lora_hash} != registered "
                                       f"{lora_info['sha256']}")
            if any(h != persona_info["sha256"] for h in persona_hashes):
                raise MaterializeError(f"{owner}: copied persona hash differs from registered "
                                       f"{persona_info['sha256']}")
            agents.append({
                "owner": owner, "agent_id": f"{owner}_{role}", "variant": v.name, "replica": k,
                "role": role, "folder": _rel(root, folder),
                "persona_hash": persona_info["sha256"], "lora_hash": lora_info["sha256"],
            })

    # --- economy config copy ---
    econ = yaml.safe_load(_abs(root, str(base_economy)).read_text(encoding="utf-8"))
    sides = {"sellers": [], "buyers": []}
    sides[f"{role}s"] = [_rel(root, agents_dir) + "/*"]
    other = "buyers" if role == "seller" else "sellers"
    econ["name"] = f"{cfg.run_id}_{role}"
    econ["seed"] = cfg.seed
    econ["market_count"] = "max"
    econ["rotate"] = cfg.rotate
    econ["repeats"] = repeats
    ta_override = cfg.ta_anchors if ta_anchors is None else ta_anchors
    if ta_override is not None:                      # unset: the base economy's value, nothing written
        econ["ta_anchors"] = ta_override
    econ["save_trajectories"] = True
    econ["personas_per_student"] = PERSONAS_PLAYED
    econ.setdefault("market", {}).setdefault("schema", {})["items"] = plan.artifacts["item_list"]["path"]
    econ["agents"] = {**(econ.get("agents") or {}), "student": sides}
    extra_buyers, buyer_ids = [], []
    if cfg.buyer_mix:
        entries, extra_buyers, buyer_ids = _buyer_mix(cfg, plan, root, out_dir)
        econ["agents"]["ta"] = {**(econ["agents"].get("ta") or {}), "buyers": entries}
    if opponents == "scripted":
        ta = {"sellers": [], "buyers": []}
        for r, strategies in SCRIPTED.items():
            for s in strategies:
                d = out_dir / "scripted_ta" / f"{r}_{s}"
                d.mkdir(parents=True)
                (d / "agent.yaml").write_text(yaml.safe_dump(
                    {"id": f"ta_{s}", "role": r, "owner": "ta", "controller": "scripted",
                     "strategy": s}, sort_keys=False), encoding="utf-8")
                ta[f"{r}s"].append(_rel(root, d / "agent.yaml"))
        econ["agents"]["ta"] = ta
    # the phase the config asks for must be the one the engine is run with
    econ_path = out_dir / "economy.yaml"
    econ_path.write_text(yaml.safe_dump(econ, sort_keys=False, allow_unicode=True), encoding="utf-8")
    m = Materialized(cfg, root, out_dir, econ_path, agents, repeats, opponents, extra_buyers, buyer_ids)
    (out_dir / "materialize.json").write_text(json.dumps({
        "run_id": cfg.run_id, "role": role, "phase": cfg.phase, "repeats": repeats,
        "opponents": opponents, "economy": m.economy_rel, "agents": agents,
        **({"extra_buyers": extra_buyers} if extra_buyers else {}),
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return m


# ------------------------------------------------------------------------- engine calls --

def _engine(m: Materialized, extra: list[str]) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    return subprocess.run(
        [sys.executable, "run_economy.py", "--phase", str(m.cfg.phase), "--config", m.economy_rel,
         "--mock-llm", *extra],
        cwd=m.repo_root, capture_output=True, text=True, encoding="utf-8", env=env)


_SELLERS = re.compile(r"^\s*(\S+): (\d+) sellers (\[.*\])\s*$")
_BUYERS = re.compile(r"^\s*(\d+) buyers\s+(\[.*\])\s*$")


def parse_plan(stdout: str) -> list[dict]:
    """Parse the engine's ``--dry-run`` market listing -> [{market, sellers, buyers}]."""
    out: list[dict] = []
    cur = None
    for line in stdout.splitlines():
        s = _SELLERS.match(line)
        if s:
            cur = {"market": s.group(1), "sellers": ast.literal_eval(s.group(3)), "buyers": []}
            out.append(cur)
            continue
        b = _BUYERS.match(line)
        if b and cur is not None:
            cur["buyers"] = ast.literal_eval(b.group(2))
    return out


def expected_seats(m: Materialized, *, ta_anchors: int = TA_ANCHORS,
                   students: int | None = None) -> dict:
    """Expected per-economy layout from the design (§3.4), independent of the engine's output.
    ``students`` pins the intended number of student agents (e.g. 12 = B0-B3 x 3), so a config
    with the wrong replica count is caught; default: what the config materialized."""
    cfg = m.cfg
    if cfg.ta_anchors is False and ta_anchors == TA_ANCHORS:
        ta_anchors = 0                               # no TA anchors play among the students
    per_market = 5 if cfg.role == "seller" else 10
    students = (m.student_count if students is None else students) * PERSONAS_PLAYED
    return {
        "role": cfg.role,
        "students": students,
        "ta_anchors": ta_anchors,
        "per_market": per_market,
        "markets_per_economy": math.ceil((students + ta_anchors) / per_market),
        "repeats": m.repeats,
    }


def check_seats(m: Materialized, stdout: str, expected: dict | None = None) -> dict:
    """Compare parsed dry-run seating with the expectation; raise ``SeatMismatch``."""
    exp = expected or expected_seats(m)
    plan = parse_plan(stdout)
    role_key = f"{exp['role']}s"
    problems: list[str] = []
    rx = re.compile(r"_r\d+$")
    bases: dict[str, list[dict]] = {}
    for p in plan:
        bases.setdefault(rx.sub("", p["market"]), []).append(p)
    want_markets = exp["markets_per_economy"] * exp["repeats"]
    if len(bases) != want_markets:
        problems.append(f"{len(bases)} markets, expected {want_markets}")
    student_ids = {a["agent_id"] for a in m.agents}
    per_repeat: dict[str, list[str]] = {}
    for base, ps in bases.items():
        per_repeat.setdefault(base.split("_")[0], []).extend(
            x for x in ps[0][role_key])
        sizes = {len(x[role_key]) for x in ps}
        if exp["role"] == "seller" and sizes != {exp["per_market"]}:
            problems.append(f"{base}: seller counts {sorted(sizes)} != {exp['per_market']}")
    for rep, ids in sorted(per_repeat.items()):
        stud = [i for i in ids if any(i.startswith(s + "_") for s in student_ids)]
        if len(stud) != exp["students"] or len(set(stud)) != len(stud):
            problems.append(f"economy {rep}: {len(stud)} student seats ({len(set(stud))} distinct), "
                            f"expected {exp['students']}")
        # padding seats are copies of a TA agent (``ta_seller_p1_2``): count the base agents
        ta = list(dict.fromkeys(re.sub(r"_\d+$", "", i) for i in ids if i.startswith("ta_")))
        # sellers: exactly the anchors; buyers: markets are also padded with (ungraded) TA copies
        if len(ta) < exp["ta_anchors"] or (exp["role"] == "seller" and len(ta) != exp["ta_anchors"]):
            problems.append(f"economy {rep}: {len(ta)} distinct TA agents, expected "
                            f"{'exactly' if exp['role'] == 'seller' else '>='} {exp['ta_anchors']}")
    if m.buyer_ids:                        # buyer_mix: every market seats exactly these 10 buyers
        for p in plan:
            if sorted(p["buyers"]) != sorted(m.buyer_ids):
                problems.append(f"{p['market']}: buyers {sorted(p['buyers'])}, expected {sorted(m.buyer_ids)}")
    if problems:
        raise SeatMismatch(problems)
    return {"markets": len(bases), "expected": exp, "plan": plan}


def dry_run(m: Materialized, expected: dict | None = None) -> dict:
    """materialize done -> ``--mock-llm --dry-run`` -> seat comparison (raises on mismatch)."""
    r = _engine(m, ["--dry-run"])
    if r.returncode != 0:
        raise MaterializeError(f"engine dry-run failed ({r.returncode}): {r.stderr.strip()[-600:]}")
    return check_seats(m, r.stdout, expected)


def run_mock(m: Materialized, plan: LaunchPlan, *, runs_dir: str | Path = "runs",
             gpu_model: str | None = None) -> Path:
    """Full ``--mock-llm`` run -> ``runs/<run_id>/`` (engine output + manifest.json)."""
    dest = _abs(m.repo_root, str(runs_dir)) / m.cfg.run_id
    if dest.exists():
        raise MaterializeError(f"{dest} already exists; remove it or pick another run_id")
    t0 = time.time()
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    r = _engine(m, [])
    if r.returncode != 0:
        raise MaterializeError(f"engine mock run failed ({r.returncode}): {r.stderr.strip()[-600:]}")
    mt = re.search(r"^wrote (.+?)\s{2}\(", r.stdout, re.M)
    if not mt:
        raise MaterializeError("could not find the engine's output folder in its stdout")
    src = Path(mt.group(1))
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dest))
    manifest = build_manifest(
        m.cfg, repo_dir=m.repo_root, artifact_hashes=plan.artifacts,
        wall_time_s=time.time() - t0, gpu_h=0.0, gpu_model=gpu_model,
        extra_hashes={"economy_config": hash_file(m.economy_path)},
        status="mock", started_at=started)
    manifest["mock_llm"] = True
    manifest["opponents"] = m.opponents
    manifest["repeats"] = m.repeats
    manifest["economy_config"] = m.economy_rel
    manifest["agents"] = m.agents
    if m.extra_buyers:
        manifest["extra_buyers"] = m.extra_buyers
    write_manifest(dest, manifest)
    return dest


# ----------------------------------------------------------------------------- real run --

HEARTBEAT_S = 60.0           # manifest rewritten this often while the engine runs (disconnect-safe)
ENGINE_SCRIPT = "run_economy"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _engine_out_root(m: Materialized) -> Path:
    econ = yaml.safe_load(m.economy_path.read_text(encoding="utf-8")) or {}
    return m.repo_root / str(econ.get("output_dir") or "results")


def _engine_dirs(root: Path) -> set[Path]:
    return {p for p in root.glob(f"{ENGINE_SCRIPT}_*") if p.is_dir()} if root.is_dir() else set()


def _engine_resumable(engine_dir: Path | None) -> bool:
    """The engine's own --resume needs config.yaml and metadata.json in its run folder."""
    return bool(engine_dir) and (engine_dir / "config.yaml").is_file() \
        and (engine_dir / "metadata.json").is_file()


def finished_markets(engine_dir: Path | None) -> list[str]:
    """Markets the engine has finished: ``markets/<id>/scores.json`` is written atomically at the end
    of a market (a half-played market has no scores.json and is replayed by --resume)."""
    if not engine_dir or not (Path(engine_dir) / "markets").is_dir():
        return []
    return sorted(d.name for d in (Path(engine_dir) / "markets").iterdir()
                  if d.is_dir() and (d / "scores.json").is_file())


def read_manifest(run_dir: str | Path) -> dict | None:
    p = Path(run_dir) / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


class _SessionManifest:
    """One manifest per run; every engine session (first run, each resume) is a row in
    ``sessions``. Top-level ``gpu_h`` / ``wall_time_s`` are the sums, so the ledger counts the
    whole run, interrupted sessions included. Rewritten every heartbeat while the engine runs, so
    a Colab disconnect loses at most one heartbeat of GPU time."""

    def __init__(self, m: Materialized, plan: LaunchPlan, dest: Path, *, prior: dict | None,
                 gpu_model: str | None, gpu_count: int, engine_out: str | None):
        self.m, self.plan, self.dest = m, plan, dest
        self.gpu_model, self.gpu_count = gpu_model, gpu_count
        self.prior_sessions = []
        for s in (prior or {}).get("sessions", []):
            s = dict(s)
            if s.get("status") == "running":          # last writer died (disconnect)
                s["status"] = "lost"
            self.prior_sessions.append(s)
        self.started_at = (prior or {}).get("started_at") or _now()
        self.engine_out = engine_out
        self.t0 = time.time()
        self.session = {"started_at": _now(), "resume": prior is not None, "status": "running",
                        "exit_code": None, "wall_time_s": 0.0, "gpu_h": 0.0,
                        "gpu_model": gpu_model, "gpu_count": gpu_count}

    def write(self, status: str | None = None, exit_code: int | None = None) -> dict:
        wall = time.time() - self.t0
        self.session.update(wall_time_s=wall, gpu_h=wall / 3600.0 * self.gpu_count,
                            ended_at=_now())
        if status:
            self.session["status"] = status
        if exit_code is not None:
            self.session["exit_code"] = exit_code
        sessions = self.prior_sessions + [self.session]
        mf = build_manifest(
            self.m.cfg, repo_dir=self.m.repo_root, artifact_hashes=self.plan.artifacts,
            wall_time_s=sum(float(s.get("wall_time_s") or 0) for s in sessions),
            gpu_h=sum(float(s.get("gpu_h") or 0) for s in sessions),
            gpu_model=self.gpu_model,
            extra_hashes={"economy_config": hash_file(self.m.economy_path)},
            status=self.session["status"], started_at=self.started_at)
        mf.update({"mock_llm": False, "opponents": self.m.opponents, "repeats": self.m.repeats,
                   "economy_config": self.m.economy_rel, "agents": self.m.agents,
                   "engine_out": self.engine_out, "sessions": sessions})
        if self.m.extra_buyers:
            mf["extra_buyers"] = self.m.extra_buyers
        write_manifest(self.dest, mf)
        return mf


def run_real(m: Materialized, plan: LaunchPlan, *, runs_dir: str | Path = "runs",
             resume: bool = False, launch_vllm: bool = True, engine_flags: tuple[str, ...] = (),
             gpu_model: str | None = None, gpu_count: int = 1,
             heartbeat_s: float = HEARTBEAT_S, stop_after_markets: int | None = None,
             stop_poll_s: float = 5.0) -> Path:
    """Real (vLLM) run of the materialized economy -> ``runs/<run_id>/``.

    ``resume=False``: a new run (``runs/<run_id>/`` must not hold a manifest yet).
    ``resume=True``: continue the engine output recorded in that manifest
    (``run_economy.py --resume``); GPU-h of every session is added up.
    The manifest is written before the engine starts and every ``heartbeat_s`` seconds.
    ``engine_flags`` is passed through to the engine (tests use ``--mock-llm``).
    ``stop_after_markets=N``: stop the engine once N markets of its output are finished (planned pause,
    e.g. the R045 go/no-go market); the run is left ``interrupted`` with ``stopped_after_markets`` in the
    session, so ``--resume`` plays the remaining markets and replays the half-played one."""
    from .manifest import detect_gpu

    if stop_after_markets is not None and stop_after_markets < 1:
        raise MaterializeError("--stop-after-markets must be >= 1")
    dest = _abs(m.repo_root, str(runs_dir)) / m.cfg.run_id
    prior = read_manifest(dest)
    if resume:
        if prior is None:
            raise MaterializeError(f"--resume: no manifest in {dest}; nothing to continue")
        if prior.get("status") in ("completed", "mock"):
            raise MaterializeError(f"--resume: {m.cfg.run_id} is already {prior['status']}")
        if prior.get("config_hash") and prior["config_hash"] != config_hash(m.cfg):
            raise MaterializeError("--resume: experiment config changed since the run started")
        engine_out = prior.get("engine_out")
        if engine_out and not (m.repo_root / engine_out).is_dir():
            raise MaterializeError(f"--resume: engine output {engine_out!r} not found "
                                   "(on Colab, re-link results/ to Drive first)")
        if not _engine_resumable(m.repo_root / engine_out if engine_out else None):
            # the engine stopped before it wrote its run folder (e.g. vLLM never came up):
            # nothing to continue, so start the engine afresh; GPU-h of earlier sessions stay counted
            print(f"--resume: engine output {engine_out!r} has no run state "
                  "(config.yaml / metadata.json); starting the engine again", flush=True)
            engine_out = None
            resume_engine = False
        else:
            resume_engine = True
    else:
        if prior is not None:
            raise MaterializeError(f"{dest} already has a manifest; use --resume or another run_id")
        engine_out = None
        resume_engine = False

    gpu_model = gpu_model if gpu_model is not None else detect_gpu()
    sm = _SessionManifest(m, plan, dest, prior=prior, gpu_model=gpu_model, gpu_count=gpu_count,
                          engine_out=engine_out)
    sm.write()                                           # before any GPU time is spent

    out_root = _engine_out_root(m)
    before = _engine_dirs(out_root)
    cmd = [sys.executable, "run_economy.py"]
    cmd += ["--resume", engine_out] if resume_engine else ["--phase", str(m.cfg.phase),
                                                    "--config", m.economy_rel]
    if launch_vllm:
        cmd.append("--launch-vllm")
    cmd += list(engine_flags)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}

    stop = threading.Event()
    lock = threading.Lock()
    paused = threading.Event()
    proc: subprocess.Popen | None = None

    def pause_engine() -> None:
        if os.name == "nt":
            proc.terminate()
        else:
            proc.send_signal(signal.SIGINT)              # engine saves finished markets on SIGINT

    def watch_markets() -> None:                         # planned pause after N finished markets
        while not stop.wait(stop_poll_s):
            with lock:
                detect_out()
                eo = m.repo_root / sm.engine_out if sm.engine_out else None
            if len(finished_markets(eo)) >= stop_after_markets and proc.poll() is None:
                paused.set()
                print(f"--stop-after-markets {stop_after_markets}: {finished_markets(eo)} finished; "
                      "stopping the engine (continue later with --resume)", flush=True)
                pause_engine()
                return

    def detect_out() -> None:
        if sm.engine_out is None:
            new = sorted(_engine_dirs(out_root) - before, key=lambda p: p.stat().st_mtime)
            if new:
                sm.engine_out = _rel(m.repo_root, new[-1])

    def beat() -> None:
        while not stop.wait(heartbeat_s):
            with lock:
                detect_out()
                sm.write()

    hb = threading.Thread(target=beat, daemon=True)
    proc = subprocess.Popen(cmd, cwd=m.repo_root, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", env=env)
    hb.start()
    watcher = None
    if stop_after_markets is not None:
        watcher = threading.Thread(target=watch_markets, daemon=True)
        watcher.start()
    status, rc = "failed", None
    try:
        for line in proc.stdout:                         # stream engine output to the notebook
            print(line, end="", flush=True)
        rc = proc.wait()
        status = "completed" if rc == 0 else ("interrupted" if rc == 130 else "failed")
    except KeyboardInterrupt:
        pause_engine()
        try:
            rc = proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()
        status = "interrupted"
    finally:
        stop.set()
        hb.join()
        if watcher is not None:
            watcher.join()
        if status == "completed":                     # the engine finished before the pause landed
            paused.clear()
        if paused.is_set():
            status = "interrupted"
            sm.session["stopped_after_markets"] = stop_after_markets
        with lock:
            detect_out()
            sm.write(status=status, exit_code=rc)

    if status == "completed" and sm.engine_out:
        shutil.copytree(m.repo_root / sm.engine_out, dest, dirs_exist_ok=True)
        sm.write(status=status, exit_code=rc)            # manifest after the copy, so it wins
    if paused.is_set():
        print(f"paused as asked after {stop_after_markets} market(s); finished: "
              f"{finished_markets(m.repo_root / sm.engine_out if sm.engine_out else None)}; "
              f"engine output {sm.engine_out}; continue with --resume", flush=True)
        return dest
    if status != "completed":
        hint = (f"; continue with --resume (engine output {sm.engine_out})" if sm.engine_out
                else "")
        raise MaterializeError(f"engine run {status} (exit {rc}){hint}")
    return dest


def run_all(cfg: ExperimentConfig, plan: LaunchPlan, *, repo_root: str | Path = ".",
            runs_dir: str | Path = "runs", out_root: str | Path = "materialized",
            repeats: int = 1, opponents: str = "ta", mock_run: bool = True,
            expect_students: int | None = None, real: bool = False, resume: bool = False,
            launch_vllm: bool = True, stop_after_markets: int | None = None) -> dict:
    """The one-command flow: materialize -> dry-run + seat check -> mock run, or a real
    (vLLM) run with ``real=True`` (``resume=True`` continues an interrupted one)."""
    m = materialize(cfg, plan, repo_root=repo_root, out_root=out_root,
                    repeats=repeats, opponents=opponents)
    seats = dry_run(m, expected_seats(m, students=expect_students))
    result = {"materialized": m, "seats": seats, "run_dir": None}
    if mock_run and (real or resume):                  # mock_run=False: stop after the seat check
        result["run_dir"] = run_real(m, plan, runs_dir=runs_dir, resume=resume,
                                     launch_vllm=launch_vllm, stop_after_markets=stop_after_markets)
    elif mock_run:
        result["run_dir"] = run_mock(m, plan, runs_dir=runs_dir)
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse
    from .budget import BudgetLedger, ledger_for
    from .manifest import detect_gpu
    from .config import load_config
    from .launch import check_launch
    from .registry import FrozenRegistry

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", help="experiment config (experiments/R000_seller.yaml)")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--repeats", type=int, default=1, help="economies to play (default 1)")
    ap.add_argument("--opponents", choices=["ta", "scripted"], default="ta")
    ap.add_argument("--expect-students", type=int, default=None,
                    help="intended number of student agents (e.g. 12); fails if the config differs")
    ap.add_argument("--dry-run-only", action="store_true", help="stop after the seat check")
    ap.add_argument("--real", action="store_true",
                    help="real vLLM run (GPU, spends GPU-h) instead of the --mock-llm run")
    ap.add_argument("--resume", action="store_true",
                    help="continue the interrupted real run of this run_id (implies --real)")
    ap.add_argument("--no-launch-vllm", action="store_true",
                    help="with --real: use an already running vLLM server")
    ap.add_argument("--stop-after-markets", type=int, default=None, metavar="N",
                    help="with --real/--resume: pause once N markets are finished (R045 go/no-go); "
                         "--resume plays the rest")
    ap.add_argument("--registry", default="experiments/frozen_registry.json")
    ap.add_argument("--lab-caps", default="experiments/lab_caps.yaml",
                    help="per-milestone lab-3090 caps (user-edited)")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    try:
        cfg = load_config(a.config)
        # resuming: this run's own GPU-h is already inside its declared budget
        excl = (cfg.run_id,) if a.resume else ()
        if a.real or a.resume:   # real run: the hardware decides the ledger (lab 3090 -> per-milestone cap)
            ledger = ledger_for(detect_gpu(), cfg.milestone, root / a.runs_dir,
                                caps_path=root / a.lab_caps, exclude_run_ids=excl)
        else:
            ledger = BudgetLedger(root / a.runs_dir, exclude_run_ids=excl)
        plan = check_launch(cfg, ledger=ledger,
                            registry=FrozenRegistry(root / a.registry, base_dir=root), base_dir=root)
        res = run_all(cfg, plan, repo_root=root, runs_dir=a.runs_dir, repeats=a.repeats,
                      opponents=a.opponents, mock_run=not a.dry_run_only,
                      expect_students=a.expect_students, real=a.real, resume=a.resume,
                      launch_vllm=not a.no_launch_vllm, stop_after_markets=a.stop_after_markets)
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    s = res["seats"]
    print(f"seats OK: {s['markets']} markets/{a.repeats} economy, expected {s['expected']}")
    if res["run_dir"]:
        print(f"{'real' if (a.real or a.resume) else 'mock'} run: {res['run_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
