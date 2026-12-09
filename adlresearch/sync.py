"""Bring lab results back to the local machine (Phase A ticket 06).

    python -m adlresearch.sync pack RUN_DIR [RUN_DIR ...] --out X.tar.gz [--include-transcripts] [--max-file-mb 50]
    python -m adlresearch.sync unpack X.tar.gz --runs-dir runs

``pack`` takes only small whitelisted files of each directory (a run dir, a metrics dir or an SFT work
dir): manifest.json, analysis/**, scores.jsonl, standings.*, summary.json, economy_stats.json,
metadata.json, the metrics export, and the SFT adapter_check / train_log / vllm_check / sft_run.log.
Transcripts (markets/**, inference.jsonl) only with ``--include-transcripts``. Adapter / model weights
are NEVER packed. A file over the size limit is left out and listed. The archive carries SHA256SUMS.

``unpack`` validates everything BEFORE writing anything: member paths (no absolute path, ``..``,
drive letter, link or device), SHA256SUMS against the bytes, and the local manifests: a local
manifest with a later ``written_at`` than the archive's is never overwritten. Archive layout:
``<dir name>/<relative path>``; unpack extracts to ``<runs-dir>/<dir name>/...``.
"""
from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import io
import json
import sys
import tarfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .errors import ResearchError

SUMS_NAME = "SHA256SUMS"
DEFAULT_MAX_FILE_MB = 50.0
WHITELIST = (
    "manifest.json", "analysis/*", "scores.jsonl", "standings.*", "summary.json", "economy_stats.json",
    "metadata.json",                                                        # engine run / SFT metadata
    "adapter_check.json", "train_log.jsonl", "vllm_check.json", "sft_run.log",   # SFT
    "agent_market_scores.csv", "anchors.*", "variant_summary.*", "paired_comparisons.*",
    "results.json", "SCHEMA.md", "result_summary.md",                      # adlresearch.metrics output
)
TRANSCRIPTS = ("markets/*", "inference.jsonl")
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf")


class SyncError(ResearchError):
    """Pack / unpack refused."""


@dataclass
class PackResult:
    archive: Path
    included: list[str] = field(default_factory=list)
    excluded: list[tuple[str, str]] = field(default_factory=list)      # (path, reason)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _is_weight(rel: str) -> bool:
    p = PurePosixPath(rel)
    return p.suffix.lower() in WEIGHT_SUFFIXES or "adapter" in p.parts[:-1] or "checkpoint" in p.parts[:-1]


def select_files(root: Path, *, include_transcripts: bool = False,
                 max_bytes: int = int(DEFAULT_MAX_FILE_MB * 1024 * 1024)
                 ) -> tuple[list[str], list[tuple[str, str]]]:
    """Whitelisted files of ``root`` (posix relative paths) and the whitelisted ones left out."""
    patterns = WHITELIST + (TRANSCRIPTS if include_transcripts else ())
    included, excluded = [], []
    for f in sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()):
        rel = f.relative_to(root).as_posix()
        if _is_weight(rel):
            if rel.endswith(WEIGHT_SUFFIXES):
                excluded.append((rel, "model weights are never packed"))
            continue
        if not any(fnmatch.fnmatchcase(rel, pat) for pat in patterns):
            continue
        size = f.stat().st_size
        if size > max_bytes:
            excluded.append((rel, f"{size / 1024 ** 2:.1f} MB > limit {max_bytes / 1024 ** 2:g} MB"))
        else:
            included.append(rel)
    return included, excluded


def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode, ti.type = len(data), 0, 0o644, tarfile.REGTYPE
    tar.addfile(ti, io.BytesIO(data))


def pack(run_dirs: list[str | Path], out: str | Path, *, include_transcripts: bool = False,
         max_file_mb: float = DEFAULT_MAX_FILE_MB) -> PackResult:
    dirs = [Path(d) for d in run_dirs]
    names = [d.resolve().name for d in dirs]
    for d in dirs:
        if not d.is_dir():
            raise SyncError(f"not a directory: {d}")
    if len(set(names)) != len(names):
        raise SyncError(f"two directories share the name {sorted({n for n in names if names.count(n) > 1})}; "
                        "the archive is keyed by directory name")
    out = Path(out)
    res = PackResult(out)
    sums, blobs = [], []
    for d, name in zip(dirs, names):
        inc, exc = select_files(d, include_transcripts=include_transcripts,
                                max_bytes=int(max_file_mb * 1024 * 1024))
        res.excluded += [(f"{name}/{rel}", why) for rel, why in exc]
        for rel in inc:
            data = (d / rel).read_bytes()
            member = f"{name}/{rel}"
            blobs.append((member, data))
            sums.append(f"{sha256_bytes(data)}  {member}")
            res.included.append(member)
    if not blobs:
        raise SyncError("nothing to pack: no whitelisted file found")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh, gzip.GzipFile(filename="", fileobj=fh, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        _add(tar, SUMS_NAME, ("\n".join(sums) + "\n").encode("utf-8"))
        for member, data in blobs:
            _add(tar, member, data)
    return res


# ---------------------------------------------------------------------------------- unpack --
def _safe_name(name: str) -> str:
    p = PurePosixPath(name)
    bad = (not name or name.startswith("/") or "\\" in name or ":" in name
           or any(part in ("..", "") for part in name.split("/") if part != ".") or p.is_absolute())
    if bad:
        raise SyncError(f"unsafe path in archive: {name!r}")
    return name


def _parse_time(s: object) -> datetime | None:
    if not isinstance(s, str):
        return None
    try:
        t = datetime.fromisoformat(s)
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def read_archive(archive: str | Path) -> dict[str, bytes]:
    """All members as {name: bytes}, after path validation and checksum verification."""
    files: dict[str, bytes] = {}
    try:
        with tarfile.open(archive, "r:*") as tar:
            for m in tar.getmembers():
                _safe_name(m.name)
                if not m.isreg():
                    raise SyncError(f"archive member {m.name!r} is not a regular file (link / device / dir)")
                if m.name in files:
                    raise SyncError(f"duplicate member {m.name!r}")
                files[m.name] = tar.extractfile(m).read()          # type: ignore[union-attr]
    except (tarfile.TarError, OSError, EOFError) as e:
        raise SyncError(f"cannot read archive {archive}: {e}") from e
    if SUMS_NAME not in files:
        raise SyncError(f"{SUMS_NAME} missing: refusing an archive without checksums")
    listed: dict[str, str] = {}
    for line in files[SUMS_NAME].decode("utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        listed[_safe_name(name)] = digest
    extra = sorted(set(files) - set(listed) - {SUMS_NAME})
    if extra:
        raise SyncError(f"members not covered by {SUMS_NAME}: {extra}")
    for name, digest in sorted(listed.items()):
        if name not in files:
            raise SyncError(f"{SUMS_NAME} lists {name!r} but the archive does not contain it")
        if sha256_bytes(files[name]) != digest:
            raise SyncError(f"checksum mismatch (file was modified): {name}")
    return {n: b for n, b in files.items() if n != SUMS_NAME}


def unpack(archive: str | Path, runs_dir: str | Path) -> list[str]:
    files = read_archive(archive)
    runs = Path(runs_dir).resolve()
    # refuse to overwrite a newer local manifest, before writing anything
    for name, data in sorted(files.items()):
        parts = name.split("/")
        if len(parts) == 2 and parts[1] == "manifest.json":
            local = runs / name
            if not local.is_file():
                continue
            try:
                mine = _parse_time(json.loads(local.read_text(encoding="utf-8")).get("written_at"))
                theirs = _parse_time(json.loads(data.decode("utf-8")).get("written_at"))
            except (OSError, ValueError):
                continue
            if mine and theirs and mine > theirs:
                raise SyncError(f"local {name} is newer (written_at {mine.isoformat()} > archive "
                                f"{theirs.isoformat()}); not overwriting. Move it away to import anyway")
    written = []
    for name, data in sorted(files.items()):
        dest = (runs / name).resolve()
        if runs not in dest.parents:
            raise SyncError(f"unsafe destination for {name!r}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        written.append(name)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.sync", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pk = sub.add_parser("pack", help="pack whitelisted small files of run dirs into a tar.gz")
    pk.add_argument("run_dirs", nargs="+")
    pk.add_argument("--out", required=True)
    pk.add_argument("--include-transcripts", action="store_true")
    pk.add_argument("--max-file-mb", type=float, default=DEFAULT_MAX_FILE_MB)
    up = sub.add_parser("unpack", help="verify and extract an archive into the runs directory")
    up.add_argument("archive")
    up.add_argument("--runs-dir", default="runs")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "pack":
            r = pack(a.run_dirs, a.out, include_transcripts=a.include_transcripts, max_file_mb=a.max_file_mb)
            print(f"packed {len(r.included)} files -> {r.archive} ({Path(r.archive).stat().st_size / 1024:.0f} KB)")
            for path, why in r.excluded:
                print(f"EXCLUDED {path}: {why}")
        else:
            written = unpack(a.archive, a.runs_dir)
            print(f"verified and extracted {len(written)} files into {a.runs_dir}")
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
