"""Registry of frozen artifacts (persona, holdout item lists): path + hash, tamper-evident."""
from __future__ import annotations

import json
from pathlib import Path

from .errors import ArtifactMissing, FrozenArtifactMismatch, ResearchError
from .hashing import hash_path

SCHEMA = "adlresearch.frozen_registry/1"


class FrozenRegistry:
    """JSON file ``{"schema":..., "entries": {name: {kind, path, sha256, holdout}}}``.

    Paths are stored POSIX-relative to ``base_dir`` (default: the registry file's
    parent's parent, i.e. the repo root for ``experiments/frozen_registry.json``).
    """

    def __init__(self, file: str | Path, base_dir: str | Path | None = None):
        self.file = Path(file)
        self.base_dir = Path(base_dir) if base_dir else self.file.resolve().parent.parent
        self.entries: dict[str, dict] = {}
        if self.file.exists():
            data = json.loads(self.file.read_text(encoding="utf-8"))
            if data.get("schema") != SCHEMA:
                raise ResearchError(f"{self.file}: unknown registry schema {data.get('schema')!r}")
            self.entries = data["entries"]

    # -- mutation ---------------------------------------------------------------
    def register(self, name: str, path: str | Path, kind: str, holdout: bool = False) -> dict:
        abs_path = self._abs(path)
        if not abs_path.exists():
            raise ArtifactMissing(f"cannot freeze {name!r}: {path} does not exist")
        rel = self._rel(abs_path)
        digest = hash_path(abs_path)
        old = self.entries.get(name)
        if old and (old["sha256"] != digest or old["path"] != rel or old["holdout"] != holdout):
            raise FrozenArtifactMismatch(
                f"{name!r} is already frozen with different content/path/holdout flag; "
                "frozen entries are immutable (use a new name)"
            )
        entry = {"kind": kind, "path": rel, "sha256": digest, "holdout": holdout}
        self.entries[name] = entry
        self.save()
        return entry

    def save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(
            json.dumps({"schema": SCHEMA, "entries": self.entries}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    # -- lookup / verification ----------------------------------------------------
    def verify(self, name: str) -> str:
        """Raise FrozenArtifactMismatch if the frozen artifact changed; return its hash."""
        e = self.entries[name]
        p = self._abs(e["path"])
        if not p.exists():
            raise ArtifactMissing(f"frozen artifact {name!r} missing at {e['path']}")
        actual = hash_path(p)
        if actual != e["sha256"]:
            raise FrozenArtifactMismatch(
                f"frozen artifact {name!r} ({e['path']}) hash mismatch: "
                f"recorded {e['sha256']}, actual {actual}"
            )
        return actual

    def find(self, ref: str) -> tuple[str, dict] | None:
        """Resolve a registry name or a path to (name, entry); None if not registered."""
        if ref in self.entries:
            return ref, self.entries[ref]
        target = self._abs(ref).resolve()
        for name, e in self.entries.items():
            if self._abs(e["path"]).resolve() == target:
                return name, e
        return None

    def holdout_hashes(self) -> set[str]:
        return {e["sha256"] for e in self.entries.values() if e["holdout"]}

    def _abs(self, p: str | Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else self.base_dir / p

    def _rel(self, p: Path) -> str:
        try:
            return p.resolve().relative_to(self.base_dir.resolve()).as_posix()
        except ValueError:
            return p.resolve().as_posix()


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser(prog="python -m adlresearch.registry",
                                 description="Freeze an artifact (persona / item list) in the registry.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="record path + sha256; later edits make check_launch refuse")
    r.add_argument("name")
    r.add_argument("path")
    r.add_argument("--kind", default="persona", choices=["persona", "item_list"])
    r.add_argument("--registry", default="experiments/frozen_registry.json")
    r.add_argument("--base-dir", default=".")
    a = ap.parse_args(argv)
    try:
        e = FrozenRegistry(a.registry, base_dir=a.base_dir).register(a.name, a.path, kind=a.kind)
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"frozen {a.name}: {e['path']} {e['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
