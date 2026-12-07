"""Content hashes that are identical across machines and runs.

Text-like files are hashed after CRLF -> LF normalisation (git on Windows may check
files out with CRLF); everything else (safetensors, ...) is hashed byte-for-byte.
Directory hashes cover relative POSIX paths + file hashes, independent of
traversal order, mtime and absolute location.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

PREFIX = "sha256:"
TEXT_SUFFIXES = {".md", ".txt", ".yaml", ".yml", ".json", ".jsonl", ".toml", ".py", ".sh"}
IGNORED_NAMES = {"__pycache__", ".DS_Store", "Thumbs.db"}
_CHUNK = 1 << 20


def hash_bytes(data: bytes) -> str:
    return PREFIX + hashlib.sha256(data).hexdigest()


def hash_file(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    if p.suffix.lower() in TEXT_SUFFIXES:
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    else:
        with p.open("rb") as f:
            while chunk := f.read(_CHUNK):
                h.update(chunk)
    return PREFIX + h.hexdigest()


def hash_dir(path: str | Path) -> str:
    root = Path(path)
    entries = []
    for f in sorted(root.rglob("*")):
        if not f.is_file() or any(part in IGNORED_NAMES for part in f.relative_to(root).parts):
            continue
        entries.append([f.relative_to(root).as_posix(), hash_file(f)])
    return hash_obj(entries)


def hash_path(path: str | Path) -> str:
    """Hash a file or a directory."""
    p = Path(path)
    if p.is_dir():
        return hash_dir(p)
    return hash_file(p)


def hash_obj(obj: Any) -> str:
    """Hash a JSON-serialisable object via canonical JSON (sorted keys, no spaces)."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hash_bytes(blob.encode("utf-8"))
