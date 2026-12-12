"""L1 data: R081's ready-made samples (EXPERIMENT_PLAN_LORA_L1 §6).

Each line of `train.jsonl.gz` / `val.jsonl.gz` is already a deployment prompt + pure tool-call target,
so no `build_sample` step is needed.  Files are verified against the manifest sha256 before use.
CPU-only; no torch.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

VAL_SUBSET_N = 60
SPLITS = ("train", "val")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(path: Path) -> list[dict]:
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            out.append({"id": d["id"], "tools": d["tools"], "messages": d["messages"],
                        "target": d["target"], "n_tokens": int(d["meta"]["tokens"]["total"])})
    return out


def load_l1_samples(samples_dir, manifest_path=None):
    """-> (train, val, files); files = {split: {"path", "sha256"}} (sha256 without prefix)."""
    d = Path(samples_dir)
    mp = Path(manifest_path) if manifest_path else d / "manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"{mp} not found")
    outputs = json.loads(mp.read_text(encoding="utf-8")).get("outputs", {})
    files, data = {}, {}
    for split in SPLITS:
        p = d / f"{split}.jsonl.gz"
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found")
        want = (outputs.get(split) or {}).get("sha256")
        if not want:
            raise ValueError(f"{mp}: no outputs.{split}.sha256")
        got = _sha256(p)
        if want != f"sha256:{got}":
            raise ValueError(f"{p}: sha256 {got} does not match manifest {want}; refusing to use it")
        files[split] = {"path": str(p), "sha256": got}
        data[split] = _read(p)
    return data["train"], data["val"], files


def val_subset(val: list[dict], n: int = VAL_SUBSET_N):
    """First n of val ordered by sha256('l1-val:{id}') -> (subset, hash of the id list)."""
    key = lambda s: hashlib.sha256(f"l1-val:{s['id']}".encode()).hexdigest()
    sub = sorted(val, key=key)[:n]
    h = hashlib.sha256(json.dumps([s["id"] for s in sub], ensure_ascii=False).encode()).hexdigest()
    return sub, "sha256:" + h


def eval_points(total_steps: int) -> list[int]:
    """Step 0, the midpoint, the last step (deduplicated, increasing)."""
    return sorted({0, total_steps // 2, total_steps})
