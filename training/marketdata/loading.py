"""Load official-format records from a parquet / jsonl file or a directory of them."""
from __future__ import annotations

import json
from pathlib import Path

DATASET_ID = "miulab/ADL26W-final-train"
EXPECTED_ROLE_COUNTS = {"seller": 1208, "buyer": 1091}  # approximate, from the dataset sampling
MANIFEST_NAME = "download_manifest.json"


def _maybe_json(value):
    """Arrow `json` columns may arrive as JSON strings; decode when they are."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _normalise(rec):
    if not isinstance(rec, dict):
        return rec
    rec = dict(rec)
    if isinstance(rec.get("messages"), list):
        rec["messages"] = [_maybe_json(m) for m in rec["messages"]]
    if isinstance(rec.get("tools"), list):
        tools = []
        for t in rec["tools"]:
            t = _maybe_json(t)
            if isinstance(t, dict) and isinstance(t.get("function"), dict):
                fn = dict(t["function"])
                params = fn.get("parameters")
                if isinstance(params, dict) and "properties" in params:
                    params = dict(params)
                    params["properties"] = _maybe_json(params["properties"])
                    fn["parameters"] = params
                t = {**t, "function": fn}
            tools.append(t)
        rec["tools"] = tools
    return rec


def _iter_file(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except ValueError:
                        yield {"__unparseable_line__": line[:200]}
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        yield from (data if isinstance(data, list) else [data])
    elif suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("reading parquet needs pyarrow (installed with `datasets`)") from e
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=64):
            yield from batch.to_pylist()
    else:
        raise ValueError(f"unsupported data file: {path}")


def find_data_files(path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    files = sorted(p for ext in ("*.parquet", "*.jsonl", "*.json") for p in path.rglob(ext)
                   if p.name != MANIFEST_NAME)
    if not files:
        raise FileNotFoundError(f"no .parquet/.jsonl/.json data files under {path}")
    return files


def load_records(path, role: str | None = None, max_records: int | None = None) -> list[dict]:
    """Read records (optionally only one role). Records are returned as plain dicts, with
    JSON-encoded message / tool fields decoded; nothing is dropped or converted here."""
    out: list[dict] = []
    for f in find_data_files(path):
        for rec in _iter_file(f):
            rec = _normalise(rec)
            if role is not None and not (isinstance(rec, dict) and rec.get("role") == role):
                continue
            out.append(rec)
            if max_records is not None and len(out) >= max_records:
                return out
    return out


def read_download_manifest(path) -> dict | None:
    """Return the manifest written by download.sh (dataset revision etc.) if present next to
    the data (looks in the path itself and up to two parents)."""
    p = Path(path)
    for d in [p if p.is_dir() else p.parent, *(p if p.is_dir() else p.parent).parents[:2]]:
        m = d / MANIFEST_NAME
        if m.is_file():
            return json.loads(m.read_text(encoding="utf-8"))
    return None
