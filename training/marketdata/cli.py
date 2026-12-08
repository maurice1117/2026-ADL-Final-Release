"""CLI:  python -m marketdata.cli {validate|audit} --data PATH [--out DIR] [--tokenizer NAME]

Run from the `training/` directory (or with it on PYTHONPATH). CPU only."""
from __future__ import annotations

import argparse
import json
import sys

from . import audit as _audit
from .loading import load_records, read_download_manifest
from .report import write_report
from .validation import validate_records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="marketdata")
    ap.add_argument("command", choices=["validate", "audit"])
    ap.add_argument("--data", required=True, help="data file or directory (e.g. <cache>/data)")
    ap.add_argument("--out", default="audit_out", help="report output directory")
    ap.add_argument("--tokenizer", default=None,
                    help="HF tokenizer name/path for exact token lengths (e.g. Qwen/Qwen3.5-4B)")
    ap.add_argument("--tokenizer-revision", default=None, help="pin the tokenizer repo revision")
    ap.add_argument("--max-records", type=int, default=None, help="only read the first N records")
    a = ap.parse_args(argv)

    records = load_records(a.data, max_records=a.max_records)
    manifest = read_download_manifest(a.data)
    validation = validate_records(records)
    if a.command == "validate":
        print(json.dumps(validation.to_dict(), indent=2, ensure_ascii=False))
        return 0 if not validation.invalid else 1

    counter = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        counter = _audit.make_hf_token_counter(AutoTokenizer.from_pretrained(a.tokenizer, revision=a.tokenizer_revision))
    report = _audit.audit_records(records, token_counter=counter, manifest=manifest,
                                  validation=validation)
    jp, mp = write_report(report, a.out)
    print(f"wrote {jp} and {mp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
