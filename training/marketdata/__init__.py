"""Official-dataset loading, schema validation and audit (stdlib-only; no research-package imports).

Public interface (consumed by the preprocessing step):
    load_records(path, role=None, max_records=None) -> list[dict]
    read_download_manifest(path) -> dict | None
    validate_records(records) -> ValidationReport
    audit_records(records, token_counter=None, ...) -> dict
    check_tool_calls(record) -> list[ToolCallCheck]   # qwen3_coder conformance of one record
    render_tool_call(name, arguments) / parse_qwen3_coder(text, tools=None)
    make_hf_token_counter(tokenizer) / approx_token_counter
    write_report(report_dict, out_dir, stem)
"""
from .loading import load_records, read_download_manifest, EXPECTED_ROLE_COUNTS, DATASET_ID
from .validation import validate_records, ValidationReport
from .qwen3_coder import (
    render_tool_call, parse_qwen3_coder, check_tool_calls, classify_content, ToolCallCheck,
)
from .audit import audit_records, make_hf_token_counter, approx_token_counter
from .report import write_report, render_markdown

__all__ = [
    "load_records", "read_download_manifest", "EXPECTED_ROLE_COUNTS", "DATASET_ID",
    "validate_records", "ValidationReport", "render_tool_call", "parse_qwen3_coder",
    "check_tool_calls", "classify_content", "ToolCallCheck", "audit_records",
    "make_hf_token_counter", "approx_token_counter", "write_report", "render_markdown",
]
