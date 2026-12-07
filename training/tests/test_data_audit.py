import json
import subprocess
import sys
from pathlib import Path

import pytest

from marketdata import (audit_records, check_tool_calls, load_records, parse_qwen3_coder,
                        render_tool_call, validate_records, write_report)
from marketdata import cli
from marketdata.audit import approx_token_counter

FIX = Path(__file__).parent / "fixtures" / "sample.jsonl"


@pytest.fixture(scope="module")
def records():
    return load_records(FIX)


def by_id(records, rid):
    return next(r for r in records if isinstance(r, dict) and r.get("id") == rid)


def test_validator_lists_reasons_without_crashing(records):
    rep = validate_records(records)
    assert rep.total == len(records) == 13
    bad = {i["id"] if i["id"] else i["index"]: set(i["reasons"]) for i in rep.invalid}
    assert {"missing_field:outcome", "messages_empty_or_not_list"} <= bad["bad-1"]
    assert {"duplicate_id", "bad_role", "tools_empty_or_not_list"} <= bad["aaaa-0001"]
    assert "outcome_missing:qty" in bad["gggg-0001"] or "outcome_bad_type:price" in bad["gggg-0001"]
    assert "role_mismatch_system_prompt" in bad["gggg-0002"]
    assert "record_not_object" in set().union(*bad.values())
    assert rep.valid == rep.total - len(rep.invalid)
    assert rep.valid_role_counts["seller"] >= 3 and rep.valid_role_counts["buyer"] >= 2


def test_qwen3_coder_roundtrip():
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"properties": {
        "a": {"type": "string"}, "n": {"type": "integer"}}}}}]
    text = render_tool_call("f", {"a": "x\ny", "n": 3})
    assert parse_qwen3_coder(text, tools) == [{"name": "f", "arguments": {"a": "x\ny", "n": 3}}]


def test_format_check_distinguishes_match_and_mismatch(records):
    ok = check_tool_calls(by_id(records, "aaaa-0001"))
    assert ok and all(c.ok and c.form == "structured" for c in ok)
    xml = check_tool_calls(by_id(records, "ffff-0001"))
    assert xml[0].ok and xml[0].form == "qwen3_coder_xml"
    herm = check_tool_calls(by_id(records, "eeee-0001"))
    assert not herm[0].ok and herm[0].form == "hermes_json"
    bad = check_tool_calls(by_id(records, "eeee-0002"))
    assert [c.ok for c in bad] == [False, False]
    assert "arguments_not_json" in bad[0].problems and "type_mismatch:qty" in bad[1].problems


def test_audit_report_contents(records, tmp_path):
    valid = [r for r in records if isinstance(r, dict)]
    rep = audit_records(records, token_counter=approx_token_counter,
                        validation=validate_records(records), token_thresholds=(1000,))
    assert set(rep["tokens"]["per_role"]) == {"seller", "buyer"}
    assert rep["tokens"]["per_role"]["buyer"]["max"] > 10000  # the over-long fixture
    assert rep["tokens"]["per_role"]["buyer"]["over"]["1000"] >= 1
    assert rep["warnings"]
    f = rep["tool_call_format"]
    assert f["_verdict"] == "mismatch" and f["_conversion_needed"]
    assert f["seller"]["forms"]["hermes_json"] == 1
    sp = rep["system_prompt"]["seller"]
    assert sp["history_window_turns"] == {"12": 1, "6": sp["history_window_turns"]["6"]}
    assert sp["records_with_old_history_window"] == 1
    assert sp["persona_section"]["distinct"] == 2
    assert rep["thinking"]["seller"]["with_reasoning_content"] == 1
    assert rep["thinking"]["seller"]["with_think_tags_in_content"] == 1
    assert rep["thinking"]["buyer"]["train_false"] == 1
    assert rep["outcomes"]["seller"]["deal_rate"] < 1
    ep = rep["episodes"]
    assert ep["groups"] >= 6 and ep["grouping_feasible"]
    assert ep["groups_spanning_both_roles"] >= 1  # aaaa has seller + buyer
    jp, mp = write_report(rep, tmp_path)
    assert json.loads(jp.read_text(encoding="utf-8"))["episodes"]["groups"] == ep["groups"]
    md = mp.read_text(encoding="utf-8")
    for h in ("## Validation", "## Token length", "qwen3_coder", "## Episode grouping", "## Outcomes"):
        assert h in md


def test_all_matching_dataset_gives_match_verdict(records):
    good = [by_id(records, "aaaa-0001"), by_id(records, "aaaa-0002")]
    rep = audit_records(good)
    assert rep["tool_call_format"]["_verdict"] == "match"
    assert not rep["tool_call_format"]["_conversion_needed"]


def test_load_role_filter_and_manifest(tmp_path):
    d = tmp_path / "cache"
    (d / "data").mkdir(parents=True)
    (d / "data" / "x.jsonl").write_text(FIX.read_text(encoding="utf-8"), encoding="utf-8")
    (d / "download_manifest.json").write_text(json.dumps({"dataset_revision": "abc"}))
    from marketdata import read_download_manifest
    assert read_download_manifest(d / "data")["dataset_revision"] == "abc"
    assert all(r["role"] == "buyer" for r in load_records(d / "data", role="buyer"))


def test_cli_audit_end_to_end(tmp_path):
    assert cli.main(["audit", "--data", str(FIX), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "data_audit.json").is_file() and (tmp_path / "data_audit.md").is_file()
    assert cli.main(["validate", "--data", str(FIX)]) == 1  # fixture contains invalid records


def test_training_does_not_import_research_package():
    src = "\n".join(p.read_text(encoding="utf-8") for p in
                    (Path(__file__).parents[1] / "marketdata").glob("*.py"))
    assert "import adlmarket" not in src and "from adlmarket" not in src
