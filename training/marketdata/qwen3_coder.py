"""Reference model of the inference-time tool-call format (vLLM `qwen3_coder` parser).

Qwen3.5's chat template renders an assistant tool call as

    <tool_call>
    <function=NAME>
    <parameter=KEY>
    VALUE
    </parameter>
    </function>
    </tool_call>

(string values verbatim, everything else JSON-encoded). The official dataset stores calls in
OpenAI form (`tool_calls[].function.arguments` = JSON *string*); this module checks whether
every such call is losslessly expressible in the XML form above, and whether any call is
instead embedded in `content` in a different (e.g. Hermes JSON) format.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def render_tool_call(name: str, arguments: dict) -> str:
    parts = [f"<tool_call>\n<function={name}>"]
    for k, v in arguments.items():
        s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        parts.append(f"<parameter={k}>\n{s}\n</parameter>")
    parts.append("</function>\n</tool_call>")
    return "\n".join(parts)


def _schema_types(tools, fname):
    for t in tools or []:
        fn = (t or {}).get("function", {}) if isinstance(t, dict) else {}
        if fn.get("name") == fname:
            props = (fn.get("parameters") or {}).get("properties") or {}
            return {k: (v or {}).get("type") for k, v in props.items()} if isinstance(props, dict) else {}
    return {}


def _convert(raw: str, typ):
    if typ == "string":
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def parse_qwen3_coder(text: str, tools=None) -> list[dict]:
    """Parse `<tool_call>` XML blocks -> [{"name", "arguments"}]; values typed from `tools`."""
    calls = []
    for block in _CALL_RE.findall(text or ""):
        m = _FUNC_RE.search(block)
        if not m:
            continue
        name, body = m.group(1), m.group(2)
        types = _schema_types(tools, name)
        args = {k: _convert(v, types.get(k)) for k, v in _PARAM_RE.findall(body)}
        calls.append({"name": name, "arguments": args})
    return calls


def classify_content(text) -> str:
    """How a tool call embedded in assistant `content` is written."""
    if not isinstance(text, str) or "<tool_call>" not in text and "<function=" not in text:
        return "none"
    if re.search(r"<tool_call>\s*<function=[^>]+>", text) and parse_qwen3_coder(text):
        return "qwen3_coder_xml"
    if re.search(r"<tool_call>\s*[\[{]", text):
        return "hermes_json"
    return "other_embedded"


_JSON_TYPES = {
    "string": str, "boolean": bool, "object": dict, "array": list,
    "integer": int, "number": (int, float),
}


def _type_ok(value, typ) -> bool:
    if typ not in _JSON_TYPES:
        return True
    if typ in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, _JSON_TYPES[typ])


@dataclass
class ToolCallCheck:
    message_index: int
    function: str | None
    form: str                      # structured | qwen3_coder_xml | hermes_json | other_embedded | none
    ok: bool                       # convertible to / already in qwen3_coder format, losslessly
    problems: list[str] = field(default_factory=list)


def _check_args(name, args, tools_by_name, problems):
    schema = tools_by_name.get(name)
    if schema is None:
        problems.append("unknown_function")
        return
    params = schema.get("parameters") or {}
    props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
    for req in params.get("required") or []:
        if req not in args:
            problems.append(f"missing_required:{req}")
    for k, v in args.items():
        if k not in props:
            if params.get("additionalProperties") is False:
                problems.append(f"unknown_param:{k}")
            continue
        if not _type_ok(v, (props[k] or {}).get("type")):
            problems.append(f"type_mismatch:{k}")


def check_tool_calls(record: dict) -> list[ToolCallCheck]:
    """Per assistant message: is its tool call in (or losslessly convertible to) qwen3_coder form?"""
    tools = record.get("tools") or []
    by_name = {}
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            by_name[fn["name"]] = fn
    out: list[ToolCallCheck] = []
    for i, m in enumerate(record.get("messages") or []):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls")
        content_form = classify_content(m.get("content"))
        if isinstance(tcs, list) and tcs:
            problems: list[str] = []
            if len(tcs) > 1:
                problems.append("multiple_tool_calls")
            if content_form != "none":
                problems.append(f"content_also_has_{content_form}")
            first_name = None
            for tc in tcs:
                fn = (tc or {}).get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict):
                    problems.append("malformed_tool_call")
                    continue
                name, raw = fn.get("name"), fn.get("arguments")
                first_name = first_name or name
                args = raw
                if isinstance(raw, str):
                    try:
                        args = json.loads(raw)
                    except ValueError:
                        problems.append("arguments_not_json")
                        continue
                if not isinstance(args, dict):
                    problems.append("arguments_not_object")
                    continue
                _check_args(name, args, by_name, problems)
                rt = parse_qwen3_coder(render_tool_call(name, args), tools)
                if rt != [{"name": name, "arguments": args}]:
                    problems.append("roundtrip_mismatch")
            out.append(ToolCallCheck(i, first_name, "structured", not problems, problems))
        elif content_form == "qwen3_coder_xml":
            calls = parse_qwen3_coder(m.get("content"), tools)
            problems = []
            for c in calls:
                _check_args(c["name"], c["arguments"], by_name, problems)
            out.append(ToolCallCheck(i, calls[0]["name"] if calls else None, content_form,
                                     not problems, problems))
        elif content_form != "none":
            out.append(ToolCallCheck(i, None, content_form, False, [f"content_{content_form}"]))
        else:
            out.append(ToolCallCheck(i, None, "none", False, ["no_tool_call"]))
    return out
