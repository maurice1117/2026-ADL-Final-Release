"""Dataset audit (M0 gate): token lengths, qwen3_coder conformance, persona / old rules /
thinking detection, outcome distribution, episode grouping feasibility."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict

from .qwen3_coder import check_tool_calls
from .validation import ROLES

PERSONA_RE = re.compile(r"<<<PERSONA_SECTION>>>\n?(.*?)\n?<<<END_PERSONA_SECTION>>>", re.S)
HISTORY_RE = re.compile(r"Only the last (\d+) turns")
ID_RE = re.compile(r"^([0-9a-zA-Z]+)-([0-9a-zA-Z]+)$")
# Rules of the current engine (history window 6). Anything else is "old rule" evidence.
CURRENT_HISTORY_TURNS = 6
EXTRA_OLD_RULE_PATTERNS = {}  # name -> regex, can be extended by callers


# ---- token counting -------------------------------------------------------------------

def approx_token_counter(record) -> int:
    """Rough fallback (chars/3.5); only for tests / quick looks. Flagged in the report."""
    n = len(json.dumps(record.get("tools") or [], ensure_ascii=False))
    for m in record.get("messages") or []:
        n += len(m.get("content") or "")
        for tc in m.get("tool_calls") or []:
            n += len(json.dumps(tc, ensure_ascii=False))
    return int(n / 3.5)


approx_token_counter.name = "approx_chars_div_3.5"


def _template_messages(messages):
    """Chat templates expect `arguments` as a mapping and non-null content."""
    out = []
    for m in messages:
        m = {k: v for k, v in m.items() if k != "train"}
        if m.get("content") is None:
            m["content"] = ""
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                a = tc["function"].get("arguments")
                if isinstance(a, str):
                    try:
                        tc["function"]["arguments"] = json.loads(a)
                    except ValueError:
                        tc["function"]["arguments"] = {}
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m)
    return out


def make_hf_token_counter(tokenizer):
    """Token count of a record after applying the tokenizer's chat template (with tools)."""
    def count(record) -> int:
        text = tokenizer.apply_chat_template(
            _template_messages(record["messages"]), tools=record.get("tools"),
            tokenize=False, add_generation_prompt=False)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])
    count.name = "hf_chat_template"
    return count


# ---- stats helpers ---------------------------------------------------------------------

def percentile(sorted_vals, q):
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def dist(vals):
    v = sorted(x for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool))
    if not v:
        return {"n": 0}
    return {"n": len(v), "min": v[0], "p50": percentile(v, 50), "p95": percentile(v, 95),
            "max": v[-1], "mean": sum(v) / len(v)}


def _first_obs(rec):
    for m in rec["messages"]:
        if m.get("role") == "user":
            try:
                return json.loads(m["content"])
            except (ValueError, TypeError):
                return None
    return None


# ---- sections -------------------------------------------------------------------------

def _token_section(by_role, counter, thresholds):
    out = {"counter": getattr(counter, "name", "custom"), "per_role": {}}
    for role, recs in by_role.items():
        lens = [counter(r) for r in recs]
        d = dist(lens)
        d["over"] = {str(t): sum(1 for x in lens if x > t) for t in thresholds}
        out["per_role"][role] = d
    return out


def _format_section(by_role):
    out = {}
    for role, recs in by_role.items():
        forms, problems = Counter(), Counter()
        n_calls = n_ok = rec_all_ok = 0
        fn_names = Counter()
        for r in recs:
            checks = check_tool_calls(r)
            ok_all = bool(checks)
            for c in checks:
                n_calls += 1
                forms[c.form] += 1
                fn_names[c.function or "<none>"] += 1
                if c.ok:
                    n_ok += 1
                else:
                    ok_all = False
                    problems.update(c.problems)
            rec_all_ok += ok_all
        out[role] = {
            "assistant_messages": n_calls, "match": n_ok, "mismatch": n_calls - n_ok,
            "match_rate": (n_ok / n_calls) if n_calls else None,
            "records_fully_matching": rec_all_ok, "records": len(recs),
            "forms": dict(forms), "problems": dict(problems.most_common()),
            "functions": dict(fn_names.most_common()),
        }
    tot = sum(v["assistant_messages"] for v in out.values())
    mism = sum(v["mismatch"] for v in out.values())
    out["_verdict"] = ("match" if tot and not mism else "mismatch" if mism else "no_data")
    out["_conversion_needed"] = bool(mism)
    return out


def _prompt_section(by_role, extra_patterns):
    out = {}
    patterns = {k: re.compile(v) for k, v in {**EXTRA_OLD_RULE_PATTERNS, **(extra_patterns or {})}.items()}
    for role, recs in by_role.items():
        hist, personas, extra = Counter(), {}, Counter()
        n_marker = n_no_marker = 0
        cash = []
        for r in recs:
            sys_txt = r["messages"][0].get("content") or ""
            mh = HISTORY_RE.search(sys_txt)
            hist[int(mh.group(1)) if mh else None] += 1
            mp = PERSONA_RE.search(sys_txt)
            if mp:
                n_marker += 1
                text = mp.group(1).strip()
                h = hashlib.sha1(text.encode()).hexdigest()[:10]
                p = personas.setdefault(h, {"count": 0, "chars": len(text), "preview": text[:160]})
                p["count"] += 1
            else:
                n_no_marker += 1
            for name, rx in patterns.items():
                if rx.search(sys_txt):
                    extra[name] += 1
            if role == "buyer":
                obs = _first_obs(r)
                try:
                    cash.append(float(obs["you"]["cash"]))
                except (TypeError, KeyError, ValueError):
                    pass
        old = sum(c for k, c in hist.items() if k != CURRENT_HISTORY_TURNS)
        out[role] = {
            "history_window_turns": {str(k): v for k, v in sorted(hist.items(), key=lambda kv: str(kv[0]))},
            "records_with_old_history_window": old,
            "persona_section": {"with_marker": n_marker, "without_marker": n_no_marker,
                                "distinct": len(personas),
                                "top": sorted(personas.items(), key=lambda kv: -kv[1]["count"])[:5]},
            "extra_pattern_hits": dict(extra),
            "first_observation_cash": dist(cash) if role == "buyer" else None,
        }
    return out


def _thinking_section(by_role):
    out = {}
    for role, recs in by_role.items():
        c = Counter()
        for r in recs:
            rec_think = False
            for m in r["messages"]:
                if m.get("role") != "assistant":
                    continue
                c["assistant_messages"] += 1
                content = m.get("content")
                if m.get("reasoning_content"):
                    c["with_reasoning_content"] += 1; rec_think = True
                if isinstance(content, str) and ("<think>" in content or "</think>" in content):
                    c["with_think_tags_in_content"] += 1; rec_think = True
                if isinstance(content, str) and content.strip():
                    c["with_nonempty_content"] += 1
                if m.get("train") is False:
                    c["train_false"] += 1
                elif m.get("train") is True:
                    c["train_true"] += 1
                else:
                    c["train_unset"] += 1
            c["records_with_thinking"] += rec_think
        out[role] = dict(c)
    return out


def _outcome_section(by_role):
    out = {}
    for role, recs in by_role.items():
        ends, deals, prices, profits, qtys, turns = Counter(), 0, [], [], [], []
        for r in recs:
            oc = r.get("outcome") or {}
            ends[oc.get("end")] += 1
            deals += bool(oc.get("qty"))
            prices.append(oc.get("price")); profits.append(oc.get("profit")); qtys.append(oc.get("qty"))
            turns.append(oc.get("seller_turns_used" if role == "seller" else "buyer_turns_used"))
        out[role] = {"n": len(recs), "end": {str(k): v for k, v in ends.items()},
                     "deal_rate": deals / len(recs) if recs else None,
                     "price": dist(prices), "profit": dist(profits), "qty": dist(qtys),
                     "turns_used": dist(turns)}
    return out


def _episode_section(records):
    groups = defaultdict(list)
    unparsed = 0
    for r in records:
        m = ID_RE.match(r.get("id") or "")
        if m:
            groups[m.group(1)].append(r)
        else:
            unparsed += 1
    sizes = [len(v) for v in groups.values()]
    mixed = sum(1 for v in groups.values() if len({x["role"] for x in v}) > 1)
    n = len(records)
    return {
        "id_pattern": "<episode_prefix>-<agent_suffix>",
        "parsed": n - unparsed, "unparsed": unparsed, "groups": len(groups),
        "group_size": dist(sizes), "singleton_groups": sum(1 for s in sizes if s == 1),
        "groups_spanning_both_roles": mixed,
        "largest_group_share": (max(sizes) / n) if sizes and n else None,
        "grouping_feasible": bool(groups) and unparsed == 0 and 1 < len(groups) < n,
        "note": "Prefix grouping is a hypothesis: confirm that records sharing a prefix come from "
                "the same market/episode before relying on it for the train/val split.",
    }


def audit_records(records, token_counter=None, manifest=None, token_thresholds=(8192, 16384, 32768),
                  extra_old_rule_patterns=None, validation=None) -> dict:
    """Run the full audit on records (only structurally usable ones are audited; unusable
    records are expected to be reported by validate_records)."""
    usable = [r for r in records if isinstance(r, dict) and r.get("role") in ROLES
              and isinstance(r.get("messages"), list) and r["messages"]
              and all(isinstance(m, dict) for m in r["messages"])]
    by_role = {role: [r for r in usable if r["role"] == role] for role in ROLES}
    counter = token_counter or approx_token_counter
    rep = {
        "dataset_manifest": manifest,
        "records_total": len(records), "records_audited": len(usable),
        "tokens": _token_section(by_role, counter, token_thresholds),
        "tool_call_format": _format_section(by_role),
        "system_prompt": _prompt_section(by_role, extra_old_rule_patterns),
        "thinking": _thinking_section(by_role),
        "outcomes": _outcome_section(by_role),
        "episodes": _episode_section(usable),
    }
    if validation is not None:
        rep["validation"] = validation.to_dict() if hasattr(validation, "to_dict") else validation
    if getattr(counter, "name", "") == approx_token_counter.name:
        rep["warnings"] = ["token lengths are approximate (no tokenizer given); do not pick max_len from them"]
    return rep
