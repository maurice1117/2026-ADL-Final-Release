"""Schema validation of official-format records. Never raises on bad data: every problem is
reported with a reason code and the record id."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .loading import EXPECTED_ROLE_COUNTS

ROLES = ("seller", "buyer")
OUTCOME_FIELDS = {
    "end": (str, type(None)),
    "price": (int, float, type(None)),
    "qty": (int, type(None)),
    "profit": (int, float, type(None)),
    "seller_turns_used": (int, type(None)),
    "buyer_turns_used": (int, type(None)),
}
MSG_ROLES = {"system", "user", "assistant", "tool"}


@dataclass
class ValidationReport:
    total: int = 0
    valid: int = 0
    role_counts: dict = field(default_factory=dict)          # valid + invalid, by declared role
    valid_role_counts: dict = field(default_factory=dict)
    expected_role_counts: dict = field(default_factory=lambda: dict(EXPECTED_ROLE_COUNTS))
    reason_counts: dict = field(default_factory=dict)
    invalid: list = field(default_factory=list)              # [{index, id, reasons}]
    warnings: dict = field(default_factory=dict)             # code -> count (record still valid)

    def to_dict(self) -> dict:
        return {
            "total": self.total, "valid": self.valid, "invalid_count": len(self.invalid),
            "role_counts": self.role_counts, "valid_role_counts": self.valid_role_counts,
            "expected_role_counts": self.expected_role_counts,
            "reason_counts": self.reason_counts, "warnings": self.warnings,
            "invalid": self.invalid,
        }


def _record_problems(rec, seen_ids):
    errs, warns = [], []
    if not isinstance(rec, dict):
        return ["record_not_object"], warns
    for f in ("id", "role", "tools", "messages", "outcome"):
        if f not in rec:
            errs.append(f"missing_field:{f}")
    rid = rec.get("id")
    if "id" in rec:
        if not isinstance(rid, str) or not rid:
            errs.append("bad_id")
        elif rid in seen_ids:
            errs.append("duplicate_id")
    role = rec.get("role")
    if "role" in rec and role not in ROLES:
        errs.append("bad_role")

    tools = rec.get("tools")
    if "tools" in rec:
        if not isinstance(tools, list) or not tools:
            errs.append("tools_empty_or_not_list")
        else:
            for t in tools:
                fn = t.get("function") if isinstance(t, dict) else None
                if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                    errs.append("tool_malformed")
                    break

    msgs = rec.get("messages")
    if "messages" in rec:
        if not isinstance(msgs, list) or not msgs:
            errs.append("messages_empty_or_not_list")
        else:
            issued, n_assistant, bad = set(), 0, False
            for i, m in enumerate(msgs):
                if not isinstance(m, dict):
                    errs.append("message_not_object"); bad = True; break
                r = m.get("role")
                if r not in MSG_ROLES:
                    errs.append("bad_message_role"); bad = True; break
                if r == "assistant":
                    n_assistant += 1
                    tcs = m.get("tool_calls")
                    if not m.get("content") and not tcs:
                        errs.append("assistant_empty")
                    for tc in tcs or []:
                        fn = tc.get("function") if isinstance(tc, dict) else None
                        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) \
                                or "arguments" not in fn:
                            errs.append("tool_call_malformed")
                        elif isinstance(tc, dict) and tc.get("id"):
                            issued.add(tc["id"])
                elif r == "tool":
                    if m.get("tool_call_id") not in issued:
                        errs.append("tool_message_orphan")
                elif r in ("system", "user") and not isinstance(m.get("content"), str):
                    errs.append("content_not_string")
            if not bad:
                if msgs[0].get("role") != "system":
                    errs.append("first_message_not_system")
                elif role in ROLES:
                    mm = re.search(r"ROLE:\s*(\w+)", msgs[0].get("content") or "")
                    if mm and mm.group(1) != role:
                        errs.append("role_mismatch_system_prompt")
                if n_assistant == 0:
                    errs.append("no_assistant_message")
                elif msgs[-1].get("role") not in ("assistant", "tool"):
                    warns.append("ends_with_user_message")

    oc = rec.get("outcome")
    if "outcome" in rec:
        if not isinstance(oc, dict):
            errs.append("outcome_not_object")
        else:
            for k, types in OUTCOME_FIELDS.items():
                if k not in oc:
                    errs.append(f"outcome_missing:{k}")
                elif isinstance(oc[k], bool) or not isinstance(oc[k], types):
                    errs.append(f"outcome_bad_type:{k}")
    return errs, warns


def validate_records(records, expected_role_counts=None) -> ValidationReport:
    rep = ValidationReport()
    if expected_role_counts is not None:
        rep.expected_role_counts = dict(expected_role_counts)
    seen, roles, vroles = set(), Counter(), Counter()
    reasons, warns = Counter(), Counter()
    for idx, rec in enumerate(records):
        rep.total += 1
        errs, w = _record_problems(rec, seen)
        rid = rec.get("id") if isinstance(rec, dict) else None
        role = rec.get("role") if isinstance(rec, dict) else None
        roles[role if role in ROLES else "<invalid>"] += 1
        if isinstance(rid, str):
            seen.add(rid)
        warns.update(w)
        if errs:
            errs = list(dict.fromkeys(errs))
            reasons.update(errs)
            rep.invalid.append({"index": idx, "id": rid, "reasons": errs})
        else:
            rep.valid += 1
            vroles[role] += 1
    rep.role_counts, rep.valid_role_counts = dict(roles), dict(vroles)
    rep.reason_counts, rep.warnings = dict(reasons), dict(warns)
    return rep
