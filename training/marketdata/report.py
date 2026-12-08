"""Write the audit report as JSON + markdown."""
from __future__ import annotations

import json
from pathlib import Path


def _fmt(x):
    if isinstance(x, float):
        return f"{x:.3f}".rstrip("0").rstrip(".")
    return str(x)


def render_markdown(r: dict) -> str:
    L = ["# Dataset audit report", ""]
    man = r.get("dataset_manifest") or {}
    L += [f"- dataset revision: `{man.get('dataset_revision', 'unknown')}`",
          f"- records: {r['records_total']} (audited {r['records_audited']})", ""]
    v = r.get("validation")
    if v:
        L += ["## Validation", f"- valid {v['valid']} / {v['total']}, invalid {v['invalid_count']}",
              f"- valid per role: {v['valid_role_counts']} (expected ≈ {v['expected_role_counts']})"]
        if v["reason_counts"]:
            L.append(f"- invalid reasons: {v['reason_counts']}")
        if v["warnings"]:
            L.append(f"- warnings: {v['warnings']}")
        L.append("")
    t = r["tokens"]
    L += [f"## Token length (chat template; counter = `{t['counter']}`)",
          "| role | n | min | P50 | P95 | max | over thresholds |", "|---|---|---|---|---|---|---|"]
    for role, d in t["per_role"].items():
        if d["n"]:
            L.append(f"| {role} | {d['n']} | {_fmt(d['min'])} | {_fmt(d['p50'])} | {_fmt(d['p95'])} | "
                     f"{_fmt(d['max'])} | {d['over']} |")
    L.append("")
    f = r["tool_call_format"]
    L += [f"## Tool-call format vs `qwen3_coder`: **{f['_verdict']}** "
          f"(conversion needed: {f['_conversion_needed']})"]
    for role in ("seller", "buyer"):
        d = f[role]
        L.append(f"- {role}: match {d['match']}/{d['assistant_messages']} "
                 f"(rate {_fmt(d['match_rate'])}); forms {d['forms']}; problems {d['problems']}")
    L.append("")
    L.append("## System prompt (persona / old rules)")
    for role, d in r["system_prompt"].items():
        p = d["persona_section"]
        L += [f"- {role}: history window {d['history_window_turns']} "
              f"(old-window records: {d['records_with_old_history_window']}); "
              f"persona marker {p['with_marker']}/{p['with_marker'] + p['without_marker']}, "
              f"{p['distinct']} distinct personas; extra hits {d['extra_pattern_hits']}"]
        if d["first_observation_cash"]:
            L.append(f"  - buyer first-observation cash: {d['first_observation_cash']}")
        for h, info in p["top"][:3]:
            L.append(f"  - persona `{h}` ×{info['count']} ({info['chars']} chars): {info['preview']!r}")
    L += ["", "## Thinking / content / train flags"]
    for role, d in r["thinking"].items():
        L.append(f"- {role}: {d}")
    L += ["", "## Outcomes"]
    for role, d in r["outcomes"].items():
        L.append(f"- {role}: n={d['n']}, deal_rate={_fmt(d['deal_rate'])}, end={d['end']}, "
                 f"price={d['price']}, profit={d['profit']}")
    e = r["episodes"]
    L += ["", "## Episode grouping",
          f"- groups {e['groups']} (singletons {e['singleton_groups']}, unparsed ids {e['unparsed']}, "
          f"spanning both roles {e['groups_spanning_both_roles']}); size {e['group_size']}",
          f"- grouping feasible: **{e['grouping_feasible']}** — {e['note']}", ""]
    for w in r.get("warnings", []):
        L.append(f"> WARNING: {w}")
    return "\n".join(L) + "\n"


def write_report(report: dict, out_dir, stem: str = "data_audit") -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jp, mp = out / f"{stem}.json", out / f"{stem}.md"
    jp.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    mp.write_text(render_markdown(report), encoding="utf-8")
    return jp, mp
