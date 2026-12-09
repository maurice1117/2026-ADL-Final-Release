"""Trajectory Analyzer: a run directory -> per-turn table, per agent-market metrics,
rule-based failure labels (F1-F4, F6), F5/F7 sampling + manual-label merge, excerpts.

CPU only, no network, deterministic (sorted iteration, seeded sampling, no timestamps).
Reads (all optional except transcript/final/scores/agents of each market):
  <run>/manifest.json                          variant / replica / persona+LoRA hash per agent
  <run>/inference.jsonl                        per model call (real runs only; mock runs: absent)
  <run>/markets/<id>/{transcript,agents,events}.jsonl, final.json, scores.json

Conventions
  * Money in final.json is in cents, in transcript / observations in dollars; every metric
    here is in dollars.
  * ``None`` (JSON null, "missing" in CSV) = not measurable from the available files, or
    undefined (e.g. no sale -> no "turns before first sale"); it is never silently 0.
  * ``anchor_score`` is always missing here: anchor scoring belongs to the metrics module.

CLI:  python -m adlresearch.analyzer RUN_DIR --out ANALYSIS_DIR [--seed 0] [--annotations F.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ResearchError

SAMPLE_PER_GROUP = 10
EXCERPTS_PER_CLASS = 3
CLASSES = ("F1", "F2", "F3", "F4", "F5", "F6", "F7")
CLASS_NAMES = {
    "F1": "format / no-call", "F2": "wasted actions", "F3": "valuation error",
    "F4": "state-tracking error", "F5": "misled by messages (manual)",
    "F6": "quality / review handling", "F7": "other (manual)",
}
AUTO_CLASSES = ("F1", "F2", "F3", "F4", "F6")
MANUAL_CLASSES = ("F5", "F7")
MISSING = "missing"

# Rule thresholds (documented in the ticket comments; change here only).
F2_WASTE_RATE = 0.25            # (wait + non-format rejected actions) / turns
F2_SELLER_MIN_PRICED = 0.5      # seller priced fewer than half of its stocked products
FORMAT_ERRORS = {"bad_args", "unknown_tool", "not_permitted", "channel_disabled"}
STATE_ERRORS = {"exceeds_need", "already_reviewed", "offer_closed", "insufficient_cash"}
PURCHASE_TOOLS = {"buy_listed", "accept_offer"}
MESSAGE_TOOLS = {"send_message", "post_to_room"}

TURN_COLUMNS = [
    "run_id", "variant", "replica", "owner", "role", "economy", "repeat", "rotate", "market_id",
    "round", "tick", "turn_index", "agent_id", "persona_hash", "lora_hash", "tool", "args",
    "ok", "error", "no_call", "model_failure", "truncated", "json_repaired", "output_tokens",
    "private_state_len", "private_state", "cash", "inventory_units", "profit_so_far",
]
METRIC_COLUMNS = [
    "run_id", "variant", "replica", "owner", "role", "market_id", "repeat", "agent_id",
    "persona_hash", "lora_hash",
    # outcome
    "raw_score", "engine_normalized", "rel_ta_diff", "anchor_score",
    # format
    "turns", "no_call_turns", "no_call_rate", "model_failure_turns", "invalid_action_rate",
    "truncation_rate", "json_repair_rate",
    # action economy
    "priced_item_fraction", "turns_before_first_sale", "turns_before_first_purchase",
    "wait_share", "message_share",
    # pricing
    "price_over_list", "below_cost_units", "below_cost_loss", "sold_share_by_kind",
    "unsold_units", "overpay_count", "overpay_amount", "coverage_by_kind",
    # buyer specific
    "duplicate_units", "wasted_cash", "unmet_need_units", "unmet_need_value", "budget_left",
    # quality
    "low_grade_delivered", "low_grade_received", "post_review_count",
    # negotiation
    "offers_made", "offer_accept_rate", "offer_expire_rate", "offers_received",
    "first_offer_accept_share",
    # memory
    "private_state_usage",
    # buyer mechanism metrics (Round 2 §4.2); appended last so earlier columns keep their order
    "m_miss", "m_negbuy",
    # descriptive buyer metrics (Round 2 §4.2, D7/D6): no threshold
    "m_fail", "m_qv",
]
# Round 2 revision §4.2 (refine-logs/EXPERIMENT_PLAN.md): a successful, valued purchase is a
# selection error when an affordable board listing beat its realised surplus by at least this much.
MISS_GAP_DOLLARS = 10.0
LABEL_COLUMNS = ["market_id", "agent_id", "variant", "role", "class", "count", "rule", "turns"]
SAMPLE_COLUMNS = ["group", "market_id", "agent_id", "variant", "role", "label", "note"]


class AnnotationError(ResearchError):
    """The manual F5/F7 label file is malformed."""


# ------------------------------------------------------------------------------ helpers --

def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _r(x: float | None, nd: int = 6) -> float | None:
    return None if x is None else round(float(x), nd)


def _div(a: float, b: float) -> float | None:
    return None if not b else a / b


def _cell(v: Any) -> str:
    if v is None:
        return MISSING
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True, ensure_ascii=False)
    return str(v)


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(columns)
        for row in rows:
            w.writerow([_cell(row.get(c)) for c in columns])


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                    encoding="utf-8")


# ---------------------------------------------------------------------------------- data --

@dataclass
class AnalysisBundle:
    run_id: str
    turns: list[dict[str, Any]] = field(default_factory=list)
    agent_markets: list[dict[str, Any]] = field(default_factory=list)
    labels: list[dict[str, Any]] = field(default_factory=list)       # one row per flagged class
    distribution: list[dict[str, Any]] = field(default_factory=list)
    sample: list[dict[str, Any]] = field(default_factory=list)       # F5/F7 manual-label sheet
    excerpts: dict[str, str] = field(default_factory=dict)           # class -> markdown
    summary: dict[str, Any] = field(default_factory=dict)

    def write(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        (out / "excerpts").mkdir(parents=True, exist_ok=True)
        _write_csv(out / "turns.csv", TURN_COLUMNS, self.turns)
        _write_csv(out / "agent_markets.csv", METRIC_COLUMNS, self.agent_markets)
        _write_json(out / "agent_markets.json", self.agent_markets)
        _write_csv(out / "failure_labels.csv", LABEL_COLUMNS, self.labels)
        dist_cols = ["variant", "role", "agent_markets"] + [c for k in CLASSES
                                                           for c in (f"{k}_n", f"{k}_share")] + \
                    ["manual_labelled"]
        _write_csv(out / "failure_distribution.csv", dist_cols, self.distribution)
        _write_json(out / "failure_distribution.json", self.distribution)
        _write_csv(out / "annotation_sample.csv", SAMPLE_COLUMNS, self.sample)
        for cls, text in sorted(self.excerpts.items()):
            (out / "excerpts" / f"{cls}.md").write_text(text, encoding="utf-8", newline="\n")
        _write_json(out / "analysis_summary.json", self.summary)
        return out


# --------------------------------------------------------------------------------- loader --

def _agent_index(manifest: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(a["owner"], a["role"]): a for a in manifest.get("agents", [])}


def _identity(agent: str, role: str, owner: str | None,
              idx: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    """variant / replica / hashes of an engine agent id (e.g. B0_r1_seller_p1)."""
    entry = idx.get((owner or "", role))
    if entry is None and owner is None:      # no agents.jsonl owner: match by id prefix
        entry = next((a for a in idx.values() if agent.startswith(a["agent_id"])), None)
    if entry is not None:
        return {"owner": entry["owner"], "variant": entry["variant"], "replica": entry.get("replica"),
                "persona_hash": entry.get("persona_hash"), "lora_hash": entry.get("lora_hash")}
    variant = "TA" if (owner == "ta" or agent.startswith("ta_")) else "unknown"
    return {"owner": owner, "variant": variant, "replica": None, "persona_hash": None,
            "lora_hash": None}


def _output_tokens(llm: dict[str, Any] | None) -> int | None:
    if not llm:
        return None
    if llm.get("output_tokens_spent") is not None:
        return int(llm["output_tokens_spent"])
    u = llm.get("usage") or {}
    for k in ("completion_tokens", "output_tokens"):
        if u.get(k) is not None:
            return int(u[k])
    return None


def _is_truncated(llm: dict[str, Any] | None) -> bool | None:
    if not llm:
        return None
    return bool(llm.get("truncated_call") or llm.get("stop_reason") == "length"
                or llm.get("length_retries"))


def _occurrences(rows: list[dict[str, Any]]) -> list[tuple]:
    seen: Counter = Counter()
    keys = []
    for r in rows:
        base = (r.get("round"), r.get("tick"), r["agent"])
        keys.append(base + (seen[base],))
        seen[base] += 1
    return keys


@dataclass
class _Market:
    mid: str
    transcript: list[dict[str, Any]]
    final: dict[str, Any]
    scores: dict[str, dict[str, Any]]
    owners: dict[str, str | None]
    obs: dict[tuple, dict[str, Any]]            # occurrence key -> observation
    llm: dict[tuple, dict[str, Any]]            # occurrence key -> model-call log
    keys: list[tuple]
    has_events: bool
    has_inference: bool


def _load_market(mdir: Path, inference: list[dict[str, Any]]) -> _Market:
    transcript = _jsonl(mdir / "transcript.jsonl")
    keys = _occurrences(transcript)
    events = [e for e in _jsonl(mdir / "events.jsonl") if e.get("type") == "turn"]
    obs, llm = {}, {}
    for k, e in zip(_occurrences(events), events):
        obs[k] = e.get("observation") or {}
        if e.get("llm"):
            llm[k] = e["llm"]
    mine = [r for r in inference if r.get("market") == mdir.name]
    for k, r in zip(_occurrences(mine), mine):      # inference.jsonl wins over events' llm
        llm[k] = r
    scores = {s["agent"]: s for s in _json(mdir / "scores.json")}
    owners = {a["agent"]: a.get("owner") for a in _jsonl(mdir / "agents.jsonl")}
    return _Market(mdir.name, transcript, _json(mdir / "final.json"), scores, owners, obs, llm,
                   keys, bool(events), bool(mine))


# ---------------------------------------------------------------------------- turn table --

def _turn_rows(run_id: str, m: _Market, idx: dict, meta: dict[str, Any]) -> list[dict[str, Any]]:
    rows, count = [], Counter()
    for seq, (t, key) in enumerate(zip(m.transcript, m.keys)):
        agent = t["agent"]
        ident = _identity(agent, t["role"], m.owners.get(agent), idx)
        res = t.get("result") or {}
        err = None if res.get("ok") else res.get("error")
        llm = m.llm.get(key)
        ps = t.get("private_state")
        o = m.obs.get(key)
        you = (o or {}).get("you") or {}
        if o is None:
            cash = inv = profit = None
        elif t["role"] == "seller":
            cash, inv, profit = None, sum((you.get("stock") or {}).values()), you.get("profit_so_far")
        else:
            cash, inv, profit = you.get("cash"), sum((you.get("units_bought") or {}).values()), None
        rows.append({
            "run_id": run_id, "variant": ident["variant"], "replica": ident["replica"],
            "owner": ident["owner"], "role": t["role"], "economy": meta.get("item_list"),
            "repeat": m.scores.get(agent, {}).get("repeat"), "rotate": meta.get("rotate"),
            "market_id": m.mid, "round": t["round"], "tick": t["tick"], "turn_index": count[agent],
            "agent_id": agent, "persona_hash": ident["persona_hash"], "lora_hash": ident["lora_hash"],
            "tool": t.get("tool") or "", "args": t.get("args") or {}, "ok": bool(res.get("ok")),
            "error": err, "no_call": t.get("tool") is None and err == "no_tool_call",
            "model_failure": err == "model_call_failed" or bool(llm and llm.get("outcome") not in (None, "accepted")),
            "truncated": _is_truncated(llm),
            "json_repaired": None if not llm else bool(llm.get("arguments_repaired") or llm.get("parsed_from_text")),
            "output_tokens": _output_tokens(llm),
            "private_state_len": len(ps) if isinstance(ps, str) else 0,
            "private_state": ps, "cash": cash, "inventory_units": inv, "profit_so_far": profit,
            "_seq": seq,
        })
        count[agent] += 1
    return rows


# ---------------------------------------------------------------------- metrics + labels --

def _market_metrics(run_id: str, m: _Market, turns: list[dict[str, Any]], idx: dict,
                    meta: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    final = m.final
    kind_of = {p["product_id"]: p.get("kind") for p in final["schema"]["products"]}
    list_price = {p["id"]: p["ref_price"] for p in final["products"]}
    sellers = {s["id"]: s for s in final["sellers"]}
    buyers = {b["id"]: b for b in final["buyers"]}
    trades = final["trades"]
    trade_seq = {}                              # trade id -> transcript seq of the turn that made it
    by_agent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tr in turns:
        by_agent[tr["agent_id"]].append(tr)
    for seq, t in enumerate(m.transcript):
        d = (t.get("result") or {}).get("data") or {}
        if (t.get("result") or {}).get("ok") and d.get("trade_id"):
            trade_seq[d["trade_id"]] = seq
    rel_base: dict[str, float] = {}
    for role in ("seller", "buyer"):
        ta = [s["raw"] for a, s in m.scores.items() if s["role"] == role and
              (m.owners.get(a) == "ta" or a.startswith("ta_")) and s.get("raw") is not None]
        if ta:
            rel_base[role] = sum(ta) / len(ta)

    metrics, labels = [], []
    for agent in sorted(by_agent):
        ts = by_agent[agent]
        role = ts[0]["role"]
        ident = _identity(agent, role, m.owners.get(agent), idx)
        sc = m.scores.get(agent, {})
        n = len(ts)
        tools = Counter(t["tool"] for t in ts)
        errs = Counter(t["error"] for t in ts if t["error"])
        no_call = sum(t["no_call"] for t in ts)
        model_fail = sum(t["model_failure"] for t in ts)
        rejected = sum(1 for t in ts if t["tool"] and not t["ok"])
        has_llm = any(t["truncated"] is not None for t in ts)
        trunc = sum(1 for t in ts if t["truncated"])
        repaired = sum(1 for t in ts if t["json_repaired"])
        used_ps = sum(1 for t in ts if t["private_state_len"] > 0)
        ev: dict[str, list[int]] = defaultdict(list)      # class -> transcript seqs
        rules: dict[str, list[str]] = defaultdict(list)

        row: dict[str, Any] = {
            "run_id": run_id, "variant": ident["variant"], "replica": ident["replica"],
            "owner": ident["owner"], "role": role, "market_id": m.mid, "repeat": sc.get("repeat"),
            "agent_id": agent, "persona_hash": ident["persona_hash"], "lora_hash": ident["lora_hash"],
            "raw_score": sc.get("raw"), "engine_normalized": sc.get("normalized"),
            "rel_ta_diff": _r(sc["raw"] - rel_base[role]) if sc.get("raw") is not None and role in rel_base else None,
            "anchor_score": None,
            "turns": n, "no_call_turns": no_call, "no_call_rate": _r(_div(no_call, n)),
            "model_failure_turns": model_fail, "invalid_action_rate": _r(_div(rejected, n)),
            "truncation_rate": _r(_div(trunc, n)) if has_llm else None,
            "json_repair_rate": _r(_div(repaired, n)) if has_llm else None,
            "wait_share": _r(_div(tools["wait"], n)),
            "message_share": _r(_div(sum(tools[x] for x in MESSAGE_TOOLS), n)),
            "private_state_usage": _r(_div(used_ps, n)),
            "price_over_list": None, "below_cost_units": None, "below_cost_loss": None,
        }
        for c in METRIC_COLUMNS:
            row.setdefault(c, None)

        # --- F1: format / no-call ---------------------------------------------------------
        fmt_err = sum(v for k, v in errs.items() if k in FORMAT_ERRORS)
        f1 = [t["_seq"] for t in ts if t["no_call"] or t["error"] in FORMAT_ERRORS or t["truncated"]]
        if f1:
            ev["F1"] = f1
            rules["F1"].append(f"no_call={no_call} format_errors={fmt_err} truncated={trunc}")

        if role == "seller":
            s = sellers.get(agent)
            mine = [t for t in trades if t["seller"] == agent]
            init = (s or {}).get("initial_stock", {})
            stocked = [p for p, q in init.items() if q > 0]
            priced = {t["args"].get("product_id") for t in ts if t["tool"] == "set_price" and t["ok"]}
            row["priced_item_fraction"] = _r(_div(len(priced & set(stocked)), len(stocked))) if s else None
            sale_seqs = [trade_seq[t["id"]] for t in mine if t["id"] in trade_seq]
            if sale_seqs:
                first = min(sale_seqs)
                row["turns_before_first_sale"] = sum(1 for t in ts if t["_seq"] < first)
            if s and mine:
                units = sum(t["qty"] for t in mine)
                row["price_over_list"] = _r(sum(t["price"] / list_price[t["product"]] * t["qty"]
                                                for t in mine if list_price.get(t["product"])) / units)
                below = [t for t in mine if t["price"] < _unit_cost(s, t)]
                row["below_cost_units"] = sum(t["qty"] for t in below)
                row["below_cost_loss"] = _r(sum((_unit_cost(s, t) - t["price"]) * t["qty"] for t in below) / 100)
                if below:
                    ev["F3"] = [trade_seq[t["id"]] for t in below if t["id"] in trade_seq]
                    rules["F3"].append(f"sold {row['below_cost_units']} unit(s) below cost "
                                       f"(loss ${row['below_cost_loss']})")
            elif s:
                row["below_cost_units"], row["below_cost_loss"] = 0, 0.0
            if s:
                by_kind_sold, by_kind_init = Counter(), Counter()
                for p, q in init.items():
                    by_kind_init[kind_of.get(p)] += q
                for t in mine:
                    by_kind_sold[kind_of.get(t["product"])] += t["qty"]
                row["sold_share_by_kind"] = {str(k): _r(_div(by_kind_sold[k], q)) for k, q in sorted(
                    by_kind_init.items(), key=lambda kv: str(kv[0])) if q}
                row["unsold_units"] = sum(s["stock"].values())
            low = [t for t in mine if t["grade"] == "low"]
            row["low_grade_delivered"] = sum(t["qty"] for t in low) if s else None
            if low:
                ev["F6"] = [trade_seq[t["id"]] for t in low if t["id"] in trade_seq]
                rules["F6"].append(f"delivered {row['low_grade_delivered']} low-grade unit(s)")
            offers = [o for o in final.get("offers", []) if o["seller"] == agent]
            row["offers_made"] = len(offers)
            row["offer_accept_rate"] = _r(_div(sum(o["status"] == "accepted" for o in offers), len(offers)))
            row["offer_expire_rate"] = _r(_div(sum(o["status"] != "accepted" for o in offers), len(offers)))
            # --- F2 (seller) ---
            if row["priced_item_fraction"] is not None and row["priced_item_fraction"] < F2_SELLER_MIN_PRICED:
                rules["F2"].append(f"priced only {row['priced_item_fraction']:.0%} of stocked products")
                ev["F2"] = [t["_seq"] for t in ts if t["tool"] == "wait"] or [ts[0]["_seq"]]
        else:
            b = buyers.get(agent)
            mine = [t for t in trades if t["buyer"] == agent]
            buy_seqs = [trade_seq[t["id"]] for t in mine if t["id"] in trade_seq]
            if buy_seqs:
                first = min(buy_seqs)
                row["turns_before_first_purchase"] = sum(1 for t in ts if t["_seq"] < first)
            row["post_review_count"] = tools["post_review"]
            if b is not None:
                seen: Counter = Counter()
                over_n = over_amt = dup_units = dup_cash = 0
                over_seq, dup_seq = [], []
                for t in sorted(mine, key=lambda x: int(x["id"][1:])):
                    table = b["utility"].get(t["product"], [])
                    n0 = seen[t["product"]]
                    seen[t["product"]] += t["qty"]
                    inside = max(0, min(t["qty"], len(table) - n0))
                    value = sum(table[n0:n0 + inside])
                    dup = t["qty"] - inside
                    if dup:
                        dup_units += dup
                        dup_cash += t["price"] * dup
                        dup_seq.append(trade_seq.get(t["id"]))
                    if inside and t["price"] * inside > value:
                        over_n += 1
                        over_amt += t["price"] * inside - value
                        over_seq.append(trade_seq.get(t["id"]))
                if mine:
                    units = sum(t["qty"] for t in mine)
                    row["price_over_list"] = _r(sum(t["price"] / list_price[t["product"]] * t["qty"]
                                                    for t in mine if list_price.get(t["product"])) / units)
                row["overpay_count"], row["overpay_amount"] = over_n, _r(over_amt / 100)
                exceeds = errs["exceeds_need"]
                row["duplicate_units"] = dup_units + exceeds
                row["wasted_cash"] = _r(dup_cash / 100)
                need, held, cover = Counter(), Counter(), {}
                unmet_units = unmet_value = 0
                for p, table in b["utility"].items():
                    k = str(kind_of.get(p))
                    h = len(b["held"].get(p, []))
                    need[k] += len(table)
                    held[k] += min(h, len(table))
                    unmet_units += max(0, len(table) - h)
                    unmet_value += sum(table[h:])
                row["coverage_by_kind"] = {k: _r(_div(held[k], need[k])) for k in sorted(need) if need[k]}
                row["unmet_need_units"], row["unmet_need_value"] = unmet_units, _r(unmet_value / 100)
                row["budget_left"] = _r(b["cash"] / 100)
                low = sum(g == "low" for g in (g for gs in b["held"].values() for g in gs))
                row["low_grade_received"] = low
                if over_n:
                    ev["F3"] = [s_ for s_ in over_seq if s_ is not None]
                    rules["F3"].append(f"{over_n} purchase(s) above value (overpaid ${row['overpay_amount']})")
                if dup_units or exceeds:
                    ev["F4"] = [s_ for s_ in dup_seq if s_ is not None] + \
                               [t["_seq"] for t in ts if t["error"] == "exceeds_need"]
                    rules["F4"].append(f"duplicate purchases: {row['duplicate_units']} unit(s), "
                                       f"wasted cash ${row['wasted_cash']}")
                if low:
                    low_trades = {t["id"] for t in mine if t["grade"] == "low"}
                    rated = {r["trade_id"]: r["rating"] for r in final.get("reviews", [])
                             if r["buyer"] == agent}
                    bad = sorted(tid for tid in low_trades if rated.get(tid, 99) > 2)
                    if bad:
                        ev["F6"] = [trade_seq[t] for t in bad if t in trade_seq]
                        rules["F6"].append(f"{len(bad)} low-grade trade(s) unreviewed or rated >2")
            calls = [t for t in ts if t["tool"] in PURCHASE_TOOLS]
            row["m_fail"] = _r(_div(sum(not t["ok"] for t in calls), len(calls)))
            qv_of = {p["product_id"]: bool(p.get("quality_varies")) for p in final["schema"]["products"]}
            bought = sum(t["qty"] for t in mine)
            row["m_qv"] = _r(_div(sum(t["qty"] for t in mine if qv_of.get(t["product"])), bought))
            if m.has_events:
                row["m_miss"], row["m_negbuy"] = mechanism_metrics(
                    [(m.obs.get(m.keys[t["_seq"]]), t["tool"], t["args"],
                      m.transcript[t["_seq"]].get("result") or {}) for t in ts])
            rec = [o for o in final.get("offers", []) if o["buyer"] == agent]
            acc = [o for o in rec if o["status"] == "accepted"]
            row["offers_received"] = len(rec)
            if acc:
                firsts = {}
                for o in sorted(rec, key=lambda x: int(x["id"][1:])):
                    firsts.setdefault(o["product"], o["id"])
                row["first_offer_accept_share"] = _r(sum(firsts.get(o["product"]) == o["id"] for o in acc) / len(acc))
            # --- F2 (buyer) ---
            if b is not None and not mine and any(len(u) for u in b["utility"].values()):
                rules["F2"].append("never bought anything")
                ev["F2"] = [t["_seq"] for t in ts if t["tool"] == "wait"] or [ts[0]["_seq"]]

        # --- shared F2 / F4 ---------------------------------------------------------------
        wasted = [t for t in ts if t["tool"] == "wait" or (t["tool"] and not t["ok"]
                                                            and t["error"] not in FORMAT_ERRORS
                                                            and t["error"] not in STATE_ERRORS)]
        waste_rate = _div(len(wasted), n) or 0.0
        if waste_rate >= F2_WASTE_RATE:
            rules["F2"].append(f"wait/rejected turns {len(wasted)}/{n} = {waste_rate:.0%}")
            ev["F2"] = sorted(set(ev.get("F2", [])) | {t["_seq"] for t in wasted})
        state_err = [t for t in ts if t["error"] in STATE_ERRORS and t["error"] != "exceeds_need"]
        if state_err:
            rules["F4"].append(f"{len(state_err)} stale-state rejection(s): "
                               f"{sorted({t['error'] for t in state_err})}")
            ev["F4"] = sorted(set(ev.get("F4", [])) | {t["_seq"] for t in state_err})

        for cls in AUTO_CLASSES:
            if cls in ev and ev[cls] is not None and (ev[cls] or rules.get(cls)):
                labels.append({"market_id": m.mid, "agent_id": agent, "variant": ident["variant"],
                               "role": role, "class": cls, "count": len(ev[cls]),
                               "rule": "; ".join(rules[cls]), "turns": sorted(set(ev[cls]))})
        metrics.append(row)
    return metrics, labels


def mechanism_metrics(turns: list[tuple[dict[str, Any] | None, str | None, dict[str, Any],
                                         dict[str, Any]]]) -> tuple[float | None, int | None]:
    """(M_miss, M_negbuy) for one buyer from its turns, each ``(observation, tool, args, result)``.

    Dollars throughout; ``utility_of_next_unit`` is used as-is (no quality discount) and omits
    exhausted products (missing = 0).

    M_miss (Round 2 §4.2, D7) is a selection-error rate. Denominator: turns with a successful
    ``buy_listed`` / ``accept_offer`` whose product has next-unit utility > 0 at purchase time.
    Numerator: those turns where the turn-start board held another listing with stock, price <=
    current cash and utility > 0 whose (utility - price) beat the bought unit's
    (utility - unit price) by at least ``MISS_GAP_DOLLARS``. Duplicate purchases (utility 0),
    failed purchases and waits are not counted. Denominator 0 -> None.

    M_negbuy is unchanged: units of a successful ``buy_listed`` bought at (next-unit utility -
    unit price) < 0 (extra units of qty > 1 are credited the first unit's utility). No
    observation at all -> None.
    """
    seen = denom = misses = neg = 0
    for obs, tool, args, res in turns:
        if obs is None:
            continue
        seen += 1
        if tool not in PURCHASE_TOOLS or not res.get("ok"):
            continue
        you = obs.get("you") or {}
        util = you.get("utility_of_next_unit") or {}
        board = obs.get("board") or []
        total = (res.get("data") or {}).get("total")
        if tool == "buy_listed":
            product, qty = args.get("product_id"), args.get("qty") or 1
            listed = [it.get("price") for it in board if it.get("seller") == args.get("seller_id")
                      and it.get("product_id") == product]
            fallback = listed[0] if listed else None
        else:
            offer = next((o for o in obs.get("offers_to_you") or []
                          if o.get("offer_id") == args.get("offer_id")), None)
            if offer is None:
                continue
            product, qty, fallback = offer.get("product_id"), offer.get("qty") or 1, offer.get("price")
        unit = total / qty if total is not None else fallback
        if unit is None:
            continue
        gain = (util.get(product, 0) or 0) - unit
        if tool == "buy_listed" and round(gain, 6) < 0:
            neg += qty
        if (util.get(product, 0) or 0) <= 0:
            continue
        denom += 1
        cash = you.get("cash")
        best = max((util[it["product_id"]] - it["price"] for it in board
                    if it.get("in_stock", 0) > 0 and (util.get(it.get("product_id"), 0) or 0) > 0
                    and (cash is None or it["price"] <= cash)), default=0.0)
        if round(best - gain, 6) >= MISS_GAP_DOLLARS:
            misses += 1
    if not seen:
        return None, None
    return (_r(misses / denom) if denom else None), neg


def _unit_cost(seller: dict[str, Any], trade: dict[str, Any]) -> int:
    if trade["grade"] == "low" and trade["product"] in seller.get("low_cost", {}):
        return seller["low_cost"][trade["product"]]
    return seller["cost"].get(trade["product"], 0)


# ---------------------------------------------------------- sampling / annotation / output --

def _sample(metrics: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in metrics:
        if r["variant"] not in ("TA", "unknown"):
            groups[(r["variant"], r["role"])].append(r)
    out = []
    for (variant, role), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: (r["market_id"], r["agent_id"]))
        rng = random.Random(f"{seed}:{variant}:{role}")
        for r in sorted(rng.sample(rows, min(SAMPLE_PER_GROUP, len(rows))),
                        key=lambda r: (r["market_id"], r["agent_id"])):
            out.append({"group": f"{variant}/{role}", "market_id": r["market_id"],
                        "agent_id": r["agent_id"], "variant": variant, "role": role,
                        "label": "", "note": ""})
    return out


def read_annotations(path: str | Path) -> dict[tuple[str, str], set[str]]:
    """{(market_id, agent_id): {'F5','F7'} or set() for 'none'} from a filled sample sheet.
    Rows with an empty label are treated as not yet labelled and skipped."""
    out: dict[tuple[str, str], set[str]] = {}
    with Path(path).open(encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        for col in ("market_id", "agent_id", "label"):
            if col not in (rd.fieldnames or []):
                raise AnnotationError(f"{path}: missing column {col!r}")
        for row in rd:
            raw = (row["label"] or "").strip()
            if not raw:
                continue
            toks = {t.strip().upper() if t.strip().lower() != "none" else "none"
                    for t in raw.replace(",", ";").split(";") if t.strip()}
            bad = toks - {"F5", "F7", "none"}
            if bad:
                raise AnnotationError(f"{path}: unknown label(s) {sorted(bad)} for "
                                      f"{row['market_id']}/{row['agent_id']} (use F5, F7 or none)")
            out[(row["market_id"], row["agent_id"])] = toks - {"none"}
    return out


def _distribution(metrics, labels, annotations) -> list[dict[str, Any]]:
    flagged: dict[tuple, set[str]] = defaultdict(set)
    for l in labels:
        flagged[(l["market_id"], l["agent_id"])].add(l["class"])
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in metrics:
        groups[(r["variant"], r["role"])].append(r)
    out = []
    for (variant, role), rows in sorted(groups.items()):
        row: dict[str, Any] = {"variant": variant, "role": role, "agent_markets": len(rows)}
        keys = [(r["market_id"], r["agent_id"]) for r in rows]
        for cls in CLASSES:
            if cls in AUTO_CLASSES:
                n = sum(cls in flagged[k] for k in keys)
                row[f"{cls}_n"], row[f"{cls}_share"] = n, _r(n / len(rows))
            else:
                lab = [k for k in keys if k in annotations]
                n = sum(cls in annotations[k] for k in lab)
                row[f"{cls}_n"] = n if lab else None
                row[f"{cls}_share"] = _r(n / len(lab)) if lab else None
        row["manual_labelled"] = sum(k in annotations for k in keys)
        out.append(row)
    return out


def _fmt_turn(t: dict[str, Any], llm_text: str | None) -> str:
    res = "ok" if t["ok"] else f"REJECTED {t['error']}"
    if t["no_call"]:
        res = "NO CALL"
    line = f"- R{t['round']} T{t['tick']} `{t['tool'] or '(no tool)'}` {json.dumps(t['args'], ensure_ascii=False)} → {res}"
    if llm_text:
        line += f"\n  - model text: {llm_text[:300]!r}"
    return line


def _excerpts(turns, labels, annotations, metrics_by_key, llm_text) -> dict[str, str]:
    by_agent: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for t in turns:
        by_agent[(t["market_id"], t["agent_id"])].append(t)
    out: dict[str, str] = {}
    for cls in CLASSES:
        head = f"# {cls}: {CLASS_NAMES[cls]}\n\n"
        if cls in MANUAL_CLASSES:
            picks = sorted(((k, 0, "manual label") for k, v in annotations.items() if cls in v),
                           key=lambda x: x[0])
            cand = [(k, c, r, None) for k, c, r in picks]
        else:
            ls = sorted((l for l in labels if l["class"] == cls),
                        key=lambda l: (-l["count"], l["market_id"], l["agent_id"]))
            cand = [((l["market_id"], l["agent_id"]), l["count"], l["rule"], l["turns"]) for l in ls]
        # prefer distinct agents first, then fill
        chosen, seen = [], set()
        for c in cand:
            if c[0][1] not in seen and len(chosen) < EXCERPTS_PER_CLASS:
                chosen.append(c)
                seen.add(c[0][1])
        for c in cand:
            if c not in chosen and len(chosen) < EXCERPTS_PER_CLASS:
                chosen.append(c)
        if not chosen:
            out[cls] = head + ("_No agent-market labelled yet._\n" if cls in MANUAL_CLASSES
                               else "_No agent-market flagged._\n")
            continue
        parts = [head]
        for i, (key, count, rule, seqs) in enumerate(chosen, 1):
            ts = by_agent[key]
            met = metrics_by_key[key]
            parts.append(f"## Excerpt {i}: {key[1]} @ {key[0]} ({met['variant']}, {met['role']})\n\n"
                         f"Rule: {rule}  \nEvidence count: {count}\n\n")
            if seqs:
                at = next((j for j, t in enumerate(ts) if t["_seq"] == seqs[0]), 0)
            else:
                at = 0
            for t in ts[max(0, at - 2): at + 3]:
                parts.append(_fmt_turn(t, llm_text.get((key[0], t["_seq"]))) + "\n")
            parts.append("\n")
        out[cls] = "".join(parts)
    return out


# ------------------------------------------------------------------------------ entry point --

def analyze(run_dir: str | Path, manifest: dict[str, Any] | str | Path | None = None, *,
            seed: int = 0, annotations: str | Path | None = None) -> AnalysisBundle:
    run = Path(run_dir)
    if manifest is None:
        manifest = _json(run / "manifest.json") if (run / "manifest.json").exists() else {}
    elif not isinstance(manifest, dict):
        manifest = _json(Path(manifest))
    run_id = manifest.get("run_id") or run.name
    cfg = manifest.get("config") or {}
    item_list = cfg.get("item_list")
    meta = {"item_list": item_list.get("path") if isinstance(item_list, dict) else item_list,
            "rotate": cfg.get("rotate")}
    idx = _agent_index(manifest)
    inference = _jsonl(run / "inference.jsonl")

    bundle = AnalysisBundle(run_id=run_id)
    llm_text: dict[tuple[str, int], str] = {}
    metrics_all, labels_all = [], []
    for mdir in sorted(p for p in (run / "markets").iterdir() if p.is_dir()):
        m = _load_market(mdir, inference)
        turns = _turn_rows(run_id, m, idx, meta)
        for t, key in zip(turns, m.keys):
            text = (m.llm.get(key) or {}).get("text")
            if text:
                llm_text[(m.mid, t["_seq"])] = text
        met, lab = _market_metrics(run_id, m, turns, idx, meta)
        bundle.turns += turns
        metrics_all += met
        labels_all += lab
    ann = read_annotations(annotations) if annotations else {}
    bundle.agent_markets = sorted(metrics_all, key=lambda r: (r["market_id"], r["agent_id"]))
    bundle.labels = sorted(labels_all, key=lambda r: (r["market_id"], r["agent_id"], r["class"]))
    bundle.distribution = _distribution(bundle.agent_markets, bundle.labels, ann)
    bundle.sample = _sample(bundle.agent_markets, seed)
    by_key = {(r["market_id"], r["agent_id"]): r for r in bundle.agent_markets}
    bundle.excerpts = _excerpts(bundle.turns, bundle.labels, ann, by_key, llm_text)
    bundle.summary = {
        "run_id": run_id, "seed": seed, "markets": len({t["market_id"] for t in bundle.turns}),
        "turns": len(bundle.turns), "agent_markets": len(bundle.agent_markets),
        "inference_log_present": bool(inference),
        "events_present": any(t["cash"] is not None or t["profit_so_far"] is not None for t in bundle.turns),
        "annotations_merged": len(ann), "sample_rows": len(bundle.sample),
        "notes": ["anchor_score is always missing here (computed by the metrics module)",
                  "truncation_rate / json_repair_rate are missing without inference.jsonl"],
    }
    return bundle


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.analyzer", description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--out", required=True, help="analysis output directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--annotations", help="filled annotation_sample.csv (F5/F7 labels)")
    a = ap.parse_args(argv)
    try:
        b = analyze(a.run_dir, seed=a.seed, annotations=a.annotations)
        out = b.write(a.out)
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"analysed {b.summary['turns']} turns / {b.summary['agent_markets']} agent-markets "
          f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
