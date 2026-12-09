"""Round 1 metrics and result export (ticket 05; decision rule revised in Phase A ticket 02).

Turns the analyzer's agent-market table into decision numbers:
anchor score (official formula, uncapped), relative-to-TA raw difference, best-of-replicas
(flagged as upward-biased), paired differences with a market-level block bootstrap, the
pre-registered decision rule, an SD / required-economies estimate, and a fixed-schema export.

DECISION RULE REVISION (2026-12-09, user-confirmed, before any B1-B3 result; EXPERIMENT_PLAN 3.6):
the PRIMARY verdict is decided by the raw dollar difference within the same block (seller profit /
buyer surplus, dollars per market), NOT by the anchor score. Effect iff |delta_usd| >= $20 per
market (both roles) and the 95% block-bootstrap CI (closed interval) excludes 0. The anchor-score
delta / CI (``delta``, ``ci_low``, ``ci_high``) is still computed as a REFERENCE (it is the official
scale) but never enters ``verdict``. Reason: the M1a TA anchors are only $2-15 apart for buyers, so
a 0.10 anchor-score threshold floats between $0.3 and $2.

CLI: python -m adlresearch.metrics RUN_DIR [RUN_DIR ...] --out DIR [--seed N] [--boot N]

Definitions
-----------
* Economy = (run_id, repeat). Market block = (run_id, repeat, market_id).
* Anchors per (role, economy): each TA (copies like ``ta_buyer_p1_2`` count as ``ta_buyer_p1``)
  gets its mean raw over the economy; sorted ascending, anchor at position
  ``floor(p/100*(n-1))`` for P10 -> 0.15 and P80 -> 0.85. Grade = straight line through the two
  anchors, never capped (same as ``adlmarket.report.grade``). ``None`` if the anchors coincide.
* Row anchor_score = grade(row raw). Because grade is linear, the mean over an economy's rows
  equals the official grade of the mean raw.
* Replica score = mean over economies of (mean over its rows in the economy). Variant score
  (primary) = mean over replicas. Best-of-replicas = max over replicas (biased upwards).
* Paired difference A-B: for every block holding both variants, delta = mean(A rows) -
  mean(B rows); point estimate = mean of block deltas; the 95% CI is a percentile bootstrap over
  blocks (resampled with replacement, fixed seed). Anchors are held fixed in the bootstrap.
  Interaction = (B3-B2)-(B1-B0), only on blocks that hold all four variants.
* Decision rule (EXPERIMENT_PLAN 3.6, revised 2026-12-09): effect iff |delta_usd| >= $20 and the
  closed 95% CI of the dollar block deltas excludes 0; otherwise "indistinguishable". Direction is
  reported (negative effects count, because 8.3 plans for B2 < B0). The dollar delta uses
  ``raw_score`` so it still works when the anchors coincide (anchor_score None).
* Required economies to detect $20: n = ceil((z_{.975}+z_{.8})^2 * sigma_econ^2 / 20^2),
  sigma_econ = SD of economy-level dollar deltas when >= 2 economies exist, otherwise
  sigma_block / sqrt(blocks per economy) (optimistic: ignores shared-anchor noise).
* Schema 2 only ADDS columns to schema 1 (``*_usd``); ``delta`` / ``ci_*`` / ``sd_*`` keep their
  anchor-score meaning. ``verdict``, ``direction``, ``reason``, ``required_economies``, ``gate``
  are now driven by the dollar columns.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics as st
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from .errors import ResearchError

SCHEMA_VERSION = "4"
LOW_PERCENTILE, LOW_SCORE = 10.0, 0.15
HIGH_PERCENTILE, HIGH_SCORE = 80.0, 0.85
EFFECT_THRESHOLD = 0.10                         # anchor-score reference only (schema 1 rule)
DOLLAR_THRESHOLD = 20.0                         # primary rule: dollars per market (2026-12-09)
Z_ALPHA, Z_BETA = 1.959964, 0.841621           # two-sided 5%, power 80%
ECONOMY_GATE = 3                                # > 3 economies needed -> report to the user
DEFAULT_SEED, DEFAULT_BOOT = 20260101, 2000

# Round 2 revision §4.2 / §6 (refine-logs/EXPERIMENT_PLAN.md): B1-B0 mechanism comparisons, run on the same
# block bootstrap and seed scheme as the primary verdict but NEVER feeding it. (name, row column, role,
# success threshold on delta or None = report only). Success iff delta <= threshold and the closed 95% CI
# lies entirely below 0. The thresholds are pre-registered.
MECHANISM_COMPARISON = "B1-B0"
MECHANISMS = [
    ("M_dup", "wasted_cash", "buyer", -20.0),     # dollars wasted on units worth nothing
    ("M_miss", "m_miss", "buyer", -0.15),         # selection-error rate among successful valued buys (D7)
    ("M_negbuy", "m_negbuy", "buyer", None),      # side-effect check, no threshold
    ("M_fail", "m_fail", "buyer", None),          # failed-buy rate; descriptive, no threshold (D7)
    ("M_qv", "m_qv", "buyer", None),              # share of quality-varying units bought; descriptive (D6)
    ("no_call_rate", "no_call_rate", "buyer", None),
    ("no_call_rate", "no_call_rate", "seller", None),
]

# name -> (plus variants, minus variants); delta = mean(plus) - mean(minus), interaction pairs
COMPARISONS = {
    "B1-B0": (("B1",), ("B0",)),
    "B2-B0": (("B2",), ("B0",)),
    "B3-B2": (("B3",), ("B2",)),
    "interaction": (("B3", "B0"), ("B2", "B1")),   # (B3-B2)-(B1-B0) = B3+B0-B2-B1
}

# ------------------------------------------------------------------------- export schema --
ROW_COLUMNS = ["run_id", "economy", "market_id", "role", "variant", "replica", "owner", "agent_id",
               "raw_score", "anchor_score", "rel_ta_diff"]
ANCHOR_COLUMNS = ["run_id", "economy", "role", "tas", "low_percentile", "low_score", "low_agent",
                  "low_raw", "high_percentile", "high_score", "high_agent", "high_raw"]
VARIANT_COLUMNS = ["role", "variant", "replicas", "agent_markets", "economies",
                   "anchor_score_mean", "anchor_score_best_of_replicas", "best_of_replicas_biased",
                   "rel_ta_diff_mean", "raw_mean", "raw_sd_agent_market", "anchor_sd_agent_market"]
PAIRED_COLUMNS = ["role", "comparison", "formula", "blocks", "economies", "delta", "ci_low",
                  "ci_high", "boot", "seed", "verdict", "direction", "reason", "sd_block",
                  "sd_economy", "sd_basis", "required_economies", "gate",
                  "blocks_usd", "delta_usd", "ci_low_usd", "ci_high_usd", "sd_block_usd",
                  "sd_economy_usd", "threshold_usd"]
MECHANISM_COLUMNS = ["metric", "column", "role", "comparison", "blocks", "economies", "delta", "ci_low",
                     "ci_high", "boot", "seed", "threshold", "status", "reason"]

SCHEMA_MD = """# Round 1 result export schema (version %s)

Files written by `python -m adlresearch.metrics RUN_DIR... --out DIR`:

| file | one row per | columns |
|---|---|---|
| `agent_market_scores.csv` | agent x market | %s |
| `anchors.csv` / `.json` | role x economy | %s |
| `variant_summary.csv` / `.json` | role x variant | %s |
| `paired_comparisons.csv` / `.json` | role x comparison | %s |
| `mechanism_comparisons.csv` / `.json` | metric x role (B1-B0) | %s |
| `results.json` | whole export | `schema_version`, `settings`, `anchors`, `variants`, `paired`, `mechanism_comparisons`, `rows` |
| `result_summary.md` | - | three sections: facts / possible explanations / open questions, plus tracker rows |

Missing values: CSV `missing`, JSON `null`. Floats rounded to 6 digits. `economy` is `run_id:repeat`.
Schema 2 (2026-12-09) only adds columns. `verdict` / `direction` / `reason` / `required_economies` / `gate`
are decided by the **dollar** block deltas (`*_usd`: seller profit / buyer surplus, dollars per market;
effect iff |delta_usd| >= `threshold_usd` and the 95%% CI excludes 0). `delta`, `ci_low`, `ci_high`,
`sd_block`, `sd_economy` stay the anchor-score reference (official scale; may be `missing` when anchors coincide).
`verdict` is `effect` or `indistinguishable`; `direction` is `positive`/`negative`/`none`;
`gate` is `ok`, `report_to_user` (more than %d economies needed to detect $20) or `unknown`.
Schema 3 (Round 2) adds `mechanism_comparisons`: same-block B1-B0 deltas of mechanism metrics (M_dup =
`wasted_cash`, M_miss, M_negbuy, no_call_rate) with the same block bootstrap and seed scheme. **They do not
take part in the primary verdict** (`paired.verdict` is unchanged). `status` is `success` (M_dup: delta <= -$20,
M_miss: delta <= -0.15, and the 95%% CI entirely below 0), `not_success`, `not_estimable` (fewer than 2
blocks) or `report_only` (no threshold).
Schema 4 (2026-12-10, D6/D7) redefines M_miss as a selection-error rate (denominator: successful purchases of a
product with next-unit utility > 0; numerator: an affordable in-stock listing beat the realised surplus by >= $10;
threshold unchanged) and adds the descriptive, threshold-free rows M_fail (failed `buy_listed`/`accept_offer`
share of purchase calls) and M_qv (share of bought units that are `quality_varies`).
`best_of_replicas_biased` is always `true`: the best-of-replicas score is a reference, never the primary metric.
""" % (SCHEMA_VERSION, ", ".join(ROW_COLUMNS), ", ".join(ANCHOR_COLUMNS),
       ", ".join(VARIANT_COLUMNS), ", ".join(PAIRED_COLUMNS),
       ", ".join(MECHANISM_COLUMNS), ECONOMY_GATE)


class MetricsError(ResearchError):
    """Input rows are unusable for metrics."""


# ------------------------------------------------------------------------- anchor / grade --
def anchor_position(n: int, percentile: float) -> int:
    """floor(p/100 x (n-1)), same epsilon as adlmarket.report.anchor_value."""
    return int(percentile / 100 * (n - 1) + 1e-9)


def grade(x: float, lo: float, hi: float, low_score: float = LOW_SCORE,
          high_score: float = HIGH_SCORE) -> Optional[float]:
    """Straight line through (lo, low_score) and (hi, high_score); never capped."""
    if hi == lo:
        return None
    return low_score + (x - lo) * (high_score - low_score) / (hi - lo)


def ta_base(agent: str, ta_ids: set[str]) -> str:
    head, _, tail = agent.rpartition("_")
    return head if tail.isdigit() and head in ta_ids else agent


def _economy(row: dict[str, Any]) -> str:
    return f"{row['run_id']}:{row['repeat']}"


def _block(row: dict[str, Any]) -> tuple[str, str]:
    return (_economy(row), str(row["market_id"]))


def compute_anchors(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """{(role, economy): anchor dict} from the TA rows."""
    ta_ids = {r["agent_id"] for r in rows if r["owner"] == "ta"}
    per: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["owner"] == "ta" and r["raw_score"] is not None:
            per[(r["role"], _economy(r))][ta_base(r["agent_id"], ta_ids)].append(r["raw_score"])
    out = {}
    for (role, eco), by_ta in sorted(per.items()):
        names = sorted(by_ta, key=lambda a: (st.mean(by_ta[a]), a))
        means = [st.mean(by_ta[a]) for a in names]
        lo_i = anchor_position(len(names), LOW_PERCENTILE)
        hi_i = anchor_position(len(names), HIGH_PERCENTILE)
        out[(role, eco)] = {
            "run_id": eco.split(":")[0], "economy": eco, "role": role, "tas": len(names),
            "low_percentile": LOW_PERCENTILE, "low_score": LOW_SCORE, "low_agent": names[lo_i],
            "low_raw": means[lo_i], "high_percentile": HIGH_PERCENTILE, "high_score": HIGH_SCORE,
            "high_agent": names[hi_i], "high_raw": means[hi_i]}
    return out


def score_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict]:
    """Rows with anchor_score and rel_ta_diff filled (new dicts), plus the anchors."""
    rows = [dict(r) for r in rows if r.get("raw_score") is not None]
    anchors = compute_anchors(rows)
    ta_by_mr: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        if r["owner"] == "ta":
            ta_by_mr[(_block(r), r["role"])].append(r["raw_score"])
    for r in rows:
        a = anchors.get((r["role"], _economy(r)))
        r["economy"] = _economy(r)
        r["anchor_score"] = (grade(r["raw_score"], a["low_raw"], a["high_raw"])
                             if a else None)
        ta = ta_by_mr.get((_block(r), r["role"]))
        r["rel_ta_diff"] = r["raw_score"] - st.mean(ta) if ta else None
    return rows, anchors


# ------------------------------------------------------------------------------ bootstrap --
def _percentile(sorted_xs: list[float], q: float) -> float:
    k = (len(sorted_xs) - 1) * q
    f = math.floor(k)
    c = min(f + 1, len(sorted_xs) - 1)
    return sorted_xs[f] + (sorted_xs[c] - sorted_xs[f]) * (k - f)


def bootstrap_ci(values: list[float], *, boot: int, seed: Any,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over `values` (the blocks); deterministic."""
    rng = random.Random(str(seed))
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(boot))
    tail = (1 - level) / 2
    return _percentile(means, tail), _percentile(means, 1 - tail)


def decide(delta: Optional[float], ci_low: Optional[float], ci_high: Optional[float],
           threshold: float = DOLLAR_THRESHOLD) -> dict[str, str]:
    """Pre-registered rule: effect iff |delta| >= threshold and the closed CI excludes 0.
    Called with dollar block deltas (threshold $20) for the primary verdict."""
    if delta is None or ci_low is None or ci_high is None:
        return {"verdict": "indistinguishable", "direction": "none",
                "reason": "not estimable (too few blocks or variant missing)"}
    big = round(abs(delta), 12) >= threshold - 1e-12
    excl = ci_low > 0 or ci_high < 0
    if big and excl:
        return {"verdict": "effect", "direction": "positive" if delta > 0 else "negative",
                "reason": "|delta| >= %g and CI excludes 0" % threshold}
    why = []
    if not big:
        why.append("|delta| < %g" % threshold)
    if not excl:
        why.append("CI contains 0")
    return {"verdict": "indistinguishable", "direction": "none", "reason": " and ".join(why)}


def required_economies(sd_econ: float, detect: float = DOLLAR_THRESHOLD) -> int:
    return max(1, math.ceil((Z_ALPHA + Z_BETA) ** 2 * sd_econ ** 2 / detect ** 2))


def _block_values(rows: list[dict[str, Any]], role: str,
                  key: str = "anchor_score") -> dict[tuple, dict[str, float]]:
    acc: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["role"] == role and r["owner"] != "ta" and r.get(key) is not None:
            acc[_block(r)][r["variant"]].append(r[key])
    return {b: {v: st.mean(xs) for v, xs in per.items()} for b, per in acc.items()}


def _estimate(blocks: dict[tuple, dict[str, float]], name: str, plus: tuple, minus: tuple,
              *, boot: int, seed_key: str) -> dict[str, Any]:
    """Delta, bootstrap CI and SDs of one comparison over blocks holding all needed variants."""
    need = set(plus) | set(minus)
    usable = sorted(b for b, per in blocks.items() if need <= set(per))
    if name == "interaction":
        f = lambda p: p["B3"] - p["B2"] - (p["B1"] - p["B0"])
    else:
        f = lambda p, a=plus[0], b=minus[0]: p[a] - p[b]
    deltas = [f(blocks[b]) for b in usable]
    est: dict[str, Any] = {"blocks": len(usable), "economies": len({b[0] for b in usable}),
                           "delta": None, "ci_low": None, "ci_high": None, "sd_block": None,
                           "sd_economy": None, "sd_basis": None}
    if deltas:
        est["delta"] = st.mean(deltas)
    if len(deltas) >= 2:
        est["ci_low"], est["ci_high"] = bootstrap_ci(deltas, boot=boot, seed=seed_key)
        est["sd_block"] = st.stdev(deltas)
        by_eco: dict[str, list[float]] = defaultdict(list)
        for b, d in zip(usable, deltas):
            by_eco[b[0]].append(d)
        if len(by_eco) >= 2:
            est["sd_economy"] = st.stdev([st.mean(v) for v in by_eco.values()])
            est["sd_basis"] = "economy_sd"
        else:
            est["sd_economy"] = est["sd_block"] / math.sqrt(len(deltas))
            est["sd_basis"] = "block_sd/sqrt(blocks_per_economy)"
    return est


def paired_comparisons(rows: list[dict[str, Any]], *, seed: int = DEFAULT_SEED,
                       boot: int = DEFAULT_BOOT) -> list[dict[str, Any]]:
    out = []
    for role in sorted({r["role"] for r in rows if r["owner"] != "ta"}):
        anchor_blocks = _block_values(rows, role, "anchor_score")
        usd_blocks = _block_values(rows, role, "raw_score")
        for name, (plus, minus) in COMPARISONS.items():
            formula = "(B3-B2)-(B1-B0)" if name == "interaction" else f"{plus[0]}-{minus[0]}"
            ref = _estimate(anchor_blocks, name, plus, minus, boot=boot,
                            seed_key=f"{seed}:{role}:{name}")
            usd = _estimate(usd_blocks, name, plus, minus, boot=boot,
                            seed_key=f"{seed}:{role}:{name}:usd")
            row: dict[str, Any] = {
                "role": role, "comparison": name, "formula": formula, "blocks": ref["blocks"],
                "economies": ref["economies"], "boot": boot, "seed": seed,
                "delta": ref["delta"], "ci_low": ref["ci_low"], "ci_high": ref["ci_high"],
                "sd_block": ref["sd_block"], "sd_economy": ref["sd_economy"],
                "sd_basis": usd["sd_basis"], "required_economies": None, "gate": "unknown",
                "blocks_usd": usd["blocks"], "delta_usd": usd["delta"],
                "ci_low_usd": usd["ci_low"], "ci_high_usd": usd["ci_high"],
                "sd_block_usd": usd["sd_block"], "sd_economy_usd": usd["sd_economy"],
                "threshold_usd": DOLLAR_THRESHOLD}
            if usd["sd_economy"] is not None:
                row["required_economies"] = required_economies(usd["sd_economy"])
                row["gate"] = "ok" if row["required_economies"] <= ECONOMY_GATE else "report_to_user"
            row.update(decide(usd["delta"], usd["ci_low"], usd["ci_high"]))
            out.append(row)
    return out


def decide_mechanism(delta: Optional[float], ci_low: Optional[float], ci_high: Optional[float],
                     threshold: Optional[float]) -> dict[str, str]:
    """Mechanism rule: success iff delta <= threshold (a negative number) and the closed CI is below 0."""
    if delta is None or ci_low is None or ci_high is None:
        return {"status": "not_estimable", "reason": "too few blocks (< 2) or variant missing"}
    if threshold is None:
        return {"status": "report_only", "reason": "no threshold (side-effect check)"}
    big = round(delta, 12) <= threshold + 1e-12
    excl = ci_high < 0
    if big and excl:
        return {"status": "success", "reason": "delta <= %g and CI excludes 0" % threshold}
    why = []
    if not big:
        why.append("delta > %g" % threshold)
    if not excl:
        why.append("CI touches or exceeds 0")
    return {"status": "not_success", "reason": " and ".join(why)}


def mechanism_comparisons(rows: list[dict[str, Any]], *, seed: int = DEFAULT_SEED,
                          boot: int = DEFAULT_BOOT) -> list[dict[str, Any]]:
    """B1-B0 same-block comparisons of the behaviour metrics; secondary evidence only."""
    plus, minus = COMPARISONS[MECHANISM_COMPARISON]
    out = []
    for metric, column, role, threshold in MECHANISMS:
        blocks = _block_values(rows, role, column)
        est = _estimate(blocks, MECHANISM_COMPARISON, plus, minus, boot=boot,
                        seed_key=f"{seed}:{role}:{MECHANISM_COMPARISON}:{metric}")
        row = {"metric": metric, "column": column, "role": role, "comparison": MECHANISM_COMPARISON,
               "blocks": est["blocks"], "economies": est["economies"], "delta": est["delta"],
               "ci_low": est["ci_low"], "ci_high": est["ci_high"], "boot": boot, "seed": seed,
               "threshold": threshold}
        row.update(decide_mechanism(est["delta"], est["ci_low"], est["ci_high"], threshold))
        out.append(row)
    return out


# ----------------------------------------------------------------------- variant summary --
def variant_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    keys = sorted({(r["role"], r["variant"]) for r in rows if r["owner"] != "ta"})
    for role, variant in keys:
        mine = [r for r in rows if r["role"] == role and r["variant"] == variant
                and r["owner"] != "ta" and r["anchor_score"] is not None]
        if not mine:
            continue
        per_replica: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in mine:
            per_replica[(r["run_id"], r["owner"])][r["economy"]].append(r["anchor_score"])
        rep_scores = [st.mean(st.mean(v) for v in eco.values()) for eco in per_replica.values()]
        raws = [r["raw_score"] for r in mine]
        anch = [r["anchor_score"] for r in mine]
        rel = [r["rel_ta_diff"] for r in mine if r["rel_ta_diff"] is not None]
        out.append({
            "role": role, "variant": variant, "replicas": len(per_replica),
            "agent_markets": len(mine), "economies": len({r["economy"] for r in mine}),
            "anchor_score_mean": st.mean(rep_scores), "anchor_score_best_of_replicas": max(rep_scores),
            "best_of_replicas_biased": True,
            "rel_ta_diff_mean": st.mean(rel) if rel else None, "raw_mean": st.mean(raws),
            "raw_sd_agent_market": st.stdev(raws) if len(raws) > 1 else None,
            "anchor_sd_agent_market": st.stdev(anch) if len(anch) > 1 else None})
    return out


# -------------------------------------------------------------------------------- bundle --
@dataclass
class MetricsBundle:
    rows: list[dict[str, Any]]
    anchors: list[dict[str, Any]]
    variants: list[dict[str, Any]]
    paired: list[dict[str, Any]]
    settings: dict[str, Any] = field(default_factory=dict)
    mechanism: list[dict[str, Any]] = field(default_factory=list)

    def results(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "settings": self.settings,
                "anchors": self.anchors, "variants": self.variants, "paired": self.paired,
                "mechanism_comparisons": self.mechanism,
                "rows": [{c: r.get(c) for c in ROW_COLUMNS} for r in self.rows]}

    def markdown(self) -> str:
        return summary_markdown(self)

    def write(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        _csv(out / "agent_market_scores.csv", ROW_COLUMNS, self.rows)
        _csv(out / "anchors.csv", ANCHOR_COLUMNS, self.anchors)
        _json(out / "anchors.json", self.anchors)
        _csv(out / "variant_summary.csv", VARIANT_COLUMNS, self.variants)
        _json(out / "variant_summary.json", self.variants)
        _csv(out / "paired_comparisons.csv", PAIRED_COLUMNS, self.paired)
        _json(out / "paired_comparisons.json", self.paired)
        _csv(out / "mechanism_comparisons.csv", MECHANISM_COLUMNS, self.mechanism)
        _json(out / "mechanism_comparisons.json", self.mechanism)
        _json(out / "results.json", self.results())
        (out / "SCHEMA.md").write_text(SCHEMA_MD, encoding="utf-8", newline="\n")
        (out / "result_summary.md").write_text(self.markdown(), encoding="utf-8", newline="\n")
        return out


def _clean(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def _cell(v: Any) -> Any:
    if v is None:
        return "missing"
    if isinstance(v, bool):
        return str(v).lower()
    return _clean(v)


def _csv(path: Path, cols: list[str], rows: Iterable[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([_cell(r.get(c)) for c in cols])


def _json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_clean(obj), ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------- entry points --
def compute_metrics(rows: list[dict[str, Any]], *, seed: int = DEFAULT_SEED,
                    boot: int = DEFAULT_BOOT) -> MetricsBundle:
    """Metrics from analyzer-style agent-market rows (needs run_id, repeat, market_id, role,
    variant, replica, owner, agent_id, raw_score)."""
    need = {"run_id", "repeat", "market_id", "role", "variant", "owner", "agent_id", "raw_score"}
    for r in rows:
        if not need <= set(r):
            raise MetricsError(f"row missing columns: {sorted(need - set(r))}")
    scored, anchors = score_rows(rows)
    scored.sort(key=lambda r: (r["run_id"], r["role"], str(r["repeat"]), str(r["market_id"]),
                               r["agent_id"]))
    return MetricsBundle(
        rows=scored, anchors=[anchors[k] for k in sorted(anchors)],
        variants=variant_summary(scored), paired=paired_comparisons(scored, seed=seed, boot=boot),
        mechanism=mechanism_comparisons(scored, seed=seed, boot=boot),
        settings={"seed": seed, "boot": boot, "effect_threshold_usd": DOLLAR_THRESHOLD,
                  "anchor_reference_threshold": EFFECT_THRESHOLD,
                  "decision_metric": "raw dollar block delta (revised 2026-12-09)",
                  "anchors": f"P{LOW_PERCENTILE:g}->{LOW_SCORE}, P{HIGH_PERCENTILE:g}->{HIGH_SCORE}, uncapped",
                  "economy_gate": ECONOMY_GATE})


def metrics_from_runs(run_dirs: list[str | Path], *, seed: int = DEFAULT_SEED,
                      boot: int = DEFAULT_BOOT) -> MetricsBundle:
    from .analyzer import analyze
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for d in run_dirs:
        bundle = analyze(d)
        for r in bundle.agent_markets:
            rows.append(r)
        ids = {r["run_id"] for r in bundle.agent_markets}
        if ids & seen:
            raise MetricsError(f"duplicate run_id across run dirs: {sorted(ids & seen)}")
        seen |= ids
    return compute_metrics(rows, seed=seed, boot=boot)


# ---------------------------------------------------------------------------- markdown ----
def _f(x: Any, d: int = 3) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def summary_markdown(b: MetricsBundle) -> str:
    L = ["# Round 1 結果摘要", "",
         f"設定：seed={b.settings.get('seed')}、bootstrap={b.settings.get('boot')}、"
         f"**主判定＝同 block 內的 raw 美元差**（seller profit／buyer surplus，每市場美元；2026-12-09 修訂）："
         f"|Δ| ≥ ${DOLLAR_THRESHOLD:g} 且 95% CI 不含 0。錨點分數差（官方尺度，門檻 {EFFECT_THRESHOLD}）"
         f"只作參考，不參與判定。錨點：{b.settings.get('anchors')}。", "",
         "## 已驗證的事實", ""]
    L += ["### 錨點", "", "| role | economy | TA 數 | P10 raw | P80 raw |", "|---|---|---|---|---|"]
    for a in b.anchors:
        L.append(f"| {a['role']} | {a['economy']} | {a['tas']} | {_f(a['low_raw'], 2)} | "
                 f"{_f(a['high_raw'], 2)} |")
    L += ["", "### 各 variant（主指標＝replica 平均錨點分數）", "",
          "| role | variant | replicas | agent-market 數 | 錨點分數 | 相對 TA 差 | "
          "best-of-replicas（向上偏誤，僅供參考） | raw SD |", "|---|---|---|---|---|---|---|---|"]
    for v in b.variants:
        L.append(f"| {v['role']} | {v['variant']} | {v['replicas']} | {v['agent_markets']} | "
                 f"{_f(v['anchor_score_mean'])} | {_f(v['rel_ta_diff_mean'], 2)} | "
                 f"{_f(v['anchor_score_best_of_replicas'])} | {_f(v['raw_sd_agent_market'], 2)} |")
    L += ["", "### 成對比較", "",
          "| role | 比較 | blocks | Δ（美元／市場） | 95% CI（美元） | 判定（美元） | "
          f"錨點分數 Δ（參考） | 錨點 95% CI（參考） | 所需 economy 數（偵測 ${DOLLAR_THRESHOLD:g}） | gate |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for p in b.paired:
        ci = "-" if p["ci_low_usd"] is None else f"[{_f(p['ci_low_usd'], 2)}, {_f(p['ci_high_usd'], 2)}]"
        aci = "-" if p["ci_low"] is None else f"[{_f(p['ci_low'])}, {_f(p['ci_high'])}]"
        verdict = "有效果(%s)" % p["direction"] if p["verdict"] == "effect" else "無法區分"
        L.append(f"| {p['role']} | {p['formula']} | {p['blocks_usd']} | {_f(p['delta_usd'], 2)} | {ci} | "
                 f"{verdict} | {_f(p['delta'])} | {aci} | "
                 f"{p['required_economies'] if p['required_economies'] else '-'} | {p['gate']} |")
    L += ["", "## 可能的解釋（未驗證的假說）", ""]
    ex = []
    pm = {(p["role"], p["comparison"]): p for p in b.paired}
    for role in sorted({p["role"] for p in b.paired}):
        g = lambda n: pm.get((role, n))
        b10, b20, inter = g("B1-B0"), g("B2-B0"), g("interaction")
        if b10 and b10["verdict"] == "effect" and b10["direction"] == "positive" and \
                b20 and b20["verdict"] != "effect":
            ex.append(f"- {role}：B1 > B0 而 B2 ≈ B0 → 可能瓶頸是策略知識而非官方資料（EXPERIMENT_PLAN 8.3；需 B3 與失敗分類佐證）。")
        if b20 and b20["verdict"] == "effect" and b20["direction"] == "negative":
            ex.append(f"- {role}：B2 < B0 → 可能是分布落差有害（8.3），需檢查 F1 格式失敗是否上升。")
        if inter and inter["verdict"] == "effect" and inter["direction"] == "negative":
            ex.append(f"- {role}：交互作用為負 → 可能 SFT 沖淡 persona（8.3）。")
    if not ex:
        ex.append(f"- 目前沒有任何比較同時達到 |Δ| ≥ ${DOLLAR_THRESHOLD:g} 且 CI 不含 0，故沒有可提出的因果性解釋；"
                  "「無法區分」不等於「沒有效果」。")
    L += ex
    L += ["- 錨點只由 3 位 TA 決定，錨點分數的尺度本身有雜訊；相對 TA 差可作交叉檢查。",
          "- 同市場內各 variant 互相競爭，成對差含對手效應（不是獨立樣本）。", "",
          "## 尚未回答的問題", ""]
    oq = []
    for p in b.paired:
        if p["gate"] == "report_to_user":
            oq.append(f"- {p['role']} {p['formula']}：估計需 {p['required_economies']} 個 economy（> {ECONOMY_GATE}），"
                      "依 AGENTS.md #6 須先回報使用者，不自動加跑。")
        if p["verdict"] == "indistinguishable" and p["blocks"] < 2:
            oq.append(f"- {p['role']} {p['formula']}：可用 block 少於 2，無法估 CI。")
        if p["delta"] is None and p["delta_usd"] is not None:
            oq.append(f"- {p['role']} {p['formula']}：錨點無法計算（錨點重合），只有美元判定；錨點分數差為參考欄位且缺值。")
    if len({a["economy"] for a in b.anchors}) < 2:
        oq.append("- 只有 1 個 economy：economy 間變異（sd_economy）以 block SD 近似，偏樂觀。")
    oq += ["- 差異的原因（格式、策略、定價）需要 analyzer 的失敗分類與 transcript 才能回答。",
           "- best-of-replicas 與主指標的差距反映的是 replica 變異，非真實能力。",
           "- 勝出組在「單一 variant + TA」市場是否仍成立（M5 確認）。", ""]
    L += oq
    L += ["## 可貼入 tracker 的列", "",
          "| role | 比較 | Δ（美元） | 95% CI（美元） | 判定 |", "|---|---|---|---|---|"]
    for p in b.paired:
        ci = "-" if p["ci_low_usd"] is None else f"[{_f(p['ci_low_usd'], 2)}, {_f(p['ci_high_usd'], 2)}]"
        L.append(f"| {p['role']} | {p['formula']} | {_f(p['delta_usd'], 2)} | {ci} | {p['verdict']} |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adlresearch.metrics",
                                 description="Round 1 metrics and result export")
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--boot", type=int, default=DEFAULT_BOOT)
    a = ap.parse_args(argv)
    try:
        b = metrics_from_runs(a.run_dirs, seed=a.seed, boot=a.boot)
        out = b.write(a.out)
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"{len(b.rows)} agent-markets, {len(b.paired)} comparisons -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
