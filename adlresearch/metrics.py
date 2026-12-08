"""Round 1 metrics and result export (ticket 05).

Turns the analyzer's agent-market table into decision numbers:
anchor score (official formula, uncapped), relative-to-TA raw difference, best-of-replicas
(flagged as upward-biased), paired differences with a market-level block bootstrap, the
pre-registered decision rule, an SD / required-economies estimate, and a fixed-schema export.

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
* Decision rule (EXPERIMENT_PLAN 3.6): effect iff |delta| >= 0.10 and the CI (closed interval)
  excludes 0; otherwise "indistinguishable". Direction is reported (negative effects count,
  because 8.3 plans for B2 < B0).
* Required economies to detect 0.10: n = ceil((z_{.975}+z_{.8})^2 * sigma_econ^2 / 0.10^2),
  sigma_econ = SD of economy-level deltas when >= 2 economies exist, otherwise
  sigma_block / sqrt(blocks per economy) (optimistic: ignores shared-anchor noise).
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

SCHEMA_VERSION = "1"
LOW_PERCENTILE, LOW_SCORE = 10.0, 0.15
HIGH_PERCENTILE, HIGH_SCORE = 80.0, 0.85
EFFECT_THRESHOLD = 0.10
Z_ALPHA, Z_BETA = 1.959964, 0.841621           # two-sided 5%, power 80%
ECONOMY_GATE = 3                                # > 3 economies needed -> report to the user
DEFAULT_SEED, DEFAULT_BOOT = 20260101, 2000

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
                  "sd_economy", "sd_basis", "required_economies", "gate"]

SCHEMA_MD = """# Round 1 result export schema (version %s)

Files written by `python -m adlresearch.metrics RUN_DIR... --out DIR`:

| file | one row per | columns |
|---|---|---|
| `agent_market_scores.csv` | agent x market | %s |
| `anchors.csv` / `.json` | role x economy | %s |
| `variant_summary.csv` / `.json` | role x variant | %s |
| `paired_comparisons.csv` / `.json` | role x comparison | %s |
| `results.json` | whole export | `schema_version`, `settings`, `anchors`, `variants`, `paired`, `rows` |
| `result_summary.md` | - | three sections: facts / possible explanations / open questions, plus tracker rows |

Missing values: CSV `missing`, JSON `null`. Floats rounded to 6 digits. `economy` is `run_id:repeat`.
`verdict` is `effect` or `indistinguishable`; `direction` is `positive`/`negative`/`none`;
`gate` is `ok`, `report_to_user` (more than %d economies needed) or `unknown`.
`best_of_replicas_biased` is always `true`: the best-of-replicas score is a reference, never the primary metric.
""" % (SCHEMA_VERSION, ", ".join(ROW_COLUMNS), ", ".join(ANCHOR_COLUMNS),
       ", ".join(VARIANT_COLUMNS), ", ".join(PAIRED_COLUMNS), ECONOMY_GATE)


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
           threshold: float = EFFECT_THRESHOLD) -> dict[str, str]:
    """Pre-registered rule: effect iff |delta| >= threshold and the closed CI excludes 0."""
    if delta is None or ci_low is None or ci_high is None:
        return {"verdict": "indistinguishable", "direction": "none",
                "reason": "not estimable (too few blocks or variant missing)"}
    big = round(abs(delta), 12) >= threshold - 1e-12
    excl = ci_low > 0 or ci_high < 0
    if big and excl:
        return {"verdict": "effect", "direction": "positive" if delta > 0 else "negative",
                "reason": "|delta| >= %.2f and CI excludes 0" % threshold}
    why = []
    if not big:
        why.append("|delta| < %.2f" % threshold)
    if not excl:
        why.append("CI contains 0")
    return {"verdict": "indistinguishable", "direction": "none", "reason": " and ".join(why)}


def required_economies(sd_econ: float) -> int:
    return max(1, math.ceil((Z_ALPHA + Z_BETA) ** 2 * sd_econ ** 2 / EFFECT_THRESHOLD ** 2))


def _block_values(rows: list[dict[str, Any]], role: str) -> dict[tuple, dict[str, float]]:
    acc: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["role"] == role and r["owner"] != "ta" and r["anchor_score"] is not None:
            acc[_block(r)][r["variant"]].append(r["anchor_score"])
    return {b: {v: st.mean(xs) for v, xs in per.items()} for b, per in acc.items()}


def paired_comparisons(rows: list[dict[str, Any]], *, seed: int = DEFAULT_SEED,
                       boot: int = DEFAULT_BOOT) -> list[dict[str, Any]]:
    out = []
    for role in sorted({r["role"] for r in rows if r["owner"] != "ta"}):
        blocks = _block_values(rows, role)
        for name, (plus, minus) in COMPARISONS.items():
            need = set(plus) | set(minus)
            usable = sorted(b for b, per in blocks.items() if need <= set(per))
            if name == "interaction":
                f = lambda p: p["B3"] - p["B2"] - (p["B1"] - p["B0"])
                formula = "(B3-B2)-(B1-B0)"
            else:
                f = lambda p, a=plus[0], b=minus[0]: p[a] - p[b]
                formula = f"{plus[0]}-{minus[0]}"
            deltas = [f(blocks[b]) for b in usable]
            row: dict[str, Any] = {"role": role, "comparison": name, "formula": formula,
                                   "blocks": len(usable),
                                   "economies": len({b[0] for b in usable}), "boot": boot,
                                   "seed": seed, "delta": None, "ci_low": None, "ci_high": None,
                                   "sd_block": None, "sd_economy": None, "sd_basis": None,
                                   "required_economies": None, "gate": "unknown"}
            if deltas:
                row["delta"] = st.mean(deltas)
            if len(deltas) >= 2:
                row["ci_low"], row["ci_high"] = bootstrap_ci(
                    deltas, boot=boot, seed=f"{seed}:{role}:{name}")
                row["sd_block"] = st.stdev(deltas)
                by_eco: dict[str, list[float]] = defaultdict(list)
                for b, d in zip(usable, deltas):
                    by_eco[b[0]].append(d)
                if len(by_eco) >= 2:
                    row["sd_economy"] = st.stdev([st.mean(v) for v in by_eco.values()])
                    row["sd_basis"] = "economy_sd"
                else:
                    row["sd_economy"] = row["sd_block"] / math.sqrt(len(deltas))
                    row["sd_basis"] = "block_sd/sqrt(blocks_per_economy)"
                row["required_economies"] = required_economies(row["sd_economy"])
                row["gate"] = "ok" if row["required_economies"] <= ECONOMY_GATE else "report_to_user"
            row.update(decide(row["delta"], row["ci_low"], row["ci_high"]))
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

    def results(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "settings": self.settings,
                "anchors": self.anchors, "variants": self.variants, "paired": self.paired,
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
        settings={"seed": seed, "boot": boot, "effect_threshold": EFFECT_THRESHOLD,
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
         f"判定規則 |Δ| ≥ {EFFECT_THRESHOLD} 且 95% CI 不含 0。錨點：{b.settings.get('anchors')}。", "",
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
          "| role | 比較 | blocks | Δ | 95% CI | 判定 | 所需 economy 數 | gate |",
          "|---|---|---|---|---|---|---|---|"]
    for p in b.paired:
        ci = "-" if p["ci_low"] is None else f"[{_f(p['ci_low'])}, {_f(p['ci_high'])}]"
        verdict = "有效果(%s)" % p["direction"] if p["verdict"] == "effect" else "無法區分"
        L.append(f"| {p['role']} | {p['formula']} | {p['blocks']} | {_f(p['delta'])} | {ci} | "
                 f"{verdict} | {p['required_economies'] if p['required_economies'] else '-'} | {p['gate']} |")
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
        ex.append("- 目前沒有任何比較同時達到 |Δ| ≥ 0.10 且 CI 不含 0，故沒有可提出的因果性解釋；"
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
    if len({a["economy"] for a in b.anchors}) < 2:
        oq.append("- 只有 1 個 economy：economy 間變異（sd_economy）以 block SD 近似，偏樂觀。")
    oq += ["- 差異的原因（格式、策略、定價）需要 analyzer 的失敗分類與 transcript 才能回答。",
           "- best-of-replicas 與主指標的差距反映的是 replica 變異，非真實能力。",
           "- 勝出組在「單一 variant + TA」市場是否仍成立（M5 確認）。", ""]
    L += oq
    L += ["## 可貼入 tracker 的列", "",
          "| role | 比較 | Δ | 95% CI | 判定 |", "|---|---|---|---|---|"]
    for p in b.paired:
        ci = "-" if p["ci_low"] is None else f"[{_f(p['ci_low'])}, {_f(p['ci_high'])}]"
        L.append(f"| {p['role']} | {p['formula']} | {_f(p['delta'])} | {ci} | {p['verdict']} |")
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
