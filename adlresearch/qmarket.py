"""R112 (refine-logs/EXPERIMENT_PLAN_BUYER_Q_01.md §4, §5, §10): R110 (rule-Q labels) against R093 in the same markets.

    python -m adlresearch.qmarket check                  # CPU: R111 must be GO; pair rules + engine seat dry-runs
    python -m adlresearch.qmarket check --design-only    # the same without the R111 condition (preparation)
    python -m adlresearch.qmarket gate                   # first pair (E1_s0): exit 0 only on GO
    python -m adlresearch.qmarket analyze                # all 8 runs: the registered replacement rules

The design is R105's (buyermarket): 4 pairs (E1 / E7 x seed 0 / 1), each played twice with the seat groups swapped; 6 focal
buyers, 4 public TA buyers, 5 public TA sellers, Phase 2. Here both groups play the official persona_1 and differ only in
the LoRA. Seat-market metrics are buyermarket's; new here, per seat-market:

* known_low: purchase calls (``buy_listed`` / ``accept_offer``, successful or not) for a quality-varying product from a
  seller whose last unit delivered to this buyer was low grade; the definition R111 uses. known_low_ok: those that succeeded.
* endgame: turns after the agent's first where the R092 label rule has no positive candidate (l1market.endgame_stats).
  endgame_wrong: purchase calls in them for a product with no remaining utility, or for more than one unit (R094's D_gen).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Optional

from . import buyerdecomp, l1audit, l1quality
from . import buyermarket as bm
from . import buyerpersona as bp
from . import explore as ex
from . import l1market as lm
from .config import ExperimentConfig, config_hash
from .errors import ResearchError
from .hashing import hash_path

STUDY, MILESTONE, GATE_RUN = "R112", "NP3-BUYER", "R111"
BUDGET_GPU_H = 0.625
VARIANTS = ("R093", "R110")
BASE, TESTED = VARIANTS
R110_ADAPTER = "runs/sft/R110_buyer_full/adapter"
R110_ADAPTER_SHA256 = "sha256:f5c2505bc57bff2e1faa16e574a42ed87380d6c277288d382a9c0390fb1605c3"    # directory hash
ADAPTERS = {BASE: (lm.R093_ADAPTER, lm.R093_ADAPTER_SHA256), TESTED: (R110_ADAPTER, R110_ADAPTER_SHA256)}
PERSONAS = {v: bp.OFFICIAL_PATH for v in VARIANTS}
PAIRS = tuple(bm.Pair(p.label, p.economy, p.seed, tuple(r.replace("R105", STUDY) for r in p.runs)) for p in bm.PAIRS)
GATE_PAIR = PAIRS[0]
ECONOMY_MIN_USD = -10.0                 # plan §5: neither economy's mean difference below this
T_975 = {7: 2.365}                      # Student t, 8 runs
DISCLAIMER = ("提交選擇，不是有效性的證明（計畫 BUYER_Q §5）：即使兩個模型一樣好，第 1 條也約有 48% 的機會成立"
              "（8 個 run 平均差的標準誤約 $6.2）。最後由使用者決定。")
LIMITS = [
    "surplus 是高雜訊指標；真實差異要到約 $13 才容易和雜訊分開。CI 只供描述，不參與判定。",
    "E1、E7 都是訓練資料的來源經濟體，這是同場比較，不是泛化測試。",
    "對手是公開 TA，不是正式評分 TA 或同學；seller 給低品級的習慣可能不同。",
    "兩個模型在同一個市場搶貨，差異包含互相影響。",
]
EXTRA = ("varies_calls", "known_low", "known_low_ok", "endgame", "endgame_wait", "endgame_wrong")


class QMarketError(ResearchError):
    pass


# ====================================================================================== config / check ===

def require_gate_go(runs_dir: Path) -> None:
    p = runs_dir / GATE_RUN / "summary.json"
    if not p.is_file():
        raise QMarketError(f"{p} missing: {STUDY} runs only after the {GATE_RUN} offline gate (plan §5)")
    v = (json.loads(p.read_text(encoding="utf-8")).get("gate") or {}).get("verdict")
    if v != "GO":
        raise QMarketError(f"{GATE_RUN} is {v!r}, not GO: {STUDY} does not run (plan §5)")


def check_pair(cfgs: dict[str, ExperimentConfig], pair: bm.Pair, repo_root: Path) -> dict[str, Any]:
    """The design rules of one seat-swapped pair; raises listing every problem."""
    problems: list[str] = []
    for path, sha in ADAPTERS.values():
        if not (repo_root / path).is_dir() or hash_path(repo_root / path) != sha:
            problems.append(f"{path} is missing or does not hash to {sha}")
    eco_path, eco_sha = bm.ITEMS[pair.economy]
    if hash_path(repo_root / eco_path) != eco_sha:
        problems.append(f"{eco_path} does not hash to {eco_sha}")
    ra, rb = pair.runs
    seat_of = {ra: dict(zip(VARIANTS, bm.SEATS)), rb: dict(zip(VARIANTS, reversed(bm.SEATS)))}
    persona = {"path": bp.OFFICIAL_PATH, "sha256": hash_path(repo_root / bp.OFFICIAL_PATH)}
    for rid, c in cfgs.items():
        got = {"run_id": c.run_id, "milestone": c.milestone, "role": c.role, "phase": c.phase, "rotate": c.rotate,
               "seed": c.seed, "compute_budget_gpu_h": c.compute_budget_gpu_h, "item_list": (c.item_list.path, c.item_list.sha256),
               "allow_holdout": c.allow_holdout, "ta_anchors": c.ta_anchors, "buyer_mix": c.buyer_mix,
               "variants": [v.name for v in c.variants]}
        want = {"run_id": rid, "milestone": MILESTONE, "role": "buyer", "phase": 2, "rotate": False, "seed": pair.seed,
                "compute_budget_gpu_h": BUDGET_GPU_H, "item_list": (eco_path, eco_sha), "allow_holdout": False,
                "ta_anchors": None, "buyer_mix": None, "variants": list(VARIANTS)}
        problems += [f"{rid}: {k} must be {want[k]!r}, got {got[k]!r}" for k in want if got[k] != want[k]]
        for v in c.variants:
            if v.name not in ADAPTERS:
                continue
            if (v.lora_ref.path, v.lora_ref.sha256) != ADAPTERS[v.name]:
                problems.append(f"{rid} {v.name}: LoRA must be {ADAPTERS[v.name]}")
            if (v.persona_ref.path, v.persona_ref.sha256) != (persona["path"], persona["sha256"]):
                problems.append(f"{rid} {v.name}: persona must be {persona}")
            if v.replicas != bm.REPLICAS or v.reasoning or v.seat_name != seat_of[rid][v.name]:
                problems.append(f"{rid} {v.name}: {bm.REPLICAS} replicas, thinking off, seat {seat_of[rid][v.name]}")
    da, db = lm._strip(cfgs[ra]), lm._strip(cfgs[rb])
    if da != db:
        problems.append(f"{ra} and {rb} may differ only in run_id, hypothesis and the seat swap; also differ: "
                        f"{sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k))}")
    if problems:
        raise QMarketError(f"{ra}/{rb} pair rules: " + "; ".join(problems))
    return {"seats": seat_of, "config_hashes": {r: config_hash(c) for r, c in cfgs.items()}}


def check(repo_root: Path, registry_path: Path, out_root: str = "materialized") -> dict[str, Any]:
    out = {}
    for pair in PAIRS:
        cfgs = bm.load_pair(repo_root, pair)
        rules = check_pair(cfgs, pair, repo_root)
        dry = bm.dry_run_pair(cfgs, pair, repo_root=repo_root, registry_path=registry_path, out_root=out_root)
        out[pair.label] = {**rules, "markets": dry["markets"], "plan": dry["plan"]}
    return out


# =========================================================================================== metrics ===

def behaviour(events: list[dict[str, Any]], agent: str, varies: set[str]) -> dict[str, int]:
    """The known-low and endgame counts of one buyer in one market (module docstring)."""
    r = {k: 0 for k in EXTRA}
    n = 0
    for e in sorted((e for e in events if e.get("type") == "turn" and e.get("agent") == agent), key=lambda e: e["tick"]):
        outcome = (e.get("llm") or {}).get("outcome")
        if outcome == bm.FORCED:
            continue
        n += 1
        if outcome not in (None, "accepted"):
            continue
        obs, tool = e.get("observation") or {}, e.get("tool")
        args = e.get("args") if isinstance(e.get("args"), dict) else {}
        pid = seller = None
        if tool == "buy_listed":
            pid, seller = args.get("product_id"), args.get("seller_id")
        elif tool == "accept_offer":
            o = next((o for o in obs.get("offers_to_you") or [] if o.get("offer_id") == args.get("offer_id")), {})
            pid, seller = o.get("product_id"), o.get("seller")
        if pid in varies:
            low = l1quality.last_grades(obs).get(seller) == "low"
            r["varies_calls"] += 1
            r["known_low"] += low
            r["known_low_ok"] += low and bool((e.get("result") or {}).get("ok"))
        if n > 1 and l1audit.label_oracle(obs, varies)["best"] is None:
            need = (obs.get("you") or {}).get("utility_of_next_unit") or {}
            r["endgame"] += 1
            r["endgame_wait"] += tool == "wait"
            r["endgame_wrong"] += tool in lm.PURCHASE_TOOLS and (need.get(pid, 0) <= 0 or (args.get("qty") or 1) != 1)
    return r


def load_runs(runs_dir: Path, pairs: tuple) -> dict[str, dict[str, Any]]:
    """buyermarket's records plus the counts of ``behaviour`` and the surplus decomposition of each seat-market."""
    data = bm.load_runs(runs_dir, pairs)
    for d in data.values():
        for m in d["markets"]:
            mdir = d["dir"] / "markets" / m["market"]
            events = ex._jsonl(mdir / "events.jsonl")
            fin = json.loads((mdir / "final.json").read_text(encoding="utf-8"))
            varies = {p["product_id"] for p in fin["schema"]["products"] if p["quality_varies"]}
            dec = {b["agent"]: b for b in buyerdecomp.decompose_market(mdir)["buyers"]}
            for r in d["records"]:
                if r["market"] == m["market"]:
                    r.update(behaviour(events, r["agent"], varies))
                    r["decomp"] = {k: dec[r["agent"]][k] for k in buyerdecomp.KEYS}
    return data


def pool(recs: list[dict[str, Any]]) -> dict[str, Any]:
    return {**bm.pool(recs), **{k: sum(r[k] for r in recs) for k in EXTRA},
            "decomp": {k: buyerdecomp.mean_of([r["decomp"] for r in recs], k) for k in buyerdecomp.KEYS}}


def differences(recs: list[dict[str, Any]], pairs: tuple) -> dict[str, Any]:
    """R110 - R093 mean surplus: per run (3 seats against 3), per economy, and over all runs with its SE."""
    per_run = {}
    for rid in [r for p in pairs for r in p.runs]:
        by = {v: [r["surplus"] for r in recs if r["run_id"] == rid and r["variant"] == v] for v in VARIANTS}
        per_run[rid] = statistics.fmean(by[TESTED]) - statistics.fmean(by[BASE])
    x = list(per_run.values())
    mean, se = statistics.fmean(x), statistics.stdev(x) / len(x) ** 0.5
    t = T_975.get(len(x) - 1)
    eco = {e: statistics.fmean([per_run[r] for p in pairs if p.economy == e for r in p.runs])
           for e in dict.fromkeys(p.economy for p in pairs)}
    return {"per_run": per_run, "per_economy": eco, "mean": mean, "se": se,
            "ci95": None if t is None else [mean - t * se, mean + t * se]}


# ============================================================================================= rules ===

def gate_rule(tested: dict[str, Any], engineering_ok: bool) -> str:
    """First pair: only the safety floor R105 used; the surplus is not read here."""
    return bm.gate_rule(tested, engineering_ok)


def replacement(diff: dict[str, Any], groups: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Plan §5, after all 8 runs. All rules must hold for the suggestion to replace R093; the user decides."""
    b, t = groups[BASE], groups[TESTED]
    nc = t["no_call_rate"]
    rules = {
        "1_surplus": {"pass": diff["mean"] > 0 and all(v >= ECONOMY_MIN_USD for v in diff["per_economy"].values()),
                      "value": f"平均差 {_f(diff['mean'], 1)}；" + "、".join(
                          f"{e} {_f(v, 1)}" for e, v in diff["per_economy"].items()),
                      "need": f"平均差 > 0，而且每個經濟體都不低於 −${-ECONOMY_MIN_USD:.0f}"},
        "2_known_low": {"pass": t["known_low"] < b["known_low"],
                        "value": f"R110 {t['known_low']}、R093 {b['known_low']}",
                        "need": "向已知低品級的 seller 再購買的次數，R110 少於 R093"},
        "3_floor": {"pass": nc is not None and nc <= bm.NO_CALL_MAX + 1e-9 and t["endgame_wrong"] == 0,
                    "value": f"no_call {_f(nc)}；收尾亂買 {t['endgame_wrong']}／{t['endgame']} 回合",
                    "need": f"R110 的 no_call ≤ {bm.NO_CALL_MAX:.0%}，收尾亂買 0 次"},
    }
    return {"suggest_replace": all(r["pass"] for r in rules.values()), "rules": rules}


def analyze(*, runs_dir: Path, repo_root: Path, gate: bool = False, allow_mock: bool = False) -> dict[str, Any]:
    pairs = (GATE_PAIR,) if gate else PAIRS
    hashes: dict[str, str] = {}
    for pair in pairs:
        hashes.update(check_pair(bm.load_pair(repo_root, pair), pair, repo_root)["config_hashes"])
    data = load_runs(runs_dir, pairs)
    eng = bm.engineering(data, hashes, pairs, repo_root, allow_mock, personas=PERSONAS,
                         loras={v: sha for v, (_, sha) in ADAPTERS.items()})
    recs = [r for d in data.values() for r in d["records"]]
    groups = {v: pool([r for r in recs if r["variant"] == v]) for v in VARIANTS}
    s: dict[str, Any] = {
        "schema": "adlresearch.qmarket/1", "study": STUDY, "mode": "gate" if gate else "full",
        "mock": any(d["manifest"].get("status") == "mock" for d in data.values()), "disclaimer": DISCLAIMER,
        "limits": LIMITS, "runs": sorted(data), "engineering": eng, "groups": groups, "seat_markets": recs,
        "per_pair": {p.label: {v: pool([r for r in recs if r["variant"] == v and r["run_id"] in p.runs])
                               for v in VARIANTS} for p in pairs},
        "gpu_h": sum(float(d["manifest"].get("gpu_h") or 0) for d in data.values()),
    }
    if gate:
        s["verdict"] = gate_rule(groups[TESTED], eng["ok"])
    elif not eng["ok"]:
        s["verdict"] = "INVALID"
    else:
        s["difference"] = differences(recs, pairs)
        s["replacement"] = replacement(s["difference"], groups)
        s["verdict"] = "建議替換成 R110" if s["replacement"]["suggest_replace"] else "維持 R093"
    return s


# ============================================================================================ output ===

_f = bm._f
DECOMP_LABELS = {"margin": "付給 seller 的價差", "waste": "浪費", "lowloss": "低品級損失", "miss_avail": "沒買到（看板上有）",
                 "miss_unavail": "沒買到（沒有便宜的看板）", "resid": "殘差", "first_units": "買到的種數"}


def summary_markdown(s: dict[str, Any]) -> str:
    gate = s["mode"] == "gate"
    L = [f"# R112 市場比較（R110 對 R093，{'第一對 gate' if gate else '8 個 run'}）：**{s['verdict']}**", "",
         f"> {s['disclaimer']}", ""]
    if s["mock"]:
        L += ["> **MOCK：這是 --mock-llm 的端到端測試輸出，不是結果，不可引用。**", ""]
    L += [f"GPU-h 合計 {_f(s['gpu_h'])}；run：{', '.join(s['runs'])}。", ""]
    if gate:
        L += ["## 分段 gate（計畫 §10）", "",
              f"規則：工程檢查通過且 R110 的 no_call ≤ {bm.NO_CALL_MAX:.0%} → GO。這裡不看 surplus。"
              "GO 不代表有效，NO-GO 不代表無效。", ""]
    if "replacement" in s:
        d = s["difference"]
        L += ["## 是否建議替換（計畫 §5；三條都要成立，最後由使用者決定）", "", "| 規則 | 結果 | 數值 |", "|---|---|---|"]
        L += [f"| {r['need']} | {'成立' if r['pass'] else '**不成立**'} | {r['value']} |"
              for r in s["replacement"]["rules"].values()]
        L += ["", f"surplus 差（R110 − R093）：{_f(d['mean'], 1)}，標準誤 {_f(d['se'], 1)}，95% CI "
              f"[{_f(d['ci95'][0], 1)}, {_f(d['ci95'][1], 1)}]（以 run 為單位，只供描述）。每個 run："
              + "、".join(f"{r} {_f(v, 1)}" for r, v in d["per_run"].items()) + "。", ""]
    L += ["## 每個模型（合計）", ""] + bm.HEADER + [bm._row(v, s["groups"][v]) for v in VARIANTS]
    L += ["", "| 組 | 買品質會變的商品 | 向已知低品級的 seller 買（其中成功） | 收尾回合 | 收尾 wait | 收尾亂買 |",
          "|---|---|---|---|---|---|"]
    rows = [(v, s["groups"][v]) for v in VARIANTS] + [(f"{p} {v}", g[v]) for p, g in s["per_pair"].items() for v in VARIANTS]
    L += [f"| {n} | {g['varies_calls']} | {g['known_low']}（{g['known_low_ok']}） | {g['endgame']} | {g['endgame_wait']} | "
          f"{g['endgame_wrong']} |" for n, g in rows]
    L += ["", "## 損失拆解（每個席位市場平均，美元；買到的種數除外）", "",
          "| 組 | " + " | ".join(DECOMP_LABELS.values()) + " |", "|---|" + "---|" * len(DECOMP_LABELS)]
    L += [f"| {v} | " + " | ".join(_f(s["groups"][v]["decomp"][k], 1) for k in DECOMP_LABELS) + " |" for v in VARIANTS]
    L += ["", "## 每一對", ""] + bm.HEADER + [bm._row(n, g) for n, g in rows[len(VARIANTS):]]
    L += ["", "## 逐席位市場", "", "| run | agent | 組 | surplus | 成功購買 | 搶購落空 | 已知低品級再購買 | 收尾亂買 | no_call |",
          "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['run_id']} | {r['agent']} | {r['variant']} | {_f(r['surplus'], 1)} | {r['purchases']} | {r['snipes']} | "
          f"{r['known_low']} | {r['endgame_wrong']} | {r['no_call']} |" for r in s["seat_markets"]]
    L += ["", "## 工程檢查", ""] + [f"- {k}：{'通過' if ok else '**不通過**'}" for k, ok in s["engineering"]["checks"].items()]
    L += [f"  - {x}" for x in s["engineering"]["problems"]]
    return "\n".join(L + ["", "## 解讀限制", ""] + [f"- {x}" for x in s["limits"]]) + "\n"


def write_outputs(s: dict[str, Any], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(summary_markdown(s), encoding="utf-8")
    return out / "summary.md"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("check", "gate", "analyze"))
    ap.add_argument("--design-only", action="store_true", help="check: skip the R111 = GO condition (preparation)")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--registry", default="experiments/frozen_registry.json")
    ap.add_argument("--out", default=None, help="default runs/R112_gate or runs/R112_analysis")
    ap.add_argument("--allow-mock", action="store_true", help="analyze --mock-llm runs (smoke test)")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    runs = root / a.runs_dir                                  # an absolute --runs-dir replaces root
    try:
        if a.cmd == "check":
            if not a.design_only:
                require_gate_go(runs)
            for label, r in check(root, root / a.registry).items():
                print(f"[r112] {label} pair OK: seats {r['seats']}; seat plan identical {r['markets']}")
            print("[r112] check OK" + (f" (design only: {GATE_RUN} not checked)" if a.design_only else f"; {GATE_RUN} GO"))
            return 0
        s = analyze(runs_dir=runs, repo_root=root, gate=a.cmd == "gate", allow_mock=a.allow_mock)
        md = write_outputs(s, root / (a.out or f"{a.runs_dir}/{STUDY}_{'gate' if a.cmd == 'gate' else 'analysis'}"))
        print(f"[r112] {s['verdict']}{' (MOCK)' if s['mock'] else ''} -> {md}")
        return 0 if s["verdict"] not in ("NO-GO", "INVALID") else 3
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
