"""R105 (NEXT_PHASE_04 plan §3.4 / §3.7, ticket 12): buyer persona pilot. Run it as
``python -m adlresearch.l1market check|analyze --study R105 [--gate]``; the existing l1market studies ("L1 LoRA vs B0
LoRA") are not touched: here both groups play the *same* R093 LoRA and differ only in the persona.

Design: 4 pairs (E1 seed 0, E1 seed 1, E7 seed 0, E7 seed 1), each played twice with the seat groups swapped (8 runs).
6 focal buyer seats on R093: 3 B-base (official persona_1), 3 B-S (``personas/np_bp_s.md``); the other 4 buyers and all
sellers are public TA. Phase 2.

Metric definitions (per seat-market = one buyer in one market; NEXT_PHASE_BUYER_GAP_01.md and buyergap.turn_use):

* surplus: (gained utility + cash - budget) of ``final.json``, dollars.
* purchases: ``buy_listed`` / ``accept_offer`` calls that succeeded.
* snipes (搶購落空): a ``buy_listed`` that failed with ``no_stock`` although the board in that turn's observation showed
  the row with at least the requested quantity, i.e. the stock was bought away between the observation and the call.
  Split by the stock the row showed: 1 / 2-3 / 4 or more.
* empty-board turns: turns whose observation had no board row with stock. ``waits_nothing``: waits with nothing worth
  buying on the board (buyergap's ``waits_empty``: no in-stock, affordable, positive-net row of a product not yet bought).
* stock-1 share: of the ``buy_listed`` calls (successful or not) whose row is on the observed board, the share whose row
  showed exactly 1 unit. This is the behaviour B-S's extra sentence is about.
* no_call: decisions (turns that reached the model) without a tool call; forced waits and infrastructure failures are
  not decisions.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from . import buyerpersona as bp
from . import explore as ex
from . import l1market as lm
from .config import ExperimentConfig, config_hash, load_config
from .hashing import hash_path

STUDY = "R105"
MILESTONE = "NP2-BUYER"
BUDGET_GPU_H = 0.625
E7_PATH = "scenarios/generated/items_E7.json"
E7_SHA256 = "sha256:01b43c24183b54a66647eff490a9639a7a0f9a2447025b64cf35ba1354f47212"
VARIANTS = ("B-base", "B-S")
BASE, TESTED = VARIANTS
PERSONAS = {BASE: bp.OFFICIAL_PATH, TESTED: f"{bp.PERSONA_DIR}/{bp.BS_FILE}"}
SEATS = lm.SEATS
REPLICAS = 3
STUDENTS = len(VARIANTS) * REPLICAS
N_BUYERS, N_SELLERS = 10, 5
TURNS = 30                               # 5 rounds x 6 turns per buyer
NO_CALL_MAX = lm.NO_CALL_MAX             # 0.20, the M4 gate floor
INFRA_MAX = lm.INFRA_MAX
FORCED = "round_budget_used"


@dataclass(frozen=True)
class Pair:
    label: str
    economy: str
    seed: int
    runs: tuple


PAIRS = (Pair("E1_s0", "E1", 0, ("R105a", "R105b")), Pair("E1_s1", "E1", 1, ("R105c", "R105d")),
         Pair("E7_s0", "E7", 0, ("R105e", "R105f")), Pair("E7_s1", "E7", 1, ("R105g", "R105h")))
GATE_PAIR = PAIRS[0]
ITEMS = {"E1": (lm.E1_PATH, lm.E1_SHA256), "E7": (E7_PATH, E7_SHA256)}
DISCLAIMER = ("描述性 pilot（計畫 04 §3.4）：同一個 R093 LoRA、兩種 persona；E1、E7 都是 R093 訓練時看過的經濟體，"
              "這是同場成對比較，不是泛化測試。分段 gate 只決定要不要繼續花 GPU：GO 不代表有效，NO-GO 不代表無效。")
LIMITS = [
    "每種 persona 在 8 個 run 合計 24 個席位市場；surplus 是高雜訊指標，不做檢定。",
    "R093 是用官方 persona 訓練與測試的，可能不理會 B-S 多出來的那一句（看「庫存 1 的比例」是否不同）。",
    "對手是公開 TA，不是正式評分 TA 或同學。",
    "搶購落空只算 buy_listed；accept_offer 的失敗不在內。",
]


class BuyerMarketError(lm.L1MarketError):
    pass


def config_path(run_id: str) -> str:
    return f"experiments/{run_id}_l1_market.yaml"


def pair_of(run_id: str) -> Pair:
    return next(p for p in PAIRS if run_id in p.runs)


def load_pair(repo_root: Path, pair: Pair) -> dict[str, ExperimentConfig]:
    return {rid: load_config(repo_root / config_path(rid)) for rid in pair.runs}


# ====================================================================================== config / check ===

def check_pair(cfgs: dict[str, ExperimentConfig], pair: Pair, repo_root: Path,
               registry_path: Optional[Path] = None) -> dict[str, Any]:
    """The design rules of one seat-swapped pair; raises listing every problem."""
    from .registry import FrozenRegistry
    reg = FrozenRegistry(registry_path or repo_root / "experiments/frozen_registry.json", base_dir=repo_root)
    eco_path, eco_sha = ITEMS[pair.economy]
    bs_path = PERSONAS[TESTED]
    entry = reg.entries.get(bp.BS_REGISTRY_NAME)
    if entry is None:
        raise BuyerMarketError(
            f"{STUDY}: persona {bp.BS_REGISTRY_NAME} ({bs_path}) is not in experiments/frozen_registry.json yet; it is "
            "registered only after the user has approved its text (python -m adlresearch.buyerpersona register)")
    if entry["kind"] != "persona" or entry["path"] != bs_path or entry["sha256"] != hash_path(repo_root / bs_path):
        raise BuyerMarketError(f"{STUDY}: {bs_path} is not frozen as {bp.BS_REGISTRY_NAME} with its current hash")
    adapter, sha = lm.R093_ADAPTER, lm.R093_ADAPTER_SHA256
    if not (repo_root / adapter).is_dir() or hash_path(repo_root / adapter) != sha:
        raise BuyerMarketError(f"{STUDY}: {adapter} is missing or does not hash to {sha}")
    problems: list[str] = []
    seats: dict[str, dict[str, str]] = {}
    for rid, cfg in cfgs.items():
        if (cfg.run_id, cfg.milestone) != (rid, MILESTONE):
            problems.append(f"{rid}: run_id / milestone must be {rid} / {MILESTONE}, got {cfg.run_id} / {cfg.milestone}")
        if (cfg.role, cfg.phase, cfg.rotate, cfg.seed) != ("buyer", 2, False, pair.seed):
            problems.append(f"{rid}: must be buyer, phase 2, rotate false, seed {pair.seed}")
        if cfg.compute_budget_gpu_h != BUDGET_GPU_H:
            problems.append(f"{rid}: compute_budget_gpu_h must be {BUDGET_GPU_H}")
        if cfg.item_list.path != eco_path or cfg.item_list.sha256 != eco_sha or hash_path(repo_root / eco_path) != eco_sha:
            problems.append(f"{rid}: item list must be {pair.economy} {eco_path} pinned {eco_sha}")
        if cfg.allow_holdout or cfg.ta_anchors is not None or cfg.buyer_mix is not None:
            problems.append(f"{rid}: allow_holdout false, ta_anchors and buyer_mix unset")
        by = {v.name: v for v in cfg.variants}
        if sorted(by) != sorted(VARIANTS) or len(cfg.variants) != len(VARIANTS):
            problems.append(f"{rid}: variants must be {list(VARIANTS)}, got {[v.name for v in cfg.variants]}")
            continue
        for name, v in by.items():
            if v.replicas != REPLICAS or v.reasoning:
                problems.append(f"{rid} {name}: {REPLICAS} replicas, thinking off")
            if v.lora_ref.path != adapter or v.lora_ref.sha256 != sha:
                problems.append(f"{rid} {name}: LoRA must be {adapter} pinned {sha}")
            pfile = PERSONAS[name]
            if v.persona_ref.path != pfile or v.persona_ref.sha256 != hash_path(repo_root / pfile):
                problems.append(f"{rid} {name}: persona must be {pfile} pinned by its hash")
        seats[rid] = {n: by[n].seat_name or n for n in VARIANTS}
        if sorted(seats[rid].values()) != sorted(SEATS):
            problems.append(f"{rid}: seat groups must be {list(SEATS)}, got {seats[rid]}")
    ra, rb = pair.runs
    if not problems:
        if seats[ra][BASE] != "SA":
            problems.append(f"{ra} must seat {BASE} on SA, got {seats[ra]}")
        if (seats[ra][BASE], seats[ra][TESTED]) != (seats[rb][TESTED], seats[rb][BASE]):
            problems.append(f"seat groups are not swapped: {seats}")
        da, db = lm._strip(cfgs[ra]), lm._strip(cfgs[rb])
        if da != db:
            diff = sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k))
            problems.append(f"{ra} and {rb} may differ only in run_id, hypothesis and the seat swap; also differ: {diff}")
    if problems:
        raise BuyerMarketError(f"{ra}/{rb} pair rules: " + "; ".join(problems))
    return {"seats": seats, "config_hashes": {r: config_hash(c) for r, c in cfgs.items()}}


def dry_run_pair(cfgs: dict[str, ExperimentConfig], pair: Pair, *, repo_root: Path, registry_path: Path,
                 out_root: str = "materialized") -> dict[str, Any]:
    """Materialize both configs and read the engine's ``--mock-llm --dry-run`` plan (CPU): one market, identical."""
    from . import materialize as mz
    from .budget import BudgetLedger
    from .launch import check_launch
    from .registry import FrozenRegistry
    reg = FrozenRegistry(registry_path, base_dir=repo_root)
    eco_path, eco_sha = ITEMS[pair.economy]
    found = reg.find(eco_path)
    if found is not None and (found[1]["holdout"] or found[1]["sha256"] != eco_sha):
        raise BuyerMarketError(f"{eco_path} is registered as holdout or with another hash")
    plans = {}
    for rid, cfg in cfgs.items():
        plan = check_launch(cfg, ledger=BudgetLedger(repo_root / "tmp" / "l1market_no_runs"), registry=reg,
                            base_dir=repo_root)
        m = mz.materialize(cfg, plan, repo_root=repo_root, out_root=out_root)
        r = mz._engine(m, ["--dry-run"])
        if r.returncode != 0:
            raise BuyerMarketError(f"{rid}: engine dry-run failed: {r.stderr.strip()[-400:]}")
        mz.check_seats(m, r.stdout, mz.expected_seats(m, students=STUDENTS))
        plans[rid] = mz.parse_plan(r.stdout)
    same = ex.compare_plans(plans)
    if len(same["markets"]) != 1:
        raise BuyerMarketError(f"expected 1 market per run, got {same['markets']}")
    return {**same, "plan": plans[pair.runs[0]]}


def check(repo_root: Path, registry_path: Optional[Path] = None, out_root: str = "materialized",
          pairs: tuple = PAIRS) -> dict[str, Any]:
    reg = registry_path or repo_root / "experiments/frozen_registry.json"
    out = {}
    for pair in pairs:
        cfgs = load_pair(repo_root, pair)
        rules = check_pair(cfgs, pair, repo_root, reg)
        dry = dry_run_pair(cfgs, pair, repo_root=repo_root, registry_path=reg, out_root=out_root)
        out[pair.label] = {**rules, "markets": dry["markets"], "plan": dry["plan"]}
    return out


# =========================================================================================== metrics ===

def _stock_bucket(n: int) -> str:
    return "1" if n == 1 else ("2-3" if n <= 3 else "4+")


def seat_market(events: list[dict[str, Any]], agent: str, buyer: dict[str, Any], values: dict[str, int]
                ) -> dict[str, Any]:
    """One buyer in one market. ``buyer`` is its ``final.json`` entry (cents), ``values`` {product: value in cents}."""
    r: dict[str, Any] = {"turns": 0, "decisions": 0, "forced": 0, "infra": 0, "no_call": 0, "purchases": 0,
                         "buy_listed": 0, "snipes": 0, "snipe_stock": {"1": 0, "2-3": 0, "4+": 0},
                         "empty_board_turns": 0, "waits_nothing": 0, "rows_chosen": 0, "rows_stock_1": 0}
    owned: set[str] = set()
    for e in sorted((e for e in events if e.get("type") == "turn" and e.get("agent") == agent),
                    key=lambda e: e["tick"]):
        r["turns"] += 1
        llm = e.get("llm") or {}
        outcome = llm.get("outcome")
        forced = outcome == FORCED
        infra = outcome not in (None, "accepted") and not forced
        r["forced"] += forced
        r["infra"] += infra
        obs = e.get("observation") or {}
        board = [l for l in obs.get("board") or [] if (l.get("in_stock") or 0) > 0]
        r["empty_board_turns"] += not board
        tool = e.get("tool")
        if not forced and not infra:
            r["decisions"] += 1
            r["no_call"] += not tool
        res = e.get("result") if isinstance(e.get("result"), dict) else {}
        args = e.get("args") if isinstance(e.get("args"), dict) else {}
        cash = (obs.get("you") or {}).get("cash") or 0
        if tool == "wait" and not forced:
            r["waits_nothing"] += not any(l["product_id"] not in owned and round(l["price"] * 100) < values[l["product_id"]]
                                          and l["price"] <= cash for l in board)
        if tool not in lm.PURCHASE_TOOLS:
            continue
        ok = bool(res.get("ok"))
        pid = args.get("product_id")
        if tool == "accept_offer":
            offer = next((o for o in obs.get("offers_to_you") or [] if o.get("offer_id") == args.get("offer_id")), None)
            pid = offer.get("product_id") if offer else None
        else:
            r["buy_listed"] += 1
            row = next((l for l in board if (l.get("seller"), l.get("product_id")) == (args.get("seller_id"), pid)), None)
            if row is not None:
                shown = int(row["in_stock"])
                r["rows_chosen"] += 1
                r["rows_stock_1"] += shown == 1
                qty = args.get("qty") or 1
                if not ok and res.get("error") == "no_stock" and (not isinstance(qty, int) or qty <= shown):
                    r["snipes"] += 1
                    r["snipe_stock"][_stock_bucket(shown)] += 1
        if ok:
            r["purchases"] += 1
            if pid is not None:
                owned.add(pid)
    r["surplus"] = (buyer["gained_utility"] + buyer["cash"] - buyer["budget"]) / 100
    return r


def _rate(num: float, den: float) -> Optional[float]:
    return num / den if den else None


def pool(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """One persona's seat-markets: counts are sums, surplus is the mean per seat-market, shares are ratios of sums."""
    s = lambda k: sum(r[k] for r in recs)
    d = s("decisions")
    return {"seat_markets": len(recs), "surplus_mean": _rate(s("surplus"), len(recs)), "purchases": s("purchases"),
            "buy_listed": s("buy_listed"), "snipes": s("snipes"),
            "snipe_stock": {k: sum(r["snipe_stock"][k] for r in recs) for k in ("1", "2-3", "4+")},
            "empty_board_turns": s("empty_board_turns"), "waits_nothing": s("waits_nothing"), "decisions": d,
            "no_call": s("no_call"), "no_call_rate": _rate(s("no_call"), d),
            "rows_chosen": s("rows_chosen"), "rows_stock_1": s("rows_stock_1"),
            "stock_1_share": _rate(s("rows_stock_1"), s("rows_chosen"))}


def load_runs(runs_dir: Path, pairs: tuple) -> dict[str, dict[str, Any]]:
    """Per run: the manifest, the seat-markets of the 6 focal buyers and what the engineering checks need."""
    out = {}
    for pair in pairs:
        for rid in pair.runs:
            rdir = runs_dir / rid
            if not (rdir / "manifest.json").is_file():
                raise BuyerMarketError(f"{rid}: no manifest in {rdir}")
            mf = json.loads((rdir / "manifest.json").read_text(encoding="utf-8"))
            mdirs = sorted(p for p in (rdir / "markets").iterdir() if p.is_dir() and (p / "scores.json").is_file()) \
                if (rdir / "markets").is_dir() else []
            recs, markets = [], []
            for m in mdirs:
                agents = ex._jsonl(m / "agents.jsonl")
                events = ex._jsonl(m / "events.jsonl")
                fin = json.loads((m / "final.json").read_text(encoding="utf-8"))
                values = {p["product_id"]: round(p["utility"][0] * 100) for p in fin["schema"]["products"]}
                buyers = {b["id"]: b for b in fin["buyers"]}
                markets.append({"market": m.name, "agents": agents})
                for aid in sorted(buyers):
                    v = lm.variant_of(aid, mf)
                    if v:
                        recs.append({"run_id": rid, "market": m.name, "agent": aid, "variant": v,
                                     **seat_market(events, aid, buyers[aid], values)})
            out[rid] = {"manifest": mf, "records": recs, "markets": markets, "dir": rdir}
    return out


def engineering(data: dict[str, dict[str, Any]], hashes: dict[str, str], pairs: tuple, repo_root: Path,
                allow_mock: bool, personas: Optional[dict[str, str]] = None,
                loras: Optional[dict[str, str]] = None) -> dict[str, Any]:
    """``personas`` {variant: persona file} and ``loras`` {variant: adapter hash}; default: R105's two personas on R093."""
    from .diag import extract_persona
    personas = personas or PERSONAS
    loras = loras or {v: lm.R093_ADAPTER_SHA256 for v in personas}
    base, tested = personas
    ptext = {v: (repo_root / f).read_text(encoding="utf-8").strip() for v, f in personas.items()}
    phash = {v: hash_path(repo_root / f) for v, f in personas.items()}
    checks = {k: True for k in ("status_ok", "one_market", "seats_6_focal_4_ta_buyers_5_ta_sellers",
                                "turns_30_per_focal_seat", "persona_hash_verified", "lora_hash_verified",
                                "persona_in_system_prompts", "infra_below_1pct", "config_hash_matches",
                                "seat_plans_identical", "seat_groups_swapped", "one_commit")}
    bad: list[str] = []

    def fail(k: str, why: str) -> None:
        checks[k] = False
        bad.append(f"{k}: {why}")

    commits = set()
    for rid, d in data.items():
        mf, recs = d["manifest"], d["records"]
        if not (mf.get("status") == "completed" or (allow_mock and mf.get("status") == "mock")):
            fail("status_ok", f"{rid} is {mf.get('status')}")
        if len(d["markets"]) != 1:
            fail("one_market", f"{rid} has {len(d['markets'])} finished markets")
        commits.add(mf.get("git_commit"))
        if mf.get("config_hash") != hashes[rid]:
            fail("config_hash_matches", rid)
        focal = mf.get("agents") or []
        if sorted(a["variant"] for a in focal) != sorted(tuple(personas) * REPLICAS) or \
                any(a["persona_hash"] != phash.get(a["variant"]) for a in focal):
            fail("persona_hash_verified", rid)
        if not focal or any(a["lora_hash"] != loras.get(a["variant"]) for a in focal):
            fail("lora_hash_verified", rid)
        for m in d["markets"]:
            buyers = [a for a in m["agents"] if a.get("role") == "buyer"]
            sellers = [a for a in m["agents"] if a.get("role") == "seller"]
            mine = [a for a in buyers if lm.variant_of(a["agent"], mf)]
            ta = [a for a in buyers if a["agent"].startswith(ex.TA_PREFIX)]
            if (len(mine), len(ta), len(buyers), len(sellers)) != (STUDENTS, N_BUYERS - STUDENTS, N_BUYERS, N_SELLERS) \
                    or not all(a["agent"].startswith(ex.TA_PREFIX) for a in sellers):
                fail("seats_6_focal_4_ta_buyers_5_ta_sellers", f"{rid}/{m['market']}")
            for a in mine:
                v = lm.variant_of(a["agent"], mf)
                if a.get("controller") == "mock":
                    continue        # the mock engine writes no prompts; status_ok refuses mock runs outside tests
                if not a.get("system_prompt") or extract_persona(a["system_prompt"]) != ptext[v]:
                    fail("persona_in_system_prompts", f"{rid}/{a['agent']}")
        if len(recs) != STUDENTS or any(r["turns"] != TURNS for r in recs):
            fail("turns_30_per_focal_seat", f"{rid}: {[r['turns'] for r in recs]}")
        infra = _rate(sum(r["infra"] for r in recs), sum(r["turns"] for r in recs))
        if infra is None or infra >= INFRA_MAX:
            fail("infra_below_1pct", f"{rid}: {infra}")
    for pair in pairs:
        ra, rb = pair.runs
        plan = {rid: [(p["market"], list(p["sellers"]), list(p["buyers"])) for p in ex.plan_of_run(data[rid]["dir"])]
                for rid in pair.runs}
        if plan[ra] != plan[rb]:
            fail("seat_plans_identical", pair.label)
        seat = {rid: {a["owner"]: a["variant"] for a in data[rid]["manifest"].get("agents") or []} for rid in pair.runs}
        swap = {base: tested, tested: base}
        if sorted(seat[ra]) != sorted(seat[rb]) or any(seat[ra].get(o) != swap.get(v) for o, v in seat[rb].items()):
            fail("seat_groups_swapped", pair.label)
    if len(commits) != 1 or None in commits or "" in commits:
        fail("one_commit", str(sorted(map(str, commits))))
    return {"checks": checks, "ok": all(checks.values()), "problems": bad[:20]}


def gate_rule(tested: dict[str, Any], engineering_ok: bool) -> str:
    """Plan 04 §3.7, first pair: GO when B-S's no_call <= 20% and the engineering checks pass."""
    if not engineering_ok:
        return "INVALID"
    return "GO" if tested["no_call_rate"] is not None and tested["no_call_rate"] <= NO_CALL_MAX + 1e-9 else "NO-GO"


def usage_reading(groups: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Plan 04 §3.4, all 8 runs: does B-S have fewer snipes than B-base, and a mean surplus not below it?"""
    b, s = groups[BASE], groups[TESTED]
    fewer = s["snipes"] < b["snipes"]
    not_lower = s["surplus_mean"] >= b["surplus_mean"] - 1e-9
    return {"snipes": {BASE: b["snipes"], TESTED: s["snipes"]}, "fewer_snipes": fewer,
            "surplus_mean": {BASE: b["surplus_mean"], TESTED: s["surplus_mean"]}, "surplus_not_lower": not_lower,
            "both": fewer and not_lower}


def analyze(*, runs_dir: Path, repo_root: Path, gate: bool = False, allow_mock: bool = False,
            registry_path: Optional[Path] = None) -> dict[str, Any]:
    pairs = (GATE_PAIR,) if gate else PAIRS
    hashes: dict[str, str] = {}
    for pair in pairs:
        hashes.update(check_pair(load_pair(repo_root, pair), pair, repo_root, registry_path)["config_hashes"])
    data = load_runs(runs_dir, pairs)
    eng = engineering(data, hashes, pairs, repo_root, allow_mock)
    recs = [r for d in data.values() for r in d["records"]]
    groups = {v: pool([r for r in recs if r["variant"] == v]) for v in VARIANTS}
    s: dict[str, Any] = {
        "schema": "adlresearch.buyermarket/1", "study": STUDY, "mode": "gate" if gate else "full",
        "mock": any(d["manifest"].get("status") == "mock" for d in data.values()), "disclaimer": DISCLAIMER,
        "limits": LIMITS, "runs": sorted(data), "engineering": eng, "groups": groups, "seat_markets": recs,
        "per_pair": {p.label: {v: pool([r for r in recs if r["variant"] == v and r["run_id"] in p.runs])
                               for v in VARIANTS} for p in pairs},
        "gpu_h": sum(float(d["manifest"].get("gpu_h") or 0) for d in data.values()),
    }
    if gate:
        s["verdict"] = gate_rule(groups[TESTED], eng["ok"])
    else:
        s["verdict"] = "描述（8 個 run）" if eng["ok"] else "INVALID"
        s["usage_reading"] = usage_reading(groups) if recs else None
    return s


# ============================================================================================ output ===

def _f(x: Any, nd: int = 3) -> str:
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _row(name: str, g: dict[str, Any]) -> str:
    st = g["snipe_stock"]
    return (f"| {name} | {g['seat_markets']} | {_f(g['surplus_mean'], 1)} | {g['purchases']} | {g['snipes']} | "
            f"{st['1']}／{st['2-3']}／{st['4+']} | {g['empty_board_turns']} | {g['waits_nothing']} | "
            f"{_f(g['no_call_rate'])} | {_f(g['stock_1_share'])}（{g['rows_stock_1']}／{g['rows_chosen']}） |")


HEADER = ["| 組 | 席位市場 | surplus 平均 | 成功購買 | 搶購落空 | 落空列顯示庫存 1／2–3／4+ | 空看板回合 | wait（沒得買） | "
          "no_call | 購買時目標列庫存為 1 的比例 |", "|---|---|---|---|---|---|---|---|---|---|"]


def summary_markdown(s: dict[str, Any]) -> str:
    L = [f"# R105 buyer persona pilot（{'第一對 gate' if s['mode'] == 'gate' else '8 個 run'}）：**{s['verdict']}**", "",
         f"> {s['disclaimer']}", ""]
    if s.get("mock"):
        L += ["> **MOCK：這是 --mock-llm 的端到端測試輸出，不是結果，不可引用。**", ""]
    L += [f"GPU-h 合計 {_f(s['gpu_h'])}；run：{', '.join(s['runs'])}。", ""]
    if s["mode"] == "gate":
        L += ["## 分段 gate（計畫 04 §3.7）", "",
              f"規則：第一對（{'、'.join(GATE_PAIR.runs)}）的工程檢查通過且 B-S 的 no_call ≤ {NO_CALL_MAX:.0%} → GO；"
              "no_call 超過 → NO-GO（停下回報）；工程問題 → INVALID（修好重跑）。GO 不代表有效，NO-GO 不代表無效。", "",
              f"- B-S no_call：{_f(s['groups'][TESTED]['no_call_rate'])}（{s['groups'][TESTED]['decisions']} 次決策）", ""]
    L += ["## 每種 persona（合計）", ""] + HEADER + [_row(v, s["groups"][v]) for v in VARIANTS]
    L += ["", "## 每一對", ""] + HEADER + [_row(f"{p} {v}", g[v]) for p, g in s["per_pair"].items() for v in VARIANTS]
    L += ["", "## 逐席位市場", "",
          "| run | agent | 組 | surplus | 成功購買 | 搶購落空 | 落空庫存 1／2–3／4+ | 空看板 | no_call | 庫存 1 列／選的列 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["seat_markets"]:
        st = r["snipe_stock"]
        L.append(f"| {r['run_id']} | {r['agent']} | {r['variant']} | {_f(r['surplus'], 1)} | {r['purchases']} | {r['snipes']} | "
                 f"{st['1']}／{st['2-3']}／{st['4+']} | {r['empty_board_turns']} | {r['no_call']} | "
                 f"{r['rows_stock_1']}／{r['rows_chosen']} |")
    u = s.get("usage_reading")
    if u:
        yes = lambda b: "是" if b else "**否**"
        L += ["", "## 用途判讀（計畫 04 §3.4；只列數字與是否符合）", ""]
        if not s["engineering"]["ok"]:
            L += ["> 工程檢查不通過，以下數字不能用來判讀。", ""]
        L += [f"| 指標（8 個 run 合計） | {BASE} | {TESTED} | 符合 |", "|---|---|---|---|",
              f"| 搶購落空次數（B-S 低於 B-base） | {u['snipes'][BASE]} | {u['snipes'][TESTED]} | {yes(u['fewer_snipes'])} |",
              f"| 平均 surplus（B-S 不低於 B-base） | {_f(u['surplus_mean'][BASE], 2)} | {_f(u['surplus_mean'][TESTED], 2)} | "
              f"{yes(u['surplus_not_lower'])} |", "", f"兩項都符合：{yes(u['both'])}。"]
    L += ["", "## 工程檢查", ""] + [f"- {k}：{'通過' if ok else '**不通過**'}" for k, ok in s["engineering"]["checks"].items()]
    L += [f"  - {x}" for x in s["engineering"]["problems"]]
    L += ["", "## 解讀限制", ""] + [f"- {x}" for x in s["limits"]]
    return "\n".join(L) + "\n"


def write_outputs(s: dict[str, Any], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(summary_markdown(s), encoding="utf-8")
    return out / "summary.md"


def cli(cmd: str, *, repo_root: Path, runs_dir: Path, registry_path: Path, gate: bool, allow_mock: bool,
        out: Optional[str]) -> int:
    if cmd == "check":
        for label, r in check(repo_root, registry_path).items():
            print(f"[r105] {label} pair OK: seats {r['seats']}; seat plan identical {r['markets']}; "
                  f"buyers {r['plan'][0]['buyers']}")
        return 0
    s = analyze(runs_dir=runs_dir, repo_root=repo_root, gate=gate, allow_mock=allow_mock, registry_path=registry_path)
    p = Path(out or f"runs/{STUDY}_{'gate' if gate else 'analysis'}")
    md = write_outputs(s, p if p.is_absolute() else repo_root / p)
    print(f"[r105] {s['verdict']}{' (MOCK)' if s['mock'] else ''} -> {md}")
    return 0
