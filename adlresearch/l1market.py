"""R085 / R087 (LoRA L1): market validation with a symmetric seat swap (EXPERIMENT_PLAN_LORA_L1.md §7.5, ticket 06;
R087 = the same design on E5 and E6, refine-logs/L1_PRE_FREEZE_PRIORITIES.md §2, ticket 08).

Descriptive; staged gate: none (2 markets; surplus is a high-noise metric, B0 replica SD about $114). R085a and
R085b are one market configuration (seed, item list E4, seat ids, TA opponents) played twice; only the seat group
of the 3 L1 and the 3 B0 buyers is swapped. The only rule is the floor: L1 no_call <= 20% (M4 gate), else L1 is
not deliverable. Nothing here is a surplus claim.

    python -m adlresearch.l1market check                       # CPU: pair rules + seat dry-runs of R085a/b
    python -m adlresearch.l1market analyze --out runs/R085_analysis
    python -m adlresearch.l1market check --study R087          # the two pairs R087a/b (E5) and R087c/d (E6)
    python -m adlresearch.l1market analyze --study R087        # -> runs/R087_analysis
    python -m adlresearch.l1market make-r088 --adapter-sha <dir sha256>   # write R088a-f from R085a/b, R087a-d
    python -m adlresearch.l1market check --study R088          # needs runs/R089 G-1 GO (plan §7.7)
    python -m adlresearch.l1market analyze --study R088        # + per run vs the matching R083 run
    python -m adlresearch.l1market make-r093 --adapter-sha <dir sha256>   # write R093a/b from R088e/f (plan §7.8)
    python -m adlresearch.l1market check --study R093          # needs runs/R094 G-1 GO (plan §7.8)
    python -m adlresearch.l1market analyze --study R093        # + per run vs R088e/f, endgame behaviour
    python -m adlresearch.l1market check --study R095          # NEXT_PHASE_01 §1: R093 on E1 (milestone NP-CAL)
    python -m adlresearch.l1market analyze --study R095        # + the buyer surplus decomposition (buyerdecomp)
    python -m adlresearch.l1market check --study R105          # NEXT_PHASE_04: one LoRA (R093), two personas (buyermarket)
    python -m adlresearch.l1market analyze --study R105 --gate # first pair; without --gate all 8 runs
    python -m adlresearch.l1market analyze --runs-dir tmp/r085_mock --allow-mock --out tmp/r085_mock/analysis

Definitions are reused, never redefined: per-decision V, D, R, R_excl_dup, W, N, no_call and the action taken come
from ``explore.extract_turns`` (diag §11.3, diag_ctx §11.6.5); M_dup, M_miss and the final surplus from
``analyzer`` (§4.2); the grade from the engine's own ``standings.json`` (official TA-anchor line, one market).
New here (D2): no_stock rate, longest consecutive no_stock streak and successful purchase rate per agent-market,
and the live-market stale-copy (§14.5 rule applied to the history the engine showed). New for R087: the no_stock
breakdown of refine-logs/L1_PRE_FREEZE_PRIORITIES.md §1 (race = the listing was on the board with stock and was
bought earlier in the same tick; absent / showed 0 = a model error; repeat = the same listing failed before).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import yaml

from .config import ExperimentConfig, config_hash, load_config
from .errors import ResearchError
from .hashing import hash_path
from . import buyerdecomp
from . import explore as ex

VARIANTS = ("L1", "B0")
SEATS = ("SA", "SB")
E1_PATH = "scenarios/public/items_example.json"
E1_SHA256 = "sha256:9b3cdca437c97b2f673659d6cbfcb3dd7a4214b06de91daedb428aa7d958eb3c"
E4_NAME, E4_SEED, E4_PATH = "E4", 104, "scenarios/generated/items_E4.json"
E4_SHA256 = "sha256:41db4e87a67c474679ea685043e36689029ba007d7f093945a21d93b1504965f"
# economy -> (itemgen seed, path, pinned sha256); all registered holdout false, market evaluation only
ECONOMIES = {
    "E4": (E4_SEED, E4_PATH, E4_SHA256),
    "E5": (105, "scenarios/generated/items_E5.json",
           "sha256:457c6e57591cef1da6db80c1cec9184c7fbe786be87d7d10f205acd45ec27a11"),
    "E6": (106, "scenarios/generated/items_E6.json",
           "sha256:4c0e15ca13315f64f4110a40b56eba5dc3bfb5808fdc601b45998d7cedd24ba2"),
}
# E1 = the public example economy: not itemgen, not in the frozen registry; pinned by its content hash in the config
UNREGISTERED_ECONOMIES = {"E1": (None, E1_PATH, E1_SHA256)}


def economy_spec(economy: str) -> tuple[Optional[int], str, str]:
    return ECONOMIES[economy] if economy in ECONOMIES else UNREGISTERED_ECONOMIES[economy]
# study -> economy -> (run with L1 on SA, run with L1 on SB)
STUDIES = {
    "R085": {"E4": ("R085a", "R085b")},
    "R087": {"E5": ("R087a", "R087b"), "E6": ("R087c", "R087d")},
    # R088 = G-2 of plan §7.7: the R085 / R087 configs with the L1 seats on the R088 adapter
    "R088": {"E4": ("R088a", "R088b"), "E5": ("R088c", "R088d"), "E6": ("R088e", "R088f")},
    # R093 = the small market of plan §7.8: the E6 pair (R088 wasted most at the endgame there), L1 = R093
    "R093": {"E6": ("R093a", "R093b")},
    # R095 = NEXT_PHASE_01 §1: the R093 pair with the item list swapped to the public E1 (buyer calibration)
    "R095": {"E1": ("R095a", "R095b")},
}
STUDY_MILESTONE = {"R095": "NP-CAL"}        # every other study runs under L1
DECOMP_STUDIES = ("R095",)                  # the buyer surplus decomposition (buyerdecomp) is reported for these
R095_NEXT_STEP_USD = 200.0                  # plan §1.5: the official line's 0.85 point; resource rule, not a claim
R088_BASE = {"R088a": "R085a", "R088b": "R085b", "R088c": "R087a", "R088d": "R087b", "R088e": "R087c",
             "R088f": "R087d"}                # same config but the L1 adapter: the R083 run it is compared with
G1_RUN = "R089"                               # plan §7.7: G-2 only after the G-1 offline gate is GO
R093_BASE = {"R093a": "R088e", "R093b": "R088f"}     # plan §7.8: each R093 run vs the R088 run of the same config
# study -> (run -> base run, analyses holding the base runs, label of the base adapter)
STUDY_BASE = {"R088": (R088_BASE, ("R085", "R087"), "R083"), "R093": (R093_BASE, ("R088",), "R088")}
G1_RUNS = {"R088": G1_RUN, "R093": "R094"}


def study_runs(study: str) -> dict[str, str]:
    return {rid: f"experiments/{rid}_l1_market.yaml" for pair in STUDIES[study].values() for rid in pair}


def economy_of(study: str, run_id: str) -> str:
    return next(e for e, pair in STUDIES[study].items() if run_id in pair)


RUNS = study_runs("R085")
L1_ADAPTER = "runs/sft/R083_buyer_full/adapter"
L1_ADAPTER_SHA256 = "sha256:4ac4791aa79b90110f91a6c6c96103781e4cdc0ce5a4bae3d9cb2de130f6cf9b"   # R084 manifest
R088_ADAPTER = "runs/sft/R088_buyer_full/adapter"
# directory hash of the R088 adapter (as R083's above), pinned after R088 trains; None = not registered yet
R088_ADAPTER_SHA256: Optional[str] = "sha256:60d70743aa6c72839da0a5eee3ee95ff9c4fb73e2bdd4fe52826fbbfabdf2e0e"   # R088 lab adapter dir
B0_ADAPTER = "agents/example_student/buyer/checkpoint"       # identity LoRA (B0), as in every L1 market config
B0_ADAPTER_SHA256 = "sha256:2434a636d5271a625765f47d8c2b70851e68e57e7a7492f8da6af4900d4619c9"
R093_ADAPTER = "runs/sft/R093_buyer_full/adapter"
# directory hash of the R093 adapter, pinned after R093 trains; None = not registered yet (check refuses)
R093_ADAPTER_SHA256: Optional[str] = "sha256:a2a64764d2f4d7df60b43dfd56d3cf2cc6b8961c1b44cf47bf733f23c200418b"   # R093 lab adapter dir
REPLICAS = 3
STUDENTS = len(VARIANTS) * REPLICAS          # 6 focal buyers + 3 TA anchors + 1 TA padding = 10 per market
MARKETS_PER_RUN = 1
NO_CALL_MAX = 0.20                           # plan §7.5 floor (M4 gate)
INFRA_MAX = 0.01
PURCHASE_TOOLS = ("buy_listed", "accept_offer")
DISCLAIMER = ("描述性（計畫 §7.5，分段 gate：無）：2 個市場、席位交換；surplus 是高雜訊指標（B0 複本 SD 約 $114），"
              "不宣稱 L1 的 surplus 效果。唯一的規則是底線：L1 no_call ≤ 20%，否則 L1 不可提交。")
LIMITS = [
    "只有 1 個市場配置（E4、seed 0）跑 2 次；兩次之間的差異同時包含席位與隨機性，沒有 CI。",
    "grade 用這一個市場的 TA 錨點（3 個 TA persona，補位複本併入 p1），錨點本身有雜訊；不是正式成績。",
    "E4 是 itemgen 依 ITEMS.md 規則產生的 economy；正式的 2 個私有 economy 結構未知。",
    "TA 對手是公開 TA，不是正式評分 TA。",
    "stale-copy 只看歷史中模型自己寫的文字；L1 幾乎不輸出文字，所以它的 stale-copy 結構上接近 0，"
    "比較時看「不在效用表的購買」（§11.6.5 分類 5，每組合計）。",
]


DISCLAIMER_R087 = ("描述性（L1_PRE_FREEZE_PRIORITIES §2，分段 gate：無）：2 個新 economy（E5、E6）× 席位交換 = 4 個市場；"
                   "surplus 是高雜訊指標，不宣稱 L1 的 surplus 效果，也不是正式成績。底線同 R085：L1 no_call ≤ 20%。")
LIMITS_R087 = [
    "每個 economy 只有 1 個市場配置（seed 0）跑 2 次；跨 economy 只有 2 個（加上 R085 的 E4 共 3 個），沒有 CI。",
    "grade 用每個市場自己的 TA 錨點，錨點本身有雜訊；不是正式成績。",
    "E5、E6 是 itemgen 依 ITEMS.md 規則產生的 economy；正式的 2 個私有 economy 結構未知。",
    "TA 對手是公開 TA，不是正式評分 TA。",
    "no_stock 分類（搶購／看板上沒有／看板顯示 0／重買）是描述，不是因果。",
]


DISCLAIMER_R088 = ("描述性（計畫 §7.7 G-2，不設 surplus 門檻）：R085、R087 的 6 個市場配置，L1 席位換成 R088；"
                   "跟同一個配置的 R083 run 逐 run 比較。surplus 是高雜訊指標，不宣稱效果，也不是正式成績。"
                   "底線同 R085：R088 no_call ≤ 20%。表中的「L1」= R088。")
LIMITS_R088 = LIMITS_R087 + [
    "R088 與 R083 的比較跨 run（不同時間、同一個配置與 seed）：差異同時包含 adapter 與隨機性。",
    "3 個 R088 複本在同一市場，可能互搶次佳 listing；正式評分時對手是其他學生。",
]
DISCLAIMER_R093 = ("描述性（計畫 §7.8 小型市場，不設 surplus 門檻）：R088e／f 的配置（E6），L1 席位換成 R093；"
                   "跟同一個配置的 R088 run 逐 run 比較收尾行為、no_stock 與 surplus。底線同 R085：R093 no_call ≤ 20%。"
                   "表中的「L1」= R093。")
LIMITS_R093 = [
    "只有 1 個 economy（E6）的 1 個市場配置跑 2 次，沒有 CI；不能推論到其他 economy，完整 6 場另外登記。",
    "R093 與 R088 的比較跨 run（不同時間、同一個配置與 seed）：差異同時包含 adapter 與隨機性。",
    "收尾情境的數量取決於模型自己買得多順，兩個 run 之間不一定一樣多；比的是比例與次數，不是因果。",
    "grade 用這個市場的 TA 錨點，錨點本身有雜訊；不是正式成績。TA 對手是公開 TA，不是正式評分 TA。",
]
DISCLAIMER_R095 = ("描述性（NEXT_PHASE_01 計畫 §1，分段 gate：無）：R093 的配置，item 檔換成公開的 E1，席位交換；"
                   "只描述 R093 在 E1 規模市場的 surplus 與損失拆解，不宣稱效果，也不是正式成績。底線同 R085：R093 no_call ≤ 20%。"
                   "表中的「L1」= R093。")
LIMITS_R095 = [
    "E1 是 R093 訓練資料的來源 economy（context 來自 R011／R045a），所以這不是泛化評估。",
    "對手是公開 TA，不是正式評分 TA；同場有 3 個會重複購買的 B0。",
    "只有 1 個市場配置（seed 0）跑 2 次，沒有 CI；兩次之間的差異同時包含席位與隨機性。",
    "grade 用這個市場的 TA 錨點，錨點本身有雜訊；換算成正式 grade 只是情境估計。",
    "拆解是帳目恆等式（C* − surplus = 付給 seller 的價差 + 浪費 + 低品級損失 + 沒買到 + 殘差），描述用，不是因果。",
]
STUDY_TEXT = {"R085": (DISCLAIMER, LIMITS), "R087": (DISCLAIMER_R087, LIMITS_R087),
              "R088": (DISCLAIMER_R088, LIMITS_R088), "R093": (DISCLAIMER_R093, LIMITS_R093),
              "R095": (DISCLAIMER_R095, LIMITS_R095)}


class L1MarketError(ResearchError):
    pass


def study_adapter(study: str) -> tuple[str, Optional[str]]:
    """The L1 LoRA every config of the study must pin (path, directory sha256)."""
    if study == "R088":
        return R088_ADAPTER, R088_ADAPTER_SHA256
    if study in ("R093", "R095"):
        return R093_ADAPTER, R093_ADAPTER_SHA256
    return L1_ADAPTER, L1_ADAPTER_SHA256


def study_of_pair(economy: str, cfgs: Any) -> Optional[tuple[str, tuple[str, str]]]:
    return next(((st, p) for st, d in STUDIES.items() for e, p in d.items()
                 if e == economy and sorted(p) == sorted(cfgs)), None)


def require_g1_go(runs_dir: Path, study: str = "R088") -> dict[str, Any]:
    """plan §7.7 / §7.8: the R088 (R093) market runs start only after R089 (R094), the G-1 gate, said GO."""
    g1 = G1_RUNS[study]
    p = runs_dir / g1 / "summary.json"
    if not p.is_file():
        raise L1MarketError(f"{p} missing: run the G-1 offline gate ({g1}) first (plan §7.7 / §7.8)")
    v = (json.loads(p.read_text(encoding="utf-8")).get("gate") or {}).get("verdict")
    if v != "GO":
        raise L1MarketError(f"G-1 ({g1}) is {v!r}, not GO: the {study} market does not run (plan §7.7 / §7.8)")
    return {"g1": v}


def make_r088_configs(repo_root: Path, adapter_sha: str) -> dict[str, Path]:
    """Write experiments/R088{a..f}_l1_market.yaml from their R085 / R087 base configs (plan §7.7)."""
    return make_study_configs(repo_root, adapter_sha, "R088")


def make_r093_configs(repo_root: Path, adapter_sha: str) -> dict[str, Path]:
    """Write experiments/R093{a,b}_l1_market.yaml from R088e / R088f (plan §7.8)."""
    return make_study_configs(repo_root, adapter_sha, "R093")


_STUDY_HEADER = {
    "R088": ("# R088 G-2 (LoRA L1, plan EXPERIMENT_PLAN_LORA_L1.md §7.7, ticket 09): {base} with the L1 seats on the\n"
             "# R088 relabel adapter ({eco}). Descriptive; runs only after the R089 G-1 gate is GO\n"
             "# (python -m adlresearch.l1market check --study R088). Adapter at {adapter}.\n"),
    "R093": ("# R093 small market (LoRA L1, plan EXPERIMENT_PLAN_LORA_L1.md §7.8, ticket 10): {base} with the L1 seats\n"
             "# on the R093 DAgger adapter ({eco}). Descriptive; runs only after the R094 G-1 gate is GO\n"
             "# (python -m adlresearch.l1market check --study R093). Adapter at {adapter}.\n"),
}


def make_study_configs(repo_root: Path, adapter_sha: str, study: str) -> dict[str, Path]:
    """Each run's config = its base config with the header comment rewritten, the base pair's run ids -> the new
    pair's (run_id, baseline / success text), the base adapter's label -> the new one (adapter path, hypothesis /
    variables text) and the L1 adapter's pinned directory hash replaced. Nothing else changes (check_pair)."""
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", adapter_sha):
        raise L1MarketError(f"adapter sha must be sha256:<64 hex>, got {adapter_sha!r}")
    base_of, _, base_label = STUDY_BASE[study]
    old_adapter, old_sha = (L1_ADAPTER, L1_ADAPTER_SHA256) if base_label == "R083" else study_adapter(base_label)
    if old_sha is None:
        raise L1MarketError(f"{base_label}: its adapter hash is not registered")
    out = {}
    for rid, base in base_of.items():
        text = (repo_root / f"experiments/{base}_l1_market.yaml").read_text(encoding="utf-8")
        head, body = text.split("run_id:", 1)
        if body.count(old_sha) != 1 or body.count(old_adapter) != 1:
            raise L1MarketError(f"{base}: expected exactly one {base_label} adapter path / hash")
        body = body.replace(old_sha, adapter_sha)
        for b, r in base_of.items():            # every run id of the base pair -> the new pair (run_id, texts)
            body = body.replace(r, b)
        body = body.replace(base_label, study)
        eco = economy_of(study, rid)
        hdr = (_STUDY_HEADER[study].format(base=base, eco=eco, adapter=study_adapter(study)[0]) +
               f"#   python -m adlresearch.materialize experiments/{rid}_l1_market.yaml --expect-students 6 --real\n")
        path = repo_root / f"experiments/{rid}_l1_market.yaml"
        path.write_text(hdr + "run_id:" + body, encoding="utf-8", newline="\n")
        out[rid] = path
    return out


# ======================================================================================= pair rules ===

def _seat(v) -> str:
    return v.seat_name or v.name


def check_pair(cfgs: dict[str, ExperimentConfig], economy: str = E4_NAME) -> dict[str, Any]:
    """The rules of one seat-swapped pair (plan §7.5); raises L1MarketError listing every problem."""
    problems: list[str] = []
    found = study_of_pair(economy, cfgs)
    if found is None:
        raise L1MarketError(f"no registered pair on {economy} is {sorted(cfgs)} (STUDIES)")
    study, pair = found
    ra, rb = pair
    adapter, adapter_sha = study_adapter(study)
    if adapter_sha is None:
        raise L1MarketError(f"{study}: the L1 adapter hash is not registered yet (R088_ADAPTER_SHA256)")
    _, eco_path, eco_sha = economy_spec(economy)
    seats: dict[str, dict[str, str]] = {}
    for rid, cfg in cfgs.items():
        if cfg.run_id != rid:
            problems.append(f"{rid}: config run_id is {cfg.run_id}")
        ms = STUDY_MILESTONE.get(study, "L1")
        if cfg.milestone != ms or cfg.role != "buyer" or cfg.phase != 2 or cfg.rotate:
            problems.append(f"{rid}: must be milestone {ms}, buyer, phase 2, rotate false")
        if cfg.item_list.path != eco_path or cfg.item_list.sha256 != eco_sha:
            problems.append(f"{rid}: item list must be {economy} {eco_path} pinned {eco_sha}")
        if cfg.allow_holdout:
            problems.append(f"{rid}: allow_holdout must stay false")
        names = [v.name for v in cfg.variants]
        if sorted(names) != sorted(VARIANTS):
            problems.append(f"{rid}: variants must be {list(VARIANTS)}, got {names}")
            continue
        by = {v.name: v for v in cfg.variants}
        if any(v.replicas != REPLICAS for v in cfg.variants):
            problems.append(f"{rid}: every variant needs {REPLICAS} replicas")
        l1 = by["L1"]
        if l1.lora_ref.path != adapter or l1.lora_ref.sha256 != adapter_sha:
            problems.append(f"{rid}: L1 LoRA must be {adapter} pinned {adapter_sha}")
        if l1.persona_ref.model_dump() != by["B0"].persona_ref.model_dump():
            problems.append(f"{rid}: L1 and B0 must play the same persona file")
        seats[rid] = {n: _seat(by[n]) for n in VARIANTS}
        if sorted(seats[rid].values()) != sorted(SEATS):
            problems.append(f"{rid}: seat groups must be {list(SEATS)}, got {seats[rid]}")
    if not problems:
        if seats[ra]["L1"] != "SA":
            problems.append(f"{ra} must seat L1 on SA (STUDIES order), got {seats[ra]}")
        if seats[ra]["L1"] != seats[rb]["B0"] or seats[ra]["B0"] != seats[rb]["L1"]:
            problems.append(f"seat groups are not swapped: {seats}")
        da, db = (_strip(cfgs[r]) for r in (ra, rb))
        if da != db:
            diff = sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k))
            problems.append(f"{ra} and {rb} may differ only in run_id, hypothesis and the seat swap; also differ: {diff}")
    if problems:
        raise L1MarketError(f"{ra}/{rb} pair rules: " + "; ".join(problems))
    return {"ok": True, "seats": seats, "config_hashes": {r: config_hash(c) for r, c in cfgs.items()}}


def _strip(cfg: ExperimentConfig) -> dict[str, Any]:
    d = cfg.model_dump(mode="json")
    for k in ("run_id", "hypothesis"):
        d.pop(k, None)
    d["variants"] = sorted(({k: v for k, v in x.items() if k != "seat_name"} for x in d["variants"]),
                           key=lambda x: x["name"])
    return d


def load_pair(repo_root: Path, runs: Optional[dict[str, str]] = None) -> dict[str, ExperimentConfig]:
    out = {}
    for rid, p in (runs or RUNS).items():
        q = Path(p)
        out[rid] = load_config(q if q.is_absolute() else repo_root / q)
    return out


def dry_run_plans(cfgs: dict[str, ExperimentConfig], *, repo_root: Path, registry_path: Path,
                  out_root: str = "materialized", economy: str = E4_NAME) -> dict[str, Any]:
    """Materialize both configs, read the engine's ``--mock-llm --dry-run`` seat plan (CPU) and require the two
    plans to be identical, with 1 market of 10 buyers and the 6 focal seats."""
    from .budget import BudgetLedger
    from .launch import check_launch
    from . import materialize as mz
    from .registry import FrozenRegistry
    reg = FrozenRegistry(registry_path, base_dir=repo_root)
    _, eco_path, eco_sha = economy_spec(economy)
    found = reg.find(eco_path)
    if economy in UNREGISTERED_ECONOMIES:
        if found is not None or hash_path(repo_root / eco_path) != eco_sha:
            raise L1MarketError(f"{eco_path} must stay unregistered and hash to {eco_sha}")
    elif not found or found[0] != economy or found[1]["holdout"] or found[1]["sha256"] != eco_sha:
        raise L1MarketError(f"{eco_path} must be registered as {economy} (holdout false, {eco_sha})")
    plans, agents = {}, {}
    for rid, cfg in cfgs.items():
        plan = check_launch(cfg, ledger=BudgetLedger(repo_root / "tmp" / "l1market_no_runs"), registry=reg,
                            base_dir=repo_root)
        m = mz.materialize(cfg, plan, repo_root=repo_root, out_root=out_root)
        r = mz._engine(m, ["--dry-run"])
        if r.returncode != 0:
            raise L1MarketError(f"{rid}: engine dry-run failed: {r.stderr.strip()[-400:]}")
        mz.check_seats(m, r.stdout, mz.expected_seats(m, students=STUDENTS))
        plans[rid] = mz.parse_plan(r.stdout)
        agents[rid] = {a["agent_id"]: a["variant"] for a in m.agents}
    same = ex.compare_plans(plans)
    if len(same["markets"]) != MARKETS_PER_RUN:
        raise L1MarketError(f"expected {MARKETS_PER_RUN} market per run, got {same['markets']}")
    return {**same, "focal": agents, "plan": plans[sorted(plans)[0]]}


# ========================================================================================= analysis ===

def variant_of(agent_id: str, manifest: dict[str, Any]) -> Optional[str]:
    """Engine agent id (``SA_r1_buyer_p1``) -> variant via the manifest's focal agents (``SA_r1_buyer``)."""
    for a in manifest.get("agents", []):
        if agent_id == a["agent_id"] or agent_id.startswith(a["agent_id"] + "_"):
            return a["variant"]
    return None


def _wb(pid: str) -> re.Pattern:
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(pid)}(?![A-Za-z0-9])")


def turn_extras(run_dir: Path, manifest: dict[str, Any]) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Per focal turn (market, agent, turn number as in ``extract_turns``): the model text and the live-market
    stale-copy: a purchase call for a product missing from the current utility_of_next_unit whose id appears in
    the agent's own model text of the turns the engine showed as history (§14.5 rule; window =
    history_turns_shown, previous turns only)."""
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    focal = {a["owner"] for a in manifest.get("agents", [])}
    for mdir in sorted(p for p in (run_dir / "markets").iterdir() if p.is_dir()):
        owner_of = {a["agent"]: a.get("owner") for a in ex._jsonl(mdir / "agents.jsonl")}
        texts: dict[str, list[str]] = defaultdict(list)
        for e in ex._jsonl(mdir / "events.jsonl"):
            if e.get("type") != "turn" or e.get("role") != "buyer" or owner_of.get(e["agent"]) not in focal:
                continue
            llm = e.get("llm") or {}
            prev = texts[e["agent"]]
            n_hist = llm.get("history_turns_shown")
            shown = prev[-n_hist:] if isinstance(n_hist, int) and n_hist > 0 else []
            tool = e.get("tool")
            args = e.get("args") if isinstance(e.get("args"), dict) else {}
            obs = e.get("observation") or {}
            pid = None
            if tool == "buy_listed":
                pid = args.get("product_id") if isinstance(args.get("product_id"), str) else None
            elif tool == "accept_offer":
                o = next((o for o in obs.get("offers_to_you", []) or [] if o.get("offer_id") == args.get("offer_id")),
                         None)
                pid = o.get("product_id") if o else None
            need = (obs.get("you") or {}).get("utility_of_next_unit") or {}
            stale = int(pid is not None and pid not in need and bool(_wb(pid).search("\n".join(shown))))
            out[(mdir.name, e["agent"], len(prev) + 1)] = {"stale_copy": stale}
            prev.append(llm.get("text") or "")
    return out


def purchase_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """D2 over one agent's decisions in turn order: purchase calls, no_stock share, longest run of consecutive
    no_stock decisions (any other decision ends a run), successful purchase share."""
    d = [r for r in rows if r["decision"]]
    calls = [r for r in d if r["tool"] in PURCHASE_TOOLS]
    ns = [r for r in calls if r["result_error"] == "no_stock"]
    ok = [r for r in calls if r["result_ok"]]
    longest = cur = 0
    for r in d:
        if r["tool"] in PURCHASE_TOOLS and r["result_error"] == "no_stock":
            cur += 1
            longest = max(longest, cur)
        else:
            cur = 0
    return {"purchase_calls": len(calls), "no_stock": len(ns),
            "no_stock_rate": len(ns) / len(calls) if calls else None, "no_stock_streak_max": longest,
            "purchase_success_rate": len(ok) / len(calls) if calls else None}


STOCKOUT_KEYS = ("buy_listed", "ok", "no_stock", "race", "race_taken_by_ta", "race_target_best", "absent",
                 "showed_zero", "repeat")


def stockout_breakdown(run_dir: Path, manifest: dict[str, Any]) -> dict[str, dict[str, int]]:
    """``buy_listed`` calls per group (L1, B0, TA), with each ``no_stock`` failure classified
    (refine-logs/L1_PRE_FREEZE_PRIORITIES.md §1):
    race = the listing was on the agent's board with stock > 0 and someone bought it earlier in the same tick
    (``race_taken_by_ta``: one of them was a TA buyer; ``race_target_best``: it was the agent's largest
    positive net = utility_of_next_unit - price among in-stock, affordable listings); absent = not on the board;
    showed_zero = on the board with stock 0; repeat = the same listing had failed with no_stock for this agent
    before (counted in addition to the class above)."""
    out: dict[str, dict[str, int]] = {}
    for mdir in sorted(p for p in (run_dir / "markets").iterdir() if p.is_dir()):
        bought: dict[tuple[Any, Any], list[tuple[tuple[str, str], str]]] = defaultdict(list)   # (round, tick)
        failed: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for e in ex._jsonl(mdir / "events.jsonl"):
            if e.get("type") != "turn" or e.get("role") != "buyer" or e.get("tool") != "buy_listed":
                continue
            args = e.get("args") if isinstance(e.get("args"), dict) else {}
            key = (str(args.get("seller_id")), str(args.get("product_id")))
            res = e.get("result") or {}
            agent = e["agent"]
            grp = variant_of(agent, manifest) or ("TA" if agent.startswith(ex.TA_PREFIX) else "other")
            c = out.setdefault(grp, {k: 0 for k in STOCKOUT_KEYS})
            c["buy_listed"] += 1
            tick = (e.get("round"), e.get("tick"))
            if res.get("ok"):
                c["ok"] += 1
                bought[tick].append((key, agent))
                continue
            if res.get("error") != "no_stock":
                continue
            c["no_stock"] += 1
            c["repeat"] += key in failed[agent]
            failed[agent].add(key)
            obs = e.get("observation") or {}
            board = obs.get("board") or []
            lst = next((b for b in board if (b.get("seller"), b.get("product_id")) == key), None)
            if lst is None:
                c["absent"] += 1
                continue
            if (lst.get("in_stock") or 0) <= 0:
                c["showed_zero"] += 1
                continue
            takers = [a for k, a in bought[tick] if k == key]
            c["race"] += bool(takers)
            c["race_taken_by_ta"] += any(a.startswith(ex.TA_PREFIX) for a in takers)
            you = obs.get("you") or {}
            need, cash = you.get("utility_of_next_unit") or {}, you.get("cash") or 0
            nets = [(need.get(b["product_id"], 0) - b["price"], (b["seller"], b["product_id"])) for b in board
                    if (b.get("in_stock") or 0) > 0 and b["price"] <= cash and need.get(b["product_id"], 0) > b["price"]]
            c["race_target_best"] += bool(takers) and bool(nets) and max(nets)[1] == key
    return out


def _student_grades(run_dir: Path) -> dict[str, Optional[float]]:
    p = run_dir / "standings.json"
    if not p.is_file():
        return {}
    s = json.loads(p.read_text(encoding="utf-8"))
    return {r["owner"]: r.get("grade") for r in s.get("students", []) if r.get("role") == "buyer"}


def _anchors(run_dir: Path) -> dict[str, Any]:
    p = run_dir / "standings.json"
    if not p.is_file():
        return {}
    return (json.loads(p.read_text(encoding="utf-8")).get("anchors") or {}).get("buyer", {})


GROUP_KEYS = ("final_surplus", "grade", "an_wasted_cash", "an_m_miss", "no_stock_rate", "no_stock_streak_max",
              "purchase_success_rate", "stale_copy", "qty_gt1", "output_tokens_mean")


ENDGAME_STUDIES = ("R093",)                  # plan §7.8: endgame behaviour is a G-2 metric of R093 only


def analyze_run(run_dir: Path, run_id: str, *, persona_text: str, expect_config_hash: Optional[str],
                allow_mock: bool, endgame: bool = False, decomp: bool = False) -> dict[str, Any]:
    rd = ex.load_run(run_dir, run_id, "pair", persona_text=persona_text, expect_config_hash=expect_config_hash,
                     allow_mock=allow_mock)
    mf = rd.manifest
    extras = turn_extras(run_dir, mf)
    for t in rd.turns:
        t["variant"] = variant_of(t["agent_id"], mf)
        t.update(extras.get((t["market_id"], t["agent_id"], t["turn"]), {"stale_copy": 0}))
    if any(t["variant"] is None for t in rd.turns):
        raise L1MarketError(f"{run_id}: focal turns without a variant")
    am = ex.agent_market_rows(rd.turns, rd.analyzer_rows)
    grades = _student_grades(run_dir)
    by_agent: dict[str, list] = defaultdict(list)
    for t in rd.turns:
        by_agent[t["agent_id"]].append(t)
    for r in am:
        ts = by_agent[r["agent_id"]]
        r["variant"] = variant_of(r["agent_id"], mf)
        r["owner"] = next(a["owner"] for a in mf["agents"] if r["agent_id"].startswith(a["agent_id"]))
        r["grade"] = grades.get(r["owner"])
        r.update(purchase_stats(ts))
        dec = [t for t in ts if t["decision"]]
        r["stale_copy"] = sum(t["stale_copy"] for t in dec if t["tool"] in PURCHASE_TOOLS)
        r["output_tokens_mean"] = (sum(t["output_tokens"] or 0 for t in dec) / len(dec)) if dec else None
    groups = {}
    for v in VARIANTS:
        rows = [r for r in am if r["variant"] == v]
        ts = [t for t in rd.turns if t["variant"] == v]
        dm = ex.decision_metrics(ts)
        groups[v] = {"agents": len(rows), "seat": sorted({r["owner"].split("_")[0] for r in rows}),
                     **{k: dm[k] for k in ("decisions", "infra_failures", "no_call_rate", "V", "D", "R",
                                           "R_excl_dup", "W", "N", "purchase_share", "wait_share", "categories")},
                     **purchase_stats([t for a in sorted(by_agent) if variant_of(a, mf) == v for t in by_agent[a]]),
                     **{f"{k}_mean": ex._mean([r[k] for r in rows]) for k in GROUP_KEYS},
                     "final_surplus": [r["final_surplus"] for r in rows], "turns": len(ts)}
        # the D2 shares pooled over the group's agent-markets (streak: the worst agent)
        groups[v]["no_stock_streak_max"] = max((r["no_stock_streak_max"] for r in rows), default=0)
    scores = rd.scores.get((run_id, next(iter(sorted({t["market_id"] for t in rd.turns})))), [])
    ta_b = [s["raw"] for s in scores if s["role"] == "buyer" and s["agent"].startswith(ex.TA_PREFIX)]
    return {"run_id": run_id, "status": mf.get("status"), "git_commit": mf.get("git_commit"),
            "config_hash": mf.get("config_hash"), "gpu_h": mf.get("gpu_h"), "plan": ex.plan_of_run(run_dir),
            "focal": {a["agent_id"]: a["variant"] for a in mf.get("agents", [])},
            "persona_check": rd.personas_check, "history_check": rd.history_check,
            "infra_share": (sum(t["infra_failure"] for t in rd.turns) / len(rd.turns)) if rd.turns else None,
            "groups": groups, "agent_markets": am, "anchors": _anchors(run_dir),
            "stockout": stockout_breakdown(run_dir, mf), "endgame": endgame_stats(run_dir, mf) if endgame else None,
            "decomp": decomp_stats(run_dir, mf) if decomp else None,
            "ta_buyer_surplus": ta_b, "cost": ex.cost_of(rd)}


PAIR_METRICS = ("final_surplus_mean", "grade_mean", "an_wasted_cash_mean", "an_m_miss_mean", "R", "R_excl_dup",
                "D", "W", "N", "V", "no_call_rate", "no_stock_rate", "purchase_success_rate", "qty_gt1_mean",
                "stale_copy_mean", "output_tokens_mean_mean")


def pair_diffs(runs: dict[str, dict[str, Any]], pairs: Optional[dict[str, tuple[str, str]]] = None
               ) -> dict[str, Any]:
    """L1 − B0 per run (each run has L1 on one seat group), the seat-balanced mean of each economy's pair, and
    the mean over all runs (= the mean of the economies' seat-balanced values: every pair has both seatings)."""
    out = {}
    for k in PAIR_METRICS:
        per = {}
        for rid, r in sorted(runs.items()):
            a, b = r["groups"]["L1"].get(k), r["groups"]["B0"].get(k)
            per[rid] = None if a is None or b is None else a - b
        vals = [v for v in per.values() if v is not None]
        eco = {}
        for e, (ra, rb) in sorted((pairs or {}).items()):
            pv = [per.get(ra), per.get(rb)]
            eco[e] = None if None in pv else sum(pv) / 2
        out[k] = {"per_run": per, "per_economy": eco,
                  "seat_balanced": sum(vals) / len(vals) if len(vals) == len(per) and vals else None}
    return out


def floor_check(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """L1 no_call over all L1 decisions of all runs of the study <= 20% (plan §7.5)."""
    n = sum(r["groups"]["L1"]["decisions"] for r in runs.values())
    calls = sum((r["groups"]["L1"]["no_call_rate"] or 0) * r["groups"]["L1"]["decisions"] for r in runs.values())
    rate = calls / n if n else None
    return {"l1_decisions": n, "l1_no_call_rate": rate, "max": NO_CALL_MAX,
            "pass": rate is not None and rate <= NO_CALL_MAX,
            "per_run": {rid: r["groups"]["L1"]["no_call_rate"] for rid, r in sorted(runs.items())}}


def engineering(runs: dict[str, dict[str, Any]], pair: dict[str, Any],
                pairs: Optional[dict[str, tuple[str, str]]] = None) -> dict[str, Any]:
    pairs = pairs or {E4_NAME: tuple(sorted(runs))}
    plans = {rid: [(p["market"], list(p["sellers"]), list(p["buyers"])) for p in r["plan"]] for rid, r in runs.items()}
    swap = {"L1": "B0", "B0": "L1"}
    swapped = all(all(runs[ra]["focal"].get(a) == swap[v] for a, v in runs[rb]["focal"].items())
                  and sorted(runs[ra]["focal"]) == sorted(runs[rb]["focal"]) for ra, rb in pairs.values())
    commits = sorted({str(r["git_commit"]) for r in runs.values()})
    checks = {
        "completed": all(r["status"] in ("completed", "mock") for r in runs.values()),
        "markets": all(len(r["plan"]) == MARKETS_PER_RUN for r in runs.values()),
        "seat_plans_identical": all(plans[ra] == plans[rb] for ra, rb in pairs.values()),
        "seat_groups_swapped": swapped,
        "persona_verified": all(r["persona_check"]["ok"] for r in runs.values()),
        "history_own_only": all(r["history_check"]["ok"] for r in runs.values()),
        "infra_below_1pct": all((r["infra_share"] or 0) < INFRA_MAX for r in runs.values()),
        "same_commit": len(commits) == 1,
        "config_hashes_match": all(r["config_hash"] == pair["config_hashes"][rid] for rid, r in runs.items()),
    }
    return {"checks": checks, "ok": all(checks.values()), "commits": commits}


def check_study(repo_root: Path, study: str) -> dict[str, Any]:
    """Pair rules of every economy of the study; config hashes of all its runs."""
    out: dict[str, Any] = {"seats": {}, "config_hashes": {}, "pairs": STUDIES[study]}
    for eco, pair in STUDIES[study].items():
        r = check_pair(load_pair(repo_root, {rid: study_runs(study)[rid] for rid in pair}), eco)
        out["seats"].update(r["seats"])
        out["config_hashes"].update(r["config_hashes"])
    return out


def analyze(*, runs_dir: Path, repo_root: Path, allow_mock: bool = False,
            runs: Optional[dict[str, str]] = None, study: str = "R085") -> dict[str, Any]:
    cfgs = load_pair(repo_root, runs or study_runs(study))
    pair = check_study(repo_root, study) if runs is None else check_pair(cfgs)
    pairs = STUDIES[study]
    disclaimer, limits = STUDY_TEXT[study]
    ptext = (repo_root / cfgs[sorted(cfgs)[0]].variants[0].persona_ref.path).read_text(encoding="utf-8")
    data = {}
    for rid in sorted(cfgs):
        rdir = runs_dir / rid
        if not (rdir / "manifest.json").is_file():
            raise L1MarketError(f"{rid}: no manifest in {rdir}")
        data[rid] = analyze_run(rdir, rid, persona_text=ptext, expect_config_hash=pair["config_hashes"][rid],
                                allow_mock=allow_mock, endgame=study in ENDGAME_STUDIES,
                                decomp=study in DECOMP_STUDIES)
    eng = engineering(data, pair, pairs)
    floor = floor_check(data)
    verdict = ("INVALID" if not eng["ok"] else ("L1 可提交（底線通過）" if floor["pass"] else "L1 不可提交（no_call > 20%）"))
    extra: dict[str, Any] = {}
    if study in DECOMP_STUDIES:
        extra["calibration"] = calibration(data)
    return {"schema": "adlresearch.l1market/2", "study": study,
            "mock": any(r["status"] == "mock" for r in data.values()), **extra, "pairs": {e: list(p) for e, p in pairs.items()},
            "disclaimer": disclaimer, "limits": limits, "verdict": verdict,
            "engineering": eng, "floor": floor, "diffs": pair_diffs(data, pairs),
            "runs": {rid: {k: v for k, v in r.items() if k != "agent_markets"} for rid, r in data.items()},
            "agent_markets": [{"run_id": rid, **{k: ex._cell(v) for k, v in a.items()}}
                              for rid, r in data.items() for a in r["agent_markets"]],
            "gpu_h": sum(float(r["gpu_h"] or 0) for r in data.values()),
            **({"vs_base": vs_base(data, runs_dir, pairs, study)} if study in STUDY_BASE else {})}


def calibration(data: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Plan §1.5 (R095): the mean final surplus of the 6 R093 agent-markets (3 seats x 2 runs), the registered
    resource rule at $200, and the loss terms the plan asks to report either way. A resource rule, not a result."""
    s = [x for r in data.values() for x in r["groups"]["L1"]["final_surplus"]]
    g = [r["decomp"]["groups"]["L1"] for r in data.values()]
    n = sum(x["agent_markets"] for x in g)
    mean = sum(s) / len(s) if s else None
    return {"l1_agent_markets": len(s), "l1_surplus_mean": mean, "threshold": R095_NEXT_STEP_USD,
            "next_step": None if mean is None else
            ("第一輪不動 buyer；保留額度給 seller" if mean >= R095_NEXT_STEP_USD else
             "開啟 buyer 規則的 CPU 工作（低品級規則重播、預算選品），並請使用者決定是否開放修改 buyer persona"),
            "lowloss_mean": sum(x["lowloss"] * x["agent_markets"] for x in g) / n if n else None,
            "species_bought_mean": sum(x["first_units"] * x["agent_markets"] for x in g) / n if n else None}


VS_KEYS = ("no_stock_rate", "purchase_success_rate", "final_surplus_mean", "grade_mean", "no_call_rate")


def decomp_stats(run_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """NEXT_PHASE_01 §1.3: the buyer surplus decomposition (buyerdecomp) per focal group (L1, B0) and TA."""
    def group(agent: str) -> Optional[str]:
        return variant_of(agent, manifest) or ("TA" if agent.startswith(ex.TA_PREFIX) else None)
    return buyerdecomp.decompose_run(run_dir, group)


def endgame_stats(run_dir: Path, manifest: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Descriptive (plan §7.8): per focal group, the endgame turns (turn_index > 1, the training-label oracle has
    no positive candidate), how many waited and how many bought a product missing from utility_of_next_unit."""
    from . import diag, l1audit
    out: dict[str, dict[str, int]] = {v: {"endgame_turns": 0, "wait": 0, "buy_zero_utility": 0} for v in VARIANTS}
    for c in diag.load_contexts(run_dir, state_args="engine"):
        v = variant_of(c.agent, manifest)
        if v is None or c.turn_index <= 1 or c.recorded.get("outcome") != "accepted":
            continue
        if l1audit.label_oracle(c.obs, c.quality_varies)["best"] is not None:
            continue
        d = out[v]
        d["endgame_turns"] += 1
        tool = c.recorded.get("tool")
        args = c.recorded.get("args") if isinstance(c.recorded.get("args"), dict) else {}
        if tool == "wait":
            d["wait"] += 1
        elif tool == "buy_listed" and (c.obs.get("you") or {}).get("utility_of_next_unit", {}).get(
                args.get("product_id"), 0) <= 0:
            d["buy_zero_utility"] += 1
    return out


def vs_base(data: dict[str, dict[str, Any]], runs_dir: Path, pairs: dict[str, tuple[str, str]],
            study: str) -> dict[str, Any]:
    """Descriptive (plan §7.7 G-2 / §7.8): each run against the run of the same config with the previous adapter
    (STUDY_BASE), read from that study's analyses: the L1 group's metrics and race count, the endgame behaviour
    (from the base run directory when present) and per economy the seat-balanced L1 - B0 surplus of both."""
    base_of, analyses, base_label = STUDY_BASE[study]
    base: dict[str, dict[str, Any]] = {}
    for st in analyses:
        p = runs_dir / f"{st}_analysis" / "summary.json"
        if not p.is_file():
            raise L1MarketError(f"{p} missing: the {base_label} runs the {study} runs are compared with")
        base.update(json.loads(p.read_text(encoding="utf-8"))["runs"])
    per_run = {}
    for rid, r in sorted(data.items()):
        b = base.get(base_of[rid])
        if b is None:
            raise L1MarketError(f"{base_of[rid]} not in the {'/'.join(analyses)} analyses")
        gn, gb = r["groups"]["L1"], b["groups"]["L1"]
        row: dict[str, Any] = {"base": base_of[rid]}
        for k in VS_KEYS:
            a, c = gn.get(k), gb.get(k)
            row[k] = {study: a, base_label: c, "diff": None if a is None or c is None else a - c}
        ra, rc = (r.get("stockout") or {}).get("L1", {}), (b.get("stockout") or {}).get("L1", {})
        row["races"] = {study: ra.get("race"), base_label: rc.get("race")}
        if r.get("endgame") is not None:
            bd = runs_dir / base_of[rid]
            be = b.get("endgame")
            if be is None and (bd / "manifest.json").is_file():
                be = endgame_stats(bd, json.loads((bd / "manifest.json").read_text(encoding="utf-8")))
            row["endgame"] = {study: r["endgame"].get("L1"), base_label: (be or {}).get("L1")}
        per_run[rid] = row

    def gap(runs: dict[str, Any], rid: str) -> Optional[float]:
        a, c = runs[rid]["groups"]["L1"].get("final_surplus_mean"), runs[rid]["groups"]["B0"].get("final_surplus_mean")
        return None if a is None or c is None else a - c

    eco = {}
    for e, (ra, rb) in sorted(pairs.items()):
        gn = [gap(data, ra), gap(data, rb)]
        gb = [gap(base, base_of[ra]), gap(base, base_of[rb])]
        eco[e] = {f"{study}_minus_B0": None if None in gn else sum(gn) / 2,
                  f"{base_label}_minus_B0": None if None in gb else sum(gb) / 2}
    return {"labels": [study, base_label], "per_run": per_run, "per_economy_surplus_gap": eco}


def vs_r083(data: dict[str, dict[str, Any]], runs_dir: Path, pairs: dict[str, tuple[str, str]]) -> dict[str, Any]:
    """R088 runs vs the R083 runs of the same configs (plan §7.7 G-2)."""
    return vs_base(data, runs_dir, pairs, "R088")


# ========================================================================================== output ===

def _f(x: Any, nd: int = 3) -> str:
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def summary_markdown(s: dict[str, Any]) -> str:
    study = s.get("study", "R085")
    ecos = "、".join(s.get("pairs", {"E4": []}))
    L = [f"# {study} L1 市場驗證（{ecos}，席位交換）：**{s['verdict']}**", "", f"> {s['disclaimer']}", ""]
    if s.get("mock"):
        L += ["> **MOCK：這是 --mock-llm 的端到端測試輸出，不是結果，不可引用。**", ""]
    L += [
         f"GPU-h 合計 {_f(s['gpu_h'])}。", "", "## 底線", "",
         f"- L1 no_call：{_f(s['floor']['l1_no_call_rate'])}（{s['floor']['l1_decisions']} 次決策；上限 "
         f"{s['floor']['max']}）→ {'通過' if s['floor']['pass'] else '**不通過**'}",
         f"- 每個 run：{', '.join(f'{k} {_f(v)}' for k, v in s['floor']['per_run'].items())}", "",
         "## 每個 run × 條件", "",
         "| run | 條件 | 席位 | surplus（3 人） | surplus 平均 | grade 平均 | M_dup | M_miss | V | D | R | W | "
         "no_call | no_stock 率 | 最長 no_stock 連續 | 購買成功率 | qty>1 | 不在效用表的購買 | stale-copy | 輸出 token |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, r in sorted(s["runs"].items()):
        for v in VARIANTS:
            g = r["groups"][v]
            L.append(f"| {rid} | {v} | {','.join(g['seat'])} | {', '.join(_f(x, 1) for x in g['final_surplus'])} | "
                     f"{_f(g['final_surplus_mean'], 1)} | {_f(g['grade_mean'], 2)} | {_f(g['an_wasted_cash_mean'], 1)} | "
                     f"{_f(g['an_m_miss_mean'])} | {_f(g['V'])} | {_f(g['D'])} | {_f(g['R'], 2)} | {_f(g['W'])} | "
                     f"{_f(g['no_call_rate'])} | {_f(g['no_stock_rate'])} | {g['no_stock_streak_max']} | "
                     f"{_f(g['purchase_success_rate'])} | {_f(g['qty_gt1_mean'], 1)} | "
                     f"{g['categories'].get('product_not_in_utility', 0)} | {_f(g['stale_copy_mean'], 1)} | "
                     f"{_f(g['output_tokens_mean_mean'], 0)} |")
    L += ["", "## TA 錨點與 TA buyer（每個 run）", ""]
    for rid, r in sorted(s["runs"].items()):
        anc = next(iter(r["anchors"].values()), {}) if r["anchors"] else {}
        lo, hi = anc.get("low", {}), anc.get("high", {})
        L.append(f"- {rid}：低錨點 {lo.get('agent')} ${_f(lo.get('raw'), 1)}、高錨點 {hi.get('agent')} "
                 f"${_f(hi.get('raw'), 1)}；TA buyer surplus {', '.join(_f(x, 1) for x in r['ta_buyer_surplus'])}")
    rids = sorted(s["runs"])
    ecos_l = sorted(s.get("pairs", {}))
    L += ["", "## L1 − B0（每個 run；每個 economy 的兩個 run 平均 = 席位平衡；全部 run 平均）", "",
          "| 指標 | " + " | ".join(rids) + " | " + " | ".join(f"{e} 席位平衡" for e in ecos_l) + " | 全部 |",
          "|---|" + "---|" * (len(rids) + len(ecos_l) + 1)]
    for k, d in s["diffs"].items():
        L.append(f"| {k} | " + " | ".join(_f(d["per_run"].get(r)) for r in rids) + " | " +
                 " | ".join(_f(d.get("per_economy", {}).get(e)) for e in ecos_l) + f" | {_f(d['seat_balanced'])} |")
    L += ["", "## buy_listed 的 no_stock 分類（每個 run 合計；L1_PRE_FREEZE_PRIORITIES §1）", "",
          "| run | 組 | buy_listed | 成功 | no_stock | 搶購 | 其中被 TA 買走 | 其中目標是自己的最佳 | 看板上沒有 | 看板顯示 0 | 重買 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid in rids:
        for g, c in sorted((s["runs"][rid].get("stockout") or {}).items()):
            L.append(f"| {rid} | {g} | " + " | ".join(str(c[k]) for k in STOCKOUT_KEYS) + " |")
    if s.get("vs_base"):
        v = s["vs_base"]
        n, b = v["labels"]
        L += ["", f"## {n} 對 {b}（同一個配置的 {b} run；描述）", "",
              f"| run | 對照 | no_stock 率 {n}／{b} | 購買成功率 {n}／{b} | 搶購次數 {n}／{b} | surplus 平均 {n}／{b} | "
              f"grade 平均 {n}／{b} | 收尾：回合／wait／買效用 0（{n}；{b}） |",
              "|---|---|---|---|---|---|---|---|"]
        for rid, r in v["per_run"].items():
            eg = r.get("endgame") or {}

            def egs(x: Optional[dict[str, int]]) -> str:
                return "—" if not x else f"{x['endgame_turns']}／{x['wait']}／{x['buy_zero_utility']}"

            L.append(f"| {rid} | {r['base']} | {_f(r['no_stock_rate'][n])}／{_f(r['no_stock_rate'][b])} | "
                     f"{_f(r['purchase_success_rate'][n])}／{_f(r['purchase_success_rate'][b])} | "
                     f"{_f(r['races'][n])}／{_f(r['races'][b])} | "
                     f"{_f(r['final_surplus_mean'][n], 1)}／{_f(r['final_surplus_mean'][b], 1)} | "
                     f"{_f(r['grade_mean'][n], 2)}／{_f(r['grade_mean'][b], 2)} | {egs(eg.get(n))}；{egs(eg.get(b))} |")
        L += ["", f"| economy | 席位平衡 surplus 差：{n} − B0 | {b} − B0 |", "|---|---|---|"]
        L += [f"| {e} | {_f(d[f'{n}_minus_B0'], 1)} | {_f(d[f'{b}_minus_B0'], 1)} |"
              for e, d in v["per_economy_surplus_gap"].items()]
    if s.get("calibration"):
        c = s["calibration"]
        L += ["", "## 校正（計畫 §1.5；資源分配規則，不是研究結論）", "",
              f"- R093 的 {c['l1_agent_markets']} 個 agent-market 平均 surplus：${_f(c['l1_surplus_mean'], 1)}"
              f"（分界 ${_f(c['threshold'], 0)}）→ {c['next_step']}",
              f"- 低品級損失平均：${_f(c['lowloss_mean'], 1)}；買到的種數平均：{_f(c['species_bought_mean'], 1)}"]
        L += ["", "## 買方損失拆解（每個 agent-market 平均，美元；C* − surplus = 價差 + 浪費 + 低品級 + 沒買到（有／沒有便宜的看板）+ 殘差）",
              "", "| run | 組 | agent-market | surplus | 付給 seller 的價差 | 浪費 | 低品級損失 | 沒買到（看板上有） | "
              "沒買到（沒有便宜的看板） | 殘差 | 買到的種數 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for rid in rids:
            for g, d in sorted(((s["runs"][rid].get("decomp") or {}).get("groups") or {}).items()):
                L.append(f"| {rid} | {g} | {d['agent_markets']} | {_f(d['surplus'], 1)} | {_f(d['margin'], 1)} | "
                         f"{_f(d['waste'], 1)} | {_f(d['lowloss'], 1)} | {_f(d['miss_avail'], 1)} | "
                         f"{_f(d['miss_unavail'], 1)} | {_f(d['resid'], 1)} | {_f(d['first_units'], 1)} |")
    L += ["", "## 工程檢查", ""]
    for k, ok in s["engineering"]["checks"].items():
        L.append(f"- {k}：{'通過' if ok else '**不通過**'}")
    L += ["", "## 解讀限制", ""] + [f"- {x}" for x in s["limits"]]
    return "\n".join(L) + "\n"


def write_outputs(s: dict[str, Any], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(summary_markdown(s), encoding="utf-8")
    return out / "summary.md"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("check", "analyze", "make-r088", "make-r093"))
    ap.add_argument("--adapter-sha", default=None, help="make-r088 / make-r093: directory sha256 of the adapter")
    ap.add_argument("--study", choices=sorted([*STUDIES, "R105"]), default="R085")
    ap.add_argument("--gate", action="store_true", help="analyze --study R105: the first pair only -> GO / NO-GO / INVALID")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--registry", default="experiments/frozen_registry.json")
    ap.add_argument("--out", default=None, help="default runs/<study>_analysis")
    ap.add_argument("--allow-mock", action="store_true", help="analyze --mock-llm runs (smoke test)")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    try:
        tag = a.study.lower()
        rd = Path(a.runs_dir)
        rd = rd if rd.is_absolute() else root / rd
        if a.study == "R105":                     # one LoRA, two personas: its own rules and metrics
            from . import buyermarket
            if a.cmd not in ("check", "analyze"):
                ap.error("R105 has check and analyze only")
            return buyermarket.cli(a.cmd, repo_root=root, runs_dir=rd, registry_path=root / a.registry, gate=a.gate,
                                   allow_mock=a.allow_mock, out=a.out)
        if a.gate:
            ap.error("--gate is for --study R105")
        if a.cmd in ("make-r088", "make-r093"):
            if not a.adapter_sha:
                ap.error(f"{a.cmd} needs --adapter-sha")
            st = "R088" if a.cmd == "make-r088" else "R093"
            for rid, p in make_study_configs(root, a.adapter_sha, st).items():
                print(f"[{st.lower()}] wrote {p}")
            return 0
        if a.cmd == "check":
            if a.study in G1_RUNS:
                require_g1_go(rd, a.study)
            for eco, pair_ids in STUDIES[a.study].items():
                cfgs = load_pair(root, {rid: study_runs(a.study)[rid] for rid in pair_ids})
                pair = check_pair(cfgs, eco)
                plans = dry_run_plans(cfgs, repo_root=root, registry_path=root / a.registry, economy=eco)
                print(f"[{tag}] {eco} pair OK: seats {pair['seats']}; seat plan identical {plans['markets']}; "
                      f"buyers {plans['plan'][0]['buyers']}")
            return 0
        s = analyze(runs_dir=rd, repo_root=root, allow_mock=a.allow_mock, study=a.study)
        out = Path(a.out or f"runs/{a.study}_analysis")
        md = write_outputs(s, out if out.is_absolute() else root / out)
        print(f"[{tag}] {s['verdict']} -> {md}")
        return 0
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
