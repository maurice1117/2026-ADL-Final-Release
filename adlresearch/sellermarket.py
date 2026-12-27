"""R096 / R101 (NEXT_PHASE_01 plan §2, ticket 03; NEXT_PHASE_02 plan §2, ticket 07): seller persona pilot in the market. Config rules, CPU checks, the
seller-in-market analysis and the rotation-0 stage gate.

Design (plan §2.2, decided 2026-12-21 with ``ta_anchors: false``): 5 seller seats on the identity LoRA that differ only
in persona (S-B0 = official persona_1, S-B0t = persona_2, S-A / S-B = E1 price table at 0.79 / 0.70 x value, S-C = no
table), 10 public TA buyers, Phase 1, E1, ``rotate: true`` -> 5 markets (rotation 0-4), each seat holds a different
stock group in each rotation. No TA seller plays, so there are no TA anchors, no standings and **no grade**: this
module never reads ``standings.json``.

    python -m adlresearch.sellermarket check                         # CPU: config + persona hashes + seat plan + stock groups
    python -m adlresearch.sellermarket analyze --gate                # rotation 0 only -> GO / NO-GO / INVALID (plan §2.5)
    python -m adlresearch.sellermarket analyze                       # all 5 rotations (needs a completed run)
    python -m adlresearch.sellermarket analyze --runs-dir tmp/x --allow-mock --out tmp/x/analysis   # mock smoke test

R103 (E7, seats S-B0 / S-D / S-D2 / S-D-T / S-D2-T; plan 03 §2: persona text x thinking) is ``--study R103``: the same
machinery, plus F1-F5, T1, T2 (``adlresearch.sellerfidelity``) per seat-market and the thinking-on/off engineering check.

R104 (E7, seats S-B0 / S-D2 / S-D3 / S-C3 / S-E3, all thinking off; plan 03 §7.3: the SP-D3 wording at 1.5 / 1.3 / 1.15) is
``--study R104``: as R103, and the 5-rotation report adds the "usage reading" numbers of plan 03 §7.3.

R106 (E7, seats S-B0 / S-D3 / S-E3 / S-G3 / S-L3; NEXT_PHASE_04 §3.5, ticket 12) is ``--study R106``: as R104, but the
10 buyer seats are mixed (5 public TA, 3 R093, 2 untrained base; config ``buyer_mix``), and the report adds per-seat sales to
each buyer type, S-L3 (delivers the low grade) against S-D3, and the plan's usage numbers.

R108 (E6, seats S-B0 / S-D3 / S-F3 / S-E3 / S-G3; NEXT_PHASE_04 §3.13, ticket 13) is ``--study R108``: R106's mixed buyers
in the second economy; the report adds the per-seat surplus of each buyer type and the plan's two confirmation numbers.

R101 (E6, seats S-B0 / S-C / S-D / S-E / S-A; plan 02 §2) is the same machinery with ``--study R101`` on every command
(``check``, ``analyze``, ``analyze --gate``); without ``--study`` everything is R096, unchanged. The study differences
live in ``STUDIES`` (config path, seats, tested personas, item list, texts); the module-level names (RUN_ID, VARIANTS,
TESTED, ...) are the R096 study.

Run it with ``python -m adlresearch.materialize experiments/R096_seller_persona.yaml --expect-students 5 --real
--stop-after-markets 1`` (rotation 0), analyze --gate, and only on GO continue with ``--resume``.

Definitions are reused, never redefined: M1, M2, X1, X2 and the helpers they need come from
``adlresearch.seller_replay`` (Seller V1 §5), applied to the market's own decisions (``score_row``). A decision is a
turn that reached the model (not a forced wait after the round's token budget, not an infrastructure failure).
``no_call`` = a decision without a tool call (it is also counted in X2, as in Seller V1 §5.2).
New here, descriptive only: target-price match rate, profit, units, profit per unit, the share of the gain the seller
kept, the gain-weighted mean tick of the first listing, the tool mix, and the paired tested - S-B0 profit by rotation.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from . import explore as ex
from . import seller_replay as sr
from . import sellerfidelity as sf
from . import sellerpersona as sp
from .config import ExperimentConfig, config_hash, load_config
from .errors import ResearchError
from .hashing import hash_path
from .l1market import B0_ADAPTER, B0_ADAPTER_SHA256, R093_ADAPTER, R093_ADAPTER_SHA256

RUN_ID = "R096"
CONFIG_PATH = "experiments/R096_seller_persona.yaml"
MILESTONE = "NP-SELLER"
E1_PATH = "scenarios/public/items_example.json"
E1_SHA256 = "sha256:9b3cdca437c97b2f673659d6cbfcb3dd7a4214b06de91daedb428aa7d958eb3c"
SELLER_LORA = "agents/example_student/seller/checkpoint"
# variant -> (seat id, persona file, frozen registry name or None for the official example personas)
VARIANTS = {
    "S-B0": ("SB0", "agents/example_student/seller/persona_1.md", None),
    "S-B0t": ("SB0t", "agents/example_student/seller/persona_2.md", None),
    "S-A": ("SPA", "personas/np_sp_a.md", "np_sp_a"),
    "S-B": ("SPB", "personas/np_sp_b.md", "np_sp_b"),
    "S-C": ("SPC", "personas/np_sp_c2.md", "np_sp_c2"),
}
BASELINE = "S-B0"
TESTED = ("S-A", "S-B", "S-C")
# the first-listing multiple of list price that each persona prescribes (S-A / S-B only when no table row applies)
LIST_MULTIPLE = {"S-A": 1.5, "S-B": 1.5, "S-C": 1.5, "S-D": 1.3, "S-E": 1.15, "S-D-T": 1.3}
BUYER_PERSONA = "agents/example_student/buyer/persona_1.md"
# SP-D2 (R103): the multiple depends on the round (1.3 x 0.9^(r-1), written in the persona text)
# SP-D3 (R104): one multiple for rounds 1-3, then round 4's and round 5's (per persona).
ROUND_MULTIPLE = {"S-D2": sf.SP_D2_RULE.per_round, "S-D2-T": sf.SP_D2_RULE.per_round,
                  "S-F3": sf.SP_F3_RULE.per_round, "S-G3": sf.SP_G3_RULE.per_round, "S-L3": sf.SP_D3_RULES["S-D3"].per_round,
                  **{v: r.per_round for v, r in sf.SP_D3_RULES.items()}}
TABLE_VARIANTS = ("S-A", "S-B")
CONFIRM_GAP_USD = 25                                   # plan 04 §3.13: best of the three minus S-B0 >= $25
CONFIRM_WINS = 4                                       # plan 04 §3.13: S-G3 above S-F3 in >= 4 of the 5 rotations
N_SELLERS, N_BUYERS, N_ROTATIONS = 5, 10, 5            # plan §2.2
DECISIONS_PER_SELLER_MARKET = 30                       # 5 rounds x 6 turns (plan §2.5: "每個 seller 30 個決策")
NO_CALL_MAX = 0.20                                     # plan §2.5 (M4 gate floor)
TOL_PP = 0.02                                          # X1, X2: tested - S-B0 <= +2 percentage points (plan §2.5)
INFRA_MAX = 0.01
TARGET_TOL = 0.02                                      # target-price match: within 2% (plan §2.4)
EPS = 1e-9
GATE_ROTATION = 0
NO_GRADE = "R096 沒有 TA 錨點（ta_anchors: false，沒有 TA seller），grade 不適用；本模組不讀 standings。"
DISCLAIMER = ("探索性 pilot（計畫 §2.5：分段 gate 只決定要不要繼續花 GPU）：GO 不代表 persona 有效，NO-GO 不代表無效，"
              "都不是研究結論。利潤、目標價符合率只描述；每個 persona 只有 5 個 agent-market，不做檢定。")
LIMITS = [
    "5 個 seller 同場、互相競爭；結果只在這個組合下成立，兩個 B0 會以 list price 搶走部分銷量。",
    "對手是公開 TA buyer（thinking 開），不是正式評分的 TA；E1 是公開範例 economy，persona 的價格表就是為它寫的。",
    "沒有 TA seller 錨點，所以沒有 grade；利潤是單一市場的原始值，seller 的市場間 SD 約 $124。",
    "「目標價符合率」只描述 persona 是否被照做（價格在目標價 ±2% 內），不是門檻；SP-C 降價後的價格不在原目標價附近。",
    "X1／X2／M1／M2 沿用 Seller V1 §5 的定義，單位是市場中的決策（每個 seller 每個市場最多 30 個），不是離線重播的 context。",
]


class SellerMarketError(ResearchError):
    pass


@dataclass(frozen=True)
class Study:
    """What differs between R096 and R101: the config, the seats, who is tested, the item list and the texts."""
    run_id: str
    config_path: str
    milestone: str
    item_path: str
    item_sha256: str
    variants: dict
    tested: tuple
    gate_ref: str
    no_grade: str
    disclaimer: str
    limits: tuple
    table_report: bool = False              # R101: report where S-A's E1 table price is applied / above the value
    fidelity: bool = False                  # R103: F1-F5, T1, T2 per seat-market and the thinking-on/off engineering check
    thinking_on: tuple = ()                 # variants whose agent.yaml must say reasoning: true (all others: false)
    # R104 (plan 03 §7.3): the 5-rotation report lists the numbers that decide which wording / multiples are submitted
    usage_pair: tuple = ()                  # (candidate, reference): invalid share and F4 of candidate <= reference
    usage_floor: tuple = ()                 # variants whose pooled no_call, X1, X2 are compared with the gate thresholds
    # R106: the mixed buyer side. ``buyer_types`` = ((type, agent-id seat prefix, seats), ...), "TA" first; empty = 10 TA
    buyer_types: tuple = ()
    low_pair: tuple = ()                    # (low-grade variant, reference) compared descriptively
    half_rule: tuple = ()                   # variants whose per-seat sales to R093 are compared with half those to TA
    # R108 (plan 04 §3.13)
    buyer_surplus: bool = False             # report the per-seat surplus of each buyer type
    confirm_top: tuple = ()                 # the best of these (mean profit) minus S-B0; all of them within the gate floor
    confirm_pair: tuple = ()                # (challenger, incumbent): rotations in which the challenger earns more


R096 = Study(RUN_ID, CONFIG_PATH, MILESTONE, E1_PATH, E1_SHA256, VARIANTS, TESTED, "計畫 §2.5", NO_GRADE, DISCLAIMER,
             tuple(LIMITS))
R101_NO_GRADE = "R101 沒有 TA 錨點（ta_anchors: false，沒有 TA seller），grade 不適用；本模組不讀 standings。"
R101_LIMITS = (
    "5 個 seller 同場、互相競爭；結果只在這個組合下成立，S-B0 以 list price 掛牌，會和 1.15–1.5 倍 list 的席位搶銷量。",
    "對手是公開 TA buyer（thinking 開），不是正式評分的 TA；它回答不了正式 TA buyer 的價格門檻。E6 只用於評估。",
    "沒有 TA seller 錨點，所以沒有 grade；利潤是單一市場的原始值，seller 的市場間 SD 約 $124。",
    "「目標價符合率」只描述 persona 是否被照做（價格在目標價 ±2% 內），不是門檻；降價後的價格不在原目標價附近。",
    "X1／X2／M1／M2 沿用 Seller V1 §5 的定義，單位是市場中的決策（每個 seller 每個市場最多 30 個），不是離線重播的 context。",
    "S-A 只是對照（量 E1 價格表在別的 economy 的誤用），不列入提交候選；SP-D、SP-E 在 E1 沒有市場資料。",
)
R101 = Study("R101", "experiments/R101_seller_persona.yaml", "NP-SELLER2", "scenarios/generated/items_E6.json",
             "sha256:4c0e15ca13315f64f4110a40b56eba5dc3bfb5808fdc601b45998d7cedd24ba2",
             {"S-B0": ("SB0", "agents/example_student/seller/persona_1.md", None),
              "S-C": ("SPC", "personas/np_sp_c2.md", "np_sp_c2"),
              "S-D": ("SPD", "personas/np_sp_d.md", "np_sp_d"),
              "S-E": ("SPE", "personas/np_sp_e.md", "np_sp_e"),
              "S-A": ("SPA", "personas/np_sp_a.md", "np_sp_a")},
             ("S-C", "S-D", "S-E"), "計畫 02 §2.4", R101_NO_GRADE, DISCLAIMER.replace("計畫 §2.5", "計畫 02 §2.4"),
             R101_LIMITS, table_report=True)
R103_NO_GRADE = "R103 沒有 TA 錨點（ta_anchors: false，沒有 TA seller），grade 不適用；本模組不讀 standings。"
R103_LIMITS = (
    "5 個 seller 同場、互相競爭；四個受測席位價格相同，利潤會互相影響，這個設計量的是執行（F1–F5、T1、T2），不是利潤。",
    "對手是公開 TA buyer（thinking 開），不是正式評分的 TA；它回答不了正式 TA buyer 的價格門檻。E7 原本只當訓練資料，這裡是開發用市場。",
    "沒有 TA seller 錨點，所以沒有 grade；利潤是單一市場的原始值。每格只有 5 個席位市場，不做檢定；失誤約每 3 個席位市場出現 1 次，"
    "「5 個都沒出現」仍可能是運氣。",
    "「目標價符合率」只描述 persona 是否被照做（價格在目標價 ±2% 內）；S-D／S-D-T 降價後的價格不在原目標價附近，"
    "S-D2／S-D2-T 以該 round 的規則價計算。",
    "X1／X2／M1／M2 沿用 Seller V1 §5 的定義，單位是市場中的決策（每個 seller 每個市場最多 30 個），不是離線重播的 context。",
    "只測 1.3 倍；修訂寫法在 1.5、1.15 是否一樣有效要下一步確認。提交用的 seller LoRA 是未訓練的，沒有用 thinking 訓練過。",
)
R103 = Study("R103", "experiments/R103_seller_persona.yaml", "NP-SELLER3", "scenarios/generated/items_E7.json",
             "sha256:01b43c24183b54a66647eff490a9639a7a0f9a2447025b64cf35ba1354f47212",
             {"S-B0": ("SB0", "agents/example_student/seller/persona_1.md", None),
              "S-D": ("SPD", "personas/np_sp_d.md", "np_sp_d"),
              "S-D2": ("SPD2", "personas/np_sp_d2.md", "np_sp_d2"),
              "S-D-T": ("SPDT", "personas/np_sp_d.md", "np_sp_d"),
              "S-D2-T": ("SPD2T", "personas/np_sp_d2.md", "np_sp_d2")},
             ("S-D2", "S-D-T", "S-D2-T"), "計畫 03 §2.4", R103_NO_GRADE, DISCLAIMER.replace("計畫 §2.5", "計畫 03 §2.4"),
             R103_LIMITS, fidelity=True, thinking_on=("S-D-T", "S-D2-T"))
R104_NO_GRADE = "R104 沒有 TA 錨點（ta_anchors: false，沒有 TA seller），grade 不適用；本模組不讀 standings。"
R104_DISCLAIMER = ("分段 gate（計畫 03 §7.3）只決定要不要繼續花 GPU：GO 不代表 persona 有效，NO-GO 不代表無效，都不是研究結論。"
                   "利潤、目標價符合率只描述；每個 persona 只有 5 個 agent-market，不做檢定。")
R104_LIMITS = (
    "5 個 seller 同場、互相競爭；結果只在這個組合下成立，利潤會互相影響，不做檢定。",
    "對手是公開 TA buyer（thinking 開），不是正式評分的 TA；它回答不了正式 TA buyer 的價格門檻。E7 是開發用市場，提交前沒有在第二個經濟體驗證。",
    "沒有 TA seller 錨點，所以沒有 grade；利潤是單一市場的原始值。每格只有 5 個席位市場，失誤約每 3 個席位市場出現 1 次，"
    "「5 個都沒出現」仍可能是運氣。",
    "「目標價符合率」只描述 persona 是否被照做（價格在該 round 的規則價 ±2% 內）。",
    "X1／X2／M1／M2 沿用 Seller V1 §5 的定義，單位是市場中的決策（每個 seller 每個市場最多 30 個），不是離線重播的 context。",
    "無效回合比例 =（F1＋F2＋F3 的呼叫數）÷ 回合數；同一次呼叫同時算進 F2 和 F3 時計兩次。S-B0 沒有規則價，只加 F1＋F2。",
    "F4 比的是單位數；各席位的期初單位合計不一定相同（看「／期初單位」）。",
)
R104 = Study("R104", "experiments/R104_seller_persona.yaml", "NP-SELLER4", "scenarios/generated/items_E7.json",
             "sha256:01b43c24183b54a66647eff490a9639a7a0f9a2447025b64cf35ba1354f47212",
             {"S-B0": ("SB0", "agents/example_student/seller/persona_1.md", None),
              "S-D2": ("SPD2", "personas/np_sp_d2.md", "np_sp_d2"),
              "S-D3": ("SPD3", "personas/np_sp_d3.md", "np_sp_d3"),
              "S-C3": ("SPC3", "personas/np_sp_c3.md", "np_sp_c3"),
              "S-E3": ("SPE3", "personas/np_sp_e3.md", "np_sp_e3")},
             ("S-D3", "S-C3", "S-E3"), "計畫 03 §7.3", R104_NO_GRADE, R104_DISCLAIMER, R104_LIMITS, fidelity=True,
             usage_pair=("S-D3", "S-D2"), usage_floor=("S-C3", "S-E3"))
R106_NO_GRADE = "R106 沒有 TA 錨點（ta_anchors: false，沒有 TA seller），grade 不適用；本模組不讀 standings。"
R106_DISCLAIMER = R104_DISCLAIMER.replace("計畫 03 §7.3", "計畫 04 §3.5")
R106_LIMITS = (
    "5 個 seller 同場、互相競爭；結果只在這個組合下成立，利潤會互相影響，不做檢定。",
    "buyer 是 5 個公開 TA ＋ 3 個 R093 ＋ 2 個未訓練 base：R093 與 base 只是代表「會挑的」與「沒練好的」同學，不是正式對手。"
    "E7 是開發用市場，沒有在第二個經濟體驗證。",
    "沒有 TA seller 錨點，所以沒有 grade；利潤是單一市場的原始值。每格只有 5 個席位市場。",
    "每席單位數 = 單位數 ÷（該類 buyer 的席位數 × 市場數）；TA 5 席、R093 3 席、base 2 席，base 的樣本最小。",
    "S-L3 對 S-D3 只差品級，但兩席每個 rotation 拿到不同的庫存組，5 次合計後各拿過每組一次。",
    "「目標價符合率」只描述 persona 是否被照做（價格在該 round 的規則價 ±2% 內）。",
    "X1／X2／M1／M2 沿用 Seller V1 §5 的定義，單位是市場中的決策（每個 seller 每個市場最多 30 個），不是離線重播的 context。",
    "無效回合比例 =（F1＋F2＋F3 的呼叫數）÷ 回合數；S-B0 沒有規則價，只加 F1＋F2。",
)
R106 = Study("R106", "experiments/R106_seller_persona.yaml", "NP2-SELLER", "scenarios/generated/items_E7.json",
             "sha256:01b43c24183b54a66647eff490a9639a7a0f9a2447025b64cf35ba1354f47212",
             {"S-B0": ("SB0", "agents/example_student/seller/persona_1.md", None),
              "S-D3": ("SPD3", "personas/np_sp_d3.md", "np_sp_d3"),
              "S-E3": ("SPE3", "personas/np_sp_e3.md", "np_sp_e3"),
              "S-G3": ("SPG3", "personas/np_sp_g3.md", "np_sp_g3"),
              "S-L3": ("SPL3", "personas/np_sp_l3.md", "np_sp_l3")},
             ("S-D3", "S-E3", "S-G3", "S-L3"), "計畫 04 §3.5", R106_NO_GRADE, R106_DISCLAIMER, R106_LIMITS, fidelity=True,
             buyer_types=(("TA", "ta", 5), ("R093", "BR93", 3), ("base", "BB0", 2)), low_pair=("S-L3", "S-D3"),
             half_rule=("S-D3", "S-E3", "S-G3", "S-L3"))
R108_NO_GRADE = "R108 沒有 TA 錨點（ta_anchors: false，沒有 TA seller），grade 不適用；本模組不讀 standings。"
R108_DISCLAIMER = R104_DISCLAIMER.replace("計畫 03 §7.3", "計畫 04 §3.13")
R108_LIMITS = (
    R106_LIMITS[0],
    "buyer 是 5 個公開 TA ＋ 3 個 R093 ＋ 2 個未訓練 base：R093 與 base 只是代表「會挑的」與「沒練好的」同學，不是正式對手。"
    "E6 只用於評估；與 R106（E7）比較時，經濟體和一個席位（S-L3 換成 S-F3）都不同。",
    R106_LIMITS[2],
    "每席單位數與每席 surplus 的分母是（該類 buyer 的席位數 × 市場數）；TA 5 席、R093 3 席、base 2 席，base 的樣本最小。",
    "buyer surplus =（gained_utility − spent）÷ 100；同一個市場裡的 10 席面對同一組 seller，不能當獨立樣本。",
    *R106_LIMITS[5:],
)
R108 = Study("R108", "experiments/R108_seller_persona.yaml", "NP2-CONFIRM", R101.item_path, R101.item_sha256,
             {"S-B0": ("SB0", "agents/example_student/seller/persona_1.md", None),
              "S-D3": ("SPD3", "personas/np_sp_d3.md", "np_sp_d3"),
              "S-F3": ("SPF3", "personas/np_sp_f3.md", "np_sp_f3"),
              "S-E3": ("SPE3", "personas/np_sp_e3.md", "np_sp_e3"),
              "S-G3": ("SPG3", "personas/np_sp_g3.md", "np_sp_g3")},
             ("S-D3", "S-F3", "S-E3", "S-G3"), "計畫 04 §3.13", R108_NO_GRADE, R108_DISCLAIMER, R108_LIMITS, fidelity=True,
             buyer_types=R106.buyer_types, buyer_surplus=True, confirm_top=("S-D3", "S-F3", "S-E3"),
             confirm_pair=("S-G3", "S-F3"))
STUDIES = {"R096": R096, "R101": R101, "R103": R103, "R104": R104, "R106": R106, "R108": R108}
# the student buyer groups of a mixed study: type -> (LoRA path, pinned hash); the persona is the official one
BUYER_LORAS = {"R093": (R093_ADAPTER, R093_ADAPTER_SHA256), "base": (B0_ADAPTER, B0_ADAPTER_SHA256)}


def get_study(study: "Study | str | None") -> Study:
    if study is None:
        return R096
    if isinstance(study, Study):
        return study
    if study not in STUDIES:
        raise SellerMarketError(f"unknown study {study!r}; known: {sorted(STUDIES)}")
    return STUDIES[study]


# ======================================================================================= config / check ===

def load_r096(repo_root: Path, path: str = CONFIG_PATH) -> ExperimentConfig:
    return load_config(repo_root / path)


def check_config(cfg: ExperimentConfig, repo_root: Path, registry_path: Optional[Path] = None,
                 study: "Study | str | None" = None) -> dict[str, Any]:
    """The design rules of §2.2 / §2.3 on the config; raises listing every problem."""
    from .registry import FrozenRegistry
    st = get_study(study)
    RUN_ID, MILESTONE, VARIANTS, N = st.run_id, st.milestone, st.variants, len(st.variants)
    reg = FrozenRegistry(registry_path or repo_root / "experiments/frozen_registry.json", base_dir=repo_root)
    problems: list[str] = []
    if cfg.run_id != RUN_ID or cfg.milestone != MILESTONE:
        problems.append(f"run_id/milestone must be {RUN_ID}/{MILESTONE}, got {cfg.run_id}/{cfg.milestone}")
    if (cfg.role, cfg.phase, cfg.rotate, cfg.seed) != ("seller", 1, True, 0):
        problems.append(f"must be seller, phase 1, rotate true, seed 0, got {(cfg.role, cfg.phase, cfg.rotate, cfg.seed)}")
    if cfg.ta_anchors is not False:
        problems.append("ta_anchors must be false (else the engine adds 3 TA sellers: 10 markets, not 5)")
    if cfg.item_list.path != st.item_path or cfg.item_list.sha256 != st.item_sha256 or \
            hash_path(repo_root / st.item_path) != st.item_sha256:
        problems.append(f"item list must be {st.item_path} pinned {st.item_sha256}")
    if cfg.allow_holdout:
        problems.append("allow_holdout must stay false")
    by = {v.name: v for v in cfg.variants}
    if sorted(by) != sorted(VARIANTS) or len(cfg.variants) != N:
        problems.append(f"variants must be {list(VARIANTS)}, got {[v.name for v in cfg.variants]}")
    for name, (seat, pfile, reg_name) in VARIANTS.items():
        v = by.get(name)
        if v is None:
            continue
        if v.replicas != 1 or (v.seat_name or v.name) != seat:
            problems.append(f"{name}: replicas 1 and seat {seat} expected")
        if v.lora_ref.path != SELLER_LORA or v.lora_ref.sha256 != hash_path(repo_root / SELLER_LORA):
            problems.append(f"{name}: LoRA must be the identity adapter {SELLER_LORA} pinned by its hash")
        if v.persona_ref.path != pfile or v.persona_ref.sha256 != hash_path(repo_root / pfile):
            problems.append(f"{name}: persona must be {pfile} pinned by its hash")
        if v.reasoning != (name in st.thinking_on):
            problems.append(f"{name}: reasoning must be {name in st.thinking_on} (thinking {'on' if name in st.thinking_on else 'off'}), "
                            f"got {v.reasoning}")
        if reg_name is not None:
            e = reg.entries.get(reg_name)
            if e is None:
                cmd = {sp.SP_G3_REGISTRY_NAME: "register-g3 for np_sp_g3",
                       sp.SP_L3_REGISTRY_NAME: "register-l3 for np_sp_l3"}.get(reg_name) or (
                    "register-d3 for np_sp_c3 / np_sp_d3 / np_sp_e3" if reg_name in sp.SP_D3_REGISTRY_NAMES.values()
                    else "register-d2 for np_sp_d2")
                problems.append(f"{name}: persona {reg_name} ({pfile}) is not in experiments/frozen_registry.json yet; "
                                f"it is registered only after the user has approved its text "
                                f"(python -m adlresearch.sellerpersona {cmd})")
            elif e["kind"] != "persona" or e["path"] != pfile or e["sha256"] != v.persona_ref.sha256:
                problems.append(f"{name}: {pfile} is not frozen as {reg_name} with the pinned hash")
    problems += buyer_mix_problems(cfg, repo_root, st)
    if problems:
        raise SellerMarketError(f"{RUN_ID} config rules: " + "; ".join(problems))
    return {"ok": True, "config_hash": config_hash(cfg)}


def buyer_mix_problems(cfg: ExperimentConfig, repo_root: Path, study: "Study | str | None" = None) -> list[str]:
    """The buyer side the study registers: none (10 TA) or exactly ``buyer_types`` with the pinned adapters and the
    official buyer persona."""
    st = get_study(study)
    if not st.buyer_types:
        return [] if cfg.buyer_mix is None else ["buyer_mix must be unset (10 TA buyers)"]
    mix = cfg.buyer_mix
    want = {t: (seat, n) for t, seat, n in st.buyer_types}
    if mix is None:
        return [f"buyer_mix must be set: {want}"]
    out = []
    if mix.ta_buyers != want["TA"][1]:
        out.append(f"buyer_mix.ta_buyers must be {want['TA'][1]}, got {mix.ta_buyers}")
    got = {g.name: g for g in mix.groups}
    if sorted(got) != sorted(t for t in want if t != "TA"):
        return out + [f"buyer_mix groups must be {[t for t in want if t != 'TA']}, got {list(got)}"]
    for name, g in got.items():
        seat, n = want[name]
        if (g.seat_name, g.replicas) != (seat, n):
            out.append(f"buyer_mix {name}: seat {seat} and {n} replicas expected, got {g.seat_name} / {g.replicas}")
        path, sha = BUYER_LORAS[name]
        if g.lora_ref.path != path or g.lora_ref.sha256 != sha:
            out.append(f"buyer_mix {name}: LoRA must be {path} pinned {sha}")
        elif not (repo_root / path).is_dir() or hash_path(repo_root / path) != sha:
            out.append(f"buyer_mix {name}: {path} is missing or does not hash to {sha}")
        if g.persona_ref.path != BUYER_PERSONA or g.persona_ref.sha256 != hash_path(repo_root / BUYER_PERSONA):
            out.append(f"buyer_mix {name}: persona must be {BUYER_PERSONA} pinned by its hash")
    return out


def buyer_type_of(agent: str, study: "Study | str | None") -> Optional[str]:
    """Engine buyer id -> buyer type of the study (``ta_buyer...`` -> TA, ``BR93_r1_buyer_p1`` -> R093)."""
    prefix = str(agent).split("_")[0]
    return next((t for t, seat, _ in get_study(study).buyer_types if seat == prefix), None)


def buyers_problem(buyers: list[str], study: "Study | str | None" = None) -> Optional[str]:
    """None when the market's buyers are the study's composition (10 TA, or the mixed types' seat counts)."""
    st = get_study(study)
    if not st.buyer_types:
        ok = len(buyers) == N_BUYERS and all(b.startswith("ta_buyer") for b in buyers)
        return None if ok else f"{len(buyers)} buyers, expected {N_BUYERS} public TA buyers"
    got = Counter(buyer_type_of(b, st) for b in buyers)
    want = {t: n for t, _, n in st.buyer_types}
    ok = got == want and len(set(buyers)) == N_BUYERS and all(b.startswith("ta_buyer") for b in buyers
                                                             if buyer_type_of(b, st) == "TA")
    return None if ok else f"buyers by type {dict(got)}, expected {want}"


def seat_plan_problems(plan: list[dict[str, Any]], study: "Study | str | None" = None) -> list[str]:
    """§2.2 / §2.5 on an engine plan [{market, sellers, buyers}]: 5 markets (rotation 0-4), each with exactly the 5
    seller seats and 10 TA buyers, no TA seller."""
    out: list[str] = []
    seats = sorted(s for s, _, _ in get_study(study).variants.values())
    if len(plan) != N_ROTATIONS:
        out.append(f"{len(plan)} markets, expected {N_ROTATIONS}")
    if sorted(p["market"] for p in plan) != [f"e0_m0_r{k}" for k in range(N_ROTATIONS)]:
        out.append(f"markets are {sorted(p['market'] for p in plan)}, expected rotations 0-{N_ROTATIONS - 1}")
    for p in plan:
        got = sorted(re.sub(r"_r\d+_seller_p\d+$", "", s) for s in p["sellers"])
        if got != seats:
            out.append(f"{p['market']}: seller seats {got}, expected {seats}")
        bad = buyers_problem(list(p["buyers"]), study)
        if bad:
            out.append(f"{p['market']}: {bad}")
    return out


def stock_groups_problems(stocks: dict[str, dict[str, dict[str, int]]]) -> list[str]:
    """stocks[seat][market] = the seat's stock at the start. Each seat must hold N_ROTATIONS different stock
    groups over the rotations, and each market N_SELLERS different ones."""
    out = []
    for seat, per in sorted(stocks.items()):
        if len({json.dumps(v, sort_keys=True) for v in per.values()}) != N_ROTATIONS:
            out.append(f"{seat}: fewer than {N_ROTATIONS} different stock groups over {sorted(per)}")
    markets = sorted({m for per in stocks.values() for m in per})
    for m in markets:
        if len({json.dumps(per[m], sort_keys=True) for per in stocks.values()}) != N_SELLERS:
            out.append(f"{m}: the {N_SELLERS} seats do not hold {N_SELLERS} different stock groups")
    return out


def stock_groups_of_run(run_dir: Path) -> dict[str, dict[str, dict[str, int]]]:
    """seat -> market -> stock at the start, from the recorded ``agents.jsonl`` situations."""
    out: dict[str, dict[str, dict[str, int]]] = defaultdict(dict)
    for mdir in sorted(p for p in (run_dir / "markets").iterdir() if p.is_dir()):
        for a in ex._jsonl(mdir / "agents.jsonl"):
            if a.get("role") == "seller" and not str(a["agent"]).startswith("ta_"):
                stock = {p: int(n) for p, n in (a["situation"].get("your_stock") or {}).items() if int(n or 0) > 0}
                out[str(a["owner"]).split("_")[0]][mdir.name] = stock
    return dict(out)


def check(repo_root: Path, registry_path: Optional[Path] = None, scratch: str = "tmp/sellermarket_check",
          study: "Study | str | None" = None) -> dict[str, Any]:
    """CPU: config rules, engine dry-run seat plan, and (one mock-LLM engine run, seconds) the stock groups."""
    import shutil
    from .budget import BudgetLedger
    from .launch import check_launch
    from . import materialize as mz
    from .registry import FrozenRegistry
    st = get_study(study)
    RUN_ID = st.run_id
    if st is not R096 and scratch == "tmp/sellermarket_check":
        scratch = f"{scratch}_{st.run_id}"                    # a study's check never shares a scratch dir with R096's
    cfg = load_r096(repo_root, st.config_path)
    rules = check_config(cfg, repo_root, registry_path, st)
    reg = FrozenRegistry(registry_path or repo_root / "experiments/frozen_registry.json", base_dir=repo_root)
    sc = repo_root / scratch
    shutil.rmtree(sc, ignore_errors=True)
    plan = check_launch(cfg, ledger=BudgetLedger(sc / "ledger"), registry=reg, base_dir=repo_root)
    out_root = f"{scratch}/materialized"
    res = mz.run_all(cfg, plan, repo_root=repo_root, runs_dir=sc / "runs", out_root=out_root,
                     expect_students=len(st.variants))
    try:
        seat_problems = seat_plan_problems(res["seats"]["plan"], st)
        stocks = stock_groups_of_run(Path(res["run_dir"]))
        stock_problems = stock_groups_problems(stocks)
        if seat_problems or stock_problems:
            raise SellerMarketError(f"{RUN_ID} seat plan: " + "; ".join(seat_problems + stock_problems))
        return {**rules, "markets": len(res["seats"]["plan"]), "expected": res["seats"]["expected"],
                "plan": res["seats"]["plan"], "stock_groups": {s: len(v) for s, v in stocks.items()},
                "distinct_stock_groups_per_seat": {
                    s: len({json.dumps(x, sort_keys=True) for x in v.values()}) for s, v in stocks.items()}}
    finally:
        shutil.rmtree(sc, ignore_errors=True)


# ============================================================================================ analysis ===

def _cents(x: Any) -> int:
    return round(float(x) * 100)


def parse_table(persona_text: str) -> dict[str, tuple[int, int]]:
    """{product: (cost cents, board price cents)} from a persona's PRICE TABLE (empty for personas without one)."""
    return {pid: (_cents(c), _cents(p)) for pid, c, p in
            re.findall(r"(P\d+) cost (\d+(?:\.\d+)?) -> (\d+(?:\.\d+)?)", persona_text)}


def target_price_cents(variant: str, persona_text: str, pid: str, cost_cents: int, list_cents: int,
                       rnd: Optional[int] = None) -> Optional[int]:
    """The price the persona prescribes for a first listing: the table price when the cost matches (rule 1; S-A, S-B),
    else its multiple of the list price (1.5 for S-A / S-B / S-C, 1.3 for S-D, 1.15 for S-E). None for the official
    example personas (they prescribe nothing). SP-D2 (S-D2, S-D2-T): the round's multiple x list, not below 1.1 x cost;
    ``rnd`` (1-5) is then required."""
    per_round = ROUND_MULTIPLE.get(variant)
    if per_round is not None:
        if rnd is None:
            raise SellerMarketError(f"{variant}: the target price depends on the round")
        return max(round(per_round[min(max(rnd, 1), len(per_round)) - 1] * list_cents), round(sf.MIN_MARKUP * cost_cents))
    mult = LIST_MULTIPLE.get(variant)
    if mult is None:
        return None
    row = parse_table(persona_text).get(pid) if variant in TABLE_VARIANTS else None
    if row is not None and row[0] == cost_cents:
        return row[1]
    return round(mult * list_cents)


def matches_target(price_cents: int, target_cents: Optional[int]) -> Optional[bool]:
    if target_cents is None:
        return None
    return abs(price_cents - target_cents) <= TARGET_TOL * target_cents + EPS


def _seat_of(agent: str) -> str:
    return agent.split("_")[0]


def _variant_of_seat(seat: str, study: "Study | str | None" = None) -> Optional[str]:
    return next((v for v, (s, _, _) in get_study(study).variants.items() if s == seat), None)


def decisions_of(events: list[dict[str, Any]], agent: str, agents: dict[str, dict[str, Any]]
                 ) -> list[dict[str, Any]]:
    """One row per seller turn of ``agent``: the seller_replay scores of the action (M1, M2, X1, X2) plus turn flags.
    The observation gets the same-tick stock restore the Seller V1 loader applies (plan §12 revision 3)."""
    ag = agents[agent]
    sit = ag["situation"]
    restore = sr.same_tick_sales(events)
    seen: set[Any] = set()
    out = []
    for i, e in enumerate(events):
        if e.get("type") != "turn" or e.get("role") != "seller" or e.get("agent") != agent:
            continue
        llm = e.get("llm") or {}
        outcome = llm.get("outcome")
        forced = outcome == "round_budget_used"
        infra = outcome not in (None, "accepted") and not forced
        decision = not forced and not infra
        obs = sr.restore_stock(e["observation"], restore.get(i, {}))
        stock = (obs.get("you") or {}).get("stock") or {}
        never = frozenset(p for p, n in stock.items() if int(n or 0) > 0 and p not in seen)
        groups = frozenset({"G-all"} | ({"G-unlisted"} if never else set()))
        c = SimpleNamespace(ctx=SimpleNamespace(obs=obs, agent=agent), situation=sit, groups=groups,
                            never_listed=never, tid=f"{agent}/{e.get('tick')}")
        row = {"tool": e.get("tool"), "args": e.get("args") if isinstance(e.get("args"), dict) else {},
               "persona": agent, "k": 0, "infra": infra, "usage": llm.get("usage"), "tid": c.tid}
        sc = sr.score_row(c, row) if decision else {}
        res = e.get("result") if isinstance(e.get("result"), dict) else {}
        out.append({"tick": e.get("tick"), "round": e.get("round"), "tool": e.get("tool"), "args": row["args"],
                    "decision": decision, "forced": forced, "infra": infra, "ok": bool(res.get("ok")),
                    "no_call": int(decision and not e.get("tool")),
                    **{k: sc.get(k) for k in ("m1", "m2", "m2_status", "x1", "x2")}})
        if e.get("tool") == "set_price" and res.get("ok"):
            seen.add(row["args"].get("product_id"))
    return out


def seat_market_record(mdir: Path, agent: str, variant: str, persona_text: str, table_report: bool = False,
                       fidelity: bool = False, study: "Study | str | None" = None) -> dict[str, Any]:
    """Everything §2.4 asks for, for one seller in one market."""
    agents = {a["agent"]: a for a in ex._jsonl(mdir / "agents.jsonl")}
    events = ex._jsonl(mdir / "events.jsonl")
    fin = json.loads((mdir / "final.json").read_text(encoding="utf-8"))
    seller = next(s for s in fin["sellers"] if s["id"] == agent)
    prods = {p["product_id"]: p for p in fin["schema"]["products"]}
    val = {pid: round(p["utility"][0] * 100) for pid, p in prods.items()}
    rows = decisions_of(events, agent, agents)
    dec = [r for r in rows if r["decision"]]
    scored = [r["m2"] for r in dec if r["m2_status"] == "scored" and r["m2"] is not None]
    trades = [t for t in fin["trades"] if t["seller"] == agent]
    units = sum(t["qty"] for t in trades)
    profit = seller["revenue"] - seller["cost_of_sold"]
    gain_sold = sum((val[t["product"]] - seller["cost"][t["product"]]) * t["qty"] for t in trades)
    init = {p: q for p, q in seller["initial_stock"].items() if q > 0}
    first: dict[str, int] = {}
    for r in rows:
        if r["tool"] == "set_price" and r["ok"]:
            first.setdefault(r["args"].get("product_id"), int(r["tick"]))
    t_end = max((int(r["tick"]) for r in rows), default=0) + 1
    w = {p: (val[p] - seller["cost"][p]) * q for p, q in init.items()}
    sit = agents[agent]["situation"]
    lst = {p["product_id"]: _cents(p["list_price"]) for p in sit.get("products", [])}
    sets = [r for r in rows if r["tool"] == "set_price" and r["ok"]]
    hits = []
    for r in sets:
        pid = r["args"].get("product_id")
        tgt = target_price_cents(variant, persona_text, pid, _cents(sit["your_unit_cost"][pid]), lst[pid], r.get("round"))
        m = matches_target(_cents(r["args"]["price"]), tgt)
        if m is not None:
            hits.append(m)
    extra: dict[str, Any] = {}
    if fidelity:
        extra["fidelity"] = sf.seat_market_fidelity(mdir, agent, sf.SEAT_RULES.get(variant, sf.NO_RULE))
    if table_report:
        # R101: where the persona's E1 price table applies in this economy (same id and same unit cost = rule 1 fires)
        # and where that table price is above the buyer value of the product (no buyer would pay it).
        tbl = parse_table(persona_text)
        applied = sorted(p for p in init if p in tbl and tbl[p][0] == _cents(sit["your_unit_cost"][p]))
        above = [p for p in applied if tbl[p][1] > val[p]]
        extra = {"table_applied": len(applied), "table_above_value": len(above),
                 "table_applied_ids": applied, "table_above_value_ids": above}
    st = get_study(study)
    if st.buyer_types:
        extra.update(mixed_record(fin, seller, events, agent, st))
    return {
        **extra,
        "market": mdir.name, "agent": agent, "variant": variant,
        "turns": len(rows), "decisions": len(dec), "forced": sum(r["forced"] for r in rows),
        "infra": sum(r["infra"] for r in rows),
        "no_call": sum(r["no_call"] for r in dec), "x1": sum(r["x1"] for r in dec), "x2": sum(r["x2"] for r in dec),
        "m1": sum(r["m1"] for r in dec), "m2_scored": len(scored), "m2_sum": sum(scored),
        "tools": dict(Counter((r["tool"] or "no_call") for r in dec)),
        "profit": profit / 100, "units": units, "profit_per_unit": (profit / 100 / units) if units else None,
        "gain_share": (profit / gain_sold) if gain_sold else None,
        "gain_weighted_listing_tick": (sum(w[p] * first.get(p, t_end) for p in init) / sum(w.values()))
        if init and sum(w.values()) else None,
        "set_price_ok": len(sets), "target_match": sum(hits), "target_n": len(hits),
        "target_match_rate": (sum(hits) / len(hits)) if hits else None,
    }


def mixed_record(fin: dict[str, Any], seller: dict[str, Any], events: list[dict[str, Any]], agent: str,
                 study: "Study | str") -> dict[str, Any]:
    """R106, one seller in one market: units and revenue (cents) per buyer type, and the low-grade numbers: trades of
    products whose quality varies, successful set_price calls on them (and how many said ``grade: "low"``), the reviews
    the seller received, and the buyers that received a low-grade unit (and bought from this seller again later)."""
    st = get_study(study)
    by = {t: {"units": 0, "revenue_cents": 0} for t, _, _ in st.buyer_types}
    low_cost = seller.get("low_cost") or {}
    q = {"units": 0, "revenue_cents": 0, "profit_cents": 0, "low_units": 0}
    mine = sorted((t for t in fin["trades"] if t["seller"] == agent), key=lambda t: (t["tick"], int(t["id"][1:])))
    for t in mine:
        kind = buyer_type_of(t["buyer"], st)
        if kind is None:
            raise SellerMarketError(f"{agent}: trade {t['id']} with a buyer of no registered type: {t['buyer']}")
        by[kind]["units"] += t["qty"]
        by[kind]["revenue_cents"] += t["price"] * t["qty"]
        if t["product"] in low_cost:
            low = t["grade"] == "low"
            q["units"] += t["qty"]
            q["revenue_cents"] += t["price"] * t["qty"]
            q["profit_cents"] += (t["price"] - (low_cost if low else seller["cost"])[t["product"]]) * t["qty"]
            q["low_units"] += t["qty"] if low else 0
    got_low: set[str] = set()
    again: set[str] = set()
    for t in mine:                                            # in trade order
        if t["buyer"] in got_low:
            again.add(t["buyer"])
        if t["grade"] == "low":
            got_low.add(t["buyer"])
    sets = [e for e in events if e.get("type") == "turn" and e.get("agent") == agent and e.get("tool") == "set_price"
            and (e.get("result") or {}).get("ok") and (e.get("args") or {}).get("product_id") in low_cost]
    ratings = [r["rating"] for r in fin["reviews"] if r["seller"] == agent]
    q.update(set_price=len(sets), set_price_low=sum(str(e["args"].get("grade") or "").lower() == "low" for e in sets),
             reviews=len(ratings), rating_sum=sum(ratings), low_buyers=len(got_low), low_buyers_again=len(again))
    return {"by_buyer": by, "quality": q}


def pool_mixed(recs: list[dict[str, Any]], study: "Study | str") -> dict[str, Any]:
    """One variant's mixed-buyer records pooled: per-seat units = units / (seats of the type x markets)."""
    st = get_study(study)
    n = len(recs)
    by = {}
    for t, _, seats in st.buyer_types:
        units = sum(r["by_buyer"][t]["units"] for r in recs)
        rev = sum(r["by_buyer"][t]["revenue_cents"] for r in recs)
        by[t] = {"seats": seats, "units": units, "units_per_seat": _rate(units, seats * n),
                 "mean_price": _rate(rev / 100, units)}
    q = {k: sum(r["quality"][k] for r in recs) for k in recs[0]["quality"]} if recs else {}
    if q:
        q.update(mean_price=_rate(q["revenue_cents"] / 100, q["units"]), profit=q["profit_cents"] / 100,
                 low_set_price_share=_rate(q["set_price_low"], q["set_price"]),
                 mean_rating=_rate(q["rating_sum"], q["reviews"]))
    return {"markets": n, "by_buyer": by, "quality": q}


def half_rule(mixed: dict[str, dict[str, Any]], variants: tuple) -> dict[str, Any]:
    """Plan 04 §3.5: does a variant sell fewer units per R093 seat than half the units per TA seat? Integer comparison
    (units x seats), so no float tolerance. None when it sold nothing to the TA buyers."""
    out = {}
    for v in variants:
        r93, ta = mixed[v]["by_buyer"]["R093"], mixed[v]["by_buyer"]["TA"]
        below = None if ta["units"] == 0 else 2 * r93["units"] * ta["seats"] < ta["units"] * r93["seats"]
        out[v] = {"r093_units_per_seat": r93["units_per_seat"], "ta_units_per_seat": ta["units_per_seat"],
                  "below_half": below}
    return out


def buyer_surplus(mdirs: list[Path], study: "Study | str") -> dict[str, Any]:
    """R108: surplus = (gained_utility - spent) / 100 of every buyer seat (``final.json`` is in cents), averaged per seat
    of each type: within each rotation, and over all the rotations' seat-markets."""
    st = get_study(study)
    types = [t for t, _, _ in st.buyer_types]
    total = {t: [0, 0] for t in types}                        # type -> [surplus cents, seat-markets]
    per: dict[int, dict[str, Any]] = {}
    for m in sorted(mdirs, key=lambda p: rotation_of(p.name)):
        cur = {t: [0, 0] for t in types}
        for b in json.loads((m / "final.json").read_text(encoding="utf-8"))["buyers"]:
            kind = buyer_type_of(b["id"], st)
            if kind is None:
                raise SellerMarketError(f"{m.name}: a buyer of no registered type: {b['id']}")
            cur[kind][0] += b["gained_utility"] - b["spent"]
            cur[kind][1] += 1
        for t in types:
            total[t] = [total[t][0] + cur[t][0], total[t][1] + cur[t][1]]
        per[rotation_of(m.name)] = {t: {"seat_markets": n, "surplus_per_seat": _rate(c / 100, n)}
                                    for t, (c, n) in cur.items()}
    return {"total": {t: {"seat_markets": n, "surplus_per_seat": _rate(c / 100, n)} for t, (c, n) in total.items()},
            "per_rotation": per}


def confirm_reading(recs: list[dict[str, Any]], by_variant: dict[str, dict[str, Any]], study: "Study | str"
                    ) -> dict[str, Any]:
    """Plan 04 §3.13, over all 5 rotations: numbers and whether each condition holds, no conclusion. Profits are compared
    in whole cents, so a gap of exactly $25 counts and a tie in a rotation is not "higher"."""
    st = get_study(study)
    cents = {(r["variant"], rotation_of(r["market"])): round(r["profit"] * 100) for r in recs}
    rots = sorted({k for _, k in cents})
    n = len(rots)
    total = {v: sum(cents[v, k] for k in rots) for v in (*st.confirm_top, BASELINE)}
    best = max(st.confirm_top, key=lambda v: total[v])        # a tie keeps the first one listed
    gap = total[best] - total[BASELINE]
    floor = gate_rule({v: by_variant[v] for v in st.confirm_top}, by_variant[BASELINE])["per_persona"]
    top = {"candidates": list(st.confirm_top), "best": best, "rotations": n,
           "profit_mean": {v: total[v] / 100 / n for v in total}, "gap": gap / 100 / n,
           "gap_ok": gap >= CONFIRM_GAP_USD * 100 * n, "floor": floor,
           "all_in_floor": all(r["pass"] for r in floor.values())}
    top["both"] = top["gap_ok"] and top["all_in_floor"]
    a, b = st.confirm_pair
    wins = [k for k in rots if cents[a, k] > cents[b, k]]
    return {"top": top, "pair": {"challenger": a, "incumbent": b, "rotations": rots,
                                 "profit": {v: [cents[v, k] / 100 for k in rots] for v in (a, b)},
                                 "higher_in": wins, "wins": len(wins), "enough": len(wins) >= CONFIRM_WINS}}


def mixed_buyer_checks(mdirs: list[Path], manifests: dict[str, Any], cfg: ExperimentConfig, repo_root: Path,
                       study: "Study | str") -> list[str]:
    """The student buyers of a mixed study: the manifest records them with the pinned LoRA / persona hashes, and every
    one of their system prompts carries the official buyer persona."""
    from .diag import extract_persona
    st = get_study(study)
    out = []
    want = {g.name: (g.replicas, g.lora_ref.sha256, g.persona_ref.sha256) for g in cfg.buyer_mix.groups}
    got = manifests.get("extra_buyers") or []
    for name, (n, lora, persona) in want.items():
        rows = [a for a in got if a["group"] == name]
        if len(rows) != n or any((a["lora_hash"], a["persona_hash"]) != (lora, persona) for a in rows):
            out.append(f"manifest extra_buyers {name}: {len(rows)} seats or hashes differ from the config")
    text = (repo_root / BUYER_PERSONA).read_text(encoding="utf-8").strip()
    for m in mdirs:
        for a in ex._jsonl(m / "agents.jsonl"):
            if a.get("role") == "buyer" and buyer_type_of(a["agent"], st) not in (None, "TA") \
                    and a.get("controller") != "mock" \
                    and (not a.get("system_prompt") or extract_persona(a["system_prompt"]) != text):
                out.append(f"{m.name}/{a['agent']}: buyer persona is not {BUYER_PERSONA}")
    return out


def _rate(num: float, den: float) -> Optional[float]:
    return num / den if den else None


def pool(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool one variant's records (decision-level rates are sums over decisions)."""
    d = sum(r["decisions"] for r in recs)
    tools: Counter = Counter()
    for r in recs:
        tools.update(r["tools"])
    ppu = [r["profit_per_unit"] for r in recs if r["profit_per_unit"] is not None]
    return {"markets": len(recs), "decisions": d, "turns": sum(r["turns"] for r in recs),
            "infra_share": _rate(sum(r["infra"] for r in recs), sum(r["turns"] for r in recs)),
            "no_call_rate": _rate(sum(r["no_call"] for r in recs), d), "x1_rate": _rate(sum(r["x1"] for r in recs), d),
            "x2_rate": _rate(sum(r["x2"] for r in recs), d), "m1_rate": _rate(sum(r["m1"] for r in recs), d),
            "m2_mean": _rate(sum(r["m2_sum"] for r in recs), sum(r["m2_scored"] for r in recs)),
            "m2_scored": sum(r["m2_scored"] for r in recs),
            "profit_mean": _rate(sum(r["profit"] for r in recs), len(recs)),
            "units_mean": _rate(sum(r["units"] for r in recs), len(recs)),
            "profit_per_unit_mean": _rate(sum(ppu), len(ppu)),
            "gain_share_mean": _rate(sum(r["gain_share"] for r in recs if r["gain_share"] is not None),
                                     sum(1 for r in recs if r["gain_share"] is not None)),
            "gain_weighted_listing_tick_mean": _rate(
                sum(r["gain_weighted_listing_tick"] for r in recs if r["gain_weighted_listing_tick"] is not None),
                sum(1 for r in recs if r["gain_weighted_listing_tick"] is not None)),
            "tools": dict(tools),
            "target_match_rate": _rate(sum(r["target_match"] for r in recs), sum(r["target_n"] for r in recs)),
            "target_n": sum(r["target_n"] for r in recs)}


def rotation_of(market: str) -> int:
    return int(re.search(r"_r(\d+)$", market).group(1))        # type: ignore[union-attr]


def paired_diffs(recs: list[dict[str, Any]], study: "Study | str | None" = None
                 ) -> dict[str, dict[str, list[Optional[float]]]]:
    """Per variant other than S-B0: (variant - S-B0) in the same market, for each rotation, ordered by rotation.
    Five values, no CI (plan §2.4)."""
    by = {(rotation_of(r["market"]), r["variant"]): r for r in recs}
    rots = sorted({k[0] for k in by})
    out: dict[str, dict[str, list[Optional[float]]]] = {}
    for v in get_study(study).variants:
        if v == BASELINE:
            continue
        pr, pu = [], []
        for k in rots:
            a, b = by.get((k, v)), by.get((k, BASELINE))
            pr.append(None if a is None or b is None else round(a["profit"] - b["profit"], 6))
            ppa = None if a is None or b is None or a["profit_per_unit"] is None or b["profit_per_unit"] is None \
                else round(a["profit_per_unit"] - b["profit_per_unit"], 6)
            pu.append(ppa)
        out[v] = {"rotations": rots, "profit": pr, "profit_per_unit": pu}                       # type: ignore[dict-item]
    return out


def gate_rule(tested: dict[str, dict[str, Any]], base: dict[str, Any]) -> dict[str, Any]:
    """Plan §2.5 on rotation-0 pooled metrics: a tested persona passes when no_call <= 20% and X1, X2 are each at most
    S-B0 + 2 percentage points. GO if any passes, else NO-GO. (INVALID is decided before, on engineering.)"""
    per = {}
    for v, m in tested.items():
        d1, d2 = m["x1_rate"] - base["x1_rate"], m["x2_rate"] - base["x2_rate"]
        ok = {"no_call": m["no_call_rate"] <= NO_CALL_MAX + EPS, "x1": d1 <= TOL_PP + EPS, "x2": d2 <= TOL_PP + EPS}
        per[v] = {"no_call_rate": m["no_call_rate"], "x1_diff": d1, "x2_diff": d2, "checks": ok,
                  "pass": all(ok.values())}
    passed = [v for v, r in per.items() if r["pass"]]
    return {"per_persona": per, "passed": passed, "verdict": "GO" if passed else "NO-GO"}


def usage_reading(by_variant: dict[str, dict[str, Any]], fidelity: dict[str, dict[str, Any]],
                  study: "Study | str") -> dict[str, Any]:
    """Plan 03 §7.3, over all 5 rotations: numbers and whether each condition holds, no conclusion. The pair: the
    candidate's invalid share and never-listed units are each at most the reference's (same market). The floor seats:
    pooled no_call, X1 - S-B0 and X2 - S-B0 within the gate thresholds."""
    st = get_study(study)
    cand, ref = st.usage_pair
    pair: dict[str, Any] = {"candidate": cand, "reference": ref}
    for k in ("invalid_share", "f4"):
        a, b = fidelity[cand][k], fidelity[ref][k]
        pair[k] = {cand: a, ref: b, "not_higher": a <= b + EPS}
    for k in ("invalid_calls", "turns", "f4_of"):
        pair[k] = {cand: fidelity[cand][k], ref: fidelity[ref][k]}
    pair["both_not_higher"] = pair["invalid_share"]["not_higher"] and pair["f4"]["not_higher"]
    floor = gate_rule({v: by_variant[v] for v in st.usage_floor}, by_variant[BASELINE])["per_persona"]
    return {"pair": pair, "floor": floor}


def engineering(recs: list[dict[str, Any]], manifests: dict[str, Any], mdirs: list[Path], cfg: ExperimentConfig,
                repo_root: Path, expect_rotations: list[int], allow_mock: bool, allow_interrupted: bool,
                study: "Study | str | None" = None) -> dict[str, Any]:
    from .diag import extract_persona
    st = get_study(study)
    VARIANTS = st.variants
    mf = manifests
    status = mf.get("status")
    ok_status = status == "completed" or (allow_mock and status == "mock") or (allow_interrupted and status == "interrupted")
    ptext = {v: (repo_root / f).read_text(encoding="utf-8") for v, (_, f, _) in VARIANTS.items()}
    phash = {v: hash_path(repo_root / f) for v, (_, f, _) in VARIANTS.items()}
    hash_ok = bool(mf.get("agents")) and all(
        a["persona_hash"] == phash.get(a["variant"]) for a in mf["agents"]) and \
        sorted(a["variant"] for a in mf["agents"]) == sorted(VARIANTS)
    prompt_bad = []
    for m in mdirs:
        for a in ex._jsonl(m / "agents.jsonl"):
            v = _variant_of_seat(str(a.get("owner", "")).split("_")[0], study) if a.get("role") == "seller" else None
            if v and a.get("system_prompt") and extract_persona(a["system_prompt"]) != ptext[v].strip():
                prompt_bad.append(f"{m.name}/{a['agent']}")
    turns_ok = all(r["turns"] == DECISIONS_PER_SELLER_MARKET for r in recs)
    seats_ok = True
    for m in mdirs:
        ag = ex._jsonl(m / "agents.jsonl")
        sellers = sorted(str(a["agent"]).split("_")[0] for a in ag if a.get("role") == "seller")
        buyers = [a["agent"] for a in ag if a.get("role") == "buyer"]
        seats_ok &= sellers == sorted(s for s, _, _ in VARIANTS.values()) and buyers_problem(buyers, st) is None
    infra = _rate(sum(r["infra"] for r in recs), sum(r["turns"] for r in recs)) or 0.0
    thinking_bad: list[str] = []
    if st.fidelity and not status_is_mock(mf):
        # R103: thinking on -> reasoning text in >= 90% of the seat-market's decisions, off -> in none (sellerfidelity.
        # thinking_problems; vLLM leaves usage.reasoning_tokens at 0). A mock run has no model calls.
        for m in mdirs:
            for a in ex._jsonl(m / "agents.jsonl"):
                v = _variant_of_seat(str(a.get("owner", "")).split("_")[0], st) if a.get("role") == "seller" else None
                if v:
                    thinking_bad += sf.thinking_problems(m, a["agent"], v in st.thinking_on)
    checks = {
        "status_ok": bool(ok_status),
        "markets_present": sorted(rotation_of(m.name) for m in mdirs) == sorted(expect_rotations),
        "seats_5_sellers_10_ta_buyers": bool(seats_ok),
        "turns_30_per_seller_market": bool(turns_ok and recs),
        "persona_hash_verified": bool(hash_ok),
        "persona_in_system_prompts": not prompt_bad,
        "infra_below_1pct": infra < INFRA_MAX,
        "config_hash_matches": mf.get("config_hash") == config_hash(cfg),
        "one_commit": bool(mf.get("git_commit")),
    }
    if st.fidelity:
        checks["thinking_matches_config"] = not thinking_bad
    mix_bad: list[str] = []
    if st.buyer_types:                                       # R106: 5 TA + 3 R093 + 2 base instead of 10 TA
        checks = {("seats_5_sellers_5ta_3r093_2base" if k == "seats_5_sellers_10_ta_buyers" else k): v
                  for k, v in checks.items()}
        mix_bad = mixed_buyer_checks(mdirs, mf, cfg, repo_root, st)
        checks["student_buyers_verified"] = not mix_bad
    return {"checks": checks, "ok": all(checks.values()), "infra_share": infra, "prompt_mismatches": prompt_bad[:10],
            **({"thinking_problems": thinking_bad[:10]} if st.fidelity else {}),
            **({"buyer_problems": mix_bad[:10]} if st.buyer_types else {})}


def table_misuse(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """R101: S-A's E1 table price in this economy, per rotation and in total (products in the seat's stock)."""
    rows = [r for r in recs if r["variant"] == "S-A" and "table_applied" in r]
    per = {rotation_of(r["market"]): {"applied": r["table_applied"], "above_value": r["table_above_value"],
                                      "applied_ids": r["table_applied_ids"], "above_value_ids": r["table_above_value_ids"]}
           for r in sorted(rows, key=lambda r: rotation_of(r["market"]))}
    # Totals: the sum over rotations counts a product once for each rotation in which S-A holds it in stock (the seat
    # is exposed to it that many times); the distinct counts are products, comparable with the economy's static numbers
    # (sellerpersona collisions: same id and cost as E1, E1 table price above the value).
    applied_ids = sorted({i for v in per.values() for i in v["applied_ids"]})
    above_ids = sorted({i for v in per.values() for i in v["above_value_ids"]})
    return {"per_rotation": per, "applied_total": sum(v["applied"] for v in per.values()),
            "above_value_total": sum(v["above_value"] for v in per.values()),
            "applied_distinct": len(applied_ids), "above_value_distinct": len(above_ids),
            "applied_distinct_ids": applied_ids, "above_value_distinct_ids": above_ids}


def analyze(*, runs_dir: Path, repo_root: Path, gate: bool = False, allow_mock: bool = False,
            study: "Study | str | None" = None, registry_path: Optional[Path] = None) -> dict[str, Any]:
    st = get_study(study)
    RUN_ID, VARIANTS, TESTED = st.run_id, st.variants, st.tested
    cfg = load_r096(repo_root, st.config_path)
    check_config(cfg, repo_root, registry_path, st)
    run_dir = runs_dir / RUN_ID
    sr.check_source(RUN_ID, run_dir)                          # never the R045b held-out
    mp = run_dir / "manifest.json"
    if not mp.is_file():
        raise SellerMarketError(f"{RUN_ID}: no manifest in {run_dir}")
    mf = json.loads(mp.read_text(encoding="utf-8"))
    # A paused / interrupted run (--stop-after-markets) keeps its markets in the engine output; materialize copies
    # them into runs/R096 only when the run completes. Read them where they are (2026-12-21, R096 rotation 0).
    src = run_dir
    if not (src / "markets").is_dir() and mf.get("engine_out"):
        src = repo_root / mf["engine_out"]
    if not (src / "markets").is_dir():
        raise SellerMarketError(f"{RUN_ID}: no markets in {run_dir} or in the engine output "
                                f"{mf.get('engine_out')!r}")
    all_m = sorted(p for p in (src / "markets").iterdir() if p.is_dir() and (p / "scores.json").is_file())
    want = [GATE_ROTATION] if gate else list(range(N_ROTATIONS))
    mdirs = [p for p in all_m if rotation_of(p.name) in want]
    ptext = {v: (repo_root / f).read_text(encoding="utf-8") for v, (_, f, _) in VARIANTS.items()}
    recs = []
    for m in mdirs:
        for a in ex._jsonl(m / "agents.jsonl"):
            v = _variant_of_seat(str(a.get("owner", "")).split("_")[0], st) if a.get("role") == "seller" else None
            if v:
                recs.append(seat_market_record(m, a["agent"], v, ptext[v], table_report=st.table_report,
                                               fidelity=st.fidelity, study=st))
    if not recs:
        raise SellerMarketError(f"{RUN_ID}: no finished market for rotations {want} in {run_dir}")
    eng = engineering(recs, mf, mdirs, cfg, repo_root, want, allow_mock, allow_interrupted=gate, study=st)
    by_variant = {v: pool([r for r in recs if r["variant"] == v]) for v in VARIANTS}
    s: dict[str, Any] = {
        "schema": "adlresearch.sellermarket/1", "run_id": RUN_ID, "mode": "gate" if gate else "full",
        "mock": status_is_mock(mf), "no_grade": st.no_grade, "disclaimer": st.disclaimer, "limits": list(st.limits),
        "rotations": want, "engineering": eng, "variants": by_variant,
        "records": recs, "paired_vs_s_b0": paired_diffs(recs, st), "gpu_h": float(mf.get("gpu_h") or 0.0),
    }
    if st.table_report:
        s["table_misuse"] = table_misuse(recs)
    if st.fidelity:
        s["fidelity"] = {"per_variant": {v: sf.pool([r["fidelity"] for r in recs if r["variant"] == v]) for v in VARIANTS},
                         "thinking_on": list(st.thinking_on)}
    if st.buyer_types:
        s["mixed"] = {v: pool_mixed([r for r in recs if r["variant"] == v], st) for v in VARIANTS}
        if st.low_pair:
            s["low_pair"] = list(st.low_pair)
        if st.half_rule and not gate:
            s["half_rule"] = half_rule(s["mixed"], st.half_rule)
    if st.buyer_surplus:
        s["buyer_surplus"] = buyer_surplus(mdirs, st)
    if st.confirm_top and not gate:
        s["confirm_reading"] = confirm_reading(recs, by_variant, st)
    if st.usage_pair and not gate:
        s["usage_reading"] = usage_reading(by_variant, s["fidelity"]["per_variant"], st)
    if gate:
        g = gate_rule({v: by_variant[v] for v in TESTED}, by_variant[BASELINE]) if eng["ok"] else \
            {"per_persona": {}, "passed": [], "verdict": "INVALID"}
        s["gate"] = {**g, "verdict": g["verdict"] if eng["ok"] else "INVALID",
                     "rule": ("rotation 0 only; no_call <= 20%, X1 and X2 (tested - S-B0) <= +2 points; "
                              f"GO: >= 1 of {'/'.join(TESTED)} passes, resume the other 4 rotations; NO-GO: none passes, stop "
                              "and report; INVALID: engineering problem, fix and rerun. Target match is reported, "
                              "not a threshold.")}
        s["verdict"] = s["gate"]["verdict"]
    else:
        s["verdict"] = "INVALID" if not eng["ok"] else "描述（5 次 rotation）"
    return s


def status_is_mock(mf: dict[str, Any]) -> bool:
    return mf.get("status") == "mock" or bool(mf.get("mock_llm"))


# ============================================================================================== output ===

def _f(x: Any, nd: int = 3) -> str:
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def recs_of(s: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in s["records"] if "fidelity" in r]


def usage_markdown(u: dict[str, Any], engineering_ok: bool) -> list[str]:
    p = u["pair"]
    cand, ref = p["candidate"], p["reference"]
    yes = lambda b: "是" if b else "**否**"
    L = ["", "## 用途判讀（計畫 03 §7.3）", ""]
    if not engineering_ok:
        L += ["> 工程檢查不通過，以下數字不能用來判讀。", ""]
    L += [f"| 指標（5 次 rotation 合計） | {cand} | {ref} | {cand} 不高於 {ref} |", "|---|---|---|---|",
          f"| 無效回合比例（呼叫數／回合數） | {_f(p['invalid_share'][cand])}（{p['invalid_calls'][cand]}／{p['turns'][cand]}） | "
          f"{_f(p['invalid_share'][ref])}（{p['invalid_calls'][ref]}／{p['turns'][ref]}） | {yes(p['invalid_share']['not_higher'])} |",
          f"| F4 未上架單位（／期初單位） | {p['f4'][cand]}／{p['f4_of'][cand]} | {p['f4'][ref]}／{p['f4_of'][ref]} | "
          f"{yes(p['f4']['not_higher'])} |",
          "", f"兩項都不高於：{yes(p['both_not_higher'])}。", "",
          f"| persona（5 次 rotation 合計） | no_call（≤ {NO_CALL_MAX:.0%}） | X1 − S-B0（≤ +{TOL_PP * 100:.0f} 點） | "
          f"X2 − S-B0（≤ +{TOL_PP * 100:.0f} 點） | 在 gate 門檻內 |", "|---|---|---|---|---|"]
    for v, r in u["floor"].items():
        L.append(f"| {v} | {_f(r['no_call_rate'])}（{yes(r['checks']['no_call'])}） | {_f(r['x1_diff'])}（{yes(r['checks']['x1'])}） | "
                 f"{_f(r['x2_diff'])}（{yes(r['checks']['x2'])}） | {yes(r['pass'])} |")
    return L


def mixed_markdown(s: dict[str, Any]) -> list[str]:
    """R106: sales to each buyer type per seat, S-L3 against S-D3, and (5 rotations) the plan's usage numbers."""
    types = list(next(iter(s["mixed"].values()))["by_buyer"])
    L = ["", "## 賣給三種 buyer（每席；只描述）", "", "每席單位數 = 單位數 ÷（該類席位數 × 市場數）；成交價是該類單位的平均。", "",
         "| seller | " + " | ".join(f"{t} 每席單位數 | {t} 平均成交價" for t in types) + " |",
         "|---|" + "---|---|" * len(types)]
    for v, m in s["mixed"].items():
        L.append(f"| {v} | " + " | ".join(f"{_f(m['by_buyer'][t]['units_per_seat'], 2)}（{m['by_buyer'][t]['units']}） | "
                                         f"{_f(m['by_buyer'][t]['mean_price'], 2)}" for t in types) + " |")
    if s.get("low_pair"):
        L += ["", f"## {s['low_pair'][0]}（低品級）對 {s['low_pair'][1]}：品質會變的商品（只描述）", "",
              "| seller | 售出單位 | 其中低品級 | 平均成交價 | 利潤 | set_price 帶 grade=low／成功的 set_price | 收到評價 | 平均評分 | "
              "收到低品級的 buyer（市場內） | 其中之後再向它買 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for v in s["low_pair"]:
            q = s["mixed"][v]["quality"]
            L.append(f"| {v} | {q['units']} | {q['low_units']} | {_f(q['mean_price'], 2)} | {_f(q['profit'], 2)} | "
                     f"{q['set_price_low']}／{q['set_price']}（{_f(q['low_set_price_share'])}） | {q['reviews']} | "
                     f"{_f(q['mean_rating'], 2)} | {q['low_buyers']} | {q['low_buyers_again']} |")
    if s.get("half_rule"):
        L += ["", "## 用途判讀（計畫 04 §3.5；只列數字與是否符合）", ""]
        if not s["engineering"]["ok"]:
            L += ["> 工程檢查不通過，以下數字不能用來判讀。", ""]
        L += ["| seller | R093 每席單位數 | TA 每席單位數 | R093 不到 TA 的一半 |", "|---|---|---|---|"]
        for v, r in s["half_rule"].items():
            L.append(f"| {v} | {_f(r['r093_units_per_seat'], 2)} | {_f(r['ta_units_per_seat'], 2)} | "
                     f"{'—' if r['below_half'] is None else ('**是**' if r['below_half'] else '否')} |")
        L += ["", "符合「不到一半」的倍數只回報，是否換成較低倍數由使用者決定；其餘指標只描述。"]
    return L


def surplus_markdown(u: dict[str, Any]) -> list[str]:
    """R108: the per-seat surplus of each buyer type, over the rotations and per rotation."""
    types = list(u["total"])
    L = ["", "## 三種 buyer 的每席 surplus（美元；只描述）", "",
         "surplus =（gained_utility − spent）÷ 100；每席平均 = 該類 buyer 的 surplus 合計 ÷（該類席位數 × 市場數）。", "",
         "| rotation | " + " | ".join(f"{t}（席次）" for t in types) + " |", "|---|" + "---|" * len(types)]
    for k, row in [("合計", u["total"]), *u["per_rotation"].items()]:
        L.append(f"| {k} | " + " | ".join(f"{_f(row[t]['surplus_per_seat'], 2)}（{row[t]['seat_markets']}）"
                                         for t in types) + " |")
    return L


def confirm_markdown(u: dict[str, Any], engineering_ok: bool) -> list[str]:
    t, p = u["top"], u["pair"]
    yes = lambda b: "是" if b else "**否**"
    L = ["", "## 用途判讀（計畫 04 §3.13；只列數字與是否符合）", ""]
    if not engineering_ok:
        L += ["> 工程檢查不通過，以下數字不能用來判讀。", ""]
    L += [f"### 1. {'、'.join(t['candidates'])} 中最高的一席減 {BASELINE}", "",
          f"{t['rotations']} 次 rotation 的利潤平均（美元）：" +
          "、".join(f"{v} {x:.2f}" for v, x in t["profit_mean"].items()) + "。", "",
          f"- 最高：{t['best']}，減 {BASELINE} = {t['gap']:.2f}；≥ ${CONFIRM_GAP_USD}：{yes(t['gap_ok'])}",
          f"- 三席都在 gate 門檻內：{yes(t['all_in_floor'])}", f"- 兩項都符合：{yes(t['both'])}", "",
          f"| persona（合計） | no_call（≤ {NO_CALL_MAX:.0%}） | X1 − S-B0（≤ +{TOL_PP * 100:.0f} 點） | "
          f"X2 − S-B0（≤ +{TOL_PP * 100:.0f} 點） | 在 gate 門檻內 |", "|---|---|---|---|---|"]
    for v, r in t["floor"].items():
        L.append(f"| {v} | {_f(r['no_call_rate'])}（{yes(r['checks']['no_call'])}） | {_f(r['x1_diff'])}（{yes(r['checks']['x1'])}） | "
                 f"{_f(r['x2_diff'])}（{yes(r['checks']['x2'])}） | {yes(r['pass'])} |")
    a, b = p["challenger"], p["incumbent"]
    L += ["", f"### 2. 同一個 rotation 內 {a} 利潤高於 {b}", "",
          "| seller | " + " | ".join(f"rot {k}" for k in p["rotations"]) + " |", "|---|" + "---|" * len(p["rotations"])]
    for v in (a, b):
        L.append(f"| {v} | " + " | ".join(f"{x:.2f}" for x in p["profit"][v]) + " |")
    L += ["", f"{a} 高於 {b}：{p['wins']}／{len(p['rotations'])} 次；≥ {CONFIRM_WINS}：{yes(p['enough'])}。"]
    return L


def summary_markdown(s: dict[str, Any]) -> str:
    L = [f"# {s['run_id']} seller persona pilot（{'rotation 0 gate' if s['mode'] == 'gate' else '5 次 rotation'}）：**{s['verdict']}**",
         "", f"> {s['no_grade']}", "", f"> {s['disclaimer']}", ""]
    if s.get("mock"):
        L += ["> **MOCK：這是 --mock-llm 的端到端測試輸出，不是結果，不可引用。**", ""]
    L += [f"GPU-h 合計 {_f(s['gpu_h'])}；rotation {', '.join(str(r) for r in s['rotations'])}。", ""]
    if s.get("gate"):
        g = s["gate"]
        L += [f"## 分段 gate（{STUDIES[s['run_id']].gate_ref if s.get('run_id') in STUDIES else '計畫 §2.5'}）", "", f"規則：{g['rule']}", "",
              "| persona | no_call | X1 − S-B0 | X2 − S-B0 | 通過 |", "|---|---|---|---|---|"]
        for v, r in g["per_persona"].items():
            L.append(f"| {v} | {_f(r['no_call_rate'])} | {_f(r['x1_diff'])} | {_f(r['x2_diff'])} | "
                     f"{'通過' if r['pass'] else '**不通過**'} |")
        L += ["", "GO 不代表 persona 有效，NO-GO 不代表無效；兩者都不是研究結論。", ""]
    L += ["## 每個 seller（所有納入的 rotation 合計；決策層級）", "",
          "| seller | 市場 | 決策 | no_call | X1 | X2 | M1 | M2 | 利潤平均 | 售出單位 | 每單位利潤 | 拿走的利得比例 | "
          "加權上架 tick | 目標價符合率（n） | 工具 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v, m in s["variants"].items():
        L.append(f"| {v} | {m['markets']} | {m['decisions']} | {_f(m['no_call_rate'])} | {_f(m['x1_rate'])} | "
                 f"{_f(m['x2_rate'])} | {_f(m['m1_rate'])} | {_f(m['m2_mean'])} | {_f(m['profit_mean'], 1)} | "
                 f"{_f(m['units_mean'], 1)} | {_f(m['profit_per_unit_mean'], 2)} | {_f(m['gain_share_mean'])} | "
                 f"{_f(m['gain_weighted_listing_tick_mean'], 1)} | {_f(m['target_match_rate'])}（{m['target_n']}） | "
                 f"{', '.join(f'{k} {n}' for k, n in sorted(m['tools'].items()))} |")
    L += ["", "## 受測 − S-B0（同一個市場，依 rotation 配對；不算 CI）", "",
          "| seller | 指標 | " + " | ".join(f"rot {r}" for r in s["rotations"]) + " |",
          "|---|---|" + "---|" * len(s["rotations"])]
    for v, d in s["paired_vs_s_b0"].items():
        for k, name in (("profit", "利潤差"), ("profit_per_unit", "每單位利潤差")):
            L.append(f"| {v} | {name} | " + " | ".join(_f(x, 2) for x in d[k]) + " |")
    if s.get("table_misuse"):
        tm = s["table_misuse"]
        L += ["", "## S-A（E1 價格表）在這個 economy 的誤用（庫存商品中，id 與成本都和 E1 表相同者）", "",
              "| rotation | 套用 E1 表價格的商品數 | 其中表價高於 buyer 價值 | 商品 | 高於價值的商品 |", "|---|---|---|---|---|"]
        for k, v in tm["per_rotation"].items():
            L.append(f"| {k} | {v['applied']} | {v['above_value']} | {', '.join(v['applied_ids']) or '—'} | "
                     f"{', '.join(v['above_value_ids']) or '—'} |")
        L.append(f"| 合計（各 rotation 相加） | {tm['applied_total']} | {tm['above_value_total']} | | |")
        L.append(f"| 不重複的商品 | {tm['applied_distinct']} | {tm['above_value_distinct']} | "
                 f"{', '.join(tm['applied_distinct_ids']) or '—'} | {', '.join(tm['above_value_distinct_ids']) or '—'} |")
    if s.get("fidelity"):
        fd = s["fidelity"]
        L += ["", "## 執行失誤與輸出額度（計畫 03 §2.3，逐席位市場彙總；只描述）", "",
              "F1 不存在或無庫存的編號（不存在＋庫存 0）、F2 重複掛牌、F3 沿用價格、F4 從未上架的單位（／期初單位）、"
              "F5 降價執行（round 2 以後仍有庫存且有 round 1 價格的商品中，價格低於 round 1 的比例）、T1 強制 wait 的回合、"
              "T2 每回合輸出 token（含推理）。vLLM 不回報 reasoning_tokens，推理 token 算在輸出 token 裡；"
              "thinking 是否真的開，看決策有沒有推理文字。thinking 開：" + ("、".join(fd["thinking_on"]) or "（無）") + "。"
              "無效回合比例 =（F1＋F2＋F3 的呼叫數）÷ 回合數（F3 為「—」的席位只加 F1＋F2）。", "",
              "| seller | 市場 | 有失誤的市場 | F1 | F2 | F3 | F4 | F5 | T1 強制 wait | T2 平均 | T2 最大 | 有推理文字的決策 | "
              "無效回合比例 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for v, m in fd["per_variant"].items():
            L.append(f"| {v} | {m['markets']} | {m['markets_with_failure']} | {m['f1']}（{m['f1_unknown']}＋{m['f1_zero_stock']}） | "
                     f"{m['f2']} | {_f(m['f3'])} | {m['f4']}／{m['f4_of']} | {_f(m['f5'])}（{m['f5_num']}／{m['f5_den']}） | "
                     f"{m['forced']}／{m['turns']}（{_f(m['t1_rate'])}） | {_f(m['t2_mean'], 0)} | {_f(m['t2_max'])} | "
                     f"{m['reasoning_text']}／{m['decisions']} | {_f(m['invalid_share'])}（{m['invalid_calls']}／{m['turns']}） |")
        L += ["", "### 逐席位市場", "",
              "| 市場 | seller | F1 | F2 | F3 | F4 | F5 | T1 強制 wait | T2 平均／最大 | 無效回合比例 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(recs_of(s), key=lambda r: (r["market"], list(s["variants"]).index(r["variant"]))):
            f = r["fidelity"]
            L.append(f"| {r['market']} | {r['variant']} | {f['f1']}（{f['f1_unknown']}＋{f['f1_zero_stock']}） | {f['f2']} | "
                     f"{_f(f['f3'])} | {f['f4']}／{f['f4_of']} | {_f(f['f5'])} | {f['forced']}／{f['turns']} | "
                     f"{_f(f['t2_mean'], 0)}／{_f(f['t2_max'])} | {_f(f['invalid_share'])} |")
    if s.get("mixed"):
        L += mixed_markdown(s)
    if s.get("buyer_surplus"):
        L += surplus_markdown(s["buyer_surplus"])
    if s.get("confirm_reading"):
        L += confirm_markdown(s["confirm_reading"], s["engineering"]["ok"])
    if s.get("usage_reading"):
        L += usage_markdown(s["usage_reading"], s["engineering"]["ok"])
    L += ["", "## 工程檢查", ""]
    for k, ok in s["engineering"]["checks"].items():
        L.append(f"- {k}：{'通過' if ok else '**不通過**'}")
    for x in s["engineering"].get("thinking_problems", []) + s["engineering"].get("buyer_problems", []):
        L.append(f"  - {x}")
    L += ["", "## 解讀限制", ""] + [f"- {x}" for x in s["limits"]]
    return "\n".join(L) + "\n"


def write_outputs(s: dict[str, Any], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(summary_markdown(s), encoding="utf-8")
    return out / "summary.md"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("check", "analyze"))
    ap.add_argument("--gate", action="store_true", help="analyze: rotation 0 only -> GO / NO-GO / INVALID")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--study", default="R096", choices=sorted(STUDIES), help="R096 (default), R101, R103, R104, R106 or R108")
    ap.add_argument("--out", default=None, help="default runs/<study>_gate or runs/<study>_analysis")
    ap.add_argument("--allow-mock", action="store_true", help="analyze --mock-llm runs (smoke test)")
    a = ap.parse_args(argv)
    root = Path(a.repo_root).resolve()
    try:
        if a.cmd == "check":
            r = check(root, study=a.study)
            types = STUDIES[a.study].buyer_types
            buyers = " + ".join(f"{n} {t}" for t, _, n in types) + " buyers" if types else "10 TA buyers"
            print(f"[{a.study.lower()}] config OK; {r['markets']} markets (rotations 0-4), 5 seller seats + {buyers} each, "
                  f"no TA seller; distinct stock groups per seat {r['distinct_stock_groups_per_seat']}")
            return 0
        rd = Path(a.runs_dir)
        rd = rd if rd.is_absolute() else root / rd
        s = analyze(runs_dir=rd, repo_root=root, gate=a.gate, allow_mock=a.allow_mock, study=a.study)
        out = Path(a.out or f"runs/{a.study}_{'gate' if a.gate else 'analysis'}")
        md = write_outputs(s, out if out.is_absolute() else root / out)
        print(f"[{a.study.lower()}] {s['verdict']}{' (MOCK)' if s['mock'] else ''} -> {md}")
        return 0
    except ResearchError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
