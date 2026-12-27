"""NEXT_PHASE_04 ticket 13: CPU preparation of R108 (R106's mixed buyers in economy E6, S-L3 replaced by S-F3). Config
rules, the per-seat buyer surplus, the two confirmation readings of plan §3.13 on constructed data, a mock end to end run
and the runbook section.

CPU only (mock-LLM engine). Expected values are computed in the tests (derivations in comments).
"""
import json
import os
import shutil
import subprocess
import sys
import uuid
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from adlresearch import BudgetLedger, check_launch
from adlresearch import l1market as lm
from adlresearch import materialize as mz
from adlresearch import sellerfidelity as sf
from adlresearch import sellermarket as sm
from adlresearch.config import config_hash, load_config, parse_config
from adlresearch.hashing import hash_path
from adlresearch.registry import FrozenRegistry

REPO = Path(__file__).resolve().parent.parent
R106, R108 = sm.STUDIES["R106"], sm.STUDIES["R108"]
needs_adapter = pytest.mark.skipif(not (REPO / lm.R093_ADAPTER / "adapter_model.safetensors").is_file(),
                                   reason="the R093 adapter is not on this machine")
E6 = "scenarios/generated/items_E6.json"
SEATS = {"S-B0": ("SB0", "agents/example_student/seller/persona_1.md"), "S-D3": ("SPD3", "personas/np_sp_d3.md"),
         "S-F3": ("SPF3", "personas/np_sp_f3.md"), "S-E3": ("SPE3", "personas/np_sp_e3.md"),
         "S-G3": ("SPG3", "personas/np_sp_g3.md")}


def _text(rel):
    return (REPO / rel).read_text(encoding="utf-8")


def _raw():
    return yaml.safe_load(_text(R108.config_path))


# ------------------------------------------------------------------------------- spec numbers ---

def test_r108_spec_numbers():
    cfg = load_config(REPO / R108.config_path)
    assert (cfg.run_id, cfg.milestone, cfg.compute_budget_gpu_h, cfg.role, cfg.phase, cfg.rotate, cfg.seed,
            cfg.ta_anchors) == ("R108", "NP2-CONFIRM", 5.0, "seller", 1, True, 0, False)
    assert [(v.name, v.seat_name, v.persona_ref.path) for v in cfg.variants] == [(n, *s) for n, s in SEATS.items()]
    assert all(v.replicas == 1 and not v.reasoning for v in cfg.variants)
    assert {n: (s, p) for n, (s, p, _) in R108.variants.items()} == SEATS
    assert R108.tested == ("S-D3", "S-F3", "S-E3", "S-G3") and sm.BASELINE == "S-B0"
    assert R108.buyer_types == (("TA", "ta", 5), ("R093", "BR93", 3), ("base", "BB0", 2))
    assert cfg.buyer_mix.ta_buyers == 5
    assert [(g.name, g.seat_name, g.replicas) for g in cfg.buyer_mix.groups] == [("R093", "BR93", 3), ("base", "BB0", 2)]
    # E6: the pinned hash is R101's and the file really hashes to it
    r101 = load_config(REPO / sm.STUDIES["R101"].config_path)
    assert (cfg.item_list.path, cfg.item_list.sha256) == (E6, r101.item_list.sha256) == (R108.item_path, R108.item_sha256)
    assert hash_path(REPO / E6) == cfg.item_list.sha256
    # the rest is R106's: the seller LoRA, the buyer side, and the personas of the seats both runs have
    r106 = load_config(REPO / R106.config_path)
    assert cfg.buyer_mix.model_dump() == r106.buyer_mix.model_dump()
    old = {v.name: v.model_dump() for v in r106.variants}
    for v in cfg.variants:
        assert v.lora_ref == r106.variants[0].lora_ref
        if v.name in old:
            assert v.model_dump() == old[v.name], v.name
    assert (sm.CONFIRM_GAP_USD, sm.CONFIRM_WINS) == (25, 4)
    assert R108.confirm_top == ("S-D3", "S-F3", "S-E3") and R108.confirm_pair == ("S-G3", "S-F3")


def test_r108_rule_prices():
    # list 777 cents, cost 400: the round multiple x 777, never below 1.1 x 400 = 440 (1.2 -> 932, 0.95 -> 738, ...)
    for v, first in (("S-D3", "1.3"), ("S-F3", "1.2"), ("S-E3", "1.15"), ("S-G3", "1.05")):
        mults = [Decimal(first)] * 3 + [Decimal("0.95"), Decimal("0.85")]
        expect = [max(int((m * 777).to_integral_value()), 440) for m in mults]
        assert [sm.target_price_cents(v, "x", "P19", 400, 777, r) for r in range(1, 6)] == expect, v
        assert [sf.rule_prices(sf.SEAT_RULES[v], r, 777, 400, None)[0] for r in range(1, 6)] == expect, v


def test_existing_config_hashes_are_unchanged():
    # R104 as pinned by ticket 12; R106 = the config_hash recorded in runs/R106/manifest.json (the lab run)
    for stem, want in (("R104", "sha256:711a2cd796ab647c1478316a5f73609ea063aefa1ff9fdcc61306b55cdc7c72c"),
                       ("R106", "sha256:3f43e607d5e586083029612ad01d8b6139818a312e6eb70f6e86c56ac1a284ae")):
        assert config_hash(load_config(REPO / "experiments" / f"{stem}_seller_persona.yaml")) == want


def test_other_studies_have_no_new_sections():
    for name, st in sm.STUDIES.items():
        if name != "R108":
            assert not st.buyer_surplus and st.confirm_top == () and st.confirm_pair == (), name


@needs_adapter
def test_r108_committed_config_passes_the_rules():
    assert sm.check_config(load_config(REPO / R108.config_path), REPO, study="R108")["ok"]


@needs_adapter
@pytest.mark.parametrize("edit,needle", [
    (lambda r: r["item_list"].update(path=R106.item_path, sha256=R106.item_sha256), "item list must be"),
    (lambda r: r["variants"][2].update(seat_name="SPE3X"), "S-F3: replicas 1 and seat SPF3"),
    (lambda r: r.update(milestone="NP2-SELLER"), "run_id/milestone"),
    (lambda r: r.pop("buyer_mix"), "buyer_mix must be set"),
])
def test_r108_config_rules_refuse(edit, needle):
    r = _raw()
    edit(r)
    with pytest.raises(sm.SellerMarketError, match=needle):
        sm.check_config(parse_config(r), REPO, study="R108")


# ------------------------------------------------------------------------------ buyer surplus ---

BUYERS = ["ta_buyer_p1", "ta_buyer_p2", "ta_buyer_p3", "ta_buyer_x1_p1", "ta_buyer_x1_p2",
          "BR93_r1_buyer_p1", "BR93_r2_buyer_p1", "BR93_r3_buyer_p1", "BB0_r1_buyer_p1", "BB0_r2_buyer_p1"]
# (gained_utility, spent) in cents, one per buyer of BUYERS, in two rotations
MONEY = {0: [(5000, 3000), (100, 700), (0, 0), (900, 100), (1000, 999), (3000, 1000), (500, 500), (700, 100),
             (200, 900), (10, 0)],
         1: [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (600, 0), (0, 300), (0, 0), (40, 10), (50, 20)]}


def _market(root, k, buyers=BUYERS):
    d = root / f"e0_m0_r{k}"
    d.mkdir()
    rows = [{"id": b, "gained_utility": g, "spent": s} for b, (g, s) in zip(buyers, MONEY[k])]
    (d / "final.json").write_text(json.dumps({"buyers": rows}), encoding="utf-8")
    return d


def test_buyer_surplus_per_seat(tmp_path):
    u = sm.buyer_surplus([_market(tmp_path, 1), _market(tmp_path, 0)], "R108")
    seats = {"TA": slice(0, 5), "R093": slice(5, 8), "base": slice(8, 10)}
    cents = {k: {t: sum(g - s for g, s in MONEY[k][sl]) for t, sl in seats.items()} for k in MONEY}
    n = {t: len(BUYERS[sl]) for t, sl in seats.items()}
    assert list(u["per_rotation"]) == [0, 1]
    for t in seats:
        for k in MONEY:
            row = u["per_rotation"][k][t]
            assert (row["seat_markets"], row["surplus_per_seat"]) == (n[t], pytest.approx(cents[k][t] / 100 / n[t]))
        assert u["total"][t]["seat_markets"] == 2 * n[t]
        assert u["total"][t]["surplus_per_seat"] == pytest.approx((cents[0][t] + cents[1][t]) / 100 / (2 * n[t]))
    md = "\n".join(sm.surplus_markdown(u))
    assert "三種 buyer 的每席 surplus" in md and f"| 合計 | {u['total']['TA']['surplus_per_seat']:.2f}（10）" in md


def test_buyer_surplus_refuses_an_unknown_buyer(tmp_path):
    with pytest.raises(sm.SellerMarketError, match="no registered type"):
        sm.buyer_surplus([_market(tmp_path, 0, ["XX_r1_buyer_p1"] + BUYERS[1:])], "R108")


# ------------------------------------------------------------------- the confirmation readings ---

# S-B0 profit by rotation, in dollars; the cents are uneven so a float comparison of the $25 gap would be off
B0 = [100.10, 0.20, 57.37, 3.03, 88.88]


def _recs(top_extra_cents=0, g_wins=(0, 1, 2, 3), tie=(), x2_bad=()):
    """S-D3 = S-B0 + $25.00 in every rotation (plus ``top_extra_cents`` in rotation 0), the best of the three; S-F3 = S-B0
    + $1, S-E3 = S-B0; S-G3 = S-F3 + 1 cent in the rotations of ``g_wins``, S-F3 in ``tie``, 1 cent less elsewhere."""
    recs = []
    for k, b0 in enumerate(B0):
        base = round(b0 * 100)
        d3 = base + 2500 + (top_extra_cents if k == 0 else 0)
        f3 = base + 100
        g3 = f3 + (1 if k in g_wins else 0 if k in tie else -1)
        for v, c in (("S-B0", base), ("S-D3", d3), ("S-F3", f3), ("S-E3", base), ("S-G3", g3)):
            recs.append({"variant": v, "market": f"e0_m0_r{k}", "profit": c / 100, "decisions": 30, "turns": 30,
                         "infra": 0, "no_call": 0, "x1": 0, "x2": 2 if v in x2_bad else 0, "m1": 0, "m2_sum": 0,
                         "m2_scored": 0, "units": 1, "profit_per_unit": c / 100, "gain_share": None,
                         "gain_weighted_listing_tick": None, "tools": {}, "target_match": 0, "target_n": 0})
    return recs


def _reading(**kw):
    recs = _recs(**kw)
    return sm.confirm_reading(recs, {v: sm.pool([r for r in recs if r["variant"] == v]) for v in SEATS}, "R108")


def test_gap_of_exactly_25_dollars_counts():
    u = _reading()
    t = u["top"]
    assert t["best"] == "S-D3" and t["gap"] == pytest.approx(25.0) and t["gap_ok"]
    assert t["profit_mean"]["S-B0"] == pytest.approx(sum(B0) / 5)
    assert t["all_in_floor"] and t["both"]
    assert list(t["floor"]) == ["S-D3", "S-F3", "S-E3"]                    # S-G3 is not one of the three


def test_one_cent_under_25_dollars_does_not_count():
    t = _reading(top_extra_cents=-1)["top"]                                # 5 rotations: $124.99 / 5 < $25
    assert t["gap"] == pytest.approx((5 * 2500 - 1) / 500) and not t["gap_ok"] and not t["both"]


def test_a_seat_outside_the_floor_is_reported():
    # S-E3: x2 = 2 per market of 30 decisions = 6.7 points above S-B0 (> 2)
    t = _reading(x2_bad=("S-E3",))["top"]
    assert t["gap_ok"] and not t["all_in_floor"] and not t["both"]
    assert not t["floor"]["S-E3"]["checks"]["x2"] and t["floor"]["S-D3"]["pass"]
    assert t["floor"]["S-E3"]["x2_diff"] == pytest.approx(2 / 30)
    # a floor failure of S-G3 does not enter reading 1
    assert _reading(x2_bad=("S-G3",))["top"]["all_in_floor"]


@pytest.mark.parametrize("wins,tie,enough", [((0, 1, 2, 3), (), True), ((0, 1, 2), (), False),
                                              ((0, 1, 2), (3, 4), False), ((0, 1, 2, 3, 4), (), True)])
def test_s_g3_above_s_f3_needs_4_rotations(wins, tie, enough):
    p = _reading(g_wins=wins, tie=tie)["pair"]
    assert (p["higher_in"], p["wins"], p["enough"]) == (list(wins), len(wins), enough)


def test_confirm_markdown():
    md = "\n".join(sm.confirm_markdown(_reading(g_wins=(0, 1, 2)), True))
    for needle in ("用途判讀（計畫 04 §3.13", "減 S-B0 = 25.00；≥ $25：是", "S-G3 高於 S-F3：3／5 次；≥ 4：**否**"):
        assert needle in md, needle
    assert "工程檢查不通過" not in md
    assert "工程檢查不通過" in "\n".join(sm.confirm_markdown(_reading(), False))


# ------------------------------------------------------------------------ mock end to end (CPU) ---

def _env():
    return {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


@pytest.fixture(scope="module")
def mock108(tmp_path_factory):
    """Rotation 0 only, as on the lab machine: ``--stop-after-markets 1``."""
    if not (REPO / lm.R093_ADAPTER / "adapter_model.safetensors").is_file():
        pytest.skip("the R093 adapter is not on this machine")
    tmp = tmp_path_factory.mktemp("r108")
    root = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    cfg = load_config(REPO / R108.config_path)
    plan = check_launch(cfg, ledger=BudgetLedger(tmp / "ledger"),
                        registry=FrozenRegistry(REPO / "experiments/frozen_registry.json", base_dir=REPO), base_dir=REPO)
    res = mz.run_all(cfg, plan, repo_root=REPO, runs_dir=tmp / "full", out_root=root, expect_students=5)
    yield tmp, Path(res["run_dir"]), res
    shutil.rmtree(REPO / root, ignore_errors=True)


def test_mock108_gate_resume_analyze(mock108):
    tmp, run, res = mock108
    for p in res["seats"]["plan"]:
        assert sm.buyers_problem(p["buyers"], "R108") is None, p
    work = tmp / "g"
    shutil.copytree(run, work / "R108")
    rd = work / "R108"
    for k in range(1, 5):
        shutil.rmtree(rd / "markets" / f"e0_m0_r{k}")
    p = rd / "manifest.json"
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "status": "interrupted"}), encoding="utf-8")
    g = sm.analyze(runs_dir=work, repo_root=REPO, gate=True, study="R108")
    assert g["rotations"] == [0] and len(g["records"]) == 5 and "confirm_reading" not in g and "half_rule" not in g
    assert list(g["gate"]["per_persona"]) == ["S-D3", "S-F3", "S-E3", "S-G3"] and g["engineering"]["ok"], g["engineering"]
    assert g["engineering"]["checks"]["seats_5_sellers_5ta_3r093_2base"]
    assert g["engineering"]["checks"]["student_buyers_verified"]
    assert "分段 gate（計畫 04 §3.13）" in sm.summary_markdown(g)
    r = subprocess.run([sys.executable, "run_economy.py", "--resume", str(rd), "--mock-llm"], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", env=_env())
    assert r.returncode == 0, r.stderr[-500:]
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "status": "mock"}), encoding="utf-8")
    s = sm.analyze(runs_dir=work, repo_root=REPO, allow_mock=True, study="R108")
    assert s["engineering"]["ok"], s["engineering"]
    assert len(s["records"]) == 25 and "half_rule" not in s and "low_pair" not in s
    assert {t: v["seat_markets"] for t, v in s["buyer_surplus"]["total"].items()} == {"TA": 25, "R093": 15, "base": 10}
    assert list(s["buyer_surplus"]["per_rotation"]) == [0, 1, 2, 3, 4]
    assert s["confirm_reading"]["pair"]["rotations"] == [0, 1, 2, 3, 4]
    md = sm.summary_markdown(s)
    for needle in ("R108 seller persona pilot", "MOCK", "賣給三種 buyer", "三種 buyer 的每席 surplus",
                   "用途判讀（計畫 04 §3.13"):
        assert needle in md, needle
    assert "低品級）對" not in md


# ------------------------------------------------------------------------------------ runbook ---

def test_runbook_section_16():
    text = _text("docs/research/LAB_3090_RUNBOOK.md")
    assert text.index("\n## 15. R105") < text.index("\n## 16. R108")
    sec = text.split("\n## 16. R108", 1)[1]
    for needle in ("NP2-CONFIRM: 5.0", "check --study R108", "analyze --gate --study R108", "analyze --study R108",
                   "--stop-after-markets 1", "--resume", "cp -rn", "R093_buyer_full/adapter", "tmux", "git fetch origin",
                   "<完整 sha>", "preflight", "/mnt/c/Users/oplab/Desktop", "adl_return_r108"):
        assert needle in sec, needle
