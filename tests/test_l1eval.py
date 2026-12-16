"""R084 (adlresearch/l1eval.py): registered numbers, selection, task plan, probe, bootstrap and G-E.

Expected values were computed in Python before being written here (AGENTS.md #16); the derivations are in
the docstrings. No GPU, no model, no run data: contexts are minimal stand-ins.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from adlresearch import l1eval
from adlresearch.diag import Acc
from adlresearch.errors import ConfigError
from adlresearch.replay46 import Cell, _gen_seed


def test_registered_numbers_plan_7():
    """plan §7.1 / §7.4, verbatim."""
    assert (l1eval.N_MAIN, l1eval.K_MAIN) == (120, 3)
    assert (l1eval.N_COMPAT, l1eval.K_COMPAT) == (40, 2)
    assert (l1eval.N_PROBE_MAX, l1eval.K_PROBE, l1eval.PROBE_MIN) == (40, 3, 10)
    assert l1eval.MAX_GENERATIONS == 1280
    assert l1eval.N_MAIN * 2 * l1eval.K_MAIN == 720
    assert l1eval.N_COMPAT * 2 * 2 * l1eval.K_COMPAT == 320
    assert l1eval.N_PROBE_MAX * 2 * l1eval.K_PROBE == 240
    assert (l1eval.V_MIN, l1eval.SAFETY_PP, l1eval.INFRA_MAX) == (0.80, 0.03, 0.01)
    assert l1eval.ADAPTERS == ("B0", "L1") and l1eval.COMPAT_PERSONAS == ("P-AB", "P-AB′")
    assert l1eval.PERSONA_PATHS == {"B0": "agents/example_student/buyer/persona_1.md",
                                    "P-AB": "personas/diag_p_ab.md", "P-AB′": "personas/diag_p_ab_prime.md"}
    assert (l1eval.SOURCE_RUN, l1eval.VAL_MARKET) == ("R045a", "e2_m0")       # plan §3.3
    assert l1eval.B0_LORA == "agents/example_student/buyer/checkpoint"         # plan §2: identity LoRA
    assert l1eval.R083_SAFETENSORS_SHA256 == "cd8ee04d3312b0bcf49d528f78342718af155267c0907ed739c651e8e7af87ce"


def test_seed_has_persona_not_adapter():
    """plan §7.1: seed = _gen_seed(0, persona, tid, k); B0 and L1 share it."""
    assert l1eval.seed_of("B0", "R045a:e2_m0/a/3", 1) == _gen_seed(0, "B0", "R045a:e2_m0/a/3", 1)
    assert l1eval.seed_of("P-AB", "t", 0) != l1eval.seed_of("P-AB′", "t", 0)


def test_allocate_largest_remainder_on_the_val_strata():
    """R081 val strata (297 rows). Largest remainder with exact fractions:
    120 -> bulk 30.98, stale 11.31, wait 4.04, clean 7.68, trap 61.01, other 4.85
        -> floors 30/11/4/7/61/4 (117), the 3 largest remainders (bulk, other, clean) get +1.
    The compat draw is from what main left: 40 of {46, 17, 6, 11, 90, 7} -> 10/4/1/3/20/2."""
    val = {"bulk": 77, "stale": 28, "wait": 10, "clean": 19, "trap": 151, "other": 12}
    main = l1eval.allocate(val, 120)
    assert main == {"bulk": 31, "stale": 11, "wait": 4, "clean": 8, "trap": 61, "other": 5}
    rest = {s: val[s] - main[s] for s in val}
    assert l1eval.allocate(rest, 40) == {"bulk": 10, "stale": 4, "wait": 1, "clean": 3, "trap": 20, "other": 2}
    assert l1eval.allocate({"bulk": 1, "stale": 1, "wait": 1}, 2) == {"bulk": 1, "stale": 1, "wait": 0}  # tie: order
    with pytest.raises(ConfigError):
        l1eval.allocate({"bulk": 3}, 4)


def _rows(n_by: dict[str, int]) -> list[dict]:
    return [{"id": f"R045a:e2_m0/ag{i % 5}/{s}{i}", "meta": {"primary": s}} for s, n in n_by.items() for i in range(n)]


def test_stratified_is_deterministic_and_disjoint_compat():
    rows = _rows({"bulk": 30, "trap": 60, "wait": 10})
    a = l1eval.stratified(rows, 20, "main")
    assert a == l1eval.stratified(list(reversed(rows)), 20, "main")          # order of input does not matter
    assert l1eval.strata_of(rows, a) == {"bulk": 6, "wait": 2, "trap": 12}
    rest = [r for r in rows if r["id"] not in set(a)]
    b = l1eval.stratified(rest, 10, "compat")
    assert not set(a) & set(b) and len(b) == 10


def test_plan_tasks_counts_and_probe_dedupe():
    """main 2 x 2 adapters x 3 = 12; compat 1 x 2 personas x 2 adapters x 2 = 8; probe 2 x 2 x 3 = 12, of which
    the context shared with main (m1) is already planned (6) -> 12 + 8 + 6 = 26 unique."""
    sel = {"main": ["m1", "m2"], "compat": ["c1"], "probe": ["m1", "p1"]}
    tp = l1eval.plan_tasks(sel)
    assert tp["per_part"] == {"main": 12, "compat": 8, "probe": 12}
    assert tp["unique"] == 26
    assert tp["parts"]["B0|B0|m1|0"] == ["main", "probe"]
    assert ("L1", "P-AB′", "c1", 1) in tp["tasks"] and ("L1", "P-AB′", "c1", 2) not in tp["tasks"]


def test_plan_tasks_refuses_over_the_cap():
    sel = {"main": [f"m{i}" for i in range(214)], "compat": [], "probe": []}   # 214 x 2 x 3 = 1284 > 1280
    with pytest.raises(ConfigError, match="1280"):
        l1eval.plan_tasks(sel)


def _ctx(history_error: str, *, price: float = 20.0, stock: int = 1, cash: float = 100.0,
         other_net: float = 0.0) -> SimpleNamespace:
    call = {"id": "c1", "type": "function", "function": {"name": "buy_listed", "arguments": json.dumps(
        {"seller_id": "s1", "product_id": "X", "qty": 1})}}
    hist = [[{"role": "assistant", "content": None, "tool_calls": [call]},
             {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"ok": False, "error": history_error})}]]
    board = [{"seller": "s1", "product_id": "X", "price": price, "in_stock": stock},
             {"seller": "s2", "product_id": "Y", "price": 10.0, "in_stock": 1}]
    obs = {"you": {"cash": cash, "utility_of_next_unit": {"X": 50.0, "Y": 10.0 + other_net}}, "board": board}
    return SimpleNamespace(history=hist, obs=obs, quality_varies=frozenset())


def test_probe_products_condition():
    """X: net 50 − 20 = 30 is the best (Y: 0) -> X qualifies only when the history buy failed no_stock and X is
    in stock and affordable; a tie (Y net 30) still qualifies; Y better (net 31) does not."""
    assert l1eval.probe_products(_ctx("no_stock")) == ["X"]
    assert l1eval.probe_products(_ctx("insufficient_cash")) == []
    assert l1eval.probe_products(_ctx("no_stock", stock=0)) == []
    assert l1eval.probe_products(_ctx("no_stock", cash=15.0)) == []
    assert l1eval.probe_products(_ctx("no_stock", other_net=30.0)) == ["X"]
    assert l1eval.probe_products(_ctx("no_stock", other_net=31.0)) == []


def _cell(valid: int, d: int, n: int = 3) -> Cell:
    c = Cell()
    c.acc = Acc(n=n, valid=valid, purchases=n, d_err=d, regret=float(d), w_den=0, w_n=0, valid_purchases=valid,
                neg=0, n_excl=n - d, regret_excl=0.0)
    c.n = n
    return c


def test_paired_cluster_bootstrap_resamples_whole_clusters():
    """One cluster -> every resample is the whole set -> CI = [point, point]. D: L1 0/3 per context, B0 3/3
    -> diff −1 exactly."""
    a = {f"R045a:e2_m0/ag/{i}": _cell(3, 0) for i in range(4)}
    b = {f"R045a:e2_m0/ag/{i}": _cell(3, 3) for i in range(4)}
    r = l1eval.paired(a, b, sorted(a), n_boot=50, seed_key="t", cluster_of=l1eval.agent_market)
    assert r["n_clusters"] == 1 and r["n_contexts"] == 4
    assert r["estimate"]["D"] == -1.0 and r["ci"]["D"] == [-1.0, -1.0]
    rc = l1eval.paired(a, b, sorted(a), n_boot=50, seed_key="t")
    assert rc["n_clusters"] == 4
    assert l1eval.agent_market("R045a:e2_m0/ta_buyer_p1/7") == "R045a:e2_m0/ta_buyer_p1"


def _cmp(**ci) -> dict:
    base = {m: [-0.01, 0.01] for m in l1eval.METRICS}
    base.update(ci)
    est = {m: (v[0] + v[1]) / 2 for m, v in base.items()}
    return {"ci": base, "estimate": est}


ENG_OK = {"pass": True, "failed": []}


def test_gate_e_go_nogo_review_invalid():
    good = _cmp(D=[-0.3, -0.1])
    compat = {"P-AB": _cmp(D=[-0.2, 0.05]), "P-AB′": _cmp(D=[-0.2, 0.05])}
    assert l1eval.gate_e(good, {"V": 0.95}, compat, ENG_OK)["verdict"] == "GO"
    # rule 1: D CI not wholly < 0
    g = l1eval.gate_e(_cmp(D=[-0.3, 0.01]), {"V": 0.95}, compat, ENG_OK)
    assert g["verdict"] == "NO-GO" and g["failed"] == ["1_D"]
    # rule 2: L1 V below 0.80
    assert l1eval.gate_e(good, {"V": 0.79}, compat, ENG_OK)["failed"] == ["2_V"]
    # rule 3 / 4: W or R wholly > 0
    assert l1eval.gate_e(_cmp(D=[-0.3, -0.1], W=[0.001, 0.02]), {"V": 0.95}, compat, ENG_OK)["failed"] == ["3_W"]
    assert l1eval.gate_e(_cmp(D=[-0.3, -0.1], R=[0.5, 2.0]), {"V": 0.95}, compat, ENG_OK)["failed"] == ["4_R"]
    # rule 6: one persona's D CI wholly > 0
    bad = {"P-AB": _cmp(D=[0.01, 0.2]), "P-AB′": _cmp(D=[-0.2, 0.05])}
    assert l1eval.gate_e(good, {"V": 0.95}, bad, ENG_OK)["failed"] == ["6_persona"]
    # safety review: V point drop 0.04 > 0.03 while the V CI still reaches 0 (rule 2 passes) -> REVIEW, not GO
    rv = l1eval.gate_e(_cmp(D=[-0.3, -0.1], V=[-0.08, 0.0]), {"V": 0.95}, compat, ENG_OK)
    assert rv["verdict"] == "REVIEW" and rv["review"]["triggered"]
    # a V CI wholly < 0 is rule 2 (NO-GO), whatever the review says
    assert l1eval.gate_e(_cmp(D=[-0.3, -0.1], V=[-0.07, -0.01]), {"V": 0.95}, compat, ENG_OK)["failed"] == ["2_V"]
    # a drop of exactly 0.03 (point of [-0.06, 0.0]) does not trigger (> 0.03)
    assert not l1eval.gate_e(_cmp(D=[-0.3, -0.1], V=[-0.06, 0.0]), {"V": 0.95}, compat,
                             ENG_OK)["review"]["triggered"]
    inv = l1eval.gate_e(good, {"V": 0.95}, compat, {"pass": False, "failed": ["infra"]})
    assert inv["verdict"] == "INVALID" and inv["failed"] == ["infra"]


def _gen(adapter, tid, k, tool="wait", infra=False, text="t"):
    return {"adapter": adapter, "persona": "B0", "tid": tid, "k": k, "tool": tool, "args": {}, "infra": infra,
            "text": text}


def test_engineering_checks():
    """infra 1/100 = 1% passes (≤ 1%), 2/100 fails; every pair identical -> adapter not effective."""
    rows = [_gen(a, f"t{i}", 0, text=f"{a}{i}") for i in range(50) for a in ("B0", "L1")]
    ok = {"pass": True}
    ad = {"loaded": True}
    assert l1eval.engineering(rows, ok, ad)["pass"]
    rows1 = [dict(r, infra=(i == 0)) for i, r in enumerate(rows)]
    assert l1eval.engineering(rows1, ok, ad)["checks"]["infra"]["pass"]
    rows2 = [dict(r, infra=(i < 2)) for i, r in enumerate(rows)]
    assert l1eval.engineering(rows2, ok, ad)["failed"] == ["infra"]
    same = [_gen(a, f"t{i}", 0, text="same") for i in range(50) for a in ("B0", "L1")]
    assert l1eval.engineering(same, ok, ad)["failed"] == ["adapter_effective"]
    assert l1eval.engineering(rows, {"pass": False}, ad)["failed"] == ["prompt_rebuild"]
    assert l1eval.engineering(rows, ok, {"loaded": False})["failed"] == ["adapters_loaded"]


def test_read_val_refuses_non_val_rows(tmp_path):
    import gzip
    good = {"id": "R045a:e2_m0/a/1", "meta": {"run": "R045a", "market": "e2_m0", "split": "val"}}
    bad = {"id": "R045b:e2_m0/a/1", "meta": {"run": "R045b", "market": "e2_m0", "split": "val"}}
    for rows, ok in (([good], True), ([good, bad], False)):
        with gzip.open(tmp_path / "val.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rows))
        if ok:
            assert len(l1eval.read_val(tmp_path)) == 1
        else:
            with pytest.raises(ConfigError):
                l1eval.read_val(tmp_path)


def test_load_val_contexts_refuses_r045b(tmp_path):
    d = tmp_path / "R045b"
    d.mkdir()
    with pytest.raises(ConfigError):
        l1eval.load_val_contexts(d, {"x"})


def test_check_l1_adapter_compares_bare_hex(tmp_path, monkeypatch):
    """Regression (R084 lab, 2026-12-16): hash_file returns 'sha256:<hex>' while the registered value is bare
    hex, so the real R083 adapter was refused. The expected hex is hashlib's digest of the file bytes."""
    import hashlib
    (tmp_path / "adapter_model.safetensors").write_bytes(b"r083")
    hexd = hashlib.sha256(b"r083").hexdigest()
    monkeypatch.setattr(l1eval, "R083_SAFETENSORS_SHA256", hexd)
    assert l1eval.check_l1_adapter(tmp_path) == hexd
    (tmp_path / "adapter_model.safetensors").write_bytes(b"other")
    with pytest.raises(ConfigError, match="is not R083"):
        l1eval.check_l1_adapter(tmp_path)

