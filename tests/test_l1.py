"""LoRA L1: R080 audit (adlresearch.l1audit) and R081 dataset (adlresearch.l1data) -- CPU logic only."""
import json

import pytest

from adlresearch import diag, l1audit, l1data
from adlresearch.errors import ConfigError


def _ctx(nxt=None, board=None, offers=None, history=None, agent="B0_r1_buyer_p1", owner="B0_r1", market="m"):
    obs = {"you": {"utility_of_next_unit": nxt if nxt is not None else {"P1": 10.0}, "cash": 100.0},
           "board": board if board is not None else [
               {"seller": "S1", "product_id": "P1", "price": 2.0, "in_stock": 3},
               {"seller": "S1", "product_id": "P9", "price": 1.0, "in_stock": 3}],
           "offers_to_you": offers or []}
    c = diag.TurnCtx(market=market, agent=agent, owner=owner, tick=3, round=1, obs=obs, system_prompt="",
                     private_state="", last_result=None, history=history or [], turn_index=2,
                     quality_varies=frozenset(), window=6, recorded={})
    c.oracle = diag.oracle_summary(obs, frozenset())
    return c


def _turn(tool, args, result, text=""):
    return [{"role": "user", "content": "obs"},
            {"role": "assistant", "content": text, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]},
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps(result)}]


# ------------------------------------------------------------------------------------------- sources ---

def test_refuses_r045b_and_r045_analysis(tmp_path):
    for name in ("R045b", "R045_analysis"):
        with pytest.raises(ConfigError):
            l1audit.guard_source(tmp_path / name)
    d = tmp_path / "renamed"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"run_id": "R045b"}), encoding="utf-8")
    with pytest.raises(ConfigError):
        l1audit.guard_source(d)


# ---------------------------------------------------------------------------------------- categories ---

def test_categories():
    clean = l1audit.categories(_ctx())
    assert clean["clean"] and clean["trap"] and clean["buy"] and not clean["bulk"] and not clean["stale"]
    hist = [_turn("buy_listed", {"seller_id": "S1", "product_id": "P9", "qty": 3}, {"ok": True},
                  text="P9 is worth 12, buy it")]
    c = l1audit.categories(_ctx(history=hist))
    assert c["bulk"] and c["stale"] and not c["clean"]
    failed = [_turn("buy_listed", {"seller_id": "S1", "product_id": "P1", "qty": 1}, {"ok": False, "error": "no_stock"})]
    assert l1audit.categories(_ctx(history=failed))["clean"]          # a failed purchase is not a purchase
    w = l1audit.categories(_ctx(nxt={"P1": 1.0}))
    assert w["wait"] and not w["buy"]


# ------------------------------------------------------------------------------------ label oracle ---

def test_label_oracle_excludes_bulk_offers_and_breaks_ties():
    offers = [{"offer_id": "O1", "product_id": "P1", "price": 0.1, "qty": 2}]     # net 9.8 but qty 2
    lo = l1audit.label_oracle(_ctx(offers=offers).obs, frozenset())
    assert lo["best"]["kind"] == "listing" and lo["net"] == pytest.approx(8.0)
    assert l1audit.eval_best_is_bulk_offer(_ctx(offers=offers).obs, frozenset())
    board = [{"seller": "S2", "product_id": "P1", "price": 2.0, "in_stock": 1},
             {"seller": "S1", "product_id": "P1", "price": 2.0, "in_stock": 1}]
    lo = l1audit.label_oracle(_ctx(board=board).obs, frozenset())
    assert lo["best"]["seller"] == "S1" and lo["ties"] == 1
    tool, args, _ = l1data.label_call(_ctx(board=board))
    assert (tool, args) == ("buy_listed", {"seller_id": "S1", "product_id": "P1", "qty": 1})
    tool, args, _ = l1data.label_call(_ctx(nxt={"P1": 1.0}))
    assert (tool, args) == ("wait", {})


def test_label_is_valid_and_not_d():
    ctx = _ctx()
    tool, args, lo = l1data.label_call(ctx)
    sc = diag.score_generation(ctx, tool, args)
    assert sc["valid"] and not sc["d_error"] and sc["net"] == pytest.approx(lo["net"])
    t = l1data.target_message(ctx, tool, args)
    assert t["content"] is None and "private_state" not in t["tool_calls"][0]["function"]["arguments"]


# ---------------------------------------------------------------------------------- persona / split ---

def _rows(n):
    return [{"id": f"r{i}", "meta": {"split": "train" if i % 4 else "val",
                                     "primary": ("bulk", "stale", "other")[i % 3]}} for i in range(n)]


def test_persona_rotation_deterministic_and_balanced():
    a, b = _rows(200), _rows(200)
    l1data.assign_personas(a, ("B0", "P-AB", "P-AB′"))
    l1data.assign_personas(list(reversed(b)), ("B0", "P-AB", "P-AB′"))
    assert [r["meta"]["persona"] for r in a] == [r["meta"]["persona"] for r in b]
    strata = {}
    for r in a:
        strata.setdefault((r["meta"]["split"], r["meta"]["primary"]), []).append(r["meta"]["persona"])
    for names in strata.values():
        counts = [names.count(p) for p in ("B0", "P-AB", "P-AB′")]
        assert max(counts) - min(counts) <= 1


def test_split_by_market():
    assert l1data.split_of("R045a", "e2_m0") == "val"
    assert l1data.split_of("R045a", "e0_m0") == "train" and l1data.split_of("R011", "e0_m0") == "train"


# --------------------------------------------------------------------------------------------- gates ---

def test_gate_a_rules():
    ok = l1audit.gate_a({"rho": -0.6, "ci": [-0.8, -0.3]}, {"rate": 0.44, "ci": [0.38, 0.49]}, [])
    assert ok["verdict"] == "CONTINUE"
    assert l1audit.gate_a({"rho": 0.5, "ci": [0.1, 0.8]}, {"rate": 0.1, "ci": [0.0, 0.2]}, [])["verdict"] == "STOP"
    assert l1audit.gate_a({"rho": -0.5, "ci": [-0.8, -0.1]}, {"rate": 0.6, "ci": [0.52, 0.7]}, [])["verdict"] == "STOP"
    assert l1audit.gate_a({"rho": -0.5, "ci": [-0.8, -0.1]}, {"rate": 0.6, "ci": [0.45, 0.7]}, [])["verdict"] == "CONTINUE"
    assert l1audit.gate_a({"rho": -0.5, "ci": [-0.8, -0.1]}, {"rate": 0.1, "ci": [0, 0.2]}, ["x"])["verdict"] == "INVALID"
    assert "notes" in l1audit.gate_a({"rho": -0.1, "ci": [-0.4, 0.2]}, {"rate": 0.1, "ci": [0, 0.2]}, [])


def test_cluster_bootstrap_unit_is_agent_market():
    clusters = {f"am{i}": (i % 2, 1) for i in range(40)}
    r = l1audit.boot_ratio(clusters, n_boot=50)
    assert r["clusters"] == 40 and r["rate"] == pytest.approx(0.5)


def test_gate_b():
    ok = {"ok": True, "failures": 0}
    checks = {c: dict(ok) for c in l1data.INVALID_CHECKS}
    checks["Q9"] = {"ok": True}
    assert l1data.gate_b(checks)["verdict"] == "PASS"
    checks["Q9"] = {"ok": False}
    assert l1data.gate_b(checks)["verdict"] == "STOP"
    checks["Q9"] = {"ok": False, "accepted_by_user": "user 2026-12-12 option (a)"}
    g = l1data.gate_b(checks)
    assert g["verdict"] == "PASS" and g["limitations"]
    checks["Q5"] = {"ok": False, "failures": 1}
    assert l1data.gate_b(checks)["verdict"] == "INVALID"
    partial = {c: dict(ok) for c in ("Q3_roundtrip", "Q4a", "Q4b", "Q8")}
    partial["Q9"] = {"ok": True}
    assert l1data.gate_b(partial)["verdict"] == "PENDING"


def test_streaks():
    ns = lambda p: {"tool": "buy_listed", "args": {"product_id": p}, "result": {"error": "no_stock"}, "llm": {}}
    ok = {"tool": "wait", "args": {}, "result": {"ok": True}, "llm": {}}
    assert l1audit._streaks([ns("P1"), ns("P1"), ok, ns("P1"), ns("P2"), ns("P2"), ns("P2")]) == [2, 1, 3]


def test_truncated_raw_arguments_exclude_the_contexts_that_show_them():
    ok = lambda t: {"tick": t, "llm": {"outcome": "accepted", "raw_arguments": '{"qty": 1, "private_state": "x"}'}}
    cut = lambda t: {"tick": t, "llm": {"outcome": "accepted", "raw_arguments": '{"qty": 1, "private_state": "abc'}}
    budget = lambda t: {"tick": t, "llm": {"outcome": "round_budget_used"}}
    seq = {"m/a": [ok(1), cut(2)] + [ok(t) for t in range(3, 12)]}
    got = sorted(t for _, t in l1data.truncated_in_window(seq, window=6))
    assert got == [3, 4, 5, 6, 7, 8]                     # the cut turn (tick 2) is in the last 6 entries
    seq = {"m/a": [cut(1), budget(2), budget(3), ok(4)]}
    assert sorted(t for _, t in l1data.truncated_in_window(seq, window=6)) == [4]


# ------------------------------------------------------------------- R088D contention-aware relabel ---
# Expected values: net = utility_of_next_unit - price (diag.oracle_candidates); e.g. P1 util 10 - price 2 = 8,
# P2 util 7 - price 1 = 6, offer O1 util 7 - 1.5 = 5.5.

def _relabel_ctx(board, offers=None, nxt=None):
    return _ctx(nxt=nxt or {"P1": 10.0, "P2": 7.0}, board=board, offers=offers)


def test_avoid_contested_moves_a_stock_1_best_to_the_best_uncontested():
    board = [{"seller": "S1", "product_id": "P1", "price": 2.0, "in_stock": 1},     # net 8, contested
             {"seller": "S2", "product_id": "P2", "price": 1.0, "in_stock": 2}]     # net 6
    ctx = _relabel_ctx(board)
    assert l1data.label_call(ctx)[:2] == ("buy_listed", {"seller_id": "S1", "product_id": "P1", "qty": 1})
    tool, args, lo = l1data.label_call(ctx, "avoid_contested")
    assert (tool, args) == ("buy_listed", {"seller_id": "S2", "product_id": "P2", "qty": 1})
    assert lo["contested"] and lo["relabeled"]
    assert lo["net"] == pytest.approx(6.0) and lo["oracle_net"] == pytest.approx(8.0)
    sc = diag.score_generation(ctx, tool, args)
    assert sc["valid"] and not sc["d_error"] and sc["net"] == pytest.approx(lo["net"])


def test_avoid_contested_keeps_uncontested_best_and_prefers_offers():
    board = [{"seller": "S1", "product_id": "P1", "price": 2.0, "in_stock": 2},     # net 8, in_stock 2 -> kept
             {"seller": "S2", "product_id": "P2", "price": 1.0, "in_stock": 1}]
    tool, args, lo = l1data.label_call(_relabel_ctx(board), "avoid_contested")
    assert args["seller_id"] == "S1" and not lo["contested"] and not lo["relabeled"]
    # contested best, the only uncontested positive candidate is an offer to the buyer (never contested)
    board = [{"seller": "S1", "product_id": "P1", "price": 2.0, "in_stock": 1},
             {"seller": "S2", "product_id": "P2", "price": 1.0, "in_stock": 1}]
    offers = [{"offer_id": "O1", "product_id": "P2", "price": 1.5, "qty": 1}]
    tool, args, lo = l1data.label_call(_relabel_ctx(board, offers), "avoid_contested")
    assert (tool, args) == ("accept_offer", {"offer_id": "O1"}) and lo["net"] == pytest.approx(5.5)


def test_avoid_contested_without_alternative_keeps_r081_label():
    board = [{"seller": "S1", "product_id": "P1", "price": 2.0, "in_stock": 1},
             {"seller": "S2", "product_id": "P2", "price": 8.0, "in_stock": 5}]     # net -1: not an alternative
    tool, args, lo = l1data.label_call(_relabel_ctx(board), "avoid_contested")
    assert args["seller_id"] == "S1" and lo["contested"] and not lo["relabeled"]
    assert l1data.label_call(_relabel_ctx(board, nxt={"P1": 1.0, "P2": 1.0}), "avoid_contested")[0] == "wait"
    with pytest.raises(ConfigError):
        l1data.label_call(_relabel_ctx(board), "nope")
    assert l1data.LABEL_RULES == {"oracle": "R081", "avoid_contested": "R088D"}
    assert l1data.CONTESTED_MAX_STOCK == 1                     # L1_PRE_FREEZE_PRIORITIES §1.2 "avoid <= 1"


def _drow(i, target, relabeled=None, split="train"):
    meta = {"split": split, "persona": "B0", "primary": "trap", "categories": {"trap": True},
            "label_net": 6.0, "oracle_label_net": 8.0 if relabeled else 6.0}
    if relabeled is not None:
        meta.update(contested=relabeled, relabeled=relabeled)
    return {"id": f"r{i}", "tools": [], "messages": [{"role": "user", "content": f"m{i}"}],
            "target": {"t": target}, "meta": meta}


def test_compare_base_q10_and_relabel_stats():
    base = [_drow(0, "a"), _drow(1, "b")]
    ok = [_drow(0, "a", False), _drow(1, "c", True)]
    q = l1data.compare_base(ok, base)
    assert q["ok"] and q["targets_changed"] == 1
    assert not l1data.compare_base([_drow(0, "z", False), _drow(1, "c", True)], base)["ok"]   # change w/o relabel
    assert not l1data.compare_base([_drow(0, "a", False)], base)["ok"]                        # sample missing
    moved = [_drow(0, "a", False), _drow(1, "c", True)]
    moved[0]["messages"] = [{"role": "user", "content": "other"}]
    assert not l1data.compare_base(moved, base)["ok"]                                         # prompt changed
    st = l1data.relabel_stats(ok)
    assert st["train"]["contexts"] == 2 and st["train"]["relabeled"] == 1
    assert st["train"]["net_given_up_sum"] == pytest.approx(2.0)          # 8 - 6 on the relabeled row
    checks = {c: {"ok": True} for c in l1data.INVALID_CHECKS}
    checks["Q9"] = {"ok": True}
    checks["Q10"] = {"ok": False}
    assert l1data.gate_b(checks)["verdict"] == "INVALID"


def _base_dir(tmp_path, with_quality, verdict="PASS"):
    """A base dataset dir like the lab's R081 (from r081_dataset.tar.gz: train / val / manifest.json only),
    optionally with quality.json; hashes come from hash_file, the Q9 note is the R081 limitation text."""
    from adlresearch.hashing import hash_file
    d = tmp_path / "R081"
    d.mkdir()
    files = {}
    for n in ("train", "val"):
        (d / f"{n}.jsonl.gz").write_bytes(n.encode())
        files[n] = {"sha256": hash_file(d / f"{n}.jsonl.gz"), "bytes": len(n)}
    note = "Q9 below minimum, accepted by the user as a limitation (x)"
    gate = {"verdict": verdict, "failed": [], "pending": [], "limitations": [note]}
    (d / "manifest.json").write_text(json.dumps({"run_id": "R081", "gate": gate, "outputs": files}), encoding="utf-8")
    if with_quality:
        (d / "quality.json").write_text(json.dumps({"gate": gate, "files": files,
                                                    "checks": {"Q9": {"accepted_by_user": "x"}}}), encoding="utf-8")
    return d, note


def test_load_base_reads_manifest_when_quality_json_is_missing(tmp_path):
    """Regression (2026-12-17 lab): the lab's runs/R081 has no quality.json, and build crashed reading it."""
    d, note = _base_dir(tmp_path, with_quality=False)
    b = l1data.load_base(d)
    assert b["source"] == "manifest.json" and b["q9_accepted"] == "x" and set(b["files"]) == {"train", "val"}
    assert note == f"Q9 below minimum, accepted by the user as a limitation ({b['q9_accepted']})"   # not wrapped twice
    (d / "train.jsonl.gz").write_bytes(b"changed")
    with pytest.raises(ConfigError, match="G-B's"):
        l1data.load_base(d)


def test_load_base_prefers_quality_json_and_needs_pass(tmp_path):
    d, _ = _base_dir(tmp_path, with_quality=True)
    assert l1data.load_base(d)["source"] == "quality.json" and l1data.load_base(d)["q9_accepted"] == "x"
    d2, _ = _base_dir(tmp_path / "b", with_quality=False, verdict="PENDING") if (tmp_path / "b").mkdir() is None else None
    with pytest.raises(ConfigError, match="not PASS"):
        l1data.load_base(d2)
    with pytest.raises(ConfigError, match="neither"):
        l1data.load_base(tmp_path)
