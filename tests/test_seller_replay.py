"""Seller V1 (R090) replay tests. Real-R010 tests skip when runs/R010 is absent (it is gitignored)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from adlresearch import seller_replay as sr
from adlresearch.errors import ConfigError, FrozenArtifactMismatch

ROOT = Path(__file__).resolve().parents[1]
R010 = ROOT / "runs" / "R010"
needs_r010 = pytest.mark.skipif(not R010.is_dir(), reason="runs/R010 not on this machine")


@pytest.fixture(scope="module")
def ctxs():
    if not R010.is_dir():
        pytest.skip("runs/R010 not on this machine")
    return sr.load_seller_contexts(R010)


@needs_r010
def test_reconstruction_matches_recorded_messages(ctxs):
    rep = sr.reconstruction_check(ctxs)
    assert rep["n"] == 90 and rep["matched"] == 90 and rep["pass"], rep["mismatches"]


@needs_r010
def test_group_counts(ctxs):
    assert sr.group_counts(ctxs) == {"G-all": 90, "G-unlisted": 57, "G-late": 36, "G-loop": 12}
    # plan §4: G-unlisted = r1 ticks 1-18, r2 1-18, r3 1-21
    un = {(c.ctx.agent, c.ctx.tick) for c in ctxs if "G-unlisted" in c.groups}
    assert un == ({("B0_r1_seller_p1", t) for t in range(1, 19)} | {("B0_r2_seller_p1", t) for t in range(1, 19)}
                  | {("B0_r3_seller_p1", t) for t in range(1, 22)})


@needs_r010
def test_recorded_stock0_actions_are_15(ctxs):
    hits = [c for c in ctxs if sr.is_m1_hit(c, {"tool": c.ctx.recorded["tool"], "args": c.ctx.recorded["args"]})]
    assert len(hits) == 15


def test_personas_frozen_and_nested():
    p = sr.load_personas(ROOT)
    assert p["S1"] == (ROOT / sr.S1_PATH).read_text(encoding="utf-8").strip()
    assert p["S2a"].startswith(p["S1"]) and p["S2b"].startswith(p["S2a"])
    sr.check_plan_personas(ROOT, p)


def test_registered_section_hash_unchanged():
    text = (ROOT / sr.PLAN_PATH).read_text(encoding="utf-8")
    assert sr.registered_section_sha(text) == sr.SECTION_SHA256


def test_persona_hash_mismatch_refused(tmp_path):
    for rel in list(sr.PERSONA_PATHS.values()) + ["experiments/frozen_registry.json"]:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, dst)
    sr.load_personas(tmp_path)                                    # untouched copy passes
    (tmp_path / "personas/sr_s2a.md").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(FrozenArtifactMismatch):
        sr.load_personas(tmp_path)


def test_r045b_source_refused(tmp_path):
    d = tmp_path / "R045b"
    (d / "markets").mkdir(parents=True)
    with pytest.raises(ConfigError):
        sr.load_seller_contexts(d)


def test_seller_tools_phase1_channels():
    names = {t["function"]["name"] for t in sr.seller_tools()}
    assert names == {"set_price", "make_offer", "send_message", "post_to_room", "wait"}
    props = next(t for t in sr.seller_tools() if t["function"]["name"] == "set_price")["function"]["parameters"]["properties"]
    assert "grade" in props and "certified" not in props


@needs_r010
def test_mock_replay_1080_and_m1_known_answer(ctxs):
    personas = sr.load_personas(ROOT)

    def first_pid(c, zero):
        stock = c.ctx.obs["you"]["stock"]
        return next(p for p, n in stock.items() if (n == 0) == zero)

    def gen(c, pname, persona, k, seed):
        # S1: stock-0 action on samples 0,1 (of 4); S2a: never; S2b: always
        if pname == "S1":
            zero = k < 2
        elif pname == "S2a":
            zero = False
        else:
            zero = True
        return {"tool": "set_price", "args": {"product_id": first_pid(c, zero), "price": 5.0}, "infra": False}

    rows = sr.run_replay(ctxs, personas, gen)
    assert len(rows) == 90 * 3 * 4
    m1 = sr.m1_by_persona(ctxs, rows)
    assert m1["S1"] == pytest.approx(0.5) and m1["S2a"] == 0.0 and m1["S2b"] == 1.0
    assert sr.summary(ctxs, rows)["groups"]["G-loop"] == 12
    # resume: done rows are not regenerated
    calls = []
    done = {(r["tid"], r["persona"], r["k"]): r for r in rows}
    sr.run_replay(ctxs, personas, lambda *a: calls.append(1) or {}, done=done)
    assert not calls
