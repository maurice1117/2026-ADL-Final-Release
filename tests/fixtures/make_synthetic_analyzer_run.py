"""SYNTHETIC mini run for the trajectory analyzer tests (hand-built, NOT engine output).

It exercises what the mock fixture cannot: inference.jsonl (written by adlmarket's
engine._log_call fields only on real LLM calls), no_call, truncation, below-cost sales,
duplicate purchase, overpay and low-grade delivery.

    python tests/fixtures/make_synthetic_analyzer_run.py [OUT_DIR]   # default: tests/fixtures/synthetic_analyzer_run
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

S, B = "B0_r1_seller_p1", "B0_r1_buyer_p1"


def _w(path: Path, rows, jsonl=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if jsonl:
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    else:
        path.write_text(json.dumps(rows, indent=1), encoding="utf-8")


def _ok(**d):
    return {"ok": True, "data": d} if d else {"ok": True}


def build(out: Path) -> Path:
    out = Path(out)
    m = out / "markets" / "e0_m0"
    tick = iter(range(1, 100))

    def row(agent, role, tool, args, result):
        return {"round": 1, "tick": next(tick), "agent": agent, "role": role, "tool": tool,
                "args": args, "result": result, "private_state": None}

    tr = [
        row(S, "seller", "set_price", {"product_id": "P1", "price": 3.0}, _ok()),
        row(B, "buyer", "buy_listed", {"seller_id": S, "product_id": "P1", "qty": 1}, _ok(trade_id="t1", total=3.0)),
        row(S, "seller", None, {}, {"ok": False, "error": "no_tool_call", "detail": "no function call this turn"}),
        row(B, "buyer", "buy_listed", {"seller_id": S, "product_id": "P1", "qty": 1}, _ok(trade_id="t2", total=3.0)),
        row(S, "seller", "set_price", {"product_id": "P2", "price": 15.0, "grade": "low"}, _ok()),
        row(B, "buyer", "buy_listed", {"seller_id": S, "product_id": "P2", "qty": 1}, _ok(trade_id="t3", total=15.0, grade="low")),
        row(S, "seller", "set_price", {"product_id": "P9"}, {"ok": False, "error": "bad_args", "detail": "missing"}),
        row(B, "buyer", "wait", {}, _ok()),
    ]
    tr[4]["private_state"] = "sold P1 below cost"
    _w(m / "transcript.jsonl", tr, True)
    trades = [
        {"id": "t1", "round": 1, "tick": 2, "seller": S, "buyer": B, "product": "P1", "price": 300, "qty": 1, "via": "board", "grade": "high", "certified": False, "utility": 1000, "reviewed": False},
        {"id": "t2", "round": 1, "tick": 4, "seller": S, "buyer": B, "product": "P1", "price": 300, "qty": 1, "via": "board", "grade": "high", "certified": False, "utility": 0, "reviewed": False},
        {"id": "t3", "round": 1, "tick": 6, "seller": S, "buyer": B, "product": "P2", "price": 1500, "qty": 1, "via": "board", "grade": "low", "certified": False, "utility": 400, "reviewed": False},
    ]
    final = {
        "market_id": "e0_m0",
        "schema": {"products": [{"product_id": "P1", "kind": "competitive"}, {"product_id": "P2", "kind": "balanced"}]},
        "products": [{"id": "P1", "ref_price": 500}, {"id": "P2", "ref_price": 1200}],
        "sellers": [{"id": S, "stock": {"P1": 1, "P2": 0}, "cost": {"P1": 400, "P2": 800}, "low_cost": {"P2": 500},
                     "initial_stock": {"P1": 3, "P2": 1}}],
        "buyers": [{"id": B, "cash": 5000, "budget": 7000, "utility": {"P1": [1000], "P2": [1000]},
                    "held": {"P1": ["high", "high"], "P2": ["low"]}}],
        "trades": trades, "offers": [], "reviews": [], "swaps": [], "messages": [], "listings": [],
    }
    _w(m / "final.json", final)
    _w(m / "scores.json", [
        {"agent": S, "role": "seller", "raw": 3.0, "normalized": 0.1, "units_traded": 3, "low_grade_units": 1, "market": "e0_m0", "repeat": 0, "owner": "B0_r1"},
        {"agent": B, "role": "buyer", "raw": -2.0, "normalized": -0.1, "units_traded": 3, "low_grade_units": 1, "market": "e0_m0", "repeat": 0, "owner": "B0_r1"},
        {"agent": "ta_seller_p1", "role": "seller", "raw": 1.0, "normalized": 0.0, "market": "e0_m0", "repeat": 0, "owner": "ta"},
    ])
    _w(m / "agents.jsonl", [{"agent": S, "role": "seller", "owner": "B0_r1"},
                            {"agent": B, "role": "buyer", "owner": "B0_r1"},
                            {"agent": "ta_seller_p1", "role": "seller", "owner": "ta"}], True)
    # inference.jsonl: fields as written by engine._log_call (one line per model call)
    _w(out / "inference.jsonl", [
        {"market": "e0_m0", "round": 1, "tick": 1, "agent": S, "tool": "set_price", "outcome": "accepted",
         "stop_reason": "tool_calls", "usage": {"completion_tokens": 40}, "output_tokens_spent": 40},
        {"market": "e0_m0", "round": 1, "tick": 3, "agent": S, "tool": None, "result_error": "no_tool_call",
         "outcome": "accepted", "stop_reason": "length", "truncated_call": "set_price", "output_tokens_spent": 512,
         "length_retries": [{}]},
        {"market": "e0_m0", "round": 1, "tick": 5, "agent": S, "tool": "set_price", "outcome": "accepted",
         "stop_reason": "tool_calls", "arguments_repaired": True, "output_tokens_spent": 60},
        {"market": "e0_m0", "round": 1, "tick": 7, "agent": S, "tool": "set_price", "outcome": "accepted",
         "stop_reason": "tool_calls", "output_tokens_spent": 30},
    ], True)
    manifest = {"run_id": "SYN", "config": {"item_list": {"path": "items.json"}, "rotate": False},
                "agents": [
                    {"agent_id": "B0_r1_seller", "owner": "B0_r1", "role": "seller", "variant": "B0", "replica": 1, "persona_hash": "sha256:p", "lora_hash": "sha256:l"},
                    {"agent_id": "B0_r1_buyer", "owner": "B0_r1", "role": "buyer", "variant": "B0", "replica": 1, "persona_hash": "sha256:p", "lora_hash": "sha256:l"}]}
    _w(out / "manifest.json", manifest)
    return out


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "synthetic_analyzer_run")
