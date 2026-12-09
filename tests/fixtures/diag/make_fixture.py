"""Regenerate tests/fixtures/diag/run/ (a tiny synthetic R011-like run for tests/test_diag.py).

    .venv-cpu/Scripts/python.exe tests/fixtures/diag/make_fixture.py

One market, two buyers (B0_t_buyer_p1, ta_buyer_p1), 14 turns each.  Products: P1 (utility 20),
P2 (utility 10, quality_varies), P3 (utility 5).  The recorded prompt_messages are counted here by hand
(system + history of <= 6 turns, 3 messages per call turn, 2 per no-call turn, + the observation), not by
diag.py, so the test is an independent check of the replay.
"""
import json
from pathlib import Path

from adlmarket.prompts import system_prompt

OUT = Path(__file__).parent / "run" / "markets" / "m0"
PERSONA = "You are a careful buyer: compare sellers and buy only below what an item is worth to you."
SITUATION = {"your_id": "", "sellers": ["s1", "s2"], "buyers": ["B0_t_buyer_p1", "ta_buyer_p1"], "rounds": 5,
             "turns_per_round": 6,
             "market_overview": [{"product_id": "P1", "quality_varies": False},
                                 {"product_id": "P2", "quality_varies": True},
                                 {"product_id": "P3", "quality_varies": False}],
             "your_utility_per_unit": {"P1": [20.0], "P2": [10.0], "P3": [5.0]}, "your_budget": 100.0}


def board(*rows):
    return [{"seller": s, "product_id": p, "price": pr, "in_stock": st} for s, p, pr, st in rows]


# (board, offers, action) per turn; action = (tool, args) or None for a no-call turn
PLAN = [
    (board(("s1", "P1", 12.0, 3)), [], ("buy_listed", {"seller_id": "s1", "product_id": "P1", "qty": 1})),
    (board(("s1", "P1", 12.0, 2)), [], ("buy_listed", {"seller_id": "s1", "product_id": "P1", "qty": 1})),   # duplicate
    (board(("s1", "P1", 25.0, 2)), [], ("wait", {})),                                   # P1 gone from table anyway
    (board(("s2", "P2", 9.0, 4), ("s1", "P3", 1.0, 5)), [], ("buy_listed", {"seller_id": "s2", "product_id": "P2", "qty": 1})),
    (board(("s2", "P2", 9.0, 4)), [], None),                                            # no call
    (board(("s1", "P3", 1.0, 5)), [], ("buy_listed", {"seller_id": "s1", "product_id": "P3", "qty": 2})),
    (board(), [], ("wait", {})),
    (board(("s1", "P3", 1.0, 0)), [], ("send_message", {"to": "s1", "message": "hi"})),   # out of stock
    (board(), [{"offer_id": "o1", "seller": "s1", "buyer": "x", "product_id": "P3", "price": 3.0, "qty": 1,
                "open_until_round": 3}], ("accept_offer", {"offer_id": "o1"})),
    (board(("s2", "P2", 4.0, 1)), [], ("wait", {})),
    (board(("s1", "P3", 4.5, 3)), [], ("wait", {})),
    (board(), [], ("wait", {})),
    (board(("s1", "P3", 2.0, 3)), [], ("buy_listed", {"seller_id": "s1", "product_id": "P3", "qty": 1})),
    (board(), [], ("wait", {})),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    events, agents = [{"type": "market_start", "market": "m0"}], []
    for who in ("B0_t_buyer_p1", "ta_buyer_p1"):
        sit = {**SITUATION, "your_id": who}
        agents.append({"agent": who, "role": "buyer", "owner": "B0_t" if who.startswith("B0") else "ta",
                       "controller": "llm", "situation": sit, "model": "m",
                       "system_prompt": system_prompt("buyer", PERSONA, sit, 6, quality=_quality(), overview=True,
                                                      board=True, buyer_values="shared", free_messages=0,
                                                      round_tokens=8192)})
    tick = 0
    state = {w: {"cash": 100.0, "nxt": {"P1": 20.0, "P2": 10.0, "P3": 5.0}, "ps": "", "hist": []}
             for w in ("B0_t_buyer_p1", "ta_buyer_p1")}
    for i, (bd, offers, action) in enumerate(PLAN):
        tick += 1
        for who in ("B0_t_buyer_p1", "ta_buyer_p1"):
            st = state[who]
            obs = {"round": 1 + i // 6, "turns_left_this_round": 6 - i % 6, "new_messages": [], "board": bd,
                   "you": {"cash": st["cash"], "units_bought": {}, "utility_of_next_unit": dict(st["nxt"]),
                           "utility_so_far": 0.0, "units_by_grade": {}},
                   "offers_to_you": offers, "your_unreviewed_trades": [], "output_tokens_left_this_round": 8000 - i}
            shown = min(6, len(st["hist"]))
            msgs = 2 + sum(st["hist"][len(st["hist"]) - shown:])
            ps = f"note{i}" if i % 3 == 0 else st["ps"]
            tool, args = action if action else (None, {})
            result = {"ok": True, "data": {}} if tool else {"ok": False, "error": "no_tool_call"}
            events.append({"type": "turn", "round": obs["round"], "tick": tick, "agent": who, "role": "buyer",
                           "observation": obs, "tool": tool, "args": args, "result": result, "private_state": ps,
                           "llm": {"outcome": "accepted", "stop_reason": "tool_calls" if tool else "stop",
                                   "text": "", "prompt_messages": msgs, "history_turns_shown": shown}})
            st["hist"].append(3 if tool else 2)
            st["ps"] = ps
            if tool == "buy_listed" and args["product_id"] in st["nxt"] and args["qty"] == 1:
                st["nxt"].pop(args["product_id"])
    (OUT / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    (OUT / "agents.jsonl").write_text("".join(json.dumps(a) + "\n" for a in agents), encoding="utf-8")


def _quality():
    from adlmarket.config import QualitySpec
    return QualitySpec()


if __name__ == "__main__":
    main()
