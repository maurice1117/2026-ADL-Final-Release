"""Regenerates tests/fixtures/sample.jsonl (hand-designed records mirroring the official
schema: OpenAI-style tool_calls with JSON-string arguments, tool role, `train` flags)."""
import json
from pathlib import Path

TOOLS = [
    {"type": "function", "function": {"name": "wait", "description": "Do nothing.",
     "parameters": {"type": "object", "properties": {"private_state": {"type": "string"}},
                    "required": [], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "buy_listed", "description": "Buy.",
     "parameters": {"type": "object", "properties": {
         "seller_id": {"type": "string"}, "product_id": {"type": "string"},
         "qty": {"type": "integer", "minimum": 1}, "private_state": {"type": "string"}},
         "required": ["seller_id", "product_id", "qty"], "additionalProperties": False}}},
]


def system(role, window=6, persona="You are a careful agent."):
    return (f"You are an autonomous agent in a simulated marketplace.\n\nROLE: {role}\n\n"
            f"- Only the last {window} turns are shown to you in full.\n\n<<<PERSONA_SECTION>>>\n"
            f"{persona}\n<<<END_PERSONA_SECTION>>>\n\nYOUR SITUATION: {{}}")


def obs(cash=150.0):
    return json.dumps({"round": 1, "you": {"cash": cash}})


def call(i, name, args, as_string=True, train=None):
    a = json.dumps(args) if as_string else args
    m = {"role": "assistant", "content": None,
         "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": a}}]}
    if train is not None:
        m["train"] = train
    return m


def tool(i):
    return {"role": "tool", "tool_call_id": f"call_{i}", "content": '{"ok": true}'}


def episode(rid, role, n_turns=2, window=6, persona="You are a careful agent.", tail="",
            outcome=None, first=None):
    msgs = [{"role": "system", "content": system(role, window, persona)}]
    for i in range(1, n_turns + 1):
        msgs.append({"role": "user", "content": obs() + tail})
        msgs.append(first(i) if first and i == 1 else call(i, "wait", {"private_state": f"t{i}"}))
        msgs.append(tool(i))
    oc = outcome or {"end": "market_closed", "price": 10.0, "qty": 2, "profit": 5.0,
                     "seller_turns_used": 3 if role == "seller" else None,
                     "buyer_turns_used": 3 if role == "buyer" else None}
    return {"id": rid, "role": role, "tools": TOOLS, "messages": msgs, "outcome": oc}


recs = []
# good episode aaaa: one seller, one buyer
recs.append(episode("aaaa-0001", "seller"))
recs.append(episode("aaaa-0002", "buyer", first=lambda i: call(i, "buy_listed",
              {"seller_id": "seller_1", "product_id": "P1", "qty": 1}, train=False)))
# second episode, old history window (12), different persona, no deal
recs.append(episode("bbbb-0001", "seller", window=12, persona="Cartel persona: collude.",
                    outcome={"end": "market_closed", "price": None, "qty": 0, "profit": 0.0,
                             "seller_turns_used": 5, "buyer_turns_used": None}))
# long record (tokens by approx counter)
recs.append(episode("cccc-0001", "buyer", n_turns=3, tail="x" * 40000))
# thinking present (reasoning_content + <think> tag)
r = episode("dddd-0001", "seller")
r["messages"][2]["reasoning_content"] = "let me think"
r["messages"][5]["content"] = "<think>hmm</think>"
recs.append(r)
# MISMATCH 1: Hermes-style JSON tool call embedded in content
r = episode("eeee-0001", "seller")
r["messages"][2] = {"role": "assistant",
                    "content": '<tool_call>\n{"name": "wait", "arguments": {}}\n</tool_call>'}
recs.append(r)
# MISMATCH 2: arguments not JSON; MISMATCH 3: unknown function / wrong type
r = episode("eeee-0002", "buyer")
r["messages"][2]["tool_calls"][0]["function"]["arguments"] = "{not json"
r["messages"][5] = call(2, "buy_listed", {"seller_id": "s", "product_id": "P", "qty": "two"})
recs.append(r)
# MATCH variant: qwen3_coder XML written directly in content
r = episode("ffff-0001", "seller")
r["messages"][2] = {"role": "assistant", "content":
    "<tool_call>\n<function=wait>\n<parameter=private_state>\nplan\n</parameter>\n</function>\n</tool_call>"}
del r["messages"][3]  # the tool reply of the structured call no longer applies
recs.append(r)
# ---- invalid records ----
recs.append({"id": "bad-1", "role": "seller", "tools": TOOLS, "messages": []})      # missing outcome, empty msgs
recs.append({"id": "aaaa-0001", "role": "farmer", "tools": [], "messages": "x", "outcome": 3})  # dup id etc.
recs.append(episode("gggg-0001", "seller", outcome={"end": "market_closed", "price": "n/a"}))
r = episode("gggg-0002", "buyer"); r["messages"][0]["content"] = system("seller")  # role mismatch
recs.append(r)
recs.append("not an object")

out = Path(__file__).parent / "fixtures" / "sample.jsonl"
out.write_text("\n".join(json.dumps(x) for x in recs) + "\n", encoding="utf-8")
print(len(recs), "records ->", out)
