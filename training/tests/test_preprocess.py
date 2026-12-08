import copy
import json

import pytest

from marketdata import preprocess as pp
from marketdata.preprocess import (IGNORE_INDEX, ChatTemplateTokenizer, PreprocessConfig,
                                   build_sample, iter_samples, preprocess, segment_turns,
                                   split_by_prefix)

TOOLS = [{"type": "function", "function": {"name": "wait", "description": "", "parameters": {
    "type": "object", "properties": {"note": {"type": "string"}}, "required": [],
    "additionalProperties": False}}},
    {"type": "function", "function": {"name": "set_price", "description": "", "parameters": {
        "type": "object", "properties": {"product_id": {"type": "string"}, "price": {"type": "number"}},
        "required": ["product_id", "price"], "additionalProperties": False}}}]
OUTCOME = {"end": "deal", "price": 1.0, "qty": 1, "profit": 1.0,
           "seller_turns_used": 3, "buyer_turns_used": None}


def call(n, name="wait", args=None):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": f"call_{n}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(args or {})}}]}


def make_record(rid, n_turns=4, role="seller", window=6, extra=None):
    sysmsg = (f"You are an agent.\n\nROLE: {role}\nOnly the last {window} turns are shown.\n"
              "<<<PERSONA_SECTION>>>\npersona\n<<<END_PERSONA_SECTION>>>\n"
              '"product_id": "P1"')
    msgs = [{"role": "system", "content": sysmsg}]
    for t in range(1, n_turns + 1):
        msgs.append({"role": "user", "content": json.dumps({"round": t})})
        msgs.append(call(t))
        msgs.append({"role": "tool", "tool_call_id": f"call_{t}", "content": '{"ok": true}'})
    rec = {"id": rid, "role": role, "tools": TOOLS, "messages": msgs, "outcome": dict(OUTCOME)}
    for idx, patch in (extra or {}).items():
        msgs[idx].update(patch)
    return rec


def run(records, **kw):
    return preprocess(records, PreprocessConfig(**kw))


def samples_of(result, role="seller"):
    out = []
    for part in result["splits"][role].values():
        for r in part:
            out += list(iter_samples(r, result["stats"]["config"]["window_turns"]))
    return out


# --- per-turn samples & inference-time window ---------------------------------------

def test_one_sample_per_assistant_turn_with_inference_window():
    rec = make_record("aaaa-1", n_turns=9)
    res = run([rec, make_record("bbbb-1", n_turns=2)], val_fraction=0.5)
    s = {x["id"]: x for x in samples_of(res)}["aaaa-1#t8"]
    # system + 6 past turns x (user, assistant, tool) + current observation
    assert len(s["messages"]) == 1 + 6 * 3 + 1
    assert s["messages"][0] is not None and s["messages"][0]["role"] == "system"
    assert s["messages"][1]["content"] == rec["messages"][1 + 2 * 3]["content"]  # turn index 2 is oldest shown
    assert s["messages"][-1]["role"] == "user" and s["target"]["role"] == "assistant"
    assert s["window_turns_shown"] == 6
    first = {x["id"]: x for x in samples_of(res)}["aaaa-1#t0"]
    assert len(first["messages"]) == 2 and first["window_turns_shown"] == 0
    assert res["stats"]["roles"]["seller"]["samples_kept"] == 11


def test_old_window_records_rebuilt_with_six_turn_window_system_unchanged():
    rec = make_record("aaaa-1", n_turns=9, window=12, role="buyer")
    res = run([rec])
    assert res["stats"]["roles"]["buyer"]["history_window_declared"] == {"12": 1}
    s = {x["id"]: x for x in samples_of(res, "buyer")}["aaaa-1#t8"]
    assert len(s["messages"]) == 1 + 6 * 3 + 1
    assert s["messages"][0]["content"] == rec["messages"][0]["content"]
    assert "last 12 turns" in s["messages"][0]["content"]


# --- train:false, reasoning, think, invalid calls ------------------------------------

def test_train_false_turn_has_no_sample_but_stays_in_context():
    rec = make_record("aaaa-1", n_turns=3, extra={5: {"train": False}})  # turn 1's assistant
    res = run([rec])
    ids = {s["id"] for s in samples_of(res)}
    assert ids == {"aaaa-1#t0", "aaaa-1#t2"}
    ctx = {s["id"]: s for s in samples_of(res)}["aaaa-1#t2"]
    assert any(m.get("tool_calls") and m["tool_calls"][0]["id"] == "call_2" for m in ctx["messages"])
    assert "train" not in json.dumps(ctx)
    assert res["stats"]["roles"]["seller"]["samples_dropped"]["train_false"] == 1


def test_reasoning_and_think_removed_everywhere():
    rec = make_record("aaaa-1", n_turns=3, extra={
        2: {"reasoning_content": "secret plan"},
        5: {"content": "<think>hmm</think>\nok", "reasoning_content": "x"}})
    res = run([rec])
    blob = json.dumps(samples_of(res))
    assert "secret plan" not in blob and "<think>" not in blob and "reasoning_content" not in blob
    c = res["stats"]["roles"]["seller"]["counters"]
    assert c["reasoning_content_dropped"] == 2 and c["think_blocks_removed"] == 1
    t1 = {s["id"]: s for s in samples_of(res)}["aaaa-1#t1"]
    assert t1["target"]["content"] == "ok"


def test_invalid_tool_call_gives_no_sample_but_stays_in_context():
    rec = make_record("aaaa-1", n_turns=3)
    rec["messages"][5]["tool_calls"][0]["function"]["arguments"] = "{not json"
    res = run([rec])
    assert {s["id"] for s in samples_of(res)} == {"aaaa-1#t0", "aaaa-1#t2"}
    ctx = {s["id"]: s for s in samples_of(res)}["aaaa-1#t2"]
    assert ctx["messages"][5]["tool_calls"][0]["function"]["arguments"] == {}
    st = res["stats"]["roles"]["seller"]
    assert st["samples_dropped"]["invalid_tool_call"] == 1
    assert st["counters"]["invalid_tool_call:arguments_not_json"] == 1


def test_assistant_empty_record_dropped_by_schema():
    bad = make_record("bbbb-1")
    bad["messages"][2] = {"role": "assistant", "content": ""}
    res = run([make_record("aaaa-1"), bad])
    assert res["stats"]["records_dropped_invalid"] == 1
    assert res["stats"]["invalid_reason_counts"]["assistant_empty"] == 1
    assert res["stats"]["roles"]["seller"]["records"] == 1


# --- conversion switch ---------------------------------------------------------------

def test_convert_on_turns_arguments_into_dicts_and_counts():
    res = run([make_record("aaaa-1")])
    s = samples_of(res)[0]
    assert s["target"]["tool_calls"][0]["function"]["arguments"] == {}
    assert res["stats"]["roles"]["seller"]["counters"]["tool_calls_converted"] == 4


def test_convert_off_keeps_assistant_content_verbatim():
    rec = make_record("aaaa-1", n_turns=3, extra={2: {"reasoning_content": "r"}})
    orig = copy.deepcopy(rec)
    res = run([rec], convert=False)
    for s in samples_of(res):
        k = s["turn"]
        o = orig["messages"][1 + 3 * k + 1]
        assert s["target"]["content"] == o["content"]
        assert s["target"]["tool_calls"] == o["tool_calls"]      # arguments still JSON strings
    assert "tool_calls_converted" not in res["stats"]["roles"]["seller"]["counters"]
    assert rec == orig                                            # input untouched


# --- max_len -------------------------------------------------------------------------

def test_over_max_len_counted_and_dropped_never_truncated():
    rec = make_record("aaaa-1", n_turns=8)
    counter = lambda s: 100 * len(s["messages"])
    res = preprocess([rec], PreprocessConfig(max_len=500), token_counter=counter)
    got = samples_of(res)
    assert got and all(counter(s) <= 500 for s in got)
    assert all(s["messages"][0]["role"] == "system" for s in got)
    st = res["stats"]["roles"]["seller"]
    assert st["samples_dropped"]["over_max_len"] == 8 - len(got) > 0
    assert st["tokens_per_sample"]["all"]["max"] <= 500


# --- split / hash --------------------------------------------------------------------

def many(prefixes, per=10):
    return [make_record(f"{p}-{i:04d}", n_turns=1) for p in prefixes for i in range(per)]


def test_split_groups_by_prefix_without_leakage_and_is_deterministic():
    recs = many(["aa", "bb", "cc", "dd", "ee", "ff", "gg", "hh", "ii", "jj"])
    tr, va, info = split_by_prefix(recs, 0.1, 0)
    assert va and tr and {r["id"][:2] for r in tr}.isdisjoint({r["id"][:2] for r in va})
    assert info["val_records"] == 10 and info["grouped"]
    tr2, va2, _ = split_by_prefix(list(reversed(recs)), 0.1, 0)
    assert {r["id"] for r in va2} == {r["id"] for r in va}
    _, va3, _ = split_by_prefix(recs, 0.1, 1)
    assert isinstance(va3, list)


def test_split_through_pipeline_has_no_group_overlap():
    res = run(many(["aa", "bb", "cc", "dd"]), val_fraction=0.25)
    sp = res["splits"]["seller"]
    assert {r["id"][:2] for r in sp["train"]}.isdisjoint({r["id"][:2] for r in sp["val"]})


def test_data_hash_deterministic_and_sensitive():
    recs = many(["aa", "bb", "cc"])
    h1 = run(recs)["stats"]["data_hash"]
    assert run(list(reversed(copy.deepcopy(recs))))["stats"]["data_hash"] == h1
    assert run(recs, convert=False)["stats"]["data_hash"] != h1
    changed = copy.deepcopy(recs)
    changed[0]["messages"][1]["content"] = "{}"
    assert run(changed)["stats"]["data_hash"] != h1


def test_no_outcome_based_filtering():
    a, b = make_record("aaaa-1"), make_record("bbbb-1")
    b["outcome"] = {"end": "no_deal", "price": None, "qty": 0, "profit": -5.0,
                    "seller_turns_used": 9, "buyer_turns_used": None}
    res = run([a, b])
    assert res["stats"]["roles"]["seller"]["records"] == 2


def test_write_and_reload_roundtrip(tmp_path):
    res = run(many(["aa", "bb"], per=3))
    pp.write_outputs(res, tmp_path)
    assert (tmp_path / "preprocess_stats.json").exists()
    back = pp.load_prepared(tmp_path / "seller_train.jsonl") + pp.load_prepared(tmp_path / "seller_val.jsonl")
    assert len(back) == 6 and all(r["samples"] for r in back)


# --- loss mask -----------------------------------------------------------------------

class FakeTok:
    """Char-level tokenizer with a minimal ChatML-ish template."""

    def apply_chat_template(self, messages, tools=None, tokenize=False,
                            add_generation_prompt=False, enable_thinking=True):
        out = f"[tools:{len(tools or [])}]"
        for m in messages:
            body = m.get("content") or ""
            for tc in m.get("tool_calls") or []:
                body += pp.render_tool_call(tc["function"]["name"], tc["function"]["arguments"])
            out += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
        return out

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_loss_mask_covers_only_target_assistant_tokens():
    rec = pp.clean_record(make_record("aaaa-1", n_turns=3), PreprocessConfig(), pp.Counter(), pp.Counter())
    sample = build_sample(rec, 2, 6)
    tok = ChatTemplateTokenizer(FakeTok())
    enc = tok.encode(sample)
    ids, labels = enc["input_ids"], enc["labels"]
    assert len(ids) == len(labels) == tok(sample)
    learned = "".join(chr(i) for i, l in zip(ids, labels) if l != IGNORE_INDEX)
    assert learned.startswith("<tool_call>") and learned.endswith("<|im_end|>")
    assert "<|im_start|>" not in learned and "round" not in learned
    assert all(l == i for l, i in zip(labels, ids) if l != IGNORE_INDEX)
    prompt_len = labels.index(next(l for l in labels if l != IGNORE_INDEX))
    assert all(l == IGNORE_INDEX for l in labels[:prompt_len])


def test_prefix_mismatch_is_loud():
    class Bad(FakeTok):
        def apply_chat_template(self, messages, tools=None, tokenize=False,
                                add_generation_prompt=False, enable_thinking=True):
            return ("P" if add_generation_prompt else "Q") + "x"
    rec = pp.clean_record(make_record("aaaa-1"), PreprocessConfig(), pp.Counter(), pp.Counter())
    with pytest.raises(pp.PrefixMismatch):
        ChatTemplateTokenizer(Bad()).encode(build_sample(rec, 1, 6))


def test_segment_turns_layout():
    rec = make_record("aaaa-1", n_turns=2)
    assert segment_turns(rec["messages"]) == [[1, 2, 3], [4, 5, 6]]


def test_training_package_does_not_import_research_code():
    import inspect
    assert "adlresearch" not in inspect.getsource(pp) and "adlmarket" not in "".join(
        l for l in inspect.getsource(pp).splitlines() if l.startswith(("import", "from")))
