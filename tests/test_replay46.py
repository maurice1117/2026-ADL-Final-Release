"""Ticket 10: R046 mechanism-driven offline replay (adlresearch.replay46). CPU only."""
import json
import shutil
from pathlib import Path

import pytest

from adlmarket.client import CallResult, ToolCall
from adlresearch import diag, replay46 as r46
from adlresearch.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAN = REPO_ROOT / "refine-logs" / "EXPERIMENT_PLAN.md"
SRC = {"R011": REPO_ROOT / "runs" / "R011", "R045a": REPO_ROOT / "runs" / "R045a"}
LOCAL_OK = all((p / "markets").is_dir() for p in SRC.values())
needs_runs = pytest.mark.skipif(not LOCAL_OK, reason="runs/R011 and runs/R045a are not on this machine")
VLLM = "vllm serve Qwen/Qwen3.5-4B --port 8000"
LAB = "NVIDIA GeForce RTX 3090"


# ========================================================================================= personas ===

def test_addons_are_verbatim_in_the_plan():
    plan = PLAN.read_text(encoding="utf-8")
    for text in r46.ADDONS.values():
        assert f"`{text}`" in plan


def test_persona_files_equal_b0_plus_addon_and_are_frozen():
    b0 = (REPO_ROOT / r46.B0_PATH).read_text(encoding="utf-8")
    reg = json.loads((REPO_ROOT / "experiments" / "frozen_registry.json").read_text(encoding="utf-8"))["entries"]
    registered = {e["path"]: e["sha256"] for e in reg.values() if e.get("kind") == "persona"}
    for rule, name in r46.RULE_PERSONA.items():
        p = REPO_ROOT / r46.PERSONA_FILES[name]
        assert p.read_text(encoding="utf-8").replace("\r\n", "\n") == r46.compose_persona(b0, (rule,))
        assert registered[r46.PERSONA_FILES[name]] == r46.hash_path(p)
    assert r46.persona_texts(REPO_ROOT)["B0-q1"].startswith(b0.strip() + "\n")


def test_compose_combined_uses_fixed_order():
    t = r46.compose_persona("B0 text\n", ("terse", "q1"))
    assert t == "B0 text\n" + r46.ADDONS["q1"] + "\n" + r46.ADDONS["terse"] + "\n"
    with pytest.raises(ConfigError):
        r46.compose_persona("B0", ("nope",))


def test_r045b_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="held-out"):
        r46.check_source("R045b", tmp_path / "x")
    d = tmp_path / "renamed"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"run_id": "R045b"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="held-out"):
        r46.load_sources({"R011": d})


# ============================================================================== selection (local data) ===

@pytest.fixture(scope="module")
def local():
    ctxs = r46.load_sources(SRC)
    bulk = r46.bulk_agent_markets(SRC)
    return ctxs, bulk, r46.select_contexts(ctxs, bulk)


@needs_runs
def test_selection_on_local_runs(local):
    ctxs, bulk, sel = local
    assert bulk == r46.EXPECTED_BULK
    assert sel["counts"] == {"a_tick2": 12, "a_bulk": 60, "b": 135}
    assert sel["n_agent_markets_b"] == 9 and not sel["notes"]
    tick2 = [x for x in sel["rows"] if x["part"] == "a_tick2"]
    assert sorted(x["run"] for x in tick2).count("R011") == 3 and all(x["tick"] == 2 for x in tick2)
    assert all(x["run"] == "R045a" for x in sel["rows"] if x["part"] == "b")
    assert all(x["tick"] > 2 for x in sel["rows"] if x["part"] == "a_bulk")
    assert r46.select_contexts(ctxs, bulk)["hash"] == sel["hash"]           # deterministic


@needs_runs
def test_selection_refuses_unexpected_bulk_set(local):
    ctxs, bulk, _ = local
    with pytest.raises(ConfigError, match="qty > 1"):
        r46.select_contexts(ctxs, set(list(bulk)[:2]))


@needs_runs
def test_s1_changes_only_history_assistant_content_and_current_obs_is_identical(local):
    ctxs, _, sel = local
    spec = diag.make_model_spec("Qwen/Qwen3.5-4B", "http://x/v1")
    tools = diag.buyer_tools()
    b0 = (REPO_ROOT / r46.B0_PATH).read_text(encoding="utf-8")
    texts = r46.persona_texts(REPO_ROOT)
    for x in sel["rows"]:
        if x["part"] != "b":
            continue
        c = ctxs[x["tid"]]
        s0 = r46.sent_request(c, b0, spec, tools, "full")["messages"]
        s1 = r46.sent_request(c, b0, spec, tools, "no_reasoning")["messages"]
        assert len(s0) == len(s1) and [m["role"] for m in s0] == [m["role"] for m in s1]
        for a, b in zip(s0, s1):
            if a["role"] == "assistant" and a is not s0[-1]:
                assert b["content"] in (None, "") and a.get("tool_calls") == b.get("tool_calls")
            else:
                assert a == b
        for p in ("P-ignore", "P-terse"):
            m = r46.sent_request(c, texts[p], spec, tools, "full")["messages"]
            assert m[-1] == s0[-1] and m[1:-1] == s0[1:-1]
        assert r46.stale_copy(c, {"tool": "wait", "args": {}}, r46.history_text(s1)) == 0
        assert r46.history_text(s1).strip() == ""


@needs_runs
def test_recorded_prompt_is_rebuilt_unchanged(local):
    """persona=None keeps the recorded system prompt; B0's own text gives the same system prompt."""
    ctxs, _, sel = local
    spec = diag.make_model_spec("Qwen/Qwen3.5-4B", "http://x/v1")
    b0 = (REPO_ROOT / r46.B0_PATH).read_text(encoding="utf-8")
    c = ctxs[sel["rows"][0]["tid"]]
    a = r46.sent_request(c, None, spec, diag.buyer_tools())
    b = r46.sent_request(c, b0, spec, diag.buyer_tools())
    assert a["messages"] == b["messages"]
    assert a["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


# ========================================================================================== precheck ===

@needs_runs
def test_precheck_pass_and_fail(local):
    ctxs, _, sel = local
    rows = [x for x in sel["rows"] if x["part"] == "a_tick2"]
    spec = diag.make_model_spec("Qwen/Qwen3.5-4B", "http://x/v1")
    count = lambda req: len(json.dumps(req["messages"]))                                   # noqa: E731
    ok_llms = {x["tid"]: {"usage": {"input_tokens": count(r46.sent_request(ctxs[x["tid"]], None, spec,
                                                                            diag.buyer_tools()))}} for x in rows}
    assert r46.precheck(rows, ctxs, ok_llms, count, spec)["pass"]
    bad = dict(ok_llms)
    bad[rows[0]["tid"]] = {"usage": {"input_tokens": 1}}
    rep = r46.precheck(rows, ctxs, bad, count, spec)
    assert not rep["pass"] and rep["n_mismatches"] == 1
    nc = dict(ok_llms)
    nc[rows[1]["tid"]] = {"usage": {}}
    assert not r46.precheck(rows, ctxs, nc, count, spec)["pass"]


class _Tok:
    """Mimics a recent transformers tokenizer: tokenize=True gives a 2-key BatchEncoding-like dict."""

    def __init__(self):
        self.seen = None

    def apply_chat_template(self, msgs, tools=None, add_generation_prompt=False, tokenize=True, **kw):
        self.seen = {"msgs": msgs, "kw": kw}
        text = " ".join(str(m.get("content") or "") for m in msgs) + " <gen>"
        if tokenize:
            ids = list(range(len(text.split())))
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return text

    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        ids = list(range(len(text.split())))
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_chat_token_counter_counts_tokens_not_keys():
    """Lab precheck 2026-12-12: len(apply_chat_template(tokenize=True)) was 2 (the dict keys) for every context."""
    tok = _Tok()
    req = {"messages": [{"role": "system", "content": "a b c"},
                        {"role": "assistant", "content": None, "tool_calls": [
                            {"id": "call_1", "type": "function",
                             "function": {"name": "wait", "arguments": json.dumps({"x": 1})}}]},
                        {"role": "user", "content": "d e"}],
           "tools": [], "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    assert r46.chat_token_counter(tok)(req) == 6            # a b c d e <gen>
    assert tok.seen["kw"] == {"enable_thinking": False}
    assert tok.seen["msgs"][1]["tool_calls"][0]["function"]["arguments"] == {"x": 1}
    assert req["messages"][1]["tool_calls"][0]["function"]["arguments"] == json.dumps({"x": 1})   # input untouched


def test_expected_tokens_uses_the_first_call():
    assert r46.expected_input_tokens({"usage": {"input_tokens": 9},
                                      "length_retries": [{"usage": {"input_tokens": 7}}]}) == (7, None)
    assert r46.expected_input_tokens({"usage": {"input_tokens": 9}}) == (9, None)
    assert r46.expected_input_tokens({"context_retries": 1, "usage": {"input_tokens": 9}})[0] is None


# ========================================================================================== scoring ===

def _ctx(nxt=None, board=None):
    obs = {"you": {"utility_of_next_unit": nxt or {"P1": 10.0}, "cash": 100.0},
           "board": board or [{"seller": "S1", "product_id": "P1", "price": 2.0, "in_stock": 3},
                              {"seller": "S1", "product_id": "P9", "price": 1.0, "in_stock": 3}],
           "offers_to_you": []}
    c = diag.TurnCtx(market="m", agent="B0_r1", owner="x", tick=3, round=1, obs=obs, system_prompt="", private_state="",
                     last_result=None, history=[], turn_index=1, quality_varies=frozenset(), window=6, recorded={})
    c.oracle = diag.oracle_summary(obs, frozenset())
    return c


def test_qty_and_stale_copy_definitions():
    c = _ctx()
    buy9 = {"tool": "buy_listed", "args": {"seller_id": "S1", "product_id": "P9", "qty": 1}}
    assert r46.stale_copy(c, buy9, "earlier I bought P9 for 21.0") == 1
    assert r46.stale_copy(c, buy9, "earlier I bought P99") == 0                 # word boundary
    assert r46.stale_copy(c, {"tool": "buy_listed", "args": {"product_id": "P1"}}, "P1") == 0   # still needed
    assert r46.qty_gt1({"tool": "buy_listed", "args": {"qty": 3}}) == 1
    assert r46.qty_gt1({"tool": "buy_listed", "args": {"qty": True}}) == 0
    assert r46.qty_gt1({"tool": "accept_offer", "args": {"qty": 3}}) == 0
    msgs = [{"role": "system", "content": "P9 sys"}, {"role": "assistant", "content": "P9"},
            {"role": "user", "content": "P9 now"}]
    assert r46.history_text(msgs) == "P9"


# =========================================================================================== verdicts ===

def _cells(spec):
    """spec: tid -> (n, qty, d_err, purchases, valid, w_den, w_n)."""
    out = {}
    for t, (n, q, d, pur, v, wd, wn) in spec.items():
        c = r46.Cell()
        c.acc = diag.Acc(n=n, valid=v, purchases=pur, d_err=d, w_den=wd, w_n=wn)
        c.qty, c.n = q, n
        out[t] = c
    return out


def _cmp(a, b):
    return r46.paired_diff(_cells(a), _cells(b), n_boot=300, seed_key="t")


def test_qty_set_rules():
    base = {f"t{i}": (20, 8, 8, 20, 20, 0, 0) for i in range(12)}
    better = {f"t{i}": (20, 0, 0, 20, 20, 0, 0) for i in range(12)}
    v = r46.qty_set_verdict(_cmp(better, base), b0_qty_events=96)
    assert v["status"] == "pass" and v["qty_gt1_ci"][1] < 0
    assert r46.qty_set_verdict(_cmp(better, base), b0_qty_events=4)["status"] == "undecidable"
    worse_v = {f"t{i}": (20, 0, 0, 20, 5, 0, 0) for i in range(12)}       # valid collapses
    assert r46.qty_set_verdict(_cmp(worse_v, base), b0_qty_events=96)["status"] == "fail"
    same = r46.qty_set_verdict(_cmp(base, base), b0_qty_events=96)
    assert same["status"] == "fail" and not same["primary_pass"]


def test_q1_combines_sets():
    p = {"status": "pass", "qty_gt1_diff": -0.4}
    f = {"status": "fail", "qty_gt1_diff": -0.1}
    u = {"status": "undecidable"}
    assert r46.q1_verdict({"a": p, "b": p})["candidate"]
    assert not r46.q1_verdict({"a": p, "b": f})["candidate"]
    assert r46.q1_verdict({"a": p, "b": u})["candidate"]
    both_u = r46.q1_verdict({"a": u, "b": u})
    assert not both_u["candidate"] and both_u["status"] == "undecidable"


def test_d_rules_and_wait_safety():
    base = {f"t{i}": (3, 0, 2, 3, 3, 3, 0) for i in range(30)}
    lower_d = {f"t{i}": (3, 0, 0, 3, 3, 3, 0) for i in range(30)}
    assert r46.d_verdict(_cmp(lower_d, base))["candidate"]
    waits = {f"t{i}": (3, 0, 0, 1, 3, 3, 2) for i in range(30)}           # D falls because it stops buying
    v = r46.d_verdict(_cmp(waits, base))
    assert not v["candidate"] and v["safety"]["W_worse"]
    assert not r46.d_verdict(_cmp(base, base))["candidate"]


def test_branches_and_fallback():
    v = {"q1": {"candidate": True, "effect": -0.3}, "ignore": {"candidate": True, "effect": -0.05},
         "terse": {"candidate": False, "effect": -0.5}}
    assert r46.passing_rules(v) == ("q1", "ignore")
    assert r46.market_candidate(v, None)["branch"] == "combined_pending"
    assert r46.market_candidate(v, {"pass": True})["branch"] == "combined"
    fb = r46.market_candidate(v, {"pass": False})
    assert fb["branch"] == "fallback_single" and fb["persona_rules"] == ["q1"]
    assert r46.market_candidate({"q1": {"candidate": False}}, None)["branch"] == "none"
    assert r46.market_candidate({"terse": {"candidate": True, "effect": -1}}, None)["branch"] == "single"


# ================================================================================ end to end (fake) ===

class Fake:
    """B0 buys the first board listing, qty 2 on every other seed; 'exactly 1 unit' -> qty 1;
    'current observation only' -> the best listing in utility_of_next_unit (or wait)."""

    def __init__(self):
        self.calls = 0

    def complete(self, *, messages, seed, **kw):
        self.calls += 1
        sysmsg = messages[0]["content"]
        obs = json.loads(messages[-1]["content"])
        nxt, board = obs["you"]["utility_of_next_unit"], obs.get("board") or []
        if "current observation only" in sysmsg:
            best = max(((nxt[b["product_id"]] - b["price"], b) for b in board
                        if b["product_id"] in nxt and b.get("in_stock")), default=(0, None), key=lambda x: x[0])
            call = ("buy_listed", {"seller_id": best[1]["seller"], "product_id": best[1]["product_id"], "qty": 1}) \
                if best[1] and best[0] > 0 else ("wait", {})
        elif board:
            q = 1 if "exactly 1 unit" in sysmsg else (2 if seed % 2 else 1)
            call = ("buy_listed", {"seller_id": board[0]["seller"], "product_id": board[0]["product_id"], "qty": q})
        else:
            call = ("wait", {})
        usage = {"input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 10, "reasoning_tokens": 0,
                 "total_tokens": 110}
        return CallResult(text="" if "tool call only" in sysmsg else "reasoning", reasoning=None,
                          stop_reason="tool_calls", stop_sequence_hit=None, usage=usage, timing={"wall_ms": 1},
                          outcome="accepted",
                          tool_call=ToolCall(name=call[0], arguments=call[1], raw_arguments=json.dumps(call[1])))


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "personas").mkdir()
    (tmp_path / "experiments").mkdir()
    b0p = tmp_path / r46.B0_PATH
    b0p.parent.mkdir(parents=True)
    shutil.copy(REPO_ROOT / r46.B0_PATH, b0p)
    for name, rel in r46.PERSONA_FILES.items():
        shutil.copy(REPO_ROOT / rel, tmp_path / rel)
    (tmp_path / "items.json").write_text('{"items": []}', encoding="utf-8")
    (tmp_path / "lora").mkdir()
    (tmp_path / "lora" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "experiments" / "lab_caps.yaml").write_text("milestones:\n  M2-diag-c: 2.5\n", encoding="utf-8")
    from adlresearch.registry import FrozenRegistry
    reg = FrozenRegistry(tmp_path / "experiments" / "frozen_registry.json", base_dir=tmp_path)
    for rel in r46.PERSONA_FILES.values():
        reg.register(Path(rel).stem, rel, kind="persona")
    return tmp_path


def _run(repo, stage, **kw):
    kw.setdefault("client", Fake())
    return r46.run(stage=stage, repo_root=repo, out_dir=repo / "runs" / "R046", sources=SRC, vllm_cmd=VLLM,
                   lora="lora", item_list="items.json", gpu_model=LAB, startup_min=0.0, workers=4, n_boot=50,
                   heartbeat_s=3600, log=lambda *_: None, **kw)


def _matching_llms(monkeypatch):
    """Recorded tokens := the fake counter, so the precheck passes on the real contexts."""
    count = lambda req: len(json.dumps(req["messages"]))                                   # noqa: E731
    real = r46.recorded_llm

    def fake(paths):
        ctxs = r46.load_sources(paths)
        spec = diag.make_model_spec("Qwen/Qwen3.5-4B", "http://x/v1")
        out = real(paths)
        for t, c in ctxs.items():
            out[t] = {"usage": {"input_tokens": count(r46.sent_request(c, None, spec, diag.buyer_tools()))}}
        return out

    monkeypatch.setattr(r46, "recorded_llm", fake)
    return count


@needs_runs
def test_end_to_end_fake(repo, monkeypatch):
    count = _matching_llms(monkeypatch)
    with pytest.raises(ConfigError, match="precheck"):
        _run(repo, "main")
    rep = _run(repo, "precheck", count=count)
    assert rep["pass"] and rep["n_contexts"] > 0
    dry = r46.run(stage=None, dry_run=True, repo_root=repo, out_dir=repo / "runs" / "R046", sources=SRC,
                  lora="lora", item_list="items.json", log=lambda *_: None)
    assert dry["planned_by_part"] == {"a_tick2": 480, "a_bulk": 360, "b": 1620}
    s = _run(repo, "main")
    assert s["n_generations"] == 2460 and s["infra_failures"] == 0
    v = s["verdicts"]
    assert v["q1"]["candidate"]                       # the fake B0 buys qty 2 half the time, q1 never
    assert v["ignore"]["candidate"]                   # buys only needed items
    assert not v["terse"]["candidate"]                # same choices as B0
    assert s["market_candidate"]["branch"] == "combined_pending"
    md = (repo / "runs" / "R046" / "summary.md").read_text(encoding="utf-8")
    assert md.startswith("# R046") and "不是 persona 有效或無效的結論" in md
    with pytest.raises(ConfigError, match="--resume"):
        _run(repo, "main")
    # R046c: refused over the cap, then run
    with pytest.raises(ConfigError, match="cap"):
        _run(repo, "combined", budget_gpu_h=0.01)
    s2 = _run(repo, "combined")
    assert s2["combined"]["rules"] == ["q1", "ignore"]
    assert s2["market_candidate"]["branch"] in ("combined", "fallback_single")
    again = r46.analyze(repo / "runs" / "R046", repo_root=repo, sources=SRC, n_boot=50, log=lambda *_: None)
    assert again["verdicts"] == s2["verdicts"]


@needs_runs
def test_combined_refused_with_fewer_than_two_rules(repo, monkeypatch):
    out = repo / "runs" / "R046"
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps({"verdicts": {"q1": {"candidate": True}}}), encoding="utf-8")
    count = _matching_llms(monkeypatch)
    _run(repo, "precheck", count=count)
    with pytest.raises(ConfigError, match="needs >= 2"):
        _run(repo, "combined")


# ============================================================ private_state replay rule (lab precheck #2) ===

def test_written_state_reads_the_raw_call():
    assert diag.written_state({"raw_arguments": '{"qty": 1, "private_state": "note"}'}) == ("note", True)
    assert diag.written_state({"raw_arguments": '{"qty": 1}'}) == (None, True)
    assert diag.written_state({"raw_arguments": '{"private_state": null}'}) == (None, True)
    assert diag.written_state({"raw_arguments": '{"private_state": {"a": 1}}'}) == ('{"a": 1}', True)
    assert diag.written_state({"raw_arguments": 'junk {"private_state": "x"} tail'}) == ("x", True)
    assert diag.written_state({}) == (None, False)
    with pytest.raises(ValueError):
        diag.load_contexts(REPO_ROOT / "runs" / "R011", state_args="nope")


@needs_runs
def test_engine_rule_drops_state_the_model_did_not_write(local):
    """Lab precheck 2026-12-12: R045a e1 B0_r3 wrote private_state at tick 1 only; the legacy replay put it into
    every later tool call (+24 tokens per history turn, 14 mismatches)."""
    ctxs, _, _ = local
    c = ctxs["R045a:e1_m0/B0_r3_buyer_p1/10"]
    calls = [m for t in c.history for m in t if m.get("tool_calls")]
    with_state = [json.loads(m["tool_calls"][0]["function"]["arguments"]).get("private_state") for m in calls]
    assert all(s is None for s in with_state)            # ticks 4-9: the model wrote no state
    legacy = {f"R045a:{x.tid}": x for x in diag.load_contexts(SRC["R045a"]) if x.agent.startswith("B0_")}
    lc = [m for t in legacy["R045a:e1_m0/B0_r3_buyer_p1/10"].history for m in t if m.get("tool_calls")]
    assert all("private_state" in json.loads(m["tool_calls"][0]["function"]["arguments"]) for m in lc)
