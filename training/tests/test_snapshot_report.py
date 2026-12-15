"""sft.snapshot_report on synthetic snapshots in the torch 2.11.0 format (torch/cuda/memory.py
``_snapshot`` docstring: ``segments`` + ``device_traces`` of TraceEntry dicts; frames innermost
first).  CPU only.

Frames use LAB paths (/home/oplab/...) and line numbers computed from the INSTALLED
transformers / peft / sft source, exactly what the tool resolves against.  Expected values are
written as Python expressions of H (one [1, 256, 2560] bf16 hidden state) with the derivation in
comments (AGENTS.md #16)."""
import inspect
import json
import pickle
import sys

import pytest

mq = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
peft_layer = pytest.importorskip("peft.tuners.lora.layer")

from sft import losses, snapshot_report as sr  # noqa: E402

H = 256 * 2560 * 2          # one checkpoint boundary at L = 256 tokens: 1,310,720 bytes
NL = 4                      # 4 decoder layers: layer 3 is full attention ((i + 1) % 4 == 0), 0-2 linear

SITE = "/home/oplab/adl/.venv/lib/python3.12/site-packages"
QWEN = f"{SITE}/transformers/models/qwen3_5/modeling_qwen3_5.py"
PEFT = f"{SITE}/peft/tuners/lora/layer.py"
CKPT = f"{SITE}/torch/utils/checkpoint.py"
TORCH_NN = f"{SITE}/torch/nn/modules"
LOSSES = "/home/oplab/2026-ADL-Final-Release/training/sft/losses.py"
PROBE = "/home/oplab/2026-ADL-Final-Release/training/sft/mem_probe.py"


def line_of(func, needle, last=False):
    lines, start = inspect.getsourcelines(func)
    hits = [start + k for k, ln in enumerate(lines) if needle in ln]
    return hits[-1] if last else hits[0]


def body(func):
    return inspect.getsourcelines(func)[1] + 1


DL = mq.Qwen3_5DecoderLayer.forward
L_NORM, L_LIN, L_SA = line_of(DL, "self.input_layernorm("), line_of(DL, "self.linear_attn("), line_of(DL, "self.self_attn(")
L_RES1, L_RES2 = line_of(DL, "residual + hidden_states"), line_of(DL, "residual + hidden_states", last=True)
L_POST, L_MLP = line_of(DL, "self.post_attention_layernorm("), line_of(DL, "self.mlp(")
assert L_NORM < L_LIN < L_SA < L_RES1 < L_POST < L_MLP < L_RES2      # the tool's line-reset rule relies on this


def fr(filename, line, name):
    return {"filename": filename, "line": line, "name": name}


MAIN = [fr(f"{SITE}/torch/nn/modules/module.py", 1, "_call_impl"), fr(PROBE, 212, "one")]
TEXT = fr(QWEN, line_of(mq.Qwen3_5TextModel.forward, "decoder_layer("), "forward")
CPP_BWD = [fr("??", 0, "torch::autograd::Engine::evaluate_function(std::shared_ptr<torch::autograd::GraphTask>&)"),
           fr("??", 0, "torch::autograd::Engine::thread_main(std::shared_ptr<torch::autograd::GraphTask> const&)")]
RECOMPUTE = [fr(CKPT, 1588, "recompute_fn"), fr(CKPT, 1154, "unpack_hook")] + CPP_BWD


def dec(line):
    return fr(QWEN, line, "forward")


def layer_frames(kind, i, recompute=False):
    """kind in norm / attn / res1 / post / mlp / lora_dropout / res2 for layer i."""
    full = (i + 1) % 4 == 0
    outer = [TEXT] + MAIN if not recompute else RECOMPUTE
    norm = [fr(QWEN, body(mq.Qwen3_5RMSNorm.forward), "forward")]
    if kind == "norm":
        return norm + [dec(L_NORM)] + outer
    if kind == "attn":
        if full:
            return [fr(QWEN, body(mq.Qwen3_5Attention.forward), "forward"), dec(L_SA)] + outer
        return [fr(QWEN, body(mq.Qwen3_5GatedDeltaNet.forward), "forward"), dec(L_LIN)] + outer
    if kind == "res1":
        return [dec(L_RES1)] + outer
    if kind == "post":
        return norm + [dec(L_POST)] + outer
    mlp = fr(QWEN, line_of(mq.Qwen3_5MLP.forward, "down_proj"), "forward")
    if kind == "mlp":
        return [mlp, dec(L_MLP)] + outer
    if kind == "lora_dropout":
        return [fr(f"{SITE}/torch/nn/functional.py", 1, "dropout"), fr(f"{TORCH_NN}/dropout.py", 1, "forward"),
                fr(f"{TORCH_NN}/module.py", 1, "_call_impl"),
                fr(PEFT, line_of(peft_layer.Linear.forward, "lora_B(lora_A(dropout(x)))"), "forward"),
                mlp, dec(L_MLP)] + outer
    if kind == "res2":
        return [dec(L_RES2)] + outer
    raise KeyError(kind)


EMBED = [fr(f"{TORCH_NN}/sparse.py", 1, "forward"),
         fr(QWEN, line_of(mq.Qwen3_5TextModel.forward, "embed_tokens("), "forward")] + MAIN
FINAL_NORM = [fr(QWEN, body(mq.Qwen3_5RMSNorm.forward), "forward"),
              fr(QWEN, line_of(mq.Qwen3_5TextModel.forward, "self.norm("), "forward")] + MAIN
CE = [fr(LOSSES, line_of(losses.chunked_ce_sum, "F.cross_entropy"), "piece"), fr(CKPT, 1, "checkpoint")]


class Trace:
    """Builds device_traces[0] and the end-of-trace segments the way the allocator reports them."""

    def __init__(self, pre_blocks, pre_reserved):
        self.ev, self.alive, self.next = [], {}, 1 << 32
        self.pre = dict(pre_blocks)                 # addr -> size, allocated before the trace
        self.reserved = pre_reserved

    def alloc(self, size, frames):
        a = self.next
        self.next += size
        self.ev.append({"action": "alloc", "addr": a, "size": size, "stream": 0, "frames": frames})
        self.alive[a] = size
        return a

    def free(self, a):
        size = self.alive.pop(a) if a in self.alive else self.pre.pop(a)
        for act in ("free_requested", "free_completed"):
            self.ev.append({"action": act, "addr": a, "size": size, "stream": 0, "frames": []})

    def seg(self, action, size):
        self.ev.append({"action": action, "addr": 1 << 40, "size": size, "stream": 0, "frames": []})
        self.reserved += size if action in ("segment_alloc", "segment_map") else -size

    def oom(self, size, device_free, frames):
        self.ev.append({"action": "oom", "size": size, "stream": 0, "device_free": device_free, "frames": frames})

    def snapshot(self):
        blocks = [{"size": s, "requested_size": s, "address": a, "state": "active_allocated", "frames": []}
                  for a, s in {**self.pre, **self.alive}.items()]
        used = sum(b["size"] for b in blocks)
        seg = {"device": 0, "address": 1 << 30, "total_size": self.reserved, "stream": 0, "segment_type": "large",
               "allocated_size": used, "active_size": used, "blocks": blocks}
        return {"segments": [seg], "device_traces": [self.ev]}


def forward_layer(t, i, keep_out=True):
    """One checkpointed decoder layer in forward: everything but the output is freed."""
    n = t.alloc(H, layer_frames("norm", i))
    a = t.alloc(2 * H, layer_frames("attn", i))
    t.free(n)
    r1 = t.alloc(H, layer_frames("res1", i))
    t.free(a)
    p = t.alloc(H, layer_frames("post", i))
    m = t.alloc(4 * H, layer_frames("mlp", i))
    d = t.alloc(H // 2, layer_frames("lora_dropout", i))     # boundaries + 6.5 H live here
    t.free(d)
    t.free(p)
    o = t.alloc(H, layer_frames("res2", i))
    t.free(m)
    t.free(r1)
    return o


def recompute_layer(t, i):
    """Checkpoint recompute of layer i: its saved tensors stay alive (8.5 H) until backward frees them."""
    return {"norm": t.alloc(H, layer_frames("norm", i, True)),
            "attn": t.alloc(2 * H, layer_frames("attn", i, True)),
            "post": t.alloc(H, layer_frames("post", i, True)),
            "mlp": t.alloc(4 * H, layer_frames("mlp", i, True)),
            "drop": t.alloc(H // 2, layer_frames("lora_dropout", i, True))}


BASE = 64 * H                                        # weights + LoRA, allocated before recording


@pytest.fixture(params=["stacks_all", "stacks_python"])
def stacks(request, monkeypatch):
    """R082m records with stacks="python" (mem_probe 8d081fa): backward-thread allocations then carry
    no C++ frames, and recompute stacks only the Python checkpoint frames.  Both must give the same
    report."""
    if request.param == "stacks_python":
        mod = sys.modules[__name__]
        monkeypatch.setattr(mod, "CPP_BWD", [])
        monkeypatch.setattr(mod, "RECOMPUTE", [fr(CKPT, 1588, "recompute_fn"), fr(CKPT, 1154, "unpack_hook")])
    return request.param


def full_trace():
    """4-layer forward, chunked CE, then backward of layers 3 and 2 (dump mid-backward)."""
    t = Trace({1: BASE}, pre_reserved=80 * H)
    t.seg("segment_alloc", 32 * H)                   # reserved 80 H -> 112 H (event 0)
    outs = [t.alloc(H, EMBED)]                       # layer-0 input (checkpoint boundary)
    for i in range(NL):
        outs.append(forward_layer(t, i))
    fn = t.alloc(H, FINAL_NORM)
    lg = t.alloc(3 * H, CE)                          # one logits chunk
    t.free(lg)
    # backward: CE recompute + grad of the hidden states
    c = t.alloc(3 * H, CE + RECOMPUTE)
    g = t.alloc(H, CPP_BWD)
    t.free(c)
    t.free(fn)
    t.free(outs[4])                                  # layer-3 output: only the final norm saved it
    # layer 3
    s = recompute_layer(t, 3)
    gm = t.alloc(2 * H, CPP_BWD)                     # MLP backward: mlp tensors still alive -> PEAK
    for k in ("mlp", "drop", "post"):
        t.free(s[k])
    ga = t.alloc(3 * H, CPP_BWD)                     # attention backward
    for k in ("attn", "norm"):
        t.free(s[k])
    t.free(ga)
    t.free(gm)
    t.free(outs[3])                                  # layer-3 input no longer needed
    # layer 2
    s = recompute_layer(t, 2)
    gm2 = t.alloc(2 * H, CPP_BWD)
    return t, {"peak_event": next(i for i, e in enumerate(t.ev) if e.get("addr") == gm), "gm2": gm2}


def test_full_trace_peak_is_layer3_mlp_backward(stacks):
    t, ids = full_trace()
    rep = sr.analyze(t.snapshot(), num_layers=NL)
    assert rep["layers"]["forward_calls"] == 4 and rep["layers"]["recompute_calls"] == 2
    assert rep["layers"]["forward_complete"] is True and rep["layers"]["frames_version_skew"] == 0
    assert rep["baseline"]["allocated_bytes"] == BASE and rep["trace_start_truncated"] is False
    # peak at the layer-3 MLP-backward grad:
    #   BASE 64 H + boundaries {embed, o0, o1, o2} 4 H + hidden grad g 1 H
    #   + layer-3 recompute (norm 1 + attn 2 + post 1 + mlp 4 + dropout 0.5) 8.5 H + gm 2 H = 79.5 H
    p = rep["peak"]
    assert p["event_index"] == ids["peak_event"]
    assert p["allocated_bytes"] == BASE + 4 * H + H + 8.5 * H + 2 * H == 79.5 * H
    assert p["event"]["layer"] == "model.layers.3" and p["event"]["phase"] == "backward"
    assert p["event"]["submodule"] == "autograd(no python stack)" and p["event"]["stage"] == "mlp_backward"
    live = p["live"]
    top = {(r["layer"], r["submodule"], r["phase"]): r["bytes"] for r in live["top_categories"]}
    assert top[("pre-trace", "(allocated before the first recorded event)", "-")] == BASE
    assert top[("model.layers.3", "mlp", "recompute")] == 4 * H
    assert top[("model.layers.3", "self_attn", "recompute")] == 2 * H      # layer 3 is full attention
    assert top[("model.layers.3", "mlp.lora_dropout", "recompute")] == H // 2
    assert top[("head", "autograd(no python stack)", "backward")] == H      # g, made before any layer recompute
    assert top[("pre", "embed", "forward")] == H
    assert live["total_bytes"] == p["allocated_bytes"]
    assert sum(r["bytes"] for r in live["top_categories"]) == live["total_bytes"]   # < 20 categories: all listed
    # checkpoint boundaries alive at the peak: embed + o0 + o1 + o2 (o3 freed after the final norm)
    b = live["checkpoint_boundaries"]
    assert (b["count"], b["bytes"], b["block_bytes"], b["implied_seq_len"]) == (4, 4 * H, H, 256)
    assert b["layers"] == ["model.layers.0", "model.layers.1", "model.layers.2", "pre"]
    # reserved: 80 H before the trace + 32 H segment_alloc at event 0
    assert rep["peak_reserved"]["reserved_bytes"] == 112 * H and rep["peak_reserved"]["event_index"] == 0
    assert rep["oom"] is None


def test_full_trace_stage_peaks_answer_mlp_vs_attention(stacks):
    t, _ = full_trace()
    rep = sr.analyze(t.snapshot(), num_layers=NL)
    sp = {k: (v["allocated_bytes"], v["layer"]) for k, v in rep["stage_peaks"].items()}
    # forward max: layer 3 at the dropout alloc = BASE + {embed, o0, o1, o2} 4 H + r1 + post + mlp 4 + 0.5 = 74.5 H
    assert sp["forward"] == (BASE + 4 * H + 6.5 * H, "model.layers.3")
    # head forward: logits chunk on top of 6 H (embed, o0-o3, final norm) = 73 H
    assert sp["head_forward"] == (BASE + 6 * H + 3 * H, "head")
    # head recompute = the same 73 H; head backward adds g: 74 H
    assert sp["head_recompute"] == (BASE + 9 * H, "head") and sp["head_backward"] == (BASE + 10 * H, "head")
    # recompute max: layer 3 complete = 4 H boundaries + g + 8.5 H = 77.5 H
    assert sp["recompute"] == (BASE + 13.5 * H, "model.layers.3")
    # MLP backward max 79.5 H (layer 3); attention backward: 4 + g 1 + gm 2 + norm 1 + attn 2 + ga 3 = 77 H
    assert sp["mlp_backward"] == (BASE + 15.5 * H, "model.layers.3")
    assert sp["attention_backward"] == (BASE + 13 * H, "model.layers.3")
    q = rep["questions"]
    assert q["peak_stage"] == "mlp_backward" and q["mlp_vs_attention"] == "mlp_backward"


def test_layer2_recompute_is_linear_attention(stacks):
    t, ids = full_trace()
    snap = t.snapshot()
    rep = sr.analyze(snap, num_layers=NL)
    cm = sr.CodeMap.build()
    tags, _, _ = sr.tag_events(snap["device_traces"][0], cm, NL)
    ev = snap["device_traces"][0]
    last = max(i for i, e in enumerate(ev) if e["action"] == "alloc")
    assert tags[last].layer == "model.layers.2" and tags[last].phase == "backward"
    rec2 = [tags[i] for i in tags if tags[i].layer == "model.layers.2" and tags[i].phase == "recompute"]
    assert sorted(x.submodule for x in rec2) == ["linear_attn", "mlp", "mlp.lora_dropout", "norm", "norm"]
    # the trace ends mid layer-2 MLP backward
    assert rep["stage_peaks"]["mlp_backward"]["layer"] == "model.layers.3"


def oom_trace(unwind):
    """Forward OOMs at layer 2's MLP; with `unwind`, Python frees r1 and post afterwards."""
    t = Trace({1: BASE}, pre_reserved=80 * H)
    outs = [t.alloc(H, EMBED)]
    for i in range(2):
        outs.append(forward_layer(t, i))
    n = t.alloc(H, layer_frames("norm", 2))
    a = t.alloc(2 * H, layer_frames("attn", 2))
    t.free(n)
    r1 = t.alloc(H, layer_frames("res1", 2))
    t.free(a)
    p = t.alloc(H, layer_frames("post", 2))
    t.oom(4 * H, 12345, layer_frames("mlp", 2))
    if unwind:
        t.free(r1)
        t.free(p)
    return t


@pytest.mark.parametrize("unwind", [False, True])
def test_oom_reports_state_just_before(unwind):
    t = oom_trace(unwind)
    rep = sr.analyze(t.snapshot(), num_layers=NL)
    o = rep["oom"]
    assert o["is_last_event"] is (not unwind) and o["n_oom_events"] == 1
    assert o["event_index"] == next(i for i, e in enumerate(t.ev) if e["action"] == "oom")
    # before the OOM: BASE + {embed, o0, o1} 3 H + r1 1 H + post 1 H = 69 H
    assert o["allocated_before_bytes"] == BASE + 5 * H
    assert (o["requested_bytes"], o["device_free_bytes"]) == (4 * H, 12345)
    assert o["event"]["layer"] == "model.layers.2" and o["event"]["submodule"] == "mlp"
    assert o["event"]["phase"] == "forward" and o["event"]["stage"] == "forward"
    assert o["live"]["checkpoint_boundaries"]["count"] == 3
    assert rep["baseline"]["allocated_bytes"] == BASE           # unwinding frees do not break the reconstruction
    # the peak is earlier and higher: layer 1 dropout = BASE + {embed, o0} 2 H + 6.5 H = 72.5 H
    assert rep["peak"]["allocated_bytes"] == BASE + 8.5 * H
    assert rep["peak"]["event"]["layer"] == "model.layers.1" and rep["peak"]["event"]["submodule"] == "mlp.lora_dropout"
    assert rep["questions"]["peak_stage"] == "forward"          # answered at the OOM when there is one
    assert rep["layers"]["forward_complete"] is False


def test_truncated_trace_start_counts_forward_back_from_last_layer():
    """Ring buffer dropped the start: embed, o0, o1 and a 2 H block X were allocated before it."""
    pre = {1: BASE, 2: H, 3: H, 4: H, 5: 2 * H}
    t = Trace(pre, pre_reserved=80 * H)
    t.free(5)                                         # X freed: an address the trace never allocated
    for i in (2, 3):
        forward_layer(t, i)
    t.alloc(H, FINAL_NORM)
    rep = sr.analyze(t.snapshot(), num_layers=NL)
    assert rep["trace_start_truncated"] is True and rep["unknown_frees"] == 1
    assert rep["baseline"]["allocated_bytes"] == BASE + 5 * H
    assert rep["layers"]["forward_calls"] == 2 and "counted back" in rep["layers"]["forward_index_basis"]
    p = rep["peak"]
    # pre-trace still alive = BASE + 3 H (X freed); + o2 1 H + layer-3 r1 + post + mlp 4 + dropout 0.5 = 7.5 H
    assert p["allocated_bytes"] == BASE + 3 * H + 7.5 * H
    assert p["event"]["layer"] == "model.layers.3" and p["event"]["submodule"] == "mlp.lora_dropout"
    top = {(r["layer"], r["submodule"]): r["bytes"] for r in p["live"]["top_categories"]}
    assert top[("pre-trace", "(allocated before the first recorded event)")] == BASE + 3 * H
    assert p["live"]["checkpoint_boundaries"]["count"] == 1     # only o2 is visible in the trace


def test_expandable_segments_map_unmap_reserved():
    t = Trace({1: BASE}, pre_reserved=80 * H)
    t.seg("segment_map", 16 * H)                     # 96 H
    x = t.alloc(H, EMBED)
    t.seg("segment_unmap", 8 * H)                    # 88 H at the end
    rep = sr.analyze(t.snapshot(), num_layers=NL)
    assert rep["baseline"]["reserved_bytes"] == 80 * H and rep["end"]["reserved_bytes"] == 88 * H
    assert rep["peak_reserved"]["reserved_bytes"] == 96 * H and rep["peak_reserved"]["event_index"] == 0
    assert x


def test_lora_parts_and_base_layer_classification():
    cm = sr.CodeMap.build()
    mlp = fr(QWEN, line_of(mq.Qwen3_5MLP.forward, "down_proj"), "forward")
    lora_line = fr(PEFT, line_of(peft_layer.Linear.forward, "lora_B(lora_A(dropout(x)))"), "forward")
    base_line = fr(PEFT, line_of(peft_layer.Linear.forward, "result = self.base_layer(x, *args, **kwargs)"), "forward")
    lin = fr(f"{TORCH_NN}/linear.py", 1, "forward")
    assert sr.classify_frames([lin, lora_line, mlp, dec(L_MLP)], cm).submodule == "mlp.lora_A/B"
    assert sr.classify_frames([lora_line, mlp, dec(L_MLP)], cm).submodule == "mlp.lora_add"
    assert sr.classify_frames([lin, base_line, mlp, dec(L_MLP)], cm).submodule == "mlp"
    gdn = fr(QWEN, body(mq.Qwen3_5GatedDeltaNet.forward), "forward")
    assert sr.classify_frames([lin, lora_line, gdn, dec(L_LIN)], cm).submodule == "linear_attn.lora_A/B"
    assert sr.classify_frames(FINAL_NORM, cm).submodule == "final_norm"
    info = sr.classify_frames(CE + RECOMPUTE, cm)
    assert info.submodule == "chunked_ce_sum" and info.recompute and info.backward


def test_version_skew_is_warned():
    """A frame whose function name disagrees with the installed source (other transformers version)."""
    t = Trace({1: BASE}, pre_reserved=80 * H)
    t.alloc(H, [fr(QWEN, body(mq.Qwen3_5MLP.forward), "not_forward"), dec(L_MLP)] + MAIN)
    rep = sr.analyze(t.snapshot(), num_layers=NL)
    assert rep["layers"]["frames_version_skew"] == 1
    assert any("may differ" in w for w in rep["warnings"])


def test_cli_writes_json_and_md(tmp_path, stacks):
    t, _ = full_trace()
    snap = tmp_path / "baseline_snapshot.pickle"
    snap.write_bytes(pickle.dumps(t.snapshot()))
    assert sr.main([str(snap), "--out", str(tmp_path / "rep"), "--num-layers", str(NL)]) == 0
    rep = json.loads((tmp_path / "rep" / "snapshot_report.json").read_text(encoding="utf-8"))
    assert rep["schema"] == sr.SCHEMA and rep["peak"]["allocated_bytes"] == 79.5 * H
    md = (tmp_path / "rep" / "snapshot_report.md").read_text(encoding="utf-8")
    assert "峰值落在 MLP backward（model.layers.3" in md and "checkpoint 邊界" in md
    assert "| model.layers.3 | mlp | recompute | " in md


def test_segments_only_pickle_loads(tmp_path):
    p = tmp_path / "s.pickle"
    p.write_bytes(pickle.dumps([{"device": 0, "address": 0, "total_size": 4 * H, "stream": 0, "blocks": []}]))
    data = sr.load_snapshot(p)
    assert data["device_traces"] == [] and sr.analyze(data, num_layers=NL)["peak"] is None
